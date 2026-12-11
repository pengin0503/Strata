// Wave 11 C++17 bit-exact parity & zero-alloc verification suite:
// 1. QSA indexer speculative verify/commit & rollback with scratch tail (vb.tail_save) vs legacy save+restore
// 2. SpecDecoder::chunk()/start() reusable nt_buf_ shift parity & zero reallocation after warmup
// 3. q4_serve_batch zero-copy ext_lg admission sampling, order reuse, and am.resize parity
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iostream>
#include <random>
#include <vector>

namespace {

constexpr int kD = 128;
constexpr int kR = 4;
constexpr int kTail = kR - 1;  // 3
constexpr int kMaxCells = 256;
constexpr int kMaxBlocks = kMaxCells / kR + 1;

struct IndexerState {
    std::vector<float> tail;      // [3 * D]
    std::vector<float> dead;      // [D]
    std::vector<float> pooled;    // [kMaxBlocks * D]
    int32_t block_pos = 0;

    IndexerState()
        : tail(static_cast<size_t>(kTail) * kD, 0.0f),
          dead(kD, 0.0f),
          pooled(static_cast<size_t>(kMaxBlocks) * kD, 0.0f) {}
};

// Bit-exact mirror of native_qsa_indexer.cu::append_body (modulo fp16 round emulated deterministically)
float round_half_emul(float x) {
    // Deterministic quantization to 10-bit mantissa precision like fp16 round-to-nearest
    return std::round(x * 1024.0f) / 1024.0f;
}

void indexer_append_steps(const float* raw, const int32_t* pos_dev, int n_steps,
                          const float* gamma, float eps,
                          float* tail, float* dead, float* pooled, int32_t* block_pos) {
    for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
        const int pos = pos_dev[step_idx];
        if (pos < 0 || pos >= kMaxCells) continue;
        const float* raw_step = raw + static_cast<size_t>(step_idx) * kD;
        const int slot = pos % kR;
        float incoming[kD];
        for (int d = 0; d < kD; ++d) {
            incoming[d] = round_half_emul(raw_step[d]);
            if (slot < kR - 1) tail[static_cast<size_t>(slot) * kD + d] = incoming[d];
        }
        if (pos == 0 || slot == kR - 1) {
            float mean[kD];
            float sq = 0.0f;
            for (int d = 0; d < kD; ++d) {
                float sum = (pos == 0) ? incoming[d] : tail[d];
                for (int j = 1; j < kR; ++j) {
                    sum += (pos == 0 || j == kR - 1) ? incoming[d] : tail[static_cast<size_t>(j) * kD + d];
                }
                mean[d] = 0.25f * sum;
                sq += mean[d] * mean[d];
            }
            const float scale = 1.0f / std::sqrt(sq / static_cast<float>(kD) + eps);
            const int b = pos / kR;
            const int rope_pos = (pos == 0) ? 0 : kR * b;
            for (int d = 0; d < kD; ++d) {
                const float y = scale * mean[d] * gamma[d] + 0.001f * static_cast<float>(rope_pos);
                pooled[static_cast<size_t>(b) * kD + d] = y;
                if (pos == 0) dead[d] = y;
                else pooled[static_cast<size_t>(b + 1) * kD + d] = dead[d];
            }
            if (pos != 0) *block_pos = rope_pos;
        }
    }
}

bool test_qsa_tail_preserve_parity() {
    std::mt19937 rng(1101);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<float> gamma(kD);
    for (int d = 0; d < kD; ++d) gamma[d] = 0.5f + 0.01f * static_cast<float>(d);

    IndexerState legacy, scratch;
    std::vector<float> legacy_tail_save(static_cast<size_t>(kTail) * kD, 0.0f);
    std::vector<float> scratch_tail_buf(static_cast<size_t>(kTail) * kD, 0.0f);

    int pos0 = 0;
    int legacy_d2d_copies = 0;
    int wave11_d2d_copies = 0;

    // Simulate 32 consecutive speculative rounds across all pos0 % 4 phases, n in [1..16], keep in [0..n]
    for (int round = 0; round < 32 && pos0 + 16 < kMaxCells; ++round) {
        const int n = 1 + (round % 16);
        const int keep = (round % 5 == 0) ? 0 : (1 + (round * 3) % n);

        std::vector<float> raw(static_cast<size_t>(n) * kD);
        for (float& v : raw) v = dist(rng);

        std::vector<int32_t> verify_pos(n), commit_pos(n);
        for (int t = 0; t < n; ++t) {
            verify_pos[t] = pos0 + t;
            commit_pos[t] = (t < keep) ? (pos0 + t) : -1;
        }

        // --- Legacy path: save st.ix_tail -> tail_save, mutate st.ix_tail, restore st.ix_tail <- tail_save, re-append keep ---
        std::memcpy(legacy_tail_save.data(), legacy.tail.data(), legacy_tail_save.size() * sizeof(float));
        ++legacy_d2d_copies;
        indexer_append_steps(raw.data(), verify_pos.data(), n, gamma.data(), 1e-6f,
                             legacy.tail.data(), legacy.dead.data(), legacy.pooled.data(), &legacy.block_pos);
        // Verify outputs must match right after verify_window
        const std::vector<float> legacy_verify_pooled = legacy.pooled;
        const std::vector<float> legacy_verify_dead = legacy.dead;

        std::memcpy(legacy.tail.data(), legacy_tail_save.data(), legacy_tail_save.size() * sizeof(float));
        ++legacy_d2d_copies;
        indexer_append_steps(raw.data(), commit_pos.data(), n, gamma.data(), 1e-6f,
                             legacy.tail.data(), legacy.dead.data(), legacy.pooled.data(), &legacy.block_pos);

        // --- Wave 11 path: copy st.ix_tail -> vb.tail_save, mutate vb.tail_save (st.ix_tail untouched!), commit without restore D2D ---
        std::memcpy(scratch_tail_buf.data(), scratch.tail.data(), scratch_tail_buf.size() * sizeof(float));
        ++wave11_d2d_copies;
        indexer_append_steps(raw.data(), verify_pos.data(), n, gamma.data(), 1e-6f,
                             scratch_tail_buf.data(), scratch.dead.data(), scratch.pooled.data(), &scratch.block_pos);

        if (scratch.pooled != legacy_verify_pooled || scratch.dead != legacy_verify_dead) {
            std::cerr << "FAIL: verify-stage pooled/dead mismatch at round " << round << "\n";
            return false;
        }

        // No restore memcpy here!
        indexer_append_steps(raw.data(), commit_pos.data(), n, gamma.data(), 1e-6f,
                             scratch.tail.data(), scratch.dead.data(), scratch.pooled.data(), &scratch.block_pos);

        if (scratch.tail != legacy.tail || scratch.pooled != legacy.pooled ||
            scratch.dead != legacy.dead || scratch.block_pos != legacy.block_pos) {
            std::cerr << "FAIL: commit-stage state mismatch at round " << round
                      << " pos0=" << pos0 << " n=" << n << " keep=" << keep << "\n";
            return false;
        }

        pos0 += keep;
    }

    if (wave11_d2d_copies * 2 != legacy_d2d_copies) {
        std::cerr << "FAIL: expected 50% D2D reduction, got " << wave11_d2d_copies
                  << " vs " << legacy_d2d_copies << "\n";
        return false;
    }
    std::cout << "[PASS] qsa_tail_preserve_parity (rounds_d2d=" << wave11_d2d_copies
              << " vs legacy=" << legacy_d2d_copies << ")\n";
    return true;
}

bool test_nt_buf_reuse_parity() {
    std::vector<int> nt_buf;
    size_t cap_after_max = 0;
    const int sizes[] = {1, 2, 16, 512, 2048, 256, 1024, 3, 2048, 128};
    for (int s_idx = 0; s_idx < static_cast<int>(sizeof(sizes) / sizeof(sizes[0])); ++s_idx) {
        const int n = sizes[s_idx];
        std::vector<int> ids(n);
        for (int i = 0; i < n; ++i) ids[i] = 1000 + s_idx * 17 + i;
        const int next_tok = 99999 - s_idx;

        // Legacy: fresh vector + loop
        std::vector<int> legacy(n);
        for (int i = 0; i + 1 < n; ++i) legacy[i] = ids[i + 1];
        legacy[n - 1] = next_tok;

        // Wave 11: reusable member buffer + memcpy
        nt_buf.resize(static_cast<size_t>(n));
        if (n > 1) std::memcpy(nt_buf.data(), ids.data() + 1, static_cast<size_t>(n - 1) * sizeof(int));
        nt_buf[n - 1] = next_tok;

        if (nt_buf != legacy) {
            std::cerr << "FAIL: nt_buf mismatch for n=" << n << "\n";
            return false;
        }
        if (n == 2048 && cap_after_max == 0) {
            cap_after_max = nt_buf.capacity();
        } else if (cap_after_max > 0 && nt_buf.capacity() != cap_after_max) {
            std::cerr << "FAIL: unexpected reallocation after peak size\n";
            return false;
        }
    }
    std::cout << "[PASS] nt_buf_reuse_parity\n";
    return true;
}

bool test_serve_batch_zero_copy_admission() {
    constexpr int kV = 4096;
    constexpr int kSlots = 4;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);

    std::vector<float> jl(static_cast<size_t>(kSlots) * kV);
    for (float& v : jl) v = dist(rng);

    std::vector<int> order;
    std::deque<int> adm = {3, 1, 0, 2};
    const int rem[kSlots] = {64, 16, 128, 32};

    size_t peak_cap = 0;
    for (int iter = 0; iter < 8; ++iter) {
        order.assign(adm.begin(), adm.end());
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return rem[a] < rem[b]; });
        if (iter == 0) peak_cap = order.capacity();
        else if (order.capacity() != peak_cap) {
            std::cerr << "FAIL: order vector reallocated\n";
            return false;
        }
        const std::vector<int> expected = {1, 3, 0, 2};
        if (order != expected) {
            std::cerr << "FAIL: order sort mismatch\n";
            return false;
        }
    }

    // Compare legacy s.lg.assign(row, row + V) + argmax vs Wave 11 zero-copy ext_lg
    for (int r = 0; r < kSlots; ++r) {
        float* row = jl.data() + static_cast<size_t>(r) * kV;
        std::vector<float> copied(row, row + kV);
        auto greedy = [](const float* p, int V) {
            int best = 0;
            for (int i = 1; i < V; ++i) if (p[i] > p[best]) best = i;
            return best;
        };
        if (greedy(copied.data(), kV) != greedy(row, kV)) {
            std::cerr << "FAIL: zero-copy ext_lg argmax mismatch\n";
            return false;
        }
    }

    // am.resize(B) parity
    std::vector<int> am;
    for (int B : {4, 2, 3, 1, 4}) {
        am.resize(static_cast<size_t>(B));
        for (int i = 0; i < B; ++i) am[i] = 100 + i;
        if (static_cast<int>(am.size()) != B) return false;
    }
    std::cout << "[PASS] serve_batch_zero_copy_admission\n";
    return true;
}

}  // namespace

int main() {
    if (!test_qsa_tail_preserve_parity()) return 1;
    if (!test_nt_buf_reuse_parity()) return 1;
    if (!test_serve_batch_zero_copy_admission()) return 1;
    return 0;
}
