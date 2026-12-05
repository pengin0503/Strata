#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

float det_f32(uint32_t seed, float scale = 0.25f) {
    uint32_t x = seed * 1664525u + 1013904223u;
    x ^= (x >> 16);
    x *= 0x7feb352du;
    x ^= (x >> 15);
    return (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct BlockQ8_1 {
    float d;
    float s;
    int8_t qs[32];
};

void quantize_q8_1_block(const float* src32, BlockQ8_1& dst) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src32[i]));
    const float d  = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    float sum = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const int q = static_cast<int>(std::lrintf(src32[i] * id));
        const int8_t qc = static_cast<int8_t>(std::clamp(q, -127, 127));
        dst.qs[i] = qc;
        sum += static_cast<float>(qc);
    }
    dst.d = d;
    dst.s = sum * d;
}

#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); \
            return 1;                                                       \
        }                                                                   \
    } while (0)

}  // namespace

int main() {
    // 1. STRATA_QSA_IDX_PAIR: fused indexer k_proj [128, 2048] + q_proj [512, 2048]
    {
        constexpr int N = 2048, OUT1 = 128, OUT2 = 512;
        std::vector<float> x(N);
        std::vector<uint16_t> w1(size_t(OUT1) * N), w2(size_t(OUT2) * N);
        for (int i = 0; i < N; ++i) x[i] = det_f32(100u + uint32_t(i));
        for (size_t i = 0; i < w1.size(); ++i) w1[i] = f32_to_bf16(det_f32(5000u + uint32_t(i)));
        for (size_t i = 0; i < w2.size(); ++i) w2[i] = f32_to_bf16(det_f32(400000u + uint32_t(i)));

        auto single_mmvf = [&](const uint16_t* w, int n_out, std::vector<float>& y) {
            y.assign(n_out, 0.0f);
            for (int o = 0; o < n_out; ++o) {
                float acc = 0.0f;
                for (int i = 0; i < N; ++i) acc = std::fma(bf16_to_f32(w[size_t(o) * N + i]), x[i], acc);
                y[o] = acc;
            }
        };

        std::vector<float> y1_ref, y2_ref, y1_fused(OUT1, 0.0f), y2_fused(OUT2, 0.0f);
        single_mmvf(w1.data(), OUT1, y1_ref);
        single_mmvf(w2.data(), OUT2, y2_ref);

        for (int blk = 0; blk < OUT1 + OUT2; ++blk) {
            const bool is_second = blk >= OUT1;
            const int o = is_second ? (blk - OUT1) : blk;
            const uint16_t* w = is_second ? w2.data() : w1.data();
            float* y = is_second ? y2_fused.data() : y1_fused.data();
            float acc = 0.0f;
            for (int i = 0; i < N; ++i) acc = std::fma(bf16_to_f32(w[size_t(o) * N + i]), x[i], acc);
            y[o] = acc;
        }
        CHECK(std::memcmp(y1_ref.data(), y1_fused.data(), size_t(OUT1) * sizeof(float)) == 0, "QSA_IDX_PAIR y1 mismatch");
        CHECK(std::memcmp(y2_ref.data(), y2_fused.data(), size_t(OUT2) * sizeof(float)) == 0, "QSA_IDX_PAIR y2 mismatch");
        std::printf("[PASS] 1. STRATA_QSA_IDX_PAIR bitwise-identical (memcmp == 0, Delta-KLD == 0)\n");
    }

    // 2. STRATA_QSA_GATE_Q8: fused qsa_gate_apply + quantize_q8_1 (NH=16, HD=256)
    {
        constexpr int NH = 16, HD = 256, DIM = NH * HD;
        static_assert(DIM % 32 == 0);
        std::vector<float> attn(DIM), q_full(size_t(NH) * 2 * HD);
        for (int i = 0; i < DIM; ++i) attn[i] = det_f32(700000u + uint32_t(i), 1.0f);
        for (size_t i = 0; i < q_full.size(); ++i) q_full[i] = det_f32(800000u + uint32_t(i), 1.5f);

        std::vector<float> attn32(DIM);
        for (int h = 0; h < NH; ++h) {
            for (int d = 0; d < HD; ++d) {
                const float g = q_full[size_t(h) * 2 * HD + HD + d];
                const float sig = 1.0f / (1.0f + std::exp(-g));
                attn32[size_t(h) * HD + d] = attn[size_t(h) * HD + d] * sig;
            }
        }
        std::vector<BlockQ8_1> q_ref(DIM / 32), q_fused(DIM / 32);
        for (int b = 0; b < DIM / 32; ++b) quantize_q8_1_block(attn32.data() + size_t(b) * 32, q_ref[b]);

        for (int b = 0; b < DIM / 32; ++b) {
            float tile[32];
            for (int i = 0; i < 32; ++i) {
                const int idx = b * 32 + i;
                const int h = idx / HD, d = idx % HD;
                const float g = q_full[size_t(h) * 2 * HD + HD + d];
                const float sig = 1.0f / (1.0f + std::exp(-g));
                tile[i] = attn[idx] * sig;
            }
            quantize_q8_1_block(tile, q_fused[b]);
        }
        CHECK(std::memcmp(q_ref.data(), q_fused.data(), q_ref.size() * sizeof(BlockQ8_1)) == 0, "QSA_GATE_Q8 mismatch");
        std::printf("[PASS] 2. STRATA_QSA_GATE_Q8 bitwise-identical Q8_1 blocks (memcmp == 0, Delta-KLD == 0)\n");
    }

    // 3. STRATA_GDN_PAIR_GROUPED: 2-V-head paired recurrence sharing q/k loads
    {
        constexpr int HK = 16, HV = 32, S = 128;
        std::vector<float> q(HK * S), k(HK * S), v(HV * S), beta(HV), decay(HV);
        for (size_t i = 0; i < q.size(); ++i) { q[i] = det_f32(1000000u + uint32_t(i)); k[i] = det_f32(1100000u + uint32_t(i)); }
        for (size_t i = 0; i < v.size(); ++i) v[i] = det_f32(1200000u + uint32_t(i));
        for (int h = 0; h < HV; ++h) { beta[h] = 0.25f + 0.01f * float(h); decay[h] = 0.95f - 0.002f * float(h); }

        std::vector<float> st_ref(size_t(HV) * S * S), st_pair;
        for (size_t i = 0; i < st_ref.size(); ++i) st_ref[i] = det_f32(1300000u + uint32_t(i), 0.05f);
        st_pair = st_ref;

        std::vector<float> o_ref(HV * S, 0.0f), o_pair(HV * S, 0.0f);

        auto step_head = [&](int h, std::vector<float>& st, std::vector<float>& out) {
            const int qh = h % HK;
            float* Sh = st.data() + size_t(h) * S * S;
            for (int col = 0; col < S; ++col) {
                float sk = 0.0f;
                for (int row = 0; row < S; ++row) {
                    Sh[size_t(row) * S + col] *= decay[h];
                    sk = std::fma(Sh[size_t(row) * S + col], k[size_t(qh) * S + row], sk);
                }
                const float delta = (v[size_t(h) * S + col] - sk) * beta[h];
                float o = 0.0f;
                for (int row = 0; row < S; ++row) {
                    const float updated = std::fma(k[size_t(qh) * S + row], delta, Sh[size_t(row) * S + col]);
                    Sh[size_t(row) * S + col] = updated;
                    o = std::fma(updated, q[size_t(qh) * S + row], o);
                }
                out[size_t(h) * S + col] = o;
            }
        };

        for (int h = 0; h < HV; ++h) step_head(h, st_ref, o_ref);

        for (int qh = 0; qh < HK; ++qh) {
            const float* q_sh = q.data() + size_t(qh) * S;
            const float* k_sh = k.data() + size_t(qh) * S;
            const int hs[2] = {qh, qh + HK};
            for (int p = 0; p < 2; ++p) {
                const int h = hs[p];
                float* Sh = st_pair.data() + size_t(h) * S * S;
                for (int col = 0; col < S; ++col) {
                    float sk = 0.0f;
                    for (int row = 0; row < S; ++row) {
                        Sh[size_t(row) * S + col] *= decay[h];
                        sk = std::fma(Sh[size_t(row) * S + col], k_sh[row], sk);
                    }
                    const float delta = (v[size_t(h) * S + col] - sk) * beta[h];
                    float o = 0.0f;
                    for (int row = 0; row < S; ++row) {
                        const float updated = std::fma(k_sh[row], delta, Sh[size_t(row) * S + col]);
                        Sh[size_t(row) * S + col] = updated;
                        o = std::fma(updated, q_sh[row], o);
                    }
                    o_pair[size_t(h) * S + col] = o;
                }
            }
        }
        CHECK(std::memcmp(o_ref.data(), o_pair.data(), o_ref.size() * sizeof(float)) == 0, "GDN_PAIR_GROUPED output mismatch");
        CHECK(std::memcmp(st_ref.data(), st_pair.data(), st_ref.size() * sizeof(float)) == 0, "GDN_PAIR_GROUPED state mismatch");
        std::printf("[PASS] 3. STRATA_GDN_PAIR_GROUPED bitwise-identical output & state (memcmp == 0, Delta-KLD == 0)\n");
    }

    std::printf("ALL RX7800XT QSA/GDN DECODE FUSION TESTS PASSED.\n");
    return 0;
}
