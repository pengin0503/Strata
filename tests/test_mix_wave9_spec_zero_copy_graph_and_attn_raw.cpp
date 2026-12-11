#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "strata/core/phase_sampling.hpp"

namespace {

struct SpecSampling {
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    uint64_t seed = 0;
    float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
    int pen_last_n = 64, pen_from = -1;
    bool has_penalty() const { return pen_repeat != 1.0f || pen_freq != 0.0f || pen_present != 0.0f; }
};

struct Dist {
    int n = 0;
    int idx[64]{};
    double pr[64]{};
};

// Exact legacy reference from q4_mtp.cu before Wave 9
void legacy_apply_pen(float* lg, int V, const SpecSampling& q, const std::vector<int>& seq, std::vector<int>& scratch) {
    if (q.pen_last_n == 0 || (q.pen_repeat == 1.0f && q.pen_freq == 0.0f && q.pen_present == 0.0f)) return;
    const int n = static_cast<int>(seq.size());
    int lo = q.pen_last_n < 0 ? 0 : std::max(0, n - q.pen_last_n);
    if (q.pen_from >= 0) lo = std::max(lo, std::min(q.pen_from, n));
    scratch.clear();
    for (int i = lo; i < n; ++i) if (seq[i] >= 0 && seq[i] < V) scratch.push_back(seq[i]);
    std::sort(scratch.begin(), scratch.end());
    for (size_t a = 0; a < scratch.size();) {
        size_t b = a;
        while (b < scratch.size() && scratch[b] == scratch[a]) ++b;
        float& x = lg[scratch[a]];
        if (q.pen_repeat != 1.0f) x = x > 0 ? x / q.pen_repeat : x * q.pen_repeat;
        x -= q.pen_freq * static_cast<float>(b - a) + q.pen_present;
        a = b;
    }
}

void legacy_make_dist(const float* lg_in, int V, const SpecSampling& q, const std::vector<int>& seq,
                      std::vector<float>& copy, std::vector<int>& scratch, Dist& d, float eff_temp_override = -1.0f) {
    const float eff_temp = (eff_temp_override >= 0.0f) ? eff_temp_override : q.temperature;
    const float* lg = lg_in;
    if (q.has_penalty() && q.pen_last_n != 0) {
        copy.assign(lg_in, lg_in + V);
        legacy_apply_pen(copy.data(), V, q, seq, scratch);
        lg = copy.data();
    }
    if (eff_temp <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (lg[i] > lg[best]) best = i;
        d.n = 1; d.idx[0] = best; d.pr[0] = 1.0;
        return;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    float val[64]{};
    int n = 0;
    for (int i = 0; i < V; ++i) {
        const float x = lg[i];
        if (n == K && !(x > val[n - 1])) continue;
        int p = n < K ? n++ : n - 1;
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; d.idx[p] = d.idx[p - 1]; --p; }
        val[p] = x;
        d.idx[p] = i;
    }
    double z = 0;
    for (int i = 0; i < n; ++i) { d.pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / eff_temp); z += d.pr[i]; }
    int cut = n;
    if (q.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < n && d.pr[c2] >= q.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    double acc = 0;
    if (q.top_p < 1.0f) for (int i = 0; i < cut; ++i) { acc += d.pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += d.pr[i];
    for (int i = 0; i < cut; ++i) d.pr[i] /= zc;
    d.n = cut;
}

// Wave 9 zero-copy implementation (mirrors q4_mtp.cu)
void wave9_apply_pen_window(float* lg, int V, const SpecSampling& q,
                            const int* seq_data, int seq_n, const int* extra_data, int extra_n,
                            std::vector<int>& scratch) {
    if (q.pen_last_n == 0 || (q.pen_repeat == 1.0f && q.pen_freq == 0.0f && q.pen_present == 0.0f)) return;
    const int total_n = seq_n + extra_n;
    int lo = q.pen_last_n < 0 ? 0 : std::max(0, total_n - q.pen_last_n);
    if (q.pen_from >= 0) lo = std::max(lo, std::min(q.pen_from, total_n));
    scratch.clear();
    for (int i = lo; i < seq_n; ++i) {
        const int tok = seq_data[i];
        if (tok >= 0 && tok < V) scratch.push_back(tok);
    }
    const int extra_lo = std::max(lo, seq_n) - seq_n;
    for (int i = extra_lo; i < extra_n; ++i) {
        const int tok = extra_data[i];
        if (tok >= 0 && tok < V) scratch.push_back(tok);
    }
    std::sort(scratch.begin(), scratch.end());
    for (size_t a = 0; a < scratch.size();) {
        size_t b = a;
        while (b < scratch.size() && scratch[b] == scratch[a]) ++b;
        float& x = lg[scratch[a]];
        if (q.pen_repeat != 1.0f) x = x > 0 ? x / q.pen_repeat : x * q.pen_repeat;
        x -= q.pen_freq * static_cast<float>(b - a) + q.pen_present;
        a = b;
    }
}

void wave9_make_dist_from_logits(const float* lg, int V, const SpecSampling& q, Dist& d, float eff_temp) {
    if (eff_temp <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (lg[i] > lg[best]) best = i;
        d.n = 1; d.idx[0] = best; d.pr[0] = 1.0;
        return;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    float val[64]{};
    int n = 0;
    const int init_n = std::min(K, V);
    for (int i = 0; i < init_n; ++i) {
        const float x = lg[i];
        int p = n++;
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; d.idx[p] = d.idx[p - 1]; --p; }
        val[p] = x;
        d.idx[p] = i;
    }
    if (V > K) {
        float thresh = val[K - 1];
        for (int i = K; i < V; ++i) {
            const float x = lg[i];
            if (!(x > thresh)) continue;
            int p = K - 1;
            while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; d.idx[p] = d.idx[p - 1]; --p; }
            val[p] = x;
            d.idx[p] = i;
            thresh = val[K - 1];
        }
    }
    double z = 0;
    for (int i = 0; i < n; ++i) { d.pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / eff_temp); z += d.pr[i]; }
    int cut = n;
    if (q.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < n && d.pr[c2] >= q.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    double acc = 0;
    if (q.top_p < 1.0f) for (int i = 0; i < cut; ++i) { acc += d.pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += d.pr[i];
    for (int i = 0; i < cut; ++i) d.pr[i] /= zc;
    d.n = cut;
}

void wave9_make_dist_inplace(float* lg_mut, int V, const SpecSampling& q,
                             const int* seq_data, int seq_n, const int* extra_data, int extra_n,
                             std::vector<int>& scratch, Dist& d, float eff_temp_override = -1.0f) {
    const float eff_temp = (eff_temp_override >= 0.0f) ? eff_temp_override : q.temperature;
    if (q.has_penalty() && q.pen_last_n != 0) {
        wave9_apply_pen_window(lg_mut, V, q, seq_data, seq_n, extra_data, extra_n, scratch);
    }
    wave9_make_dist_from_logits(lg_mut, V, q, d, eff_temp);
}

void assert_dist_bit_exact(const Dist& a, const Dist& b) {
    assert(a.n == b.n);
    for (int i = 0; i < a.n; ++i) {
        assert(a.idx[i] == b.idx[i]);
        assert(std::memcmp(&a.pr[i], &b.pr[i], sizeof(double)) == 0);
    }
}

void test_spec_zero_copy_parity() {
    std::mt19937 rng(20261211);
    std::uniform_real_distribution<float> ulog(-8.0f, 8.0f);

    const std::vector<int> vocabs = {16, 64, 512, 4096};
    const std::vector<int> pen_last_ns = {0, 8, 64, -1};
    const std::vector<int> pen_froms = {-1, 0, 50, 99999};
    const std::vector<float> temps = {0.0f, 0.6f, 1.0f};

    std::vector<float> copy;
    std::vector<int> scratch_a, scratch_b;

    for (int V : vocabs) {
        std::vector<float> base_lg(V);
        for (int i = 0; i < V; ++i) base_lg[i] = ulog(rng);
        // Inject ties and NaN to verify exact tie-breaking & NaN safety
        if (V >= 10) {
            base_lg[3] = 7.5f;
            base_lg[7] = 7.5f;
            base_lg[9] = std::numeric_limits<float>::quiet_NaN();
        }

        std::vector<int> seq(120);
        for (int& t : seq) t = static_cast<int>(rng() % (V + 6)) - 3; // includes out-of-range tokens
        std::vector<int> drafts = {1, 3, -1, V + 2, 7, 1};

        for (int pen_last_n : pen_last_ns) {
            for (int pen_from : pen_froms) {
                for (float temp : temps) {
                    SpecSampling sp;
                    sp.temperature = temp;
                    sp.top_k = 32;
                    sp.top_p = 0.92f;
                    sp.min_p = 0.05f;
                    sp.pen_repeat = 1.15f;
                    sp.pen_freq = 0.25f;
                    sp.pen_present = 0.10f;
                    sp.pen_last_n = pen_last_n;
                    sp.pen_from = pen_from;

                    for (int extra_n = 0; extra_n <= static_cast<int>(drafts.size()); ++extra_n) {
                        std::vector<int> hist = seq;
                        for (int j = 0; j < extra_n; ++j) hist.push_back(drafts[j]);

                        std::vector<float> lg_mut = base_lg;
                        Dist d_old{}, d_new{};
                        legacy_make_dist(base_lg.data(), V, sp, hist, copy, scratch_a, d_old);
                        wave9_make_dist_inplace(lg_mut.data(), V, sp,
                                                seq.data(), static_cast<int>(seq.size()),
                                                drafts.data(), extra_n, scratch_b, d_new);
                        assert_dist_bit_exact(d_old, d_new);
                    }
                }
            }
        }
    }
    std::printf("[PASS] test_spec_zero_copy_parity\n");
}

void test_incremental_phase_sampling_parity() {
    using strata::core::PhaseSamplingState;
    constexpr int kThinkStart = 248068;
    constexpr int kThinkEnd = 248069;

    std::vector<int> seq = {10, 20, kThinkStart, 30, 40, kThinkEnd, 50, kThinkStart, 60};
    PhaseSamplingState inc = PhaseSamplingState::from_params(0.9f, 0.6f, 0.7f, kThinkStart, kThinkEnd);
    inc.init_from_prompt(seq);

    // Simulate 5 speculative rounds with accepted drafts + final next_tok crossing <think> and </think>
    struct Round {
        std::vector<int> accepted_drafts;
        int next_tok;
    };
    const std::vector<Round> rounds = {
        {{100, 101}, kThinkEnd},
        {{200}, 201},
        {{kThinkStart, 300, kThinkEnd}, 301},
        {{}, kThinkStart},
        {{400, 401, 402}, 403},
    };

    for (const auto& r : rounds) {
        // Legacy re-inits from seq at round start
        PhaseSamplingState leg = PhaseSamplingState::from_params(0.9f, 0.6f, 0.7f, kThinkStart, kThinkEnd);
        leg.init_from_prompt(seq);

        for (int d : r.accepted_drafts) {
            assert(inc.effective_temp(0.7f) == leg.effective_temp(0.7f));
            assert(inc.in_think == leg.in_think);
            inc.observe_token(d);
            leg.observe_token(d);
        }
        // Bonus or rejection row
        assert(inc.effective_temp(0.7f) == leg.effective_temp(0.7f));
        assert(inc.in_think == leg.in_think);

        // Commit round tokens
        inc.observe_token(r.next_tok);
        for (int d : r.accepted_drafts) seq.push_back(d);
        seq.push_back(r.next_tok);
    }

    // Final state must match fresh init_from_prompt(seq)
    PhaseSamplingState fresh = PhaseSamplingState::from_params(0.9f, 0.6f, 0.7f, kThinkStart, kThinkEnd);
    fresh.init_from_prompt(seq);
    assert(inc.in_think == fresh.in_think);
    assert(inc.effective_temp(0.7f) == fresh.effective_temp(0.7f));
    std::printf("[PASS] test_incremental_phase_sampling_parity\n");
}

void test_graph_segment_range_parity() {
    struct LayerMeta {
        bool is_full = false;
        bool has_ple = false;
    };
    // 40-layer hybrid topology (every 4th layer full attn, PLE on layers 0, 10, 20, 30)
    std::vector<LayerMeta> layers(40);
    for (int i = 0; i < 40; ++i) {
        layers[i].is_full = ((i % 4) == 3);
        layers[i].has_ple = ((i % 10) == 0);
    }

    for (bool attn_in_graph : {false, true}) {
        for (bool has_ple_engine : {false, true}) {
            std::vector<std::vector<int>> old_segs;
            {
                int il = 0;
                bool carry_sub1 = false;
                while (il < 40) {
                    const bool carry = carry_sub1;
                    int stop_attn = -1;
                    std::vector<int> layers_here;
                    for (int l = il; l < 40; ++l) {
                        layers_here.push_back(l);
                        if (!attn_in_graph && layers[l].is_full && !(l == il && carry)) { stop_attn = l; break; }
                        if (l + 1 < 40 && layers[l + 1].has_ple && has_ple_engine) break;
                    }
                    old_segs.push_back(layers_here);
                    if (stop_attn >= 0) { carry_sub1 = true; il = stop_attn; }
                    else { carry_sub1 = false; il = layers_here.back() + 1; }
                }
            }

            std::vector<std::vector<int>> new_segs;
            {
                int il = 0;
                bool carry_sub1 = false;
                while (il < 40) {
                    const int il0 = il;
                    const bool carry = carry_sub1;
                    int stop_attn = -1;
                    int il_end = il0;
                    for (int l = il0; l < 40; ++l) {
                        il_end = l;
                        if (!attn_in_graph && layers[l].is_full && !(l == il0 && carry)) { stop_attn = l; break; }
                        if (l + 1 < 40 && layers[l + 1].has_ple && has_ple_engine) break;
                    }
                    std::vector<int> seg;
                    for (int l = il0; l <= il_end; ++l) seg.push_back(l);
                    new_segs.push_back(seg);
                    if (stop_attn >= 0) { carry_sub1 = true; il = stop_attn; }
                    else { carry_sub1 = false; il = il_end + 1; }
                }
            }
            assert(old_segs == new_segs);
        }
    }
    std::printf("[PASS] test_graph_segment_range_parity\n");
}

void bench_spec_zero_copy() {
    constexpr int V = 248320;
    constexpr int kSeqLen = 16384;
    constexpr int kRows = 5;
    constexpr int kIters = 100;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> ulog(-6.0f, 6.0f);
    std::vector<float> win_base(static_cast<size_t>(kRows) * V);
    for (float& x : win_base) x = ulog(rng);

    std::vector<int> seq(kSeqLen);
    for (int& t : seq) t = static_cast<int>(rng() % V);
    int drafts[kRows] = {10, 20, 30, 40, 50};

    SpecSampling sp;
    sp.temperature = 0.7f;
    sp.top_k = 64;
    sp.top_p = 0.95f;
    sp.min_p = 0.05f;
    sp.pen_repeat = 1.1f;
    sp.pen_freq = 0.1f;
    sp.pen_present = 0.1f;
    sp.pen_last_n = 64;

    std::vector<float> copy;
    std::vector<int> scratch, hist;
    Dist d{};
    volatile double sink = 0.0;

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        hist = seq;
        for (int r = 0; r < kRows; ++r) {
            legacy_make_dist(win_base.data() + static_cast<size_t>(r) * V, V, sp, hist, copy, scratch, d);
            sink += d.pr[0];
            hist.push_back(drafts[r]);
        }
    }
    auto t1 = std::chrono::steady_clock::now();

    std::vector<float> win_work = win_base;
    auto t2 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        // Note: in real decode, win_lg is freshly filled by GPU D2H once per round, so in-place mutates fresh rows.
        for (int r = 0; r < kRows; ++r) {
            wave9_make_dist_inplace(win_work.data() + static_cast<size_t>(r) * V, V, sp,
                                    seq.data(), static_cast<int>(seq.size()), drafts, r, scratch, d);
            sink += d.pr[0];
        }
    }
    auto t3 = std::chrono::steady_clock::now();

    const double old_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
    const double new_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / kIters;
    std::printf("[BENCH] spec_round (V=%d, seq=%d, rows=%d, pen_last_n=64): old=%.1f us -> new=%.1f us (%.2fx) sink=%.1f\n",
                V, kSeqLen, kRows, old_us, new_us, old_us / std::max(1e-9, new_us), static_cast<double>(sink));
}

}  // namespace

int main() {
    test_spec_zero_copy_parity();
    test_incremental_phase_sampling_parity();
    test_graph_segment_range_parity();
    bench_spec_zero_copy();
    return 0;
}
