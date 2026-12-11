// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// Behavioral unit test for Wave 14 optimizations:
// - Wave 14a: Coalesced prefill routing D2H + MoE metadata H2D layout and bit-exact scatter/gather equivalence
// - Wave 14b: LoopAdapter::set_flags state machine (zero/one/mixed, rewind, sequence reset, zero-sync fast paths)

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

struct MockPrefillTask {
    uint16_t expert;
    uint16_t count;
    int32_t offset;
};

static size_t align8(size_t x) { return (x + 7u) & ~size_t(7u); }

void test_wave14a_coalesced_prefill_dma_equivalence() {
    constexpr int kTopK = 8;
    constexpr int kNExp = 64;
    constexpr int kMoeTile = 32;

    for (bool use_pf_combine : {false, true}) {
        for (bool need_slot_eid : {false, true}) {
            for (int n : {1, 7, 37, 128}) {
                const int M_slots = n * kTopK;
                const size_t C = 128;

                // Simulate coalesced D2H buffer [ridx (M_slots), rw (M_slots)]
                std::vector<uint32_t> dev_route_d2h(2 * C * kTopK, 0);
                std::vector<uint32_t> host_route_d2h(2 * C * kTopK, 0);
                int* dev_ridx = reinterpret_cast<int*>(dev_route_d2h.data());
                float* dev_rw = reinterpret_cast<float*>(dev_route_d2h.data() + M_slots);

                for (int s = 0; s < M_slots; ++s) {
                    dev_ridx[s] = (s * 17 + 5) % kNExp;
                    dev_rw[s] = static_cast<float>((s % 13) + 1) * 0.0625f;
                }

                // Single coalesced D2H copy
                const size_t route_d2h_bytes =
                    static_cast<size_t>(use_pf_combine ? M_slots : (2 * M_slots)) * sizeof(uint32_t);
                std::memcpy(host_route_d2h.data(), dev_route_d2h.data(), route_d2h_bytes);

                const int32_t* h_ridx_p = reinterpret_cast<const int32_t*>(host_route_d2h.data());
                const float* h_rw_p = reinterpret_cast<const float*>(host_route_d2h.data() + M_slots);

                // Reference legacy outputs
                std::vector<int> exp_cnt_ref(kNExp, 0), exp_off_ref(kNExp + 1, 0), exp_cur_ref(kNExp, 0);
                for (int s = 0; s < M_slots; ++s) ++exp_cnt_ref[h_ridx_p[s]];
                for (int e = 0; e < kNExp; ++e) {
                    exp_off_ref[e + 1] = exp_off_ref[e] + exp_cnt_ref[e];
                    exp_cur_ref[e] = exp_off_ref[e];
                }
                std::vector<int32_t> ref_gather(M_slots), ref_tok_slots(M_slots), ref_slot_eid(M_slots, -1);
                std::vector<float> ref_scatter_w(M_slots, 0.0f);
                for (int s = 0; s < M_slots; ++s) {
                    const int e = h_ridx_p[s];
                    const int dst = exp_cur_ref[e]++;
                    ref_gather[dst] = s / kTopK;
                    ref_tok_slots[s] = dst;
                    if (!use_pf_combine) ref_scatter_w[dst] = h_rw_p[s];
                    if (need_slot_eid) ref_slot_eid[dst] = e;
                }
                std::vector<MockPrefillTask> ref_tasks;
                for (int e = 0; e < kNExp; ++e) {
                    const int cnt = exp_cnt_ref[e];
                    if (cnt == 0) continue;
                    const int eo = exp_off_ref[e];
                    for (int t0 = 0; t0 < cnt; t0 += kMoeTile) {
                        ref_tasks.push_back(MockPrefillTask{
                            static_cast<uint16_t>(e),
                            static_cast<uint16_t>(std::min(kMoeTile, cnt - t0)),
                            eo + t0,
                        });
                    }
                }

                // Coalesced H2D buffer
                const size_t moe_meta_max_bytes =
                    align8(static_cast<size_t>(3) * C * kTopK * sizeof(int32_t)) +
                    (C * kTopK + kNExp) * sizeof(MockPrefillTask);
                std::vector<uint8_t> host_meta(moe_meta_max_bytes, 0xCC);
                std::vector<uint8_t> dev_meta(moe_meta_max_bytes, 0xAA);

                const size_t slot_bytes = static_cast<size_t>(M_slots) * sizeof(int32_t);
                const size_t off_gather = 0;
                const size_t off_second = slot_bytes;
                const size_t off_slot_eid = 2 * slot_bytes;
                const size_t off_tasks = align8(off_slot_eid + (need_slot_eid ? slot_bytes : 0));

                assert((off_tasks & 7u) == 0);

                int32_t* h_gather = reinterpret_cast<int32_t*>(host_meta.data() + off_gather);
                int32_t* h_tok_slots = reinterpret_cast<int32_t*>(host_meta.data() + off_second);
                float* h_scatter_w = reinterpret_cast<float*>(host_meta.data() + off_second);
                int32_t* h_slot_eid = reinterpret_cast<int32_t*>(host_meta.data() + off_slot_eid);
                MockPrefillTask* h_tasks = reinterpret_cast<MockPrefillTask*>(host_meta.data() + off_tasks);

                std::vector<int> exp_cnt(kNExp, 0), exp_off(kNExp + 1, 0), exp_cur(kNExp, 0);
                for (int s = 0; s < M_slots; ++s) ++exp_cnt[h_ridx_p[s]];
                for (int e = 0; e < kNExp; ++e) {
                    exp_off[e + 1] = exp_off[e] + exp_cnt[e];
                    exp_cur[e] = exp_off[e];
                }
                if (use_pf_combine) {
                    for (int tok = 0, s = 0; tok < n; ++tok) {
                        for (int k = 0; k < kTopK; ++k, ++s) {
                            const int e = h_ridx_p[s];
                            const int dst = exp_cur[e]++;
                            h_gather[dst] = tok;
                            h_tok_slots[s] = dst;
                            if (need_slot_eid) h_slot_eid[dst] = e;
                        }
                    }
                } else {
                    for (int tok = 0, s = 0; tok < n; ++tok) {
                        for (int k = 0; k < kTopK; ++k, ++s) {
                            const int e = h_ridx_p[s];
                            const int dst = exp_cur[e]++;
                            h_gather[dst] = tok;
                            h_scatter_w[dst] = h_rw_p[s];
                            if (need_slot_eid) h_slot_eid[dst] = e;
                        }
                    }
                }
                int n_tasks = 0;
                for (int e = 0; e < kNExp; ++e) {
                    const int cnt = exp_cnt[e];
                    if (cnt == 0) continue;
                    const int eo = exp_off[e];
                    for (int t0 = 0; t0 < cnt; t0 += kMoeTile) {
                        h_tasks[n_tasks++] = MockPrefillTask{
                            static_cast<uint16_t>(e),
                            static_cast<uint16_t>(std::min(kMoeTile, cnt - t0)),
                            eo + t0,
                        };
                    }
                }

                // Single coalesced H2D copy
                const size_t meta_bytes = off_tasks + static_cast<size_t>(n_tasks) * sizeof(MockPrefillTask);
                assert(meta_bytes <= moe_meta_max_bytes);
                std::memcpy(dev_meta.data(), host_meta.data(), meta_bytes);

                const int32_t* p_gather = reinterpret_cast<const int32_t*>(dev_meta.data() + off_gather);
                const int32_t* p_tok_slots = reinterpret_cast<const int32_t*>(dev_meta.data() + off_second);
                const float* p_scatter_w = reinterpret_cast<const float*>(dev_meta.data() + off_second);
                const int32_t* p_slot_eid = reinterpret_cast<const int32_t*>(dev_meta.data() + off_slot_eid);
                const MockPrefillTask* p_tasks = reinterpret_cast<const MockPrefillTask*>(dev_meta.data() + off_tasks);

                for (int s = 0; s < M_slots; ++s) {
                    assert(p_gather[s] == ref_gather[s]);
                    if (use_pf_combine) {
                        assert(p_tok_slots[s] == ref_tok_slots[s]);
                    } else {
                        assert(p_scatter_w[s] == ref_scatter_w[s]);
                    }
                    if (need_slot_eid) {
                        assert(p_slot_eid[s] == ref_slot_eid[s]);
                    }
                }
                assert(static_cast<size_t>(n_tasks) == ref_tasks.size());
                for (int i = 0; i < n_tasks; ++i) {
                    assert(p_tasks[i].expert == ref_tasks[i].expert);
                    assert(p_tasks[i].count == ref_tasks[i].count);
                    assert(p_tasks[i].offset == ref_tasks[i].offset);
                }
            }
        }
    }
}

struct MockLoopFlags {
    static constexpr int kThinkEnd = 248069;
    enum FlagState : int { kFlagMixed = 0, kFlagZero = 1, kFlagOne = 2 };

    std::vector<float> d_flag;
    std::vector<float> d_ones;
    std::vector<float> h_flag;
    int64_t close_pos = std::numeric_limits<int64_t>::max();
    FlagState flag_state = kFlagZero;
    int flag_valid_n = 0;

    int memset_calls = 0;
    int d2d_calls = 0;
    int h2d_sync_calls = 0;

    explicit MockLoopFlags(int max_tokens)
        : d_flag(max_tokens, 0.0f),
          d_ones(max_tokens, 1.0f),
          h_flag(max_tokens, 0.0f),
          flag_state(kFlagZero),
          flag_valid_n(max_tokens) {}

    void set_flags(const int* ids, int N, int pos0) {
        if (pos0 == 0 || pos0 <= close_pos) close_pos = std::numeric_limits<int64_t>::max();
        if (close_pos == std::numeric_limits<int64_t>::max()) {
            for (int t = 0; t < N; ++t) {
                if (ids[t] == kThinkEnd) {
                    close_pos = static_cast<int64_t>(pos0) + t;
                    break;
                }
            }
        }
        if (close_pos == std::numeric_limits<int64_t>::max() || static_cast<int64_t>(pos0) + N <= close_pos) {
            if (flag_state == kFlagZero && N <= flag_valid_n) return;
            std::fill_n(d_flag.data(), N, 0.0f);
            ++memset_calls;
            flag_state = kFlagZero;
            flag_valid_n = N;
            return;
        }
        if (static_cast<int64_t>(pos0) >= close_pos) {
            if (flag_state == kFlagOne && N <= flag_valid_n) return;
            std::copy_n(d_ones.data(), N, d_flag.data());
            ++d2d_calls;
            flag_state = kFlagOne;
            flag_valid_n = N;
            return;
        }
        for (int t = 0; t < N; ++t) {
            h_flag[t] = static_cast<int64_t>(pos0) + t >= close_pos ? 1.0f : 0.0f;
        }
        std::copy_n(h_flag.data(), N, d_flag.data());
        ++h2d_sync_calls;
        flag_state = kFlagMixed;
        flag_valid_n = 0;
    }
};

void test_wave14b_loop_set_flags_state_machine() {
    MockLoopFlags lf(64);

    // 1) Prefill chunk without </think>: 0 DMA, 0 sync (initial d_flag is already zeroed)
    std::vector<int> prompt(32, 100);
    lf.set_flags(prompt.data(), 32, 0);
    assert(lf.memset_calls == 0 && lf.d2d_calls == 0 && lf.h2d_sync_calls == 0);
    for (int i = 0; i < 32; ++i) assert(lf.d_flag[i] == 0.0f);

    // 2) 50 thinking decode steps (N=1): 0 DMA, 0 sync
    int tok = 200;
    for (int step = 0; step < 50; ++step) {
        lf.set_flags(&tok, 1, 32 + step);
        assert(lf.d_flag[0] == 0.0f);
    }
    assert(lf.memset_calls == 0 && lf.d2d_calls == 0 && lf.h2d_sync_calls == 0);

    // 3) </think> token arrives at pos 82 (N=1): 1 D2D, 0 sync
    int think_end = MockLoopFlags::kThinkEnd;
    lf.set_flags(&think_end, 1, 82);
    assert(lf.d_flag[0] == 1.0f);
    assert(lf.d2d_calls == 1 && lf.h2d_sync_calls == 0);

    // 4) 50 answer decode steps (N=1): 0 additional DMA, 0 sync
    for (int step = 0; step < 50; ++step) {
        lf.set_flags(&tok, 1, 83 + step);
        assert(lf.d_flag[0] == 1.0f);
    }
    assert(lf.d2d_calls == 1 && lf.h2d_sync_calls == 0);

    // 5) Speculative window N=5 after </think>: expands valid_n from 1 -> 5 via 1 D2D, 0 sync
    int win5[5] = {1, 2, 3, 4, 5};
    lf.set_flags(win5, 5, 133);
    assert(lf.d2d_calls == 2 && lf.h2d_sync_calls == 0);
    for (int i = 0; i < 5; ++i) assert(lf.d_flag[i] == 1.0f);
    // Subsequent N=5 and N=3 windows: 0 DMA, 0 sync
    lf.set_flags(win5, 5, 138);
    lf.set_flags(win5, 3, 143);
    assert(lf.d2d_calls == 2 && lf.h2d_sync_calls == 0);

    // 6) Rewind before close_pos (pos0 = 50 <= 82): resets close_pos and zeros via async memset (0 sync)
    lf.set_flags(win5, 4, 50);
    assert(lf.memset_calls == 1 && lf.h2d_sync_calls == 0);
    for (int i = 0; i < 4; ++i) assert(lf.d_flag[i] == 0.0f);

    // 7) Mixed transition chunk (pos0 = 0, N = 16, </think> at index 7): 1 H2D+sync
    std::vector<int> mixed(16, 42);
    mixed[7] = MockLoopFlags::kThinkEnd;
    lf.set_flags(mixed.data(), 16, 0);
    assert(lf.h2d_sync_calls == 1);
    for (int i = 0; i < 7; ++i) assert(lf.d_flag[i] == 0.0f);
    for (int i = 7; i < 16; ++i) assert(lf.d_flag[i] == 1.0f);

    // 8) Next chunk after mixed (pos0 = 16, N = 8): all-one via 1 D2D, 0 additional sync
    lf.set_flags(mixed.data(), 8, 16);
    assert(lf.d2d_calls == 3 && lf.h2d_sync_calls == 1);
    for (int i = 0; i < 8; ++i) assert(lf.d_flag[i] == 1.0f);
}

}  // namespace

int main() {
    test_wave14a_coalesced_prefill_dma_equivalence();
    test_wave14b_loop_set_flags_state_machine();
    std::printf("PASS: test_mix_wave14_prefill_dma_loop_elastic\n");
    return 0;
}
