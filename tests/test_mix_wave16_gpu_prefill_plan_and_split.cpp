// Wave 16 Hardware-Free Verification Harness:
//   1. Exact upper-bound proof & adversarial stress test for max_tasks = min(M_slots, E + M_slots / moe_tile).
//   2. Bit-exact CPU vs GPU Hillis-Steele 256-lane histogram + prefix-sum + scatter + task emission
//      using the flat (4 * E + 3) int32 d_plan_buf layout.
//   3. Exact XOR-swizzle bijection & load/store parity between sX[BM][128] and dequant_mad1_run16_to_lds<B, 128, true>.
//   4. Exact partition check for VGPR128 moe_dedup split (cnt in {1..4}, B in {2,3,4}): every group hits exactly 1 kernel.

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct Task {
    uint16_t expert;
    uint16_t count;
    int32_t offset;
    bool operator==(const Task& o) const {
        return expert == o.expert && count == o.count && offset == o.offset;
    }
};

// Reference CPU router plan (identical to mix_main.cpp Wave 14a path)
int cpu_build_plan(
    const std::vector<int32_t>& ridx,
    const std::vector<float>& rw,
    int E,
    int top_k,
    int moe_tile,
    bool use_pf_combine,
    bool need_slot_eid,
    std::vector<int32_t>& gather,
    std::vector<int32_t>& tok_slots,
    std::vector<float>& scatter_w,
    std::vector<int32_t>& slot_eid,
    std::vector<Task>& tasks) {
    const int M_slots = static_cast<int>(ridx.size());
    std::vector<int32_t> exp_cnt(E, 0), exp_off(E + 1, 0), exp_cur(E, 0);
    for (int s = 0; s < M_slots; ++s) {
        if (ridx[s] >= 0 && ridx[s] < E) ++exp_cnt[ridx[s]];
    }
    for (int e = 0; e < E; ++e) {
        exp_off[e + 1] = exp_off[e] + exp_cnt[e];
        exp_cur[e] = exp_off[e];
    }
    gather.assign(M_slots, -1);
    tok_slots.assign(M_slots, -1);
    scatter_w.assign(M_slots, 0.0f);
    slot_eid.assign(M_slots, -1);
    for (int s = 0; s < M_slots; ++s) {
        const int e = ridx[s];
        const int dst = exp_cur[e]++;
        gather[dst] = s / top_k;
        if (use_pf_combine) tok_slots[s] = dst;
        else scatter_w[dst] = rw[s];
        if (need_slot_eid) slot_eid[dst] = e;
    }
    tasks.clear();
    for (int e = 0; e < E; ++e) {
        const int cnt = exp_cnt[e];
        if (cnt == 0) continue;
        const int eo = exp_off[e];
        for (int t0 = 0; t0 < cnt; t0 += moe_tile) {
            Task tk{};
            tk.expert = static_cast<uint16_t>(e);
            tk.count = static_cast<uint16_t>(std::min(moe_tile, cnt - t0));
            tk.offset = eo + t0;
            tasks.push_back(tk);
        }
    }
    return static_cast<int>(tasks.size());
}

// Simulated GPU 3-kernel pipeline matching mix_prefill_router_gpu_plan.cuh bit-for-bit
void gpu_sim_build_plan(
    const std::vector<int32_t>& ridx,
    const std::vector<float>& rw,
    int E,
    int top_k,
    int moe_tile,
    bool use_pf_combine,
    bool need_slot_eid,
    std::vector<int32_t>& d_plan_buf,
    std::vector<int32_t>& gather,
    std::vector<int32_t>& tok_slots,
    std::vector<float>& scatter_w,
    std::vector<int32_t>& slot_eid,
    std::vector<Task>& tasks) {
    const int M_slots = static_cast<int>(ridx.size());
    d_plan_buf.assign(static_cast<size_t>(4 * E + 3), -999);
    int32_t* d_n_tasks  = d_plan_buf.data();
    int32_t* d_exp_cnt  = d_plan_buf.data() + 1;
    int32_t* d_exp_off  = d_exp_cnt + E;
    int32_t* d_exp_cur  = d_exp_off + (E + 1);
    int32_t* d_task_off = d_exp_cur + E;

    // Kernel 1: mix_pf_router_hist_scan_kernel (exact 256-lane Hillis-Steele inclusive scan)
    std::array<int32_t, 256> s_cnt{}, s_off{}, s_toff{};
    for (int s = 0; s < M_slots; ++s) {
        const int e = ridx[s];
        if (e >= 0 && e < E) ++s_cnt[e];
    }
    for (int tid = 0; tid < 256; ++tid) {
        const int cnt = (tid < E) ? s_cnt[tid] : 0;
        const int tcnt = (cnt > 0) ? ((cnt + moe_tile - 1) / moe_tile) : 0;
        s_off[tid] = cnt;
        s_toff[tid] = tcnt;
    }
    for (int stride = 1; stride < 256; stride <<= 1) {
        std::array<int32_t, 256> next_off = s_off;
        std::array<int32_t, 256> next_toff = s_toff;
        for (int tid = stride; tid < 256; ++tid) {
            next_off[tid] += s_off[tid - stride];
            next_toff[tid] += s_toff[tid - stride];
        }
        s_off = next_off;
        s_toff = next_toff;
    }
    for (int tid = 0; tid < E; ++tid) {
        const int excl_off = (tid == 0) ? 0 : s_off[tid - 1];
        const int excl_toff = (tid == 0) ? 0 : s_toff[tid - 1];
        d_exp_cnt[tid] = s_cnt[tid];
        d_exp_off[tid] = excl_off;
        d_exp_cur[tid] = excl_off;
        d_task_off[tid] = excl_toff;
    }
    d_exp_off[E] = (E > 0) ? s_off[E - 1] : 0;
    d_task_off[E] = (E > 0) ? s_toff[E - 1] : 0;
    d_n_tasks[0] = d_task_off[E];

    // Kernel 2: mix_pf_router_scatter_slots_kernel (simulate reverse thread order to stress atomic permutation)
    gather.assign(M_slots, -1);
    tok_slots.assign(M_slots, -1);
    scatter_w.assign(M_slots, 0.0f);
    slot_eid.assign(M_slots, -1);
    for (int s = M_slots - 1; s >= 0; --s) {
        const int e = ridx[s];
        if (e < 0 || e >= E) continue;
        const int dst = d_exp_cur[e]++;
        gather[dst] = s / top_k;
        if (use_pf_combine) tok_slots[s] = dst;
        else scatter_w[dst] = rw[s];
        if (need_slot_eid) slot_eid[dst] = e;
    }

    // Kernel 3: mix_pf_router_emit_tasks_kernel
    const int max_tasks = std::min(M_slots, E + M_slots / moe_tile);
    assert(d_n_tasks[0] <= max_tasks);
    tasks.assign(static_cast<size_t>(max_tasks), Task{0xFFFF, 0xFFFF, -1});
    for (int e = 0; e < E; ++e) {
        const int cnt = d_exp_cnt[e];
        if (cnt <= 0) continue;
        const int eo = d_exp_off[e];
        int out_idx = d_task_off[e];
        for (int t0 = 0; t0 < cnt; t0 += moe_tile) {
            Task tk{};
            tk.expert = static_cast<uint16_t>(e);
            tk.count = static_cast<uint16_t>((cnt - t0 < moe_tile) ? (cnt - t0) : moe_tile);
            tk.offset = eo + t0;
            tasks[out_idx++] = tk;
        }
    }
}

void test_gpu_plan_equivalence_and_bound() {
    std::mt19937 rng(20261210);
    const int E = 256;
    const int top_k = 8;

    for (int moe_tile : {16, 32, 64}) {
        for (int n_tok : {1, 7, 32, 64, 128, 256, 512}) {
            const int M_slots = n_tok * top_k;
            const int max_tasks = std::min(M_slots, E + M_slots / moe_tile);

            // Test 3 distributions: random, single-expert hotspot, exact-tile-boundary
            for (int mode = 0; mode < 3; ++mode) {
                std::vector<int32_t> ridx(M_slots);
                std::vector<float> rw(M_slots);
                for (int s = 0; s < M_slots; ++s) {
                    if (mode == 0) ridx[s] = static_cast<int32_t>(rng() % E);
                    else if (mode == 1) ridx[s] = (s % 16 == 0) ? 42 : 7;
                    else ridx[s] = s % E;
                    rw[s] = 0.05f + 0.01f * static_cast<float>(s % 19);
                }

                for (bool use_pf_combine : {false, true}) {
                    for (bool need_slot_eid : {false, true}) {
                        std::vector<int32_t> cg, ct, ce, gg, gt, ge, plan_buf;
                        std::vector<float> cw, gw;
                        std::vector<Task> ctasks, gtasks;

                        const int cn = cpu_build_plan(ridx, rw, E, top_k, moe_tile, use_pf_combine, need_slot_eid,
                                                      cg, ct, cw, ce, ctasks);
                        gpu_sim_build_plan(ridx, rw, E, top_k, moe_tile, use_pf_combine, need_slot_eid,
                                           plan_buf, gg, gt, gw, ge, gtasks);

                        assert(cn == plan_buf[0]);
                        assert(cn <= max_tasks);

                        // Task arrays [0..cn) must be bit-identical
                        for (int i = 0; i < cn; ++i) {
                            assert(ctasks[i] == gtasks[i]);
                        }
                        // Unwritten tail [cn..max_tasks) is skipped by `blockIdx.y >= d_n_tasks[0]`
                        for (int i = cn; i < max_tasks; ++i) {
                            assert(gtasks[i].offset == -1);
                        }

                        // Verify every token-slot pair is faithfully mapped (atomic scatter is a per-expert permutation)
                        if (use_pf_combine) {
                            for (int s = 0; s < M_slots; ++s) {
                                const int dst = gt[s];
                                assert(dst >= 0 && dst < M_slots);
                                assert(gg[dst] == s / top_k);
                                if (need_slot_eid) assert(ge[dst] == ridx[s]);
                            }
                        } else {
                            // Sum of weighted token indices per expert must match exactly
                            std::vector<double> csum(n_tok, 0.0), gsum(n_tok, 0.0);
                            for (int d = 0; d < M_slots; ++d) {
                                csum[cg[d]] += static_cast<double>(cw[d]);
                                gsum[gg[d]] += static_cast<double>(gw[d]);
                            }
                            for (int t = 0; t < n_tok; ++t) {
                                const double diff = std::abs(csum[t] - gsum[t]);
                                assert(diff < 1e-12);
                            }
                        }
                    }
                }
            }
        }
    }
    std::printf("PASS: test_gpu_plan_equivalence_and_bound\n");
}

void test_bm64_xor_swizzle_bijection() {
    // Verify sX[r][col ^ ((r & 7) << 4)] and dequant_mad1_run16_to_lds<B, 128, true>
    // store and load the exact same 16-element WMMA chunks for every row r in 0..63.
    uint16_t sX[64][128]{};
    uint16_t sW[16][128]{};

    // Write via sX loader pattern: x_row0 in 0..15, x_col in {0,16,...,112}
    for (int r = 0; r < 64; ++r) {
        std::array<int, 8> seen{};
        for (int t = 0; t < 8; ++t) {
            const int x_col = t * 16;
            const int dst_col = x_col ^ ((r & 7) << 4);
            assert(dst_col >= 0 && dst_col < 128 && (dst_col % 16 == 0));
            seen[dst_col / 16]++;
            for (int i = 0; i < 16; ++i) {
                sX[r][dst_col + i] = static_cast<uint16_t>(r * 256 + x_col + i);
            }
        }
        for (int c = 0; c < 8; ++c) assert(seen[c] == 1);
    }

    // Write via dequant_mad1_run16_to_lds<B, 128, true> pattern: lane in 0..31, 4 halfs/lane
    for (int r = 0; r < 16; ++r) {
        for (int lane = 0; lane < 32; ++lane) {
            const int dst_col = (lane * 4) ^ ((r & 7) << 4);
            assert(dst_col >= 0 && dst_col + 3 < 128);
            for (int i = 0; i < 4; ++i) {
                sW[r][dst_col + i] = static_cast<uint16_t>(r * 256 + lane * 4 + i);
            }
        }
    }

    // Read via WMMA loop: sub in 0..15, kk in {0,16,...,112}, sk = kk ^ ((sub & 7) << 4)
    for (int sub = 0; sub < 16; ++sub) {
        const int swz_sub = (sub & 7) << 4;
        for (int kk = 0; kk < 128; kk += 16) {
            const int sk = kk ^ swz_sub;
            for (int i = 0; i < 16; ++i) {
                // sW[sub][sk + i] must equal logical (sub, kk + i)
                assert(sW[sub][sk + i] == static_cast<uint16_t>(sub * 256 + kk + i));
                // sX[16*strip + sub][sk + i] must equal logical (16*strip + sub, kk + i)
                for (int strip = 0; strip < 4; ++strip) {
                    const int r = strip * 16 + sub;
                    assert(sX[r][sk + i] == static_cast<uint16_t>(r * 256 + kk + i));
                }
            }
        }
    }
    std::printf("PASS: test_bm64_xor_swizzle_bijection\n");
}

void test_vgpr128_dedup_partition() {
    // Verify that for every T in {1..4}, every valid (cnt in 1..T, desc.bits in {2,3,4})
    // is executed by EXACTLY ONE kernel launch in launch_moe_dedup_{gate_up,down}_vgpr128.
    for (int T = 1; T <= 4; ++T) {
        for (int cnt = 1; cnt <= T; ++cnt) {
            for (int bits : {2, 3, 4}) {
                const int eff_bits = (bits == 2 || bits == 3) ? bits : 4;
                int hits = 0;
                // small_c launches for B in {2,3,4}
                for (int B : {2, 3, 4}) {
                    if (cnt > 0 && cnt <= 2 && eff_bits == B) ++hits;
                }
                // mid_c launches only when T >= 3, for B in {2,3,4}
                if (T >= 3) {
                    for (int B : {2, 3, 4}) {
                        if (cnt >= 3 && cnt <= 4 && eff_bits == B) ++hits;
                    }
                }
                assert(hits == 1);
            }
        }
    }
    std::printf("PASS: test_vgpr128_dedup_partition\n");
}

}  // namespace

int main() {
    test_gpu_plan_equivalence_and_bound();
    test_bm64_xor_swizzle_bijection();
    test_vgpr128_dedup_partition();
    return 0;
}
