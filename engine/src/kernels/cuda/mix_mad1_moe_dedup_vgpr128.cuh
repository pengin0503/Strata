#pragma once
// Opt-in Wave 3 Decode moe_dedup_gate_up / moe_dedup_down <= 128 VGPR Split (gfx1101).
//
// Motivation:
//   The baseline moe_dedup_gate_up_batch_kernel<MAX_C> and moe_dedup_down_batch_kernel<MAX_C>
//   instantiate all cnt in {1..MAX_C} x all bitwidths B in {2,3,4} inside ONE kernel
//   (up to 15 dispatch_dedup_bits instantiations) AND allocate smem16 + smem8 simultaneously.
//   On gfx1101 (RDNA 3), this pushes MAX_C=4/5 kernels past 128 VGPRs, dropping occupancy.
//
// Optimization (strictly opt-in via STRATA_MIX_MOE_DEDUP_VGPR128=1, default 0):
//   1. Unify smem16 and smem8 into a shared union (cnt <= 2 and cnt >= 3 are mutually exclusive).
//   2. Split small-count (cnt in {1, 2}) and mid-count (cnt in {3, 4}) into separate
//      template kernels specialized on B in {2, 3, 4} -> 1-2 instantiations per binary
//      instead of 15, keeping live VGPRs <= 128 (4 waves/SIMD) for current & future MoE models.

#include <cstdint>
#include <cstdlib>

namespace strata::kernels {

#if defined(__HIPCC__) || defined(__CUDACC__)

template <int NUM_WAVES, int MAX_C>
union MoeDedupSharedUnion {
    float smem16[NUM_WAVES][16][2];
    float smem8[NUM_WAVES][8][MAX_C >= 3 ? MAX_C : 1];
};

template <int B, bool USE_DPP = false>
__global__ void __launch_bounds__(128, 4)
moe_dedup_gate_up_small_c_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const Mix1DedupPlan* __restrict__ plan,
    const float* __restrict__ x_rot,
    float* __restrict__ d_gu,
    int n_out,
    int n_embd,
    uint32_t mad_a,
    uint32_t mad_b) {
    static_assert(B == 2 || B == 3 || B == 4, "B must be 2, 3, or 4");
    const int g = static_cast<int>(blockIdx.y);
    const Mix1DedupGroup grp = plan->groups[g];
    const int cnt = static_cast<int>(grp.count);
    if (cnt <= 0 || cnt > 2) return;

    const Mix1ExpertDesc desc = table[grp.eid];
    const int eff_bits = (desc.bits == 2 || desc.bits == 3) ? desc.bits : 4;
    if (eff_bits != B) return;

    __shared__ MoeDedupSharedUnion<4, 2> smem;
    const int chunk_base = static_cast<int>(blockIdx.x) * 16;
    const int tid = threadIdx.x;

    if (cnt == 1) {
        const float* x_ptrs[1] = {x_rot + static_cast<size_t>(grp.toks[0]) * n_embd};
        float out_vals[1];
        mad1_gemv_dedup_chunk<B, 4, 16, 1, 2, USE_DPP>(
            desc.codes, desc.scale, x_ptrs, chunk_base, n_embd, mad_a, mad_b, smem.smem16, out_vals, tid);
        if (tid < 16) {
            d_gu[static_cast<size_t>(grp.slots[0]) * n_out + chunk_base + tid] = out_vals[0];
        }
    } else {
        const float* x_ptrs[2] = {
            x_rot + static_cast<size_t>(grp.toks[0]) * n_embd,
            x_rot + static_cast<size_t>(grp.toks[1]) * n_embd};
        float out_vals[2];
        mad1_gemv_dedup_chunk<B, 4, 16, 2, 2, USE_DPP>(
            desc.codes, desc.scale, x_ptrs, chunk_base, n_embd, mad_a, mad_b, smem.smem16, out_vals, tid);
        if (tid < 16) {
            d_gu[static_cast<size_t>(grp.slots[0]) * n_out + chunk_base + tid] = out_vals[0];
            d_gu[static_cast<size_t>(grp.slots[1]) * n_out + chunk_base + tid] = out_vals[1];
        }
    }
}

template <int B, bool USE_DPP = false>
__global__ void __launch_bounds__(128, 4)
moe_dedup_gate_up_mid_c_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const Mix1DedupPlan* __restrict__ plan,
    const float* __restrict__ x_rot,
    float* __restrict__ d_gu,
    int n_out,
    int n_embd,
    uint32_t mad_a,
    uint32_t mad_b) {
    static_assert(B == 2 || B == 3 || B == 4, "B must be 2, 3, or 4");
    const int g = static_cast<int>(blockIdx.y);
    const Mix1DedupGroup grp = plan->groups[g];
    const int cnt = static_cast<int>(grp.count);
    if (cnt < 3 || cnt > 4) return;

    const Mix1ExpertDesc desc = table[grp.eid];
    const int eff_bits = (desc.bits == 2 || desc.bits == 3) ? desc.bits : 4;
    if (eff_bits != B) return;

    __shared__ MoeDedupSharedUnion<4, 4> smem;
    const int chunk_base = static_cast<int>(blockIdx.x) * 16;
    const int tid = threadIdx.x;

    if (cnt == 3) {
        const float* x_ptrs[3] = {
            x_rot + static_cast<size_t>(grp.toks[0]) * n_embd,
            x_rot + static_cast<size_t>(grp.toks[1]) * n_embd,
            x_rot + static_cast<size_t>(grp.toks[2]) * n_embd};
        for (int sub = 0; sub < 2; ++sub) {
            float out_vals[3];
            mad1_gemv_dedup_chunk<B, 4, 8, 3, 4, USE_DPP>(
                desc.codes, desc.scale, x_ptrs, chunk_base + sub * 8, n_embd, mad_a, mad_b, smem.smem8, out_vals, tid);
            if (tid < 8) {
                d_gu[static_cast<size_t>(grp.slots[0]) * n_out + chunk_base + sub * 8 + tid] = out_vals[0];
                d_gu[static_cast<size_t>(grp.slots[1]) * n_out + chunk_base + sub * 8 + tid] = out_vals[1];
                d_gu[static_cast<size_t>(grp.slots[2]) * n_out + chunk_base + sub * 8 + tid] = out_vals[2];
            }
            if (sub == 0) __syncthreads();
        }
    } else {
        const float* x_ptrs[4] = {
            x_rot + static_cast<size_t>(grp.toks[0]) * n_embd,
            x_rot + static_cast<size_t>(grp.toks[1]) * n_embd,
            x_rot + static_cast<size_t>(grp.toks[2]) * n_embd,
            x_rot + static_cast<size_t>(grp.toks[3]) * n_embd};
        for (int sub = 0; sub < 2; ++sub) {
            float out_vals[4];
            mad1_gemv_dedup_chunk<B, 4, 8, 4, 4, USE_DPP>(
                desc.codes, desc.scale, x_ptrs, chunk_base + sub * 8, n_embd, mad_a, mad_b, smem.smem8, out_vals, tid);
            if (tid < 8) {
                d_gu[static_cast<size_t>(grp.slots[0]) * n_out + chunk_base + sub * 8 + tid] = out_vals[0];
                d_gu[static_cast<size_t>(grp.slots[1]) * n_out + chunk_base + sub * 8 + tid] = out_vals[1];
                d_gu[static_cast<size_t>(grp.slots[2]) * n_out + chunk_base + sub * 8 + tid] = out_vals[2];
                d_gu[static_cast<size_t>(grp.slots[3]) * n_out + chunk_base + sub * 8 + tid] = out_vals[3];
            }
            if (sub == 0) __syncthreads();
        }
    }
}

inline bool mix_moe_dedup_vgpr128_enabled() noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_MIX_MOE_DEDUP_VGPR128");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

#endif  // defined(__HIPCC__) || defined(__CUDACC__)

}  // namespace strata::kernels
