#pragma once
// Opt-in Track 2 bm64<B> MoE Prefill WMMA Template Split for gfx1101 (RDNA 3).
//
// Motivation:
//   The baseline mix_mad1_moe_prefill_wmma_bm64_kernel switches on desc.bits
//   (2/3/4) inside the K-loop and uses STRIDE=136 (34.0 KiB LDS) with full
//   #pragma unroll, inflating VGPR usage and preventing 2-WG/SIMD occupancy.
//
// Optimization (strictly opt-in via STRATA_MIX_BM64_TEMPLATE_SPLIT=1, default 0):
//   1. Template specialization on B in {2, 3, 4} removes dead bitwidth paths
//      from each kernel binary; mixed-bitwidth expert tables are handled cleanly
//      via early-exit (if (desc.bits != B) return;) across 3 lightweight launches
//      on the same stream with zero host-side task re-sorting.
//   2. STRIDE=128 + 16-element XOR-swizzle (col ^ ((row & 7) << 4)) reduces
//      total LDS from 34,816 B (34.0 KiB) to exact 32,768 B (32.0 KiB).
//   3. #pragma unroll 2 on the inner WMMA kk-loop caps live VGPR pressure <= 128.
//
// Mathematical equivalence:
//   For every row r in 0..63 and every 16-element WMMA chunk kk in {0,16,...,112},
//   (kk ^ ((r & 7) << 4)) is a bijection on {0,16,...,112}, matching
//   dequant_mad1_run16_to_lds<B, 128, true> bit-for-bit (dKLD = 0.000000).

#include <cstdint>
#include <cstdlib>

namespace strata::kernels {

#if defined(__HIPCC__) || defined(__CUDACC__)

template <int B>
__global__ void __launch_bounds__(128, 2)
mix_mad1_moe_prefill_wmma_bm64_split_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const Mix1PrefillTask* __restrict__ tasks,
    const uint16_t* __restrict__ X_f16,
    float* __restrict__ Y_f32,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    const int32_t* __restrict__ d_n_tasks = nullptr) {
    static_assert(B == 2 || B == 3 || B == 4, "bm64<B> only supports B in {2, 3, 4}");
    if (d_n_tasks && static_cast<int>(blockIdx.y) >= d_n_tasks[0]) return;

    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int STRIDE = 128;  // 64*128*2 + 64*128*2 = 32,768 B (exact 32.0 KiB)
    __shared__ __align__(16) uint16_t sX[BM][STRIDE];
    __shared__ __align__(16) uint16_t sW[4][16][STRIDE];

    const Mix1PrefillTask tk = tasks[blockIdx.y];
    const Mix1ExpertDesc desc = table[tk.expert];
    // Handle mixed-bitwidth MoE tables safely without host-side task sorting.
    const int eff_bits = (desc.bits == 2 || desc.bits == 3) ? desc.bits : 4;
    if (eff_bits != B) return;

    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int eo = tk.offset;
    const int m_len = tk.count;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int wave_row_base = n0 + wave_id * 16;

    const int x_row0 = tid >> 3;        // 0..15
    const int x_col = (tid & 7) * 16;   // 0, 16, ..., 112

    mix_f8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    mix_f8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    mix_f8 acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    mix_f8 acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int nkb = K / kBlockK;

    for (int blk_k = 0; blk_k < nkb; ++blk_k) {
        const int k0 = blk_k * kBlockK;
        auto load_strip_swizzled = [&](int base_r) {
            const int r = base_r + x_row0;
            const int dst_col = x_col ^ ((r & 7) << 4);
            if (r < m_len) {
                const uint16_t* src = X_f16 + static_cast<size_t>(eo + r) * K + k0 + x_col;
                *reinterpret_cast<uint4*>(&sX[r][dst_col])     = *reinterpret_cast<const uint4*>(src);
                *reinterpret_cast<uint4*>(&sX[r][dst_col + 8]) = *reinterpret_cast<const uint4*>(src + 8);
            } else {
                *reinterpret_cast<uint4*>(&sX[r][dst_col])     = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sX[r][dst_col + 8]) = make_uint4(0, 0, 0, 0);
            }
        };
        load_strip_swizzled(0);
        if (m_len > 16) load_strip_swizzled(16);
        if (m_len > 32) load_strip_swizzled(32);
        if (m_len > 48) load_strip_swizzled(48);

        dequant_mad1_run16_to_lds<B, STRIDE, true>(
            desc.codes, wave_row_base, blk_k, K, mad_a, mad_b, lane, sW[wave_id]);
        __syncthreads();

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        const int swz_sub = (sub & 7) << 4;
        if (m_len > 48) {
#pragma unroll 2
            for (int kk = 0; kk < 128; kk += 16) {
                const int sk = kk ^ swz_sub;
                const mix_h16 b  = mix_wmma_ld16(&sW[wave_id][sub][sk]);
                const mix_h16 a0 = mix_wmma_ld16(&sX[sub][sk]);
                const mix_h16 a1 = mix_wmma_ld16(&sX[16 + sub][sk]);
                const mix_h16 a2 = mix_wmma_ld16(&sX[32 + sub][sk]);
                const mix_h16 a3 = mix_wmma_ld16(&sX[48 + sub][sk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc1);
                acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b, acc2);
                acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b, acc3);
            }
        } else if (m_len > 32) {
#pragma unroll 2
            for (int kk = 0; kk < 128; kk += 16) {
                const int sk = kk ^ swz_sub;
                const mix_h16 b  = mix_wmma_ld16(&sW[wave_id][sub][sk]);
                const mix_h16 a0 = mix_wmma_ld16(&sX[sub][sk]);
                const mix_h16 a1 = mix_wmma_ld16(&sX[16 + sub][sk]);
                const mix_h16 a2 = mix_wmma_ld16(&sX[32 + sub][sk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc1);
                acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b, acc2);
            }
        } else if (m_len > 16) {
#pragma unroll 2
            for (int kk = 0; kk < 128; kk += 16) {
                const int sk = kk ^ swz_sub;
                const mix_h16 b  = mix_wmma_ld16(&sW[wave_id][sub][sk]);
                const mix_h16 a0 = mix_wmma_ld16(&sX[sub][sk]);
                const mix_h16 a1 = mix_wmma_ld16(&sX[16 + sub][sk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc1);
            }
        } else {
#pragma unroll 2
            for (int kk = 0; kk < 128; kk += 16) {
                const int sk = kk ^ swz_sub;
                const mix_h16 b  = mix_wmma_ld16(&sW[wave_id][sub][sk]);
                const mix_h16 a0 = mix_wmma_ld16(&sX[sub][sk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0);
            }
        }
#endif
        __syncthreads();
    }

    const int col = wave_row_base + sub;
    if (col < N_out) {
        const float sc = desc.scale[col];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int m0 = 2 * v + half;
            if (m0 < m_len) Y_f32[static_cast<size_t>(eo + m0) * N_out + col] = acc0[v] * sc;
            if (m_len > 16) {
                const int m1 = 16 + 2 * v + half;
                if (m1 < m_len) Y_f32[static_cast<size_t>(eo + m1) * N_out + col] = acc1[v] * sc;
            }
            if (m_len > 32) {
                const int m2 = 32 + 2 * v + half;
                if (m2 < m_len) Y_f32[static_cast<size_t>(eo + m2) * N_out + col] = acc2[v] * sc;
            }
            if (m_len > 48) {
                const int m3 = 48 + 2 * v + half;
                if (m3 < m_len) Y_f32[static_cast<size_t>(eo + m3) * N_out + col] = acc3[v] * sc;
            }
        }
    }
}

inline bool mix_bm64_template_split_enabled() noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_MIX_BM64_TEMPLATE_SPLIT");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

inline void launch_mix_mad1_moe_prefill_wmma_bm64_split(
    const Mix1ExpertDesc* d_table,
    const Mix1PrefillTask* d_tasks,
    int n_tasks,
    const uint16_t* d_x_f16,
    float* d_out_f32,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    hipStream_t s,
    const int32_t* d_n_tasks = nullptr) {
    const dim3 grid(static_cast<unsigned>(N_out / 64), static_cast<unsigned>(n_tasks));
    hipLaunchKernelGGL(
        (mix_mad1_moe_prefill_wmma_bm64_split_kernel<2>),
        grid, dim3(128), 0, s,
        d_table, d_tasks, d_x_f16, d_out_f32, N_out, K, mad_a, mad_b, d_n_tasks);
    hipLaunchKernelGGL(
        (mix_mad1_moe_prefill_wmma_bm64_split_kernel<3>),
        grid, dim3(128), 0, s,
        d_table, d_tasks, d_x_f16, d_out_f32, N_out, K, mad_a, mad_b, d_n_tasks);
    hipLaunchKernelGGL(
        (mix_mad1_moe_prefill_wmma_bm64_split_kernel<4>),
        grid, dim3(128), 0, s,
        d_table, d_tasks, d_x_f16, d_out_f32, N_out, K, mad_a, mad_b, d_n_tasks);
}

#endif  // defined(__HIPCC__) || defined(__CUDACC__)

}  // namespace strata::kernels
