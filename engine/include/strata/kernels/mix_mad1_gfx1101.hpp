// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// engine/include/strata/kernels/mix_mad1_gfx1101.hpp
// Opt-in RDNA 3 (gfx1101) Wave32 HIP kernels for MIX1 v1:
// - FWHT128 vector transform
// - mix.mad1 (u2/u3/u4/u5, L=12, run_rows=256) dense & expert GEMV
// - Batched top-K heterogeneous-bitwidth MoE (gate_up -> fused SwiGLU+FWHT128 -> weighted down)
// - i8 + BF16 Group128 GEMV (lm_head.weight 248320 x 2048)
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Device-side descriptor for one MIX1 v1 mix.mad1 expert matrix (RowF32 scale).
struct Mix1ExpertDesc {
    const uint8_t* codes;  // device pointer to packed uB codes [N, K]
    const float* scale;    // device pointer to float32 row scales [N]
    int32_t bits;          // 2, 3, or 4
    int32_t pad;
};

/// Unnormalized 128-point Fast Walsh-Hadamard Transform on a vector x[K] (K % 128 == 0).
void mix_fwht128_f32(const float* d_x, float* d_x_rot, int K, void* stream);

/// Streaming sub-run parallel Wave32 GEMV for MIX1 v1 mix.mad1 (run_rows=256, L=12, g=1).
void mix_mad1_gemv_f32(
    const uint8_t* d_codes,
    const void* d_scale,
    const float* d_x_rot,
    float* d_y,
    int N,
    int K,
    int bits,
    bool group_bf16_scale,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream);

/// Batched top-K MoE layer for MIX1 v1 (handles mixed u2/u3/u4 experts in one launch per phase):
/// 1) d_x_rot[n_embd] = fwht128(d_x)
/// 2) d_gu[top_k, 2*n_ff] = gate_up(d_x_rot) for d_top_ids[0..top_k-1]
/// 3) d_h_rot[top_k, n_ff] = fwht128(silu(gate) * up)
/// 4) d_out[n_embd] = sum_{s=0..top_k-1} d_top_weights[s] * down(d_h_rot[s])
/// Scratch requirements:
///   d_x_rot : n_embd floats
///   d_gu    : top_k * 2 * n_ff floats
///   d_h_rot : top_k * n_ff floats
void mix_mad1_moe_topk_f32(
    const Mix1ExpertDesc* d_gate_up_table,
    const Mix1ExpertDesc* d_down_table,
    const int32_t* d_top_ids,
    const float* d_top_weights,
    const float* d_x,
    float* d_x_rot,
    float* d_gu,
    float* d_h_rot,
    float* d_out,
    int top_k,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream);

/// Wave32 HIP GEMV for MIX1 v1 i8 + BF16 Group128 scale (e.g., lm_head.weight 248320 x 2048).
void mix_i8_bf16g_gemv_f32(
    const int8_t* d_codes,
    const uint16_t* d_scale_bf16,
    const float* d_x,
    float* d_y,
    int N,
    int K,
    void* stream);

/// Wave32 HIP GEMV for MIX1 v1 plain BF16 matrices (HC down/up/inject, indexer, PLE).
/// Supports arbitrary N >= 1 and K divisible by 4.
void mix_bf16_gemv_f32(
    const uint16_t* d_w_bf16,
    const float* d_x,
    float* d_y,
    int N,
    int K,
    void* stream);

/// Elementwise SwiGLU: out[i] = silu(gate[i]) * up[i].
void mix_swiglu_mul_f32(
    const float* d_gate,
    const float* d_up,
    float* d_out,
    int n,
    void* stream);

/// Add gated shared expert output into routed MoE output:
/// y[i] = routed[i] + sigmoid(sg[0]) * shared[i].
void mix_moe_add_shared_f32(
    const float* d_routed,
    const float* d_shared,
    const float* d_sg,
    float* d_y,
    int n,
    void* stream);

/// Fused routed + gated shared expert merge directly into HC residual streams:
/// h[c*D + d] += (routed[d] + sigmoid(sg[0]) * shared[d]) * 2 * sigmoid(raw[c] / hc).
void mix_moe_add_shared_hc_inject_f32(
    float* d_h,
    const float* d_routed,
    const float* d_shared,
    const float* d_sg,
    const float* d_raw,
    int hc,
    int D,
    void* stream);

/// Fused HC down (BF16 [hc_rank, hc*D]) + silu(t / hc) + optional inject (BF16 [hc, hc*D])
/// in a single Wave32 kernel launch using 128-bit uint4 BF16 loads.
void mix_hc_down_inject_bf16_f32(
    const uint16_t* d_w_down,
    const uint16_t* d_w_inject,
    const float* d_hn,
    float* d_t,
    float* d_raw,
    int hc_rank,
    int hc,
    int D,
    void* stream);

/// Fused HC up (BF16 [hc*D, hc_rank]) + hc_mix (mean_c sigmoid(u[c,d]) * hn[c,d])
/// with LDS-cached t[hc_rank] and single 128-bit uint4 BF16 load per lane (hc_rank == 256).
void mix_hc_up_mix_bf16_f32(
    const uint16_t* d_w_up,
    const float* d_t,
    const float* d_hn,
    float* d_x,
    int hc,
    int D,
    int hc_rank,
    void* stream);

// ---- Batched T-token (T = 1..4) kernels for MTP speculative verify windows ----
// All batched inputs/outputs are row-major [T, dim]. When T == 1, they delegate to the 1-token kernels.

void mix_fwht128_batch_f32(const float* d_x, float* d_x_rot, int T, int K, void* stream);

void mix_mad1_gemv_batch_f32(
    const uint8_t* d_codes,
    const void* d_scale,
    const float* d_x_rot,
    float* d_y,
    int T,
    int N,
    int K,
    int bits,
    bool group_bf16_scale,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream);

void mix_mad1_moe_topk_batch_f32(
    const Mix1ExpertDesc* d_gate_up_table,
    const Mix1ExpertDesc* d_down_table,
    const int32_t* d_top_ids,
    const float* d_top_weights,
    const float* d_x,
    float* d_x_rot,
    float* d_gu,
    float* d_h_rot,
    float* d_out,
    int T,
    int top_k,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream);

void mix_i8_bf16g_gemv_batch_f32(
    const int8_t* d_codes,
    const uint16_t* d_scale_bf16,
    const float* d_x,
    float* d_y,
    int T,
    int N,
    int K,
    void* stream);

void mix_bf16_gemv_batch_f32(
    const uint16_t* d_w_bf16,
    const float* d_x,
    float* d_y,
    int T,
    int N,
    int K,
    void* stream);

void mix_hc_down_inject_bf16_batch_f32(
    const uint16_t* d_w_down,
    const uint16_t* d_w_inject,
    const float* d_hn,
    float* d_t,
    float* d_raw,
    int T,
    int hc_rank,
    int hc,
    int D,
    void* stream);

void mix_hc_up_mix_bf16_batch_f32(
    const uint16_t* d_w_up,
    const float* d_t,
    const float* d_hn,
    float* d_x,
    int T,
    int hc,
    int D,
    int hc_rank,
    void* stream);

void mix_moe_add_shared_hc_inject_batch_f32(
    float* d_h,
    const float* d_routed,
    const float* d_shared,
    const float* d_sg,
    const float* d_raw,
    int T,
    int hc,
    int D,
    void* stream);

/// One deduplicated expert group (16 bytes, single 128-bit load/store).
struct alignas(16) Mix1DedupGroup {
    int32_t eid;
    uint8_t count;
    uint8_t pad[3];
    uint8_t slots[4];
    uint8_t toks[4];
};

/// Device-side plan for deduplicated batched MoE across T <= 4 tokens (M = T * top_k <= 32).
struct Mix1DedupPlan {
    Mix1DedupGroup groups[32];
};

/// Deduplicated batched top-K MoE for T = 2..4 (M = T * top_k <= 32):
/// Deduplicates experts shared across verify tokens so each unique expert's gate_up and down
/// weights are loaded and decoded ONCE, writing per-slot down outputs to d_down_tmp[M, n_embd].
/// Follow with mix_moe_combine_shared_hc_inject_batch_f32 for bit-exact weighted sum + HC inject.
void mix_mad1_moe_topk_dedup_batch_f32(
    const Mix1ExpertDesc* d_gate_up_table,
    const Mix1ExpertDesc* d_down_table,
    const int32_t* d_top_ids,
    const float* d_x,
    float* d_x_rot,
    float* d_gu,
    float* d_h_rot,
    float* d_down_tmp,
    Mix1DedupPlan* d_plan,
    int T,
    int top_k,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream);

/// Fused per-slot weighted MoE combine (bit-exact order 0..top_k-1) + gated shared + HC inject.
void mix_moe_combine_shared_hc_inject_batch_f32(
    float* d_h,
    const float* d_down_tmp,
    const float* d_top_weights,
    const float* d_shared,
    const float* d_sg,
    const float* d_raw,
    int T,
    int top_k,
    int hc,
    int D,
    void* stream);

/// Quantize i8+BF16-Group128 matrix [N, K] on GPU into 4-bit symmetric Group128 [N, K/2] + BF16 scale [N, K/128]
/// for fast MTP speculative draft lm_head (target verification still uses full i8 lm_head -> exact match).
void mix_quantize_i8_to_q4_f32(
    const int8_t* d_i8_codes,
    const uint16_t* d_i8_scale_bf16,
    uint8_t* d_q4_codes,
    uint16_t* d_q4_scale_bf16,
    int N,
    int K,
    void* stream);

/// Wave32 HIP GEMV for 4-bit symmetric Group128 matrix [N, K] (2x lower bandwidth for MTP draft lm_head).
void mix_q4_bf16g_gemv_f32(
    const uint8_t* d_q4_codes,
    const uint16_t* d_q4_scale_bf16,
    const float* d_x,
    float* d_y,
    int N,
    int K,
    void* stream);

/// Broadcast add for MTP: R[t][c][d] = h2[t][c][d] + e2[t][d] (128-bit float4 I/O).
void mix_add_bcast_f32(
    const float* d_h2,
    const float* d_e2,
    float* d_R,
    int T,
    int hc,
    int D,
    void* stream);

}  // namespace strata::kernels
