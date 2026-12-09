// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// engine/include/strata/kernels/mix_mad1_gfx1101.hpp
// Opt-in RDNA 3 (gfx1101) Wave32 HIP kernels for MIX1 v1 mix.mad1 (FWHT128 + L=12 trellis).
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Unnormalized 128-point Fast Walsh-Hadamard Transform on a vector x[K] (K % 128 == 0).
/// Matches mix_quant.abi._fwht_rows so (W_rot * F) * x == W_rot * (F * x).
void mix_fwht128_f32(const float* d_x, float* d_x_rot, int K, void* stream);

/// Streaming column-state Wave32 GEMV for MIX1 v1 mix.mad1 (run_rows=256, L=12, g=1).
/// Computes y[N] = (W_rot * x_rot) where x_rot = fwht128(x).
/// - bits: 2, 3, 4, or 5
/// - group_bf16_scale: false => d_scale is float[N] (MoE RowF32);
///                     true  => d_scale is uint16_t[N * (K/128)] (Dense BF16 Group128).
/// - d_y must be zero-initialized before launch (or zeroed by caller).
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

}  // namespace strata::kernels
