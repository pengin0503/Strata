// Split from engine/src/kernels/cuda/dense_i8_tc.cu: 8-warp K-split decode/verify kernel.
// RX 7800 XT (gfx1101, Wave32, ROCm 10.2 / HIP) EXCLUSIVE:
//   - Dead CUDA sm_75/sm_80 PTX mma.sync.aligned.m16n8k32 / m16n8k16 decode paths stripped
//     (STRATA_DENSE_I8_SM80 == 0; RX 7800 XT uses native RDNA3 rdna_kq_mmvq / rdna_q6k_mmvq / rdna_q80_wmma_mmvq).
//   - Preserves template interface with tuned __launch_bounds__(256, 4).
#pragma once

template <int GTYPE, int NTILES>
__global__ void __launch_bounds__(256, 4) dense_i8_tc_decode_ksplit_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
    (void) weights;
    (void) xq;
    (void) y;
    (void) n_in;
    (void) n_out;
    (void) T;
}
