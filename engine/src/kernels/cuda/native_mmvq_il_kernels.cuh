// Split from native_mmvq.cu: interleaved-activation (IL) traits, kernels, and Q8_1 interleave/quantize.
// RX 7800 XT (gfx1101, Wave32, ROCm 10.2 / HIP) EXCLUSIVE:
//   - Dead CUDA-only (#if !defined(__HIPCC__)) sm_60/sm_70/sm_75/sm_80/sm_86/sm_89/sm_120 interleaved-activation
//     kernels (IlIQ4XS, IlQ4K, IlQ5K, IlQ3K, IlQ6K, native_mmvq_il_pf_kernel, native_mmvq_il_kernel,
//     native_q8_1_interleave_kernel, native_quantize_q8_1_il_kernel) stripped.
//   - RX 7800 XT uses native RDNA3 Wave32 MMVQ / rdna_kq_mmvq / rdna_q6k_mmvq / rdna_q80_wmma_mmvq paths;
//     public HIP stubs for native_mmvq_il* remain in native_mmvq_il_tables.cuh.
#pragma once
