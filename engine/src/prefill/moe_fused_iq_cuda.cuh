// Modular fragment of src/prefill/moe_fused_iq.cu: RX 7800 XT (gfx1101, ROCm 10.2 / HIP) exclusive stub.
// CUDA sm_75/sm_80/sm_90/sm_120 native_kernel and K-quant lean loaders have been stripped.
// On RX 7800 XT (gfx1101), fused MoE IQ prefill uses native_w11_kernel, native_f16_kernel, and native_h11p_kernel.
#pragma once

template <int NT> using BatchOf = std::conditional_t<NT == THREADS, Batch, WideBatch>;

template <int WT, bool GU, int WW, int NT = THREADS, bool F16 = false>
__global__ void __launch_bounds__(NT)
native_kernel(const BatchOf<NT>, const NativeGeom, const Tables, const uint8_t* __restrict__,
              const int32_t* __restrict__, uint8_t* __restrict__, float* __restrict__) {
    __builtin_trap();
}
