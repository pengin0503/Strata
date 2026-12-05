#include "strata/kernels/gdn_pairing.hpp"
// Arithmetic adapted from gated_delta_net.cu at pinned llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d. Only state addressing differs:
// each warp owns one Strata (head,column) and retains its four rows in registers.
// Compile with --use_fast_math to match the pinned CUDA implementation.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "strata/kernels/native_gdn.hpp"
#include "strata/core/geometry.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
constexpr int S = 128;
static_assert(S == strata::core::kCompiledGeometry.ssm_state_size, "native_gdn is compiled for core/geometry.hpp");

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffff, value, offset, 32);
    return value;
}

__global__ void __launch_bounds__(128, 2)
step(float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k,
     const float* __restrict__ v, const float* __restrict__ gate, const float* __restrict__ beta,
     float* __restrict__ output, int h_k, int h_v, float scale) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    const int col = blockIdx.z * blockDim.y + threadIdx.y;
    const int q_head = STRATA_GDN_QH(head, h_k, h_v);
    float s_shard[4], k_reg[4], q_reg[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = r * 32 + lane;
        s_shard[r] = state[(size_t(i) * h_v + head) * S + col];
        k_reg[r] = k[q_head * S + i];
        q_reg[r] = q[q_head * S + i];
    }
    const float g_val = expf(gate[head]);
    float kv_shard = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) kv_shard += s_shard[r] * k_reg[r];
    const float kv_col = warp_sum(kv_shard);
    const float delta_col = (v[head * S + col] - g_val * kv_col) * beta[head];
    float attn_partial = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
        attn_partial += s_shard[r] * q_reg[r];
    }
    const float attn_col = warp_sum(attn_partial);
    if (lane == 0) output[head * S + col] = attn_col * scale;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = r * 32 + lane;
        state[(size_t(i) * h_v + head) * S + col] = s_shard[r];
    }
}

// STRATA_GDN_NAN_GUARD=1 / STRATA_GDN_READONLY=1 (opt-in, default OFF):
//   - NAN_GUARD: prevents NaN/Inf state corruption across 256K-512K contexts.
//   - READONLY: computes output without mutating global recurrent state (for Looped K=2 pass-1 stash).
template <bool NAN_GUARD, bool READONLY>
__global__ void __launch_bounds__(128, 2)
step_opt(float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k,
         const float* __restrict__ v, const float* __restrict__ gate, const float* __restrict__ beta,
         float* __restrict__ output, int h_k, int h_v, float scale) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    const int col = blockIdx.z * blockDim.y + threadIdx.y;
    const int q_head = STRATA_GDN_QH(head, h_k, h_v);
    float s_shard[4], k_reg[4], q_reg[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = r * 32 + lane;
        float sv = state[(size_t(i) * h_v + head) * S + col];
        if constexpr (NAN_GUARD) {
            if (!isfinite(sv)) sv = 0.0f;
        }
        s_shard[r] = sv;
        k_reg[r] = k[q_head * S + i];
        q_reg[r] = q[q_head * S + i];
    }
    float g_val = expf(gate[head]);
    if constexpr (NAN_GUARD) {
        if (!isfinite(g_val)) g_val = 0.0f;
    }
    float kv_shard = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) kv_shard += s_shard[r] * k_reg[r];
    const float kv_col = warp_sum(kv_shard);
    float delta_col = (v[head * S + col] - g_val * kv_col) * beta[head];
    if constexpr (NAN_GUARD) {
        if (!isfinite(delta_col)) delta_col = 0.0f;
    }
    float attn_partial = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float sn = g_val * s_shard[r] + k_reg[r] * delta_col;
        if constexpr (NAN_GUARD) {
            if (!isfinite(sn)) sn = 0.0f;
        }
        s_shard[r] = sn;
        attn_partial += s_shard[r] * q_reg[r];
    }
    const float attn_col = warp_sum(attn_partial);
    if (lane == 0) output[head * S + col] = (NAN_GUARD && !isfinite(attn_col)) ? 0.0f : (attn_col * scale);
    if constexpr (!READONLY) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = r * 32 + lane;
            state[(size_t(i) * h_v + head) * S + col] = s_shard[r];
        }
    }
}

bool valid_span(const void* pointer, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(pointer);
    return pointer && address % sizeof(float) == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}

void native_gdn_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_gdn_enabled() { return enabled.load(std::memory_order_relaxed); }

void native_gdn_step(float* state, const float* q, const float* k, const float* v,
                     const float* gate, const float* beta, float* output,
                     const GdnShapes& shape, void* stream) {
    if (!stream || shape.S != S || shape.h_k <= 0 || shape.h_v <= 0 ||
        shape.h_v > 65535 || shape.h_v % shape.h_k != 0)
        throw std::invalid_argument("native GDN requires a stream, S=128 and positive divisible head counts <=65535");
    const size_t state_bytes = size_t(S) * S * size_t(shape.h_v) * sizeof(float);
    const size_t qk_bytes = size_t(S) * size_t(shape.h_k) * sizeof(float);
    const size_t output_bytes = size_t(S) * size_t(shape.h_v) * sizeof(float);
    const size_t head_bytes = size_t(shape.h_v) * sizeof(float);
    if (!valid_span(state, state_bytes) || !valid_span(output, output_bytes) ||
        overlap(state, state_bytes, output, output_bytes))
        throw std::invalid_argument("native GDN requires aligned, disjoint state and output spans");
    const void* inputs[] = {q, k, v, gate, beta};
    const size_t bytes[] = {qk_bytes, qk_bytes, output_bytes, head_bytes, head_bytes};
    for (int i = 0; i < 5; ++i) {
        if (!valid_span(inputs[i], bytes[i]) || overlap(state, state_bytes, inputs[i], bytes[i]) ||
            overlap(output, output_bytes, inputs[i], bytes[i]))
            throw std::invalid_argument("native GDN requires aligned input spans disjoint from state and output");
    }
    const float scale = 1.0f / sqrtf(float(S));
    static const bool nan_guard = [] {
        const char* e = std::getenv("STRATA_GDN_NAN_GUARD");
        return e != nullptr && e[0] == '1';
    }();
    static const bool readonly = [] {
        const char* e = std::getenv("STRATA_GDN_READONLY");
        return e != nullptr && e[0] == '1';
    }();
    const dim3 grid(unsigned(shape.h_v), 1, S / 4);
    const dim3 block(32, 4);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (nan_guard && readonly) {
        step_opt<true, true><<<grid, block, 0, cs>>>(state, q, k, v, gate, beta, output, int(shape.h_k), int(shape.h_v), scale);
    } else if (nan_guard) {
        step_opt<true, false><<<grid, block, 0, cs>>>(state, q, k, v, gate, beta, output, int(shape.h_k), int(shape.h_v), scale);
    } else if (readonly) {
        step_opt<false, true><<<grid, block, 0, cs>>>(state, q, k, v, gate, beta, output, int(shape.h_k), int(shape.h_v), scale);
    } else {
        step<<<grid, block, 0, cs>>>(state, q, k, v, gate, beta, output, int(shape.h_k), int(shape.h_v), scale);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace strata::kernels
