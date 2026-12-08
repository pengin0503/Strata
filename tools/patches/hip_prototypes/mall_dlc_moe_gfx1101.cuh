// Hardware-free HIP/C++20 prototype: gfx1101 MALL-only dlc bypass for cold
// routed IQ3_XXS MoE expert weights on AMD Radeon RX 7800 XT (gfx1101).
//
// Cache policy on RDNA 3 (gfx1101):
//   - Cold routed MoE weights: buffer_load_b128 ... dlc (glc=0, slc=0, dlc=1)
//     Bypasses the 64 MiB MALL so hot KV cache, GDN recurrent state, shared
//     experts, router weights, and FR-Spec 48K remain pinned in MALL.
//   - Hot tensors: standard MALL-allocating loads (glc=0, slc=0, dlc=0).
//
// Default OFF; opt-in via -DSTRATA_RX7800XT_MALL_DLC_MOE=1.
#pragma once

#ifndef STRATA_MALL_DLC_MOE_GFX1101_CUH
#define STRATA_MALL_DLC_MOE_GFX1101_CUH

#ifndef STRATA_RX7800XT_MALL_DLC_MOE
#define STRATA_RX7800XT_MALL_DLC_MOE 0
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(__CUDACC__)
#include <hip/hip_runtime.h>
#define STRATA_HD __host__ __device__ __forceinline__
#define STRATA_DEV __device__ __forceinline__
#else
#define STRATA_HD inline
#define STRATA_DEV inline
#endif

namespace strata::gfx1101::mall_dlc {

// 1. 16-byte vector & RDNA 3 (gfx1101) Buffer Resource Descriptor (V# SRD)
struct alignas(16) Vec128 {
    uint32_t x = 0, y = 0, z = 0, w = 0;
};
static_assert(sizeof(Vec128) == 16 && alignof(Vec128) == 16, "Vec128 must be 16B aligned");

// RDNA 3 raw V# word3: OOB_SELECT=3 (raw byte range check), FORMAT=32_UINT, non-swizzled.
inline constexpr uint32_t kGfx11RawSrdWord3 = 0x31004000u;
inline constexpr uint32_t kGfx11SrdMaxStride = 0x3FFFu;
inline constexpr uint64_t kGfx11MaxRawBytes = 0xFFFFFFF0ull;
inline constexpr int kWave32Size = 32;

struct alignas(16) BufferSrd {
    uint32_t w[4] = {0u, 0u, 0u, 0u};

    STRATA_HD uint64_t base_address() const noexcept {
        return static_cast<uint64_t>(w[0]) | (static_cast<uint64_t>(w[1] & 0xFFFFu) << 32);
    }
    STRATA_HD uint16_t stride_bytes() const noexcept {
        return static_cast<uint16_t>((w[1] >> 16) & kGfx11SrdMaxStride);
    }
    STRATA_HD uint32_t num_records() const noexcept { return w[2]; }
    STRATA_HD uint32_t flags() const noexcept { return w[3]; }
};
static_assert(sizeof(BufferSrd) == 16 && alignof(BufferSrd) == 16, "BufferSrd must be 16B");

STRATA_HD BufferSrd make_raw_srd(const void* base, std::size_t num_bytes, uint32_t stride = 0u) noexcept {
    BufferSrd srd{};
    srd.w[3] = kGfx11RawSrdWord3;
    if (base == nullptr || num_bytes == 0u) {
        return srd;
    }
    const uint64_t addr = reinterpret_cast<std::uintptr_t>(base);
    const uint32_t clamped_stride = (stride > kGfx11SrdMaxStride) ? kGfx11SrdMaxStride : stride;
    const uint64_t clamped_bytes = (num_bytes > kGfx11MaxRawBytes) ? kGfx11MaxRawBytes : static_cast<uint64_t>(num_bytes);
    srd.w[0] = static_cast<uint32_t>(addr & 0xFFFFFFFFull);
    srd.w[1] = static_cast<uint32_t>((addr >> 32) & 0xFFFFull) | (clamped_stride << 16);
    srd.w[2] = static_cast<uint32_t>(clamped_bytes);
    return srd;
}

STRATA_HD bool srd_in_bounds(const BufferSrd& srd, uint32_t byte_offset, uint32_t width_bytes) noexcept {
    const uint32_t limit = srd.num_records();
    return (byte_offset <= limit) && (width_bytes <= (limit - byte_offset));
}

// 2. Cold vs Hot Tensor Dispatch Policy (64 MiB MALL Protection)
enum class TensorResidencyClass : uint8_t {
    ColdRoutedMoeWeight = 0, // Routed IQ3_XXS MoE expert weights -> dlc bypass
    SharedExpertWeight  = 1, // Hot shared expert -> keep in MALL
    RouterGateWeight    = 2, // Hot MoE router gate -> keep in MALL
    KvCacheState        = 3, // Hot attention KV cache -> keep in MALL
    GdnRecurrentState   = 4, // Hot GDN recurrent state -> keep in MALL
    FrSpecHotBuffer     = 5, // Hot FR-Spec 48K buffer -> keep in MALL
};

enum class LoadCachePolicy : uint8_t {
    MallAllocate  = 0, // glc=0, slc=0, dlc=0
    MallBypassDlc = 1, // glc=0, slc=0, dlc=1 (MALL-only bypass)
};

STRATA_HD constexpr bool default_mall_dlc_enabled() noexcept {
    return STRATA_RX7800XT_MALL_DLC_MOE != 0;
}

STRATA_HD constexpr LoadCachePolicy select_cache_policy(
    TensorResidencyClass cls,
    bool opt_in_enabled = default_mall_dlc_enabled()
) noexcept {
    return (opt_in_enabled && cls == TensorResidencyClass::ColdRoutedMoeWeight)
        ? LoadCachePolicy::MallBypassDlc
        : LoadCachePolicy::MallAllocate;
}

struct LoadPolicyCounters {
    uint64_t mall_alloc_loads = 0;
    uint64_t mall_dlc_loads = 0;
    uint64_t oob_clamped_loads = 0;
};

// 3. buffer_load_b128 (gfx1101 dlc=1 device path + C++20 host fallback)
STRATA_HD Vec128 buffer_load_b128_srd(
    const BufferSrd& srd,
    uint32_t byte_offset,
    LoadCachePolicy policy,
    LoadPolicyCounters* counters = nullptr
) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)counters;
    Vec128 out{};
#if defined(__gfx1101__)
    using i32x4 = uint32_t __attribute__((ext_vector_type(4)));
    i32x4 res_desc = {srd.w[0], srd.w[1], srd.w[2], srd.w[3]};
    i32x4 loaded = {0u, 0u, 0u, 0u};
    if (policy == LoadCachePolicy::MallBypassDlc) {
        // MALL-only bypass: glc=0, slc=0, dlc=1
        asm volatile(
            "buffer_load_b128 %0, %1, %2, 0 offen dlc\n"
            : "=v"(loaded) : "v"(byte_offset), "s"(res_desc) : "memory"
        );
    } else {
        // Normal MALL-allocating load: glc=0, slc=0, dlc=0
        asm volatile(
            "buffer_load_b128 %0, %1, %2, 0 offen\n"
            : "=v"(loaded) : "v"(byte_offset), "s"(res_desc) : "memory"
        );
    }
    out = {loaded[0], loaded[1], loaded[2], loaded[3]};
    return out;
#else
    if (!srd_in_bounds(srd, byte_offset, 16u)) return out;
    const auto* ptr = reinterpret_cast<const uint8_t*>(static_cast<std::uintptr_t>(srd.base_address()));
    std::memcpy(&out, ptr + byte_offset, sizeof(Vec128));
    return out;
#endif
#else
    Vec128 out{};
    if (counters != nullptr) {
        if (policy == LoadCachePolicy::MallBypassDlc) {
            counters->mall_dlc_loads += 1u;
        } else {
            counters->mall_alloc_loads += 1u;
        }
    }
    if (!srd_in_bounds(srd, byte_offset, 16u) || srd.base_address() == 0u) {
        if (counters != nullptr) counters->oob_clamped_loads += 1u;
        return out;
    }
    const auto* ptr = reinterpret_cast<const uint8_t*>(static_cast<std::uintptr_t>(srd.base_address()));
    std::memcpy(&out, ptr + byte_offset, sizeof(Vec128));
    return out;
#endif
}

// 4. 16-byte aligned IQ3_XXS-style 3-bit Super-Block + Wave32 DPP Reduction
inline constexpr int kSuperBlockElems = 256;
inline constexpr int kSubBlocksPerSuper = 8;
inline constexpr int kSubBlockElems = 32;
inline constexpr int kQsBytesPerSuper = (kSuperBlockElems * 3) / 8; // 96B = 6 x Vec128
inline constexpr float kIq3Grid[8] = {-3.5f, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 3.5f};

struct alignas(16) IQ3XxsBlock16B {
    float d = 0.0f;                    // Super-block FP32 scale (4B)
    uint8_t sub_scales[8] = {};        // 4-bit unsigned sub-scale per 32-weight group (8B)
    uint32_t reserved = 0u;            // Alignment pad to 16B header (4B)
    uint8_t qs[kQsBytesPerSuper] = {}; // 256 x 3-bit packed codes = 96B (6 x Vec128)
};
static_assert(sizeof(IQ3XxsBlock16B) == 112 && alignof(IQ3XxsBlock16B) == 16,
              "IQ3XxsBlock16B must be 112B (7 x 16B) and 16B aligned");

STRATA_HD uint32_t extract_3bit_from_96b(const uint32_t words[3], int lane) noexcept {
    const uint32_t bit_pos = static_cast<uint32_t>(lane * 3);
    const uint32_t w_idx = bit_pos >> 5;
    const uint32_t bit_off = bit_pos & 31u;
    if (bit_off <= 29u) {
        return (words[w_idx] >> bit_off) & 7u;
    }
    const uint32_t lo_bits = 32u - bit_off;
    const uint32_t lo = words[w_idx] >> bit_off;
    const uint32_t hi = words[w_idx + 1u] & ((1u << (3u - lo_bits)) - 1u);
    return (lo | (hi << lo_bits)) & 7u;
}

STRATA_HD void pack_iq3_xxs_block(
    IQ3XxsBlock16B& blk,
    float d,
    const uint8_t sub_scales[kSubBlocksPerSuper],
    const uint8_t codes[kSuperBlockElems]
) noexcept {
    blk.d = d;
    blk.reserved = 0u;
    for (int g = 0; g < kSubBlocksPerSuper; ++g) {
        blk.sub_scales[g] = static_cast<uint8_t>(sub_scales[g] & 0x0Fu);
    }
    uint32_t words[24] = {};
    for (int g = 0; g < kSubBlocksPerSuper; ++g) {
        uint32_t* gw = &words[g * 3];
        for (int lane = 0; lane < kSubBlockElems; ++lane) {
            const uint32_t code = static_cast<uint32_t>(codes[g * kSubBlockElems + lane] & 7u);
            const uint32_t bit_pos = static_cast<uint32_t>(lane * 3);
            const uint32_t w_idx = bit_pos >> 5;
            const uint32_t bit_off = bit_pos & 31u;
            gw[w_idx] |= (code << bit_off);
            if (bit_off > 29u) {
                gw[w_idx + 1u] |= (code >> (32u - bit_off));
            }
        }
    }
    std::memcpy(blk.qs, words, sizeof(blk.qs));
}

STRATA_HD float decode_iq3_weight(float d, uint8_t sub_scale_4b, uint32_t code_3b) noexcept {
    return d * static_cast<float>(1u + (sub_scale_4b & 0x0Fu)) * kIq3Grid[code_3b & 7u];
}

STRATA_DEV float wave32_dpp_sum_device(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    val += __shfl_xor(val, 1, kWave32Size);
    val += __shfl_xor(val, 2, kWave32Size);
    val += __shfl_xor(val, 4, kWave32Size);
    val += __shfl_xor(val, 8, kWave32Size);
    val += __shfl_xor(val, 16, kWave32Size);
#endif
    return val;
}

inline float wave32_dpp_sum_host(std::array<float, kWave32Size> lanes) noexcept {
    for (int mask : {1, 2, 4, 8, 16}) {
        std::array<float, kWave32Size> next{};
        for (int i = 0; i < kWave32Size; ++i) {
            next[i] = lanes[i] + lanes[i ^ mask];
        }
        lanes = next;
    }
    return lanes[0];
}

inline float dequant_dot_iq3_xxs_srd_host(
    const IQ3XxsBlock16B* blocks,
    const float* activations,
    std::size_t num_blocks,
    TensorResidencyClass residency_class,
    bool opt_in_dlc = default_mall_dlc_enabled(),
    LoadPolicyCounters* counters = nullptr
) noexcept {
    if (blocks == nullptr || activations == nullptr || num_blocks == 0u) return 0.0f;
    const LoadCachePolicy policy = select_cache_policy(residency_class, opt_in_dlc);
    const BufferSrd srd = make_raw_srd(blocks, num_blocks * sizeof(IQ3XxsBlock16B));
    float total = 0.0f;

    for (std::size_t b = 0; b < num_blocks; ++b) {
        const uint32_t blk_off = static_cast<uint32_t>(b * sizeof(IQ3XxsBlock16B));
        const Vec128 hdr = buffer_load_b128_srd(srd, blk_off, policy, counters);
        float d = 0.0f;
        uint8_t sub_scales[8] = {};
        std::memcpy(&d, &hdr.x, sizeof(float));
        std::memcpy(&sub_scales[0], &hdr.y, 4u);
        std::memcpy(&sub_scales[4], &hdr.z, 4u);

        uint32_t qwords[24] = {};
        for (uint32_t v = 0; v < 6u; ++v) {
            const Vec128 qv = buffer_load_b128_srd(srd, blk_off + 16u + v * 16u, policy, counters);
            qwords[v * 4u + 0u] = qv.x;
            qwords[v * 4u + 1u] = qv.y;
            qwords[v * 4u + 2u] = qv.z;
            qwords[v * 4u + 3u] = qv.w;
        }
        const float* act_blk = activations + b * kSuperBlockElems;
        for (int g = 0; g < kSubBlocksPerSuper; ++g) {
            std::array<float, kWave32Size> lane_acc{};
            for (int lane = 0; lane < kSubBlockElems; ++lane) {
                const uint32_t code = extract_3bit_from_96b(&qwords[g * 3], lane);
                lane_acc[lane] = decode_iq3_weight(d, sub_scales[g], code) * act_blk[g * kSubBlockElems + lane];
            }
            total += wave32_dpp_sum_host(lane_acc);
        }
    }
    return total;
}

#if defined(__HIP_DEVICE_COMPILE__)
// Device kernel prototype: 16B-aligned __shared__ activation staging + SRD dlc cold loads.
extern "C" __global__ void iq3_xxs_moe_dot_gfx1101_kernel(
    const IQ3XxsBlock16B* __restrict__ blocks,
    const float* __restrict__ activations,
    float* __restrict__ out_dot,
    uint32_t num_blocks
) {
    __shared__ __align__(16) float smem_act[kSuperBlockElems];
    const int lane = static_cast<int>(threadIdx.x & (kWave32Size - 1));
    const LoadCachePolicy policy = select_cache_policy(TensorResidencyClass::ColdRoutedMoeWeight);
    const BufferSrd srd = make_raw_srd(blocks, static_cast<std::size_t>(num_blocks) * sizeof(IQ3XxsBlock16B));
    float block_sum = 0.0f;

    for (uint32_t b = 0; b < num_blocks; ++b) {
        for (int idx = lane; idx < kSuperBlockElems; idx += kWave32Size) {
            smem_act[idx] = activations[b * kSuperBlockElems + idx];
        }
        __syncthreads();

        const uint32_t blk_off = b * static_cast<uint32_t>(sizeof(IQ3XxsBlock16B));
        const Vec128 hdr = buffer_load_b128_srd(srd, blk_off, policy);
        float d = 0.0f;
        uint8_t sub_scales[8];
        std::memcpy(&d, &hdr.x, sizeof(float));
        std::memcpy(&sub_scales[0], &hdr.y, 4u);
        std::memcpy(&sub_scales[4], &hdr.z, 4u);

        uint32_t qwords[24];
        for (uint32_t v = 0; v < 6u; ++v) {
            const Vec128 qv = buffer_load_b128_srd(srd, blk_off + 16u + v * 16u, policy);
            qwords[v * 4u + 0u] = qv.x;
            qwords[v * 4u + 1u] = qv.y;
            qwords[v * 4u + 2u] = qv.z;
            qwords[v * 4u + 3u] = qv.w;
        }
        for (int g = 0; g < kSubBlocksPerSuper; ++g) {
            const uint32_t code = extract_3bit_from_96b(&qwords[g * 3], lane);
            const float prod = decode_iq3_weight(d, sub_scales[g], code) * smem_act[g * kSubBlockElems + lane];
            const float group_sum = wave32_dpp_sum_device(prod);
            if (lane == 0) block_sum += group_sum;
        }
        __syncthreads();
    }
    if (lane == 0) out_dot[0] = block_sum;
}
#endif

} // namespace strata::gfx1101::mall_dlc

#endif // STRATA_MALL_DLC_MOE_GFX1101_CUH
