// include/strata/core/zero_sync_decode.hpp - Opt-in zero-sync device-side argmax,
// HIP Graph-chained multi-step decode ring buffer, and RX 7800 XT 330 tok/s roofline estimator.
//
// Strictly opt-in via STRATA_ZERO_SYNC_DECODE=1 (default OFF -> zero behavioral change, Delta-KLD=0).
// Guarantees:
//   - Strictly lossless (Delta-KLD = 0): deterministic tie-breaking (smallest token_id wins),
//     strict total order (+inf > finite > -inf > NaN, ties broken by smallest token_id),
//     making 2-stage parallel block reduction 100% bit-exact identical to sequential linear scan.
//   - Zero-sync graph-chained decode: DeviceDecodeRing keeps generated token IDs, cursor, and
//     stop-token halt state entirely in GPU VRAM so a captured HIP Graph can execute N decode steps
//     back-to-back without host CPU stalls between tokens.
//   - Physical roofline observability: Rx7800XtRooflineModel breaks down ms/tok and tok/s across
//     GDDR6 624 GB/s active weight read, DDR5-5600 CPU expert miss stall, kernel launch/sync overhead,
//     and MTP multiplier for Qwen4-35B-A3B.
//
// Header-only, standard C++17 (HIP device kernels compiled under __HIPCC__).
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_ZERO_SYNC_HD __host__ __device__
#else
#define STRATA_ZERO_SYNC_HD
#endif

namespace strata::core {

// ---------------------------------------------------------------------------
// 1. Opt-in environment gate (default OFF -> Delta-KLD = 0)
// ---------------------------------------------------------------------------

inline bool zero_sync_env_truthy(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return false;
    std::string s;
    for (const char* p = v; *p != '\0'; ++p) {
        if (!std::isspace(static_cast<unsigned char>(*p))) {
            s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
        }
    }
    return s == "1" || s == "on" || s == "true" || s == "yes";
}

/// Strictly opt-in gate: returns true ONLY when STRATA_ZERO_SYNC_DECODE is explicitly truthy.
inline bool zero_sync_decode_enabled() noexcept {
    return zero_sync_env_truthy(std::getenv("STRATA_ZERO_SYNC_DECODE"));
}

inline uint32_t zero_sync_ring_size_from_env(uint32_t default_size = 16u) noexcept {
    const char* v = std::getenv("STRATA_ZERO_SYNC_RING_SIZE");
    if (v == nullptr || v[0] == '\0') return default_size;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || parsed <= 0) return default_size;
    if (parsed > 64) return 64u;
    return static_cast<uint32_t>(parsed);
}

struct ZeroSyncDecodeConfig {
    bool enabled = false;
    uint32_t ring_size = 16u;
    uint32_t vocab_size = 248320u;  // Qwen4 default vocabulary size
    uint32_t max_stop_tokens = 16u;

    static ZeroSyncDecodeConfig from_env() noexcept {
        ZeroSyncDecodeConfig cfg;
        cfg.enabled = zero_sync_decode_enabled();
        cfg.ring_size = zero_sync_ring_size_from_env(16u);
        return cfg;
    }
};

// ---------------------------------------------------------------------------
// 2. DeviceDecodeRing: Zero-sync GPU-resident token ring buffer descriptor
// ---------------------------------------------------------------------------

/// Descriptor for a GPU-resident ring buffer used by a captured HIP Graph to chain
/// N decode steps back-to-back without host CPU synchronization between tokens:
///   step s:
///     1. Embedding lookup reads seed_token_id (if s == 0) or d_token_ring[(s - 1) % ring_size].
///     2. Transformer forward + LM head produces logits[0..V-1].
///     3. 2-stage deterministic argmax writes winning token_id -> d_token_ring[s % ring_size].
///     4. O(1) bloom bitmask + exact stop-token check updates d_halted_flag / d_halt_step.
struct DeviceDecodeRing {
    static constexpr uint32_t kDefaultRingSize = 16u;
    static constexpr uint32_t kMaxRingSize = 64u;
    static constexpr uint32_t kMaxStopTokens = 16u;

    // Device-resident (or host-simulated) state pointers
    int32_t* d_token_ring = nullptr;   // [ring_size] generated token IDs
    uint32_t* d_step_cursor = nullptr; // number of valid tokens produced so far [0..ring_size]
    uint32_t* d_halted_flag = nullptr; // 0 = active, 1 = EOS / stop-token reached
    uint32_t* d_halt_step = nullptr;   // 0-based step index where halt triggered (or ring_size)

    uint32_t ring_size = kDefaultRingSize;
    int32_t seed_token_id = -1;

    // Compact 64-bit bloom bitmask for O(1) fast-path rejection + exact stop-token table
    uint64_t stop_token_bloom_mask = 0ULL;
    uint32_t num_stop_tokens = 0u;
    int32_t stop_tokens[kMaxStopTokens] = {};

    bool add_stop_token(int32_t token_id) noexcept {
        if (token_id < 0 || num_stop_tokens >= kMaxStopTokens) return false;
        for (uint32_t i = 0; i < num_stop_tokens; ++i) {
            if (stop_tokens[i] == token_id) return true;
        }
        stop_tokens[num_stop_tokens++] = token_id;
        stop_token_bloom_mask |= (1ULL << (static_cast<uint32_t>(token_id) & 63u));
        return true;
    }

    STRATA_ZERO_SYNC_HD inline bool is_stop_token(int32_t token_id) const noexcept {
        if (token_id < 0 || num_stop_tokens == 0u) return false;
        const uint64_t bit = 1ULL << (static_cast<uint32_t>(token_id) & 63u);
        if ((stop_token_bloom_mask & bit) == 0ULL) return false;
        for (uint32_t i = 0u; i < num_stop_tokens; ++i) {
            if (stop_tokens[i] == token_id) return true;
        }
        return false;
    }

    /// Returns the token ID consumed by embedding lookup at decode step `step`.
    STRATA_ZERO_SYNC_HD inline int32_t input_token_for_step(uint32_t step) const noexcept {
        if (step == 0u || d_token_ring == nullptr || ring_size == 0u) {
            return seed_token_id;
        }
        return d_token_ring[(step - 1u) % ring_size];
    }

    /// Commits a device-side argmax token at `step`. If already halted from an earlier
    /// step in the graph chain, this is a safe no-op so trailing graph nodes do not corrupt
    /// the ring buffer or overwrite the halt step.
    STRATA_ZERO_SYNC_HD inline bool commit_step(uint32_t step, int32_t token_id) const noexcept {
        if (d_token_ring == nullptr || d_step_cursor == nullptr ||
            d_halted_flag == nullptr || d_halt_step == nullptr || ring_size == 0u) {
            return false;
        }
        if (*d_halted_flag != 0u) {
            return false;
        }
        d_token_ring[step % ring_size] = token_id;
        *d_step_cursor = step + 1u;
        if (is_stop_token(token_id)) {
            *d_halted_flag = 1u;
            *d_halt_step = step;
        }
        return true;
    }
};

/// Host-side backing store for testing and simulating a DeviceDecodeRing without a GPU.
struct HostSimulatedDecodeRing {
    std::vector<int32_t> token_ring;
    uint32_t step_cursor = 0u;
    uint32_t halted_flag = 0u;
    uint32_t halt_step = DeviceDecodeRing::kDefaultRingSize;
    DeviceDecodeRing desc{};

    explicit HostSimulatedDecodeRing(uint32_t ring_size = DeviceDecodeRing::kDefaultRingSize,
                                     int32_t seed_token = -1)
        : token_ring(ring_size, -1),
          step_cursor(0u),
          halted_flag(0u),
          halt_step(ring_size) {
        rebind(ring_size, seed_token);
    }

    void rebind(uint32_t ring_size, int32_t seed_token) {
        token_ring.assign(ring_size, -1);
        step_cursor = 0u;
        halted_flag = 0u;
        halt_step = ring_size;
        desc.d_token_ring = token_ring.data();
        desc.d_step_cursor = &step_cursor;
        desc.d_halted_flag = &halted_flag;
        desc.d_halt_step = &halt_step;
        desc.ring_size = ring_size;
        desc.seed_token_id = seed_token;
    }

    void reset(int32_t new_seed_token) {
        std::fill(token_ring.begin(), token_ring.end(), -1);
        step_cursor = 0u;
        halted_flag = 0u;
        halt_step = desc.ring_size;
        desc.seed_token_id = new_seed_token;
    }
};

// ---------------------------------------------------------------------------
// 3. Deterministic 2-stage block-reduce argmax (smallest token_id wins)
// ---------------------------------------------------------------------------

struct ArgmaxPair {
    float val;
    int32_t idx;
};

STRATA_ZERO_SYNC_HD inline bool argmax_isnan(float x) noexcept {
#if defined(__HIPCC__)
    return ::isnan(x) != 0;
#else
    return std::isnan(x);
#endif
}

/// Strict total order on valid pairs (idx >= 0):
///   +inf > finite > -inf > NaN, and exact ties (including -inf/-inf, NaN/NaN, -0/+0)
///   are broken deterministically by smallest token_id (`cand.idx < best.idx`).
/// Because this defines a strict total order, `argmax_reduce_op` is strictly associative
/// and commutative across any parallel tree reduction topology.
STRATA_ZERO_SYNC_HD inline bool argmax_is_better(const ArgmaxPair& cand,
                                                 const ArgmaxPair& best) noexcept {
    if (cand.idx < 0) return false;
    if (best.idx < 0) return true;

    const bool cand_nan = argmax_isnan(cand.val);
    const bool best_nan = argmax_isnan(best.val);
    if (cand_nan && best_nan) return cand.idx < best.idx;
    if (cand_nan) return false;
    if (best_nan) return true;

    if (cand.val > best.val) return true;
    if (cand.val < best.val) return false;
    return cand.idx < best.idx;
}

STRATA_ZERO_SYNC_HD inline ArgmaxPair argmax_reduce_op(const ArgmaxPair& a,
                                                       const ArgmaxPair& b) noexcept {
    return argmax_is_better(a, b) ? a : b;
}

STRATA_ZERO_SYNC_HD inline ArgmaxPair argmax_identity() noexcept {
    return ArgmaxPair{-std::numeric_limits<float>::infinity(), -1};
}

/// Bit-exact sequential linear-scan reference argmax (Delta-KLD = 0 oracle).
inline ArgmaxPair deterministic_argmax_ref(const float* logits, uint32_t vocab_size) noexcept {
    if (logits == nullptr || vocab_size == 0u) return argmax_identity();
    ArgmaxPair best{logits[0], 0};
    for (uint32_t i = 1u; i < vocab_size; ++i) {
        const ArgmaxPair cand{logits[i], static_cast<int32_t>(i)};
        if (argmax_is_better(cand, best)) {
            best = cand;
        }
    }
    return best;
}

/// Bit-exact CPU simulation of the 2-stage block-reduce HIP kernel
/// (Stage 1: grid-stride per thread + binary tree block reduction -> Stage 2: final tree reduction).
inline ArgmaxPair deterministic_argmax_2stage_sim(const float* logits,
                                                  uint32_t vocab_size,
                                                  uint32_t block_size = 256u,
                                                  uint32_t num_blocks = 256u) {
    if (logits == nullptr || vocab_size == 0u || block_size == 0u || num_blocks == 0u) {
        return argmax_identity();
    }

    // Clamp num_blocks to at most ceil(vocab_size / block_size)
    const uint32_t max_useful_blocks = (vocab_size + block_size - 1u) / block_size;
    const uint32_t active_blocks = std::min(num_blocks, max_useful_blocks);
    const uint32_t total_threads = active_blocks * block_size;

    // Stage 1: Each block reduces its strided slice into one partial ArgmaxPair
    std::vector<ArgmaxPair> block_partials(active_blocks, argmax_identity());
    std::vector<ArgmaxPair> smem(block_size, argmax_identity());

    for (uint32_t b = 0u; b < active_blocks; ++b) {
        for (uint32_t tid = 0u; tid < block_size; ++tid) {
            ArgmaxPair local = argmax_identity();
            for (uint32_t idx = b * block_size + tid; idx < vocab_size; idx += total_threads) {
                local = argmax_reduce_op(local, ArgmaxPair{logits[idx], static_cast<int32_t>(idx)});
            }
            smem[tid] = local;
        }
        // Binary tree reduction in shared memory
        for (uint32_t stride = block_size / 2u; stride > 0u; stride >>= 1u) {
            for (uint32_t tid = 0u; tid < stride; ++tid) {
                smem[tid] = argmax_reduce_op(smem[tid], smem[tid + stride]);
            }
        }
        // Handle non-power-of-two block_size tail if ever passed
        if ((block_size & (block_size - 1u)) != 0u) {
            ArgmaxPair acc = argmax_identity();
            for (uint32_t tid = 0u; tid < block_size; ++tid) {
                acc = argmax_reduce_op(acc, smem[tid]);
            }
            block_partials[b] = acc;
        } else {
            block_partials[b] = smem[0];
        }
    }

    // Stage 2: Single-block binary tree reduction over block_partials
    uint32_t n = active_blocks;
    while (n > 1u) {
        const uint32_t half = n / 2u;
        for (uint32_t i = 0u; i < half; ++i) {
            block_partials[i] = argmax_reduce_op(block_partials[i], block_partials[i + half]);
        }
        if ((n & 1u) != 0u) {
            block_partials[half] = block_partials[n - 1u];
            n = half + 1u;
        } else {
            n = half;
        }
    }
    return block_partials[0];
}

#if defined(__HIPCC__)
constexpr uint32_t kZeroSyncArgmaxBlockSize = 256u;

__global__ void zero_sync_argmax_stage1_kernel(const float* __restrict__ logits,
                                               uint32_t vocab_size,
                                               ArgmaxPair* __restrict__ block_partials) {
    __shared__ ArgmaxPair smem[kZeroSyncArgmaxBlockSize];

    const uint32_t tid = threadIdx.x;
    const uint32_t bid = blockIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    ArgmaxPair local = argmax_identity();
    for (uint32_t idx = bid * blockDim.x + tid; idx < vocab_size; idx += stride) {
        local = argmax_reduce_op(local, ArgmaxPair{logits[idx], static_cast<int32_t>(idx)});
    }
    smem[tid] = local;
    __syncthreads();

    for (uint32_t s = kZeroSyncArgmaxBlockSize / 2u; s > 0u; s >>= 1u) {
        if (tid < s) {
            smem[tid] = argmax_reduce_op(smem[tid], smem[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0u) {
        block_partials[bid] = smem[0];
    }
}

__global__ void zero_sync_argmax_stage2_kernel(const ArgmaxPair* __restrict__ block_partials,
                                               uint32_t num_blocks,
                                               DeviceDecodeRing ring,
                                               uint32_t step) {
    __shared__ ArgmaxPair smem[kZeroSyncArgmaxBlockSize];

    const uint32_t tid = threadIdx.x;
    ArgmaxPair local = argmax_identity();
    for (uint32_t i = tid; i < num_blocks; i += blockDim.x) {
        local = argmax_reduce_op(local, block_partials[i]);
    }
    smem[tid] = local;
    __syncthreads();

    for (uint32_t s = kZeroSyncArgmaxBlockSize / 2u; s > 0u; s >>= 1u) {
        if (tid < s) {
            smem[tid] = argmax_reduce_op(smem[tid], smem[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0u && smem[0].idx >= 0) {
        ring.commit_step(step, smem[0].idx);
    }
}

inline hipError_t launch_zero_sync_argmax_step(const float* d_logits,
                                               uint32_t vocab_size,
                                               ArgmaxPair* d_block_partials,
                                               uint32_t max_blocks,
                                               const DeviceDecodeRing& ring,
                                               uint32_t step,
                                               hipStream_t stream) {
    if (d_logits == nullptr || d_block_partials == nullptr || vocab_size == 0u || max_blocks == 0u) {
        return hipErrorInvalidValue;
    }
    const uint32_t needed_blocks = (vocab_size + kZeroSyncArgmaxBlockSize - 1u) / kZeroSyncArgmaxBlockSize;
    const uint32_t grid_blocks = needed_blocks < max_blocks ? needed_blocks : max_blocks;

    hipLaunchKernelGGL(zero_sync_argmax_stage1_kernel,
                       dim3(grid_blocks),
                       dim3(kZeroSyncArgmaxBlockSize),
                       0,
                       stream,
                       d_logits,
                       vocab_size,
                       d_block_partials);
    hipLaunchKernelGGL(zero_sync_argmax_stage2_kernel,
                       dim3(1u),
                       dim3(kZeroSyncArgmaxBlockSize),
                       0,
                       stream,
                       d_block_partials,
                       grid_blocks,
                       ring,
                       step);
    return hipGetLastError();
}
#endif  // defined(__HIPCC__)

// ---------------------------------------------------------------------------
// 4. RX 7800 XT 330 tok/s Roofline Estimator for Qwen4-35B-A3B
// ---------------------------------------------------------------------------

struct Rx7800XtRooflineParams {
    // Model geometry (Qwen4-35B-A3B defaults)
    double active_params_b = 3.0;          // ~3.0B active parameters per decoded token
    double bits_per_weight = 4.85;         // effective average bpw (e.g., Q4_K_M / UD-Q4)
    double routed_moe_fraction = 0.75;     // fraction of active weights in routed MoE experts
    double kv_and_act_gb = 0.06;           // per-token VRAM read for INT8 KV cache + activations

    // Stock-clocked RX 7800 XT + dual-channel DDR5-5600 hardware ceilings
    double gddr6_peak_gbps = 624.0;        // RX 7800 XT stock GDDR6 bandwidth (256-bit @ 19.5 Gbps)
    double gddr6_efficiency = 0.94;        // sustained GDDR6 BW utilization (0.94 persistent megakernel)
    double ddr5_peak_gbps = 89.6;          // dual-channel DDR5-5600 theoretical peak (GB/s)
    double ddr5_efficiency = 0.65;         // effective CPU Zen 5 worker BW utilization (~58.24 GB/s)

    // Runtime residency & scheduling parameters
    double vram_expert_hit_rate = 1.0;     // fraction of routed MoE expert bytes resident in VRAM [0, 1]
    double kernel_launch_overhead_ms = 0.05; // launch + host sync overhead per token (ms)
    double mtp_multiplier = 1.0;           // 1.0 = MTP-off; ~2.60 = MTP-on (--spec 3)
};

struct Rx7800XtRooflineModel {
    // Data volume breakdown (GB per token)
    double active_weight_gb = 0.0;
    double vram_read_gb = 0.0;
    double cpu_miss_gb = 0.0;

    // Effective bandwidths (GB/s)
    double gddr6_effective_gbps = 0.0;
    double ddr5_effective_gbps = 0.0;

    // Latency breakdown (ms/tok, MTP-off base decode step)
    double gddr6_read_ms = 0.0;
    double cpu_miss_stall_ms = 0.0;
    double launch_sync_overhead_ms = 0.0;
    double total_ms_per_tok = 0.0;

    // Throughput metrics (tok/s)
    double tok_per_s_mtp_off = 0.0;
    double tok_per_s_mtp_on = 0.0;
    double physical_ceiling_tok_s = 0.0;   // 100% of 624 GB/s GDDR6, 0 misses, 0 launch overhead
    double ceiling_utilization_pct = 0.0;  // (tok_per_s_mtp_off / physical_ceiling_tok_s) * 100
    double gap_to_ceiling_tok_s = 0.0;     // physical_ceiling_tok_s - tok_per_s_mtp_off
};

inline Rx7800XtRooflineModel estimate_rx7800xt_roofline(const Rx7800XtRooflineParams& p) noexcept {
    Rx7800XtRooflineModel out{};

    const double hit_rate = std::max(0.0, std::min(1.0, p.vram_expert_hit_rate));
    const double moe_frac = std::max(0.0, std::min(1.0, p.routed_moe_fraction));
    const double gddr6_eff = std::max(1e-6, std::min(1.0, p.gddr6_efficiency));
    const double ddr5_eff = std::max(1e-6, std::min(1.0, p.ddr5_efficiency));
    const double mtp_mult = std::max(1.0, p.mtp_multiplier);

    // Decimal GB (1e9 bytes) matches JEDEC/AMD GB/s bandwidth specs (624 GB/s, 89.6 GB/s).
    out.active_weight_gb = (p.active_params_b * p.bits_per_weight) / 8.0;
    const double routed_gb = out.active_weight_gb * moe_frac;
    const double always_vram_gb = out.active_weight_gb * (1.0 - moe_frac);

    out.vram_read_gb = always_vram_gb + routed_gb * hit_rate + std::max(0.0, p.kv_and_act_gb);
    out.cpu_miss_gb = routed_gb * (1.0 - hit_rate);

    out.gddr6_effective_gbps = p.gddr6_peak_gbps * gddr6_eff;
    out.ddr5_effective_gbps = p.ddr5_peak_gbps * ddr5_eff;

    out.gddr6_read_ms = (out.vram_read_gb / out.gddr6_effective_gbps) * 1000.0;
    out.cpu_miss_stall_ms = (out.cpu_miss_gb > 0.0)
                                ? (out.cpu_miss_gb / out.ddr5_effective_gbps) * 1000.0
                                : 0.0;
    out.launch_sync_overhead_ms = std::max(0.0, p.kernel_launch_overhead_ms);

    out.total_ms_per_tok =
        out.gddr6_read_ms + out.cpu_miss_stall_ms + out.launch_sync_overhead_ms;

    if (out.total_ms_per_tok > 0.0) {
        out.tok_per_s_mtp_off = 1000.0 / out.total_ms_per_tok;
        out.tok_per_s_mtp_on = out.tok_per_s_mtp_off * mtp_mult;
    }

    const double ideal_vram_gb = out.active_weight_gb + std::max(0.0, p.kv_and_act_gb);
    const double ideal_ms = (ideal_vram_gb / p.gddr6_peak_gbps) * 1000.0;
    if (ideal_ms > 0.0) {
        out.physical_ceiling_tok_s = 1000.0 / ideal_ms;
        out.ceiling_utilization_pct = (out.tok_per_s_mtp_off / out.physical_ceiling_tok_s) * 100.0;
        out.gap_to_ceiling_tok_s = out.physical_ceiling_tok_s - out.tok_per_s_mtp_off;
    }

    return out;
}

}  // namespace strata::core
