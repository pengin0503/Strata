#ifndef STRATA_KERNELS_MINICPM5_ZEN5_COLD_EXPERT_HPP
#define STRATA_KERNELS_MINICPM5_ZEN5_COLD_EXPERT_HPP

// ============================================================================
// Strata Engine - MiniCPM5-15B-A2.5B Zen 5 AVX-512 Cold Expert Fastpath
//                 & Lock-Free Zero-Copy MoE Mailbox
// File: engine/include/strata/kernels/minicpm5_zen5_cold_expert.hpp
// Standard: C++17 (GCC / Clang / MSVC warning-clean)
//
// Ported from Qwen4 Zen 5 AVX-512 Cold Expert Fastpath
// (zen5_expert_fastpath.hpp, zero_copy_moe_mailbox.hpp, resident_ram_copy.hpp)
// for MiniCPM5-15B-A2.5B:
//   - Model geometry : n_embd = 2048, n_ff_exp = 512, 160 routed experts top-16,
//                      1 shared expert, 27 MoE layers (layers 1..27 of 28)
//   - Host CPU       : AMD Ryzen 7 9700X (8C/16T Zen 5, native 512-bit AVX-512,
//                      48 KiB L1D / 1 MiB L2 per core, 32 MiB unified L3,
//                      64 B cache line, 32 GiB dual-channel DDR5-5600)
//   - Discrete GPU   : AMD Radeon RX 7800 XT (gfx1101 / RDNA3, 16 GiB GDDR6)
//   - Core affinity  : Cores 0..6 pinned to cold RAM-resident expert workers,
//                      Core 7 reserved for GPU HIP dispatch & WDDM/KFD submit
//
// Strictly opt-in default-OFF environment guard (Delta-KLD = 0.0 when unset):
//   - STRATA_MINICPM5_ZEN5_COLD_EXPERT=1
// Optional resident-RAM policy switches (compatible with resident_ram_copy.hpp):
//   - STRATA_RESIDENT_PIN=0        (keep RAM copy pageable instead of pinned)
//   - STRATA_STRICT_ZERO_SSD=1     (forbid silent fallback to SSD/DirectFile)
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <sys/mman.h>
#  include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#  include <immintrin.h>
#endif

namespace strata {
namespace kernels {
namespace minicpm5_zen5 {

// ----------------------------------------------------------------------------
// 1. Model, Hardware & AVX-512 16-Wide Tile Contracts
// ----------------------------------------------------------------------------

struct MiniCpm5ColdSpec {
    static constexpr uint32_t    kNumLayers          = 28u;
    static constexpr uint32_t    kMoeFirstLayer      = 1u;
    static constexpr uint32_t    kMoeLastLayer       = 27u;
    static constexpr uint32_t    kNumMoeLayers       = 27u;
    static constexpr std::size_t kHiddenDim          = 2048u;  // n_embd
    static constexpr std::size_t kExpertFfDim        = 512u;   // n_ff_exp
    static constexpr std::size_t kNumRoutedExperts   = 160u;
    static constexpr std::size_t kTopKExperts        = 16u;
    static constexpr std::size_t kNumSharedExperts   = 1u;
    static constexpr float       kRoutedScaleFactor  = 3.66f;
    static constexpr uint64_t    kParamsPerExpert    =
        3ull * static_cast<uint64_t>(kHiddenDim) * static_cast<uint64_t>(kExpertFfDim);  // 3,145,728

    static constexpr bool is_moe_layer(uint32_t layer_idx) noexcept {
        return layer_idx >= kMoeFirstLayer && layer_idx <= kMoeLastLayer;
    }
};

struct Ryzen7_9700XSpec {
    static constexpr std::size_t kCacheLineBytes       = 64u;
    static constexpr std::size_t kL1DataBytes          = 48u * 1024u;          // 48 KiB / core
    static constexpr std::size_t kL2Bytes              = 1024u * 1024u;        // 1 MiB / core
    static constexpr std::size_t kL2TileBudgetBytes    = 768u * 1024u;         // 75% L2 budget
    static constexpr std::size_t kL3Bytes              = 32u * 1024u * 1024u;  // 32 MiB unified L3
    static constexpr std::size_t kLargePageBytes       = 2u * 1024u * 1024u;   // 2 MiB huge page
    static constexpr uint32_t    kPhysicalCores        = 8u;
    static constexpr uint32_t    kLogicalThreads       = 16u;
    static constexpr uint32_t    kColdWorkerCoreStart  = 0u;
    static constexpr uint32_t    kColdWorkerCoreEnd    = 6u;                   // inclusive [0..6]
    static constexpr uint32_t    kColdWorkerCount      = 7u;                   // 7 pinned workers
    static constexpr uint32_t    kGpuHipDispatchCore   = 7u;                   // core 7 for HIP
    static constexpr uint64_t    kColdWorkerCoreMask   = 0x7Full;              // bits 0..6
    static constexpr uint64_t    kGpuDispatchCoreMask  = 0x80ull;              // bit 7
    static constexpr uint64_t    kSystemRamBytes       = 32ull * 1024ull * 1024ull * 1024ull;
    static constexpr double      kDdr5PeakBwGBs        = 89.6;                 // 2x64b @ 5600 MT/s
    static constexpr double      kDdr5SustainedBwGBs   = 64.0;                 // 1-CCD practical read
    static constexpr double      kNominalBoostGHz      = 5.2;                  // all-core Zen 5 AVX-512
};

static_assert((Ryzen7_9700XSpec::kColdWorkerCoreMask & Ryzen7_9700XSpec::kGpuDispatchCoreMask) == 0ull,
              "Cold expert worker cores (0..6) must be disjoint from GPU HIP dispatch core (7).");
static_assert((Ryzen7_9700XSpec::kColdWorkerCoreMask | Ryzen7_9700XSpec::kGpuDispatchCoreMask) == 0xFFull,
              "Core masks must partition all 8 physical cores of Ryzen 7 9700X.");

// AVX-512 16-wide FP32 tile contract (512-bit ZMM = 16 floats = 64 B = 1 cache line).
struct Avx512TileContract {
    static constexpr std::size_t kSimdWidthBytes    = 64u;
    static constexpr std::size_t kSimdLanesF32      = 16u;
    static constexpr std::size_t kHiddenDim         = MiniCpm5ColdSpec::kHiddenDim;    // 2048
    static constexpr std::size_t kExpertFfDim       = MiniCpm5ColdSpec::kExpertFfDim;  // 512
    static constexpr std::size_t kHiddenSimdTiles   = kHiddenDim / kSimdLanesF32;      // 128
    static constexpr std::size_t kExpertFfSimdTiles = kExpertFfDim / kSimdLanesF32;    // 32
    static constexpr std::size_t kExpertFfTailElems = kExpertFfDim % kSimdLanesF32;    // 0
    static constexpr std::size_t kHiddenTailElems   = kHiddenDim % kSimdLanesF32;      // 0
    static constexpr std::size_t kQ8_0BlockSize     = 32u;
    static constexpr std::size_t kHiddenQ8Blocks    = kHiddenDim / kQ8_0BlockSize;     // 64
    static constexpr std::size_t kExpertFfQ8Blocks  = kExpertFfDim / kQ8_0BlockSize;   // 16
    static constexpr bool        kTailFree          =
        (kExpertFfTailElems == 0u) && (kHiddenTailElems == 0u);
};

static_assert(Avx512TileContract::kExpertFfSimdTiles == 32u,
              "MiniCPM5 n_ff_exp=512 must divide into exactly 32 AVX-512 16-wide float tiles.");
static_assert(Avx512TileContract::kTailFree,
              "MiniCPM5 n_embd=2048 and n_ff_exp=512 must be AVX-512 tail-free.");
static_assert(Avx512TileContract::kExpertFfDim % Avx512TileContract::kQ8_0BlockSize == 0u &&
              Avx512TileContract::kHiddenDim % Avx512TileContract::kQ8_0BlockSize == 0u,
              "MiniCPM5 dimensions must divide evenly into Q8_0 32-element blocks.");

// Cache-line-isolated wrapper to prevent false sharing across Zen 5 cores.
template <typename T>
struct alignas(Ryzen7_9700XSpec::kCacheLineBytes) CacheLinePadded {
    T value{};

    constexpr CacheLinePadded() noexcept = default;
    constexpr explicit CacheLinePadded(const T& v) noexcept : value(v) {}
};

// ----------------------------------------------------------------------------
// 2. Strictly Opt-In Environment Guard (Default OFF -> Delta-KLD = 0.0)
// ----------------------------------------------------------------------------

inline constexpr const char* kEnvColdExpertFastpath = "STRATA_MINICPM5_ZEN5_COLD_EXPERT";
inline constexpr const char* kEnvResidentPin        = "STRATA_RESIDENT_PIN";
inline constexpr const char* kEnvStrictZeroSsd      = "STRATA_STRICT_ZERO_SSD";

namespace detail {

inline bool read_strict_one_env(const char* name) noexcept {
    if (name == nullptr || name[0] == '\0') {
        return false;
    }
#if defined(_WIN32) && defined(_MSC_VER)
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) {
        return false;
    }
    const bool enabled = (buf[0] == '1' && buf[1] == '\0');
    std::free(buf);
    return enabled;
#else
    const char* val = std::getenv(name);
    return (val != nullptr) && (val[0] == '1') && (val[1] == '\0');
#endif
}

inline bool read_zero_disables_env(const char* name) noexcept {
    if (name == nullptr || name[0] == '\0') {
        return true;
    }
#if defined(_WIN32) && defined(_MSC_VER)
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) {
        return true;
    }
    const bool keep_pinned = !(buf[0] == '0' && buf[1] == '\0');
    std::free(buf);
    return keep_pinned;
#else
    const char* val = std::getenv(name);
    return !(val != nullptr && val[0] == '0' && val[1] == '\0');
#endif
}

inline std::size_t round_up_size(std::size_t value, std::size_t alignment) noexcept {
    if (alignment == 0u) {
        return value;
    }
    const std::size_t rem = value % alignment;
    return rem == 0u ? value : (value + (alignment - rem));
}

inline float sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float silu_f32(float x) noexcept {
    return x * sigmoid_f32(x);
}

}  // namespace detail

inline bool is_zen5_cold_expert_enabled() noexcept {
    return detail::read_strict_one_env(kEnvColdExpertFastpath);
}

// Resident RAM copy policy ported from strata/core/resident_ram_copy.hpp.
struct ResidentRamCopyPolicy {
    bool cold_expert_enabled = false;  // STRATA_MINICPM5_ZEN5_COLD_EXPERT=1
    bool pin_resident_ram    = true;   // true unless STRATA_RESIDENT_PIN=0
    bool strict_zero_ssd     = false;  // STRATA_STRICT_ZERO_SSD=1
    bool allow_soft_budget   = true;   // !strict_zero_ssd

    static constexpr ResidentRamCopyPolicy default_disabled() noexcept {
        return ResidentRamCopyPolicy{};
    }

    static ResidentRamCopyPolicy from_env() noexcept {
        ResidentRamCopyPolicy p{};
        p.cold_expert_enabled = is_zen5_cold_expert_enabled();
        p.pin_resident_ram    = detail::read_zero_disables_env(kEnvResidentPin);
        p.strict_zero_ssd     = detail::read_strict_one_env(kEnvStrictZeroSsd);
        p.allow_soft_budget   = !p.strict_zero_ssd;
        return p;
    }
};

// ----------------------------------------------------------------------------
// 3. Ryzen 7 9700X Core Pinning (0..6 Workers, 7 GPU HIP Dispatch) & Prefetch
// ----------------------------------------------------------------------------

struct Zen5CorePinPlan {
    uint32_t physical_cores        = Ryzen7_9700XSpec::kPhysicalCores;
    uint32_t worker_core_start     = Ryzen7_9700XSpec::kColdWorkerCoreStart;
    uint32_t worker_core_end       = Ryzen7_9700XSpec::kColdWorkerCoreEnd;
    uint32_t worker_count          = Ryzen7_9700XSpec::kColdWorkerCount;
    uint32_t gpu_hip_dispatch_core = Ryzen7_9700XSpec::kGpuHipDispatchCore;
    uint64_t worker_affinity_mask  = Ryzen7_9700XSpec::kColdWorkerCoreMask;
    uint64_t gpu_affinity_mask     = Ryzen7_9700XSpec::kGpuDispatchCoreMask;
    bool     avoid_smt_siblings    = true;
};

inline constexpr Zen5CorePinPlan plan_ryzen7_9700x_core_pinning() noexcept {
    return Zen5CorePinPlan{};
}

// Maps worker index [0..6] to physical core ID [0..6], never touching core 7.
inline constexpr uint32_t worker_index_to_core_id(uint32_t worker_idx) noexcept {
    return Ryzen7_9700XSpec::kColdWorkerCoreStart +
           (worker_idx % Ryzen7_9700XSpec::kColdWorkerCount);
}

// Balanced, gap-free range [begin, end) for worker `wid` in [0, n_workers).
inline constexpr void partition_work_range(
    uint32_t wid,
    uint32_t n_workers,
    uint32_t total_items,
    uint32_t& begin_idx,
    uint32_t& end_idx) noexcept {
    if (n_workers == 0u || total_items == 0u || wid >= n_workers) {
        begin_idx = 0u;
        end_idx   = 0u;
        return;
    }
    const uint64_t items = static_cast<uint64_t>(total_items);
    const uint64_t workers = static_cast<uint64_t>(n_workers);
    begin_idx = static_cast<uint32_t>((items * static_cast<uint64_t>(wid)) / workers);
    end_idx   = static_cast<uint32_t>((items * static_cast<uint64_t>(wid + 1u)) / workers);
}

struct Zen5SpinConfig {
    uint32_t hot_spin_iters   = 4096u;   // Tight PAUSE spins (~50 us on Zen 5)
    uint32_t warm_pause_burst = 4u;      // Progressive PAUSE burst to cut coherency traffic
    uint32_t yield_after_us   = 2000u;   // Yield after 2 ms so GPU driver DPCs are not starved
    uint32_t sleep_after_us   = 20000u;  // Park after 20 ms idle
};

inline constexpr Zen5SpinConfig plan_zen5_adaptive_spin(bool is_windows) noexcept {
    Zen5SpinConfig cfg{};
    cfg.hot_spin_iters   = 4096u;
    cfg.warm_pause_burst = 4u;
    cfg.yield_after_us   = is_windows ? 2000u : 4000u;
    cfg.sleep_after_us   = 20000u;
    return cfg;
}

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

inline void prefetch_nta(const void* p) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_NTA);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 0);
#else
    (void)p;
#endif
}

inline void prefetch_t0(const void* p) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#else
    (void)p;
#endif
}

// Cross-platform 2 MiB Large-Page allocator for resident cold-expert slabs.
struct LargePageBuffer {
    void*       ptr              = nullptr;
    std::size_t requested_bytes  = 0u;
    std::size_t allocated_bytes  = 0u;
    std::size_t page_size_bytes  = 0u;
    bool        used_large_pages = false;
    bool        used_mmap        = false;
};

inline LargePageBuffer alloc_large_page_buffer(
    std::size_t bytes,
    bool allow_large_pages = true) noexcept {
    LargePageBuffer buf{};
    if (bytes == 0u) {
        return buf;
    }
    buf.requested_bytes = bytes;

#if defined(_WIN32)
    if (allow_large_pages) {
        const SIZE_T min_lp = GetLargePageMinimum();
        if (min_lp > 0) {
            const std::size_t lp_size = static_cast<std::size_t>(min_lp);
            const std::size_t aligned = detail::round_up_size(bytes, lp_size);
            void* p = VirtualAlloc(
                nullptr, aligned, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE);
            if (p != nullptr) {
                buf.ptr              = p;
                buf.allocated_bytes  = aligned;
                buf.page_size_bytes  = lp_size;
                buf.used_large_pages = true;
                return buf;
            }
        }
    }
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    const std::size_t page_size = si.dwPageSize > 0 ? static_cast<std::size_t>(si.dwPageSize) : 4096u;
    const std::size_t aligned = detail::round_up_size(bytes, page_size);
    void* p = VirtualAlloc(nullptr, aligned, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (p != nullptr) {
        buf.ptr             = p;
        buf.allocated_bytes = aligned;
        buf.page_size_bytes = page_size;
    }
    return buf;
#else
    const long sys_page = sysconf(_SC_PAGESIZE);
    const std::size_t base_page = sys_page > 0 ? static_cast<std::size_t>(sys_page) : 4096u;
    if (allow_large_pages) {
        const std::size_t aligned = detail::round_up_size(bytes, Ryzen7_9700XSpec::kLargePageBytes);
        void* p = mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            bool huge_ok = false;
#  if defined(MADV_HUGEPAGE)
            if (madvise(p, aligned, MADV_HUGEPAGE) == 0) {
                huge_ok = true;
            }
#  endif
            buf.ptr              = p;
            buf.allocated_bytes  = aligned;
            buf.page_size_bytes  = huge_ok ? Ryzen7_9700XSpec::kLargePageBytes : base_page;
            buf.used_large_pages = huge_ok;
            buf.used_mmap        = true;
            return buf;
        }
    }
    const std::size_t align = base_page >= Ryzen7_9700XSpec::kCacheLineBytes
                                  ? base_page
                                  : Ryzen7_9700XSpec::kCacheLineBytes;
    const std::size_t aligned = detail::round_up_size(bytes, align);
    void* p = nullptr;
    if (posix_memalign(&p, align, aligned) == 0 && p != nullptr) {
        buf.ptr             = p;
        buf.allocated_bytes = aligned;
        buf.page_size_bytes = align;
    }
    return buf;
#endif
}

inline void free_large_page_buffer(LargePageBuffer& buf) noexcept {
    if (buf.ptr != nullptr) {
#if defined(_WIN32)
        VirtualFree(buf.ptr, 0, MEM_RELEASE);
#else
        if (buf.used_mmap) {
            munmap(buf.ptr, buf.allocated_bytes);
        } else {
            std::free(buf.ptr);
        }
#endif
    }
    buf = LargePageBuffer{};
}

// ----------------------------------------------------------------------------
// 4. 64 B Cache-Line Aligned Lock-Free Zero-Copy MoE Mailbox (Top-16 Cold Subset)
// ----------------------------------------------------------------------------

struct HipCoherentMailboxSpec {
    static constexpr bool        kRequiresCoherentHostMemory  = true;
    static constexpr bool        kRequiresMappedDevicePointer = true;
    static constexpr std::size_t kAlignmentBytes              = Ryzen7_9700XSpec::kCacheLineBytes;
    static constexpr std::size_t kHiddenDim                   = MiniCpm5ColdSpec::kHiddenDim;
    static constexpr std::size_t kMaxColdExperts              = MiniCpm5ColdSpec::kTopKExperts;
    static constexpr uint32_t    kGpuDispatchCore             = Ryzen7_9700XSpec::kGpuHipDispatchCore;
    static constexpr uint32_t    kCpuWorkerCores              = Ryzen7_9700XSpec::kColdWorkerCount;
};

// 4x64 B cache-line-isolated GPU <-> CPU doorbell slab (WDDM / KFD coherent mapped).
struct alignas(Ryzen7_9700XSpec::kCacheLineBytes) ZeroCopyDoorbellSlab {
    alignas(Ryzen7_9700XSpec::kCacheLineBytes) uint32_t seq;    // GPU -> CPU doorbell counter
    alignas(Ryzen7_9700XSpec::kCacheLineBytes) uint32_t flag;   // CPU -> GPU cold-expert rows ready
    alignas(Ryzen7_9700XSpec::kCacheLineBytes) uint32_t flagA;  // CPU -> GPU dispatch plan ready
    alignas(Ryzen7_9700XSpec::kCacheLineBytes) uint32_t flagB;  // CPU -> GPU PCIe DMA ready
};

static_assert(sizeof(ZeroCopyDoorbellSlab) == 4u * Ryzen7_9700XSpec::kCacheLineBytes,
              "ZeroCopyDoorbellSlab must place each doorbell word on its own 64 B cache line.");

// Lock-free SPSC mailbox slot for dispatching a cold RAM-resident subset of MiniCPM5's
// top-16 routed experts from core 7 (GPU HIP dispatch) to Zen 5 worker cores 0..6.
struct alignas(Ryzen7_9700XSpec::kCacheLineBytes) MiniCpm5ZeroCopyMoeMailboxSlot {
    alignas(Ryzen7_9700XSpec::kCacheLineBytes) std::atomic<uint64_t> gpu_req_seq{0u};
    alignas(Ryzen7_9700XSpec::kCacheLineBytes) std::atomic<uint64_t> cpu_done_seq{0u};

    alignas(Ryzen7_9700XSpec::kCacheLineBytes) uint32_t layer_id = 0u;
    uint32_t n_cold_experts = 0u;
    uint32_t worker_core_mask = static_cast<uint32_t>(Ryzen7_9700XSpec::kColdWorkerCoreMask);
    uint32_t reserved_flags = 0u;

    alignas(Ryzen7_9700XSpec::kCacheLineBytes) int32_t cold_expert_ids[MiniCpm5ColdSpec::kTopKExperts]{};
    alignas(Ryzen7_9700XSpec::kCacheLineBytes) float   cold_expert_weights[MiniCpm5ColdSpec::kTopKExperts]{};

    alignas(Ryzen7_9700XSpec::kCacheLineBytes) float hidden_in[MiniCpm5ColdSpec::kHiddenDim]{};
    alignas(Ryzen7_9700XSpec::kCacheLineBytes) float cold_out[MiniCpm5ColdSpec::kHiddenDim]{};

    void reset() noexcept {
        gpu_req_seq.store(0u, std::memory_order_relaxed);
        cpu_done_seq.store(0u, std::memory_order_relaxed);
        layer_id = 0u;
        n_cold_experts = 0u;
        worker_core_mask = static_cast<uint32_t>(Ryzen7_9700XSpec::kColdWorkerCoreMask);
        reserved_flags = 0u;
        for (std::size_t i = 0u; i < MiniCpm5ColdSpec::kTopKExperts; ++i) {
            cold_expert_ids[i] = -1;
            cold_expert_weights[i] = 0.0f;
        }
        std::memset(hidden_in, 0, sizeof(hidden_in));
        std::memset(cold_out, 0, sizeof(cold_out));
    }

    uint64_t publish_request(
        uint32_t layer,
        uint32_t n_cold,
        const int32_t* expert_ids,
        const float* expert_weights,
        const float* hidden,
        std::size_t hidden_dim = MiniCpm5ColdSpec::kHiddenDim) noexcept {
        const uint32_t clamped_cold =
            std::min<uint32_t>(n_cold, static_cast<uint32_t>(MiniCpm5ColdSpec::kTopKExperts));
        const std::size_t copy_dim =
            (hidden != nullptr) ? std::min<std::size_t>(hidden_dim, MiniCpm5ColdSpec::kHiddenDim) : 0u;

        layer_id = layer;
        n_cold_experts = clamped_cold;
        for (uint32_t i = 0u; i < clamped_cold; ++i) {
            cold_expert_ids[i] = (expert_ids != nullptr) ? expert_ids[i] : -1;
            cold_expert_weights[i] = (expert_weights != nullptr) ? expert_weights[i] : 0.0f;
        }
        for (uint32_t i = clamped_cold; i < static_cast<uint32_t>(MiniCpm5ColdSpec::kTopKExperts); ++i) {
            cold_expert_ids[i] = -1;
            cold_expert_weights[i] = 0.0f;
        }
        if (copy_dim > 0u) {
            std::memcpy(hidden_in, hidden, copy_dim * sizeof(float));
        }
        if (copy_dim < MiniCpm5ColdSpec::kHiddenDim) {
            std::memset(hidden_in + copy_dim, 0,
                        (MiniCpm5ColdSpec::kHiddenDim - copy_dim) * sizeof(float));
        }

        const uint64_t next_seq = gpu_req_seq.load(std::memory_order_relaxed) + 1ull;
        gpu_req_seq.store(next_seq, std::memory_order_release);
        return next_seq;
    }

    bool poll_completion(uint64_t expected_seq) const noexcept {
        return cpu_done_seq.load(std::memory_order_acquire) >= expected_seq;
    }

    void wait_completion(uint64_t expected_seq, uint32_t spin_before_yield = 256u) const noexcept {
        uint32_t spins = 0u;
        while (cpu_done_seq.load(std::memory_order_acquire) < expected_seq) {
            spin_or_yield(spins, spin_before_yield);
        }
    }

    bool try_acquire_request(uint64_t last_seen_seq, uint64_t& out_seq) const noexcept {
        const uint64_t seq = gpu_req_seq.load(std::memory_order_acquire);
        if (seq > last_seen_seq) {
            out_seq = seq;
            return true;
        }
        return false;
    }

    uint64_t wait_request(uint64_t last_seen_seq, uint32_t spin_before_yield = 256u) const noexcept {
        uint32_t spins = 0u;
        for (;;) {
            const uint64_t seq = gpu_req_seq.load(std::memory_order_acquire);
            if (seq > last_seen_seq) {
                return seq;
            }
            spin_or_yield(spins, spin_before_yield);
        }
    }

    void publish_completion(uint64_t completed_seq) noexcept {
        cpu_done_seq.store(completed_seq, std::memory_order_release);
    }

private:
    static void spin_or_yield(uint32_t& spins, uint32_t spin_before_yield) noexcept {
        if (spins < spin_before_yield) {
            cpu_relax();
            ++spins;
        } else {
            std::this_thread::yield();
        }
    }
};

static_assert(alignof(MiniCpm5ZeroCopyMoeMailboxSlot) == Ryzen7_9700XSpec::kCacheLineBytes,
              "MiniCpm5ZeroCopyMoeMailboxSlot must be 64-byte cache-line aligned.");
static_assert(sizeof(MiniCpm5ZeroCopyMoeMailboxSlot) % Ryzen7_9700XSpec::kCacheLineBytes == 0u,
              "MiniCpm5ZeroCopyMoeMailboxSlot size must be a multiple of 64 bytes.");

// Deterministic fixed-order merge of shared + GPU hot + CPU cold expert outputs (Delta-KLD = 0.0).
inline void merge_shared_hot_cold_deterministic(
    const float* shared_out,
    const float* gpu_hot_sum,
    const float* cpu_cold_out,
    float*       merged_out,
    std::size_t  n_embd = MiniCpm5ColdSpec::kHiddenDim) noexcept {
    if (merged_out == nullptr || n_embd == 0u) {
        return;
    }
    for (std::size_t d = 0u; d < n_embd; ++d) {
        float acc = (shared_out != nullptr) ? shared_out[d] : 0.0f;
        if (gpu_hot_sum != nullptr) {
            acc = acc + gpu_hot_sum[d];
        }
        if (cpu_cold_out != nullptr) {
            acc = acc + cpu_cold_out[d];
        }
        merged_out[d] = acc;
    }
}

// ----------------------------------------------------------------------------
// 5. Reference SiLU-GLU Expert Evaluator (2048 -> 512 -> 2048) & AVX-512 Tiles
// ----------------------------------------------------------------------------

struct BlockQ8_0 {
    float  d;
    int8_t qs[Avx512TileContract::kQ8_0BlockSize];
};

static_assert(sizeof(BlockQ8_0) == 36u,
              "BlockQ8_0 must be 4-byte float scale + 32 int8 weights.");

namespace detail {

// Computes dot(a, b) over n_elems (multiple of 16) using 16-wide AVX-512 ZMM tiles when available.
inline float dot_f32_avx512_tiled(
    const float* a,
    const float* b,
    std::size_t  n_elems) noexcept {
#if defined(__AVX512F__)
    __m512 vsum = _mm512_setzero_ps();
    std::size_t i = 0u;
    for (; i + Avx512TileContract::kSimdLanesF32 <= n_elems;
         i += Avx512TileContract::kSimdLanesF32) {
        const __m512 va = _mm512_loadu_ps(a + i);
        const __m512 vb = _mm512_loadu_ps(b + i);
        vsum = _mm512_fmadd_ps(va, vb, vsum);
    }
    float sum = _mm512_reduce_add_ps(vsum);
    for (; i < n_elems; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#else
    float sum = 0.0f;
    for (std::size_t i = 0u; i < n_elems; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#endif
}

inline float dot_q8_0_f32(
    const BlockQ8_0* row_w,
    const float*     x,
    std::size_t      n_blocks) noexcept {
    float acc = 0.0f;
    for (std::size_t b = 0u; b < n_blocks; ++b) {
        const BlockQ8_0& blk = row_w[b];
        const float* xb = x + b * Avx512TileContract::kQ8_0BlockSize;
        float bsum = 0.0f;
        for (std::size_t i = 0u; i < Avx512TileContract::kQ8_0BlockSize; ++i) {
            bsum += static_cast<float>(blk.qs[i]) * xb[i];
        }
        acc += blk.d * bsum;
    }
    return acc;
}

}  // namespace detail

// Reference MiniCPM5 SiLU-GLU expert evaluator (FP32 weights):
//   w_gate : [512, 2048] row-major
//   w_up   : [512, 2048] row-major
//   w_down : [2048, 512] row-major
//   x      : [2048] input hidden vector
//   out    : [2048] output buffer (accumulated with `scale` when `accumulate == true`)
// Executes n_ff_exp=512 across exactly 32 tail-free 16-wide AVX-512 tiles.
inline bool eval_expert_silu_glu_f32(
    const float* w_gate,
    const float* w_up,
    const float* w_down,
    const float* x,
    float*       out,
    float        scale = 1.0f,
    bool         accumulate = false,
    bool         use_nta_prefetch = true) noexcept {
    if (w_gate == nullptr || w_up == nullptr || w_down == nullptr ||
        x == nullptr || out == nullptr) {
        return false;
    }

    constexpr std::size_t D     = MiniCpm5ColdSpec::kHiddenDim;             // 2048
    constexpr std::size_t FF    = MiniCpm5ColdSpec::kExpertFfDim;           // 512
    constexpr std::size_t W     = Avx512TileContract::kSimdLanesF32;        // 16
    constexpr std::size_t TILES = Avx512TileContract::kExpertFfSimdTiles;   // 32

    alignas(Ryzen7_9700XSpec::kCacheLineBytes) std::array<float, FF> hidden_ff{};

    for (std::size_t tile = 0u; tile < TILES; ++tile) {
        const std::size_t base_j = tile * W;
        if (use_nta_prefetch && (tile + 1u < TILES)) {
            const std::size_t next_j = (tile + 1u) * W;
            prefetch_nta(w_gate + next_j * D);
            prefetch_nta(w_up + next_j * D);
        }
        for (std::size_t lane = 0u; lane < W; ++lane) {
            const std::size_t j = base_j + lane;
            const float g = detail::dot_f32_avx512_tiled(w_gate + j * D, x, D);
            const float u = detail::dot_f32_avx512_tiled(w_up + j * D, x, D);
            hidden_ff[j] = detail::silu_f32(g) * u;
        }
    }

    for (std::size_t d = 0u; d < D; ++d) {
        if (use_nta_prefetch && (d + 2u < D)) {
            prefetch_nta(w_down + (d + 2u) * FF);
        }
        const float y = scale * detail::dot_f32_avx512_tiled(w_down + d * FF, hidden_ff.data(), FF);
        out[d] = accumulate ? (out[d] + y) : y;
    }
    return true;
}

// Reference MiniCPM5 SiLU-GLU expert evaluator for Q8_0 RAM-resident cold experts:
//   w_gate : [512, 64]  Q8_0 blocks (64 blocks = 2048 weights / 32)
//   w_up   : [512, 64]  Q8_0 blocks
//   w_down : [2048, 16] Q8_0 blocks (16 blocks = 512 weights / 32)
inline bool eval_expert_silu_glu_q8_0(
    const BlockQ8_0* w_gate,
    const BlockQ8_0* w_up,
    const BlockQ8_0* w_down,
    const float*     x,
    float*           out,
    float            scale = 1.0f,
    bool             accumulate = false,
    bool             use_nta_prefetch = true) noexcept {
    if (w_gate == nullptr || w_up == nullptr || w_down == nullptr ||
        x == nullptr || out == nullptr) {
        return false;
    }

    constexpr std::size_t D        = MiniCpm5ColdSpec::kHiddenDim;            // 2048
    constexpr std::size_t FF       = MiniCpm5ColdSpec::kExpertFfDim;          // 512
    constexpr std::size_t D_BLKS   = Avx512TileContract::kHiddenQ8Blocks;     // 64
    constexpr std::size_t FF_BLKS  = Avx512TileContract::kExpertFfQ8Blocks;   // 16
    constexpr std::size_t W        = Avx512TileContract::kSimdLanesF32;       // 16
    constexpr std::size_t TILES    = Avx512TileContract::kExpertFfSimdTiles;  // 32

    alignas(Ryzen7_9700XSpec::kCacheLineBytes) std::array<float, FF> hidden_ff{};

    for (std::size_t tile = 0u; tile < TILES; ++tile) {
        const std::size_t base_j = tile * W;
        if (use_nta_prefetch && (tile + 1u < TILES)) {
            const std::size_t next_j = (tile + 1u) * W;
            prefetch_nta(w_gate + next_j * D_BLKS);
            prefetch_nta(w_up + next_j * D_BLKS);
        }
        for (std::size_t lane = 0u; lane < W; ++lane) {
            const std::size_t j = base_j + lane;
            const float g = detail::dot_q8_0_f32(w_gate + j * D_BLKS, x, D_BLKS);
            const float u = detail::dot_q8_0_f32(w_up + j * D_BLKS, x, D_BLKS);
            hidden_ff[j] = detail::silu_f32(g) * u;
        }
    }

    for (std::size_t d = 0u; d < D; ++d) {
        if (use_nta_prefetch && (d + 2u < D)) {
            prefetch_nta(w_down + (d + 2u) * FF_BLKS);
        }
        const float y = scale * detail::dot_q8_0_f32(w_down + d * FF_BLKS, hidden_ff.data(), FF_BLKS);
        out[d] = accumulate ? (out[d] + y) : y;
    }
    return true;
}

// Evaluates a batch of up to 16 cold experts from a mailbox slot into slot.cold_out.
struct ColdExpertF32Ptrs {
    const float* w_gate = nullptr;  // [512, 2048]
    const float* w_up   = nullptr;  // [512, 2048]
    const float* w_down = nullptr;  // [2048, 512]
};

inline bool eval_mailbox_cold_experts_f32(
    MiniCpm5ZeroCopyMoeMailboxSlot& slot,
    const ColdExpertF32Ptrs*        expert_table,
    std::size_t                     expert_table_size,
    bool                            use_nta_prefetch = true) noexcept {
    std::memset(slot.cold_out, 0, sizeof(slot.cold_out));
    const uint32_t n_cold =
        std::min<uint32_t>(slot.n_cold_experts, static_cast<uint32_t>(MiniCpm5ColdSpec::kTopKExperts));
    if (n_cold == 0u) {
        return true;
    }
    if (expert_table == nullptr || expert_table_size == 0u) {
        return false;
    }
    for (uint32_t i = 0u; i < n_cold; ++i) {
        const int32_t eid = slot.cold_expert_ids[i];
        if (eid < 0 || static_cast<std::size_t>(eid) >= expert_table_size) {
            return false;
        }
        const ColdExpertF32Ptrs& ep = expert_table[static_cast<std::size_t>(eid)];
        if (!eval_expert_silu_glu_f32(
                ep.w_gate, ep.w_up, ep.w_down,
                slot.hidden_in, slot.cold_out,
                slot.cold_expert_weights[i],
                /*accumulate=*/true,
                use_nta_prefetch)) {
            return false;
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// 6. DDR5-5600 Bandwidth & Dual-Stream Overlap Latency Estimator
// ----------------------------------------------------------------------------

struct Ddr5BandwidthLatencyConfig {
    uint32_t num_moe_layers             = MiniCpm5ColdSpec::kNumMoeLayers;        // 27
    uint32_t n_cold_experts             = 4u;                                     // subset of top-16
    double   bytes_per_weight           = 0.5625;                                 // Q4_K (~4.5 bpw); Q8_0=1.125, FP16=2.0
    double   ddr5_sustained_bw_gbs      = Ryzen7_9700XSpec::kDdr5SustainedBwGBs;  // 64.0 GB/s
    uint32_t pinned_worker_cores        = Ryzen7_9700XSpec::kColdWorkerCount;     // 7 (cores 0..6)
    double   core_clock_ghz             = Ryzen7_9700XSpec::kNominalBoostGHz;     // 5.2 GHz
    double   wddm_sync_overhead_us      = 35.0;
    double   mailbox_doorbell_us        = 1.5;
    double   gpu_shared_plus_hot_us     = 110.0;
    double   deterministic_merge_us     = 2.0;
    uint64_t ram_headroom_bytes         = 6ull * 1024ull * 1024ull * 1024ull;     // 6 GiB OS/HIP headroom
};

struct Ddr5BandwidthLatencyEstimate {
    uint64_t bytes_per_expert               = 0u;
    uint64_t cold_bytes_per_layer           = 0u;
    uint64_t all_160e_27l_ram_bytes         = 0u;
    bool     fits_32gib_ddr5_with_headroom  = true;
    double   ddr5_stream_us_per_layer       = 0.0;
    double   avx512_compute_us_per_layer    = 0.0;
    double   cpu_cold_path_us_per_layer     = 0.0;
    double   wddm_serial_us_per_layer       = 0.0;
    double   mailbox_overlap_us_per_layer   = 0.0;
    double   overlap_hidden_cpu_us          = 0.0;
    double   residual_cpu_wait_us           = 0.0;
    double   wddm_total_ms                  = 0.0;
    double   mailbox_overlap_total_ms       = 0.0;
    double   saved_total_ms                 = 0.0;
    double   speedup_ratio                  = 1.0;
};

inline Ddr5BandwidthLatencyEstimate estimate_ddr5_5600_cold_expert_latency(
    const Ddr5BandwidthLatencyConfig& cfg = Ddr5BandwidthLatencyConfig{}) noexcept {
    Ddr5BandwidthLatencyEstimate out{};
    const uint32_t clamped_cold =
        std::min<uint32_t>(cfg.n_cold_experts, static_cast<uint32_t>(MiniCpm5ColdSpec::kTopKExperts));
    const double bpw = std::max(0.125, cfg.bytes_per_weight);
    const double bw_gbs = std::max(1.0, cfg.ddr5_sustained_bw_gbs);
    const uint32_t workers = std::max<uint32_t>(1u, std::min<uint32_t>(
        cfg.pinned_worker_cores, Ryzen7_9700XSpec::kColdWorkerCount));
    const double clk_ghz = std::max(1.0, cfg.core_clock_ghz);

    const double expert_bytes_d = static_cast<double>(MiniCpm5ColdSpec::kParamsPerExpert) * bpw;
    out.bytes_per_expert = static_cast<uint64_t>(std::llround(expert_bytes_d));
    out.cold_bytes_per_layer = out.bytes_per_expert * static_cast<uint64_t>(clamped_cold);
    out.all_160e_27l_ram_bytes =
        out.bytes_per_expert *
        static_cast<uint64_t>(MiniCpm5ColdSpec::kNumRoutedExperts) *
        static_cast<uint64_t>(cfg.num_moe_layers);

    const uint64_t usable_ram =
        (Ryzen7_9700XSpec::kSystemRamBytes > cfg.ram_headroom_bytes)
            ? (Ryzen7_9700XSpec::kSystemRamBytes - cfg.ram_headroom_bytes)
            : 0ull;
    out.fits_32gib_ddr5_with_headroom = (out.all_160e_27l_ram_bytes <= usable_ram);

    // DDR5-5600 streaming time (us): bytes / (GB/s * 1e3 bytes/us).
    out.ddr5_stream_us_per_layer =
        static_cast<double>(out.cold_bytes_per_layer) / (bw_gbs * 1000.0);

    // Zen 5 AVX-512 compute floor (2x 512-bit FMA/cycle/core = 64 FLOP/cycle/core, ~50% practical util).
    const double flops_per_expert = 2.0 * static_cast<double>(MiniCpm5ColdSpec::kParamsPerExpert);
    const double total_flops = flops_per_expert * static_cast<double>(clamped_cold);
    const double eff_gflops = static_cast<double>(workers) * clk_ghz * 32.0;  // 32 eff FLOP/cyc/core
    out.avx512_compute_us_per_layer = total_flops / (eff_gflops * 1000.0);

    const double cpu_exec_us =
        std::max(out.ddr5_stream_us_per_layer, out.avx512_compute_us_per_layer);
    const double doorbell_us = std::max(0.0, cfg.mailbox_doorbell_us);
    const double wddm_us     = std::max(0.0, cfg.wddm_sync_overhead_us);
    const double gpu_us      = std::max(0.0, cfg.gpu_shared_plus_hot_us);
    const double merge_us    = std::max(0.0, cfg.deterministic_merge_us);

    out.cpu_cold_path_us_per_layer   = cpu_exec_us + 2.0 * doorbell_us;
    out.wddm_serial_us_per_layer     = gpu_us + wddm_us + cpu_exec_us + merge_us;
    out.mailbox_overlap_us_per_layer = std::max(gpu_us, out.cpu_cold_path_us_per_layer) + merge_us;
    out.overlap_hidden_cpu_us        = std::min(gpu_us, cpu_exec_us);
    out.residual_cpu_wait_us         = std::max(0.0, out.cpu_cold_path_us_per_layer - gpu_us);

    const double layers_d = static_cast<double>(cfg.num_moe_layers);
    out.wddm_total_ms            = (out.wddm_serial_us_per_layer * layers_d) / 1000.0;
    out.mailbox_overlap_total_ms = (out.mailbox_overlap_us_per_layer * layers_d) / 1000.0;
    out.saved_total_ms           = out.wddm_total_ms - out.mailbox_overlap_total_ms;
    out.speedup_ratio            = (out.mailbox_overlap_us_per_layer > 0.0)
                                       ? (out.wddm_serial_us_per_layer / out.mailbox_overlap_us_per_layer)
                                       : 1.0;
    return out;
}

}  // namespace minicpm5_zen5
}  // namespace kernels
}  // namespace strata

#endif  // STRATA_KERNELS_MINICPM5_ZEN5_COLD_EXPERT_HPP
