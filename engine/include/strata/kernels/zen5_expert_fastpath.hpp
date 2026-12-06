#pragma once

// ============================================================================
// PR #16 Package H2 + PR #19 Lane 05:
// Zen 5 (Ryzen 7 9700X) Zero-KLD CPU Miss Accelerator & Cache/Thread Primitives
// ============================================================================
// Dest: engine/include/strata/kernels/zen5_expert_fastpath.hpp
//
// Target hardware: AMD Ryzen 7 9700X (8C/16T Zen 5, full-width 512-bit AVX-512,
// 48 KiB L1D / 1 MiB L2 per core, 32 MiB unified L3, 64B cache line, DDR5-5600).
//
// Provides strictly opt-in CPU expert-miss acceleration primitives
// (all default OFF -> zero behavioral change, Delta-KLD = 0):
//   1. STRATA_ZEN5_LARGE_PAGES=1      : Cross-platform 2 MiB Large-Page allocator
//                                       (Windows VirtualAlloc MEM_LARGE_PAGES with
//                                        clean fallback when SeLockMemoryPrivilege
//                                        is absent; Linux mmap + MADV_HUGEPAGE +
//                                        posix_memalign fallback).
//   2. STRATA_ZEN5_NTA_PREFETCH=1     : Portable _MM_HINT_NTA non-temporal prefetch
//                                       wrapper to stream cold missed expert weights
//                                       without thrashing Zen 5's 32 MiB L3 cache.
//   3. STRATA_ZEN5_MULTICOL_GEMV=1    : Register-stationary multi-column (M=1..4)
//                                       Q8_0 (block-32) GEMV micro-kernel that
//                                       unpacks each weight block ONCE and
//                                       accumulates across up to 4 token columns
//                                       simultaneously with optional NTA prefetch
//                                       2 rows ahead.
//   4. STRATA_ZEN5_L2_TILE_BLOCKING=1 : L2-resident (1 MiB/core) row-tile blocking
//                                       and lookahead prefetch scheduling for cold
//                                       expert GEMV/GEMM loops (exact bitwise parity).
//   5. STRATA_ZEN5_ADAPTIVE_SPIN=1    : 8-physical-core Windows 11 adaptive spin-wait
//                                       and wake-latency tuning with cache-line
//                                       padded per-worker state.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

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

#if defined(__x86_64__) || defined(_M_X64)
#  include <immintrin.h>
#endif

namespace strata::kernels {

// ----------------------------------------------------------------------------
// 0. Zen 5 (Ryzen 7 9700X) architectural constants & cache-line padding
// ----------------------------------------------------------------------------

inline constexpr size_t kZen5CacheLineBytes   = 64u;
inline constexpr size_t kZen5L1DataBytes      = 48u * 1024u;          // 48 KiB 12-way L1D per core
inline constexpr size_t kZen5L2Bytes          = 1024u * 1024u;        // 1 MiB 16-way L2 per core
inline constexpr size_t kZen5L2TileBudgetBytes = 768u * 1024u;        // 75% L2 working-set budget
inline constexpr size_t kZen5L3Bytes          = 32u * 1024u * 1024u;  // 32 MiB unified L3 (1 CCD)
inline constexpr size_t kZen5Avx512WidthBytes = 64u;                  // Native 512-bit ZMM datapath
inline constexpr int    kZen5PhysicalCores    = 8;
inline constexpr int    kZen5LogicalThreads   = 16;

// Cache-line-isolated wrapper to eliminate false sharing across cores.
template <typename T>
struct alignas(kZen5CacheLineBytes) CacheLinePadded {
    T value{};

    constexpr CacheLinePadded() noexcept = default;
    constexpr explicit CacheLinePadded(const T& v) noexcept : value(v) {}
};

// ----------------------------------------------------------------------------
// 1. Strictly opt-in environment switches (all default OFF -> Delta-KLD = 0)
// ----------------------------------------------------------------------------

inline constexpr const char* kEnvZen5LargePages      = "STRATA_ZEN5_LARGE_PAGES";
inline constexpr const char* kEnvZen5NtaPrefetch     = "STRATA_ZEN5_NTA_PREFETCH";
inline constexpr const char* kEnvZen5MulticolGemv    = "STRATA_ZEN5_MULTICOL_GEMV";
inline constexpr const char* kEnvZen5L2TileBlocking  = "STRATA_ZEN5_L2_TILE_BLOCKING";
inline constexpr const char* kEnvZen5AdaptiveSpin    = "STRATA_ZEN5_ADAPTIVE_SPIN";

namespace detail {

inline bool env_flag_on(const char* name) noexcept {
    if (name == nullptr) {
        return false;
    }
    const char* val = std::getenv(name);
    if (val == nullptr || val[0] == '\0') {
        return false;
    }
    if (val[0] == '1' && val[1] == '\0') {
        return true;
    }
    if (std::strcmp(val, "true") == 0 || std::strcmp(val, "TRUE") == 0 ||
        std::strcmp(val, "on") == 0 || std::strcmp(val, "ON") == 0) {
        return true;
    }
    return false;
}

inline size_t round_up_size(size_t value, size_t alignment) noexcept {
    if (alignment == 0) {
        return value;
    }
    const size_t rem = value % alignment;
    return rem == 0 ? value : (value + (alignment - rem));
}

}  // namespace detail

struct Zen5FastpathConfig {
    bool large_pages      = false;
    bool nta_prefetch     = false;
    bool multicol_gemv    = false;
    bool l2_tile_blocking = false;
    bool adaptive_spin    = false;

    constexpr bool any_enabled() const noexcept {
        return large_pages || nta_prefetch || multicol_gemv ||
               l2_tile_blocking || adaptive_spin;
    }
};

inline bool zen5_large_pages_enabled() noexcept {
    return detail::env_flag_on(kEnvZen5LargePages);
}

inline bool zen5_nta_prefetch_enabled() noexcept {
    return detail::env_flag_on(kEnvZen5NtaPrefetch);
}

inline bool zen5_multicol_gemv_enabled() noexcept {
    return detail::env_flag_on(kEnvZen5MulticolGemv);
}

inline bool zen5_l2_tile_blocking_enabled() noexcept {
    return detail::env_flag_on(kEnvZen5L2TileBlocking);
}

inline bool zen5_adaptive_spin_enabled() noexcept {
    return detail::env_flag_on(kEnvZen5AdaptiveSpin);
}

inline Zen5FastpathConfig query_zen5_fastpath_config() noexcept {
    Zen5FastpathConfig cfg{};
    cfg.large_pages      = zen5_large_pages_enabled();
    cfg.nta_prefetch     = zen5_nta_prefetch_enabled();
    cfg.multicol_gemv    = zen5_multicol_gemv_enabled();
    cfg.l2_tile_blocking = zen5_l2_tile_blocking_enabled();
    cfg.adaptive_spin    = zen5_adaptive_spin_enabled();
    return cfg;
}

// ----------------------------------------------------------------------------
// 2. Cross-platform 2 MiB Large-Page allocator
// ----------------------------------------------------------------------------

inline constexpr size_t kZen5LargePageBytes = 2u * 1024u * 1024u;

struct LargePageBuffer {
    void*  ptr              = nullptr;
    size_t requested_bytes  = 0;
    size_t allocated_bytes  = 0;
    size_t page_size_bytes  = 0;
    bool   used_large_pages = false;
    bool   used_mmap        = false;
};

inline LargePageBuffer alloc_large_page_buffer(
    size_t bytes,
    bool allow_large_pages = true) noexcept {
    LargePageBuffer buf{};
    if (bytes == 0) {
        return buf;
    }
    buf.requested_bytes = bytes;

#if defined(_WIN32)
    if (allow_large_pages) {
        const SIZE_T min_large_page = GetLargePageMinimum();
        if (min_large_page > 0) {
            const size_t lp_size = static_cast<size_t>(min_large_page);
            const size_t aligned = detail::round_up_size(bytes, lp_size);
            void* p = VirtualAlloc(
                nullptr,
                aligned,
                MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES,
                PAGE_READWRITE);
            if (p != nullptr) {
                buf.ptr              = p;
                buf.allocated_bytes  = aligned;
                buf.page_size_bytes  = lp_size;
                buf.used_large_pages = true;
                buf.used_mmap        = false;
                return buf;
            }
        }
    }

    // Clean fallback when SeLockMemoryPrivilege is absent or large pages disabled.
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    const size_t page_size = si.dwPageSize > 0 ? static_cast<size_t>(si.dwPageSize) : 4096u;
    const size_t aligned = detail::round_up_size(bytes, page_size);
    void* p = VirtualAlloc(
        nullptr,
        aligned,
        MEM_COMMIT | MEM_RESERVE,
        PAGE_READWRITE);
    if (p != nullptr) {
        buf.ptr              = p;
        buf.allocated_bytes  = aligned;
        buf.page_size_bytes  = page_size;
        buf.used_large_pages = false;
        buf.used_mmap        = false;
    }
    return buf;
#else
    const long sys_page = sysconf(_SC_PAGESIZE);
    const size_t base_page = sys_page > 0 ? static_cast<size_t>(sys_page) : 4096u;

    if (allow_large_pages) {
        const size_t aligned = detail::round_up_size(bytes, kZen5LargePageBytes);
        void* p = mmap(
            nullptr,
            aligned,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0);
        if (p != MAP_FAILED) {
            bool huge_ok = false;
#  if defined(MADV_HUGEPAGE)
            if (madvise(p, aligned, MADV_HUGEPAGE) == 0) {
                huge_ok = true;
            }
#  endif
            buf.ptr              = p;
            buf.allocated_bytes  = aligned;
            buf.page_size_bytes  = huge_ok ? kZen5LargePageBytes : base_page;
            buf.used_large_pages = huge_ok;
            buf.used_mmap        = true;
            return buf;
        }
    }

    // posix_memalign fallback (page-aligned)
    const size_t fallback_align = base_page >= 64u ? base_page : 64u;
    const size_t aligned = detail::round_up_size(bytes, fallback_align);
    void* p = nullptr;
    if (posix_memalign(&p, fallback_align, aligned) == 0 && p != nullptr) {
        buf.ptr              = p;
        buf.allocated_bytes  = aligned;
        buf.page_size_bytes  = fallback_align;
        buf.used_large_pages = false;
        buf.used_mmap        = false;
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
// 3. Portable prefetch wrappers (T0 / T1 / NTA) & L2-resident tile planner
// ----------------------------------------------------------------------------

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

inline void prefetch_t1(const void* p) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T1);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 2);
#else
    (void)p;
#endif
}

inline void prefetch_row_lines(
    const void* ptr,
    size_t bytes,
    bool non_temporal,
    size_t max_lines = 4u) noexcept {
    if (ptr == nullptr || bytes == 0 || max_lines == 0) {
        return;
    }
    const auto* base = static_cast<const uint8_t*>(ptr);
    const size_t n_lines = (bytes + kZen5CacheLineBytes - 1u) / kZen5CacheLineBytes;
    const size_t limit = n_lines < max_lines ? n_lines : max_lines;
    for (size_t i = 0; i < limit; ++i) {
        const uint8_t* addr = base + i * kZen5CacheLineBytes;
        if (non_temporal) {
            prefetch_nta(addr);
        } else {
            prefetch_t0(addr);
        }
    }
}

struct Zen5TilePlan {
    int    tile_rows               = 1;
    size_t prefetch_distance_bytes = 2048u;
    size_t estimated_l2_bytes      = 0;
    bool   fits_l2                 = true;
};

// Computes an L2-resident row-tile blocking plan for Zen 5's 1 MiB/core L2.
// Purely advisory for loop tiling and prefetch distance: never changes math order.
inline constexpr Zen5TilePlan plan_zen5_l2_tile(
    size_t row_bytes,
    int n_rows,
    int n_tokens = 1,
    size_t act_bytes_per_token = 0,
    size_t l2_budget_bytes = kZen5L2TileBudgetBytes) noexcept {
    Zen5TilePlan plan{};
    if (n_rows <= 0) {
        plan.tile_rows = 0;
        plan.prefetch_distance_bytes = 0;
        plan.estimated_l2_bytes = 0;
        plan.fits_l2 = true;
        return plan;
    }
    const int eff_tokens = n_tokens > 0 ? n_tokens : 1;
    const size_t act_bytes = static_cast<size_t>(eff_tokens) * act_bytes_per_token;
    const size_t min_weight_budget = 256u * 1024u;
    const size_t avail_weight_bytes =
        (l2_budget_bytes > act_bytes + min_weight_budget)
            ? (l2_budget_bytes - act_bytes)
            : min_weight_budget;

    int rows = n_rows;
    if (row_bytes > 0) {
        const size_t max_rows_sz = avail_weight_bytes / row_bytes;
        const int max_rows = max_rows_sz > static_cast<size_t>(n_rows)
                                 ? n_rows
                                 : (max_rows_sz > 0 ? static_cast<int>(max_rows_sz) : 1);
        rows = max_rows;
        if (rows >= 8 && rows < n_rows) {
            rows = (rows / 8) * 8;
        }
        if (rows < 1) {
            rows = 1;
        }
    }

    // Tune software prefetch distance for Zen 5 DDR5-5600 streaming latency:
    // keep between 1024 B and 4096 B, aligned to 64 B cache lines.
    size_t pf_dist = 2048u;
    if (row_bytes >= 4096u) {
        pf_dist = 3072u;
    } else if (row_bytes > 0 && row_bytes <= 512u) {
        pf_dist = 1024u;
    }
    pf_dist = (pf_dist / kZen5CacheLineBytes) * kZen5CacheLineBytes;

    plan.tile_rows = rows;
    plan.prefetch_distance_bytes = pf_dist;
    plan.estimated_l2_bytes = static_cast<size_t>(rows) * row_bytes + act_bytes;
    plan.fits_l2 = plan.estimated_l2_bytes <= kZen5L2Bytes;
    return plan;
}

// ----------------------------------------------------------------------------
// 3b. Zen 5 8C/16T thread partition & Windows 11 adaptive spin-wait planning
// ----------------------------------------------------------------------------

struct Zen5ThreadPartition {
    int  physical_cores      = kZen5PhysicalCores;
    int  logical_threads     = kZen5LogicalThreads;
    int  recommended_workers = kZen5PhysicalCores - 1;
    int  total_participants  = kZen5PhysicalCores;
    bool avoid_smt_siblings  = true;
};

// Zen 5 executes full-width 512-bit AVX-512 instructions on shared per-core FP/SIMD pipes,
// so pinning one thread per physical core (7 workers + 1 host = 8 on Ryzen 7 9700X)
// saturates DDR5-5600 bandwidth without SMT execution-port or L2 contention.
inline constexpr Zen5ThreadPartition plan_zen5_thread_partition(
    int physical_cores,
    int logical_threads,
    bool host_works) noexcept {
    Zen5ThreadPartition p{};
    const int phys = physical_cores > 0 ? physical_cores : 1;
    const int logi = logical_threads >= phys ? logical_threads : phys;
    p.physical_cores = phys;
    p.logical_threads = logi;
    p.avoid_smt_siblings = (logi > phys);
    if (host_works) {
        p.recommended_workers = phys > 1 ? (phys - 1) : 1;
        p.total_participants  = phys > 1 ? phys : 1;
    } else {
        p.recommended_workers = phys;
        p.total_participants  = phys;
    }
    return p;
}

// Exact, balanced, gap-free row range [r0, r1) for thread `tid` in [0, n_threads).
inline constexpr void zen5_thread_row_range(
    int tid,
    int n_threads,
    int n_rows,
    int& r0,
    int& r1) noexcept {
    if (n_threads <= 0 || n_rows <= 0 || tid < 0 || tid >= n_threads) {
        r0 = 0;
        r1 = 0;
        return;
    }
    const int64_t R = static_cast<int64_t>(n_rows);
    const int64_t T = static_cast<int64_t>(n_threads);
    r0 = static_cast<int>((R * static_cast<int64_t>(tid)) / T);
    r1 = static_cast<int>((R * static_cast<int64_t>(tid + 1)) / T);
}

struct Zen5SpinConfig {
    uint32_t hot_spin_iters   = 4096u;   // Tight 1x PAUSE spins (~50 us on Zen 5) for sub-us layer wake
    uint32_t warm_pause_burst = 4u;      // Progressive PAUSE burst in warm phase to cut coherency traffic
    uint32_t yield_after_us   = 2000u;   // Yield to OS scheduler on Win11 after 2 ms idle (before 20 ms sleep)
    uint32_t sleep_after_us   = 20000u;  // Park on condition variable after 20 ms
};

inline constexpr Zen5SpinConfig plan_zen5_adaptive_spin(
    int physical_cores,
    bool is_windows) noexcept {
    Zen5SpinConfig cfg{};
    // On Windows 11 with 8 physical cores, keep the hot spin tight for rapid MoE layer-to-layer
    // handoff, then gently yield after 2 ms so GPU driver DPCs/ISRs are not starved while still
    // avoiding the ~15.6 ms default Windows timer wake penalty during active token generation.
    cfg.hot_spin_iters   = (physical_cores <= 8) ? 4096u : 2048u;
    cfg.warm_pause_burst = 4u;
    cfg.yield_after_us   = is_windows ? 2000u : 4000u;
    cfg.sleep_after_us   = 20000u;
    return cfg;
}

// ----------------------------------------------------------------------------
// 4. Register-stationary multi-column (M=1..4) Q8_0 (block-32) GEMV micro-kernel
// ----------------------------------------------------------------------------

inline constexpr int kQ8_0BlockSize = 32;

struct BlockQ8_0 {
    float  d;
    int8_t qs[kQ8_0BlockSize];
};

static_assert(sizeof(BlockQ8_0) == 36, "BlockQ8_0 must be 4-byte scale + 32 int8 weights");

// Utility: quantize a contiguous FP32 row of length n_in (multiple of 32) into Q8_0 blocks.
inline void quantize_row_q8_0(
    const float* src,
    BlockQ8_0* dst,
    int n_in) noexcept {
    const int n_blocks = n_in / kQ8_0BlockSize;
    for (int b = 0; b < n_blocks; ++b) {
        const float* x = src + static_cast<size_t>(b) * kQ8_0BlockSize;
        float amax = 0.0f;
        for (int i = 0; i < kQ8_0BlockSize; ++i) {
            const float v = std::fabs(x[i]);
            if (v > amax) {
                amax = v;
            }
        }
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? (1.0f / d) : 0.0f;
        dst[b].d = d;
        for (int i = 0; i < kQ8_0BlockSize; ++i) {
            const int q = static_cast<int>(std::lrint(x[i] * id));
            const int clamped = q < -127 ? -127 : (q > 127 ? 127 : q);
            dst[b].qs[i] = static_cast<int8_t>(clamped);
        }
    }
}

namespace detail {

#if defined(__x86_64__) || defined(_M_X64)
// Unpack 16 int8 weights into 4 __m128 FP32 vectors using baseline SSE2.
inline void unpack_16x_i8_to_f32_sse2(
    const int8_t* __restrict qs,
    __m128& w0,
    __m128& w1,
    __m128& w2,
    __m128& w3) noexcept {
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i zero  = _mm_setzero_si128();
    const __m128i sign8 = _mm_cmpgt_epi8(zero, bytes);

    const __m128i lo16 = _mm_unpacklo_epi8(bytes, sign8);
    const __m128i hi16 = _mm_unpackhi_epi8(bytes, sign8);

    const __m128i sign16_lo = _mm_cmpgt_epi16(zero, lo16);
    const __m128i sign16_hi = _mm_cmpgt_epi16(zero, hi16);

    w0 = _mm_cvtepi32_ps(_mm_unpacklo_epi16(lo16, sign16_lo));
    w1 = _mm_cvtepi32_ps(_mm_unpackhi_epi16(lo16, sign16_lo));
    w2 = _mm_cvtepi32_ps(_mm_unpacklo_epi16(hi16, sign16_hi));
    w3 = _mm_cvtepi32_ps(_mm_unpackhi_epi16(hi16, sign16_hi));
}

inline float hsum_sse2(__m128 v) noexcept {
    __m128 shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}
#endif

// Helper: prefetch 2 Q8_0 blocks (72 B, straddling 2 cache lines) safely.
inline void prefetch_q8_0_pair_nta(const BlockQ8_0* pf_row_w, int b, int n_blocks) noexcept {
    const auto* p = reinterpret_cast<const uint8_t*>(&pf_row_w[b]);
    prefetch_nta(p);
    if (b + 1 < n_blocks) {
        prefetch_nta(p + kZen5CacheLineBytes);
    }
}

inline void gemv_q8_0_m1_range(
    const BlockQ8_0* __restrict weights,
    const float* __restrict x0,
    float* __restrict y0,
    int n_in,
    int r0,
    int r1,
    bool use_nta_prefetch) noexcept {
    const int n_blocks = n_in / kQ8_0BlockSize;
    for (int r = r0; r < r1; ++r) {
        const BlockQ8_0* __restrict row_w =
            weights + static_cast<size_t>(r) * static_cast<size_t>(n_blocks);
        const BlockQ8_0* __restrict pf_row_w =
            (use_nta_prefetch && (r + 2 < r1))
                ? (weights + static_cast<size_t>(r + 2) * static_cast<size_t>(n_blocks))
                : nullptr;

        float acc0 = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            if (pf_row_w != nullptr && (b & 1) == 0) {
                prefetch_q8_0_pair_nta(pf_row_w, b, n_blocks);
            }
            const BlockQ8_0& blk = row_w[b];
            const float* __restrict x0b = x0 + static_cast<size_t>(b) * kQ8_0BlockSize;
#if defined(__x86_64__) || defined(_M_X64)
            __m128 v0 = _mm_setzero_ps();
            for (int half = 0; half < 32; half += 16) {
                __m128 w0, w1, w2, w3;
                unpack_16x_i8_to_f32_sse2(blk.qs + half, w0, w1, w2, w3);
                v0 = _mm_add_ps(v0, _mm_mul_ps(w0, _mm_loadu_ps(x0b + half + 0)));
                v0 = _mm_add_ps(v0, _mm_mul_ps(w1, _mm_loadu_ps(x0b + half + 4)));
                v0 = _mm_add_ps(v0, _mm_mul_ps(w2, _mm_loadu_ps(x0b + half + 8)));
                v0 = _mm_add_ps(v0, _mm_mul_ps(w3, _mm_loadu_ps(x0b + half + 12)));
            }
            acc0 += blk.d * hsum_sse2(v0);
#else
            float bsum0 = 0.0f;
            for (int i = 0; i < kQ8_0BlockSize; ++i) {
                bsum0 += static_cast<float>(blk.qs[i]) * x0b[i];
            }
            acc0 += blk.d * bsum0;
#endif
        }
        y0[r] = acc0;
    }
}

inline void gemv_q8_0_m1(
    const BlockQ8_0* __restrict weights,
    const float* __restrict x0,
    float* __restrict y0,
    int n_in,
    int n_out,
    bool use_nta_prefetch) noexcept {
    gemv_q8_0_m1_range(weights, x0, y0, n_in, 0, n_out, use_nta_prefetch);
}

inline void gemv_q8_0_m2_range(
    const BlockQ8_0* __restrict weights,
    const float* __restrict x,
    float* __restrict y,
    int n_in,
    int n_out,
    int r0,
    int r1,
    bool use_nta_prefetch) noexcept {
    const int n_blocks = n_in / kQ8_0BlockSize;
    const float* __restrict x0 = x;
    const float* __restrict x1 = x + static_cast<size_t>(n_in);
    float* __restrict y0 = y;
    float* __restrict y1 = y + static_cast<size_t>(n_out);

    for (int r = r0; r < r1; ++r) {
        const BlockQ8_0* __restrict row_w =
            weights + static_cast<size_t>(r) * static_cast<size_t>(n_blocks);
        const BlockQ8_0* __restrict pf_row_w =
            (use_nta_prefetch && (r + 2 < r1))
                ? (weights + static_cast<size_t>(r + 2) * static_cast<size_t>(n_blocks))
                : nullptr;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            if (pf_row_w != nullptr && (b & 1) == 0) {
                prefetch_q8_0_pair_nta(pf_row_w, b, n_blocks);
            }
            const BlockQ8_0& blk = row_w[b];
            const size_t base = static_cast<size_t>(b) * kQ8_0BlockSize;
            const float* __restrict x0b = x0 + base;
            const float* __restrict x1b = x1 + base;
#if defined(__x86_64__) || defined(_M_X64)
            __m128 v0 = _mm_setzero_ps();
            __m128 v1 = _mm_setzero_ps();
            for (int half = 0; half < 32; half += 16) {
                __m128 w0, w1, w2, w3;
                unpack_16x_i8_to_f32_sse2(blk.qs + half, w0, w1, w2, w3);
                v0 = _mm_add_ps(v0, _mm_mul_ps(w0, _mm_loadu_ps(x0b + half + 0)));
                v1 = _mm_add_ps(v1, _mm_mul_ps(w0, _mm_loadu_ps(x1b + half + 0)));
                v0 = _mm_add_ps(v0, _mm_mul_ps(w1, _mm_loadu_ps(x0b + half + 4)));
                v1 = _mm_add_ps(v1, _mm_mul_ps(w1, _mm_loadu_ps(x1b + half + 4)));
                v0 = _mm_add_ps(v0, _mm_mul_ps(w2, _mm_loadu_ps(x0b + half + 8)));
                v1 = _mm_add_ps(v1, _mm_mul_ps(w2, _mm_loadu_ps(x1b + half + 8)));
                v0 = _mm_add_ps(v0, _mm_mul_ps(w3, _mm_loadu_ps(x0b + half + 12)));
                v1 = _mm_add_ps(v1, _mm_mul_ps(w3, _mm_loadu_ps(x1b + half + 12)));
            }
            acc0 += blk.d * hsum_sse2(v0);
            acc1 += blk.d * hsum_sse2(v1);
#else
            float bsum0 = 0.0f, bsum1 = 0.0f;
            for (int i = 0; i < kQ8_0BlockSize; ++i) {
                const float w = static_cast<float>(blk.qs[i]);
                bsum0 += w * x0b[i];
                bsum1 += w * x1b[i];
            }
            acc0 += blk.d * bsum0;
            acc1 += blk.d * bsum1;
#endif
        }
        y0[r] = acc0;
        y1[r] = acc1;
    }
}

inline void gemv_q8_0_m2(
    const BlockQ8_0* __restrict weights,
    const float* __restrict x,
    float* __restrict y,
    int n_in,
    int n_out,
    bool use_nta_prefetch) noexcept {
    gemv_q8_0_m2_range(weights, x, y, n_in, n_out, 0, n_out, use_nta_prefetch);
}

inline void gemv_q8_0_m3_range(
    const BlockQ8_0* __restrict weights,
    const float* __restrict x,
    float* __restrict y,
    int n_in,
    int n_out,
    int r0,
    int r1,
    bool use_nta_prefetch) noexcept {
    const int n_blocks = n_in / kQ8_0BlockSize;
    const float* __restrict x0 = x;
    const float* __restrict x1 = x + static_cast<size_t>(n_in);
    const float* __restrict x2 = x + static_cast<size_t>(n_in) * 2u;
    float* __restrict y0 = y;
    float* __restrict y1 = y + static_cast<size_t>(n_out);
    float* __restrict y2 = y + static_cast<size_t>(n_out) * 2u;

    for (int r = r0; r < r1; ++r) {
        const BlockQ8_0* __restrict row_w =
            weights + static_cast<size_t>(r) * static_cast<size_t>(n_blocks);
        const BlockQ8_0* __restrict pf_row_w =
            (use_nta_prefetch && (r + 2 < r1))
                ? (weights + static_cast<size_t>(r + 2) * static_cast<size_t>(n_blocks))
                : nullptr;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            if (pf_row_w != nullptr && (b & 1) == 0) {
                prefetch_q8_0_pair_nta(pf_row_w, b, n_blocks);
            }
            const BlockQ8_0& blk = row_w[b];
            const size_t base = static_cast<size_t>(b) * kQ8_0BlockSize;
            const float* __restrict x0b = x0 + base;
            const float* __restrict x1b = x1 + base;
            const float* __restrict x2b = x2 + base;
#if defined(__x86_64__) || defined(_M_X64)
            __m128 v0 = _mm_setzero_ps();
            __m128 v1 = _mm_setzero_ps();
            __m128 v2 = _mm_setzero_ps();
            for (int half = 0; half < 32; half += 16) {
                __m128 w0, w1, w2, w3;
                unpack_16x_i8_to_f32_sse2(blk.qs + half, w0, w1, w2, w3);
                v0 = _mm_add_ps(v0, _mm_mul_ps(w0, _mm_loadu_ps(x0b + half + 0)));
                v1 = _mm_add_ps(v1, _mm_mul_ps(w0, _mm_loadu_ps(x1b + half + 0)));
                v2 = _mm_add_ps(v2, _mm_mul_ps(w0, _mm_loadu_ps(x2b + half + 0)));

                v0 = _mm_add_ps(v0, _mm_mul_ps(w1, _mm_loadu_ps(x0b + half + 4)));
                v1 = _mm_add_ps(v1, _mm_mul_ps(w1, _mm_loadu_ps(x1b + half + 4)));
                v2 = _mm_add_ps(v2, _mm_mul_ps(w1, _mm_loadu_ps(x2b + half + 4)));

                v0 = _mm_add_ps(v0, _mm_mul_ps(w2, _mm_loadu_ps(x0b + half + 8)));
                v1 = _mm_add_ps(v1, _mm_mul_ps(w2, _mm_loadu_ps(x1b + half + 8)));
                v2 = _mm_add_ps(v2, _mm_mul_ps(w2, _mm_loadu_ps(x2b + half + 8)));

                v0 = _mm_add_ps(v0, _mm_mul_ps(w3, _mm_loadu_ps(x0b + half + 12)));
                v1 = _mm_add_ps(v1, _mm_mul_ps(w3, _mm_loadu_ps(x1b + half + 12)));
                v2 = _mm_add_ps(v2, _mm_mul_ps(w3, _mm_loadu_ps(x2b + half + 12)));
            }
            acc0 += blk.d * hsum_sse2(v0);
            acc1 += blk.d * hsum_sse2(v1);
            acc2 += blk.d * hsum_sse2(v2);
#else
            float bsum0 = 0.0f, bsum1 = 0.0f, bsum2 = 0.0f;
            for (int i = 0; i < kQ8_0BlockSize; ++i) {
                const float w = static_cast<float>(blk.qs[i]);
                bsum0 += w * x0b[i];
                bsum1 += w * x1b[i];
                bsum2 += w * x2b[i];
            }
            acc0 += blk.d * bsum0;
            acc1 += blk.d * bsum1;
            acc2 += blk.d * bsum2;
#endif
        }
        y0[r] = acc0;
        y1[r] = acc1;
        y2[r] = acc2;
    }
}

inline void gemv_q8_0_m3(
    const BlockQ8_0* __restrict weights,
    const float* __restrict x,
    float* __restrict y,
    int n_in,
    int n_out,
    bool use_nta_prefetch) noexcept {
    gemv_q8_0_m3_range(weights, x, y, n_in, n_out, 0, n_out, use_nta_prefetch);
}

inline void gemv_q8_0_m4_range(
    const BlockQ8_0* __restrict weights,
    const float* __restrict x,
    float* __restrict y,
    int n_in,
    int n_out,
    int r0,
    int r1,
    bool use_nta_prefetch) noexcept {
    const int n_blocks = n_in / kQ8_0BlockSize;
    const float* __restrict x0 = x;
    const float* __restrict x1 = x + static_cast<size_t>(n_in);
    const float* __restrict x2 = x + static_cast<size_t>(n_in) * 2u;
    const float* __restrict x3 = x + static_cast<size_t>(n_in) * 3u;
    float* __restrict y0 = y;
    float* __restrict y1 = y + static_cast<size_t>(n_out);
    float* __restrict y2 = y + static_cast<size_t>(n_out) * 2u;
    float* __restrict y3 = y + static_cast<size_t>(n_out) * 3u;

    for (int r = r0; r < r1; ++r) {
        const BlockQ8_0* __restrict row_w =
            weights + static_cast<size_t>(r) * static_cast<size_t>(n_blocks);
        const BlockQ8_0* __restrict pf_row_w =
            (use_nta_prefetch && (r + 2 < r1))
                ? (weights + static_cast<size_t>(r + 2) * static_cast<size_t>(n_blocks))
                : nullptr;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            if (pf_row_w != nullptr && (b & 1) == 0) {
                prefetch_q8_0_pair_nta(pf_row_w, b, n_blocks);
            }
            const BlockQ8_0& blk = row_w[b];
            const size_t base = static_cast<size_t>(b) * kQ8_0BlockSize;
            const float* __restrict x0b = x0 + base;
            const float* __restrict x1b = x1 + base;
            const float* __restrict x2b = x2 + base;
            const float* __restrict x3b = x3 + base;
#if defined(__x86_64__) || defined(_M_X64)
            __m128 v0 = _mm_setzero_ps();
            __m128 v1 = _mm_setzero_ps();
            __m128 v2 = _mm_setzero_ps();
            __m128 v3 = _mm_setzero_ps();
            for (int half = 0; half < 32; half += 16) {
                __m128 w0, w1, w2, w3;
                unpack_16x_i8_to_f32_sse2(blk.qs + half, w0, w1, w2, w3);

                v0 = _mm_add_ps(v0, _mm_mul_ps(w0, _mm_loadu_ps(x0b + half + 0)));
                v1 = _mm_add_ps(v1, _mm_mul_ps(w0, _mm_loadu_ps(x1b + half + 0)));
                v2 = _mm_add_ps(v2, _mm_mul_ps(w0, _mm_loadu_ps(x2b + half + 0)));
                v3 = _mm_add_ps(v3, _mm_mul_ps(w0, _mm_loadu_ps(x3b + half + 0)));

                v0 = _mm_add_ps(v0, _mm_mul_ps(w1, _mm_loadu_ps(x0b + half + 4)));
                v1 = _mm_add_ps(v1, _mm_mul_ps(w1, _mm_loadu_ps(x1b + half + 4)));
                v2 = _mm_add_ps(v2, _mm_mul_ps(w1, _mm_loadu_ps(x2b + half + 4)));
                v3 = _mm_add_ps(v3, _mm_mul_ps(w1, _mm_loadu_ps(x3b + half + 4)));

                v0 = _mm_add_ps(v0, _mm_mul_ps(w2, _mm_loadu_ps(x0b + half + 8)));
                v1 = _mm_add_ps(v1, _mm_mul_ps(w2, _mm_loadu_ps(x1b + half + 8)));
                v2 = _mm_add_ps(v2, _mm_mul_ps(w2, _mm_loadu_ps(x2b + half + 8)));
                v3 = _mm_add_ps(v3, _mm_mul_ps(w2, _mm_loadu_ps(x3b + half + 8)));

                v0 = _mm_add_ps(v0, _mm_mul_ps(w3, _mm_loadu_ps(x0b + half + 12)));
                v1 = _mm_add_ps(v1, _mm_mul_ps(w3, _mm_loadu_ps(x1b + half + 12)));
                v2 = _mm_add_ps(v2, _mm_mul_ps(w3, _mm_loadu_ps(x2b + half + 12)));
                v3 = _mm_add_ps(v3, _mm_mul_ps(w3, _mm_loadu_ps(x3b + half + 12)));
            }
            acc0 += blk.d * hsum_sse2(v0);
            acc1 += blk.d * hsum_sse2(v1);
            acc2 += blk.d * hsum_sse2(v2);
            acc3 += blk.d * hsum_sse2(v3);
#else
            float bsum0 = 0.0f, bsum1 = 0.0f, bsum2 = 0.0f, bsum3 = 0.0f;
            for (int i = 0; i < kQ8_0BlockSize; ++i) {
                const float w = static_cast<float>(blk.qs[i]);
                bsum0 += w * x0b[i];
                bsum1 += w * x1b[i];
                bsum2 += w * x2b[i];
                bsum3 += w * x3b[i];
            }
            acc0 += blk.d * bsum0;
            acc1 += blk.d * bsum1;
            acc2 += blk.d * bsum2;
            acc3 += blk.d * bsum3;
#endif
        }
        y0[r] = acc0;
        y1[r] = acc1;
        y2[r] = acc2;
        y3[r] = acc3;
    }
}

inline void gemv_q8_0_m4(
    const BlockQ8_0* __restrict weights,
    const float* __restrict x,
    float* __restrict y,
    int n_in,
    int n_out,
    bool use_nta_prefetch) noexcept {
    gemv_q8_0_m4_range(weights, x, y, n_in, n_out, 0, n_out, use_nta_prefetch);
}

}  // namespace detail

// Multi-column Q8_0 GEMV micro-kernel:
//   weights: [n_out, n_in / 32] Q8_0 blocks (row-major by output neuron)
//   x      : [M, n_in] FP32 input activations (row-major by token column)
//   y      : [M, n_out] FP32 output activations (row-major by token column)
//   M      : number of token columns (fast path for M = 1..4; tiles M > 4 in groups of 4)
//   use_nta_prefetch: when true, issues _MM_HINT_NTA prefetches 2 rows ahead
inline void zen5_gemv_q8_0_multicol(
    const BlockQ8_0* weights,
    const float* x,
    float* y,
    int n_in,
    int n_out,
    int M,
    bool use_nta_prefetch = false) noexcept {
    if (weights == nullptr || x == nullptr || y == nullptr ||
        n_in <= 0 || n_out <= 0 || M <= 0 || (n_in % kQ8_0BlockSize) != 0) {
        return;
    }

    int col = 0;
    while (col < M) {
        const int rem = M - col;
        const int step = rem >= 4 ? 4 : rem;
        const float* x_tile = x + static_cast<size_t>(col) * static_cast<size_t>(n_in);
        float* y_tile = y + static_cast<size_t>(col) * static_cast<size_t>(n_out);

        switch (step) {
            case 4:
                detail::gemv_q8_0_m4(weights, x_tile, y_tile, n_in, n_out, use_nta_prefetch);
                break;
            case 3:
                detail::gemv_q8_0_m3(weights, x_tile, y_tile, n_in, n_out, use_nta_prefetch);
                break;
            case 2:
                detail::gemv_q8_0_m2(weights, x_tile, y_tile, n_in, n_out, use_nta_prefetch);
                break;
            case 1:
            default:
                detail::gemv_q8_0_m1(weights, x_tile, y_tile, n_in, n_out, use_nta_prefetch);
                break;
        }
        col += step;
    }
}

// L2-resident row-tiled multi-column Q8_0 GEMV:
// Processes rows in L2-resident tiles planned by `plan_zen5_l2_tile`, executing the exact
// same per-row arithmetic order as `zen5_gemv_q8_0_multicol` (bitwise identical, Delta-KLD = 0).
inline void zen5_gemv_q8_0_multicol_tiled(
    const BlockQ8_0* weights,
    const float* x,
    float* y,
    int n_in,
    int n_out,
    int M,
    bool use_nta_prefetch = false) noexcept {
    if (weights == nullptr || x == nullptr || y == nullptr ||
        n_in <= 0 || n_out <= 0 || M <= 0 || (n_in % kQ8_0BlockSize) != 0) {
        return;
    }

    const size_t n_blocks = static_cast<size_t>(n_in / kQ8_0BlockSize);
    const size_t row_bytes = n_blocks * sizeof(BlockQ8_0);
    const size_t act_bytes = static_cast<size_t>(n_in) * sizeof(float);
    const Zen5TilePlan tile = plan_zen5_l2_tile(row_bytes, n_out, M, act_bytes);
    const int step_rows = tile.tile_rows > 0 ? tile.tile_rows : n_out;

    for (int r0 = 0; r0 < n_out; r0 += step_rows) {
        const int r1 = (r0 + step_rows < n_out) ? (r0 + step_rows) : n_out;
        int col = 0;
        while (col < M) {
            const int rem = M - col;
            const int step = rem >= 4 ? 4 : rem;
            const float* x_tile = x + static_cast<size_t>(col) * static_cast<size_t>(n_in);
            float* y_tile = y + static_cast<size_t>(col) * static_cast<size_t>(n_out);

            switch (step) {
                case 4:
                    detail::gemv_q8_0_m4_range(weights, x_tile, y_tile, n_in, n_out, r0, r1, use_nta_prefetch);
                    break;
                case 3:
                    detail::gemv_q8_0_m3_range(weights, x_tile, y_tile, n_in, n_out, r0, r1, use_nta_prefetch);
                    break;
                case 2:
                    detail::gemv_q8_0_m2_range(weights, x_tile, y_tile, n_in, n_out, r0, r1, use_nta_prefetch);
                    break;
                case 1:
                default:
                    detail::gemv_q8_0_m1_range(weights, x_tile, y_tile, n_in, r0, r1, use_nta_prefetch);
                    break;
            }
            col += step;
        }
    }
}

}  // namespace strata::kernels
