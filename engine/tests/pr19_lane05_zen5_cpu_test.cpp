// engine/tests/pr19_lane05_zen5_cpu_test.cpp
// PR #19 Lane 05: Zen 5 (Ryzen 7 9700X) AVX-512 CPU Engine & Thread Pool verification.
// Win11-portable C++17 test (MSVC/Clang-CL + GCC).

#include "strata/kernels/zen5_expert_fastpath.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using strata::kernels::BlockQ8_0;
using strata::kernels::CacheLinePadded;
using strata::kernels::LargePageBuffer;
using strata::kernels::Zen5FastpathConfig;
using strata::kernels::Zen5SpinConfig;
using strata::kernels::Zen5ThreadPartition;
using strata::kernels::Zen5TilePlan;
using strata::kernels::alloc_large_page_buffer;
using strata::kernels::free_large_page_buffer;
using strata::kernels::kEnvZen5AdaptiveSpin;
using strata::kernels::kEnvZen5L2TileBlocking;
using strata::kernels::kEnvZen5LargePages;
using strata::kernels::kEnvZen5MulticolGemv;
using strata::kernels::kEnvZen5NtaPrefetch;
using strata::kernels::kQ8_0BlockSize;
using strata::kernels::kZen5CacheLineBytes;
using strata::kernels::kZen5L2Bytes;
using strata::kernels::kZen5LogicalThreads;
using strata::kernels::kZen5PhysicalCores;
using strata::kernels::plan_zen5_adaptive_spin;
using strata::kernels::plan_zen5_l2_tile;
using strata::kernels::plan_zen5_thread_partition;
using strata::kernels::prefetch_nta;
using strata::kernels::prefetch_row_lines;
using strata::kernels::prefetch_t0;
using strata::kernels::prefetch_t1;
using strata::kernels::quantize_row_q8_0;
using strata::kernels::query_zen5_fastpath_config;
using strata::kernels::zen5_gemv_q8_0_multicol;
using strata::kernels::zen5_gemv_q8_0_multicol_tiled;
using strata::kernels::zen5_thread_row_range;

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

uint32_t xorshift32(uint32_t& state) {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

float rand_uniform(uint32_t& state, float lo, float hi) {
    const float u = static_cast<float>(xorshift32(state) & 0x00FFFFFFu) /
                    static_cast<float>(0x01000000u);
    return lo + (hi - lo) * u;
}

void ref_gemv_q8_0_single(
    const BlockQ8_0* weights,
    const float* x,
    float* y,
    int n_in,
    int n_out) {
    const int n_blocks = n_in / kQ8_0BlockSize;
    for (int r = 0; r < n_out; ++r) {
        const BlockQ8_0* row_w =
            weights + static_cast<size_t>(r) * static_cast<size_t>(n_blocks);
        float acc = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const BlockQ8_0& blk = row_w[b];
            float bsum = 0.0f;
            const size_t base = static_cast<size_t>(b) * kQ8_0BlockSize;
            for (int i = 0; i < kQ8_0BlockSize; ++i) {
                bsum += static_cast<float>(blk.qs[i]) * x[base + static_cast<size_t>(i)];
            }
            acc += blk.d * bsum;
        }
        y[r] = acc;
    }
}

bool test_opt_in_default_off() {
    std::printf("[Test 1] Opt-in default-OFF invariants (all 5 Zen 5 switches, Delta-KLD = 0)\n");
    const char* envs[] = {
        kEnvZen5LargePages,
        kEnvZen5NtaPrefetch,
        kEnvZen5MulticolGemv,
        kEnvZen5L2TileBlocking,
        kEnvZen5AdaptiveSpin,
    };
    for (const char* e : envs) {
        set_env_var(e, nullptr);
    }

    const Zen5FastpathConfig def_cfg = query_zen5_fastpath_config();
    if (def_cfg.large_pages || def_cfg.nta_prefetch || def_cfg.multicol_gemv ||
        def_cfg.l2_tile_blocking || def_cfg.adaptive_spin || def_cfg.any_enabled()) {
        std::fprintf(stderr, "FAIL: expected all 5 Zen 5 switches default OFF\n");
        return false;
    }

    set_env_var(kEnvZen5L2TileBlocking, "1");
    set_env_var(kEnvZen5AdaptiveSpin, "true");
    const Zen5FastpathConfig on_cfg = query_zen5_fastpath_config();
    if (!on_cfg.l2_tile_blocking || !on_cfg.adaptive_spin || !on_cfg.any_enabled() ||
        on_cfg.large_pages || on_cfg.nta_prefetch || on_cfg.multicol_gemv) {
        std::fprintf(stderr, "FAIL: unexpected opt-in switch state\n");
        return false;
    }

    for (const char* e : envs) {
        set_env_var(e, "0");
    }
    if (query_zen5_fastpath_config().any_enabled()) {
        std::fprintf(stderr, "FAIL: explicit 0 did not disable all switches\n");
        return false;
    }

    for (const char* e : envs) {
        set_env_var(e, nullptr);
    }
    std::printf("  PASS: all 5 Zen 5 opt-in switches verified default OFF\n");
    return true;
}

bool test_cache_line_alignment() {
    std::printf("[Test 2] Cache-line alignment & zero false sharing (alignas(64))\n");

    static_assert(kZen5CacheLineBytes == 64u, "Zen 5 cache line must be 64 bytes");
    static_assert(alignof(CacheLinePadded<std::atomic<uint64_t>>) == 64u,
                  "CacheLinePadded<atomic<uint64_t>> must be 64-byte aligned");
    static_assert(sizeof(CacheLinePadded<std::atomic<uint64_t>>) % 64u == 0u,
                  "CacheLinePadded<atomic<uint64_t>> size must be a multiple of 64");
    static_assert(alignof(CacheLinePadded<int32_t>) == 64u,
                  "CacheLinePadded<int32_t> must be 64-byte aligned");
    static_assert(sizeof(CacheLinePadded<int32_t>) == 64u,
                  "CacheLinePadded<int32_t> must occupy a full 64-byte cache line");

    CacheLinePadded<uint64_t> slots[kZen5LogicalThreads];
    for (int i = 0; i < kZen5LogicalThreads; ++i) {
        const auto addr = reinterpret_cast<uintptr_t>(&slots[i]);
        if ((addr % kZen5CacheLineBytes) != 0u) {
            std::fprintf(stderr, "FAIL: slot %d not 64-byte aligned\n", i);
            return false;
        }
        if (i > 0) {
            const auto prev = reinterpret_cast<uintptr_t>(&slots[i - 1]);
            const ptrdiff_t stride = static_cast<ptrdiff_t>(addr - prev);
            if (stride < static_cast<ptrdiff_t>(kZen5CacheLineBytes) ||
                (stride % static_cast<ptrdiff_t>(kZen5CacheLineBytes)) != 0) {
                std::fprintf(stderr, "FAIL: slot stride %td breaks cache-line isolation\n", stride);
                return false;
            }
        }
    }
    std::printf("  PASS: 16 worker slots verified at 64B alignment and 64B stride\n");
    return true;
}

bool test_l2_tile_sizing() {
    std::printf("[Test 3] Zen 5 1 MiB L2-resident tile blocking planner\n");

    // Empty edge case
    const Zen5TilePlan empty = plan_zen5_l2_tile(2304u, 0, 1, 8192u);
    if (empty.tile_rows != 0 || empty.prefetch_distance_bytes != 0 || !empty.fits_l2) {
        std::fprintf(stderr, "FAIL: empty tile plan mismatch\n");
        return false;
    }

    struct Case {
        size_t row_bytes;
        int n_rows;
        int n_tokens;
        size_t act_bytes;
    };
    const Case cases[] = {
        {512u,  512,  1, 4096u},
        {1152u, 1536, 4, 8192u},
        {2304u, 2048, 4, 8192u},
        {4096u, 4096, 8, 16384u},
        {8192u, 2560, 4, 16384u},
        {2304u, 7,    2, 8192u},
        {2304u, 1,    1, 8192u},
    };

    for (const Case& c : cases) {
        const Zen5TilePlan plan = plan_zen5_l2_tile(c.row_bytes, c.n_rows, c.n_tokens, c.act_bytes);
        if (plan.tile_rows < 1 || plan.tile_rows > c.n_rows) {
            std::fprintf(stderr, "FAIL: tile_rows=%d out of [1, %d]\n", plan.tile_rows, c.n_rows);
            return false;
        }
        if (!plan.fits_l2 || plan.estimated_l2_bytes > kZen5L2Bytes) {
            std::fprintf(stderr, "FAIL: tile plan exceeds 1 MiB L2 (est=%zu)\n", plan.estimated_l2_bytes);
            return false;
        }
        if (plan.tile_rows >= 8 && plan.tile_rows < c.n_rows && (plan.tile_rows % 8) != 0) {
            std::fprintf(stderr, "FAIL: tile_rows=%d not 8-row aligned\n", plan.tile_rows);
            return false;
        }
        if (plan.prefetch_distance_bytes < 1024u || plan.prefetch_distance_bytes > 4096u ||
            (plan.prefetch_distance_bytes % kZen5CacheLineBytes) != 0u) {
            std::fprintf(stderr, "FAIL: invalid prefetch_distance_bytes=%zu\n", plan.prefetch_distance_bytes);
            return false;
        }
    }
    std::printf("  PASS: L2 tile sizing verified across 7 expert shapes (all <= 1 MiB L2)\n");
    return true;
}

bool test_thread_partition_8c16t() {
    std::printf("[Test 4] Ryzen 7 9700X (8C/16T) thread partition & Win11 adaptive spin math\n");

    const Zen5ThreadPartition p_host =
        plan_zen5_thread_partition(kZen5PhysicalCores, kZen5LogicalThreads, true);
    if (p_host.physical_cores != 8 || p_host.logical_threads != 16 ||
        p_host.recommended_workers != 7 || p_host.total_participants != 8 ||
        !p_host.avoid_smt_siblings) {
        std::fprintf(stderr, "FAIL: 8C/16T host_works=true partition mismatch\n");
        return false;
    }

    const Zen5ThreadPartition p_nohost =
        plan_zen5_thread_partition(kZen5PhysicalCores, kZen5LogicalThreads, false);
    if (p_nohost.recommended_workers != 8 || p_nohost.total_participants != 8 ||
        !p_nohost.avoid_smt_siblings) {
        std::fprintf(stderr, "FAIL: 8C/16T host_works=false partition mismatch\n");
        return false;
    }

    const int row_counts[] = {0, 1, 7, 8, 9, 512, 1536, 2048, 2560, 4096};
    const int thread_counts[] = {1, 7, 8, 16};
    for (int nt : thread_counts) {
        for (int nr : row_counts) {
            int total = 0;
            int prev_r1 = 0;
            int min_len = nr + 1;
            int max_len = -1;
            for (int tid = 0; tid < nt; ++tid) {
                int r0 = -1, r1 = -1;
                zen5_thread_row_range(tid, nt, nr, r0, r1);
                if (r0 != prev_r1 || r1 < r0 || r1 > nr) {
                    std::fprintf(stderr, "FAIL: gap/overlap at tid=%d nt=%d nr=%d [%d,%d)\n",
                                 tid, nt, nr, r0, r1);
                    return false;
                }
                const int len = r1 - r0;
                total += len;
                prev_r1 = r1;
                if (len < min_len) min_len = len;
                if (len > max_len) max_len = len;
            }
            if (total != nr || prev_r1 != nr || (max_len - min_len) > 1) {
                std::fprintf(stderr, "FAIL: unbalanced or incomplete partition nt=%d nr=%d\n", nt, nr);
                return false;
            }
            int oob0 = -1, oob1 = -1;
            zen5_thread_row_range(nt, nt, nr, oob0, oob1);
            if (oob0 != 0 || oob1 != 0) {
                std::fprintf(stderr, "FAIL: out-of-bounds tid did not yield [0,0)\n");
                return false;
            }
        }
    }

    const Zen5SpinConfig win_spin = plan_zen5_adaptive_spin(8, true);
    const Zen5SpinConfig lin_spin = plan_zen5_adaptive_spin(8, false);
    if (win_spin.hot_spin_iters != 4096u || win_spin.warm_pause_burst != 4u ||
        win_spin.yield_after_us >= win_spin.sleep_after_us ||
        win_spin.yield_after_us >= lin_spin.yield_after_us) {
        std::fprintf(stderr, "FAIL: adaptive spin config invariant failed\n");
        return false;
    }

    std::printf("  PASS: 8C/16T thread partition (7w+1h=8) & Win11 spin config verified\n");
    return true;
}

bool test_numerical_parity_zero_kld() {
    std::printf("[Test 5] Numerical parity (Delta-KLD = 0): L2-tiled vs untiled & scalar ref\n");

    constexpr int kNIn  = 2048;
    constexpr int kNOut = 512;
    constexpr int kMaxM = 6;
    constexpr int kBlocksPerRow = kNIn / kQ8_0BlockSize;

    const size_t w_bytes =
        static_cast<size_t>(kNOut) * static_cast<size_t>(kBlocksPerRow) * sizeof(BlockQ8_0);
    LargePageBuffer w_buf = alloc_large_page_buffer(w_bytes, true);
    if (w_buf.ptr == nullptr) {
        std::fprintf(stderr, "FAIL: alloc_large_page_buffer failed\n");
        return false;
    }
    auto* weights = static_cast<BlockQ8_0*>(w_buf.ptr);

    uint32_t rng = 0x9700BEEFu;
    std::vector<float> tmp_row(kNIn);
    for (int r = 0; r < kNOut; ++r) {
        for (int c = 0; c < kNIn; ++c) {
            tmp_row[static_cast<size_t>(c)] = rand_uniform(rng, -0.5f, 0.5f);
        }
        quantize_row_q8_0(
            tmp_row.data(),
            weights + static_cast<size_t>(r) * static_cast<size_t>(kBlocksPerRow),
            kNIn);
    }

    std::vector<float> x(static_cast<size_t>(kMaxM) * static_cast<size_t>(kNIn));
    for (float& v : x) {
        v = rand_uniform(rng, -1.0f, 1.0f);
    }

    // Smoke-test all portable prefetch helpers on valid addresses
    prefetch_t0(weights);
    prefetch_t1(weights + 16);
    prefetch_nta(weights + 32);
    prefetch_row_lines(weights, static_cast<size_t>(kBlocksPerRow) * sizeof(BlockQ8_0), false);
    prefetch_row_lines(weights, static_cast<size_t>(kBlocksPerRow) * sizeof(BlockQ8_0), true);

    std::vector<float> y_ref(static_cast<size_t>(kMaxM) * static_cast<size_t>(kNOut), 0.0f);
    for (int m = 0; m < kMaxM; ++m) {
        ref_gemv_q8_0_single(
            weights,
            x.data() + static_cast<size_t>(m) * static_cast<size_t>(kNIn),
            y_ref.data() + static_cast<size_t>(m) * static_cast<size_t>(kNOut),
            kNIn,
            kNOut);
    }

    for (int pf = 0; pf <= 1; ++pf) {
        const bool use_nta = (pf == 1);
        for (int M = 1; M <= kMaxM; ++M) {
            std::vector<float> y_base(static_cast<size_t>(M) * static_cast<size_t>(kNOut), 0.0f);
            std::vector<float> y_tiled(static_cast<size_t>(M) * static_cast<size_t>(kNOut), 0.0f);

            zen5_gemv_q8_0_multicol(weights, x.data(), y_base.data(), kNIn, kNOut, M, use_nta);
            zen5_gemv_q8_0_multicol_tiled(weights, x.data(), y_tiled.data(), kNIn, kNOut, M, use_nta);

            float max_tile_diff = 0.0f;
            float max_ref_err = 0.0f;
            for (size_t i = 0; i < y_base.size(); ++i) {
                const float td = std::fabs(y_tiled[i] - y_base[i]);
                const float re = std::fabs(y_tiled[i] - y_ref[i]);
                if (td > max_tile_diff) max_tile_diff = td;
                if (re > max_ref_err) max_ref_err = re;
            }
            if (max_tile_diff != 0.0f) {
                std::fprintf(stderr, "FAIL: tiled vs untiled mismatch M=%d nta=%d diff=%.9e\n",
                             M, pf, static_cast<double>(max_tile_diff));
                free_large_page_buffer(w_buf);
                return false;
            }
            if (!(max_ref_err < 1e-5f)) {
                std::fprintf(stderr, "FAIL: scalar ref err M=%d nta=%d err=%.9e\n",
                             M, pf, static_cast<double>(max_ref_err));
                free_large_page_buffer(w_buf);
                return false;
            }
        }
    }

    free_large_page_buffer(w_buf);
    std::printf("  PASS: M=1..6 (nta=0/1) exact 0.0f tiled parity & <1e-5 scalar ref parity\n");
    return true;
}

}  // namespace

int main() {
    if (!test_opt_in_default_off()) return 1;
    if (!test_cache_line_alignment()) return 1;
    if (!test_l2_tile_sizing()) return 1;
    if (!test_thread_partition_8c16t()) return 1;
    if (!test_numerical_parity_zero_kld()) return 1;

    std::printf("OVERALL: PASS (PR #19 Lane 05 Zen 5 AVX-512 CPU Engine & Thread Pool - 5/5 tests passed)\n");
    return 0;
}
