#include "strata/kernels/zen5_expert_fastpath.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using strata::kernels::BlockQ8_0;
using strata::kernels::LargePageBuffer;
using strata::kernels::Zen5FastpathConfig;
using strata::kernels::alloc_large_page_buffer;
using strata::kernels::free_large_page_buffer;
using strata::kernels::kEnvZen5LargePages;
using strata::kernels::kEnvZen5MulticolGemv;
using strata::kernels::kEnvZen5NtaPrefetch;
using strata::kernels::kQ8_0BlockSize;
using strata::kernels::prefetch_nta;
using strata::kernels::quantize_row_q8_0;
using strata::kernels::query_zen5_fastpath_config;
using strata::kernels::zen5_gemv_q8_0_multicol;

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

// Independent single-column Q8_0 GEMV reference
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

bool test_env_default_off() {
    std::printf("[Test A] Default OFF env checks (Delta-KLD = 0)\n");

    // Ensure unset first
    set_env_var(kEnvZen5LargePages, nullptr);
    set_env_var(kEnvZen5NtaPrefetch, nullptr);
    set_env_var(kEnvZen5MulticolGemv, nullptr);

    const Zen5FastpathConfig def_cfg = query_zen5_fastpath_config();
    if (def_cfg.large_pages || def_cfg.nta_prefetch || def_cfg.multicol_gemv ||
        def_cfg.any_enabled()) {
        std::fprintf(stderr, "FAIL: Expected all Zen5 fastpath switches default OFF\n");
        return false;
    }

    // Verify opt-in activation works for each switch independently
    set_env_var(kEnvZen5LargePages, "1");
    set_env_var(kEnvZen5NtaPrefetch, "1");
    set_env_var(kEnvZen5MulticolGemv, "1");
    const Zen5FastpathConfig on_cfg = query_zen5_fastpath_config();
    if (!on_cfg.large_pages || !on_cfg.nta_prefetch || !on_cfg.multicol_gemv ||
        !on_cfg.any_enabled()) {
        std::fprintf(stderr, "FAIL: Expected Zen5 fastpath switches to enable when set to 1\n");
        return false;
    }

    // Verify explicit "0" turns them OFF
    set_env_var(kEnvZen5LargePages, "0");
    set_env_var(kEnvZen5NtaPrefetch, "0");
    set_env_var(kEnvZen5MulticolGemv, "0");
    const Zen5FastpathConfig zero_cfg = query_zen5_fastpath_config();
    if (zero_cfg.any_enabled()) {
        std::fprintf(stderr, "FAIL: Expected Zen5 fastpath switches OFF when set to 0\n");
        return false;
    }

    // Clean up back to unset
    set_env_var(kEnvZen5LargePages, nullptr);
    set_env_var(kEnvZen5NtaPrefetch, nullptr);
    set_env_var(kEnvZen5MulticolGemv, nullptr);

    std::printf("  PASS: default OFF verified (large_pages=0, nta_prefetch=0, multicol_gemv=0, Delta-KLD=0)\n");
    return true;
}

bool test_large_page_allocator_roundtrip() {
    std::printf("[Test B] Large-page allocator roundtrip (4 MiB)\n");
    constexpr size_t kAllocBytes = 4u * 1024u * 1024u;

    LargePageBuffer buf = alloc_large_page_buffer(kAllocBytes, true);
    if (buf.ptr == nullptr) {
        std::fprintf(stderr, "FAIL: alloc_large_page_buffer returned nullptr\n");
        return false;
    }
    if (buf.allocated_bytes < kAllocBytes || buf.requested_bytes != kAllocBytes) {
        std::fprintf(stderr, "FAIL: unexpected allocated_bytes=%zu requested_bytes=%zu\n",
                     buf.allocated_bytes, buf.requested_bytes);
        free_large_page_buffer(buf);
        return false;
    }

    // Write deterministic 64-bit pattern across entire 4 MiB buffer
    auto* words = static_cast<uint64_t*>(buf.ptr);
    const size_t n_words = kAllocBytes / sizeof(uint64_t);
    for (size_t i = 0; i < n_words; ++i) {
        words[i] = (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL) ^ 0xA5A55A5AF0F00F0FULL;
    }

    // Exercise NTA prefetch wrapper on buffer addresses
    prefetch_nta(buf.ptr);
    prefetch_nta(static_cast<const uint8_t*>(buf.ptr) + 4096);

    // Verify full read-back pattern
    for (size_t i = 0; i < n_words; ++i) {
        const uint64_t expected =
            (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL) ^ 0xA5A55A5AF0F00F0FULL;
        if (words[i] != expected) {
            std::fprintf(stderr, "FAIL: pattern mismatch at word %zu\n", i);
            free_large_page_buffer(buf);
            return false;
        }
    }

    const size_t alloc_bytes = buf.allocated_bytes;
    const size_t page_bytes = buf.page_size_bytes;
    const bool used_lp = buf.used_large_pages;

    free_large_page_buffer(buf);
    if (buf.ptr != nullptr || buf.allocated_bytes != 0 || buf.used_large_pages) {
        std::fprintf(stderr, "FAIL: free_large_page_buffer did not reset buffer metadata\n");
        return false;
    }

    std::printf("  PASS: 4 MiB roundtrip verified (allocated_bytes=%zu, page_size=%zu, used_large_pages=%s)\n",
                alloc_bytes, page_bytes, used_lp ? "true" : "false");
    return true;
}

bool test_multicol_gemv_and_benchmark() {
    std::printf("[Test C] Multi-column (M=1..4) Q8_0 GEMV on Qwen4 expert shape (n_in=2048, n_out=512)\n");

    constexpr int kNIn  = 2048;
    constexpr int kNOut = 512;
    constexpr int kMaxM = 4;
    constexpr int kBlocksPerRow = kNIn / kQ8_0BlockSize;

    // Allocate weight matrix in large-page buffer to exercise full fastpath
    const size_t w_bytes =
        static_cast<size_t>(kNOut) * static_cast<size_t>(kBlocksPerRow) * sizeof(BlockQ8_0);
    LargePageBuffer w_buf = alloc_large_page_buffer(w_bytes, true);
    if (w_buf.ptr == nullptr) {
        std::fprintf(stderr, "FAIL: failed to allocate weight buffer\n");
        return false;
    }
    auto* weights = static_cast<BlockQ8_0*>(w_buf.ptr);

    uint32_t rng = 0x12345678u;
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

    // Compute reference outputs for all 4 columns via single-column reference
    std::vector<float> y_ref(static_cast<size_t>(kMaxM) * static_cast<size_t>(kNOut), 0.0f);
    for (int m = 0; m < kMaxM; ++m) {
        ref_gemv_q8_0_single(
            weights,
            x.data() + static_cast<size_t>(m) * static_cast<size_t>(kNIn),
            y_ref.data() + static_cast<size_t>(m) * static_cast<size_t>(kNOut),
            kNIn,
            kNOut);
    }

    // Verify M = 1, 2, 3, 4 both with NTA prefetch OFF and ON
    for (int pf = 0; pf <= 1; ++pf) {
        const bool use_nta = (pf == 1);
        for (int M = 1; M <= kMaxM; ++M) {
            std::vector<float> y_out(static_cast<size_t>(M) * static_cast<size_t>(kNOut), 0.0f);
            zen5_gemv_q8_0_multicol(weights, x.data(), y_out.data(), kNIn, kNOut, M, use_nta);

            float max_abs_err = 0.0f;
            for (size_t i = 0; i < y_out.size(); ++i) {
                const float err = std::fabs(y_out[i] - y_ref[i]);
                if (err > max_abs_err) {
                    max_abs_err = err;
                }
            }
            std::printf("  M=%d (nta_prefetch=%d): max_abs_err=%.9e\n",
                        M, pf, static_cast<double>(max_abs_err));
            if (!(max_abs_err < 1e-5f)) {
                std::fprintf(stderr, "FAIL: max_abs_err=%.9e >= 1e-5 for M=%d (nta=%d)\n",
                             static_cast<double>(max_abs_err), M, pf);
                free_large_page_buffer(w_buf);
                return false;
            }
        }
    }

    // Benchmark M=4 multi-column vs 4x single-column calls
    constexpr int kWarmupIters = 10;
    constexpr int kBenchIters  = 200;
    std::vector<float> y_bench(static_cast<size_t>(kMaxM) * static_cast<size_t>(kNOut), 0.0f);
    volatile float sink = 0.0f;

    // Warmup
    for (int it = 0; it < kWarmupIters; ++it) {
        for (int m = 0; m < kMaxM; ++m) {
            zen5_gemv_q8_0_multicol(
                weights,
                x.data() + static_cast<size_t>(m) * static_cast<size_t>(kNIn),
                y_bench.data() + static_cast<size_t>(m) * static_cast<size_t>(kNOut),
                kNIn,
                kNOut,
                1,
                false);
        }
        zen5_gemv_q8_0_multicol(weights, x.data(), y_bench.data(), kNIn, kNOut, 4, true);
    }

    // 4x single-column timing
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kBenchIters; ++it) {
        for (int m = 0; m < kMaxM; ++m) {
            zen5_gemv_q8_0_multicol(
                weights,
                x.data() + static_cast<size_t>(m) * static_cast<size_t>(kNIn),
                y_bench.data() + static_cast<size_t>(m) * static_cast<size_t>(kNOut),
                kNIn,
                kNOut,
                1,
                false);
        }
        sink = sink + y_bench[static_cast<size_t>(it % kNOut)];
    }
    const auto t1 = std::chrono::steady_clock::now();

    // M=4 multi-column (NTA prefetch OFF)
    const auto t2 = std::chrono::steady_clock::now();
    for (int it = 0; it < kBenchIters; ++it) {
        zen5_gemv_q8_0_multicol(weights, x.data(), y_bench.data(), kNIn, kNOut, 4, false);
        sink = sink + y_bench[static_cast<size_t>(it % kNOut)];
    }
    const auto t3 = std::chrono::steady_clock::now();

    // M=4 multi-column (NTA prefetch ON)
    const auto t4 = std::chrono::steady_clock::now();
    for (int it = 0; it < kBenchIters; ++it) {
        zen5_gemv_q8_0_multicol(weights, x.data(), y_bench.data(), kNIn, kNOut, 4, true);
        sink = sink + y_bench[static_cast<size_t>(it % kNOut)];
    }
    const auto t5 = std::chrono::steady_clock::now();

    const double us_4x1 =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / kBenchIters;
    const double us_m4_no_nta =
        std::chrono::duration<double, std::micro>(t3 - t2).count() / kBenchIters;
    const double us_m4_nta =
        std::chrono::duration<double, std::micro>(t5 - t4).count() / kBenchIters;

    const double speedup_no_nta = us_4x1 / us_m4_no_nta;
    const double speedup_nta    = us_4x1 / us_m4_nta;

    std::printf("  Bench (%d iters, Qwen4 2048x512 Q8_0, weight_bytes=%zu):\n", kBenchIters, w_bytes);
    std::printf("    4x single-column (M=1)      : %.2f us/call\n", us_4x1);
    std::printf("    multi-col (M=4, nta=0)      : %.2f us/call (speedup = %.2fx)\n",
                us_m4_no_nta, speedup_no_nta);
    std::printf("    multi-col (M=4, nta=1)      : %.2f us/call (speedup = %.2fx)\n",
                us_m4_nta, speedup_nta);
    (void)sink;

    free_large_page_buffer(w_buf);
    std::printf("  PASS: multi-column Q8_0 GEMV accuracy & benchmark verified\n");
    return true;
}

}  // namespace

int main() {
    bool ok = true;
    ok = test_env_default_off() && ok;
    ok = test_large_page_allocator_roundtrip() && ok;
    ok = test_multicol_gemv_and_benchmark() && ok;

    if (!ok) {
        std::fprintf(stderr, "OVERALL: FAIL\n");
        return 1;
    }
    std::printf("OVERALL: PASS (all PR #16 Package H2 checks succeeded)\n");
    return 0;
}
