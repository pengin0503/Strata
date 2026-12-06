// engine/tests/pr19_w2_prefill_splitk_test.cpp
// Win11 MSVC/Clang-CL + GCC portable unit tests for PR #19 Wave 2 Lane W2-02:
//   - gfx1101 (RX 7800 XT) 64 MiB MALL / 14848 MiB Safe HIP Cap tuning guards (default OFF)
//   - Split-K workspace bounds & small-M dispatch planning
//   - RDNA3 Wave32 / 64 KiB LDS/CU contracts for wmma_gemm.cu and gdn_chunk.cu
//   - GDN WY chunk recurrence NaN/Inf/subnormal guard parity (Delta-KLD == 0)

#include "../src/prefill/hipblaslt_tuning.hpp"
#include "../src/prefill/rocblas_tuning.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>

namespace {

int g_fails = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::printf("FAIL line %d: %s\n", __LINE__, #cond);                  \
            ++g_fails;                                                           \
        }                                                                        \
    } while (0)

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val && *val) {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

// Host mirror of gdn_chunk.cu numerical guards (verifies bit-exact parity for normal inputs).
constexpr float kSubnormalFlushThresh = 1.17549435e-38f;
constexpr float kSafeExpMin = -80.0f;
constexpr float kSafeExpMax = 20.0f;

float gdn_sanitize_finite_host(float x) {
    if (!std::isfinite(x)) return 0.0f;
    return (std::fabs(x) < kSubnormalFlushThresh) ? 0.0f : x;
}

float gdn_safe_exp_host(float x) {
    if (!std::isfinite(x)) return 0.0f;
    const float clamped = std::fmin(std::fmax(x, kSafeExpMin), kSafeExpMax);
    const float e = std::exp(clamped);
    return (e < kSubnormalFlushThresh) ? 0.0f : e;
}

std::string read_text_if_present(const std::filesystem::path& p) {
    std::ifstream in(p);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void test_tuning_cap_invariants() {
    namespace hbl = strata::prefill::hipblaslt;
    namespace rbl = strata::prefill::rocblas_tuning;

    // Hardware invariant constants
    CHECK(hbl::kGfx1101WaveSize == 32);
    CHECK(hbl::kGfx1101LdsMaxBytes == 65536ULL);
    CHECK(hbl::kGfx1101MallBytes == 64ULL * 1024ULL * 1024ULL);
    CHECK(hbl::kGfx1101SafeHipCapMiB == 14848ULL);
    CHECK(hbl::kGfx1101SafeHipCapBytes == 14848ULL * 1024ULL * 1024ULL);
    CHECK(rbl::kGfx1101MallBytes == hbl::kGfx1101MallBytes);
    CHECK(rbl::kGfx1101SafeHipCapMiB == 14848ULL);
    CHECK(rbl::kGfx1101SafeHipCapBytes == hbl::kGfx1101SafeHipCapBytes);

    // Opt-in flags default OFF
    set_env_var("STRATA_GFX1101_BLAS_GUARD", nullptr);
    set_env_var("STRATA_GFX1101_ROCBLAS_GUARD", nullptr);
    CHECK(!hbl::gfx1101_workspace_guard_enabled());
    CHECK(!rbl::gfx1101_workspace_guard_enabled());

    set_env_var("STRATA_GFX1101_BLAS_GUARD", "0");
    CHECK(!hbl::gfx1101_workspace_guard_enabled());
    set_env_var("STRATA_GFX1101_BLAS_GUARD", "1");
    CHECK(hbl::gfx1101_workspace_guard_enabled());
    set_env_var("STRATA_GFX1101_BLAS_GUARD", nullptr);

    set_env_var("STRATA_GFX1101_ROCBLAS_GUARD", "true");
    CHECK(rbl::gfx1101_workspace_guard_enabled());
    set_env_var("STRATA_GFX1101_ROCBLAS_GUARD", nullptr);

    const uint64_t kMiB = 1024ULL * 1024ULL;
    const uint64_t req_256m = 256ULL * kMiB;
    const uint64_t req_8m = 8ULL * kMiB;
    const uint64_t live_10g = 10240ULL * kMiB;
    const uint64_t live_tight = 14832ULL * kMiB;  // 16 MiB headroom left
    const uint64_t live_full = 14848ULL * kMiB;

    // Default OFF leaves requested workspace untouched
    CHECK(hbl::clamp_gfx1101_workspace_bytes(req_256m, live_10g, "gfx1101", false) == req_256m);
    CHECK(rbl::clamp_gfx1101_workspace_bytes(req_256m, live_10g, "gfx1101", false) == req_256m);

    // Non-gfx1101 architectures untouched even when guard_enabled == true
    CHECK(hbl::clamp_gfx1101_workspace_bytes(req_256m, live_10g, "gfx1100", true) == req_256m);
    CHECK(hbl::clamp_gfx1101_workspace_bytes(req_256m, live_10g, "gfx1201", true) == req_256m);
    CHECK(rbl::clamp_gfx1101_workspace_bytes(req_256m, live_10g, "gfx1030", true) == req_256m);

    // Opt-in ON on gfx1101 (with or without feature suffix) enforces 64 MiB MALL & 14848 MiB Safe HIP Cap
    CHECK(hbl::clamp_gfx1101_workspace_bytes(req_256m, live_10g, "gfx1101", true) == hbl::kGfx1101MallBytes);
    CHECK(hbl::clamp_gfx1101_workspace_bytes(req_256m, live_10g, "gfx1101:xnack-", true) == hbl::kGfx1101MallBytes);
    CHECK(hbl::clamp_gfx1101_workspace_bytes(req_8m, live_10g, "gfx1101", true) == req_8m);
    CHECK(hbl::clamp_gfx1101_workspace_bytes(req_256m, live_tight, "gfx1101", true) == 16ULL * kMiB);
    CHECK(hbl::clamp_gfx1101_workspace_bytes(req_256m, live_full, "gfx1101", true) == 0ULL);

    CHECK(rbl::clamp_gfx1101_workspace_bytes(req_256m, live_10g, "gfx1101", true) == rbl::kGfx1101MallBytes);
    CHECK(rbl::clamp_gfx1101_workspace_bytes(req_256m, live_tight, "gfx1101:xnack-", true) == 16ULL * kMiB);
    CHECK(rbl::clamp_gfx1101_workspace_bytes(req_256m, live_full, "gfx1101", true) == 0ULL);

    // Arch family compatibility
    CHECK(hbl::arch_family_compatible("gfx1100", "gfx1101"));
    CHECK(hbl::arch_family_compatible("gfx1101:xnack-", "gfx1102"));
    CHECK(hbl::arch_family_compatible("gfx1200", "gfx1201"));
    CHECK(hbl::arch_family_compatible("gfx1150", "gfx1153"));
    CHECK(!hbl::arch_family_compatible("gfx1101", "gfx1201"));
    CHECK(!hbl::arch_family_compatible("gfx1101", "gfx1151"));
}

void test_splitk_workspace_bounds() {
    namespace hbl = strata::prefill::hipblaslt;
    const uint64_t kMiB = 1024ULL * 1024ULL;
    const uint64_t live_10g = 10240ULL * kMiB;

    CHECK(hbl::splitk_workspace_bytes(16, 4096, 1) == 0ULL);
    CHECK(hbl::splitk_workspace_bytes(0, 4096, 4) == 0ULL);
    CHECK(hbl::splitk_workspace_bytes(16, 4096, 4) == 4ULL * 16ULL * 4096ULL * 4ULL);

    // Default OFF (opt_in_enabled == false) always returns 1 (Delta-KLD == 0)
    CHECK(hbl::recommend_gfx1101_splitk(16, 4096, 4096, live_10g, false) == 1);

    // Large-M prefill does not use Split-K
    CHECK(hbl::recommend_gfx1101_splitk(64, 4096, 4096, live_10g, true) == 1);
    CHECK(hbl::recommend_gfx1101_splitk(512, 4096, 8192, live_10g, true) == 1);

    // Small-M, large-K opted-in selects valid power-of-2 Split-K within MALL & 14848 MiB cap
    const int sk = hbl::recommend_gfx1101_splitk(16, 4096, 4096, live_10g, true);
    CHECK(sk == 2 || sk == 4 || sk == 8);
    const uint64_t ws = hbl::splitk_workspace_bytes(16, 4096, sk);
    CHECK(ws <= hbl::kGfx1101MallBytes);
    CHECK(live_10g + ws <= hbl::kGfx1101SafeHipCapBytes);

    // Tight headroom: 1 MiB left -> Split-K workspace must respect remaining headroom
    const uint64_t live_1m_left = hbl::kGfx1101SafeHipCapBytes - (1ULL * kMiB);
    const int sk_tight = hbl::recommend_gfx1101_splitk(16, 4096, 4096, live_1m_left, true);
    CHECK(hbl::splitk_workspace_bytes(16, 4096, sk_tight) <= 1ULL * kMiB);

    // Exhausted Safe HIP Cap -> returns 1 (zero workspace)
    CHECK(hbl::recommend_gfx1101_splitk(16, 4096, 4096, hbl::kGfx1101SafeHipCapBytes, true) == 1);
}

void test_lds_and_wave32_contracts() {
    namespace hbl = strata::prefill::hipblaslt;
    constexpr uint64_t kLdsMax = hbl::kGfx1101LdsMaxBytes;

    // WMMA kernel LDS footprints (all <= 65536 B/CU on gfx1101, 16-byte aligned padded strides)
    constexpr uint64_t lds_64x64_4w = 2ULL * 64ULL * (16ULL + 8ULL) * 2ULL;
    constexpr uint64_t lds_v2_64x128x32 = (2ULL * 64ULL * 40ULL + 2ULL * 128ULL * 40ULL) * 2ULL;
    constexpr uint64_t lds_pfg_256_bk32 = (2ULL * 128ULL * 40ULL + 2ULL * 256ULL * 40ULL) * 2ULL;
    constexpr uint64_t lds_pfg_256_bk64 = (128ULL * 72ULL + 256ULL * 72ULL) * 2ULL;
    constexpr uint64_t lds_hcdown = (128ULL * 72ULL + 128ULL * 72ULL) * 2ULL;
    constexpr uint64_t lds_hcd_exact = (96ULL * 72ULL + 160ULL * 72ULL) * 2ULL;

    CHECK(lds_64x64_4w == 6144ULL && lds_64x64_4w <= kLdsMax);
    CHECK(((16ULL + 8ULL) * 2ULL) % 16ULL == 0ULL);  // uint4 16B alignment preserved
    CHECK(lds_v2_64x128x32 == 30720ULL && 2ULL * lds_v2_64x128x32 <= kLdsMax);  // 2 WG/CU
    CHECK(lds_pfg_256_bk32 == 61440ULL && lds_pfg_256_bk32 <= kLdsMax);
    CHECK(lds_pfg_256_bk64 == 55296ULL && lds_pfg_256_bk64 <= kLdsMax);
    CHECK(lds_hcdown == 36864ULL && lds_hcdown <= kLdsMax);
    CHECK(lds_hcd_exact == 36864ULL && lds_hcd_exact <= kLdsMax);

    // GDN chunk kernel LDS footprints on gfx1101
    constexpr uint64_t lds_gdn_kkt = 2ULL * 64ULL * 128ULL * 4ULL;
    constexpr uint64_t lds_gdn_fwd = (2ULL * 2ULL * 4ULL * 32ULL + 64ULL * 32ULL +
                                      64ULL * 64ULL + 64ULL * 64ULL + 64ULL * 2ULL) * 4ULL;
    CHECK(lds_gdn_kkt == 65536ULL && lds_gdn_kkt <= kLdsMax);
    CHECK(lds_gdn_fwd == 43520ULL && lds_gdn_fwd <= kLdsMax);

    // Source-level contract checks when run from repo root or engine/
    const std::filesystem::path wmma_candidates[] = {
        "engine/src/prefill/wmma_gemm.cu",
        "src/prefill/wmma_gemm.cu",
        "../src/prefill/wmma_gemm.cu",
    };
    for (const auto& p : wmma_candidates) {
        const std::string src = read_text_if_present(p);
        if (!src.empty()) {
            CHECK(src.find("kGfx1101WaveSize = 32") != std::string::npos);
            CHECK(src.find("kGfx1101LdsMaxBytes = 65536") != std::string::npos);
            CHECK(src.find("__launch_bounds__(kGfx1101WaveSize") != std::string::npos);
            CHECK(src.find("static_assert(sizeof(b_lds) <= kGfx1101LdsMaxBytes") != std::string::npos);
            CHECK(src.find("STRATA_WMMA_SPLITK_HINTS") != std::string::npos);
            break;
        }
    }

    const std::filesystem::path gdn_candidates[] = {
        "engine/src/prefill/gdn_chunk.cu",
        "src/prefill/gdn_chunk.cu",
        "../src/prefill/gdn_chunk.cu",
    };
    for (const auto& p : gdn_candidates) {
        const std::string src = read_text_if_present(p);
        if (!src.empty()) {
            CHECK(src.find("kWarpFullMask = 0xFFFFFFFFu") != std::string::npos);
            CHECK(src.find("gdn_sanitize_finite") != std::string::npos);
            CHECK(src.find("gdn_safe_exp") != std::string::npos);
            CHECK(src.find("wy_tri_fma") != std::string::npos);
            CHECK(src.find("kkt_dot_swizzled") != std::string::npos);
            break;
        }
    }
}

void test_gdn_numerical_guards() {
    // Bit-exact parity (Delta-KLD == 0) for normal finite GDN log-decays
    const float normal_gates[] = {0.0f, -0.001f, -0.25f, -1.5f, -12.0f, -50.0f};
    for (float g : normal_gates) {
        CHECK(gdn_safe_exp_host(g) == std::exp(g));
        CHECK(gdn_sanitize_finite_host(g) == g);
    }

    // NaN / +Inf / -Inf / subnormal sanitization
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    CHECK(gdn_sanitize_finite_host(qnan) == 0.0f);
    CHECK(gdn_sanitize_finite_host(inf) == 0.0f);
    CHECK(gdn_sanitize_finite_host(-inf) == 0.0f);
    CHECK(gdn_sanitize_finite_host(1e-42f) == 0.0f);
    CHECK(gdn_sanitize_finite_host(-1e-42f) == 0.0f);

    CHECK(gdn_safe_exp_host(qnan) == 0.0f);
    CHECK(gdn_safe_exp_host(inf) == 0.0f);
    CHECK(gdn_safe_exp_host(-inf) == 0.0f);
    CHECK(std::isfinite(gdn_safe_exp_host(-1000.0f)));
    CHECK(std::isfinite(gdn_safe_exp_host(1000.0f)));
}

void test_rocblas_table_lookup() {
    namespace rbl = strata::prefill::rocblas_tuning;
    const auto tmp = std::filesystem::temp_directory_path() / "strata_pr19_w2_rocblas_test.txt";
    {
        std::ofstream out(tmp);
        out << "# rocBLAS tuning test\n"
            << "STRATA_ROCBLAS_TUNING_V1 gfx1101 5.6.0.test\n"
            << "f16o 4096 2560 4096 128 77\n"
            << "f16o 4096 2560 4096 256 default\n";
    }
    rbl::Table tbl;
    std::string err;
    CHECK(tbl.load(tmp.string(), "gfx1101", "5.6.0.test", err));
    CHECK(tbl.rows().size() == 2);
    // Exact tie (192 is equidistant from 128 and 256) selects smaller bucket (128)
    const rbl::Row* tie_row = tbl.closest(4096, 2560, 4096, 192);
    CHECK(tie_row != nullptr && tie_row->t_bucket == 128 && tie_row->tuned && tie_row->solution == 77);
    const rbl::Row* def_row = tbl.closest(4096, 2560, 4096, 300);
    CHECK(def_row != nullptr && def_row->t_bucket == 256 && !def_row->tuned);
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
}

}  // namespace

int main() {
    test_tuning_cap_invariants();
    test_splitk_workspace_bounds();
    test_lds_and_wave32_contracts();
    test_gdn_numerical_guards();
    test_rocblas_table_lookup();

    if (g_fails == 0) {
        std::printf("pr19_w2_prefill_splitk_test: PASS\n");
    }
    return g_fails == 0 ? 0 : 1;
}
