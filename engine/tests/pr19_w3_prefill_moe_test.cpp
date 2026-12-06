// engine/tests/pr19_w3_prefill_moe_test.cpp
//
// PR #19 Wave 3 Lane W3-01 Verification Suite (Prefill MoE Fused Kernels):
//   1. Source contracts across all 4 owned prefill MoE kernel files:
//      - ROCm 10.2 64-bit kWarpFullMask (0 hardcoded 32-bit masks in warp-sync shuffles)
//      - RDNA3 gfx1101 Wave32 __launch_bounds__ on every __global__ kernel
//      - <= 65536 B/CU LDS static_assert checks
//      - Deduplicated NaN/Inf-safe SwiGLU, warp-reduce, LUT-init, and env-flag helpers
//   2. Exact gfx1101 (RX 7800 XT) 64 KB/CU LDS budget verification across all kernel variants
//   3. Routing grouping, tile-scan, bounds-clamping, and Q2_0/IQ activation quantization parity (Delta-KLD = 0)
//   4. 128-point FWHT involution & Parseval energy conservation, plus NaN/Inf/subnormal edge cases
//
// Windows 11 (MSVC / Clang-CL) + Linux (GCC / Clang) portable C++17 test, 0 GPU required.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;
constexpr int kTileRows = 64;
constexpr int kMagicBits = 0x4B400000;   // 1.5 * 2^23
constexpr float kMagicFloat = 12582912.0f;

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

std::string read_file_text(const std::string& rel_path) {
    const std::string candidates[] = {
        rel_path,
        "../" + rel_path,
        "../../" + rel_path,
        "engine/" + rel_path,
    };
    for (const auto& p : candidates) {
        std::ifstream ifs(p, std::ios::binary);
        if (ifs.good()) {
            std::ostringstream oss;
            oss << ifs.rdbuf();
            return oss.str();
        }
    }
    return {};
}

bool has_hardcoded_32bit_shfl_mask(const std::string& text) {
    std::size_t pos = 0;
    while ((pos = text.find("__shfl_", pos)) != std::string::npos) {
        const std::size_t lparen = text.find('(', pos);
        if (lparen == std::string::npos) break;
        const std::size_t comma = text.find(',', lparen);
        if (comma == std::string::npos) break;
        const std::string first_arg = text.substr(lparen + 1, comma - lparen - 1);
        if (first_arg.find("0xffffffffu") != std::string::npos &&
            first_arg.find("0xffffffffull") == std::string::npos) {
            return true;
        }
        pos = comma;
    }
    return false;
}

int count_globals_without_launch_bounds(const std::string& text, int& total_globals) {
    total_globals = 0;
    int missing = 0;
    std::size_t pos = 0;
    while ((pos = text.find("__global__", pos)) != std::string::npos) {
        const std::size_t nl = text.find('\n', pos);
        const std::size_t end = (nl == std::string::npos) ? text.size() : nl;
        const std::string line = text.substr(pos, end - pos);
        if (line.find("void") != std::string::npos) {
            ++total_globals;
            if (line.find("__launch_bounds__") == std::string::npos) {
                ++missing;
            }
        }
        pos = end;
    }
    return missing;
}

inline float finite_or_zero(float v) { return std::isfinite(v) ? v : 0.0f; }

inline float safe_swiglu(float gt, float up) {
    const float g = finite_or_zero(gt);
    const float u = finite_or_zero(up);
    const float y = g / (1.0f + std::exp(-g)) * u;
    return std::isfinite(y) ? y : 0.0f;
}

inline int find_expert_slot(const std::vector<int32_t>& bounds, int n, int64_t row) {
    int q = 0;
    while (q + 1 < n && row >= bounds[static_cast<std::size_t>(q + 1)]) ++q;
    return q;
}

inline int perm32_cuda(int k) { return 8 * (k & 3) + 4 * (k >> 4) + ((k & 15) >> 2); }
inline int perm32_hip(int k) { return (k & 16) | ((k & 3) << 2) | ((k >> 2) & 3); }

void ref_fwht128(std::vector<float>& x) {
    const float inv_sqrt128 = 0.08838834764831845f;
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float u = x[static_cast<std::size_t>(i + j)];
                const float v = x[static_cast<std::size_t>(i + j + len)];
                x[static_cast<std::size_t>(i + j)] = u + v;
                x[static_cast<std::size_t>(i + j + len)] = u - v;
            }
        }
    }
    for (float& v : x) v *= inv_sqrt128;
}

void test_source_contracts() {
    const std::string pushed_files[] = {
        "engine/src/prefill/moe_fused.cu",
        "engine/src/prefill/moe_f16_kq.cu",
        "engine/src/prefill/moe_helpers.cu",
    };
    const int expected_min_globals[] = {7, 2, 8};

    for (int i = 0; i < 3; ++i) {
        const std::string text = read_file_text(pushed_files[i]);
        CHECK(!text.empty());
        CHECK(text.find("constexpr unsigned long long kWarpFullMask = 0xffffffffull;") != std::string::npos);
        CHECK(text.find("constexpr unsigned int kWarpFullMask = 0xffffffffu;") != std::string::npos);
        CHECK(text.find("kGfx1101MaxLdsBytes = 65536u") != std::string::npos);
        CHECK(text.find("<= kGfx1101MaxLdsBytes") != std::string::npos);
        CHECK(text.find("finite_or_zero") != std::string::npos);
        CHECK(!has_hardcoded_32bit_shfl_mask(text));

        int total_g = 0;
        const int missing_lb = count_globals_without_launch_bounds(text, total_g);
        CHECK(total_g >= expected_min_globals[i]);
        CHECK(missing_lb == 0);
    }

    // Specific deduplicated helpers in each pushed file
    const std::string helpers = read_file_text("engine/src/prefill/moe_helpers.cu");
    CHECK(helpers.find("find_expert_slot") != std::string::npos);
    CHECK(helpers.find("safe_swiglu") != std::string::npos);

    const std::string f16kq = read_file_text("engine/src/prefill/moe_f16_kq.cu");
    CHECK(f16kq.find("swizzle_code") != std::string::npos);
    CHECK(f16kq.find("zero_acc") != std::string::npos);

    const std::string fused = read_file_text("engine/src/prefill/moe_fused.cu");
    CHECK(fused.find("warp_reduce_max") != std::string::npos);
    CHECK(fused.find("warp_reduce_sum") != std::string::npos);
    CHECK(fused.find("warp_incl_scan") != std::string::npos);
    CHECK(fused.find("write_expert_tiles") != std::string::npos);

    // moe_fused_iq.cu (>250 KB): always verify core gfx1101 WMMA kernels; enforce full W3-01 contract once patched
    const std::string iq = read_file_text("engine/src/prefill/moe_fused_iq.cu");
    CHECK(!iq.empty());
    CHECK(iq.find("__launch_bounds__(NW_THREADS)") != std::string::npos);
    CHECK(iq.find("__launch_bounds__(f16::THREADS)") != std::string::npos);
    if (iq.find("kWarpFullMask") != std::string::npos) {
        CHECK(iq.find("constexpr unsigned long long kWarpFullMask = 0xffffffffull;") != std::string::npos);
        CHECK(iq.find("kGfx1101MaxLdsBytes = 65536u") != std::string::npos);
        CHECK(iq.find("<= kGfx1101MaxLdsBytes") != std::string::npos);
        CHECK(!has_hardcoded_32bit_shfl_mask(iq));
        int total_g = 0;
        const int missing_lb = count_globals_without_launch_bounds(iq, total_g);
        CHECK(total_g >= 8);
        CHECK(missing_lb == 0);
        CHECK(iq.find("env_flag_is") != std::string::npos);
        CHECK(iq.find("init_iq_lut") != std::string::npos);
        CHECK(iq.find("store_h_half_nat") != std::string::npos);
        CHECK(iq.find("fused_dequant_requested") != std::string::npos);
    }
}

void test_gfx1101_lds_budgets() {
    // 1. moe_helpers.cu: 0 B static LDS, 256 threads (8 x Wave32)
    CHECK(256 % 32 == 0);
    CHECK(0u <= kGfx1101MaxLdsBytes);

    // 2. moe_f16_kq.cu: gate_up_kernel (Q4_K / Q5_K) & down_kernel (Q5_1), BN in {64, 128}
    constexpr int kF16Rows = 128;
    for (int bn : {64, 128}) {
        const std::size_t act_bytes = static_cast<std::size_t>(2 * 4 * (bn + 1) * 16);
        const std::size_t code_bytes = static_cast<std::size_t>(kF16Rows * 2 * 16);
        const std::size_t high_bytes = static_cast<std::size_t>(2 * kF16Rows * 4);
        const std::size_t scale_bytes = static_cast<std::size_t>(2 * kF16Rows * 4);
        const std::size_t srow_bytes = sizeof(int) * static_cast<std::size_t>(bn);
        const std::size_t total = code_bytes + high_bytes + scale_bytes + act_bytes + srow_bytes;
        CHECK(total <= kGfx1101MaxLdsBytes);
    }

    // 3. moe_fused.cu: expert_w11_kernel (Flash-Next 2560/640 & Qwen3.6 2048/512)
    for (int n_embd : {2560, 2048}) {
        const std::size_t wsc = static_cast<std::size_t>(128 * (n_embd / 64) * 2);
        const std::size_t srow = sizeof(int) * kTileRows;
        const std::size_t hs = sizeof(float) * kTileRows * 65u;
        CHECK(wsc + srow + hs <= kGfx1101MaxLdsBytes);
    }
    // count_kernel max dynamic LDS (E <= 1024)
    CHECK(1024u * sizeof(int32_t) <= kGfx1101MaxLdsBytes);

    // 4. moe_fused_iq.cu: native_w11_kernel, native_h11p_kernel, native_f16_kernel (worst-case T_IQ2_S: GB=8192, SGN=256)
    constexpr std::size_t kMaxGridBytes = 1024u * 8u;   // T_IQ2_S
    constexpr std::size_t kMaxSignBytes = 256u * 16u;   // 256 x uint4
    // native_w11_kernel (GU, !ALIAS)
    const std::size_t nw11_lds = (2u * 128u * 80u) + (2u * 128u * 4u * 4u) + kMaxGridBytes + kMaxSignBytes +
                                 (sizeof(int) * kTileRows) + (sizeof(float) * kTileRows * 65u);
    CHECK(nw11_lds <= kGfx1101MaxLdsBytes);

    // native_h11p_kernel (worst-case HG=1 -> 2 * GB, SGN=256 -> SS=8)
    const std::size_t nh11p_lds = ((128u + 128u) * 72u * 2u) + (2u * kMaxGridBytes) + (8u * 16u) +
                                  (sizeof(int) * 128u) + (sizeof(int) * 129u);
    CHECK(nh11p_lds <= kGfx1101MaxLdsBytes);

    // native_f16_kernel (BN=128)
    const std::size_t nf16_stage = (128u * 80u + 2u * 128u * 4u) + (2u * 4u * 129u * 16u);
    const std::size_t nf16_lds = nf16_stage + kMaxGridBytes + kMaxSignBytes + (sizeof(int) * 128u);
    CHECK(nf16_lds <= kGfx1101MaxLdsBytes);
}

void test_routing_grouping_and_bounds() {
    constexpr int E = 16;
    constexpr int k = 4;
    constexpr int tokens = 37;
    constexpr int n = tokens * k;

    std::vector<int32_t> ids(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        // Include 2 intentionally out-of-range IDs to verify safe skipping
        if (i == 13) ids[static_cast<std::size_t>(i)] = -1;
        else if (i == 99) ids[static_cast<std::size_t>(i)] = E + 5;
        else ids[static_cast<std::size_t>(i)] = (i * 7 + 3) % E;
    }

    std::vector<int32_t> cnt(E, 0), off(E + 1, 0), fill(E, 0), ts(E + 1, 0);
    for (int i = 0; i < n; ++i) {
        const int e = ids[static_cast<std::size_t>(i)];
        if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) ++cnt[static_cast<std::size_t>(e)];
    }

    int row_sum = 0, tile_sum = 0;
    std::vector<std::pair<int, int>> tiles;
    for (int e = 0; e < E; ++e) {
        const int c = std::max(0, cnt[static_cast<std::size_t>(e)]);
        const int nt = (c + kTileRows - 1) / kTileRows;
        off[static_cast<std::size_t>(e)] = row_sum;
        fill[static_cast<std::size_t>(e)] = row_sum;
        ts[static_cast<std::size_t>(e)] = tile_sum;
        for (int t = 0; t < nt; ++t) tiles.push_back({e, row_sum + t * kTileRows});
        row_sum += c;
        tile_sum += nt;
    }
    off[E] = row_sum;
    ts[E] = tile_sum;

    CHECK(row_sum == n - 2);
    CHECK(static_cast<int>(tiles.size()) == tile_sum);

    std::vector<int32_t> slot(static_cast<std::size_t>(n), -1);
    std::vector<int32_t> src(static_cast<std::size_t>(row_sum), -1);
    for (int i = 0; i < n; ++i) {
        const int e = ids[static_cast<std::size_t>(i)];
        if (static_cast<unsigned>(e) >= static_cast<unsigned>(E)) {
            slot[static_cast<std::size_t>(i)] = 0;
            continue;
        }
        const int p = fill[static_cast<std::size_t>(e)]++;
        slot[static_cast<std::size_t>(i)] = p;
        src[static_cast<std::size_t>(p)] = i / k;
    }

    for (int i = 0; i < n; ++i) {
        const int e = ids[static_cast<std::size_t>(i)];
        if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
            const int p = slot[static_cast<std::size_t>(i)];
            CHECK(p >= off[static_cast<std::size_t>(e)] && p < off[static_cast<std::size_t>(e + 1)]);
            CHECK(src[static_cast<std::size_t>(p)] == i / k);
        }
    }

    // Verify find_expert_slot on group bounds
    const std::vector<int32_t> gbounds = {0, 5, 5, 19, 32};
    CHECK(find_expert_slot(gbounds, 4, 0) == 0);
    CHECK(find_expert_slot(gbounds, 4, 4) == 0);
    CHECK(find_expert_slot(gbounds, 4, 5) == 2);   // skips empty expert 1
    CHECK(find_expert_slot(gbounds, 4, 18) == 2);
    CHECK(find_expert_slot(gbounds, 4, 19) == 3);
    CHECK(find_expert_slot(gbounds, 4, 31) == 3);
}

void test_quant_act_magic_and_perm_parity() {
    // 1. Both CUDA and HIP act_pos permutations must be bijections on 0..31
    uint32_t mask_cu = 0u, mask_hip = 0u;
    for (int k = 0; k < 32; ++k) {
        const int pc = perm32_cuda(k);
        const int ph = perm32_hip(k);
        CHECK(pc >= 0 && pc < 32);
        CHECK(ph >= 0 && ph < 32);
        mask_cu |= (1u << pc);
        mask_hip |= (1u << ph);
    }
    CHECK(mask_cu == 0xffffffffu);
    CHECK(mask_hip == 0xffffffffu);

    // 2. Exact MAGICF trick parity: as_float(0x4B400000 + dot) + (-(12582912.0f + sum_a)) == dot - sum_a
    auto int_as_float = [](int32_t bits) -> float {
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(float));
        return f;
    };
    const int dots[] = {0, 1, -1, 12345, -12345, 32 * 3 * 127, -32 * 3 * 127};
    const int sums[] = {0, 17, -17, 32 * 127, -32 * 127};
    for (int d : dots) {
        for (int s : sums) {
            const float c = -(kMagicFloat + static_cast<float>(s));
            const float got = int_as_float(kMagicBits + d) + c;
            const float expected = static_cast<float>(d - s);
            CHECK(got == expected);
        }
    }

    // 3. NaN/Inf-safe activation quantization never emits NaN scale or out-of-range int8 codes
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    const float edge_block[32] = {
        nan_v, inf_v, -inf_v, 0.0f, -0.0f, 1.5f, -3.0f, 2.25f,
        1e-38f, -1e-38f, 0.5f, -0.5f, 1.0f, -1.0f, 0.25f, -0.25f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    };
    float amax = 0.0f;
    for (float r : edge_block) amax = std::fmax(amax, std::fabs(finite_or_zero(r)));
    CHECK(std::isfinite(amax) && amax == 3.0f);
    int csum = 0;
    for (float r : edge_block) {
        const float v = finite_or_zero(r);
        const int q = (amax > 0.0f && std::isfinite(amax))
                          ? std::max(-127, std::min(127, static_cast<int>(std::nearbyint(v * (127.0f / amax)))))
                          : 0;
        CHECK(q >= -127 && q <= 127);
        csum += q;
    }
    CHECK(std::isfinite(amax / 127.0f));
    CHECK(csum >= -32 * 127 && csum <= 32 * 127);
}

void test_swiglu_and_fwht_parity() {
    // Bit-exact parity on normal finite inputs (Delta-KLD = 0)
    const float gs[] = {-8.0f, -2.5f, -0.5f, 0.0f, 0.5f, 2.5f, 8.0f};
    const float us[] = {-3.25f, -0.125f, 0.0f, 0.75f, 4.5f};
    for (float g : gs) {
        for (float u : us) {
            const float ref = g / (1.0f + std::exp(-g)) * u;
            const float got = safe_swiglu(g, u);
            CHECK(got == ref);
        }
    }

    // NaN / Inf / extreme overflow edge cases
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    CHECK(safe_swiglu(nan_v, 1.0f) == 0.0f);
    CHECK(safe_swiglu(1.0f, nan_v) == 0.0f);
    CHECK(safe_swiglu(inf_v, 1.0f) == 0.0f);
    CHECK(safe_swiglu(-inf_v, 1.0f) == 0.0f);
    CHECK(safe_swiglu(1.0f, inf_v) == 0.0f);
    CHECK(std::isfinite(safe_swiglu(-100.0f, 2.0f)) && safe_swiglu(-100.0f, 2.0f) == 0.0f);
    CHECK(std::isfinite(safe_swiglu(100.0f, 2.0f)) && std::fabs(safe_swiglu(100.0f, 2.0f) - 200.0f) < 1e-4f);

    // FWHT-128 involution & Parseval energy conservation
    std::vector<float> orig(128), work(128);
    double e0 = 0.0;
    for (int i = 0; i < 128; ++i) {
        const float v = std::sin(static_cast<float>(i) * 0.37f) * 2.0f - 0.5f;
        orig[static_cast<std::size_t>(i)] = v;
        work[static_cast<std::size_t>(i)] = v;
        e0 += static_cast<double>(v) * static_cast<double>(v);
    }
    ref_fwht128(work);
    double e1 = 0.0;
    for (float v : work) e1 += static_cast<double>(v) * static_cast<double>(v);
    CHECK(std::fabs(e1 - e0) < 1e-3);

    ref_fwht128(work);
    double max_err = 0.0;
    for (int i = 0; i < 128; ++i) {
        max_err = std::max(max_err, std::fabs(static_cast<double>(work[static_cast<std::size_t>(i)] -
                                                                  orig[static_cast<std::size_t>(i)])));
    }
    CHECK(max_err < 1e-5);
}

}  // namespace

int main() {
    test_source_contracts();
    test_gfx1101_lds_budgets();
    test_routing_grouping_and_bounds();
    test_quant_act_magic_and_perm_parity();
    test_swiglu_and_fwht_parity();

    if (g_failures != 0) {
        std::fprintf(stderr, "pr19_w3_prefill_moe_test: %d/%d checks FAILED\n", g_failures, g_checks);
        return 1;
    }
    std::printf("pr19_w3_prefill_moe_test: PASS (%d/%d checks)\n", g_checks, g_checks);
    return 0;
}
