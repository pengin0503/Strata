// engine/tests/pr19_w3_quant_sk_test.cpp
//
// PR #19 Wave 3 Lane W3-08 Verification Suite:
//   1. Quantization Type Geometry & Out-of-Range Enum Safety (engine/src/quant/types.cpp)
//   2. Zen 5 / x86 / ARM64 ISA Detection Invariants (engine/src/quant/isa.cpp)
//   3. Scalar Dequantizer Hardening & Exact Parity (engine/src/quant/dequant.cpp)
//   4. S_K / SF4 / MX8 Codecs & Runtime Dispatcher Hardening & Exact Parity
//      (engine/src/quant/sk_codecs.cpp, engine/src/quant/sk_dispatch.cpp)
//
// Portability: Windows 11 (MSVC / Clang-CL) + Linux/MinGW GCC (C++17, zero POSIX-only headers).

#include "strata/quant/dequant.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/sk_codecs.hpp"
#include "strata/quant/types.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& msg) {
    if (!condition) {
        throw std::runtime_error("ASSERTION FAILED: " + msg);
    }
}

bool bytes_equal(const void* a, const void* b, size_t n) {
    return std::memcmp(a, b, n) == 0;
}

uint16_t f32_to_fp16_bits(float v) {
    return strata::quant::fp32_to_fp16(v);
}

void test_type_geometry_and_out_of_range() {
    using namespace strata::quant;

    const Type known_types[] = {
        Type::F32, Type::F16, Type::Q4_0, Type::Q4_1, Type::Q5_0, Type::Q5_1,
        Type::Q8_0, Type::Q8_1, Type::Q2_K, Type::Q3_K, Type::Q4_K, Type::Q5_K,
        Type::Q6_K, Type::Q8_K, Type::IQ2_XXS, Type::IQ2_XS, Type::IQ3_XXS,
        Type::IQ1_S, Type::IQ4_NL, Type::IQ3_S, Type::IQ2_S, Type::IQ4_XS,
        Type::IQ1_M, Type::BF16, Type::MXFP4, Type::NVFP4, Type::Q1_0, Type::Q2_0,
        Type::TQ2_T, Type::TQK6, Type::TQK7, Type::TQP5, Type::TQP6, Type::TQP7,
    };

    for (Type t : known_types) {
        const TypeInfo* ti = strata::quant::type_info(t);
        require(ti != nullptr, "type_info must resolve known type " + std::to_string(static_cast<int>(t)));
        require(ti == strata::quant::type_info(static_cast<int>(t)), "strata::quant::type_info(Type) must match strata::quant::type_info(int)");
        require(ti->type == t, "TypeInfo::type mismatch");
        require(ti->name != nullptr && ti->name[0] != '\0', "TypeInfo::name must be non-empty");
        require(ti->blck > 0 && ti->bytes > 0, "TypeInfo geometry must be positive");
        require(row_bytes(static_cast<int>(t), 0) == 0, "row_bytes(0) must be 0");
        require(row_bytes(static_cast<int>(t), ti->blck) == ti->bytes, "row_bytes(1 block) must equal bytes");
        require(row_bytes(static_cast<int>(t), static_cast<int64_t>(ti->blck) * 7) == ti->bytes * 7,
                "row_bytes(7 blocks) mismatch");
        require(row_bytes(static_cast<int>(t), -ti->blck) == 0, "row_bytes(negative) must be 0");
        if (ti->blck > 1) {
            require(row_bytes(static_cast<int>(t), ti->blck - 1) == 0, "row_bytes(unaligned) must be 0");
            require(row_bytes(static_cast<int>(t), ti->blck + 1) == 0, "row_bytes(unaligned+1) must be 0");
        }
    }

    // Overflow guard on row_bytes (F32 has blck=1, bytes=4; INT64_MAX * 4 overflows size_t on 64-bit too)
    require(row_bytes(static_cast<int>(Type::F32), std::numeric_limits<int64_t>::max()) == 0,
            "row_bytes must return 0 on size_t multiplication overflow");
    require(row_bytes(static_cast<int>(Type::F32), (std::numeric_limits<int64_t>::max() / 2) + 1) == 0,
            "row_bytes(F32, 2^62) must guard size_t overflow");

    // Out-of-range and gap type IDs must safely return nullptr / 0
    const int invalid_ids[] = {
        std::numeric_limits<int>::min(), -1000, -1, 4, 5, 24, 25, 28, 31, 38, 43, 143, 150, 9999,
        std::numeric_limits<int>::max(),
    };
    for (int id : invalid_ids) {
        require(strata::quant::type_info(id) == nullptr, "invalid type id must return nullptr: " + std::to_string(id));
        require(row_bytes(id, 256) == 0, "invalid type id must return 0 row_bytes: " + std::to_string(id));
    }

    std::cout << "[PASS] Quant type geometry, binary-search lookup, overflow & out-of-range enum guards\n";
}

void test_isa_detection_invariants() {
    using namespace strata::quant;

    const Caps& c = caps();

    // Hierarchy invariants
    if (c.avx512_vnni) require(c.avx512, "avx512_vnni requires avx512");
    if (c.avx512) require(c.avx2, "avx512 requires avx2");
    if (c.avx_vnni) require(c.avx2, "avx_vnni requires avx2");
    if (c.avx2) require(c.avx, "avx2 requires avx");

    const Isa top = best_isa();
    require(isa_ok(Isa::Scalar), "Scalar ISA must always be ok");
    require(isa_ok(top), "best_isa() must always satisfy isa_ok()");

    if (c.avx512 && c.avx512_vnni) {
        require(top == Isa::Avx512, "Zen 5 / AVX-512+VNNI CPU must report Isa::Avx512");
        require(isa_ok(Isa::Avx512) && isa_ok(Isa::Avx2) && isa_ok(Isa::Avx1),
                "AVX-512+VNNI must support lower x86 tiers");
    } else if (c.avx2) {
        require(top == Isa::Avx2, "AVX2 CPU must report Isa::Avx2");
        require(!isa_ok(Isa::Avx512), "AVX2-only CPU must reject Isa::Avx512");
    }

    const Arith a = default_arith();
    require(std::strcmp(arith_name(a), "?") != 0, "default_arith() must have a valid name");
    require(std::strcmp(isa_name(top), "?") != 0, "best_isa() must have a valid name");

    // Out-of-range enum handling
    require(!isa_ok(static_cast<Isa>(-1)), "isa_ok(-1) must be false");
    require(!isa_ok(static_cast<Isa>(99)), "isa_ok(99) must be false");
    require(std::strcmp(isa_name(static_cast<Isa>(-1)), "?") == 0, "isa_name(-1) must be '?'");
    require(std::strcmp(isa_name(static_cast<Isa>(99)), "?") == 0, "isa_name(99) must be '?'");
    require(std::strcmp(arith_name(static_cast<Arith>(-1)), "?") == 0, "arith_name(-1) must be '?'");
    require(std::strcmp(arith_name(static_cast<Arith>(99)), "?") == 0, "arith_name(99) must be '?'");

    std::cout << "[PASS] ISA detection invariants (best_isa=" << isa_name(top)
              << ", default_arith=" << arith_name(a) << ", avx512_vnni=" << (c.avx512_vnni ? "1" : "0") << ")\n";
}

void test_dequant_guards_and_exact_parity() {
    using namespace strata::quant;

    // can_dequant coverage
    const Type supported[] = {
        Type::Q2_0, Type::Q4_0, Type::Q4_1, Type::Q5_0, Type::Q5_1, Type::Q8_0,
        Type::MXFP4, Type::NVFP4, Type::Q2_K, Type::Q3_K, Type::Q4_K, Type::Q5_K, Type::Q6_K,
        Type::IQ2_XXS, Type::IQ2_XS, Type::IQ2_S, Type::IQ3_XXS, Type::IQ3_S,
        Type::IQ1_S, Type::IQ1_M, Type::IQ4_NL, Type::IQ4_XS,
    };
    for (Type t : supported) {
        require(can_dequant(t), "can_dequant must be true for supported type");
    }
    const Type unsupported[] = {
        Type::F32, Type::F16, Type::BF16, Type::Q8_1, Type::Q8_K, Type::Q1_0,
        Type::TQ2_T, Type::TQP7, static_cast<Type>(-1), static_cast<Type>(999),
    };
    for (Type t : unsupported) {
        require(!can_dequant(t), "can_dequant must be false for unsupported/out-of-range type");
    }

    // Null / zero / negative / unaligned guards
    float sentinel[64];
    for (float& v : sentinel) v = 123.5f;
    uint8_t dummy[512] = {};

    require(!dequant_row(Type::F32, dummy, sentinel, 32), "unsupported type must return false");
    require(!dequant_row(static_cast<Type>(999), dummy, sentinel, 32), "out-of-range type must return false");
    require(!dequant_row(Type::Q4_0, dummy, sentinel, -32), "negative n must return false");
    require(!dequant_row(Type::Q4_0, dummy, sentinel, 16), "unaligned n must return false");
    require(!dequant_row(Type::Q4_K, dummy, sentinel, 128), "unaligned Q4_K n must return false");
    require(!dequant_row(Type::Q4_0, nullptr, sentinel, 32), "null src with n>0 must return false");
    require(!dequant_row(Type::Q4_0, dummy, nullptr, 32), "null dst with n>0 must return false");
    require(dequant_row(Type::Q4_0, nullptr, nullptr, 0), "n==0 on supported type must succeed as no-op");
    for (float v : sentinel) {
        require(v == 123.5f, "failed/no-op dequant_row calls must not clobber sentinel output");
    }

    // Exact numerical check for Q8_0 (32 elems: d = 0.5, qs[j] = j - 16)
    struct RawQ8_0 {
        uint16_t d;
        int8_t qs[32];
    };
    RawQ8_0 b8{};
    b8.d = f32_to_fp16_bits(0.5f);
    for (int j = 0; j < 32; ++j) b8.qs[j] = static_cast<int8_t>(j - 16);
    float out32[32] = {};
    require(dequant_row(Type::Q8_0, &b8, out32, 32), "Q8_0 dequant must succeed");
    for (int j = 0; j < 32; ++j) {
        const float expected = static_cast<float>(j - 16) * 0.5f;
        require(out32[j] == expected, "Q8_0 exact parity mismatch");
    }

    // Exact numerical check for Q4_0 (32 elems: d = 1.0, byte j has low=10 (+2), high=6 (-2))
    struct RawQ4_0 {
        uint16_t d;
        uint8_t qs[16];
    };
    RawQ4_0 b4{};
    b4.d = f32_to_fp16_bits(1.0f);
    for (int j = 0; j < 16; ++j) b4.qs[j] = static_cast<uint8_t>(10u | (6u << 4));
    require(dequant_row(Type::Q4_0, &b4, out32, 32), "Q4_0 dequant must succeed");
    for (int j = 0; j < 16; ++j) {
        require(out32[j] == 2.0f && out32[j + 16] == -2.0f, "Q4_0 exact parity mismatch");
    }

    // Exact numerical check for Q2_0 (64 elems: d = 0.25, 00=-1, 01=0, 10=+1, 11=+2 -> byte 0xE4 = 11_10_01_00)
    struct RawQ2_0 {
        uint16_t d;
        uint8_t qs[16];
    };
    RawQ2_0 b2{};
    b2.d = f32_to_fp16_bits(0.25f);
    for (int j = 0; j < 16; ++j) b2.qs[j] = 0xE4u;
    float out64[64] = {};
    require(dequant_row(Type::Q2_0, &b2, out64, 64), "Q2_0 dequant must succeed");
    for (int j = 0; j < 64; ++j) {
        const float expected = static_cast<float>((j % 4) - 1) * 0.25f;
        require(out64[j] == expected, "Q2_0 exact parity mismatch");
    }

    std::cout << "[PASS] Scalar dequantizer guards (null/zero/unaligned/out-of-range) & exact parity\n";
}

std::vector<uint8_t> make_sk_rows(strata::quant::sk::SkCode code, size_t n_sb, std::mt19937& rng) {
    using namespace strata::quant::sk;
    const size_t sb = superblock_bytes(code);
    std::vector<uint8_t> w(n_sb * sb);
    for (size_t s = 0; s < n_sb; ++s) {
        uint8_t* b = w.data() + s * sb;
        for (size_t i = 0; i < sb; ++i) b[i] = static_cast<uint8_t>(rng() & 0xFFu);
        const uint16_t d = static_cast<uint16_t>(0x2C00u | (rng() & 0x03FFu));
        std::memcpy(b, &d, 2);
        for (int g = 0; g < 4; ++g) b[2 + g] = static_cast<uint8_t>(1u + (rng() % 255u));
        if (code == SkCode::S1_5) {
            for (size_t i = 6; i < sb; ++i) b[i] = static_cast<uint8_t>(rng() % 243u);
        }
    }
    return w;
}

void test_sk_codecs_edge_cases_and_parity() {
    using namespace strata::quant::sk;

    // Active ISA sanity
    const char* isa = active_sk_isa();
    require(isa != nullptr && isa[0] != '\0', "active_sk_isa() must be non-empty");
    const auto& c = strata::quant::caps();
    if (c.avx512 && c.avx512_vnni) {
        require(std::strcmp(isa, "avx512-vnni") == 0, "active_sk_isa() must be avx512-vnni on AVX-512 VNNI CPU");
    } else if (c.avx2) {
        require(std::strcmp(isa, "avx2") == 0, "active_sk_isa() must be avx2 on AVX2 CPU");
    }

    // Null / zero / short / invalid-SkCode guards across all SK entry points
    uint8_t raw_dummy[512] = {};
    float f_dummy[512] = {};
    BlockQ8_1_G64 q_dummy[8]{};
    const SkCode bad_codes[] = {SkCode::SF4, SkCode::MX8, SkCode::GGUF_RAW, static_cast<SkCode>(99)};

    quantize_q8_1_g64(nullptr, q_dummy, 64);
    quantize_q8_1_g64(f_dummy, nullptr, 64);
    quantize_q8_1_g64(f_dummy, q_dummy, 0);
    quantize_q8_1_g64(f_dummy, q_dummy, 32);

    fwht64_f32(nullptr, f_dummy, 64);
    fwht64_f32(f_dummy, nullptr, 64);
    fwht64_f32(f_dummy, f_dummy, 0);
    fwht64_f32(f_dummy, f_dummy, 32);

    require(dot_f32(nullptr, f_dummy, 64) == 0.0f, "dot_f32(null, ...) must return 0");
    require(dot_f32(f_dummy, nullptr, 64) == 0.0f, "dot_f32(..., null) must return 0");
    require(dot_f32(f_dummy, f_dummy, 0) == 0.0f, "dot_f32(n=0) must return 0");

    dequant_sf4_row(nullptr, raw_dummy, 1.0f, f_dummy, 16);
    dequant_sf4_row(raw_dummy, nullptr, 1.0f, f_dummy, 16);
    dequant_sf4_row(raw_dummy, raw_dummy, 1.0f, nullptr, 16);
    dequant_sf4_row(raw_dummy, raw_dummy, 1.0f, f_dummy, 8);
    require(dot_sf4_f32_row(nullptr, raw_dummy, 1.0f, f_dummy, 16) == 0.0f, "dot_sf4 null guard");
    require(dot_sf4_f32_row(raw_dummy, raw_dummy, 1.0f, f_dummy, 8) == 0.0f, "dot_sf4 short guard");

    dequant_mx8_row(nullptr, raw_dummy, f_dummy, 32);
    dequant_mx8_row(raw_dummy, nullptr, f_dummy, 32);
    dequant_mx8_row(raw_dummy, raw_dummy, nullptr, 32);
    dequant_mx8_row(raw_dummy, raw_dummy, f_dummy, 16);
    require(dot_mx8_f32_row(nullptr, raw_dummy, f_dummy, 32) == 0.0f, "dot_mx8 null guard");
    require(dot_mx8_f32_row(raw_dummy, raw_dummy, f_dummy, 16) == 0.0f, "dot_mx8 short guard");

    for (SkCode bad : bad_codes) {
        dequant_sk_row(raw_dummy, bad, f_dummy, 256);
        require(dot_sk_q8_1_row(raw_dummy, bad, q_dummy, 256) == 0.0f, "dot_sk invalid code guard");
        gemm_sk_q8_1(raw_dummy, bad, q_dummy, f_dummy, 2, 256, 2);
        dequant_paired2_sk_rows(raw_dummy, bad, f_dummy, f_dummy, 128);
        gemv_paired2_sk_q8_1(raw_dummy, bad, q_dummy, f_dummy, 2, 128);
        gemm_paired2_sk_q8_1(raw_dummy, bad, q_dummy, f_dummy, 2, 128, 2);
    }
    dequant_sk_row(nullptr, SkCode::S4_K, f_dummy, 256);
    dequant_sk_row(raw_dummy, SkCode::S4_K, f_dummy, 128);
    require(dot_sk_q8_1_row(nullptr, SkCode::S4_K, q_dummy, 256) == 0.0f, "dot_sk null guard");
    require(dot_sk_q8_1_row(raw_dummy, SkCode::S4_K, q_dummy, 128) == 0.0f, "dot_sk short guard");
    gemm_sk_q8_1(raw_dummy, SkCode::S4_K, q_dummy, f_dummy, 0, 256, 2);
    gemm_sk_q8_1(raw_dummy, SkCode::S4_K, q_dummy, f_dummy, 2, 256, 0);
    dequant_paired2_sk_rows(raw_dummy, SkCode::S4_K, f_dummy, f_dummy, 64);
    gemv_paired2_sk_q8_1(raw_dummy, SkCode::S4_K, q_dummy, f_dummy, 1, 128);
    gemm_paired2_sk_q8_1(raw_dummy, SkCode::S4_K, q_dummy, f_dummy, 2, 128, 0);

    // FWHT64 involution & in-place == out-of-place parity
    std::mt19937 rng(20261206u);
    std::vector<float> x(256), h_out(256), h_in(256), h_round(256);
    for (float& v : x) v = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) * 0.01f;
    fwht64_f32(x.data(), h_out.data(), x.size());
    h_in = x;
    fwht64_f32(h_in.data(), h_in.data(), h_in.size());
    require(bytes_equal(h_out.data(), h_in.data(), x.size() * sizeof(float)), "FWHT64 in-place must match out-of-place");
    fwht64_f32(h_out.data(), h_round.data(), h_out.size());
    for (size_t i = 0; i < x.size(); ++i) {
        require(std::fabs(h_round[i] - x[i]) < 1e-4f, "FWHT64 must be an involution");
    }

    // Q8_1 zero-vector quantization check
    std::vector<float> zeros(128, 0.0f);
    std::vector<BlockQ8_1_G64> qz(2);
    quantize_q8_1_g64(zeros.data(), qz.data(), zeros.size());
    for (const auto& blk : qz) {
        require(blk.d == 0.0f && blk.s == 0.0f, "zero-vector Q8_1 must have d=0, s=0");
        for (int8_t v : blk.qs) require(v == 0, "zero-vector Q8_1 qs must be 0");
    }

    // All 8 S_K codes: dot_sk_q8_1_row == gemm_sk_q8_1 (m=1, 5, 17), paired2 dequant & gemv/gemm exact parity
    const SkCode codes[] = {
        SkCode::S1_25, SkCode::S1_5, SkCode::S2_K, SkCode::S3_K,
        SkCode::S4_K, SkCode::S5_K, SkCode::S6_K, SkCode::S8_K,
    };
    for (SkCode code : codes) {
        // Standard rows: ncols = 512 (2 superblocks), nrows = 4
        const size_t nc = 512, nr = 4, nsb = nc / QK_S;
        auto w = make_sk_rows(code, nr * nsb, rng);
        for (size_t m : {size_t(1), size_t(5), size_t(17)}) {
            std::vector<float> xs(nc * m);
            for (float& v : xs) v = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) * 0.004f;
            std::vector<BlockQ8_1_G64> q((nc / SUB_G) * m);
            quantize_q8_1_g64(xs.data(), q.data(), xs.size());
            std::vector<float> out(nr * m, 0.0f);
            gemm_sk_q8_1(w.data(), code, q.data(), out.data(), nr, nc, m);
            for (size_t t = 0; t < m; ++t) {
                for (size_t r = 0; r < nr; ++r) {
                    const float ref = dot_sk_q8_1_row(w.data() + r * nsb * superblock_bytes(code),
                                                      code, q.data() + t * (nc / SUB_G), nc);
                    require(bytes_equal(&ref, &out[t * nr + r], sizeof(float)),
                            "gemm_sk_q8_1 must be bit-identical to dot_sk_q8_1_row");
                }
            }
        }

        // Paired2 rows: ncols = 384 (2*384/256 = 3 superblocks per pair), nrows = 4 (2 pairs)
        const size_t p_nc = 384, p_nr = 4, p_sb = (2 * p_nc) / QK_S;
        auto pw = make_sk_rows(code, (p_nr / 2) * p_sb, rng);
        std::vector<float> full(2 * p_nc), r0(p_nc), r1(p_nc);
        dequant_sk_row(pw.data(), code, full.data(), 2 * p_nc);
        dequant_paired2_sk_rows(pw.data(), code, r0.data(), r1.data(), p_nc);
        require(bytes_equal(full.data(), r0.data(), p_nc * sizeof(float)), "paired2 dequant row0 bit-exact");
        require(bytes_equal(full.data() + p_nc, r1.data(), p_nc * sizeof(float)), "paired2 dequant row1 bit-exact");

        const size_t m = 17;
        std::vector<float> pxs(p_nc * m);
        for (float& v : pxs) v = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) * 0.004f;
        std::vector<BlockQ8_1_G64> pq((p_nc / SUB_G) * m);
        quantize_q8_1_g64(pxs.data(), pq.data(), pxs.size());
        std::vector<float> pout(p_nr * m, 0.0f);
        gemm_paired2_sk_q8_1(pw.data(), code, pq.data(), pout.data(), p_nr, p_nc, m);
        for (size_t t = 0; t < m; ++t) {
            std::vector<float> pref(p_nr, 0.0f);
            gemv_paired2_sk_q8_1(pw.data(), code, pq.data() + t * (p_nc / SUB_G), pref.data(), p_nr, p_nc);
            require(bytes_equal(pref.data(), &pout[t * p_nr], p_nr * sizeof(float)),
                    "gemm_paired2_sk_q8_1 must be bit-identical to gemv_paired2_sk_q8_1");
        }
    }

    // SF4 & MX8 dequant vs dot consistency with dot_f32
    {
        const size_t nc = 256;
        std::vector<uint8_t> packed(nc / 2), sf4_sc(nc / 16), mx8_w(nc), mx8_sc(nc / 32);
        std::vector<float> vx(nc), dec(nc);
        for (auto& b : packed) b = static_cast<uint8_t>(rng() & 0xFFu);
        for (auto& b : sf4_sc) b = static_cast<uint8_t>(rng() % 120u);
        for (auto& b : mx8_w) b = static_cast<uint8_t>(rng() % 120u);
        for (auto& b : mx8_sc) b = static_cast<uint8_t>(118u + (rng() % 18u));
        for (auto& v : vx) v = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) * 0.005f;

        dequant_sf4_row(packed.data(), sf4_sc.data(), 0.75f, dec.data(), nc);
        const float sf4_dot = dot_sf4_f32_row(packed.data(), sf4_sc.data(), 0.75f, vx.data(), nc);
        const float sf4_ref = dot_f32(dec.data(), vx.data(), nc);
        require(std::fabs(sf4_dot - sf4_ref) <= 1e-3f * (1.0f + std::fabs(sf4_ref)), "SF4 dot vs dequant+dot_f32");

        dequant_mx8_row(mx8_w.data(), mx8_sc.data(), dec.data(), nc);
        const float mx8_dot = dot_mx8_f32_row(mx8_w.data(), mx8_sc.data(), vx.data(), nc);
        const float mx8_ref = dot_f32(dec.data(), vx.data(), nc);
        require(std::fabs(mx8_dot - mx8_ref) <= 1e-3f * (1.0f + std::fabs(mx8_ref)), "MX8 dot vs dequant+dot_f32");
    }

    std::cout << "[PASS] S_K / SF4 / MX8 codecs & dispatch guards + exact parity (active_sk_isa=" << isa << ")\n";
}

}  // namespace

int main() {
    try {
        test_type_geometry_and_out_of_range();
        test_isa_detection_invariants();
        test_dequant_guards_and_exact_parity();
        test_sk_codecs_edge_cases_and_parity();
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
    std::cout << "ALL PR19 W3-08 QUANT TYPES, ISA, DEQUANT & SK CODECS TESTS PASSED.\n";
    return 0;
}
