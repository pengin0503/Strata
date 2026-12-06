// engine/tests/pr19_w2_reader_ple_test.cpp
// PR #19 Wave 2 Lane W2-08 unit test (Win11 MSVC/Clang-CL + GCC portable):
// Verifies:
//   1. PLE-CP2 4x-unrolled dequantization bit-exact parity vs scalar reference across edge & Zen 5 dims.
//   2. PLE-CP2 null, misaligned src/dst, OOB, and overflow guards.
//   3. PleReader opt-in STRATA_PLE_CP2_PATH 0-SSD-wear non-pinned RAM residency, default-OFF invariant,
//      OOB zeroing, null-buffer guard, and malformed .ple2 rejection.
//   4. StrataFileReader direct Section 3 loading, ZSTD Section 0 manifest, and overflow/OOB guards.
//   5. GgufFile valid open + malformed/truncated/overflow header guards.

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/strata_reader.hpp"
#include "strata/ngram/ple_cp2.hpp"
#include "strata/ngram/ple_reader.hpp"

#include <zstd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#ifndef _WIN32
#include <stdlib.h>
#endif

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    std::printf("  %-72s %s\n", msg, cond ? "PASS" : "FAIL");
    if (!cond) ++g_fail;
}

void set_env_var(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

// Reference 1x scalar CP2 decoder for bit-exact parity comparison.
void ref_cp2_dequantize_row(const uint8_t* src, size_t dim, float* dst) {
    strata::ngram::PleCp2RowHeader hdr{};
    std::memcpy(&hdr, src, sizeof(hdr));
    const uint8_t* codes = src + sizeof(hdr);
    for (size_t i = 0; i < dim; ++i) {
        const uint8_t byte = codes[i >> 2];
        dst[i] = hdr.centroids[(byte >> ((i & 3u) * 2u)) & 3u];
    }
}

double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

template <class T>
void put_le(std::vector<uint8_t>& b, T v) {
    const size_t n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}

void put_gguf_str(std::vector<uint8_t>& b, const std::string& s) {
    put_le<uint64_t>(b, static_cast<uint64_t>(s.size()));
    b.insert(b.end(), s.begin(), s.end());
}

void test_ple_cp2_unrolled_and_guards() {
    std::printf("[1] PLE-CP2 4x-unrolled parity & null/misaligned/OOB guards\n");

    const size_t dims[] = {1, 2, 3, 4, 5, 15, 16, 17, 31, 32, 33, 63, 64, 160, 256, 257};
    bool all_bit_exact = true;
    bool all_cos_ok = true;
    for (size_t dim : dims) {
        std::vector<float> src(dim);
        for (size_t i = 0; i < dim; ++i) {
            src[i] = std::sin(static_cast<float>(i) * 0.37f + static_cast<float>(dim) * 0.11f) * 2.5f;
        }
        const size_t rb = strata::ngram::ple_cp2_row_bytes(dim);
        std::vector<uint8_t> packed(rb, 0);
        strata::ngram::ple_cp2_quantize_row(src.data(), dim, packed.data());

        std::vector<float> got(dim, -999.0f);
        std::vector<float> ref(dim, 999.0f);
        strata::ngram::ple_cp2_dequantize_row(packed.data(), dim, got.data());
        ref_cp2_dequantize_row(packed.data(), dim, ref.data());
        if (std::memcmp(got.data(), ref.data(), dim * sizeof(float)) != 0) all_bit_exact = false;
        if (dim >= 16 && cosine_sim(src.data(), got.data(), dim) < 0.90) all_cos_ok = false;
    }
    check(all_bit_exact, "4x-unrolled ple_cp2_dequantize_row bit-exact across 16 dims");
    check(all_cos_ok, "roundtrip cosine similarity >= 0.90 across dims >= 16");

    // Null & zero-dim guards (must be safe no-ops)
    float dummy_f[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    uint8_t dummy_u[32] = {};
    strata::ngram::ple_cp2_quantize_row(nullptr, 16, dummy_u);
    strata::ngram::ple_cp2_quantize_row(dummy_f, 16, nullptr);
    strata::ngram::ple_cp2_quantize_row(dummy_f, 0, dummy_u);
    strata::ngram::ple_cp2_dequantize_row(nullptr, 16, dummy_f);
    strata::ngram::ple_cp2_dequantize_row(dummy_u, 16, nullptr);
    strata::ngram::ple_cp2_dequantize_row(dummy_u, 0, dummy_f);
    check(true, "null and zero-dim guards do not crash");

    // Misaligned src (+1..+3) and misaligned dst (+1..+3) bit-exact parity
    constexpr size_t kDim = 160;
    std::vector<float> src(kDim);
    for (size_t i = 0; i < kDim; ++i) src[i] = static_cast<float>(i) * 0.05f - 4.0f;
    const size_t rb = strata::ngram::ple_cp2_row_bytes(kDim);
    std::vector<uint8_t> aligned_packed(rb, 0);
    strata::ngram::ple_cp2_quantize_row(src.data(), kDim, aligned_packed.data());
    std::vector<float> ref_out(kDim, 0.0f);
    ref_cp2_dequantize_row(aligned_packed.data(), kDim, ref_out.data());

    bool misalign_ok = true;
    for (size_t off = 1; off <= 3; ++off) {
        std::vector<uint8_t> src_buf(rb + 8, 0xAA);
        std::memcpy(src_buf.data() + off, aligned_packed.data(), rb);
        std::vector<uint8_t> dst_buf(kDim * sizeof(float) + 8, 0x55);
        strata::ngram::ple_cp2_dequantize_row(src_buf.data() + off, kDim,
                                              reinterpret_cast<float*>(dst_buf.data() + off));
        if (std::memcmp(dst_buf.data() + off, ref_out.data(), kDim * sizeof(float)) != 0) {
            misalign_ok = false;
        }
    }
    check(misalign_ok, "misaligned src/dst (+1..+3 bytes) decodes bit-exact");

    // Checked table helper: valid, OOB, truncated, overflow
    std::vector<float> chk_out(kDim, 1.0f);
    check(strata::ngram::ple_cp2_dequantize_row_checked(aligned_packed.data(), rb, 1, kDim, 0, chk_out.data()) &&
              std::memcmp(chk_out.data(), ref_out.data(), kDim * sizeof(float)) == 0,
          "ple_cp2_dequantize_row_checked valid row 0");
    std::fill(chk_out.begin(), chk_out.end(), 7.0f);
    const bool oob_ret = strata::ngram::ple_cp2_dequantize_row_checked(aligned_packed.data(), rb, 1, kDim, 1, chk_out.data());
    bool all_zero = true;
    for (float v : chk_out) if (v != 0.0f) all_zero = false;
    check(!oob_ret && all_zero, "ple_cp2_dequantize_row_checked OOB row returns false and zeros dst");

    std::fill(chk_out.begin(), chk_out.end(), 7.0f);
    const bool trunc_ret = strata::ngram::ple_cp2_dequantize_row_checked(aligned_packed.data(), rb - 1, 1, kDim, 0, chk_out.data());
    check(!trunc_ret, "ple_cp2_dequantize_row_checked truncated table returns false");
    check(strata::ngram::ple_cp2_row_bytes((std::numeric_limits<size_t>::max)()) == 0u,
          "ple_cp2_row_bytes overflow returns 0");
}

void test_ple_reader_cp2_nopin_ram() {
    std::printf("[2] PleReader STRATA_PLE_CP2_PATH 0-SSD-wear RAM residency & guards\n");

    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto ple2_path = tmp_dir / "pr19_w2_test_64x160.ple2";
    const auto bad_ple2_path = tmp_dir / "pr19_w2_test_bad.ple2";

    constexpr uint64_t kRows = 64;
    constexpr uint32_t kDim = 160;
    const uint32_t cp2_rb = static_cast<uint32_t>(strata::ngram::ple_cp2_row_bytes(kDim));
    const uint32_t f32_rb = kDim * static_cast<uint32_t>(sizeof(float));

    std::vector<float> expected(kRows * kDim, 0.0f);
    {
        strata::ngram::PleCp2FileHeader hdr{};
        std::memcpy(hdr.magic, "PLCP", 4);
        hdr.version = 1u;
        hdr.n_vocab = kRows;
        hdr.dim = kDim;
        hdr.row_bytes = cp2_rb;

        std::ofstream ofs(ple2_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        std::vector<float> src(kDim);
        std::vector<uint8_t> packed(cp2_rb);
        for (uint64_t r = 0; r < kRows; ++r) {
            for (uint32_t j = 0; j < kDim; ++j) {
                src[j] = std::cos(static_cast<float>(r * 13 + j) * 0.17f);
            }
            strata::ngram::ple_cp2_quantize_row(src.data(), kDim, packed.data());
            ref_cp2_dequantize_row(packed.data(), kDim, expected.data() + r * kDim);
            ofs.write(reinterpret_cast<const char*>(packed.data()), static_cast<std::streamsize>(packed.size()));
        }
    }

    // 2a. Default OFF: STRATA_PLE_CP2_PATH unset -> nonexistent GGUF fails
    set_env_var("STRATA_PLE_CP2_PATH", nullptr);
    {
        strata::ngram::PleReader rd;
        std::string err;
        check(!rd.open("/nonexistent/pr19_w2_dummy.gguf", 0, 64, 4, 0, err, false, 90),
              "default OFF (STRATA_PLE_CP2_PATH unset): nonexistent file rejected");
        // Overflow guard on n_rows * row_bytes
        check(!rd.open("/nonexistent/pr19_w2_dummy.gguf", 0, (std::numeric_limits<uint64_t>::max)() / 4, 4, 0, err, false, 90),
              "n_rows * row_bytes overflow rejected cleanly");
    }

    // 2b. Opt-in ON: STRATA_PLE_CP2_PATH loads into non-pinned RAM with 0 SSD I/O
    set_env_var("STRATA_PLE_CP2_PATH", ple2_path.string().c_str());
    {
        strata::ngram::PleReader rd;
        std::string err;
        // Mismatched row_bytes rejected
        check(!rd.open("/unused.gguf", 0, 0, 4, 0, err, false, 90),
              "STRATA_PLE_CP2_PATH mismatched row_bytes rejected");

        const bool opened = rd.open("/unused.gguf", 0, 0, 4, 0, err, false, f32_rb);
        check(opened && rd.is_open() && rd.row_bytes() == f32_rb,
              "STRATA_PLE_CP2_PATH opens into non-pinned RAM");

        const std::vector<uint32_t> q = {0u, 17u, 63u, 64u, 999999u};
        std::vector<float> out(q.size() * kDim, -1.0f);
        auto t = rd.issue(q.data(), q.size(), reinterpret_cast<uint8_t*>(out.data()));
        check(rd.collect(t, err), "issue+collect succeeds in CP2 RAM mode");

        bool parity_ok = true;
        for (size_t i = 0; i < q.size(); ++i) {
            const float* got = out.data() + i * kDim;
            if (q[i] < kRows) {
                if (std::memcmp(got, expected.data() + q[i] * kDim, f32_rb) != 0) parity_ok = false;
            } else {
                for (uint32_t j = 0; j < kDim; ++j) if (got[j] != 0.0f) parity_ok = false;
            }
        }
        check(parity_ok, "CP2 RAM rows match reference bit-exact and OOB rows zeroed");

        // Misaligned output buffer in issue()
        std::vector<uint8_t> mis_out(f32_rb + 4, 0xCC);
        uint32_t single_row = 7u;
        auto t2 = rd.issue(&single_row, 1, mis_out.data() + 1);
        check(rd.collect(t2, err) && std::memcmp(mis_out.data() + 1, expected.data() + 7 * kDim, f32_rb) == 0,
              "CP2 RAM issue() with misaligned output buffer decodes bit-exact");

        const auto st = rd.snapshot();
        check(st.reads == 0u && st.bytes == 0u && st.requests == 6u && st.cache_hits == 4u,
              "0 SSD reads / 0 SSD bytes verified in ReaderStats");

        // Null rows/output guard
        auto t_null = rd.issue(nullptr, 2, mis_out.data());
        check(!rd.collect(t_null, err), "issue(nullptr, 2, dst) reports error on collect");

        rd.close();
        check(!rd.is_open(), "close() releases CP2 RAM table cleanly");
    }

    // 2c. Malformed .ple2 file rejected cleanly
    {
        std::ofstream ofs(bad_ple2_path, std::ios::binary);
        const char junk[32] = "BAD!not_a_valid_ple2_file_here!";
        ofs.write(junk, sizeof(junk));
    }
    set_env_var("STRATA_PLE_CP2_PATH", bad_ple2_path.string().c_str());
    {
        strata::ngram::PleReader rd;
        std::string err;
        check(!rd.open("/unused.gguf", 0, 0, 4, 0, err, false, f32_rb),
              "malformed .ple2 bad magic rejected cleanly");
    }

    set_env_var("STRATA_PLE_CP2_PATH", nullptr);
    std::filesystem::remove(ple2_path);
    std::filesystem::remove(bad_ple2_path);
}

void test_strata_reader_hardening() {
    std::printf("[3] StrataFileReader direct Section 3 & overflow/OOB hardening\n");

    using namespace strata::artifact;
    const auto path = std::filesystem::temp_directory_path() / "pr19_w2_strata_test.strata";

    // Build a valid 4 KiB .strata file with Section 0 (ZSTD manifest), Section 3 (2 experts + vram_load_order),
    // and Section 4 (2 expert bodies, where expert 1 has an intentionally out-of-bounds body_offset).
    const std::string manifest = R"({"arch":"test_moe","num_physical_layers":1,"num_experts_per_layer":2})";
    std::vector<uint8_t> zmanifest(ZSTD_compressBound(manifest.size()));
    const size_t zsz = ZSTD_compress(zmanifest.data(), zmanifest.size(), manifest.data(), manifest.size(), 1);
    check(!ZSTD_isError(zsz), "ZSTD_compress synthetic manifest");
    zmanifest.resize(zsz);

    constexpr uint64_t off0 = STRATA_PAGE_SIZE;       // 4096
    constexpr uint64_t off3 = STRATA_PAGE_SIZE * 2;   // 8192
    constexpr uint64_t off4 = STRATA_PAGE_SIZE * 3;   // 12288
    constexpr uint64_t sec4_len = 128;
    constexpr uint64_t total_len = off4 + STRATA_PAGE_SIZE;

    std::vector<uint8_t> img(total_len, 0);
    const uint8_t magic[8] = {'S', 'T', 'R', 'A', 'T', 'A', 0x00, 0x01};
    std::memcpy(img.data(), magic, 8);
    uint32_t flags = 1u;
    uint16_t profile = static_cast<uint16_t>(StrataProfile::Tiered);
    uint16_t nsec = STRATA_NUM_SECTIONS;
    std::memcpy(img.data() + 8, &flags, 4);
    std::memcpy(img.data() + 12, &profile, 2);
    std::memcpy(img.data() + 14, &nsec, 2);

    StrataSectionEntry secs[STRATA_NUM_SECTIONS]{};
    for (uint32_t i = 0; i < STRATA_NUM_SECTIONS; ++i) secs[i].section_id = i;
    secs[0].file_offset = off0;
    secs[0].byte_length = zmanifest.size();
    secs[3].file_offset = off3;
    secs[3].byte_length = 2 * (sizeof(StrataExpertEntry) + sizeof(uint16_t));
    secs[3].flags = 1u;  // has vram_load_order
    secs[4].file_offset = off4;
    secs[4].byte_length = sec4_len;

    std::memcpy(img.data() + STRATA_TABLE_OFFSET_4K, secs, sizeof(secs));
    std::memcpy(img.data() + off0, zmanifest.data(), zmanifest.size());

    StrataExpertEntry e0{}, e1{};
    e0.expert_id = 10;
    e0.body_offset = 0;
    e0.body_bytes = 64;
    e1.expert_id = 11;
    e1.body_offset = 100;
    e1.body_bytes = 64;  // 100 + 64 > sec4_len (128) -> must be rejected by read_expert_body!
    uint16_t order[2] = {1u, 0u};
    std::memcpy(img.data() + off3, &e0, sizeof(e0));
    std::memcpy(img.data() + off3 + sizeof(e0), &e1, sizeof(e1));
    std::memcpy(img.data() + off3 + 2 * sizeof(StrataExpertEntry), order, sizeof(order));
    for (size_t i = 0; i < 64; ++i) img[off4 + i] = static_cast<uint8_t>(0xA0 + (i & 0x1F));

    {
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(img.data()), static_cast<std::streamsize>(img.size()));
    }

    StrataFileReader rd;
    std::string err;
    check(rd.open(path.string(), err), "StrataFileReader opens synthetic 4 KiB file");
    check(rd.expert_directory().size() == 2 && rd.vram_load_order().size() == 2 &&
              rd.expert_directory()[0].expert_id == 10 && rd.vram_load_order()[0] == 1u,
          "direct Section 3 read loads experts and vram_load_order");

    std::string arch;
    uint64_t nl = 0;
    check(rd.manifest_top_string("arch", arch) && arch == "test_moe" &&
              rd.manifest_top_uint("num_physical_layers", nl) && nl == 1u,
          "manifest_top_string and manifest_top_uint parse correctly");
    check(!rd.manifest_top_string(nullptr, arch) && !rd.manifest_top_uint(nullptr, nl),
          "manifest_top_* null key guards return false");

    std::vector<uint8_t> body;
    check(rd.read_expert_body(0, body, err) && body.size() == 64 && body[0] == 0xA0,
          "read_expert_body(0) reads valid expert body");
    check(!rd.read_expert_body(1, body, err),
          "read_expert_body(1) rejects entry extending past Section 4 bounds");
    check(!rd.read_expert_body(99, body, err),
          "read_expert_body(99) rejects OOB dir_index");

    uint8_t tmp[8] = {};
    check(!rd.read_at(0, nullptr, 8, err), "read_at rejects null destination buffer");
    check(!rd.read_at(total_len - 4, tmp, 8, err), "read_at rejects read past EOF");
    check(!rd.read_section(99, body, err), "read_section rejects invalid section_id");

    rd.close();
    std::filesystem::remove(path);
}

void test_gguf_reader_guards() {
    std::printf("[4] GgufFile valid open & malformed/overflow guards\n");

    const auto tmp = std::filesystem::temp_directory_path();
    const auto p_ok = tmp / "pr19_w2_gguf_ok.gguf";
    const auto p_ovf = tmp / "pr19_w2_gguf_ovf.gguf";

    // Valid GGUF v3
    {
        std::vector<uint8_t> b;
        put_le<uint32_t>(b, 0x46554747u);
        put_le<uint32_t>(b, 3u);
        put_le<uint64_t>(b, 1u);
        put_le<uint64_t>(b, 0u);
        put_gguf_str(b, "blk.0.attn_q.weight");
        put_le<uint32_t>(b, 1u);
        put_le<uint64_t>(b, 8u);
        put_le<uint32_t>(b, 0u);  // F32
        put_le<uint64_t>(b, 0u);
        b.resize((b.size() + 31u) / 32u * 32u + 32u, 0);
        std::ofstream(p_ok, std::ios::binary).write(reinterpret_cast<const char*>(b.data()),
                                                    static_cast<std::streamsize>(b.size()));
    }
    {
        bool opened = false;
        try {
            strata::GgufFile g(p_ok.string());
            opened = (g.tensors().size() == 1 && g.find("blk.0.attn_q.weight") != nullptr);
        } catch (...) {
            opened = false;
        }
        check(opened, "GgufFile opens valid synthetic GGUF v3");
    }

    // Overflowing string length
    {
        std::vector<uint8_t> b;
        put_le<uint32_t>(b, 0x46554747u);
        put_le<uint32_t>(b, 3u);
        put_le<uint64_t>(b, 1u);
        put_le<uint64_t>(b, 0u);
        put_le<uint64_t>(b, (std::numeric_limits<uint64_t>::max)() - 7u);
        b.resize(64, 0);
        std::ofstream(p_ovf, std::ios::binary).write(reinterpret_cast<const char*>(b.data()),
                                                     static_cast<std::streamsize>(b.size()));
    }
    {
        bool rejected = false;
        try {
            strata::GgufFile g(p_ovf.string());
        } catch (const std::exception&) {
            rejected = true;
        }
        check(rejected, "GgufFile rejects overflowing string length in header");
    }

    std::filesystem::remove(p_ok);
    std::filesystem::remove(p_ovf);
}

}  // namespace

int main() {
    std::printf("=== PR #19 Wave 2 Lane W2-08: Reader & PLE-CP2 Test Suite ===\n");
    test_ple_cp2_unrolled_and_guards();
    test_ple_reader_cp2_nopin_ram();
    test_strata_reader_hardening();
    test_gguf_reader_guards();
    std::printf("=== Result: %s (%d failed) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
