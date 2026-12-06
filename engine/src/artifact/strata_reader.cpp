// src/artifact/strata_reader.cpp - Native .strata v1.0 container reader (docs/FORMAT-SPEC.md §2)
// Reads both header layouts (4 KiB and 16 KiB aligned): strata_layout.hpp.
#include "strata/artifact/strata_reader.hpp"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Warray-bounds"
#endif
#include "strata/artifact/strata_layout.hpp"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <zstd.h>

#include <cerrno>
#include <cstring>
#include <limits>

namespace strata::artifact {
namespace {

constexpr uint64_t kMaxManifestBytes = 256ull * 1024ull * 1024ull;

bool seek_abs(std::FILE* fp, uint64_t off) noexcept {
    if (!fp || off > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())) return false;
#if defined(_WIN32)
    return _fseeki64(fp, static_cast<__int64>(off), SEEK_SET) == 0;
#else
    return fseeko(fp, static_cast<off_t>(off), SEEK_SET) == 0;
#endif
}

bool range_in_bounds(uint64_t offset, uint64_t length, uint64_t limit) noexcept {
    return offset <= limit && length <= limit - offset;
}

bool read_exact_at(std::FILE* fp, uint64_t file_size, uint64_t abs_offset, void* dst, size_t bytes,
                   std::string& err) {
    if (!fp) {
        err = "File not open";
        return false;
    }
    if (bytes == 0) return true;
    if (!dst) {
        err = "Null destination buffer";
        return false;
    }
    if (file_size != 0 && !range_in_bounds(abs_offset, static_cast<uint64_t>(bytes), file_size)) {
        err = "Read extends past end of file at offset " + std::to_string(abs_offset);
        return false;
    }
    if (!seek_abs(fp, abs_offset)) {
        err = "Seek failed at offset " + std::to_string(abs_offset);
        return false;
    }
    if (std::fread(dst, 1, bytes, fp) != bytes) {
        err = "Short read at offset " + std::to_string(abs_offset);
        return false;
    }
    return true;
}

}  // namespace

void StrataFileReader::close() {
    if (fp_) {
        std::fclose(fp_);
        fp_ = nullptr;
    }
    file_size_ = 0;
    hdr_ = StrataHeader{};
    manifest_json_.clear();
    experts_.clear();
    vram_load_order_.clear();
}

bool StrataFileReader::manifest_top_string(const char* key, std::string& out) const {
    if (!key) return false;
    return strata_manifest_top_value(manifest_json_, key, true, out);
}

bool StrataFileReader::manifest_top_uint(const char* key, uint64_t& out) const {
    if (!key) return false;
    std::string t;
    if (!strata_manifest_top_value(manifest_json_, key, false, t)) return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(t.c_str(), &end, 10);
    if (errno == ERANGE || end == t.c_str()) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool StrataFileReader::is_vision_shard() const {
    if (hdr_.profile == StrataProfile::VisionShard) return true;
    std::string arch;
    return manifest_top_string("arch", arch) && arch == "inkling2_vision";
}

bool StrataFileReader::open(const std::string& path, std::string& err) {
    close();
    fp_ = std::fopen(path.c_str(), "rb");
    if (!fp_) {
        err = "Failed to open .strata file: " + path;
        return false;
    }
    uint8_t frame[STRATA_PAGE_SIZE];
    if (std::fread(frame, 1, STRATA_PAGE_SIZE, fp_) != STRATA_PAGE_SIZE) {
        err = "Short read on .strata 4 KiB header frame";
        close();
        return false;
    }
    file_size_ = strata_file_size(fp_);
    if (!strata_parse_header_frame(frame, STRATA_PAGE_SIZE, file_size_, hdr_, err)) {
        close();
        return false;
    }

    // Decompress ZSTD Section 0 manifest
    std::vector<uint8_t> s0;
    if (!read_section(0, s0, err)) {
        close();
        return false;
    }
    if (!s0.empty()) {
        unsigned long long const rsize = ZSTD_getFrameContentSize(s0.data(), s0.size());
        if (rsize == ZSTD_CONTENTSIZE_ERROR) {
            err = "Section 0 manifest is not valid ZSTD";
            close();
            return false;
        }
        if (rsize != ZSTD_CONTENTSIZE_UNKNOWN) {
            if (rsize > kMaxManifestBytes ||
                rsize > static_cast<unsigned long long>((std::numeric_limits<size_t>::max)())) {
                err = "Section 0 manifest exceeds maximum allowed size";
                close();
                return false;
            }
            manifest_json_.resize(static_cast<size_t>(rsize));
            size_t const dsize = ZSTD_decompress(manifest_json_.data(), manifest_json_.size(), s0.data(), s0.size());
            if (ZSTD_isError(dsize)) {
                err = std::string("ZSTD decompress failed: ") + ZSTD_getErrorName(dsize);
                close();
                return false;
            }
            manifest_json_.resize(dsize);
        } else {
            // Streaming decompress fallback with bounded output and upfront reserve
            ZSTD_DCtx* dctx = ZSTD_createDCtx();
            if (!dctx) {
                err = "ZSTD_createDCtx failed";
                close();
                return false;
            }
            const size_t est = (s0.size() <= kMaxManifestBytes / 4u) ? (s0.size() * 4u) : static_cast<size_t>(kMaxManifestBytes);
            manifest_json_.reserve(est);
            ZSTD_inBuffer in_b{s0.data(), s0.size(), 0};
            std::vector<char> chunk(ZSTD_DStreamOutSize());
            while (in_b.pos < in_b.size) {
                ZSTD_outBuffer out_b{chunk.data(), chunk.size(), 0};
                size_t ret = ZSTD_decompressStream(dctx, &out_b, &in_b);
                if (ZSTD_isError(ret)) {
                    err = std::string("ZSTD stream decompress failed: ") + ZSTD_getErrorName(ret);
                    ZSTD_freeDCtx(dctx);
                    close();
                    return false;
                }
                if (out_b.pos > kMaxManifestBytes - manifest_json_.size()) {
                    err = "Section 0 streamed manifest exceeds maximum allowed size";
                    ZSTD_freeDCtx(dctx);
                    close();
                    return false;
                }
                manifest_json_.append(chunk.data(), out_b.pos);
            }
            ZSTD_freeDCtx(dctx);
        }
    }

    // Load Section 3 expert directory directly into destination vectors (no temporary s3 copy).
    const auto& sec3 = hdr_.sections[3];
    if (sec3.byte_length > 0) {
        if (file_size_ != 0 && !range_in_bounds(sec3.file_offset, sec3.byte_length, file_size_)) {
            err = "Section 3 extends past the end of the file (truncated file?)";
            close();
            return false;
        }
        const bool has_vram_order = ((sec3.flags & 1u) != 0);
        // 4 KiB layout: the length is exact.  16 KiB layout: it is padded, the manifest says how many entries there are.
        const uint64_t manifest_n =
            (hdr_.layout == StrataLayout::Page16K) ? strata_manifest_expert_count(manifest_json_) : 0;
        size_t n = 0;
        if (!strata_section3_entry_count(hdr_, sec3.byte_length, has_vram_order, manifest_n, n, err)) {
            close();
            return false;
        }
        if (n > (std::numeric_limits<size_t>::max)() / sizeof(StrataExpertEntry)) {
            err = "Section 3 expert count overflows size_t";
            close();
            return false;
        }
        const size_t dir_bytes = n * sizeof(StrataExpertEntry);
        const size_t order_bytes = has_vram_order ? (n * sizeof(uint16_t)) : 0u;
        if (static_cast<uint64_t>(dir_bytes) > sec3.byte_length ||
            static_cast<uint64_t>(order_bytes) > sec3.byte_length - static_cast<uint64_t>(dir_bytes)) {
            err = "Section 3 entry table exceeds section bounds";
            close();
            return false;
        }
        experts_.resize(n);
        if (dir_bytes > 0 && !read_at(sec3.file_offset, experts_.data(), dir_bytes, err)) {
            close();
            return false;
        }
        if (has_vram_order) {
            vram_load_order_.resize(n);
            if (order_bytes > 0 &&
                !read_at(sec3.file_offset + static_cast<uint64_t>(dir_bytes), vram_load_order_.data(), order_bytes, err)) {
                close();
                return false;
            }
        } else if (hdr_.layout == StrataLayout::Page16K && manifest_n == 0) {
            // Padded 16 KiB Section 3 of a manifest without a count (Hy4): trailing zero entries are padding.
            static const uint8_t kZero[sizeof(StrataExpertEntry)] = {};
            while (n > 0 && std::memcmp(&experts_[n - 1], kZero, sizeof(kZero)) == 0) --n;
            experts_.resize(n);
        }
    }

    return true;
}

bool StrataFileReader::read_at(uint64_t abs_offset, void* dst, size_t bytes, std::string& err) const {
    return read_exact_at(fp_, file_size_, abs_offset, dst, bytes, err);
}

bool StrataFileReader::read_section(uint32_t section_id, std::vector<uint8_t>& out, std::string& err) const {
    if (section_id >= STRATA_NUM_SECTIONS) {
        err = "Invalid section_id";
        return false;
    }
    const auto& sec = hdr_.sections[section_id];
    if (sec.byte_length == 0) {
        out.clear();
        return true;
    }
    // A header whose lengths run past the file or exceed size_t would request an invalid allocation.
    if (sec.byte_length > static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) ||
        (file_size_ != 0 && !range_in_bounds(sec.file_offset, sec.byte_length, file_size_))) {
        err = "Section " + std::to_string(section_id) + " extends past the end of the file (truncated file?)";
        return false;
    }
    out.resize(static_cast<size_t>(sec.byte_length));
    return read_at(sec.file_offset, out.data(), out.size(), err);
}

bool StrataFileReader::read_expert_body(size_t dir_index, std::vector<uint8_t>& out, std::string& err) const {
    if (dir_index >= experts_.size()) {
        err = "Expert directory index out of bounds";
        return false;
    }
    const auto& e = experts_[dir_index];
    const auto& sec4 = hdr_.sections[4];
    if (!range_in_bounds(e.body_offset, static_cast<uint64_t>(e.body_bytes), sec4.byte_length)) {
        err = "Expert body extends past Section 4 bounds";
        return false;
    }
    if (sec4.file_offset > (std::numeric_limits<uint64_t>::max)() - e.body_offset) {
        err = "Expert body file offset overflow";
        return false;
    }
    const uint64_t abs_off = sec4.file_offset + e.body_offset;
    if (file_size_ != 0 && !range_in_bounds(abs_off, static_cast<uint64_t>(e.body_bytes), file_size_)) {
        err = "Expert body extends past the end of the file (truncated file?)";
        return false;
    }
    out.resize(e.body_bytes);
    return read_at(abs_off, out.data(), e.body_bytes, err);
}

}  // namespace strata::artifact
