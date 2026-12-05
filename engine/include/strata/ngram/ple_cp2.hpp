// include/strata/ngram/ple_cp2.hpp
// Uniform 2-bit Centroid/Lloyd-Max Per-Layer Embedding (PLE) compression (v7.0 Axis 1 / Wave 12).
// Compresses Qwen4-35B-A3B's 20B PLE table from ~11.52 GB (Q4) / ~21.76 GB (Q8_0) down to ~5.44 GB in RAM
// (0 B SSD I/O during inference; fits cleanly alongside UD-IQ4_XS on 32 GB DDR5 hosts).
// Each row stores 4 FP32 centroids (16 B) + packed 2-bit indices (dim / 4 bytes) for ~0.2-0.3 us/tok Zen 5 decode.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::ngram {

struct PleCp2RowHeader {
    float centroids[4];   // sorted 4-level Lloyd-Max codebook for this row
};

constexpr size_t ple_cp2_row_bytes(size_t dim) noexcept {
    return sizeof(PleCp2RowHeader) + (dim + 3u) / 4u;
}

/// Quantize one FP32 PLE row into uniform 2-bit centroid format (4 iterations of 1-D Lloyd-Max k-means).
inline void ple_cp2_quantize_row(const float* src, size_t dim, uint8_t* dst) noexcept {
    if (dim == 0) return;
    float mn = src[0], mx = src[0];
    for (size_t i = 1; i < dim; ++i) {
        mn = std::min(mn, src[i]);
        mx = std::max(mx, src[i]);
    }
    PleCp2RowHeader hdr{};
    const float span = mx - mn;
    for (int c = 0; c < 4; ++c) {
        hdr.centroids[c] = mn + span * (static_cast<float>(c) + 0.5f) * 0.25f;
    }
    // 4 fast Lloyd-Max refinement iterations
    for (int it = 0; it < 4; ++it) {
        float sum[4] = {0, 0, 0, 0};
        uint32_t cnt[4] = {0, 0, 0, 0};
        const float t0 = 0.5f * (hdr.centroids[0] + hdr.centroids[1]);
        const float t1 = 0.5f * (hdr.centroids[1] + hdr.centroids[2]);
        const float t2 = 0.5f * (hdr.centroids[2] + hdr.centroids[3]);
        for (size_t i = 0; i < dim; ++i) {
            const float x = src[i];
            const int b = (x >= t1) ? ((x >= t2) ? 3 : 2) : ((x >= t0) ? 1 : 0);
            sum[b] += x;
            ++cnt[b];
        }
        for (int c = 0; c < 4; ++c) {
            if (cnt[c] > 0) hdr.centroids[c] = sum[c] / static_cast<float>(cnt[c]);
        }
    }
    std::memcpy(dst, &hdr, sizeof(hdr));
    uint8_t* codes = dst + sizeof(hdr);
    const size_t n_code_bytes = (dim + 3u) / 4u;
    std::memset(codes, 0, n_code_bytes);
    const float t0 = 0.5f * (hdr.centroids[0] + hdr.centroids[1]);
    const float t1 = 0.5f * (hdr.centroids[1] + hdr.centroids[2]);
    const float t2 = 0.5f * (hdr.centroids[2] + hdr.centroids[3]);
    for (size_t i = 0; i < dim; ++i) {
        const float x = src[i];
        const uint8_t b = static_cast<uint8_t>((x >= t1) ? ((x >= t2) ? 3u : 2u) : ((x >= t0) ? 1u : 0u));
        codes[i >> 2] |= static_cast<uint8_t>(b << ((i & 3u) * 2u));
    }
}

/// Dequantize one CP 2-bit PLE row into FP32 (branchless 4-element unrolled LUT decode).
inline void ple_cp2_dequantize_row(const uint8_t* src, size_t dim, float* dst) noexcept {
    PleCp2RowHeader hdr{};
    std::memcpy(&hdr, src, sizeof(hdr));
    const uint8_t* codes = src + sizeof(hdr);
    size_t i = 0;
    for (; i + 3 < dim; i += 4) {
        const uint8_t byte = codes[i >> 2];
        dst[i + 0] = hdr.centroids[(byte >> 0) & 3u];
        dst[i + 1] = hdr.centroids[(byte >> 2) & 3u];
        dst[i + 2] = hdr.centroids[(byte >> 4) & 3u];
        dst[i + 3] = hdr.centroids[(byte >> 6) & 3u];
    }
    for (; i < dim; ++i) {
        const uint8_t byte = codes[i >> 2];
        dst[i] = hdr.centroids[(byte >> ((i & 3u) * 2u)) & 3u];
    }
}

}  // namespace strata::ngram
