// capture.cpp - reader for the Stage 0 kvq capture format.
// MIT License - Copyright (c) 2026 Strata contributors

#include "capture.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace kvqcap {

bool Reader::open(const std::string & path, std::string & err) {
    path_ = path;
    f_ = std::fopen(path.c_str(), "rb");
    if (f_ == nullptr) {
        err = "cannot open " + path;
        return false;
    }
    std::setvbuf(f_, nullptr, _IOFBF, 4u << 20);
    pos_ = 0;
    return true;
}

bool Reader::read_exact(void * p, size_t n) {
    if (n == 0) {
        return true;
    }
    if (std::fread(p, 1, n, f_) != n) {
        return false;
    }
    pos_ += n;
    return true;
}

bool Reader::skip(uint64_t n) {
    if (n == 0) {
        return true;
    }
    if (std::fseek(f_, static_cast<long>(n), SEEK_CUR) != 0) {
        return false;
    }
    pos_ += n;
    return true;
}

bool Reader::u8(uint8_t & v) { return read_exact(&v, sizeof(v)); }
bool Reader::u16(uint16_t & v) { return read_exact(&v, sizeof(v)); }
bool Reader::u32(uint32_t & v) { return read_exact(&v, sizeof(v)); }
bool Reader::u64(uint64_t & v) { return read_exact(&v, sizeof(v)); }
bool Reader::f32(float & v) { return read_exact(&v, sizeof(v)); }
bool Reader::f64(double & v) { return read_exact(&v, sizeof(v)); }

bool Reader::pad() {
    const size_t p = static_cast<size_t>((8 - (pos_ & 7)) & 7);
    return skip(p);
}

bool Reader::read(Capture & out, std::string & err) {
    if (f_ == nullptr) {
        err = "reader is not open";
        return false;
    }
    char magic[8];
    uint32_t version = 0, reserved = 0;
    if (!read_exact(magic, 8) || std::memcmp(magic, "STRKVQ01", 8) != 0) {
        err = "not a kvq capture (bad magic)";
        return false;
    }
    if (!u32(version) || !u32(reserved)) {
        err = "truncated stream header";
        return false;
    }
    if (version != 1) {
        err = "unsupported capture version " + std::to_string(version);
        return false;
    }

    for (;;) {
        uint32_t type = 0, flags = 0;
        uint64_t bytes = 0;
        if (!u32(type) || !u32(flags) || !u64(bytes)) {
            err = "truncated record header";
            return false;
        }
        (void) flags;

        if (type == REC_META) {
            uint32_t n = 0;
            if (!u32(n)) { err = "truncated meta"; return false; }
            for (uint32_t i = 0; i < n; ++i) {
                uint16_t kl = 0, vl = 0;
                if (!u16(kl) || !u16(vl)) { err = "truncated meta pair"; return false; }
                std::string k(kl, '\0'), v(vl, '\0');
                if ((kl && !read_exact(&k[0], kl)) || (vl && !read_exact(&v[0], vl))) {
                    err = "truncated meta string";
                    return false;
                }
                out.meta[std::move(k)] = std::move(v);
            }
        } else if (type == REC_VISIT) {
            uint32_t f[14];
            for (auto & x : f) {
                if (!u32(x)) { err = "truncated visit"; return false; }
            }
            Visit vi;
            vi.index = static_cast<int>(f[0]);
            vi.layer = static_cast<int>(f[1]);
            vi.n_kv = static_cast<int>(f[2]);
            vi.head_dim = static_cast<int>(f[3]);
            vi.n_head = static_cast<int>(f[4]);
            vi.hidden = static_cast<int>(f[5]);
            const uint32_t wo_rows = f[6] ? f[6] : f[5];
            const uint32_t wo_cols = f[7];
            vi.d_rel = static_cast<int>(f[8]);
            vi.rel_extent = static_cast<int>(f[9]);
            const bool has_rel = f[10] != 0;
            vi.q_dim = vi.n_head * vi.head_dim;
            vi.wo.resize(static_cast<size_t>(wo_rows) * wo_cols);
            if (!vi.wo.empty() && !read_exact(vi.wo.data(), vi.wo.size() * sizeof(float))) {
                err = "truncated o_proj"; return false;
            }
            if (has_rel && vi.d_rel > 0 && vi.rel_extent > 0) {
                vi.rel.resize(static_cast<size_t>(vi.d_rel) * vi.rel_extent);
                if (!read_exact(vi.rel.data(), vi.rel.size() * sizeof(float))) {
                    err = "truncated rel_proj"; return false;
                }
            }
            out.visits[vi.index] = std::move(vi);
        } else if (type == REC_ROW) {
            uint32_t visit = 0, pos = 0, kv_dim = 0, kbytes = 0, vbytes = 0;
            uint32_t nks = 0, nvs = 0, nq = 0, nrb = 0, ns = 0;
            uint8_t dtype = 0, rflags = 0;
            uint16_t rres = 0;
            if (!u32(visit) || !u32(pos) || !u8(dtype) || !u8(rflags) || !u16(rres) ||
                !u32(kv_dim) || !u32(kbytes) || !u32(vbytes) || !u32(nks) || !u32(nvs) ||
                !u32(nq) || !u32(nrb) || !u32(ns)) {
                err = "truncated row header"; return false;
            }
            Row row;
            row.pos = static_cast<int>(pos);
            row.dtype = dtype;
            row.kv_dim = kv_dim;
            row.k_raw.resize(kbytes);
            row.v_raw.resize(vbytes);
            row.k_scale.resize(nks);
            row.v_scale.resize(nvs);
            row.q.resize(nq);
            row.rb.resize(nrb);
            row.sink.resize(ns);
            if (!read_exact(row.k_raw.data(), kbytes) || !read_exact(row.v_raw.data(), vbytes) ||
                !read_exact(row.k_scale.data(), nks * sizeof(float)) ||
                !read_exact(row.v_scale.data(), nvs * sizeof(float)) ||
                !read_exact(row.q.data(), nq * sizeof(float)) ||
                !read_exact(row.rb.data(), nrb * sizeof(float)) ||
                !read_exact(row.sink.data(), ns * sizeof(float))) {
                err = "truncated row payload"; return false;
            }
            auto & vi = out.visits[static_cast<int>(visit)];
            if (vi.index < 0) {
                vi.index = static_cast<int>(visit);
            }
            vi.rows[static_cast<int>(pos)] = std::move(row);
        } else if (type == REC_QACC) {
            uint32_t visit = 0, chunk = 0, n = 0, n_kv = 0, hd = 0;
            if (!u32(visit) || !u32(chunk) || !u32(n) || !u32(n_kv) || !u32(hd)) {
                err = "truncated qacc"; return false;
            }
            QAcc a;
            a.n = static_cast<int>(n);
            a.v.resize(static_cast<size_t>(n_kv) * hd * hd);
            if (!read_exact(a.v.data(), a.v.size() * sizeof(double))) {
                err = "truncated qacc payload"; return false;
            }
            out.qacc[static_cast<int>(visit)][static_cast<int>(chunk)] = std::move(a);
        } else if (type == REC_GACC) {
            uint32_t visit = 0, chunk = 0, n = 0, qd = 0;
            if (!u32(visit) || !u32(chunk) || !u32(n) || !u32(qd)) {
                err = "truncated gacc"; return false;
            }
            GAcc a;
            a.n = static_cast<int>(n);
            a.v.resize(qd);
            if (!read_exact(a.v.data(), a.v.size() * sizeof(double))) {
                err = "truncated gacc payload"; return false;
            }
            out.gacc[static_cast<int>(visit)][static_cast<int>(chunk)] = std::move(a);
        } else if (type == REC_END) {
            if (!u64(out.end_rows) || !u64(out.end_tokens)) {
                // Older/partial files may stop here; do not fail the read.
                std::clearerr(f_);
            }
            break;
        } else {
            if (!skip(bytes)) {
                err = "truncated unknown record"; return false;
            }
        }
        if (!pad()) {
            err = "truncated record padding";
            return false;
        }
    }

    for (auto & kv : out.visits) {
        if (!kv.second.rows.empty()) {
            out.max_pos = std::max(out.max_pos, kv.second.rows.rbegin()->first);
        }
    }
    return true;
}

float fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

float fp8_e4m3_to_f32(uint8_t v) {
    const uint32_t sign = static_cast<uint32_t>(v & 0x80u) << 24;
    const uint32_t exp = (v >> 3) & 0x0Fu;
    const uint32_t mant = v & 0x07u;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // subnormal: mant/8 * 2^-6
            bits = sign | (static_cast<uint32_t>(127 - 6) << 23) | (mant << 20);
        }
    } else if (exp == 15) {
        // E4M3FN: exp=15 is finite only for mant < 7; 0x7F/0xFF are NaN.
        if (mant == 7) {
            bits = sign | 0x7FC00000u;
        } else {
            bits = sign | ((15 - 7 + 127) << 23) | (mant << 20);
        }
    } else {
        bits = sign | ((exp - 7 + 127) << 23) | (mant << 20);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

bool dequant_row(uint8_t dtype, const uint8_t * raw, uint32_t raw_bytes,
                 const float * scales, uint32_t n_scales, int kv_dim,
                 std::vector<float> & out) {
    out.assign(static_cast<size_t>(kv_dim), 0.0f);
    if (dtype == FP16) {
        if (raw_bytes < static_cast<uint32_t>(kv_dim) * 2u) return false;
        const uint16_t * p = reinterpret_cast<const uint16_t *>(raw);
        for (int i = 0; i < kv_dim; ++i) out[static_cast<size_t>(i)] = fp16_to_f32(p[i]);
        return true;
    }
    if (dtype == FP8_E4M3) {
        if (raw_bytes < static_cast<uint32_t>(kv_dim) || n_scales < 1) return false;
        const float sc = scales[0];
        for (int i = 0; i < kv_dim; ++i) out[static_cast<size_t>(i)] = fp8_e4m3_to_f32(raw[i]) * sc;
        return true;
    }
    if (dtype == K8V8) {
        const int ng = (kv_dim + 63) / 64;
        if (raw_bytes < static_cast<uint32_t>(kv_dim) || n_scales < static_cast<uint32_t>(ng)) return false;
        const int8_t * p = reinterpret_cast<const int8_t *>(raw);
        for (int g = 0; g < ng; ++g) {
            const int i0 = g * 64;
            const int i1 = std::min(kv_dim, i0 + 64);
            for (int i = i0; i < i1; ++i) out[static_cast<size_t>(i)] = static_cast<float>(p[i]) * scales[g];
        }
        return true;
    }
    return false; // K8V4 V is handled separately in eval when needed
}

} // namespace kvqcap
