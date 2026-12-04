// kvq_codec.h - CPU reference of the JetBrains-Hardware/llama.cpp K2V1 transform codec.
//
// Ported (not vendored) from the MIT-licensed reference design published on
// JetBrains-Hardware/llama.cpp branch erokhins/inkling:
//   src/llama-kvq-codec.{h,cpp}   - metric-weighted chunk fit
//   tests/kvq-ref.h               - CPU encode/decode reference
//   docs/development/kvq-algorithm.md
//
// MIT License - Copyright (c) 2026 JetBrains-Hardware (reference design)
//               Copyright (c) 2026 Strata contributors (this standalone port)
//
// The fit minimises the metric-weighted reconstruction error
//     min_xhat E[(x - xhat)^T M (x - xhat)]
// per chunk of rows: center -> whitening F = L U from M = L L^T and
// L^T Sigma L = U Lambda U^T -> reverse water-filling bit allocation ->
// Gaussian-optimal uniform mid-rise steps.  Attention can be scored in the
// code domain because the inverse transform is pushed onto the query:
//     q . x ~= sum_c code[c] * qt[c] + 0.5 * sum_c qt[c] + q . mu
// with qt[c] = step[c] * (F^-T q)[c].

#pragma once

#include <cstdint>
#include <vector>

namespace kvq {

struct Table {
    int  n       = 0;
    bool is_v    = false;
    bool v_gain  = false;   // per-token V gain split; Inkling-2 Mini uses false (RMSNorm-V)
    float gain_den = 0.0f;

    std::vector<float>   mu;     // [n]
    std::vector<float>   fwd;    // [n*n], y[c] = sum_i (x[i]-mu[i]) * fwd[i*n+c]
    std::vector<float>   inv;    // [n*n], x[i] = sum_c y[c] * inv[c*n+i] + mu[i]
    std::vector<float>   sigma;  // [n]
    std::vector<float>   step;   // [n], 0 when bits == 0
    std::vector<uint8_t> bits;   // [n]
};

// out[n*n] += sum_r x_r x_r^T, row r at x + r*stride.
void gram(const float * x, int64_t n_rows, int n, int64_t stride, double * out, int n_threads);

// Symmetric eigendecomposition, row-major in; eigenvectors as columns out;
// eigenvalues ascending.  EISPACK tred2/tql2 port.
bool eigh(int n, std::vector<double> & a, std::vector<double> & w);

// Integer bits per component, sum == round(avg_bits*n), each in [0,max_bits].
std::vector<uint8_t> alloc_bits(const std::vector<double> & var, float avg_bits, int max_bits = 8);

// Fit from moments: mu[n], cov[n*n] = sum (x-mu)(x-mu)^T over n_tok rows,
// metric[n*n] positive definite.  Fills all fields except bits/step.
bool fit_cov(Table & t, const float * mu, const double * cov, int64_t n_tok, int n,
             const double * metric, bool is_v, bool v_gain);

// Reverse water-filling bits + mid-rise step from sigma.
void fit_bits(Table & t, float avg_bits);

// Fit directly on rows x[n_tok*n].
bool fit_rows(Table & t, const float * x, int64_t n_tok, int n, const double * metric,
              float avg_bits, bool is_v, bool v_gain, int n_threads,
              std::vector<float> * transformed_out = nullptr);

// Encode rows.  codes[n_tok*n] in [-2^(b-1), 2^(b-1)-1]; gain[n_tok] only
// when is_v && v_gain (may be null otherwise).
void encode(const Table & t, const float * x, int64_t n_tok, int8_t * codes, float * gain, int n_threads);

// Reconstruct rows.
void decode(const Table & t, const int8_t * codes, const float * gain, int64_t n_tok, float * x, int n_threads);

// Bit-packed code storage, as in the reference K2V1 layout: each coordinate
// stores (code + 2^(b-1)) in b = bits[c] bits, LSB-first, skipping b == 0
// coordinates.  All rows have the same width, so packed has
// n_tok * packed_row_bytes(t) bytes.
size_t packed_row_bytes(const Table & t);
void pack_codes(const Table & t, const int8_t * codes, int64_t n_tok, uint8_t * packed);
void unpack_codes(const Table & t, const uint8_t * packed, int64_t n_tok, int8_t * codes);

// Query-side code-domain pre-transform.  qt/offset/qmu as in the header comment.
void code_query(const Table & t, const float * q, float * qt, float & offset, float & qmu);

// One code-domain dot product (attention logit without scale/bias).
float code_dot(const Table & t, const int8_t * code, const float * qt, float offset, float qmu);

// Add p * reconstructed-value-code[c] to acc[c] (the inverse transform is
// applied once per chunk/query afterwards, see decode_from_code_acc).
void code_accum_v(const Table & t, const int8_t * code, float p, double * acc);

// x = acc @ inv + sum_p * mu, where acc[c] is sum_i p_i * (code_i[c]+0.5)*step[c].
void decode_from_code_acc(const Table & t, const double * acc, double sum_p, float * x);

} // namespace kvq
