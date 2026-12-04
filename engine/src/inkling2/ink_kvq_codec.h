// engine/src/inkling2/ink_kvq_codec.h - shared host reference codec for the kvq two-tier KV port
// MIT License - Copyright (c) 2026 JetBrains-Hardware (reference design)
//               Copyright (c) 2026 Strata contributors (this port)
//
// This is THE single host implementation of the K2V1 transform codec used both
// by the offline evaluation tool (tools/kvq-codec-eval, which includes this
// file) and by the engine's host-side reference fit (Stage 2).  It is a port of
// the design in JetBrains-Hardware/llama.cpp branch erokhins/inkling:
//   src/llama-kvq-codec.{h,cpp}   - metric-weighted chunk fit
//   tests/kvq-ref.h               - CPU encode/decode reference
//   docs/development/kvq-algorithm.md
// It is a port of the design, not a vendored copy.
//
// The fit minimises the metric-weighted reconstruction error
//     min_xhat E[(x - xhat)^T M (x - xhat)]
// per chunk of rows: center -> whitening F = L U from M = L L^T and
// L^T Sigma L = U Lambda U^T -> reverse water-filling bit allocation ->
// Gaussian-optimal uniform mid-rise steps.  Attention can be scored in the
// code domain because the inverse transform is pushed onto the query:
//     q . x ~= sum_c code[c] * qt[c] + 0.5 * sum_c qt[c] + q . mu
// with qt[c] = step[c] * (F^-T q)[c].
//
// Header-only on purpose: the engine host reference fit and the offline tool
// must be the same arithmetic (the PC A/B compares the GPU fit against it).
// No HIP/CUDA/engine dependency, so tools build it with the system compiler.
//
// Divergences from the Stage 0 tool arithmetic are impossible by construction
// (the tool compiles this file); divergences of the GPU fit from this reference
// are enumerated in docs/research/kvq-stage2-results.md.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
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


#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>



// MSE-optimal uniform mid-rise step in units of sigma for a Gaussian
// (Max 1960), indexed by bits.
static const float kGaussStep[9] = { 0.0f, 1.596f, 0.9957f, 0.5860f, 0.3352f, 0.1881f, 0.1041f, 0.0569f, 0.0308f };

template <typename F>
static void parallel_for(int64_t n, int n_threads, const F & f) {
    const int64_t nth = std::max<int64_t>(1, std::min<int64_t>(n_threads, n));
    if (nth == 1) {
        f(0, 0, n);
        return;
    }
    const int64_t chunk = (n + nth - 1) / nth;
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nth));
    for (int64_t ith = 0; ith < nth; ++ith) {
        const int64_t i0 = ith * chunk;
        const int64_t i1 = std::min(n, i0 + chunk);
        if (i0 >= i1) {
            break;
        }
        workers.emplace_back([&f, ith, i0, i1]() { f(static_cast<int>(ith), i0, i1); });
    }
    for (auto & w : workers) {
        w.join();
    }
}

// Lower-triangle Gram block in float, accumulated in double by the caller.
static void gram_block(const float * x, int64_t r0, int64_t r1, int n, int64_t stride, float * part) {
    std::fill(part, part + static_cast<size_t>(n) * n, 0.0f);
    for (int64_t r = r0; r < r1; ++r) {
        const float * xr = x + r * stride;
        for (int i = 0; i < n; ++i) {
            const float v = xr[i];
            if (v == 0.0f) {
                continue;
            }
            float * pi = part + static_cast<size_t>(i) * n;
            for (int j = i; j < n; ++j) {
                pi[j] += v * xr[j];
            }
        }
    }
}

inline void gram(const float * x, int64_t n_rows, int n, int64_t stride, double * out, int n_threads) {
    const int64_t blk = 256;
    const int64_t n_blk = (n_rows + blk - 1) / blk;
    const size_t nn = static_cast<size_t>(n) * n;

    std::vector<std::vector<double>> acc(static_cast<size_t>(std::max<int64_t>(1, std::min<int64_t>(n_threads, n_blk))));
    parallel_for(n_blk, n_threads, [&](int ith, int64_t b0, int64_t b1) {
        std::vector<double> & ad = acc[static_cast<size_t>(ith)];
        ad.assign(nn, 0.0);
        std::vector<float> part(nn);
        for (int64_t b = b0; b < b1; ++b) {
            gram_block(x, b * blk, std::min(n_rows, (b + 1) * blk), n, stride, part.data());
            for (int i = 0; i < n; ++i) {
                for (int j = i; j < n; ++j) {
                    ad[static_cast<size_t>(i) * n + j] += part[static_cast<size_t>(i) * n + j];
                }
            }
        }
    });

    for (const auto & ad : acc) {
        if (ad.empty()) {
            continue;
        }
        for (int i = 0; i < n; ++i) {
            for (int j = i; j < n; ++j) {
                const double v = ad[static_cast<size_t>(i) * n + j];
                out[static_cast<size_t>(i) * n + j] += v;
                if (j != i) {
                    out[static_cast<size_t>(j) * n + i] += v;
                }
            }
        }
    }
}

inline bool eigh(int n, std::vector<double> & a, std::vector<double> & w) {
    if (n <= 0 || a.size() != static_cast<size_t>(n) * n) {
        return false;
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < i; ++j) {
            a[static_cast<size_t>(j) * n + i] = a[static_cast<size_t>(i) * n + j];
        }
    }
    auto V = [&](int i, int j) -> double & { return a[static_cast<size_t>(j) * n + i]; };

    std::vector<double> & d = w;
    std::vector<double> e(n, 0.0);
    d.assign(n, 0.0);

    for (int j = 0; j < n; ++j) {
        d[j] = V(n - 1, j);
    }

    for (int i = n - 1; i > 0; --i) {
        double scale = 0.0;
        double h = 0.0;
        for (int k = 0; k < i; ++k) {
            scale += std::fabs(d[k]);
        }
        if (scale == 0.0) {
            e[i] = d[i - 1];
            for (int j = 0; j < i; ++j) {
                d[j] = V(i - 1, j);
                V(i, j) = 0.0;
                V(j, i) = 0.0;
            }
        } else {
            for (int k = 0; k < i; ++k) {
                d[k] /= scale;
                h += d[k] * d[k];
            }
            double f = d[i - 1];
            double g = std::sqrt(h);
            if (f > 0) {
                g = -g;
            }
            e[i] = scale * g;
            h = h - f * g;
            d[i - 1] = f - g;
            for (int j = 0; j < i; ++j) {
                e[j] = 0.0;
            }
            for (int j = 0; j < i; ++j) {
                f = d[j];
                V(j, i) = f;
                g = e[j] + V(j, j) * f;
                for (int k = j + 1; k <= i - 1; ++k) {
                    g += V(k, j) * d[k];
                    e[k] += V(k, j) * f;
                }
                e[j] = g;
            }
            f = 0.0;
            for (int j = 0; j < i; ++j) {
                e[j] /= h;
                f += e[j] * d[j];
            }
            const double hh = f / (h + h);
            for (int j = 0; j < i; ++j) {
                e[j] -= hh * d[j];
            }
            for (int j = 0; j < i; ++j) {
                f = d[j];
                g = e[j];
                for (int k = j; k <= i - 1; ++k) {
                    V(k, j) -= (f * e[k] + g * d[k]);
                }
                d[j] = V(i - 1, j);
                V(i, j) = 0.0;
            }
        }
        d[i] = h;
    }

    for (int i = 0; i < n - 1; ++i) {
        V(n - 1, i) = V(i, i);
        V(i, i) = 1.0;
        const double h = d[i + 1];
        if (h != 0.0) {
            for (int k = 0; k <= i; ++k) {
                d[k] = V(k, i + 1) / h;
            }
            for (int j = 0; j <= i; ++j) {
                double g = 0.0;
                for (int k = 0; k <= i; ++k) {
                    g += V(k, i + 1) * V(k, j);
                }
                for (int k = 0; k <= i; ++k) {
                    V(k, j) -= g * d[k];
                }
            }
        }
        for (int k = 0; k <= i; ++k) {
            V(k, i + 1) = 0.0;
        }
    }
    for (int j = 0; j < n; ++j) {
        d[j] = V(n - 1, j);
        V(n - 1, j) = 0.0;
    }
    V(n - 1, n - 1) = 1.0;
    e[0] = 0.0;

    auto T = [&](int i, int j) -> double & { return a[static_cast<size_t>(j) * n + i]; };

    for (int i = 1; i < n; ++i) {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    double f = 0.0;
    double tst1 = 0.0;
    const double eps = std::numeric_limits<double>::epsilon();
    for (int l = 0; l < n; ++l) {
        tst1 = std::max(tst1, std::fabs(d[l]) + std::fabs(e[l]));
        int m = l;
        while (m < n - 1 && std::fabs(e[m]) > eps * tst1) {
            ++m;
        }
        if (m > l) {
            int iter = 0;
            do {
                if (++iter > 100) {
                    return false;
                }
                double g = d[l];
                double p = (d[l + 1] - g) / (2.0 * e[l]);
                double r = std::hypot(p, 1.0);
                if (p < 0) {
                    r = -r;
                }
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                const double dl1 = d[l + 1];
                double h = g - d[l];
                for (int i = l + 2; i < n; ++i) {
                    d[i] -= h;
                }
                f += h;

                p = d[m];
                double c = 1.0;
                double c2 = c;
                double c3 = c;
                const double el1 = e[l + 1];
                double s = 0.0;
                double s2 = 0.0;
                for (int i = m - 1; i >= l; --i) {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = std::hypot(p, e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    double * vi = &T(0, i);
                    double * vi1 = &T(0, i + 1);
                    for (int k = 0; k < n; ++k) {
                        h = vi1[k];
                        vi1[k] = s * vi[k] + c * h;
                        vi[k] = c * vi[k] - s * h;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
            } while (std::fabs(e[l]) > eps * tst1);
        }
        d[l] = d[l] + f;
        e[l] = 0.0;
    }

    for (int i = 0; i < n - 1; ++i) {
        int k = i;
        double p = d[i];
        for (int j = i + 1; j < n; ++j) {
            if (d[j] < p) {
                k = j;
                p = d[j];
            }
        }
        if (k != i) {
            d[k] = d[i];
            d[i] = p;
            for (int j = 0; j < n; ++j) {
                std::swap(T(j, i), T(j, k));
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            std::swap(a[static_cast<size_t>(i) * n + j], a[static_cast<size_t>(j) * n + i]);
        }
    }
    return true;
}

inline std::vector<uint8_t> alloc_bits(const std::vector<double> & var, float avg_bits, int max_bits = 8) {
    const int n = static_cast<int>(var.size());
    std::vector<uint8_t> res(static_cast<size_t>(n), 0);
    if (n == 0) {
        return res;
    }
    const int64_t target = std::clamp<int64_t>(
        static_cast<int64_t>(std::nearbyint(static_cast<double>(avg_bits) * n)), 0,
        static_cast<int64_t>(n) * max_bits);

    std::vector<double> ideal(static_cast<size_t>(n));
    for (int c = 0; c < n; ++c) {
        ideal[static_cast<size_t>(c)] = 0.5 * std::log2(std::max(var[static_cast<size_t>(c)], 1e-30));
    }

    double lo = *std::min_element(ideal.begin(), ideal.end()) - 20.0;
    double hi = *std::max_element(ideal.begin(), ideal.end()) + 20.0;
    double th = 0.0;
    for (int it = 0; it < 60; ++it) {
        th = (lo + hi) / 2.0;
        double sum = 0.0;
        for (int c = 0; c < n; ++c) {
            sum += std::clamp(ideal[static_cast<size_t>(c)] - th, 0.0, static_cast<double>(max_bits));
        }
        if (sum > target) {
            lo = th;
        } else {
            hi = th;
        }
    }

    std::vector<int> b(static_cast<size_t>(n));
    int64_t sum = 0;
    for (int c = 0; c < n; ++c) {
        ideal[static_cast<size_t>(c)] -= th;
        b[static_cast<size_t>(c)] = static_cast<int>(
            std::clamp(std::nearbyint(ideal[static_cast<size_t>(c)]), 0.0, static_cast<double>(max_bits)));
        sum += b[static_cast<size_t>(c)];
    }

    while (sum != target) {
        int best = -1;
        for (int c = 0; c < n; ++c) {
            const double d = b[static_cast<size_t>(c)] - ideal[static_cast<size_t>(c)];
            if (sum > target) {
                if (b[static_cast<size_t>(c)] > 0 &&
                    (best < 0 || d > b[static_cast<size_t>(best)] - ideal[static_cast<size_t>(best)])) {
                    best = c;
                }
            } else {
                if (b[static_cast<size_t>(c)] < max_bits &&
                    (best < 0 || d < b[static_cast<size_t>(best)] - ideal[static_cast<size_t>(best)])) {
                    best = c;
                }
            }
        }
        if (best < 0) {
            break;
        }
        if (sum > target) {
            --b[static_cast<size_t>(best)];
            --sum;
        } else {
            ++b[static_cast<size_t>(best)];
            ++sum;
        }
    }

    for (int c = 0; c < n; ++c) {
        res[static_cast<size_t>(c)] = static_cast<uint8_t>(b[static_cast<size_t>(c)]);
    }
    return res;
}

static bool cholesky(int n, std::vector<double> & a) {
    for (int j = 0; j < n; ++j) {
        double s = a[static_cast<size_t>(j) * n + j];
        for (int k = 0; k < j; ++k) {
            s -= a[static_cast<size_t>(j) * n + k] * a[static_cast<size_t>(j) * n + k];
        }
        if (!(s > 0.0)) {
            return false;
        }
        const double ljj = std::sqrt(s);
        a[static_cast<size_t>(j) * n + j] = ljj;
        for (int i = j + 1; i < n; ++i) {
            double v = a[static_cast<size_t>(i) * n + j];
            for (int k = 0; k < j; ++k) {
                v -= a[static_cast<size_t>(i) * n + k] * a[static_cast<size_t>(j) * n + k];
            }
            a[static_cast<size_t>(i) * n + j] = v / ljj;
        }
        for (int i = 0; i < j; ++i) {
            a[static_cast<size_t>(i) * n + j] = 0.0;
        }
    }
    return true;
}

static std::vector<double> lower_inverse(int n, const std::vector<double> & l) {
    std::vector<double> r(static_cast<size_t>(n) * n, 0.0);
    for (int j = 0; j < n; ++j) {
        r[static_cast<size_t>(j) * n + j] = 1.0 / l[static_cast<size_t>(j) * n + j];
        for (int i = j + 1; i < n; ++i) {
            double s = 0.0;
            for (int k = j; k < i; ++k) {
                s += l[static_cast<size_t>(i) * n + k] * r[static_cast<size_t>(k) * n + j];
            }
            r[static_cast<size_t>(i) * n + j] = -s / l[static_cast<size_t>(i) * n + i];
        }
    }
    return r;
}

inline bool fit_cov(Table & t, const float * mu, const double * cov, int64_t n_tok, int n,
             const double * metric, bool is_v, bool v_gain) {
    if (n_tok < 1 || n < 1) {
        return false;
    }
    const size_t nn = static_cast<size_t>(n) * n;

    double tr = 0.0;
    for (int i = 0; i < n; ++i) {
        tr += metric[static_cast<size_t>(i) * n + i];
    }
    std::vector<double> l;
    bool chol = false;
    for (const double ridge : { 1e-6, 1e-4, 1e-2 }) {
        l.assign(metric, metric + nn);
        for (int i = 0; i < n; ++i) {
            l[static_cast<size_t>(i) * n + i] += ridge * tr / n;
        }
        chol = cholesky(n, l);
        if (chol) {
            break;
        }
    }
    if (!chol) {
        return false;
    }

    t.n = n;
    t.is_v = is_v;
    t.v_gain = is_v && v_gain;
    t.mu.assign(mu, mu + n);

    // S = L^T cov L / n_tok
    std::vector<double> tmp(nn, 0.0);
    std::vector<double> s(nn, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            const double v = cov[static_cast<size_t>(i) * n + k] / n_tok;
            for (int j = 0; j <= k; ++j) {
                tmp[static_cast<size_t>(i) * n + j] += v * l[static_cast<size_t>(k) * n + j];
            }
        }
    }
    for (int k = 0; k < n; ++k) {
        for (int i = 0; i <= k; ++i) {
            const double v = l[static_cast<size_t>(k) * n + i];
            for (int j = 0; j < n; ++j) {
                s[static_cast<size_t>(i) * n + j] += v * tmp[static_cast<size_t>(k) * n + j];
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < i; ++j) {
            const double v = 0.5 * (s[static_cast<size_t>(i) * n + j] + s[static_cast<size_t>(j) * n + i]);
            s[static_cast<size_t>(i) * n + j] = v;
            s[static_cast<size_t>(j) * n + i] = v;
        }
    }

    std::vector<double> lam;
    if (!eigh(n, s, lam)) {
        return false;
    }
    const std::vector<double> & u = s;
    const std::vector<double> linv = lower_inverse(n, l);

    t.fwd.assign(nn, 0.0f);
    t.inv.assign(nn, 0.0f);
    {
        std::vector<double> acc(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int k = 0; k <= i; ++k) {
                const double v = l[static_cast<size_t>(i) * n + k];
                const double * uk = u.data() + static_cast<size_t>(k) * n;
                double * pa = acc.data();
                for (int c = 0; c < n; ++c) {
                    pa[c] += v * uk[c];
                }
            }
            for (int c = 0; c < n; ++c) {
                t.fwd[static_cast<size_t>(i) * n + c] = static_cast<float>(acc[static_cast<size_t>(c)]);
            }
        }
        for (int c = 0; c < n; ++c) {
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int k = 0; k < n; ++k) {
                const double v = u[static_cast<size_t>(k) * n + c];
                const double * lk = linv.data() + static_cast<size_t>(k) * n;
                double * pa = acc.data();
                for (int j = 0; j <= k; ++j) {
                    pa[j] += v * lk[j];
                }
            }
            for (int j = 0; j < n; ++j) {
                t.inv[static_cast<size_t>(c) * n + j] = static_cast<float>(acc[static_cast<size_t>(j)]);
            }
        }
    }

    t.sigma.resize(static_cast<size_t>(n));
    for (int c = 0; c < n; ++c) {
        t.sigma[static_cast<size_t>(c)] = static_cast<float>(std::sqrt(std::max(lam[static_cast<size_t>(c)], 1e-30)));
    }

    t.gain_den = 0.0f;
    if (t.v_gain) {
        double den = 0.0;
        for (int c = 0; c < n; ++c) {
            den += static_cast<double>(t.sigma[static_cast<size_t>(c)]) * t.sigma[static_cast<size_t>(c)];
        }
        t.gain_den = static_cast<float>(den);
    }
    return true;
}

inline void fit_bits(Table & t, float avg_bits) {
    const int n = t.n;
    std::vector<double> var(static_cast<size_t>(n));
    for (int c = 0; c < n; ++c) {
        var[static_cast<size_t>(c)] = static_cast<double>(t.sigma[static_cast<size_t>(c)]) * t.sigma[static_cast<size_t>(c)];
    }
    t.bits = alloc_bits(var, avg_bits);
    t.step.resize(static_cast<size_t>(n));
    for (int c = 0; c < n; ++c) {
        t.step[static_cast<size_t>(c)] = kGaussStep[t.bits[static_cast<size_t>(c)]] * t.sigma[static_cast<size_t>(c)];
    }
}

static void matmul_rows(const float * a, int64_t r0, int64_t r1, int k, const float * b, int m, float * c) {
    for (int64_t r = r0; r < r1; ++r) {
        const float * ar = a + r * k;
        float * cr = c + r * m;
        std::fill(cr, cr + m, 0.0f);
        for (int i = 0; i < k; ++i) {
            const float v = ar[i];
            if (v == 0.0f) {
                continue;
            }
            const float * bi = b + static_cast<int64_t>(i) * m;
            for (int j = 0; j < m; ++j) {
                cr[j] += v * bi[j];
            }
        }
    }
}

static void matmul(const float * a, int64_t n_rows, int k, const float * b, int m, float * c, int n_threads) {
    parallel_for(n_rows, n_threads, [&](int, int64_t r0, int64_t r1) { matmul_rows(a, r0, r1, k, b, m, c); });
}

inline bool fit_rows(Table & t, const float * x, int64_t n_tok, int n, const double * metric,
                     float avg_bits, bool is_v, bool v_gain, int n_threads,
                     std::vector<float> * transformed_out = nullptr) {
    if (n_tok < 1 || n < 1) {
        return false;
    }
    const size_t nn = static_cast<size_t>(n) * n;

    std::vector<float> mu(static_cast<size_t>(n));
    {
        std::vector<double> s(static_cast<size_t>(n), 0.0);
        for (int64_t r = 0; r < n_tok; ++r) {
            for (int i = 0; i < n; ++i) {
                s[static_cast<size_t>(i)] += x[r * n + i];
            }
        }
        for (int i = 0; i < n; ++i) {
            mu[static_cast<size_t>(i)] = static_cast<float>(s[static_cast<size_t>(i)] / n_tok);
        }
    }

    std::vector<float> xc(static_cast<size_t>(n_tok) * n);
    parallel_for(n_tok, n_threads, [&](int, int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            for (int i = 0; i < n; ++i) {
                xc[r * n + i] = x[r * n + i] - mu[static_cast<size_t>(i)];
            }
        }
    });

    std::vector<double> cov(nn, 0.0);
    gram(xc.data(), n_tok, n, n, cov.data(), n_threads);

    if (!fit_cov(t, mu.data(), cov.data(), n_tok, n, metric, is_v, v_gain)) {
        return false;
    }

    if (t.v_gain) {
        std::vector<float> y_tmp;
        std::vector<float> & y = transformed_out ? *transformed_out : y_tmp;
        y.resize(static_cast<size_t>(n_tok) * n);
        matmul(xc.data(), n_tok, n, t.fwd.data(), n, y.data(), n_threads);

        std::vector<std::vector<double>> acc(
            static_cast<size_t>(std::max<int64_t>(1, std::min<int64_t>(n_threads, n_tok))));
        parallel_for(n_tok, n_threads, [&](int ith, int64_t r0, int64_t r1) {
            std::vector<double> & a = acc[static_cast<size_t>(ith)];
            a.assign(static_cast<size_t>(n), 0.0);
            for (int64_t r = r0; r < r1; ++r) {
                const float * yr = y.data() + r * n;
                double ss = 0.0;
                for (int c = 0; c < n; ++c) {
                    ss += static_cast<double>(yr[c]) * yr[c];
                }
                const float g = static_cast<float>(std::sqrt(ss / t.gain_den)) + 1e-8f;
                for (int c = 0; c < n; ++c) {
                    const float v = yr[c] / g;
                    a[static_cast<size_t>(c)] += static_cast<double>(v) * v;
                }
            }
        });
        std::vector<double> sq(static_cast<size_t>(n), 0.0);
        for (const auto & a : acc) {
            for (int c = 0; c < n; ++c) {
                sq[static_cast<size_t>(c)] += a[static_cast<size_t>(c)];
            }
        }
        for (int c = 0; c < n; ++c) {
            t.sigma[static_cast<size_t>(c)] = static_cast<float>(std::sqrt(sq[static_cast<size_t>(c)] / n_tok));
        }
    }

    fit_bits(t, avg_bits);
    return true;
}

static void code_row(const Table & t, float * y, int8_t * cr, float * gain) {
    const int n = t.n;
    if (t.v_gain) {
        double ss = 0.0;
        for (int c = 0; c < n; ++c) {
            ss += static_cast<double>(y[c]) * y[c];
        }
        const float g = static_cast<float>(std::sqrt(ss / t.gain_den)) + 1e-8f;
        for (int c = 0; c < n; ++c) {
            y[c] /= g;
        }
        *gain = g;
    } else if (gain) {
        *gain = 1.0f;
    }
    for (int c = 0; c < n; ++c) {
        const int b = t.bits[static_cast<size_t>(c)];
        if (b == 0) {
            cr[c] = 0;
            continue;
        }
        const float half = static_cast<float>(1 << (b - 1));
        const float q = std::floor(y[c] / t.step[static_cast<size_t>(c)]);
        cr[c] = static_cast<int8_t>(std::clamp(q, -half, half - 1.0f));
    }
}

inline void encode(const Table & t, const float * x, int64_t n_tok, int8_t * codes, float * gain, int n_threads) {
    const int n = t.n;
    parallel_for(n_tok, n_threads, [&](int, int64_t r0, int64_t r1) {
        const int64_t blk = 64;
        std::vector<float> xc(static_cast<size_t>(blk) * n);
        std::vector<float> y(static_cast<size_t>(blk) * n);
        for (int64_t b0 = r0; b0 < r1; b0 += blk) {
            const int64_t nb = std::min(blk, r1 - b0);
            for (int64_t r = 0; r < nb; ++r) {
                for (int i = 0; i < n; ++i) {
                    xc[static_cast<size_t>(r) * n + i] = x[(b0 + r) * n + i] - t.mu[static_cast<size_t>(i)];
                }
            }
            matmul_rows(xc.data(), 0, nb, n, t.fwd.data(), n, y.data());
            for (int64_t r = 0; r < nb; ++r) {
                code_row(t, y.data() + r * n, codes + (b0 + r) * n,
                         gain ? gain + b0 + r : nullptr);
            }
        }
    });
}

inline void decode(const Table & t, const int8_t * codes, const float * gain, int64_t n_tok, float * x, int n_threads) {
    const int n = t.n;
    parallel_for(n_tok, n_threads, [&](int, int64_t r0, int64_t r1) {
        std::vector<float> yq(static_cast<size_t>(n));
        for (int64_t r = r0; r < r1; ++r) {
            const int8_t * cr = codes + r * n;
            const float g = t.v_gain ? gain[r] : 1.0f;
            for (int c = 0; c < n; ++c) {
                yq[static_cast<size_t>(c)] = t.bits[static_cast<size_t>(c)]
                    ? (cr[c] + 0.5f) * t.step[static_cast<size_t>(c)] * g
                    : 0.0f;
            }
            float * xr = x + r * n;
            matmul(yq.data(), 1, n, t.inv.data(), n, xr, 1);
            for (int i = 0; i < n; ++i) {
                xr[i] += t.mu[static_cast<size_t>(i)];
            }
        }
    });
}

inline size_t packed_row_bytes(const Table & t) {
    size_t bits = 0;
    for (uint8_t b : t.bits) bits += b;
    return (bits + 7) / 8;
}

inline void pack_codes(const Table & t, const int8_t * codes, int64_t n_tok, uint8_t * packed) {
    const int n = t.n;
    const size_t row_bytes = packed_row_bytes(t);
    std::memset(packed, 0, static_cast<size_t>(n_tok) * row_bytes);
    for (int64_t r = 0; r < n_tok; ++r) {
        uint8_t * out = packed + static_cast<size_t>(r) * row_bytes;
        size_t bit = 0;
        for (int c = 0; c < n; ++c) {
            const int b = t.bits[static_cast<size_t>(c)];
            if (b == 0) continue;
            const int half = 1 << (b - 1);
            const int v = static_cast<int>(codes[r * n + c]) + half;
            for (int k = 0; k < b; ++k) {
                if (v & (1 << k)) out[bit >> 3] |= static_cast<uint8_t>(1u << (bit & 7));
                ++bit;
            }
        }
    }
}

inline void unpack_codes(const Table & t, const uint8_t * packed, int64_t n_tok, int8_t * codes) {
    const int n = t.n;
    const size_t row_bytes = packed_row_bytes(t);
    for (int64_t r = 0; r < n_tok; ++r) {
        const uint8_t * in = packed + static_cast<size_t>(r) * row_bytes;
        size_t bit = 0;
        for (int c = 0; c < n; ++c) {
            const int b = t.bits[static_cast<size_t>(c)];
            if (b == 0) {
                codes[r * n + c] = 0;
                continue;
            }
            int v = 0;
            for (int k = 0; k < b; ++k) {
                if (in[bit >> 3] & static_cast<uint8_t>(1u << (bit & 7))) v |= 1 << k;
                ++bit;
            }
            codes[r * n + c] = static_cast<int8_t>(v - (1 << (b - 1)));
        }
    }
}

inline void code_query(const Table & t, const float * q, float * qt, float & offset, float & qmu) {
    const int n = t.n;
    offset = 0.0f;
    for (int c = 0; c < n; ++c) {
        if (t.bits[static_cast<size_t>(c)] == 0) {
            qt[c] = 0.0f;
            continue;
        }
        const float * invc = t.inv.data() + static_cast<size_t>(c) * n;
        double s = 0.0;
        for (int i = 0; i < n; ++i) {
            s += static_cast<double>(invc[i]) * q[i];
        }
        qt[c] = static_cast<float>(s) * t.step[static_cast<size_t>(c)];
        offset += 0.5f * qt[c];
    }
    double sm = 0.0;
    for (int i = 0; i < n; ++i) {
        sm += static_cast<double>(q[i]) * t.mu[static_cast<size_t>(i)];
    }
    qmu = static_cast<float>(sm);
}

inline float code_dot(const Table & t, const int8_t * code, const float * qt, float offset, float qmu) {
    (void) t;
    const int n = t.n;
    double s = 0.0;
    for (int c = 0; c < n; ++c) {
        s += static_cast<double>(code[c]) * qt[c];
    }
    return static_cast<float>(s) + offset + qmu;
}

inline void code_accum_v(const Table & t, const int8_t * code, float p, double * acc) {
    const int n = t.n;
    for (int c = 0; c < n; ++c) {
        if (t.bits[static_cast<size_t>(c)] == 0) {
            continue;
        }
        acc[c] += static_cast<double>(p) * (code[c] + 0.5f) * t.step[static_cast<size_t>(c)];
    }
}

inline void decode_from_code_acc(const Table & t, const double * acc, double sum_p, float * x) {
    const int n = t.n;
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int c = 0; c < n; ++c) {
            s += acc[c] * t.inv[static_cast<size_t>(c) * n + i];
        }
        x[i] = static_cast<float>(s) + static_cast<float>(sum_p) * t.mu[static_cast<size_t>(i)];
    }
}

// ---------------------------------------------------------------------------
// Stage 2 host-side table layout, shared by the host reference and the device
// upload path.  One table (one visit, one kv head, one 8,192-row chunk) is:
//
//   fwd     [n][n]   f16   row c = code dim, column i = input dim,
//                          fwd[c][i] = F[i][c]  (transposed for the device
//                          encode: y[c] = dot(fwd[c], x - mu))
//   mt      [n][n]   f16   row i = output dim, column c = code dim, mti[i][c] =
//                          step[c] * F^-1[c][i]  (step folded in: the K query
//                          pre-transform and the V inverse are one matvec each)
//   step    [n]      f16   code dequant step
//   mu      [n]      f16   chunk mean
//   bits    [n]      u8    bit width per code dim (0 = constant dim; the
//                          water-filling allocation is NOT uniform, only its
//                          total is fixed at 2*n / 1*n bits)
//   offsets [n]      u16   prefix bit offset of each code dim inside the
//                          packed row (LSB-first)
//
// fwd is needed once, at fit/pack time, to encode the chunk's rows on the
// device; it is kept resident because Stage 2 re-packs a chunk only when it is
// (re)fit after a truncation.  The f16 choice matches the reference's f16
// tensor-core coarse kernel; the host mirror keeps the f32 Table.  Table bytes
// per (visit, kv head, chunk) = 2*128*128*2 + 128*2 + 128*2 + 128 + 128*2 =
// 66,432 B.
// ---------------------------------------------------------------------------
constexpr int kHeadDim = 128;
constexpr int kTableDim = kHeadDim;
constexpr int kTableMtElems = kTableDim * kTableDim;   // f16
constexpr int kTableStepElems = kTableDim;             // f16
constexpr int kTableMuElems = kTableDim;               // f16
constexpr int kTableBitsElems = kTableDim;             // u8
constexpr size_t kTableBytes = (2u * static_cast<size_t>(kTableMtElems) + kTableStepElems + kTableMuElems) *
                                   sizeof(uint16_t) + kTableBitsElems + kTableBitsElems * sizeof(uint16_t);

// Correctly rounded binary32 -> binary16 bits (round to nearest even).
inline uint16_t f32_to_f16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t bexp = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x7FFFFFu;
    if (bexp == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
    }
    int32_t e = static_cast<int32_t>(bexp) - 127 + 15;
    uint32_t m = mant >> 13;
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        m |= 0x400000u;
        const int shift = 14 - e;
        uint32_t r = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (r & 1u))) ++r;
        return static_cast<uint16_t>(sign | r);
    }
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t h = sign | (static_cast<uint32_t>(e) << 10) | m;
    const uint32_t rem = u & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(h);
}

inline float f16_to_f32(uint16_t hv) {
    const uint32_t hs = (hv >> 15) & 1u;
    const uint32_t he = (hv >> 10) & 0x1Fu;
    const uint32_t hm = hv & 0x3FFu;
    float r;
    if (he == 0) {
        r = static_cast<float>(hm) * (1.0f / 16777216.0f);
    } else if (he == 31) {
        r = (hm != 0) ? 0.0f : 1.0f / 0.0f;
    } else {
        r = (1.0f + static_cast<float>(hm) * (1.0f / 1024.0f)) * std::ldexp(1.0f, static_cast<int>(he) - 15);
    }
    return hs ? -r : r;
}

struct DeviceTable {
    std::vector<uint16_t> fwd;   // [n*n], row c = code dim, column i = input dim
    std::vector<uint16_t> mt;    // [n*n], row i = output dim, column c = code dim
    std::vector<uint16_t> step;    // [n]
    std::vector<uint16_t> mu;      // [n]
    std::vector<uint8_t> bits;     // [n]
    std::vector<uint16_t> offsets; // [n], prefix bit offsets (LSB-first packed row)
};

// Fill the f16 device table from a fitted f32 Table: mt[i][c] = step[c]*inv[c][i].
inline bool make_device_table(const Table& t, DeviceTable& out) {
    if (t.n != kTableDim || t.inv.size() != static_cast<size_t>(t.n) * t.n ||
        t.step.size() != static_cast<size_t>(t.n) || t.mu.size() != static_cast<size_t>(t.n) ||
        t.bits.size() != static_cast<size_t>(t.n)) {
        return false;
    }
    const int n = t.n;
    out.fwd.assign(static_cast<size_t>(n) * n, 0);
    out.mt.assign(static_cast<size_t>(n) * n, 0);
    out.step.assign(static_cast<size_t>(n), 0);
    out.mu.assign(static_cast<size_t>(n), 0);
    out.bits.assign(static_cast<size_t>(n), 0);
    out.offsets.assign(static_cast<size_t>(n), 0);
    for (int i = 0; i < n; ++i) {
        for (int c = 0; c < n; ++c) {
            out.fwd[static_cast<size_t>(c) * n + i] = f32_to_f16(t.fwd[static_cast<size_t>(i) * n + c]);
            out.mt[static_cast<size_t>(i) * n + c] = f32_to_f16(t.step[c] * t.inv[static_cast<size_t>(c) * n + i]);
        }
    }
    int bit = 0;
    for (int c = 0; c < n; ++c) {
        out.step[c] = f32_to_f16(t.step[c]);
        out.mu[c] = f32_to_f16(t.mu[c]);
        out.bits[c] = t.bits[c];
        out.offsets[c] = static_cast<uint16_t>(bit);
        bit += t.bits[c];
    }
    return true;
}

// Serialise a DeviceTable into the 66,176-byte device layout (fwd | mt | step |
// mu | bits), which the HIP kernel header mirrors with static_asserts.
inline void serialize_device_table(const DeviceTable& t, std::vector<uint8_t>& out) {
    out.assign(kTableBytes, 0);
    size_t off = 0;
    for (size_t i = 0; i < t.fwd.size(); ++i) {
        std::memcpy(out.data() + off + i * 2, &t.fwd[i], 2);
    }
    off += t.fwd.size() * 2;
    for (size_t i = 0; i < t.mt.size(); ++i) {
        std::memcpy(out.data() + off + i * 2, &t.mt[i], 2);
    }
    off += t.mt.size() * 2;
    for (size_t i = 0; i < t.step.size(); ++i) {
        std::memcpy(out.data() + off + i * 2, &t.step[i], 2);
    }
    off += t.step.size() * 2;
    for (size_t i = 0; i < t.mu.size(); ++i) {
        std::memcpy(out.data() + off + i * 2, &t.mu[i], 2);
    }
    off += t.mu.size() * 2;
    for (size_t i = 0; i < t.bits.size(); ++i) out[off + i] = t.bits[i];
    off += t.bits.size();
    for (size_t i = 0; i < t.offsets.size(); ++i) {
        std::memcpy(out.data() + off + i * 2, &t.offsets[i], 2);
    }
}

// Query-side pre-transform through the f16 device table (host mirror of the
// device prep kernel): qt[c], offset = 0.5*sum_c qt[c], qmu = q . mu.
inline void code_query_f16(const DeviceTable& t, const float* q, float* qt, float& offset, float& qmu) {
    offset = 0.0f;
    for (int c = 0; c < kTableDim; ++c) {
        double s = 0.0;
        for (int i = 0; i < kTableDim; ++i) {
            s += static_cast<double>(f16_to_f32(t.mt[static_cast<size_t>(i) * kTableDim + c])) * q[i];
        }
        qt[c] = static_cast<float>(s);
        offset += 0.5f * qt[c];
    }
    double sm = 0.0;
    for (int i = 0; i < kTableDim; ++i) sm += static_cast<double>(f16_to_f32(t.mu[i])) * q[i];
    qmu = static_cast<float>(sm);
}

// Host reference two-tier per-chunk V output:
//   out[i] = sum_c acc[c]*mti[i][c] + sum_p * mu[i],
// where acc is in CODE units (acc[c] = sum p*(code[c]+0.5)); step[c] is folded
// into mti, so the dequant and the inverse transform are one matvec.  This is
// the Stage 2 f16 table contract; the f32 `code_accum_v` + `decode_from_code_acc`
// pair instead keeps step separate (the offline tool path).
inline void decode_from_code_acc_f16(const DeviceTable& t, const double* acc, double sum_p, float* x) {
    for (int i = 0; i < kTableDim; ++i) {
        double s = 0.0;
        for (int c = 0; c < kTableDim; ++c) {
            s += acc[c] * static_cast<double>(f16_to_f32(t.mt[static_cast<size_t>(i) * kTableDim + c]));
        }
        x[i] = static_cast<float>(s) + static_cast<float>(sum_p) * f16_to_f32(t.mu[i]);
    }
}

}  // namespace kvq
