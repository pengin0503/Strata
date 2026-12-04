// kvq_codec.cpp - standalone CPU port of the reference K2V1 transform codec.
// MIT License - Copyright (c) 2026 JetBrains-Hardware (reference design)
//               Copyright (c) 2026 Strata contributors (this standalone port)
//
// The arithmetic follows src/llama-kvq-codec.cpp and tests/kvq-ref.h of
// JetBrains-Hardware/llama.cpp branch erokhins/inkling.  It is a port of the
// design, not a vendored copy; the comments and the parallel/AVX loops are
// reworked for this tool.

#include "kvq_codec.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>

namespace kvq {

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

void gram(const float * x, int64_t n_rows, int n, int64_t stride, double * out, int n_threads) {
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

bool eigh(int n, std::vector<double> & a, std::vector<double> & w) {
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

std::vector<uint8_t> alloc_bits(const std::vector<double> & var, float avg_bits, int max_bits) {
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

bool fit_cov(Table & t, const float * mu, const double * cov, int64_t n_tok, int n,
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

void fit_bits(Table & t, float avg_bits) {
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

bool fit_rows(Table & t, const float * x, int64_t n_tok, int n, const double * metric,
              float avg_bits, bool is_v, bool v_gain, int n_threads, std::vector<float> * transformed_out) {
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

void encode(const Table & t, const float * x, int64_t n_tok, int8_t * codes, float * gain, int n_threads) {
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

void decode(const Table & t, const int8_t * codes, const float * gain, int64_t n_tok, float * x, int n_threads) {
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

size_t packed_row_bytes(const Table & t) {
    size_t bits = 0;
    for (uint8_t b : t.bits) bits += b;
    return (bits + 7) / 8;
}

void pack_codes(const Table & t, const int8_t * codes, int64_t n_tok, uint8_t * packed) {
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

void unpack_codes(const Table & t, const uint8_t * packed, int64_t n_tok, int8_t * codes) {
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

void code_query(const Table & t, const float * q, float * qt, float & offset, float & qmu) {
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

float code_dot(const Table & t, const int8_t * code, const float * qt, float offset, float qmu) {
    (void) t;
    const int n = t.n;
    double s = 0.0;
    for (int c = 0; c < n; ++c) {
        s += static_cast<double>(code[c]) * qt[c];
    }
    return static_cast<float>(s) + offset + qmu;
}

void code_accum_v(const Table & t, const int8_t * code, float p, double * acc) {
    const int n = t.n;
    for (int c = 0; c < n; ++c) {
        if (t.bits[static_cast<size_t>(c)] == 0) {
            continue;
        }
        acc[c] += static_cast<double>(p) * (code[c] + 0.5f) * t.step[static_cast<size_t>(c)];
    }
}

void decode_from_code_acc(const Table & t, const double * acc, double sum_p, float * x) {
    const int n = t.n;
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int c = 0; c < n; ++c) {
            s += acc[c] * t.inv[static_cast<size_t>(c) * n + i];
        }
        x[i] = static_cast<float>(s) + static_cast<float>(sum_p) * t.mu[static_cast<size_t>(i)];
    }
}

} // namespace kvq
