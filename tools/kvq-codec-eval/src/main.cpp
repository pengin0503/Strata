// main.cpp - Stage 0 offline kvq codec evaluation tool.
//
// Modes:
//   selftest   synthetic only; validates the ported codec and the
//              code-domain attention path.  Output is labelled SYNTHETIC.
//   eval       reads a Stage 0 capture and reports PROXY two-tier
//              attention metrics.  It does not produce the programme's
//              next-token KLD gate.
//
// MIT License - Copyright (c) 2026 Strata contributors

#include "capture.h"
#include "kvq_codec.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <queue>
#include <string>
#include <vector>

namespace {

uint64_t rng_next(uint64_t & s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ull;
}

double rng_uniform(uint64_t & s) {
    return (rng_next(s) >> 11) * (1.0 / 9007199254740992.0);
}

double rng_normal(uint64_t & s) {
    // Box-Muller
    const double u1 = std::max(1e-12, rng_uniform(s));
    const double u2 = rng_uniform(s);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

void gen_rows(int n_rows, int dim, uint64_t & seed, double rho, bool gaussian_ish, std::vector<float> & x) {
    x.assign(static_cast<size_t>(n_rows) * dim, 0.0f);
    for (int r = 0; r < n_rows; ++r) {
        double prev = 0.0;
        for (int i = 0; i < dim; ++i) {
            double v = rng_normal(seed);
            if (!gaussian_ish) {
                // AR(1) along the feature axis + a smooth per-dimension scale:
                // strongly correlated, anisotropic, like a real head's K/V.
                v = rho * prev + std::sqrt(1.0 - rho * rho) * v;
                prev = v;
                const double scale = std::exp(-static_cast<double>(i) / (0.35 * dim));
                v *= scale;
            }
            x[static_cast<size_t>(r) * dim + i] = static_cast<float>(v);
        }
    }
}

std::vector<double> metric_from_q(const std::vector<float> & q, int n_q, int dim) {
    std::vector<double> m(static_cast<size_t>(dim) * dim, 0.0);
    for (int r = 0; r < n_q; ++r) {
        const float * qr = q.data() + static_cast<size_t>(r) * dim;
        for (int i = 0; i < dim; ++i) {
            if (qr[i] == 0.0f) continue;
            for (int j = i; j < dim; ++j) {
                m[static_cast<size_t>(i) * dim + j] += static_cast<double>(qr[i]) * qr[j];
            }
        }
    }
    for (int i = 0; i < dim; ++i) {
        for (int j = i + 1; j < dim; ++j) {
            m[static_cast<size_t>(j) * dim + i] = m[static_cast<size_t>(i) * dim + j];
        }
    }
    return m;
}

double mean_bits(const kvq::Table & t) {
    double s = 0.0;
    for (uint8_t b : t.bits) s += b;
    return t.n ? s / t.n : 0.0;
}

double weighted_rel(const std::vector<float> & x, const std::vector<float> & xh, int n_rows, int dim,
                    const std::vector<double> & m, int n_threads) {
    double num = 0.0, den = 0.0;
    #pragma omp parallel reduction(+:num,den) num_threads(n_threads) if (n_threads > 1)
    {
        std::vector<double> e(static_cast<size_t>(dim));
        #pragma omp for schedule(static)
        for (int r = 0; r < n_rows; ++r) {
            const float * xr = x.data() + static_cast<size_t>(r) * dim;
            const float * hr = xh.data() + static_cast<size_t>(r) * dim;
            for (int i = 0; i < dim; ++i) e[static_cast<size_t>(i)] = static_cast<double>(xr[i]) - hr[i];
            for (int i = 0; i < dim; ++i) {
                double s = 0.0;
                for (int j = 0; j < dim; ++j) s += m[static_cast<size_t>(i) * dim + j] * e[static_cast<size_t>(j)];
                num += e[static_cast<size_t>(i)] * s;
            }
            for (int i = 0; i < dim; ++i) {
                double s = 0.0;
                for (int j = 0; j < dim; ++j) s += m[static_cast<size_t>(i) * dim + j] * xr[j];
                den += static_cast<double>(xr[i]) * s;
            }
        }
    }
    return den > 0.0 ? std::sqrt(std::max(0.0, num) / den) : 0.0;
}

double rel_l2(const std::vector<float> & x, const std::vector<float> & xh, int n_rows, int dim) {
    (void) n_rows; (void) dim;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double e = static_cast<double>(x[i]) - xh[i];
        num += e * e;
        den += static_cast<double>(x[i]) * x[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

int run_selftest(int dim, int n_rows, uint64_t seed, int threads, int max_queries) {
    std::printf("SYNTHETIC - tool validation only, NOT gate evidence\n");
    std::printf("SYNTHETIC - standalone K2V1 codec self-test\n");
    std::printf("SYNTHETIC - kv_dim=%d rows=%d seed=%llu threads=%d\n",
                dim, n_rows, static_cast<unsigned long long>(seed), threads);

    std::vector<float> k_rows, v_rows, q_rows;
    uint64_t s = seed ? seed : 1;
    gen_rows(n_rows, dim, s, 0.90, false, k_rows);
    gen_rows(n_rows, dim, s, 0.75, false, v_rows);
    // Inkling-2 Mini applies RMSNorm per V head; mirror that so the
    // synthetic V distribution matches the model's (GGML_KVQ_NO_VGAIN).
    for (int r = 0; r < n_rows; ++r) {
        double ss = 0.0;
        float * vr = v_rows.data() + static_cast<size_t>(r) * dim;
        for (int i = 0; i < dim; ++i) ss += static_cast<double>(vr[i]) * vr[i];
        const double inv = 1.0 / std::sqrt(ss / dim + 1e-12);
        for (int i = 0; i < dim; ++i) vr[i] = static_cast<float>(vr[i] * inv);
    }
    gen_rows(2048, dim, s, 0.90, false, q_rows);

    std::vector<double> m_k = metric_from_q(q_rows, 2048, dim);
    // V metric: W_o^T diag(gbar^2) W_o for a small synthetic output width.
    const int dout = dim;  // full-rank synthetic o_proj so M_V is positive definite
    std::vector<float> wo(static_cast<size_t>(dout) * dim);
    for (auto & x : wo) x = static_cast<float>(rng_normal(s));
    std::vector<double> g2(static_cast<size_t>(dout));
    for (int i = 0; i < dout; ++i) {
        const double g = 0.1 + 0.8 * rng_uniform(s);  // keep every column full rank
        g2[static_cast<size_t>(i)] = g * g;
    }
    std::vector<double> m_v(static_cast<size_t>(dim) * dim, 0.0);
    for (int d = 0; d < dout; ++d) {
        const float * w = wo.data() + static_cast<size_t>(d) * dim;
        for (int i = 0; i < dim; ++i) {
            const double wi = static_cast<double>(w[i]) * g2[static_cast<size_t>(d)];
            if (wi == 0.0) continue;
            for (int j = i; j < dim; ++j) {
                m_v[static_cast<size_t>(i) * dim + j] += wi * w[j];
            }
        }
    }
    for (int i = 0; i < dim; ++i) {
        for (int j = i + 1; j < dim; ++j) {
            m_v[static_cast<size_t>(j) * dim + i] = m_v[static_cast<size_t>(i) * dim + j];
        }
    }

    // ---- K ----
    kvq::Table tk;
    const bool ok_k = kvq::fit_rows(tk, k_rows.data(), n_rows, dim, m_k.data(), 2.0f, false, false, threads);
    if (!ok_k) {
        std::printf("SYNTHETIC - K fit FAILED\n");
        return 1;
    }
    std::vector<int8_t> ck(static_cast<size_t>(n_rows) * dim);
    kvq::encode(tk, k_rows.data(), n_rows, ck.data(), nullptr, threads);
    std::vector<float> kh(static_cast<size_t>(n_rows) * dim);
    kvq::decode(tk, ck.data(), nullptr, n_rows, kh.data(), threads);
    const double k_rel = rel_l2(k_rows, kh, n_rows, dim);
    const double k_wrel = weighted_rel(k_rows, kh, n_rows, dim, m_k, threads);

    // ---- V (RMSNorm-V path: no per-token gain) ----
    kvq::Table tv;
    const bool ok_v = kvq::fit_rows(tv, v_rows.data(), n_rows, dim, m_v.data(), 1.0f, true, false, threads);
    if (!ok_v) {
        std::printf("SYNTHETIC - V fit FAILED\n");
        return 1;
    }
    std::vector<int8_t> cv(static_cast<size_t>(n_rows) * dim);
    kvq::encode(tv, v_rows.data(), n_rows, cv.data(), nullptr, threads);
    std::vector<float> vh(static_cast<size_t>(n_rows) * dim);
    kvq::decode(tv, cv.data(), nullptr, n_rows, vh.data(), threads);
    const double v_rel = rel_l2(v_rows, vh, n_rows, dim);
    const double v_wrel = weighted_rel(v_rows, vh, n_rows, dim, m_v, threads);

    std::printf("SYNTHETIC - fit: K avg_bits=%.4f (target 2.0), V avg_bits=%.4f (target 1.0)\n",
                mean_bits(tk), mean_bits(tv));
    std::printf("SYNTHETIC - reconstruction K: rel_l2=%.6f M-weighted_rel=%.6f\n", k_rel, k_wrel);
    std::printf("SYNTHETIC - reconstruction V: rel_l2=%.6f M-weighted_rel=%.6f\n", v_rel, v_wrel);

    // Bit-packed code storage roundtrip (the reference K2V1 layout: b bits per
    // coordinate, code + half, LSB-first).  This is a storage-layout check; the
    // quality path above runs on the unpacked int8 codes.
    const size_t k_row_bytes = kvq::packed_row_bytes(tk);
    const size_t v_row_bytes = kvq::packed_row_bytes(tv);
    std::vector<uint8_t> pk(k_row_bytes * static_cast<size_t>(n_rows));
    std::vector<uint8_t> pv(v_row_bytes * static_cast<size_t>(n_rows));
    kvq::pack_codes(tk, ck.data(), n_rows, pk.data());
    kvq::pack_codes(tv, cv.data(), n_rows, pv.data());
    std::vector<int8_t> ck2(static_cast<size_t>(n_rows) * dim);
    std::vector<int8_t> cv2(static_cast<size_t>(n_rows) * dim);
    kvq::unpack_codes(tk, pk.data(), n_rows, ck2.data());
    kvq::unpack_codes(tv, pv.data(), n_rows, cv2.data());
    const bool k_pack_ok = std::memcmp(ck.data(), ck2.data(), ck.size()) == 0;
    const bool v_pack_ok = std::memcmp(cv.data(), cv2.data(), cv.size()) == 0;
    std::printf("SYNTHETIC - packed codes: K %zu B/row (%zu B/row unpacked), V %zu B/row "
                "(%zu B/row unpacked); roundtrip K=%s V=%s\n",
                k_row_bytes, static_cast<size_t>(dim), v_row_bytes, static_cast<size_t>(dim),
                k_pack_ok ? "ok" : "FAIL", v_pack_ok ? "ok" : "FAIL");
    if (!k_pack_ok || !v_pack_ok) return 1;

    // ---- code-domain K score and attention agreement ----
    const int nq = std::min(max_queries, 32);
    const double scale = 1.0 / std::sqrt(static_cast<double>(dim));
    std::vector<float> qtest;
    gen_rows(nq, dim, s, 0.90, false, qtest);

    double kl_sum = 0.0, kl_max = 0.0, out_sum = 0.0, out_max = 0.0, score_num = 0.0, score_den = 0.0;
    double out_rms_ratio_sum = 0.0;
    int top1_ok = 0, top1_tot = 0;
    std::vector<float> qt(static_cast<size_t>(dim));
    std::vector<float> ex(static_cast<size_t>(n_rows)), em(static_cast<size_t>(n_rows));
    std::vector<float> exact_out(static_cast<size_t>(dim)), emu_out(static_cast<size_t>(dim));
    std::vector<double> acc(static_cast<size_t>(dim));
    for (int qi = 0; qi < nq; ++qi) {
        const float * q = qtest.data() + static_cast<size_t>(qi) * dim;
        float offset = 0.0f, qmu = 0.0f;
        kvq::code_query(tk, q, qt.data(), offset, qmu);
        double me = -std::numeric_limits<double>::infinity();
        double mm = -std::numeric_limits<double>::infinity();
        for (int r = 0; r < n_rows; ++r) {
            const float * kr = k_rows.data() + static_cast<size_t>(r) * dim;
            double e = 0.0;
            for (int i = 0; i < dim; ++i) e += static_cast<double>(q[i]) * kr[i];
            e *= scale;
            ex[static_cast<size_t>(r)] = static_cast<float>(e);
            const double cs = static_cast<double>(kvq::code_dot(tk, ck.data() + static_cast<size_t>(r) * dim,
                                                                qt.data(), offset, qmu)) * scale;
            em[static_cast<size_t>(r)] = static_cast<float>(cs);
            me = std::max(me, e);
            mm = std::max(mm, cs);
            const double d = std::abs(cs - e);
            score_num += d * d;
            score_den += e * e;
        }
        double ze = 0.0, zm = 0.0;
        for (int r = 0; r < n_rows; ++r) {
            ze += std::exp(static_cast<double>(ex[static_cast<size_t>(r)]) - me);
            zm += std::exp(static_cast<double>(em[static_cast<size_t>(r)]) - mm);
        }
        int be = 0, bm = 0;
        for (int r = 1; r < n_rows; ++r) {
            if (ex[static_cast<size_t>(r)] > ex[static_cast<size_t>(be)]) be = r;
            if (em[static_cast<size_t>(r)] > em[static_cast<size_t>(bm)]) bm = r;
        }
        top1_tot += 1;
        top1_ok += (be == bm);
        std::fill(acc.begin(), acc.end(), 0.0);
        double kl = 0.0;
        for (int r = 0; r < n_rows; ++r) {
            const double pe = std::exp(static_cast<double>(ex[static_cast<size_t>(r)]) - me) / ze;
            const double pm = std::exp(static_cast<double>(em[static_cast<size_t>(r)]) - mm) / zm;
            if (pe > 0.0) {
                kl += pe * (std::log(pe) - std::log(std::max(pm, 1e-300)));
            }
            const int8_t * cr = cv.data() + static_cast<size_t>(r) * dim;
            kvq::code_accum_v(tv, cr, static_cast<float>(pm), acc.data());
        }
        kvq::decode_from_code_acc(tv, acc.data(), 1.0, emu_out.data());
        for (int c = 0; c < dim; ++c) {
            double sacc = 0.0;
            for (int r = 0; r < n_rows; ++r) {
                const double pe = std::exp(static_cast<double>(ex[static_cast<size_t>(r)]) - me) / ze;
                sacc += pe * v_rows[static_cast<size_t>(r) * dim + c];
            }
            exact_out[static_cast<size_t>(c)] = static_cast<float>(sacc);
        }
        double on = 0.0, od = 0.0;
        for (int c = 0; c < dim; ++c) {
            const double d = static_cast<double>(exact_out[static_cast<size_t>(c)]) - emu_out[static_cast<size_t>(c)];
            on += d * d;
            od += static_cast<double>(exact_out[static_cast<size_t>(c)]) * exact_out[static_cast<size_t>(c)];
        }
        // How much of the per-row V energy survives the softmax average?  A
        // zero-mean synthetic V cancels, which inflates the relative output
        // error without saying anything about the codec.  Report the ratio so
        // the number is readable; real V has a common component.
        double v_energy = 0.0;
        for (int r = 0; r < n_rows; ++r) {
            const double pe = std::exp(static_cast<double>(ex[static_cast<size_t>(r)]) - me) / ze;
            const float * vr = v_rows.data() + static_cast<size_t>(r) * dim;
            double rn = 0.0;
            for (int c = 0; c < dim; ++c) rn += static_cast<double>(vr[c]) * vr[c];
            v_energy += pe * rn;
        }
        if (v_energy > 0.0) out_rms_ratio_sum += std::sqrt(od / v_energy);
        const double orel = od > 0.0 ? std::sqrt(on / od) : 0.0;
        kl_sum += kl; kl_max = std::max(kl_max, kl);
        out_sum += orel; out_max = std::max(out_max, orel);
    }
    const double score_rel = score_den > 0.0 ? std::sqrt(score_num / score_den) : 0.0;
    std::printf("SYNTHETIC - code-domain K score vs exact dot: rel_l2=%.6f (raw dot; attention uses 1/sqrt(d))\n", score_rel);
    std::printf("SYNTHETIC - attention KL(exact||codec) mean=%.8f max=%.8f\n", kl_sum / nq, kl_max);
    std::printf("SYNTHETIC - attention output rel_l2 mean=%.8f max=%.8f\n", out_sum / nq, out_max);
    std::printf("SYNTHETIC - attention output rms / softmax-averaged V rms mean=%.6f "
                "(small => the softmax average cancels; relative output error inflates)\n",
                out_rms_ratio_sum / nq);
    std::printf("SYNTHETIC - attention top-1 agreement %d/%d = %.4f\n", top1_ok, top1_tot,
                top1_tot ? static_cast<double>(top1_ok) / top1_tot : 0.0);
    std::printf("SYNTHETIC - self-test finished (synthetic data; NOT gate evidence)\n");
    return 0;
}

// ---------------------------------------------------------------- eval ----

struct HeadCodec {
    std::vector<kvq::Table> ktab, vtab; // [chunk*n_kv + head], valid for coarse chunks
    int n_chunks_coarse = 0;
};

struct Metrics {
    double kl_sum = 0.0, kl_max = 0.0;
    double out_sum = 0.0, out_max = 0.0;
    long n_heads = 0, top1_ok = 0, top1_tot = 0;
};

std::vector<double> build_v_metric(const kvqcap::Visit & vi, const std::vector<double> & gbar, int head,
                                   bool have_gate) {
    const int hd = vi.head_dim;
    const int kvh = vi.n_kv > 0 ? head : 0;
    const int n_rep = std::max(1, vi.n_head / std::max(1, vi.n_kv));
    const int h0 = kvh * n_rep;
    const int h1 = std::min(vi.n_head, h0 + n_rep);
    std::vector<double> m(static_cast<size_t>(hd) * hd, 0.0);
    if (vi.wo.empty() || vi.hidden <= 0 || vi.q_dim <= 0) {
        for (int i = 0; i < hd; ++i) m[static_cast<size_t>(i) * hd + i] = 1.0;
        return m;
    }
    std::vector<double> b(static_cast<size_t>(vi.hidden) * hd, 0.0);
    for (int d = 0; d < vi.hidden; ++d) {
        const float * w = vi.wo.data() + static_cast<size_t>(d) * vi.q_dim;
        for (int h = h0; h < h1; ++h) {
            for (int c = 0; c < hd; ++c) {
                const int j = h * hd + c;
                const double g = have_gate ? gbar[static_cast<size_t>(j)] : 1.0;
                b[static_cast<size_t>(d) * hd + c] += static_cast<double>(w[j]) * g;
            }
        }
    }
    for (int c = 0; c < hd; ++c) {
        for (int c2 = c; c2 < hd; ++c2) {
            double s = 0.0;
            for (int d = 0; d < vi.hidden; ++d) {
                s += b[static_cast<size_t>(d) * hd + c] * b[static_cast<size_t>(d) * hd + c2];
            }
            m[static_cast<size_t>(c) * hd + c2] = s;
            m[static_cast<size_t>(c2) * hd + c] = s;
        }
    }
    return m;
}

struct FitStats {
    double k_rel = 0.0, k_wrel = 0.0, v_rel = 0.0, v_wrel = 0.0;
    long k_rows = 0, v_rows = 0;
    double k_bits = 0.0, v_bits = 0.0;
};

bool fit_visit(const kvqcap::Visit & vi, const std::vector<float> & kex, const std::vector<float> & vex,
               int n_pos, int tail_start, int chunk_rows, float avg_k, float avg_v, bool v_gain,
               int threads, const kvqcap::Capture & cap, HeadCodec & hc,
               std::vector<int8_t> & codes_k, std::vector<int8_t> & codes_v, FitStats & stats) {
    (void) n_pos;
    const int hd = vi.head_dim;
    const int n_kv = vi.n_kv;
    const int kv_dim = n_kv * hd;
    const int n_chunks = (tail_start + chunk_rows - 1) / chunk_rows;
    hc.n_chunks_coarse = n_chunks;
    hc.ktab.assign(static_cast<size_t>(n_chunks) * n_kv, kvq::Table{});
    hc.vtab.assign(static_cast<size_t>(n_chunks) * n_kv, kvq::Table{});
    codes_k.assign(static_cast<size_t>(n_kv) * tail_start * hd, 0);
    codes_v.assign(static_cast<size_t>(n_kv) * tail_start * hd, 0);

    for (int c = 0; c < n_chunks; ++c) {
        const int r0 = c * chunk_rows;
        const int r1 = std::min(tail_start, r0 + chunk_rows);
        if (r1 <= r0) continue;
        const int nrows = r1 - r0;
        const int chunk = c;
        const auto qit = cap.qacc.find(vi.index);
        const bool have_qacc = qit != cap.qacc.end() && qit->second.count(chunk) && qit->second.at(chunk).n > 0;
        const auto git = cap.gacc.find(vi.index);
        const bool have_gacc = git != cap.gacc.end() && git->second.count(chunk) && git->second.at(chunk).n > 0;
        std::vector<double> gbar(static_cast<size_t>(vi.q_dim), 1.0);
        if (have_gacc) {
            const auto & ga = git->second.at(chunk);
            const double inv = 1.0 / ga.n;
            for (int j = 0; j < vi.q_dim; ++j) gbar[static_cast<size_t>(j)] = ga.v[static_cast<size_t>(j)] * inv;
        }
        for (int h = 0; h < n_kv; ++h) {
            std::vector<float> xk(static_cast<size_t>(nrows) * hd);
            std::vector<float> xv(static_cast<size_t>(nrows) * hd);
            for (int r = 0; r < nrows; ++r) {
                for (int d = 0; d < hd; ++d) {
                    xk[static_cast<size_t>(r) * hd + d] = kex[static_cast<size_t>(r0 + r) * kv_dim + h * hd + d];
                    xv[static_cast<size_t>(r) * hd + d] = vex[static_cast<size_t>(r0 + r) * kv_dim + h * hd + d];
                }
            }
            std::vector<double> mk(static_cast<size_t>(hd) * hd, 0.0);
            if (have_qacc) {
                const auto & qa = qit->second.at(chunk);
                const size_t hd2 = static_cast<size_t>(hd) * hd;
                for (size_t i = 0; i < hd2; ++i) mk[i] = qa.v[static_cast<size_t>(h) * hd2 + i];
            } else {
                // Derive the K metric from the sampled Q rows in this chunk.
                for (const auto & pr : vi.rows) {
                    if (pr.first < r0 || pr.first >= r1 || pr.second.q.empty()) continue;
                    const float * q = pr.second.q.data();
                    for (int hh = h * (vi.n_head / std::max(1, n_kv));
                         hh < std::min(vi.n_head, (h + 1) * (vi.n_head / std::max(1, n_kv))); ++hh) {
                        const float * qh = q + static_cast<size_t>(hh) * hd;
                        for (int i = 0; i < hd; ++i) {
                            for (int j = i; j < hd; ++j) {
                                mk[static_cast<size_t>(i) * hd + j] += static_cast<double>(qh[i]) * qh[j];
                            }
                        }
                    }
                }
                for (int i = 0; i < hd; ++i) {
                    for (int j = i + 1; j < hd; ++j) {
                        mk[static_cast<size_t>(j) * hd + i] = mk[static_cast<size_t>(i) * hd + j];
                    }
                }
                for (int i = 0; i < hd; ++i) mk[static_cast<size_t>(i) * hd + i] += 1e-6;
            }
            std::vector<double> mv = build_v_metric(vi, gbar, h, have_gacc);
            for (int i = 0; i < hd; ++i) mv[static_cast<size_t>(i) * hd + i] += 1e-6;

            kvq::Table & tk = hc.ktab[static_cast<size_t>(c) * n_kv + h];
            kvq::Table & tv = hc.vtab[static_cast<size_t>(c) * n_kv + h];
            if (!kvq::fit_rows(tk, xk.data(), nrows, hd, mk.data(), avg_k, false, false, threads) ||
                !kvq::fit_rows(tv, xv.data(), nrows, hd, mv.data(), avg_v, true, v_gain, threads)) {
                std::fprintf(stderr, "eval: fit failed at visit %d chunk %d head %d\n", vi.index, c, h);
                return false;
            }
            stats.k_bits += mean_bits(tk) * nrows;
            stats.v_bits += mean_bits(tv) * nrows;
            // encode
            kvq::encode(tk, xk.data(), nrows, codes_k.data() + (static_cast<size_t>(h) * tail_start + r0) * hd,
                        nullptr, threads);
            kvq::encode(tv, xv.data(), nrows, codes_v.data() + (static_cast<size_t>(h) * tail_start + r0) * hd,
                        nullptr, threads);
            // reconstruction error (decode in place into scratch)
            std::vector<int8_t> ckt(static_cast<size_t>(nrows) * hd);
            std::vector<float> xh(static_cast<size_t>(nrows) * hd);
            std::memcpy(ckt.data(), codes_k.data() + (static_cast<size_t>(h) * tail_start + r0) * hd,
                        ckt.size());
            kvq::decode(tk, ckt.data(), nullptr, nrows, xh.data(), threads);
            stats.k_rel += rel_l2(xk, xh, nrows, hd) * nrows;
            stats.k_wrel += weighted_rel(xk, xh, nrows, hd, mk, threads) * nrows;
            stats.k_rows += nrows;
            std::memcpy(ckt.data(), codes_v.data() + (static_cast<size_t>(h) * tail_start + r0) * hd,
                        ckt.size());
            kvq::decode(tv, ckt.data(), nullptr, nrows, xh.data(), threads);
            stats.v_rel += rel_l2(xv, xh, nrows, hd) * nrows;
            stats.v_wrel += weighted_rel(xv, xh, nrows, hd, mv, threads) * nrows;
            stats.v_rows += nrows;
        }
    }
    return true;
}

struct EvalOpts {
    int resident = 4096;
    int sinks = 4;
    int tail = 8192;
    int chunk = 8192;
    int max_queries = 32;
    float avg_k = 2.0f;
    float avg_v = 1.0f;
    bool v_gain = false;
    int threads = 0;
    int limit_pos = -1;
};

double exact_logit(const std::vector<float> & kex, int row, int kv_dim, int kvh, int hd,
                   const float * q, const float * reltab_head, int dist, int rel_extent) {
    double s = 0.0;
    const float * k = kex.data() + static_cast<size_t>(row) * kv_dim + kvh * hd;
    for (int i = 0; i < hd; ++i) s += static_cast<double>(q[i]) * k[i];
    s *= 1.0 / std::sqrt(static_cast<double>(hd));
    const float rb = reltab_head ? reltab_head[std::min(dist, rel_extent)] : 0.0f;
    return s + rb;
}

void add_metric(Metrics & m, double kl, double outrel) {
    m.kl_sum += kl;
    m.out_sum += outrel;
    m.kl_max = std::max(m.kl_max, kl);
    m.out_max = std::max(m.out_max, outrel);
    ++m.n_heads;
}

int run_eval(const std::string & path, const EvalOpts & opt) {
    kvqcap::Reader reader;
    kvqcap::Capture cap;
    std::string err;
    if (!reader.open(path, err)) {
        std::fprintf(stderr, "eval: %s\n", err.c_str());
        return 2;
    }
    if (!reader.read(cap, err)) {
        std::fprintf(stderr, "eval: %s\n", err.c_str());
        return 2;
    }
    const int threads = opt.threads > 0 ? opt.threads : 8;
    const auto mit = cap.meta.find("model");
    if (mit != cap.meta.end() && mit->second.rfind("SYNTHETIC", 0) == 0) {
        std::printf("SYNTHETIC - tool validation only, NOT gate evidence\n");
    }
    std::printf("PROXY METRICS ONLY - not the programme next-token KLD gate\n");
    std::printf("capture: %s\n", path.c_str());
    for (const auto & kv : cap.meta) {
        if (kv.first == "model" || kv.first == "prompt" || kv.first == "q_stride" ||
            kv.first == "chunk_rows" || kv.first == "kv_dtype") {
            std::printf("meta.%s = %s\n", kv.first.c_str(), kv.second.c_str());
        }
    }
    std::printf("resident=%d sinks=%d tail=%d chunk=%d avg_bits_k=%.2f avg_bits_v=%.2f v_gain=%d\n",
                opt.resident, opt.sinks, opt.tail, opt.chunk, opt.avg_k, opt.avg_v, opt.v_gain ? 1 : 0);

    Metrics total;
    double fit_k_rel = 0.0, fit_k_wrel = 0.0, fit_v_rel = 0.0, fit_v_wrel = 0.0;
    long fit_k_rows = 0, fit_v_rows = 0;
    double bits_k = 0.0, bits_v = 0.0;
    long queries_evaluated = 0;
    long queries_scored = 0;

    for (const auto & vkv : cap.visits) {
        const kvqcap::Visit & vi = vkv.second;
        if (vi.rows.empty()) continue;
        int n_pos = vi.rows.rbegin()->first + 1;
        if (opt.limit_pos > 0) n_pos = std::min(n_pos, opt.limit_pos);
        const int hd = vi.head_dim;
        const int n_kv = vi.n_kv;
        const int kv_dim = n_kv * hd;
        const int n_head = vi.n_head;
        const int n_rep = std::max(1, n_head / std::max(1, n_kv));

        std::vector<float> kex(static_cast<size_t>(n_pos) * kv_dim, 0.0f);
        std::vector<float> vex(static_cast<size_t>(n_pos) * kv_dim, 0.0f);
        std::vector<char> have(static_cast<size_t>(n_pos), 0);
        for (const auto & pr : vi.rows) {
            if (pr.first < 0 || pr.first >= n_pos) break;
            std::vector<float> tmp;
            const kvqcap::Row & row = pr.second;
            if (!kvqcap::dequant_row(row.dtype, row.k_raw.data(), static_cast<uint32_t>(row.k_raw.size()),
                                     row.k_scale.data(), static_cast<uint32_t>(row.k_scale.size()),
                                     kv_dim, tmp)) {
                std::fprintf(stderr, "eval: cannot dequantise K at visit %d pos %d dtype %u\n",
                             vi.index, row.pos, row.dtype);
                return 2;
            }
            std::memcpy(kex.data() + static_cast<size_t>(pr.first) * kv_dim, tmp.data(),
                        static_cast<size_t>(kv_dim) * sizeof(float));
            if (!kvqcap::dequant_row(row.dtype, row.v_raw.data(), static_cast<uint32_t>(row.v_raw.size()),
                                     row.v_scale.data(), static_cast<uint32_t>(row.v_scale.size()),
                                     kv_dim, tmp)) {
                std::fprintf(stderr, "eval: cannot dequantise V at visit %d pos %d dtype %u\n",
                             vi.index, row.pos, row.dtype);
                return 2;
            }
            std::memcpy(vex.data() + static_cast<size_t>(pr.first) * kv_dim, tmp.data(),
                        static_cast<size_t>(kv_dim) * sizeof(float));
            have[static_cast<size_t>(pr.first)] = 1;
        }
        int n_have = 0;
        for (char c : have) n_have += c ? 1 : 0;
        if (n_have != n_pos) {
            std::fprintf(stderr, "eval: visit %d has %d/%d contiguous rows; skipping\n", vi.index, n_have, n_pos);
            continue;
        }

        int tail = std::min(opt.tail, n_pos);
        int tail_start = n_pos - tail;
        if (tail_start % opt.chunk != 0) tail_start = (tail_start / opt.chunk) * opt.chunk;
        if (tail_start < opt.chunk) tail_start = 0;

        HeadCodec hc;
        std::vector<int8_t> codes_k, codes_v;
        FitStats fs;
        if (!fit_visit(vi, kex, vex, n_pos, tail_start, opt.chunk, opt.avg_k, opt.avg_v,
                       opt.v_gain, threads, cap, hc, codes_k, codes_v, fs)) {
            return 2;
        }
        if (fs.k_rows > 0) {
            fit_k_rel += fs.k_rel;
            fit_k_wrel += fs.k_wrel;
            fit_k_rows += fs.k_rows;
            bits_k += fs.k_bits;
            fit_v_rel += fs.v_rel;
            fit_v_wrel += fs.v_wrel;
            fit_v_rows += fs.v_rows;
            bits_v += fs.v_bits;
        }

        // scored queries: sampled positions with a captured Q row
        std::vector<int> qpos;
        for (const auto & pr : vi.rows) {
            if (pr.first < n_pos && !pr.second.q.empty()) qpos.push_back(pr.first);
        }
        if (qpos.empty()) {
            std::printf("visit %d: no captured Q rows; skipped attention proxy\n", vi.index);
            continue;
        }
        std::sort(qpos.begin(), qpos.end());
        std::vector<int> sel;
        const int mq = std::min<int>(opt.max_queries, static_cast<int>(qpos.size()));
        for (int i = 0; i < mq; ++i) {
            const int idx = (mq == 1) ? (static_cast<int>(qpos.size()) - 1)
                                      : static_cast<int>((static_cast<long>(i) * (qpos.size() - 1)) / (mq - 1));
            if (sel.empty() || sel.back() != qpos[static_cast<size_t>(idx)]) sel.push_back(qpos[static_cast<size_t>(idx)]);
        }

        Metrics vm;
        std::vector<float> qt(static_cast<size_t>(hc.n_chunks_coarse) * n_head * hd, 0.0f);
        std::vector<float> qoff(static_cast<size_t>(hc.n_chunks_coarse) * n_head, 0.0f);
        std::vector<float> qmu(static_cast<size_t>(hc.n_chunks_coarse) * n_head, 0.0f);

        for (int qp : sel) {
            const kvqcap::Row & qrow = vi.rows.at(qp);
            const int n = qp + 1;
            if (qrow.q.size() != static_cast<size_t>(n_head * hd)) continue;
            ++queries_scored;

            // query transforms per coarse chunk and q head
            for (int c = 0; c < hc.n_chunks_coarse; ++c) {
                for (int h = 0; h < n_head; ++h) {
                    const int kvh = std::min(n_kv - 1, h / n_rep);
                    const kvq::Table & tk = hc.ktab[static_cast<size_t>(c) * n_kv + kvh];
                    if (tk.n == 0) continue;
                    const float * q = qrow.q.data() + static_cast<size_t>(h) * hd;
                    float off = 0.0f, mu = 0.0f;
                    kvq::code_query(tk, q, qt.data() + (static_cast<size_t>(c) * n_head + h) * hd, off, mu);
                    qoff[static_cast<size_t>(c) * n_head + h] = off;
                    qmu[static_cast<size_t>(c) * n_head + h] = mu;
                }
            }

            // relative-position table for this query (same formula as the engine)
            std::vector<float> reltab(static_cast<size_t>(n_head) * (vi.rel_extent + 1), 0.0f);
            if (!vi.rel.empty() && qrow.rb.size() == static_cast<size_t>(n_head * vi.d_rel)) {
                const int max_d = std::min(qp, vi.rel_extent - 1);
                for (int h = 0; h < n_head; ++h) {
                    const float * rb = qrow.rb.data() + static_cast<size_t>(h) * vi.d_rel;
                    float * th = reltab.data() + static_cast<size_t>(h) * (vi.rel_extent + 1);
                    for (int d = 0; d <= max_d; ++d) {
                        double s = 0.0;
                        for (int rc = 0; rc < vi.d_rel; ++rc) {
                            s += static_cast<double>(rb[rc]) * vi.rel[static_cast<size_t>(rc) * vi.rel_extent + d];
                        }
                        th[d] = static_cast<float>(s);
                    }
                    th[vi.rel_extent] = 0.0f;
                }
            }

            std::vector<float> ex(static_cast<size_t>(n_head) * n);
            std::vector<float> em(static_cast<size_t>(n_head) * n);
            std::vector<double> oe(static_cast<size_t>(n_head) * hd);
            std::vector<double> om(static_cast<size_t>(n_head) * hd);
            std::vector<std::vector<int>> resid_rows(n_kv); // [kv_head] -> exact resident rows

            // resident selection per kv head, union over the query heads in the group
            for (int kh = 0; kh < n_kv; ++kh) {
                std::priority_queue<std::pair<float, int>, std::vector<std::pair<float, int>>,
                                    std::greater<std::pair<float, int>>> top;
                const int h0 = kh * n_rep;
                const int h1 = std::min(n_head, h0 + n_rep);
                const int coarse_end = std::min(tail_start, n);
                for (int r = opt.sinks; r < coarse_end; ++r) {
                    const int c = r / opt.chunk;
                    if (c >= hc.n_chunks_coarse) continue;
                    const kvq::Table & tk = hc.ktab[static_cast<size_t>(c) * n_kv + kh];
                    if (tk.n == 0) continue;
                    const int8_t * code = codes_k.data() + (static_cast<size_t>(kh) * tail_start + r) * hd;
                    float sc = -std::numeric_limits<float>::infinity();
                    for (int h = h0; h < h1; ++h) {
                        const float s = kvq::code_dot(tk, code,
                            qt.data() + (static_cast<size_t>(c) * n_head + h) * hd,
                            qoff[static_cast<size_t>(c) * n_head + h],
                            qmu[static_cast<size_t>(c) * n_head + h]);
                        sc = std::max(sc, s);
                    }
                    if (opt.resident <= 0) {
                        continue;
                    } else if (static_cast<int>(top.size()) < opt.resident) {
                        top.emplace(sc, r);
                    } else if (sc > top.top().first) {
                        top.pop();
                        top.emplace(sc, r);
                    }
                }
                while (!top.empty()) {
                    resid_rows[static_cast<size_t>(kh)].push_back(top.top().second);
                    top.pop();
                }
            }
            // The resident set is per (visit, kv head).  Reference: 4 pinned
            // sinks + resident BUDGET exact Q8_0 slots per (layer, kv_head);
            // a row resident for one kv head is not automatically resident for
            // another, so keep one mask per kv head.
            std::vector<char> is_resid(static_cast<size_t>(n_kv) * n, 0);
            for (int kh = 0; kh < n_kv; ++kh) {
                for (int r : resid_rows[static_cast<size_t>(kh)]) {
                    is_resid[static_cast<size_t>(kh) * n + r] = 1;
                }
            }

            for (int h = 0; h < n_head; ++h) {
                const int kh = std::min(n_kv - 1, h / n_rep);
                const float * q = qrow.q.data() + static_cast<size_t>(h) * hd;
                const float sink = qrow.sink.size() == static_cast<size_t>(n_head)
                    ? qrow.sink[static_cast<size_t>(h)] : -std::numeric_limits<float>::infinity();

                double me = sink, mm = sink;
                for (int r = 0; r < n; ++r) {
                    const float * rb = reltab.data() + static_cast<size_t>(h) * (vi.rel_extent + 1);
                    const double e = exact_logit(kex, r, kv_dim, kh, hd, q, rb, qp - r,
                                                 vi.rel_extent);
                    ex[static_cast<size_t>(h) * n + r] = static_cast<float>(e);
                    double m;
                    if (r < opt.sinks || r >= tail_start || is_resid[static_cast<size_t>(kh) * n + r]) {
                        m = e;
                    } else {
                        const int c = r / opt.chunk;
                        const kvq::Table & tk = hc.ktab[static_cast<size_t>(c) * n_kv + kh];
                        const int8_t * code = codes_k.data() + (static_cast<size_t>(kh) * tail_start + r) * hd;
                        m = static_cast<double>(kvq::code_dot(tk, code,
                                qt.data() + (static_cast<size_t>(c) * n_head + h) * hd,
                                qoff[static_cast<size_t>(c) * n_head + h],
                                qmu[static_cast<size_t>(c) * n_head + h])) / std::sqrt(static_cast<double>(hd)) + rb[std::min(qp - r, vi.rel_extent)];
                    }
                    em[static_cast<size_t>(h) * n + r] = static_cast<float>(m);
                    me = std::max(me, e);
                    mm = std::max(mm, m);
                }
                double ze = std::exp(static_cast<double>(sink) - me);
                double zm = std::exp(static_cast<double>(sink) - mm);
                for (int r = 0; r < n; ++r) {
                    ze += std::exp(static_cast<double>(ex[static_cast<size_t>(h) * n + r]) - me);
                    zm += std::exp(static_cast<double>(em[static_cast<size_t>(h) * n + r]) - mm);
                }
                int be = -1, bm = -1;
                double best_e = -std::numeric_limits<double>::infinity();
                double best_m = -std::numeric_limits<double>::infinity();
                for (int r = 0; r < n; ++r) {
                    const double pe = std::exp(static_cast<double>(ex[static_cast<size_t>(h) * n + r]) - me) / ze;
                    const double pm = std::exp(static_cast<double>(em[static_cast<size_t>(h) * n + r]) - mm) / zm;
                    const float * v = vex.data() + static_cast<size_t>(r) * kv_dim + kh * hd;
                    for (int c = 0; c < hd; ++c) oe[static_cast<size_t>(h) * hd + c] += pe * v[c];
                    if (r < opt.sinks || r >= tail_start || is_resid[static_cast<size_t>(kh) * n + r]) {
                        for (int c = 0; c < hd; ++c) om[static_cast<size_t>(h) * hd + c] += pm * v[c];
                    }
                    if (ex[static_cast<size_t>(h) * n + r] > best_e) { best_e = ex[static_cast<size_t>(h) * n + r]; be = r; }
                    if (em[static_cast<size_t>(h) * n + r] > best_m) { best_m = em[static_cast<size_t>(h) * n + r]; bm = r; }
                }
                // add the coarse V contribution in x-space; the inverse
                // transform is per chunk, so convert chunk by chunk.
                {
                    std::vector<float> part(static_cast<size_t>(hd), 0.0f);
                    for (int c = 0; c < hc.n_chunks_coarse; ++c) {
                        const int r0 = std::max(opt.sinks, c * opt.chunk);
                        const int r1 = std::min(std::min(tail_start, n), (c + 1) * opt.chunk);
                        if (r1 <= r0) continue;
                        const kvq::Table & tv = hc.vtab[static_cast<size_t>(c) * n_kv + kh];
                        if (tv.n == 0) continue;
                        std::vector<double> acc(static_cast<size_t>(hd), 0.0);
                        double sp = 0.0;
                        for (int r = r0; r < r1; ++r) {
                            if (r < opt.sinks || r >= tail_start || is_resid[static_cast<size_t>(kh) * n + r]) continue;
                            const double pm = std::exp(static_cast<double>(em[static_cast<size_t>(h) * n + r]) - mm) / zm;
                            const int8_t * code = codes_v.data() + (static_cast<size_t>(kh) * tail_start + r) * hd;
                            kvq::code_accum_v(tv, code, static_cast<float>(pm), acc.data());
                            sp += pm;
                        }
                        kvq::decode_from_code_acc(tv, acc.data(), sp, part.data());
                        for (int c2 = 0; c2 < hd; ++c2) om[static_cast<size_t>(h) * hd + c2] += part[static_cast<size_t>(c2)];
                    }
                }
                double num = 0.0, den = 0.0;
                for (int c = 0; c < hd; ++c) {
                    const double d = oe[static_cast<size_t>(h) * hd + c] - om[static_cast<size_t>(h) * hd + c];
                    num += d * d;
                    den += oe[static_cast<size_t>(h) * hd + c] * oe[static_cast<size_t>(h) * hd + c];
                }
                const double orel = den > 0.0 ? std::sqrt(num / den) : 0.0;
                double kl = 0.0;
                {
                    const double pe_sink = std::exp(static_cast<double>(sink) - me) / ze;
                    const double pm_sink = std::exp(static_cast<double>(sink) - mm) / zm;
                    if (pe_sink > 0.0) kl += pe_sink * (std::log(pe_sink) - std::log(std::max(pm_sink, 1e-300)));
                }
                for (int r = 0; r < n; ++r) {
                    const double pe = std::exp(static_cast<double>(ex[static_cast<size_t>(h) * n + r]) - me) / ze;
                    if (pe <= 0.0) continue;
                    const double pm = std::exp(static_cast<double>(em[static_cast<size_t>(h) * n + r]) - mm) / zm;
                    kl += pe * (std::log(pe) - std::log(std::max(pm, 1e-300)));
                }
                add_metric(vm, std::max(0.0, kl), orel);
                vm.top1_tot += 1;
                vm.top1_ok += (be == bm) ? 1 : 0;
                ++queries_evaluated;
            }
        }
        std::printf("visit %d (layer %d): queries=%zu query-heads=%ld KL mean=%.6f max=%.6f out_rel mean=%.6f max=%.6f top1=%ld/%ld\n",
                    vi.index, vi.layer, sel.size(), vm.n_heads,
                    vm.n_heads ? vm.kl_sum / vm.n_heads : 0.0, vm.kl_max,
                    vm.n_heads ? vm.out_sum / vm.n_heads : 0.0, vm.out_max,
                    vm.top1_ok, vm.top1_tot);
        total.kl_sum += vm.kl_sum;
        total.kl_max = std::max(total.kl_max, vm.kl_max);
        total.out_sum += vm.out_sum;
        total.out_max = std::max(total.out_max, vm.out_max);
        total.n_heads += vm.n_heads;
        total.top1_ok += vm.top1_ok;
        total.top1_tot += vm.top1_tot;
    }

    if (fit_k_rows > 0) {
        std::printf("reconstruction proxy: K rel_l2=%.6f M-weighted=%.6f (avg bits %.4f), "
                    "V rel_l2=%.6f M-weighted=%.6f (avg bits %.4f)\n",
                    fit_k_rel / fit_k_rows, fit_k_wrel / fit_k_rows, bits_k / fit_k_rows,
                    fit_v_rel / fit_v_rows, fit_v_wrel / fit_v_rows, bits_v / fit_v_rows);
    }
    const double kl_mean = total.n_heads ? total.kl_sum / total.n_heads : 0.0;
    const double out_mean = total.n_heads ? total.out_sum / total.n_heads : 0.0;
    std::printf("aggregate: queries=%ld query-heads=%ld attention KL mean=%.6f max=%.6f, "
                "output rel_l2 mean=%.6f max=%.6f, top1=%ld/%ld\n",
                queries_scored, total.n_heads, kl_mean, total.kl_max, out_mean, total.out_max,
                total.top1_ok, total.top1_tot);
    (void) queries_evaluated;
    const char * band = "proxy-NO-DATA";
    if (total.n_heads > 0) {
        band = "proxy-MARGINAL";
        if (kl_mean <= 0.005 && out_mean <= 0.03) band = "proxy-PASS";
        else if (kl_mean > 0.020 || out_mean > 0.10) band = "proxy-KILL";
    } else {
        std::printf("no scored queries in the capture (no Q rows or no visits); proxy band not applicable\n");
    }
    std::printf("stage0_proxy_band: %s (heuristic; binding gate is PC next-token marginal KLD <=0.006 / >0.010)\n", band);
    std::printf("VERDICT: PENDING-PC-CAPTURE\n");
    return 0;
}

void usage() {
    std::printf(
        "kvq-codec-eval - Stage 0 offline K2V1 codec tool\n"
        "  selftest [--dim N] [--rows N] [--seed N] [--threads N] [--max-queries N]\n"
        "  eval --capture FILE [--resident N] [--sinks N] [--tail N] [--chunk N]\n"
        "       [--max-queries N] [--avg-bits-k F] [--avg-bits-v F] [--v-gain]\n"
        "       [--threads N] [--limit-pos N]\n"
        "See CAPTURE_FORMAT.md.  Eval output is a PROXY, not the programme gate;\n"
        "its top-1 is the attention argmax row, NOT the next-token top-1.\n");
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        usage();
        return 2;
    }
    const std::string mode = argv[1];
    if (mode == "-h" || mode == "--help") {
        usage();
        return 0;
    }
    if (mode == "selftest") {
        int dim = 1024, rows = 8192, threads = 8, max_queries = 16;
        uint64_t seed = 12345;
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
            if (a == "--dim") dim = std::max(1, std::atoi(next().c_str()));
            else if (a == "--rows") rows = std::max(1, std::atoi(next().c_str()));
            else if (a == "--seed") seed = std::strtoull(next().c_str(), nullptr, 10);
            else if (a == "--threads") threads = std::max(1, std::atoi(next().c_str()));
            else if (a == "--max-queries") max_queries = std::max(1, std::atoi(next().c_str()));
            else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
        }
        return run_selftest(dim, rows, seed, threads, max_queries);
    }
    if (mode == "eval") {
        std::string capture;
        EvalOpts opt;
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
            if (a == "--capture") capture = next();
            else if (a == "--resident") opt.resident = std::max(0, std::atoi(next().c_str()));
            else if (a == "--sinks") opt.sinks = std::max(0, std::atoi(next().c_str()));
            else if (a == "--tail") opt.tail = std::max(0, std::atoi(next().c_str()));
            else if (a == "--chunk") opt.chunk = std::max(1, std::atoi(next().c_str()));
            else if (a == "--max-queries") opt.max_queries = std::max(1, std::atoi(next().c_str()));
            else if (a == "--avg-bits-k") opt.avg_k = static_cast<float>(std::atof(next().c_str()));
            else if (a == "--avg-bits-v") opt.avg_v = static_cast<float>(std::atof(next().c_str()));
            else if (a == "--v-gain") opt.v_gain = true;
            else if (a == "--threads") opt.threads = std::max(1, std::atoi(next().c_str()));
            else if (a == "--limit-pos") opt.limit_pos = std::max(0, std::atoi(next().c_str()));
            else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
        }
        if (capture.empty()) {
            std::fprintf(stderr, "eval needs --capture FILE\n");
            return 2;
        }
        return run_eval(capture, opt);
    }
    usage();
    return 2;
}
