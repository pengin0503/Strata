#!/usr/bin/env python3
"""Hardware-free tests for qsa_udot8_fa_gfx1101.cuh (RX 7800 XT / gfx1101)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
HEADER_PATH = REPO_ROOT / "tools" / "patches" / "hip_prototypes" / "qsa_udot8_fa_gfx1101.cuh"


def _resolve_audit_script() -> Path:
    for path in (
        REPO_ROOT / "tools" / "audit_rdna3_roofline.py",
        Path("/tmp/strata_r31_stage/tools/audit_rdna3_roofline.py"),
    ):
        if path.is_file():
            return path
    raise FileNotFoundError("tools/audit_rdna3_roofline.py not found")


def _exec_temp_root() -> str | None:
    var_tmp = Path("/var/tmp")
    if var_tmp.is_dir() and os.access(var_tmp, os.W_OK | os.X_OK):
        return str(var_tmp)
    return None


CPP_HARNESS = textwrap.dedent(
    r"""
    #include <cmath>
    #include <cstdint>
    #include <iostream>
    #include <limits>
    #include <random>
    #include <vector>
    #include "qsa_udot8_fa_gfx1101.cuh"

    using namespace strata::gfx1101::qsa_udot8;

    static bool check_dot(const std::vector<int8_t>& q, const std::vector<int8_t>& k) {
        const int dim = static_cast<int>(q.size());
        int32_t ref = 0;
        for (int i = 0; i < dim; ++i) ref += int32_t(q[i]) * int32_t(k[i]);
        std::vector<uint32_t> uq(dim / 8), uk(dim / 8);
        const uint32_t suq = pack_s4_vector_biased8(q.data(), uq.data(), dim);
        const uint32_t suk = pack_s4_vector_biased8(k.data(), uk.data(), dim);
        const int32_t g1 = dot_s4_exact_udot8(uq.data(), uk.data(), dim, suq, suk);
        const int32_t g2 = dot_s4_exact_udot8(uq.data(), uk.data(), dim);
        return (g1 == ref) && (g2 == ref);
    }

    static bool check_flash_attn(int seq_len, int dim, uint32_t seed, float& max_err) {
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> s4(-8, 7);
        std::uniform_real_distribution<float> sc(0.05f, 0.35f);
        const int nw = dim / 8;

        std::vector<int8_t> q(dim), k(seq_len * dim), v(seq_len * dim);
        for (int i = 0; i < dim; ++i) q[i] = int8_t(s4(rng));
        const float q_scale = sc(rng);
        std::vector<uint32_t> qp(nw), kp(seq_len * nw), vp(seq_len * nw), ksum(seq_len);
        std::vector<float> ks(seq_len), vs(seq_len);
        const uint32_t suq = pack_s4_vector_biased8(q.data(), qp.data(), dim);

        for (int t = 0; t < seq_len; ++t) {
            for (int d = 0; d < dim; ++d) {
                k[t * dim + d] = int8_t(s4(rng));
                v[t * dim + d] = int8_t(s4(rng));
            }
            ks[t] = sc(rng);
            vs[t] = sc(rng);
            ksum[t] = pack_s4_vector_biased8(k.data() + t * dim, kp.data() + t * nw, dim);
            pack_s4_vector_biased8(v.data() + t * dim, vp.data() + t * nw, dim);
        }

        const float inv_sd = 1.0f / std::sqrt(float(dim));
        std::vector<double> scores(seq_len);
        double max_s = -std::numeric_limits<double>::infinity();
        for (int t = 0; t < seq_len; ++t) {
            double dot = 0.0;
            for (int d = 0; d < dim; ++d)
                dot += (double(q[d]) * q_scale) * (double(k[t * dim + d]) * ks[t]);
            scores[t] = dot * double(inv_sd);
            if (scores[t] > max_s) max_s = scores[t];
        }
        double sum_e = 0.0;
        std::vector<double> probs(seq_len);
        for (int t = 0; t < seq_len; ++t) { probs[t] = std::exp(scores[t] - max_s); sum_e += probs[t]; }

        std::vector<float> ref(dim, 0.0f), got(dim, 0.0f);
        for (int d = 0; d < dim; ++d) {
            double acc = 0.0;
            for (int t = 0; t < seq_len; ++t)
                acc += (probs[t] / sum_e) * (double(v[t * dim + d]) * vs[t]);
            ref[d] = float(acc);
        }

        qsa_udot8_flash_attn_host(qp.data(), q_scale, suq, kp.data(), ks.data(), ksum.data(),
                                  vp.data(), vs.data(), got.data(), seq_len, dim, inv_sd);
        max_err = 0.0f;
        for (int d = 0; d < dim; ++d) max_err = std::max(max_err, std::fabs(got[d] - ref[d]));
        return max_err < 1e-4f;
    }

    int main() {
        static_assert(STRATA_RX7800XT_QSA_UDOT8_FA == 0, "Default must be OFF");
        constexpr int D = 256;
        std::vector<int8_t> neg8(D, -8), pos7(D, 7), zero(D, 0), altA(D), altB(D);
        for (int i = 0; i < D; ++i) { altA[i] = (i & 1) ? 7 : -8; altB[i] = (i & 1) ? -8 : 7; }
        if (!check_dot(neg8, neg8) || !check_dot(neg8, pos7) || !check_dot(pos7, pos7) ||
            !check_dot(zero, neg8) || !check_dot(altA, altB)) return 1;

        std::mt19937 rng(78001101u);
        std::uniform_int_distribution<int> s4(-8, 7);
        std::vector<int8_t> q(D), k(D);
        for (int t = 0; t < 1200; ++t) {
            for (int i = 0; i < D; ++i) { q[i] = int8_t(s4(rng)); k[i] = int8_t(s4(rng)); }
            if (!check_dot(q, k)) return 2;
        }

        float lanes[kWaveSize], exp_sum = 0.0f;
        for (int i = 0; i < kWaveSize; ++i) { lanes[i] = float(i + 1) * 0.25f; exp_sum += lanes[i]; }
        if (std::fabs(host_wave32_reduce_sum(lanes) - exp_sum) > 1e-6f) return 3;

        float worst = 0.0f;
        uint32_t seed = 42u;
        for (int d : {128, 256}) {
            for (int s : {17, 32, 64, 128, 257}) {
                float err = 0.0f;
                if (!check_flash_attn(s, d, seed++, err)) return 4;
                worst = std::max(worst, err);
            }
        }
        std::cout << "PASS dot_trials=1205 worst_fa_max_abs_err=" << worst << "\n";
        return 0;
    }
    """
)


class TestHipProtoQsaUdot8(unittest.TestCase):
    def test_01_static_rdna3_roofline_audit_zero_p0(self) -> None:
        self.assertTrue(HEADER_PATH.is_file(), f"Missing header: {HEADER_PATH}")
        proc = subprocess.run(
            [sys.executable, str(_resolve_audit_script()), "--json",
             "--audit", str(HEADER_PATH), "--fail-on", "P0"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        sa = json.loads(proc.stdout)["static_audit"]
        self.assertEqual(sa["files_scanned"], 1)
        self.assertEqual(sa["counts"]["P0"], 0, f"P0 findings: {sa['findings']}")
        self.assertEqual(sa["counts"]["P1"], 0, f"P1 findings: {sa['findings']}")
        self.assertEqual(sa["counts"]["P2"], 0, f"P2 findings: {sa['findings']}")

    def test_02_gfx1101_hygiene_and_opt_in_default(self) -> None:
        src = HEADER_PATH.read_text(encoding="utf-8")
        self.assertRegex(src, r"#ifndef\s+STRATA_RX7800XT_QSA_UDOT8_FA")
        self.assertRegex(src, r"#define\s+STRATA_RX7800XT_QSA_UDOT8_FA\s+0\b")
        self.assertIn("__builtin_amdgcn_udot8", src)
        self.assertIn("host_udot8", src)
        self.assertIn("__shared__ __align__(16)", src)
        for pat in (
            r"\bv_dot8_i32_i4\b", r"\b__builtin_amdgcn_sdot8\b", r"\bSTRATA_KV_FP8\s*=\s*1\b",
            r"\bhipGraph", r"\b__builtin_nontemporal_load\b", r"\bslc\s*[:=]\s*1\b",
            r"\bglobal_load_lds\b", r"-mwavefrontsize64\b", r"\bSTRATA_HC_Q8\s*=\s*1\b",
        ):
            self.assertIsNone(re.search(pat, src), f"Forbidden token matched: {pat}")

    def test_03_cpp20_host_udot8_bit_exact_and_flash_attention(self) -> None:
        with tempfile.TemporaryDirectory(prefix="qsa_udot8_", dir=_exec_temp_root()) as tmp:
            cpp = Path(tmp) / "test_qsa_udot8.cpp"
            exe = Path(tmp) / "test_qsa_udot8"
            cpp.write_text(CPP_HARNESS, encoding="utf-8")
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                 f"-I{HEADER_PATH.parent}", str(cpp), "-o", str(exe)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(comp.returncode, 0, comp.stdout + comp.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("PASS dot_trials=1205", run.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
