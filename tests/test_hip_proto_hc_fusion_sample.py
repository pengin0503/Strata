#!/usr/bin/env python3
"""Hardware-free verification for hc_fusion_wave32_sample_gfx1101.cuh."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
HEADER_PATH = ROOT / "tools" / "patches" / "hip_prototypes" / "hc_fusion_wave32_sample_gfx1101.cuh"


def _load_roofline_auditor():
    for path in (
        ROOT / "tools" / "audit_rdna3_roofline.py",
        Path("/tmp/strata_r31_stage/tools/audit_rdna3_roofline.py"),
    ):
        if path.is_file():
            spec = importlib.util.spec_from_file_location("audit_rdna3_roofline", path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError("audit_rdna3_roofline.py not found")


def _run_compiled(exe: Path) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    except PermissionError:
        if hasattr(os, "memfd_create"):
            fd = os.memfd_create(exe.name)
            try:
                os.write(fd, exe.read_bytes())
                return subprocess.run(
                    [f"/proc/{os.getpid()}/fd/{fd}"],
                    capture_output=True, text=True, check=False, pass_fds=(fd,),
                )
            finally:
                os.close(fd)
        raise


HOST_TEST_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <set>
#include <vector>
#include "hc_fusion_wave32_sample_gfx1101.cuh"

static_assert(STRATA_RX7800XT_HC_FUSION_SAMPLE == 0, "Prototype must default OFF");
static_assert(STRATA_HC_Q8 == 0, "STRATA_HC_Q8 must remain 0 on gfx1101");
using namespace strata::gfx1101;

static float test_hc4_fusion_vs_unfused_fp32() {
    constexpr int T = 4, D = 256;
    constexpr float eps = 1e-6f;
    std::vector<float> x(T * kHcStreams * D), f_out(T * D), w1(D), w2(D);
    for (int i = 0; i < static_cast<int>(x.size()); ++i) x[i] = std::sin(0.13f * (i + 1)) * 0.75f;
    for (int i = 0; i < static_cast<int>(f_out.size()); ++i) f_out[i] = std::cos(0.19f * (i + 1)) * 0.5f;
    for (int d = 0; d < D; ++d) {
        w1[d] = 0.8f + 0.4f * std::sin(0.07f * d);
        w2[d] = 0.9f + 0.3f * std::cos(0.05f * d);
    }
    Hc4Coeffs c{
        {0.40f, 0.25f, 0.20f, 0.15f}, {0.55f, 0.35f, 0.65f, 0.45f},
        {0.70f, 0.10f, 0.10f, 0.10f, 0.12f, 0.68f, 0.10f, 0.10f,
         0.08f, 0.12f, 0.70f, 0.10f, 0.10f, 0.10f, 0.10f, 0.70f},
    };
    const float next_h_pre[4] = {0.15f, 0.35f, 0.30f, 0.20f};
    std::vector<float> y_fused(T * D), xn_fused(T * kHcStreams * D), ep_fused(T * D);
    hc4_launch1_pre_rmsnorm_host(x.data(), c, w1.data(), y_fused.data(), T, D, eps);
    hc4_launch2_post_res_mix_host(
        x.data(), f_out.data(), c, xn_fused.data(), T, D, next_h_pre, w2.data(), ep_fused.data(), eps);

    float max_err = 0.0f;
    for (int t = 0; t < T; ++t) {
        std::vector<double> pre(D), ep_in(D);
        double sq1 = 0.0, sq2 = 0.0;
        for (int d = 0; d < D; ++d) {
            double a = 0.0;
            for (int s = 0; s < kHcStreams; ++s) a += double(c.h_pre[s]) * x[(t * kHcStreams + s) * D + d];
            pre[d] = a; sq1 += a * a;
        }
        const double inv1 = 1.0 / std::sqrt(sq1 / D + eps);
        for (int d = 0; d < D; ++d) max_err = std::max(max_err, std::fabs(y_fused[t * D + d] - float(pre[d] * inv1 * w1[d])));
        for (int d = 0; d < D; ++d) {
            double col = 0.0;
            for (int j = 0; j < kHcStreams; ++j) {
                double m = double(c.h_post[j]) * f_out[t * D + d];
                for (int i = 0; i < kHcStreams; ++i) m += double(c.h_res[j * kHcStreams + i]) * x[(t * kHcStreams + i) * D + d];
                max_err = std::max(max_err, std::fabs(xn_fused[(t * kHcStreams + j) * D + d] - float(m)));
                col += double(next_h_pre[j]) * m;
            }
            ep_in[d] = col; sq2 += col * col;
        }
        const double inv2 = 1.0 / std::sqrt(sq2 / D + eps);
        for (int d = 0; d < D; ++d) max_err = std::max(max_err, std::fabs(ep_fused[t * D + d] - float(ep_in[d] * inv2 * w2[d])));
    }
    return max_err;
}

static bool test_wave32_sampler_invariants() {
    const std::vector<float> logits = {
        -2.0f, 1.4f, -1.5f, 2.3f, -3.0f, -0.5f, 0.2f, 2.9f,
        -1.0f, 0.6f, -2.5f, 1.9f, -0.8f, 0.9f, -1.2f, -0.1f,
    };
    const int V = static_cast<int>(logits.size());
    for (uint64_t step = 0; step < 8; ++step) {
        if (wave32_dpp_sample_host(logits.data(), V, SampleParams{0.0f, 0, 1.0f, 0.0f, 42ULL, step}).token_id != 7) return false;
    }
    const std::set<int32_t> top3 = {7, 3, 11};
    std::set<int32_t> seen;
    for (uint64_t step = 0; step < 128; ++step) {
        const int32_t tok = wave32_dpp_sample_host(logits.data(), V, SampleParams{0.9f, 3, 1.0f, 0.0f, 12345ULL, step}).token_id;
        if (!top3.count(tok)) return false;
        seen.insert(tok);
    }
    if (seen.size() < 2) return false;
    std::vector<double> probs(V), p_t1(V);
    double sum_e = 0.0, sum_t1 = 0.0;
    for (int i = 0; i < V; ++i) {
        probs[i] = std::exp((logits[i] - 2.9) / 0.8); sum_e += probs[i];
        p_t1[i] = std::exp(logits[i] - 2.9); sum_t1 += p_t1[i];
    }
    std::vector<int> ord(V);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return probs[a] > probs[b]; });
    std::set<int32_t> nucleus;
    double cum = 0.0;
    for (int idx : ord) { nucleus.insert(idx); cum += probs[idx] / sum_e; if (cum >= 0.65) break; }
    const double p_max = 1.0 / sum_t1;
    for (uint64_t step = 0; step < 128; ++step) {
        if (!nucleus.count(wave32_dpp_sample_host(logits.data(), V, SampleParams{0.8f, 0, 0.65f, 0.0f, 7777ULL, step}).token_id)) return false;
        const int32_t tok = wave32_dpp_sample_host(logits.data(), V, SampleParams{1.0f, 0, 1.0f, 0.35f, 9999ULL, step}).token_id;
        if ((p_t1[tok] / sum_t1) + 1e-6 < 0.35 * p_max) return false;
    }
    const SampleParams det{0.85f, 5, 0.90f, 0.05f, 0xCAFEBABEULL, 19ULL};
    const SampleResult a = wave32_dpp_sample_host(logits.data(), V, det);
    const SampleResult b = wave32_dpp_sample_host(logits.data(), V, det);
    return a.token_id == b.token_id && std::fabs(a.token_prob - b.token_prob) <= 1e-7f;
}

int main() {
    const float err = test_hc4_fusion_vs_unfused_fp32();
    std::cout << "HC4_MAX_ABS_ERR=" << err << "\n";
    if (!(err < 1e-5f)) return 1;
    if (!test_wave32_sampler_invariants()) return 2;
    std::cout << "PASS_ALL\n";
    return 0;
}
"""


class TestHipProtoHcFusionSample(unittest.TestCase):
    def test_static_roofline_audit_zero_p0(self) -> None:
        self.assertTrue(HEADER_PATH.is_file(), f"Missing header: {HEADER_PATH}")
        auditor = _load_roofline_auditor()
        report = auditor.audit_paths([HEADER_PATH])
        self.assertEqual(report["files_scanned"], 1)
        self.assertEqual(report["counts"]["P0"], 0, f"P0 hazards: {report['findings']}")
        self.assertEqual(report["counts"]["P1"], 0, f"P1 hazards: {report['findings']}")

    def test_cpp20_host_hc4_and_wave32_sampler(self) -> None:
        with tempfile.TemporaryDirectory(prefix="strata_hc_sample_") as tmpdir:
            tmp = Path(tmpdir)
            src, exe = tmp / "host_test.cpp", tmp / "host_test"
            src.write_text(HOST_TEST_CPP, encoding="utf-8")
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                 f"-I{HEADER_PATH.parent}", str(src), "-o", str(exe)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(comp.returncode, 0, f"g++ compile failed:\n{comp.stderr}")
            run = _run_compiled(exe)
            self.assertEqual(run.returncode, 0, f"Host test failed:\n{run.stdout}\n{run.stderr}")
            self.assertIn("PASS_ALL", run.stdout)

    def test_hc_q8_guard_rejects_q8_enable(self) -> None:
        with tempfile.TemporaryDirectory(prefix="strata_hc_q8_guard_") as tmpdir:
            tmp = Path(tmpdir)
            src = tmp / "q8_guard.cpp"
            src.write_text('#include "hc_fusion_wave32_sample_gfx1101.cuh"\nint main(){return 0;}\n', encoding="utf-8")
            res = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-DSTRATA_HC_Q8=1",
                 f"-I{HEADER_PATH.parent}", str(src), "-o", str(tmp / "q8_guard")],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(res.returncode, 0, "Expected compile error when STRATA_HC_Q8=1")


if __name__ == "__main__":
    unittest.main()
