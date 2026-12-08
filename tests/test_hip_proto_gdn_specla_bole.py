#!/usr/bin/env python3
"""Unit tests for the SpecLA/Bole GDN zero-copy rollback HIP/C++20 prototype."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
HEADER_PATH = REPO_ROOT / "tools" / "patches" / "hip_prototypes" / "gdn_specla_bole_gfx1101.cuh"
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import audit_rdna3_roofline as roofline_audit  # noqa: E402

CPP_DEFAULT_OFF_TEST = r"""
#include "gdn_specla_bole_gfx1101.cuh"
static_assert(STRATA_RX7800XT_GDN_SPECLA_BOLE == 0, "Must default to OFF (0)");
int main() {
    return strata::gdn_specla::compute_vram_footprint().meets_budget ? 0 : 1;
}
"""

CPP_HOST_HARNESS = r"""
#include "gdn_specla_bole_gfx1101.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

using namespace strata::gdn_specla;

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<double>::infinity();
        }
        double d = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > m) m = d;
    }
    return m;
}

int main() {
    constexpr uint32_t d_v = GdnConfig::kHeadDimV, d_k = GdnConfig::kHeadDimK;
    constexpr uint32_t k_max = GdnConfig::kMaxSpecSteps, v_head = 5;
    constexpr uint32_t k_head = v_head / GdnConfig::kHeadsPerKeyGroup;
    constexpr VramFootprintReport vram = compute_vram_footprint();

    std::mt19937 rng(20260803u);
    std::uniform_real_distribution<float> ds(-0.5f, 0.5f), dk(-0.15f, 0.15f);
    std::uniform_real_distribution<float> da(0.65f, 0.98f), db(0.05f, 0.35f);

    std::vector<float> s0(d_v * d_k);
    for (float& x : s0) x = ds(rng);
    std::vector<std::vector<float>> ks(k_max, std::vector<float>(d_k));
    std::vector<std::vector<float>> vs(k_max, std::vector<float>(d_v));
    std::vector<float> alphas(k_max), betas(k_max);
    for (uint32_t t = 0; t < k_max; ++t) {
        for (float& x : ks[t]) x = dk(rng);
        for (float& x : vs[t]) x = ds(rng);
        alphas[t] = da(rng);
        betas[t]  = db(rng);
    }

    // Build ground-truth states S_0..S_5 and compact factor ring
    std::vector<std::vector<float>> gt(k_max + 1);
    gt[0] = s0;
    std::vector<LayerStepFactors> ring(k_max);
    std::vector<float> s_work = s0;
    for (uint32_t t = 0; t < k_max; ++t) {
        ring[t].meta[v_head] = gdn_forward_step_inplace(
            s_work.data(), ks[t].data(), vs[t].data(), alphas[t], betas[t],
            ring[t].k[k_head], ring[t].delta_v[v_head], d_v, d_k);
        gt[t + 1] = s_work;
    }

    // Verify exact in-place rollback across all partial acceptances: 0..5
    double worst_err = 0.0, per_acc[k_max + 1]{};
    bool all_ok = true;
    for (uint32_t acc = 0; acc <= k_max; ++acc) {
        std::vector<float> s_rb = gt[k_max];
        if (gdn_rollback_speculative_head(s_rb.data(), ring.data(), v_head, k_max, acc, d_v, d_k)
            != RollbackStatus::kOk) all_ok = false;
        per_acc[acc] = max_abs_diff(s_rb, gt[acc]);
        if (per_acc[acc] > worst_err) worst_err = per_acc[acc];
    }

    // Numerical stability guard: small alpha_t clamped vs fallback-required
    std::vector<float> s_clamp = s0;
    LayerStepFactors f_clamp{};
    f_clamp.meta[v_head] = gdn_forward_step_inplace(
        s_clamp.data(), ks[0].data(), vs[0].data(), 1e-7f, betas[0],
        f_clamp.k[k_head], f_clamp.delta_v[v_head], d_v, d_k, true);
    bool clamped_flag = (f_clamp.meta[v_head].flags & kFactorFlagAlphaClamped) != 0u;
    auto st_clamp = gdn_rollback_speculative_head(s_clamp.data(), &f_clamp, v_head, 1u, 0u, d_v, d_k);
    double clamp_err = max_abs_diff(s_clamp, s0);

    std::vector<float> s_fb = s0;
    LayerStepFactors f_fb{};
    f_fb.meta[v_head] = gdn_forward_step_inplace(
        s_fb.data(), ks[0].data(), vs[0].data(), 1e-7f, betas[0],
        f_fb.k[k_head], f_fb.delta_v[v_head], d_v, d_k, false);
    bool unsafe_flag = (f_fb.meta[v_head].flags & kFactorFlagUnsafeAlpha) != 0u;
    auto st_fb = gdn_rollback_speculative_head(s_fb.data(), &f_fb, v_head, 1u, 0u, d_v, d_k);
    bool nan_unsafe = (make_step_meta(std::numeric_limits<float>::quiet_NaN(), 0.1f, false).flags
                       & kFactorFlagUnsafeAlpha) != 0u;

    std::printf(
        "{\"all_ok\":%s,\"worst_err\":%.12e,"
        "\"per_acc_err\":[%.12e,%.12e,%.12e,%.12e,%.12e,%.12e],"
        "\"clamped_flag\":%s,\"st_clamp\":%u,\"clamp_err\":%.12e,"
        "\"unsafe_flag\":%s,\"st_fb\":%u,\"nan_unsafe\":%s,"
        "\"compact_bytes\":%zu,\"compact_mib\":%.6f,"
        "\"freed_mib\":%.6f,\"meets_budget\":%s}\n",
        all_ok ? "true" : "false", worst_err,
        per_acc[0], per_acc[1], per_acc[2], per_acc[3], per_acc[4], per_acc[5],
        clamped_flag ? "true" : "false", static_cast<unsigned>(st_clamp), clamp_err,
        unsafe_flag ? "true" : "false", static_cast<unsigned>(st_fb),
        nan_unsafe ? "true" : "false",
        vram.total_compact_bytes, vram.total_compact_mib,
        vram.vram_freed_mib, vram.meets_budget ? "true" : "false");
    return 0;
}
"""


def _pick_exec_temp_root() -> str | None:
    """Return a writable temp root without noexec (falls back to /var/tmp on hardened Linux)."""
    candidates = [os.environ.get("TMPDIR"), tempfile.gettempdir(), "/var/tmp"]
    for cand in candidates:
        if not cand or not os.path.isdir(cand) or not os.access(cand, os.W_OK):
            continue
        if sys.platform.startswith("linux") and os.path.exists("/proc/mounts"):
            resolved = os.path.realpath(cand)
            best_mp, best_opts = "", ""
            with open("/proc/mounts", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) >= 4 and (resolved == parts[1] or resolved.startswith(parts[1].rstrip("/") + "/")):
                        if len(parts[1]) > len(best_mp):
                            best_mp, best_opts = parts[1], parts[3]
            if "noexec" in best_opts.split(","):
                continue
        return cand
    return None


class TestHipProtoGdnSpecLaBole(unittest.TestCase):
    def test_static_roofline_audit_zero_p0(self) -> None:
        self.assertTrue(HEADER_PATH.is_file(), f"Missing header: {HEADER_PATH}")
        result = roofline_audit.audit_paths([HEADER_PATH])
        self.assertEqual(result["files_scanned"], 1)
        self.assertEqual(result["counts"]["P0"], 0, f"P0 findings: {result['findings']}")
        self.assertEqual(result["counts"]["P1"], 0, f"P1 findings: {result['findings']}")
        self.assertEqual(result["counts"]["P2"], 0, f"P2 findings: {result['findings']}")

    def test_cpp20_default_off_and_runtime_rollback(self) -> None:
        compiler = shutil.which("g++")
        self.assertIsNotNone(compiler, "g++ is required for C++20 host verification")
        inc_dir = str(HEADER_PATH.parent)

        with tempfile.TemporaryDirectory(prefix="gdn_specla_", dir=_pick_exec_temp_root()) as tmp:
            tmp_path = Path(tmp)
            off_src, off_bin = tmp_path / "off.cpp", tmp_path / "off_bin"
            off_src.write_text(CPP_DEFAULT_OFF_TEST, encoding="utf-8")
            subprocess.run(
                [compiler, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                 f"-I{inc_dir}", str(off_src), "-o", str(off_bin)],
                check=True, capture_output=True, text=True,
            )
            subprocess.run([str(off_bin)], check=True, capture_output=True, text=True)

            src, exe = tmp_path / "harness.cpp", tmp_path / "harness_bin"
            src.write_text(CPP_HOST_HARNESS, encoding="utf-8")
            subprocess.run(
                [compiler, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-DSTRATA_RX7800XT_GDN_SPECLA_BOLE=1",
                 f"-I{inc_dir}", str(src), "-o", str(exe)],
                check=True, capture_output=True, text=True,
            )
            proc = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
            data = json.loads(proc.stdout.strip())

        self.assertTrue(data["all_ok"])
        self.assertLess(data["worst_err"], 1e-5, f"Rollback error too high: {data['per_acc_err']}")
        for acc, err in enumerate(data["per_acc_err"]):
            self.assertLess(err, 1e-5, f"accepted={acc} exceeded 1e-5: {err}")
        self.assertTrue(data["clamped_flag"])
        self.assertEqual(data["st_clamp"], 0)
        self.assertLess(data["clamp_err"], 1e-5)
        self.assertTrue(data["unsafe_flag"])
        self.assertEqual(data["st_fb"], 1)  # RollbackStatus::kFallbackRequired
        self.assertTrue(data["nan_unsafe"])
        self.assertLessEqual(data["compact_mib"], 4.0)
        self.assertGreaterEqual(data["freed_mib"], 114.0)
        self.assertTrue(data["meets_budget"])


if __name__ == "__main__":
    unittest.main()
