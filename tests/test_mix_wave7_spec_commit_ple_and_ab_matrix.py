"""Wave 7 tests: direct PLE snapshot history advance, cached hot-path getenv & Ubuntu ROCm 10.2 Wave 1-7 A/B matrix."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
GLUE_HPP = REPO_ROOT / "engine" / "src" / "q4lite" / "q4_glue.hpp"
GLUE_CU = REPO_ROOT / "engine" / "src" / "q4lite" / "q4_glue.cu"
ENGINE_CU = REPO_ROOT / "engine" / "src" / "q4lite" / "q4_engine.cu"
AB_RUNNER = REPO_ROOT / "tools" / "UBUNTU-ROCM102-AB-MATRIX-RUNNER.sh"

sys.path.insert(0, str(REPO_ROOT / "tools"))
import ubuntu_rocm102_ab_judge as ab_judge  # noqa: E402


def _ref_ple_hist_advance(
    gvn: list[list[float]], hist_in: list[list[float]], n_keep: int, ch: int, H: int
) -> list[list[float]]:
    """Reference semantics of ple_hist_kernel(gvn, hist_in, hist_out, n_keep, ch, H)."""
    out = [[0.0] * H for _ in range(ch)]
    for c in range(ch):
        for k in range(H):
            p = n_keep + k - H
            out[c][k] = gvn[p][c] if p >= 0 else hist_in[c][H + p]
    return out


class TestWave7SpecCommitPleAndAbMatrix(unittest.TestCase):
    def test_ple_hist_advance_contracts(self) -> None:
        hpp = GLUE_HPP.read_text(encoding="utf-8")
        cu = GLUE_CU.read_text(encoding="utf-8")
        eng = ENGINE_CU.read_text(encoding="utf-8")

        self.assertIn("void ple_hist_advance(", hpp)
        self.assertIn("void ple_hist_advance(", cu)
        self.assertIn("gpu::ple_hist_advance(I.ple_gvn, I.ple_snap, I.ple_hist", eng)
        self.assertIn('env_starts_one("STRATA_Q4_SPEC_COMMIT_LEGACY_PLE")', eng)

    def test_cached_hotpath_getenv_in_q4_engine(self) -> None:
        eng = ENGINE_CU.read_text(encoding="utf-8")
        self.assertIn('static const bool one_stream_env = std::getenv("STRATA_Q4_ONE_STREAM") != nullptr;', eng)
        self.assertIn('static const bool attn_eager_env = std::getenv("STRATA_Q4_ATTN_EAGER") != nullptr;', eng)
        self.assertNotIn('!std::getenv("STRATA_Q4_NOFUSE")', eng)
        self.assertNotIn('!std::getenv("STRATA_Q4_ONE_STREAM")', eng)
        self.assertNotIn('!std::getenv("STRATA_Q4_ATTN_EAGER")', eng)

    def test_ple_hist_advance_parity_across_n_keep(self) -> None:
        ch = 8
        H = 6  # e.g. K=4, dil=2
        snap = [[float(c * 100 + k) for k in range(H)] for c in range(ch)]
        gvn = [[float(1000 + t * 10 + c) for c in range(ch)] for t in range(10)]
        for n_keep in (1, 2, 3, 5, 6, 8):
            # Legacy path: copy snap -> hist, then shift with gvn[0..n_keep-1]
            legacy_hist = [row[:] for row in snap]
            for t in range(n_keep):
                for c in range(ch):
                    legacy_hist[c] = legacy_hist[c][1:] + [gvn[t][c]]
            direct_hist = _ref_ple_hist_advance(gvn, snap, n_keep, ch, H)
            self.assertEqual(direct_hist, legacy_hist, f"mismatch at n_keep={n_keep}")

    def test_ubuntu_ab_runner_includes_wave1_to_wave7_opt_in_cases(self) -> None:
        syntax = subprocess.run(
            ["bash", "-n", str(AB_RUNNER)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

        dry = subprocess.run(
            ["bash", str(AB_RUNNER), "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(dry.returncode, 0, dry.stderr)
        expected_cases = [
            "baseline",
            "kernarg_scratch",
            "sdma_off",
            "sdma_on",
            "interrupt_off",
            "zen5_pcores_ple_ram",
            "rocm_overlay",
            "wave1_conv_tile",
            "wave2_bm64_split",
            "wave3_moe_vgpr128",
            "wave4_gpu_route_plan",
            "wave5_router_bf16_n",
            "wave7_eager_verify",
        ]
        for case in expected_cases:
            self.assertIn(f"case={case}", dry.stdout)

        # Judge integration smoke check with Wave opt-in cases
        mock_records = [
            {"case": "baseline", "decode_tok_s": 50.0, "prefill_tok_s": 500.0, "avg_power_w": 220.0, "zero_ssd_ok": True, "delta_kld": 0.0, "needle_pass": "3/3"},
            {"case": "wave5_router_bf16_n", "decode_tok_s": 52.5, "prefill_tok_s": 505.0, "avg_power_w": 220.0, "zero_ssd_ok": True, "delta_kld": 0.0, "needle_pass": "3/3"},
            {"case": "wave7_eager_verify", "decode_tok_s": 51.8, "prefill_tok_s": 500.0, "avg_power_w": 218.0, "zero_ssd_ok": True, "delta_kld": 0.0, "needle_pass": "3/3"},
        ]
        judgments = ab_judge.judge_records(mock_records)
        by_case = {j.case: j.verdict for j in judgments}
        self.assertEqual(by_case["baseline"], "BASELINE")
        self.assertEqual(by_case["wave5_router_bf16_n"], "ADOPT")
        self.assertEqual(by_case["wave7_eager_verify"], "ADOPT")


if __name__ == "__main__":
    unittest.main()
