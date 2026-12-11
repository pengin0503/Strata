#!/usr/bin/env python3
"""Wave 17 verification: Windows->Linux parity (pool.cpp SYS_futex + sched_yield,
gfx11_extra.hpp V7 Linux subset, SERVE-RX7800XT-LINUX.sh hard locks & tuned flags)
and modular fused_gr.cu 6-part split + hot-path std::getenv caching."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


class TestWave17LinuxParityAndFusedGrSplit(unittest.TestCase):
    def test_pool_linux_futex_and_split(self):
        pool_cpp = REPO / "engine/src/kernels/cpu/pool.cpp"
        pool_topo = REPO / "engine/src/kernels/cpu/pool_topology.inl"
        self.assertTrue(pool_cpp.exists())
        self.assertTrue(pool_topo.exists())

        src = pool_cpp.read_text(encoding="utf-8")
        topo = pool_topo.read_text(encoding="utf-8")
        self.assertLessEqual(pool_topo.stat().st_size, 56_000)

        self.assertIn('#include "pool_topology.inl"', src)
        self.assertIn("logical_cpu_layout()", topo)
        self.assertIn("detect_cpu_topology(", topo)

        # Linux SYS_futex zero-mutex fast_wake_ parity
        self.assertIn("#include <linux/futex.h>", src)
        self.assertIn("FUTEX_WAIT_PRIVATE", src)
        self.assertIn("FUTEX_WAKE_PRIVATE", src)
        self.assertIn("linux_futex_wait(&epoch_, seen);", src)
        self.assertIn("linux_futex_wake_all(&epoch_);", src)
        self.assertIn("#elif defined(__linux__)\n    fast_wake_ = fp_opt;", src)
        # Linux Stage-2 adaptive spin yield parity
        self.assertIn("::sched_yield();", src)

    def test_gfx11_extra_linux_v7_parity(self):
        hdr = (REPO / "engine/include/strata/core/gfx11_extra.hpp").read_text(encoding="utf-8")
        self.assertIn("Wave 17 Linux ROCm 10.2 parity", hdr)
        self.assertIn("HSA_ENABLE_SDMA_GPU_POLL", hdr)
        self.assertIn("HIP_FORCE_DEV_KERNARG", hdr)

    def test_serve_linux_launcher_parity_and_hard_locks(self):
        script = REPO / "tools/SERVE-RX7800XT-LINUX.sh"
        self.assertTrue(script.exists())
        res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"bash -n failed: {res.stderr}")

        res_tuned = subprocess.run(
            ["bash", str(script), "--profile", "256k-coding", "--tuned", "--dry-run"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_tuned.returncode, 0, f"tuned dry-run failed: {res_tuned.stderr}")
        out_t = res_tuned.stdout
        for k, v in [
            ("STRATA_HC_Q8", "0"),
            ("STRATA_KV_FP8", "0"),
            ("STRATA_ZEN5_FAST_POOL", "1"),
            ("STRATA_ZERO_SYNC_DECODE", "1"),
            ("STRATA_ZERO_COPY_MOE_MAILBOX", "1"),
            ("STRATA_DECODE_MEGA_FUSE", "1"),
            ("STRATA_Q4_CONV_TILE", "1"),
            ("STRATA_Q4_ROUTER_N", "1"),
            ("STRATA_Q4_EAGER_VERIFY_OPT", "1"),
            ("STRATA_MIX_MOE_DEDUP_VGPR128", "1"),
            ("STRATA_MIX_BM64_TEMPLATE_SPLIT", "1"),
            ("STRATA_MIX_PF_GPU_ROUTE_PLAN", "1"),
        ]:
            needle = f'"{k}": "{v}"'
            self.assertIn(needle, out_t, f"Missing {needle} in --tuned dry-run")

        res_base = subprocess.run(
            ["bash", str(script), "--baseline", "--dry-run"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_base.returncode, 0, f"baseline dry-run failed: {res_base.stderr}")
        out_b = res_base.stdout
        for k, v in [
            ("STRATA_HC_Q8", "0"),
            ("STRATA_KV_FP8", "0"),
            ("STRATA_ZEN5_FAST_POOL", "0"),
            ("STRATA_ZERO_SYNC_DECODE", "0"),
            ("STRATA_ZERO_COPY_MOE_MAILBOX", "0"),
            ("STRATA_DECODE_MEGA_FUSE", "0"),
            ("STRATA_MIX_PF_GPU_ROUTE_PLAN", "0"),
        ]:
            needle = f'"{k}": "{v}"'
            self.assertIn(needle, out_b, f"Missing {needle} in --baseline dry-run")

    def test_fused_gr_modular_split_and_env_caching(self):
        cuda_dir = REPO / "engine/src/kernels/cuda"
        parts = [
            "fused_gr.cu",
            "fused_gr_base.cuh",
            "fused_gr_split_amd.cuh",
            "fused_gr_q8_part1.cuh",
            "fused_gr_q8_part2.cuh",
            "fused_gr_persist.cuh",
        ]
        for name in parts:
            p = cuda_dir / name
            self.assertTrue(p.exists(), f"Missing {name}")
            self.assertLessEqual(p.stat().st_size, 56_000, f"{name} exceeds 56 KB cap")

        main_src = (cuda_dir / "fused_gr.cu").read_text(encoding="utf-8")
        for inc in parts[1:]:
            self.assertIn(f'#include "{inc}"', main_src)

        split_amd = (cuda_dir / "fused_gr_split_amd.cuh").read_text(encoding="utf-8")
        self.assertIn('static const int v = [] {\n        const char* e = std::getenv("STRATA_HC_SPLIT");', split_amd)
        self.assertIn('static const int fallback_v = [] {\n        const char* e = std::getenv("STRATA_HC_SPLIT");', main_src)
        self.assertIn('static const bool sm70 = [] { const char* v = std::getenv("STRATA_SM70_TABLE");', main_src)
        # STRATA_QFUSE_HC_LOCAL intentionally kept dynamic for gr_parity.cpp toggling
        self.assertIn('bool qfuse_hc_local() {\n    const char* e = std::getenv("STRATA_QFUSE_HC_LOCAL");', split_amd)

    def test_wave17_cpp_suite_asan_ubsan(self):
        cpp = REPO / "tests/test_mix_wave17_linux_parity_and_fused_gr_split.cpp"
        with tempfile.TemporaryDirectory() as td:
            bin_path = os.path.join(td, "wave17_cpp_test")
            cmd = [
                "g++",
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined",
                f"-I{REPO / 'engine/include'}",
                str(cpp),
                "-pthread",
                "-o",
                bin_path,
            ]
            c = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(c.returncode, 0, f"Compile failed:\n{c.stderr}")
            r = subprocess.run([bin_path], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"Run failed:\n{r.stdout}\n{r.stderr}")
            self.assertIn("OK", r.stdout)


if __name__ == "__main__":
    unittest.main()
