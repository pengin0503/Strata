#!/usr/bin/env python3
"""Wave 15 hardware-free verification:
- Wave 15a: Event-guarded zero-sync want_next==false pipelining in MixRuntime::step
  and MixMtpDrafter::step (with STRATA_MIX_EAGER_STEP_SYNC / STRATA_MTP_NOHEAD_SYNC
  kill-switches and safe teardown).
- Wave 15b: Cached std::getenv in hot CUDA/HIP kernel dispatch paths
  (rdna_mmvq.cu, elementwise.cu, router_top10.cu).
"""

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestWave15AsyncStepAndEnvCache(unittest.TestCase):
    def test_wave15a_mix_runtime_event_guarded_step(self) -> None:
        src = (ROOT / "engine/src/mix/mix_main.cpp").read_text(encoding="utf-8")
        # Member declarations and init/destroy
        self.assertIn("hipEvent_t ev_step_h2d = nullptr;", src)
        self.assertIn("bool step_h2d_inflight = false;", src)
        self.assertIn('hipEventCreateWithFlags(&ev_step_h2d, hipEventDisableTiming)', src)
        self.assertIn("if (ev_step_h2d) (void)hipEventDestroy(ev_step_h2d);", src)

        # verify_step and step wait on ev_step_h2d before overwriting pinned buffers
        self.assertIn('hipEventSynchronize(ev_step_h2d), "verify wait step h2d"', src)
        self.assertIn('hipEventSynchronize(ev_step_h2d), "step wait prev h2d"', src)

        # Event record + kill-switch + conditional stream sync on !want_next
        self.assertIn('std::getenv("STRATA_MIX_EAGER_STEP_SYNC")', src)
        self.assertIn('hipEventRecord(ev_step_h2d, stream), "step record h2d"', src)
        self.assertIn("if (eager_step_sync || !ev_step_h2d)", src)

        # Destructor drains stream if inflight
        dtor_idx = src.index("~MixRuntime()")
        dtor_body = src[dtor_idx : dtor_idx + 800]
        self.assertIn("if (step_h2d_inflight && stream)", dtor_body)
        self.assertIn("hipStreamSynchronize(stream)", dtor_body)

    def test_wave15a_mtp_drafter_event_guarded_step(self) -> None:
        src = (ROOT / "engine/src/mix/mix_mtp_drafter.hpp").read_text(encoding="utf-8")
        # Member declarations and init/destroy
        self.assertIn("hipEvent_t ev_emb_h2d = nullptr;", src)
        self.assertIn("bool emb_h2d_inflight = false;", src)
        self.assertIn('hipEventCreateWithFlags(&ev_emb_h2d, hipEventDisableTiming)', src)
        self.assertIn("if (ev_emb_h2d) (void)hipEventDestroy(ev_emb_h2d);", src)

        # Wait before writing h_embed_pinned, record before graph capture, conditional stream sync
        self.assertIn('hipEventSynchronize(ev_emb_h2d), "mtp wait prev emb h2d"', src)
        self.assertIn('std::getenv("STRATA_MTP_NOHEAD_SYNC")', src)
        rec_pos = src.index('hipEventRecord(ev_emb_h2d, stream), "mtp record emb h2d"')
        cap_pos = src.index('hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "mtp cgraph begin"')
        self.assertLess(rec_pos, cap_pos, "hipEventRecord must occur before any hipStreamBeginCapture")
        self.assertIn("if (nohead_force_sync || !ev_emb_h2d)", src)

        # Destructor drains stream if inflight
        dtor_idx = src.index("~MixMtpDrafter()")
        dtor_body = src[dtor_idx : dtor_idx + 600]
        self.assertIn("if (emb_h2d_inflight && stream)", dtor_body)
        self.assertIn("hipStreamSynchronize(stream)", dtor_body)

    def test_wave15b_hot_kernel_getenv_cached(self) -> None:
        # 1. rdna_mmvq.cu: STRATA_RDNA_KQ_ALL cached in static const bool
        mmvq = (ROOT / "engine/src/kernels/cuda/rdna_mmvq.cu").read_text(encoding="utf-8")
        self.assertIn('static const bool kq_all = (std::getenv("STRATA_RDNA_KQ_ALL") != nullptr);', mmvq)
        self.assertNotIn('&& std::getenv("STRATA_RDNA_KQ_ALL") == nullptr', mmvq)

        # 2. elementwise.cu: STRATA_MTP_MULTI_COPY cached
        ew = (ROOT / "engine/src/kernels/cuda/elementwise.cu").read_text(encoding="utf-8")
        self.assertIn('static const bool multi_on = [] {', ew)
        self.assertIn('std::getenv("STRATA_MTP_MULTI_COPY")', ew)

        # 3. router_top10.cu: STRATA_ROUTER_BLOCK cached
        rt10 = (ROOT / "engine/src/kernels/cuda/router_top10.cu").read_text(encoding="utf-8")
        self.assertIn('static const bool router_block = (std::getenv("STRATA_ROUTER_BLOCK") != nullptr);', rt10)
        self.assertNotIn('&& !std::getenv("STRATA_ROUTER_BLOCK")', rt10)

    def test_wave15a_cpp20_asan_ubsan_behavior(self) -> None:
        cpp = ROOT / "tests/test_mix_wave15_async_step_and_env_cache.cpp"
        self.assertTrue(cpp.is_file())
        with tempfile.TemporaryDirectory() as td:
            exe = os.path.join(td, "wave15_test")
            cmd = [
                "g++",
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined",
                str(cpp),
                "-o",
                exe,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"Compile failed:\n{res.stderr}")
            run = subprocess.run([exe], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, f"Test failed:\n{run.stderr}\n{run.stdout}")
            self.assertIn("ALL PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()
