# SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
# SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later

import os
import pathlib
import subprocess
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
MIX_MAIN = REPO_ROOT / "engine" / "src" / "mix" / "mix_main.cpp"
Q4_LOOP_HPP = REPO_ROOT / "engine" / "src" / "q4lite" / "q4_loop.hpp"
Q4_LOOP_CU = REPO_ROOT / "engine" / "src" / "q4lite" / "q4_loop.cu"
Q4_ELASTIC_CU = REPO_ROOT / "engine" / "src" / "q4lite" / "q4_elastic.cu"
CPP_TEST = REPO_ROOT / "tests" / "test_mix_wave14_prefill_dma_loop_elastic.cpp"


class TestMixWave14PrefillDmaLoopElastic(unittest.TestCase):
    def test_wave14a_prefill_coalesced_dma_and_async_rctr(self):
        src = MIX_MAIN.read_text(encoding="utf-8")
        pf_start = src.index("void prefill_chunks(")
        pf_end = src.index("~MixRuntime()", pf_start)
        pf = src[pf_start:pf_end]

        # Async rctr memset instead of default-stream sync hipMemset
        self.assertIn("hipMemsetAsync(p_rctr, 0, C * sizeof(unsigned int), stream)", pf)
        self.assertNotIn("hipMemset(p_rctr,", pf)

        # Coalesced D2H and H2D buffers
        self.assertIn("uint32_t* p_route_d2h = nullptr;", pf)
        self.assertIn("uint8_t* p_moe_meta = nullptr;", pf)
        self.assertIn("uint32_t* h_route_d2h_p = nullptr;", pf)
        self.assertIn("uint8_t* h_moe_meta_p = nullptr;", pf)
        self.assertIn('hipMemcpyAsync(h_route_d2h_p, p_route_d2h, route_d2h_bytes, hipMemcpyDeviceToHost, stream)', pf)
        self.assertIn('hipMemcpyAsync(p_moe_meta, h_moe_meta_p, meta_bytes, hipMemcpyHostToDevice, stream)', pf)

        # Old per-array DMAs must be gone
        self.assertNotIn('"pf ridx D2H"', pf)
        self.assertNotIn('"pf rw D2H"', pf)
        self.assertNotIn('"pf gather H2D"', pf)
        self.assertNotIn('"pf tok_slots H2D"', pf)
        self.assertNotIn('"pf sw H2D"', pf)
        self.assertNotIn('"pf tasks H2D"', pf)

        # Proper cleanup of coalesced buffers
        self.assertIn("freeh(h_route_d2h_p); freeh(h_moe_meta_p);", pf)
        self.assertIn("freep(p_route_d2h);", pf)
        self.assertIn("freep(p_moe_meta);", pf)

    def test_wave14b_loop_adapter_zero_sync_uniform_flags(self):
        hpp = Q4_LOOP_HPP.read_text(encoding="utf-8")
        cu = Q4_LOOP_CU.read_text(encoding="utf-8")

        self.assertIn("*d_ones_ = nullptr;", hpp)
        self.assertIn("enum FlagState : int { kFlagMixed = 0, kFlagZero = 1, kFlagOne = 2 };", hpp)
        self.assertIn("d_ones_ = up(ones, err);", cu)
        self.assertIn("if (flag_state_ == kFlagZero && N <= flag_valid_n_) return;", cu)
        self.assertIn("if (flag_state_ == kFlagOne && N <= flag_valid_n_) return;", cu)
        self.assertIn("cudaMemsetAsync(d_flag_, 0, static_cast<size_t>(N) * sizeof(float), s);", cu)
        self.assertIn("cudaMemcpyAsync(d_flag_, d_ones_, static_cast<size_t>(N) * sizeof(float), cudaMemcpyDeviceToDevice, s);", cu)

    def test_wave14c_elastic_tick_stream_async_pinned_d2h(self):
        src = Q4_ELASTIC_CU.read_text(encoding="utf-8")
        self.assertIn("float* h_delta_pinned = nullptr;", src)
        self.assertIn("if (p_->h_delta_pinned) { cudaFreeHost(p_->h_delta_pinned); p_->h_delta_pinned = nullptr; }", src)
        self.assertIn("cudaMallocHost(reinterpret_cast<void**>(&I.h_delta_pinned), n * sizeof(float))", src)

        tick_start = src.index("bool ElasticExperts::tick(")
        tick_end = src.index("bool ElasticExperts::has_ssd()", tick_start)
        tick_body = src[tick_start:tick_end]
        self.assertIn("cudaMemcpyAsync(delta_dst, I.m->d_usage, n * sizeof(float), cudaMemcpyDeviceToHost, s);", tick_body)
        self.assertIn("cudaMemsetAsync(I.m->d_usage, 0, n * sizeof(float), s);", tick_body)
        self.assertNotIn("cudaMemcpy(I.h_delta.data(), I.m->d_usage", tick_body)
        self.assertNotIn("cudaMemset(I.m->d_usage, 0", tick_body)

    def test_wave14_cpp_behavioral_suite_asan_ubsan(self):
        with tempfile.TemporaryDirectory() as td:
            bin_path = os.path.join(td, "test_wave14")
            cmd = [
                "g++",
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined",
                str(CPP_TEST),
                "-o",
                bin_path,
            ]
            subprocess.run(cmd, check=True)
            res = subprocess.run([bin_path], check=True, capture_output=True, text=True)
            self.assertIn("PASS: test_mix_wave14_prefill_dma_loop_elastic", res.stdout)


if __name__ == "__main__":
    unittest.main()
