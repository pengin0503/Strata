#!/usr/bin/env python3
"""Hardware-free static audit & C++20 host tests for grouped_wmma_prefill_gfx1101.cuh."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
HEADER_PATH = REPO_ROOT / "tools" / "patches" / "hip_prototypes" / "grouped_wmma_prefill_gfx1101.cuh"
AUDITOR_PATH = REPO_ROOT / "tools" / "audit_rdna3_roofline.py"

CPP_DEFAULT_OFF_TEST = r"""
#include "grouped_wmma_prefill_gfx1101.cuh"
#include <cassert>
#include <vector>
int main() {
    static_assert(STRATA_RX7800XT_GROUPED_WMMA_PREFILL == 0);
    static_assert(!strata::gfx1101::grouped_wmma::kPrototypeEnabled);
    const int off[2] = {0, 64};
    strata::gfx1101::grouped_wmma::GroupedProblem p{1, 64, 64, off};
    std::vector<uint16_t> a(64 * 64, 0), b(64 * 64, 0);
    std::vector<float> c(64 * 64, -7.0f);
    assert(!strata::gfx1101::grouped_wmma::run_grouped_wmma_prefill_host(p, a.data(), b.data(), c.data(), false));
    assert(c[0] == -7.0f);
    return 0;
}
"""

CPP_FULL_HOST_TEST = r"""
#include "grouped_wmma_prefill_gfx1101.cuh"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <set>
#include <tuple>
#include <vector>

using namespace strata::gfx1101::grouped_wmma;

static void test_lds_and_xor_swizzle() {
    static_assert(sizeof(LdsStage<Tile64x64>) <= 32256 && alignof(LdsStage<Tile64x64>) >= 16);
    static_assert(sizeof(LdsStage<Tile128x64>) <= 32256 && alignof(LdsStage<Tile128x64>) >= 16);

    for (int row = 0; row < 128; ++row) {
        std::array<int, 64> seen{};
        for (int col = 0; col < 64; ++col) {
            const int sw = swizzle_col_f16(row, col);
            assert(sw >= 0 && sw < 64 && swizzle_col_f16(row, sw) == col);
            seen[static_cast<size_t>(sw)]++;
        }
        for (int x : seen) assert(x == 1);
    }
    // 1-way (0 conflict) across all 32 LDS banks for strided column & contiguous row accesses
    for (int base_row = 0; base_row < 96; base_row += 16) {
        for (int col = 0; col < 64; ++col) {
            std::array<int, 32> hits{};
            for (int lane = 0; lane < 32; ++lane) hits[static_cast<size_t>(lds_bank_for_f16(base_row + lane, col, 64))]++;
            for (int h : hits) assert(h == 1);
        }
    }
    for (int row = 0; row < 128; ++row) {
        std::array<int, 32> hits{};
        for (int dw = 0; dw < 32; ++dw) hits[static_cast<size_t>(lds_bank_for_f16(row, dw * 2, 64))]++;
        for (int h : hits) assert(h == 1);
    }
}

static void test_persistent_scheduler() {
    const std::vector<int> tokens = {700, 0, 19, 130, 513, 64};
    std::vector<int> offsets(tokens.size() + 1, 0);
    for (size_t e = 0; e < tokens.size(); ++e) offsets[e + 1] = offsets[e] + tokens[e];

    for (const int tm : {64, 128}) {
        const GroupedProblem prob{static_cast<int>(tokens.size()), 192, 64, offsets.data()};
        const auto sched = PersistentGroupScheduler::build(prob, tm, 64, 8);
        int expected = 0;
        for (int t : tokens) expected += (t > 0 ? ((t + tm - 1) / tm) : 0) * 3;
        assert(sched.total_tiles == expected);

        std::set<std::tuple<int, int, int>> visited;
        for (int pid = 0; pid < sched.total_tiles; ++pid) {
            const TileCoord tc = sched.map(pid);
            assert(tc.expert_id >= 0 && tc.expert_id < prob.num_experts);
            const int gm = (tokens[static_cast<size_t>(tc.expert_id)] + tm - 1) / tm;
            assert(tokens[static_cast<size_t>(tc.expert_id)] > 0 && tc.tile_m >= 0 && tc.tile_m < gm);
            assert(tc.tile_n >= 0 && tc.tile_n < sched.grid_n);
            assert(visited.emplace(tc.expert_id, tc.tile_m, tc.tile_n).second);
        }
        assert(static_cast<int>(visited.size()) == expected);
    }
}

static void test_grouped_wmma_gemm_and_phase_gating() {
    assert(!should_dispatch_grouped_wmma_prefill(0, false));
    assert(!should_dispatch_grouped_wmma_prefill(63, false));
    assert(!should_dispatch_grouped_wmma_prefill(64, true));
    assert(should_dispatch_grouped_wmma_prefill(64, false));

    const int short_off[3] = {0, 20, 48};
    GroupedProblem sp{2, 64, 64, short_off};
    std::vector<uint16_t> sa(48 * 64, f32_to_f16(1.0f)), sb(2 * 64 * 64, f32_to_f16(1.0f));
    std::vector<float> sc(48 * 64, 42.0f);
    assert(!run_grouped_wmma_prefill_host<Tile64x64>(sp, sa.data(), sb.data(), sc.data(), false));
    assert(sc[0] == 42.0f && sc.back() == 42.0f);

    const std::vector<int> tokens = {71, 0, 135, 37};  // T = 243 >= 64
    const int E = static_cast<int>(tokens.size()), N = 77, K = 80;
    std::vector<int> off(static_cast<size_t>(E) + 1, 0);
    for (int e = 0; e < E; ++e) off[static_cast<size_t>(e) + 1] = off[static_cast<size_t>(e)] + tokens[static_cast<size_t>(e)];
    const int T = off.back();

    std::vector<float> af(static_cast<size_t>(T) * K), bf(static_cast<size_t>(E) * N * K), ref(static_cast<size_t>(T) * N, 0.0f);
    std::vector<uint16_t> ah(af.size()), bh(bf.size());
    for (size_t i = 0; i < af.size(); ++i) { af[i] = static_cast<float>(static_cast<int>((i * 17 + 3) % 29) - 14) * 0.03125f; ah[i] = f32_to_f16(af[i]); }
    for (size_t i = 0; i < bf.size(); ++i) { bf[i] = static_cast<float>(static_cast<int>((i * 13 + 7) % 23) - 11) * 0.03125f; bh[i] = f32_to_f16(bf[i]); }
    for (int e = 0; e < E; ++e)
        for (int m = 0; m < tokens[static_cast<size_t>(e)]; ++m)
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += af[static_cast<size_t>(off[static_cast<size_t>(e)] + m) * K + k] * bf[(static_cast<size_t>(e) * N + n) * K + k];
                ref[static_cast<size_t>(off[static_cast<size_t>(e)] + m) * N + n] = acc;
            }

    const GroupedProblem prob{E, N, K, off.data()};
    std::vector<float> o64(ref.size(), -1.0f), o128(ref.size(), -1.0f);
    assert(!run_grouped_wmma_prefill_host<Tile64x64>(prob, ah.data(), bh.data(), o64.data(), true));
    assert(o64[0] == -1.0f);
    assert(run_grouped_wmma_prefill_host<Tile64x64>(prob, ah.data(), bh.data(), o64.data(), false));
    assert(run_grouped_wmma_prefill_host<Tile128x64>(prob, ah.data(), bh.data(), o128.data(), false));

    float e64 = 0.0f, e128 = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        e64 = std::max(e64, std::fabs(o64[i] - ref[i]));
        e128 = std::max(e128, std::fabs(o128[i] - ref[i]));
    }
    assert(e64 < 1e-3f && e128 < 1e-3f);
    std::cout << "PASS max_err_64=" << e64 << " max_err_128=" << e128 << "\n";
}

int main() {
    test_lds_and_xor_swizzle();
    test_persistent_scheduler();
    test_grouped_wmma_gemm_and_phase_gating();
    return 0;
}
"""


class TestGroupedWmmaPrefillPrototype(unittest.TestCase):
    def test_static_audit_zero_p0(self) -> None:
        self.assertTrue(HEADER_PATH.is_file(), f"Missing header: {HEADER_PATH}")
        self.assertTrue(AUDITOR_PATH.is_file(), f"Missing auditor: {AUDITOR_PATH}")
        proc = subprocess.run(
            [sys.executable, str(AUDITOR_PATH), "--audit", str(HEADER_PATH), "--json", "--fail-on", "P0"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Static audit failed:\n{proc.stdout}\n{proc.stderr}")
        sa = json.loads(proc.stdout)["static_audit"]
        self.assertEqual(sa["files_scanned"], 1)
        self.assertEqual(sa["counts"]["P0"], 0, f"P0 findings: {sa['findings']}")
        self.assertEqual(sa["counts"]["P1"], 0, f"P1 findings: {sa['findings']}")
        self.assertEqual(sa["counts"]["P2"], 0, f"P2 findings: {sa['findings']}")

    def _compile_and_run(self, cpp_src: str, extra_flags: list[str]) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory(prefix="grouped_wmma_test_") as tmp:
            src_path, bin_path = Path(tmp) / "test_main.cpp", Path(tmp) / "test_main"
            src_path.write_text(cpp_src, encoding="utf-8")
            cmd = [
                "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                f"-I{HEADER_PATH.parent}", *extra_flags, str(src_path), "-o", str(bin_path),
            ]
            comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(comp.returncode, 0, f"g++ compile failed:\n{comp.stderr}")
            try:
                run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
            except PermissionError:
                if not hasattr(os, "memfd_create"):
                    raise
                fd = os.memfd_create("grouped_wmma_test", 0)
                try:
                    os.write(fd, bin_path.read_bytes())
                    os.lseek(fd, 0, os.SEEK_SET)
                    run = subprocess.run([f"/proc/self/fd/{fd}"], pass_fds=(fd,), capture_output=True, text=True, check=False)
                finally:
                    os.close(fd)
            self.assertEqual(run.returncode, 0, f"Host test failed:\n{run.stdout}\n{run.stderr}")
            return run

    def test_opt_in_default_off(self) -> None:
        text = HEADER_PATH.read_text(encoding="utf-8")
        self.assertIn("#ifndef STRATA_RX7800XT_GROUPED_WMMA_PREFILL", text)
        self.assertIn("#define STRATA_RX7800XT_GROUPED_WMMA_PREFILL 0", text)
        self._compile_and_run(CPP_DEFAULT_OFF_TEST, [])

    def test_cpp20_host_swizzle_scheduler_gemm_and_phase_gate(self) -> None:
        run = self._compile_and_run(CPP_FULL_HOST_TEST, ["-DSTRATA_RX7800XT_GROUPED_WMMA_PREFILL=1"])
        self.assertIn("PASS", run.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
