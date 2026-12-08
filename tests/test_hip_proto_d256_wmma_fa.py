#!/usr/bin/env python3
"""Unit tests for the D=256 d-partitioned RDNA3 Wave32 WMMA FlashAttention prototype."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
PROTO_HEADER = REPO_ROOT / "tools" / "patches" / "hip_prototypes" / "d256_wmma_fa_gfx1101.cuh"


def _find_audit_script() -> Path:
    for path in (
        REPO_ROOT / "tools" / "audit_rdna3_roofline.py",
        Path("/tmp/strata_r31_stage/tools/audit_rdna3_roofline.py"),
    ):
        if path.is_file():
            return path
    raise FileNotFoundError("audit_rdna3_roofline.py not found")


def _exec_temp_dir() -> str | None:
    # Prefer /var/tmp on Linux when /tmp may be mounted noexec.
    var_tmp = Path("/var/tmp")
    if var_tmp.is_dir() and os.access(var_tmp, os.W_OK | os.X_OK):
        return str(var_tmp)
    return None


HOST_TEST_CPP = r"""
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <vector>
#include "d256_wmma_fa_gfx1101.cuh"

using namespace strata::hip_proto::d256_wmma_fa;

static_assert(STRATA_RX7800XT_D256_WMMA_FA == 0, "Must default OFF");
static_assert(D256PartitionConfig<2>::lds_bytes() <= 32256 && D256PartitionConfig<4>::lds_bytes() <= 32256);
static_assert(D256PartitionConfig<2>::lds_bytes() <= 32768 && D256PartitionConfig<4>::lds_bytes() <= 32768);
static_assert(D256PartitionConfig<2>::kEstimatedVgprs <= 120 && D256PartitionConfig<4>::kEstimatedVgprs <= 96);

static void ref_fp32_attn(const std::vector<uint16_t>& q, const std::vector<uint16_t>& k,
                          const std::vector<uint16_t>& v, std::vector<float>& out,
                          const AttentionMaskParams& p) {
    out.assign(static_cast<std::size_t>(p.q_len) * kHeadDim, 0.0f);
    for (int r = 0; r < p.q_len; ++r) {
        std::vector<float> sc(p.kv_len, -std::numeric_limits<float>::infinity());
        float mx = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < p.kv_len; ++c) {
            if (!is_key_allowed(r, c, p)) continue;
            float dot = 0.0f;
            for (int d = 0; d < kHeadDim; ++d)
                dot += f16_to_f32(q[r * kHeadDim + d]) * f16_to_f32(k[c * kHeadDim + d]);
            sc[c] = dot * p.scale;
            mx = std::fmax(mx, sc[c]);
        }
        if (!std::isfinite(mx)) continue;
        float den = 0.0f;
        for (int c = 0; c < p.kv_len; ++c) {
            sc[c] = std::isfinite(sc[c]) ? std::exp(sc[c] - mx) : 0.0f;
            den += sc[c];
        }
        if (den <= 0.0f) continue;
        for (int d = 0; d < kHeadDim; ++d) {
            float acc = 0.0f;
            for (int c = 0; c < p.kv_len; ++c) acc += sc[c] * f16_to_f32(v[c * kHeadDim + d]);
            out[r * kHeadDim + d] = acc / den;
        }
    }
}

static bool check_swizzle(int slice_dim) {
    for (int r = 0; r < kBlockN; ++r) {
        std::vector<int> seen(slice_dim, 0);
        for (int c = 0; c < slice_dim; ++c) {
            int sc = xor_swizzle_fp16_col(r, c);
            if (sc < 0 || sc >= slice_dim || seen[sc]++) return false;
        }
    }
    return true;
}

template <int P>
static float run_case(int q_len, int kv_len, int q_pos, bool causal, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
    std::vector<uint16_t> q(q_len * kHeadDim), k(kv_len * kHeadDim), v(kv_len * kHeadDim);
    for (auto& x : q) x = f32_to_f16(dist(rng));
    for (auto& x : k) x = f32_to_f16(dist(rng));
    for (auto& x : v) x = f32_to_f16(dist(rng));

    AttentionMaskParams params{q_len, kv_len, q_pos, causal, 1.0f / std::sqrt(float(kHeadDim))};
    std::vector<float> ref, got(q_len * kHeadDim, -999.0f);
    ref_fp32_attn(q, k, v, ref, params);
    d256_wmma_fa_host_forward<P>(q.data(), k.data(), v.data(), got.data(), params);

    float max_err = 0.0f;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) { std::cerr << "NaN/Inf at " << i << "\n"; std::exit(2); }
        max_err = std::fmax(max_err, std::fabs(got[i] - ref[i]));
    }
    return max_err;
}

int main() {
    if (!check_swizzle(128) || !check_swizzle(64)) return 1;
    std::array<float, kWaveSize> lanes{};
    for (int i = 0; i < kWaveSize; ++i) lanes[i] = float(i + 1);
    if (std::fabs(host_wave32_butterfly_sum(lanes, kWave32Mask) - 528.0f) > 1e-5f) return 1;

    struct Case { int q_len; int kv_len; int q_pos; bool causal; uint32_t seed; };
    const std::vector<Case> cases = {
        {1, 17, 16, true, 101},      // T=1 decode, non-multiple of BLOCK_N
        {4, 131, 127, true, 202},    // T=4 MTP verify, causal
        {6, 256, 250, true, 303},    // T=6 MTP verify, exact tile multiple
        {4, 1027, 1023, true, 404},  // Long-context online softmax (#30884 stress)
        {16, 128, 0, false, 505},    // Full 16-row block, bidirectional
        {4, 64, -10, true, 606},     // All-masked edge case (0.0, no NaN/EOS)
    };
    float worst = 0.0f;
    for (const auto& c : cases) {
        const float e2 = run_case<2>(c.q_len, c.kv_len, c.q_pos, c.causal, c.seed);
        const float e4 = run_case<4>(c.q_len, c.kv_len, c.q_pos, c.causal, c.seed + 1);
        worst = std::fmax(worst, std::fmax(e2, e4));
        if (e2 >= 1e-4f || e4 >= 1e-4f) {
            std::cerr << "Accuracy fail e2=" << e2 << " e4=" << e4 << "\n";
            return 3;
        }
    }
    std::cout << "PASS lds_p2=" << D256PartitionConfig<2>::lds_bytes()
              << " lds_p4=" << D256PartitionConfig<4>::lds_bytes()
              << " worst_max_abs_err=" << worst << "\n";
    return 0;
}
"""


class TestD256WmmaFaPrototype(unittest.TestCase):
    def test_static_roofline_audit_zero_p0(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(_find_audit_script()), "--audit", str(PROTO_HEADER), "--json", "--fail-on", "P0"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Static audit failed:\n{proc.stdout}\n{proc.stderr}")
        counts = json.loads(proc.stdout)["static_audit"]["counts"]
        self.assertEqual(counts["P0"], 0)
        self.assertEqual(counts["P1"], 0)
        self.assertEqual(counts["P2"], 0)

    def test_header_invariants_and_wave32_hygiene(self) -> None:
        src = PROTO_HEADER.read_text(encoding="utf-8")
        for token in (
            "#ifndef STRATA_RX7800XT_D256_WMMA_FA",
            "#define STRATA_RX7800XT_D256_WMMA_FA 0",
            "0xffffffffu",
            "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32",
            "__builtin_amdgcn_permlanex16",
            "__builtin_amdgcn_update_dpp",
            "__shared__ __align__(16)",
        ):
            self.assertIn(token, src)
        self.assertNotIn("ggml_cuda_thread_mask_t", src)
        self.assertIsNone(re.search(r"\b__shfl_(?:xor|down|up)?_sync\b", src))

    def test_cpp20_host_reference_compile_and_run(self) -> None:
        with tempfile.TemporaryDirectory(prefix="d256_wmma_fa_", dir=_exec_temp_dir()) as tmpdir:
            tmp = Path(tmpdir)
            src_file, bin_file = tmp / "host_test.cpp", tmp / "host_test"
            src_file.write_text(HOST_TEST_CPP, encoding="utf-8")
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                 f"-I{PROTO_HEADER.parent}", str(src_file), "-o", str(bin_file)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(comp.returncode, 0, f"Compile failed:\n{comp.stderr}")
            run = subprocess.run([str(bin_file)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, f"Host test failed:\n{run.stdout}\n{run.stderr}")
            self.assertIn("PASS", run.stdout)
            m_p2 = re.search(r"lds_p2=(\d+)", run.stdout)
            m_p4 = re.search(r"lds_p4=(\d+)", run.stdout)
            m_err = re.search(r"worst_max_abs_err=([0-9.eE+-]+)", run.stdout)
            self.assertTrue(m_p2 and m_p4 and m_err)
            self.assertLessEqual(int(m_p2.group(1)), 32256)
            self.assertLessEqual(int(m_p4.group(1)), 32256)
            self.assertLess(float(m_err.group(1)), 1e-4)


if __name__ == "__main__":
    unittest.main()
