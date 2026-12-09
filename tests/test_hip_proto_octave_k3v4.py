#!/usr/bin/env python3
"""Hardware-free static audit and C++20 host verification for Octave KV (octave_k3v4, gfx1101)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
PROTO_CUH = TOOLS_DIR / "patches" / "hip_prototypes" / "octave_k3v4_gfx1101.cuh"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import audit_rdna3_roofline  # noqa: E402


HOST_HARNESS_CPP = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
#include "octave_k3v4_gfx1101.cuh"

using namespace strata::octave_k3v4;
static_assert(STRATA_RX7800XT_OCTAVE_K3V4 == 0, "Opt-in default must be OFF");
static_assert(sizeof(OctaveK3V4Slot) == 248, "Slot must be 248 bytes");

static float dot_f32(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return static_cast<float>(s);
}

static void ref_mtp(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
                    int prefix_len, int T, float scale, std::vector<float>& out, std::vector<float>& logits) {
    const int total_kv = prefix_len + T;
    out.assign(static_cast<std::size_t>(T * kHeadDim), 0.0f);
    logits.assign(static_cast<std::size_t>(T * total_kv), 0.0f);
    for (int t = 0; t < T; ++t) {
        const int end = prefix_len + t + 1;
        float max_l = -1e30f;
        for (int s = 0; s < end; ++s) {
            const float l = dot_f32(&q[t * kHeadDim], &k[s * kHeadDim], kHeadDim) * scale;
            logits[t * total_kv + s] = l;
            if (l > max_l) max_l = l;
        }
        float denom = 0.0f;
        for (int s = 0; s < end; ++s) {
            const float p = std::exp(logits[t * total_kv + s] - max_l);
            denom += p;
            for (int d = 0; d < kHeadDim; ++d) out[t * kHeadDim + d] += p * v[s * kHeadDim + d];
        }
        for (int d = 0; d < kHeadDim; ++d) out[t * kHeadDim + d] /= denom;
    }
}

int main() {
    bool perm_ok = true;
    for (uint32_t b = 0; b < 8; b += 4) {
        const uint32_t sel = b | ((b + 1) << 8) | ((b + 2) << 16) | ((b + 3) << 24);
        if (unpack_q3_x4(sel) != pack_i8x4(kLut3Int8[b], kLut3Int8[b+1], kLut3Int8[b+2], kLut3Int8[b+3]))
            perm_ok = false;
    }
    for (uint32_t b = 0; b < 16; b += 4) {
        const uint32_t sel = b | ((b + 1) << 8) | ((b + 2) << 16) | ((b + 3) << 24);
        if (unpack_q4_x4(sel) != pack_i8x4(kLut4Int8[b], kLut4Int8[b+1], kLut4Int8[b+2], kLut4Int8[b+3]))
            perm_ok = false;
    }
    if (host_v_perm_b32(0x80000001u, 0x80000002u, 0x0D0C0900u) != 0xFF00FF02u) perm_ok = false;

    std::mt19937 rng(20261209u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    double max_ip_err_k = 0.0, max_ip_err_v = 0.0;
    for (int trial = 0; trial < 32; ++trial) {
        float ki[kHeadDim], vi[kHeadDim], kh[kHeadDim], vh[kHeadDim];
        for (int d = 0; d < kHeadDim; ++d) {
            ki[d] = dist(rng) * (d < kRotaryDims ? 1.5f : 0.8f);
            vi[d] = dist(rng) * 1.2f;
        }
        OctaveK3V4Slot slot{};
        pack_slot(ki, vi, slot);
        unpack_slot(slot, kh, vh);
        const double kn2 = dot_f32(ki, ki, kHeadDim), vn2 = dot_f32(vi, vi, kHeadDim);
        max_ip_err_k = std::max(max_ip_err_k, std::fabs(dot_f32(ki, kh, kHeadDim) - kn2) / kn2);
        max_ip_err_v = std::max(max_ip_err_v, std::fabs(dot_f32(vi, vh, kHeadDim) - vn2) / vn2);
    }

    const int prefix_len = 64;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    auto eval_mtp = [&](int T, double& rmse, double& cos_min) {
        const int total_kv = prefix_len + T;
        std::vector<float> q(T * kHeadDim), k(total_kv * kHeadDim), v(total_kv * kHeadDim);
        for (float& x : q) x = dist(rng);
        for (float& x : k) x = dist(rng);
        for (float& x : v) x = dist(rng);
        std::vector<OctaveK3V4Slot> slots(total_kv);
        for (int s = 0; s < total_kv; ++s) pack_slot(&k[s * kHeadDim], &v[s * kHeadDim], slots[s]);
        std::vector<float> ref_o, ref_l, oct_o(T * kHeadDim, 0.0f), oct_l(T * total_kv, 0.0f);
        ref_mtp(q, k, v, prefix_len, T, scale, ref_o, ref_l);
        octave_k3v4_mtp_verify_host(q.data(), slots.data(), prefix_len, T, scale, oct_o.data(), oct_l.data());
        double sq = 0.0;
        int cnt = 0;
        for (int t = 0; t < T; ++t)
            for (int s = 0; s < prefix_len + t + 1; ++s) {
                const double df = oct_l[t * total_kv + s] - ref_l[t * total_kv + s];
                sq += df * df;
                ++cnt;
            }
        rmse = std::sqrt(sq / static_cast<double>(cnt));
        cos_min = 1.0;
        for (int t = 0; t < T; ++t) {
            const double num = dot_f32(&ref_o[t * kHeadDim], &oct_o[t * kHeadDim], kHeadDim);
            const double den = std::sqrt(dot_f32(&ref_o[t * kHeadDim], &ref_o[t * kHeadDim], kHeadDim)) *
                               std::sqrt(dot_f32(&oct_o[t * kHeadDim], &oct_o[t * kHeadDim], kHeadDim));
            if (num / den < cos_min) cos_min = num / den;
        }
    };
    double rmse_t1 = 0.0, cos_t1 = 0.0, rmse_t4 = 0.0, cos_t4 = 0.0;
    eval_mtp(1, rmse_t1, cos_t1);
    eval_mtp(4, rmse_t4, cos_t4);

    const uint64_t seq_512k = 524288ULL;
    const uint64_t oct_b = compute_kv_footprint_bytes(seq_512k, 10u, 2u);
    const uint64_t fp16_b = seq_512k * 10ULL * 2ULL * kFp16SlotBytes;
    std::printf(
        "{\"slot_bytes\":%zu,\"perm_ok\":%s,\"max_ip_err_k\":%.6f,\"max_ip_err_v\":%.6f,"
        "\"rmse_t1\":%.6f,\"cos_t1\":%.6f,\"rmse_t4\":%.6f,\"cos_t4\":%.6f,"
        "\"kv_512k_oct_bytes\":%llu,\"kv_512k_fp16_bytes\":%llu,\"ratio_vs_fp16\":%.6f}\n",
        sizeof(OctaveK3V4Slot), perm_ok ? "true" : "false", max_ip_err_k, max_ip_err_v,
        rmse_t1, cos_t1, rmse_t4, cos_t4,
        static_cast<unsigned long long>(oct_b), static_cast<unsigned long long>(fp16_b),
        compression_ratio_vs_fp16());
    return perm_ok ? 0 : 1;
}
"""


def _run_compiled_binary(exe: Path) -> subprocess.CompletedProcess[str]:
    """Execute compiled binary directly, falling back to memfd_create on noexec /tmp."""
    try:
        return subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    except PermissionError:
        if not hasattr(os, "memfd_create"):
            raise
        fd = os.memfd_create("octave_k3v4_harness", 0)
        try:
            os.write(fd, exe.read_bytes())
            return subprocess.run([f"/proc/self/fd/{fd}"], capture_output=True, text=True, pass_fds=(fd,), check=False)
        finally:
            os.close(fd)


class TestHipProtoOctaveK3V4(unittest.TestCase):
    def test_header_exists_and_passes_rdna3_static_audit(self) -> None:
        self.assertTrue(PROTO_CUH.is_file(), f"Missing prototype header: {PROTO_CUH}")
        text = PROTO_CUH.read_text(encoding="utf-8")
        self.assertIn("#define STRATA_RX7800XT_OCTAVE_K3V4 0", text)
        self.assertIn("__builtin_amdgcn_perm", text)
        self.assertIn("host_v_perm_b32", text)
        self.assertIn("__shared__ __align__(16)", text)

        report = audit_rdna3_roofline.audit_paths([PROTO_CUH])
        self.assertEqual(report["files_scanned"], 1)
        self.assertEqual(report["counts"]["P0"], 0, f"P0 findings: {report['findings']}")
        self.assertEqual(report["counts"]["P1"], 0, f"P1 findings: {report['findings']}")

    def test_cpp20_host_harness_verification(self) -> None:
        with tempfile.TemporaryDirectory(prefix="octave_k3v4_") as tmpdir:
            tmp = Path(tmpdir)
            src, exe = tmp / "harness.cpp", tmp / "harness"
            src.write_text(HOST_HARNESS_CPP, encoding="utf-8")
            cmd = ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-I", str(PROTO_CUH.parent), str(src), "-o", str(exe)]
            comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(comp.returncode, 0, f"Compile failed:\n{comp.stderr}")

            run = _run_compiled_binary(exe)
            self.assertEqual(run.returncode, 0, f"Harness failed:\n{run.stdout}\n{run.stderr}")
            m = json.loads(run.stdout.strip())

            self.assertEqual(m["slot_bytes"], 248)
            self.assertTrue(m["perm_ok"])
            self.assertLess(m["max_ip_err_k"], 0.005)
            self.assertLess(m["max_ip_err_v"], 0.005)
            self.assertLess(m["rmse_t1"], 0.25)
            self.assertGreater(m["cos_t1"], 0.96)
            self.assertLess(m["rmse_t4"], 0.25)
            self.assertGreater(m["cos_t4"], 0.96)
            self.assertEqual(m["kv_512k_oct_bytes"], 524288 * 10 * 2 * 248)
            self.assertEqual(m["kv_512k_fp16_bytes"], 524288 * 10 * 2 * 1024)
            self.assertAlmostEqual(m["ratio_vs_fp16"], 4.129032, places=4)
            self.assertAlmostEqual(m["kv_512k_fp16_bytes"] / m["kv_512k_oct_bytes"], 4.13, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
