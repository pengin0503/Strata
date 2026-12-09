#!/usr/bin/env python3
"""Unit tests for the hardware-free HIP/C++20 Pooled-Only QSA Indexer prototype (gfx1101)."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
PROTO_HEADER = REPO_ROOT / "tools" / "patches" / "hip_prototypes" / "pooled_qsa_indexer_gfx1101.cuh"


def _load_auditor():
    for path in (REPO_ROOT / "tools" / "audit_rdna3_roofline.py",
                 Path("/tmp/strata_r31_stage/tools/audit_rdna3_roofline.py")):
        if path.is_file():
            spec = importlib.util.spec_from_file_location("audit_rdna3_roofline", path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError("audit_rdna3_roofline.py not found")


def _exec_temp_root() -> str | None:
    if os.name == "posix" and Path("/var/tmp").is_dir() and os.access("/var/tmp", os.W_OK):
        return "/var/tmp"
    return None


CPP_DEFAULT_OFF = r"""
#include "pooled_qsa_indexer_gfx1101.cuh"
static_assert(STRATA_RX7800XT_POOLED_QSA_INDEXER == 0, "Opt-in macro must default to 0");
int main() { return 0; }
"""

CPP_HOST_DRIVER = r"""
#include "pooled_qsa_indexer_gfx1101.cuh"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <unordered_set>
#include <vector>

using namespace strata::hip_proto::pooled_qsa;
#define CHECK(c, m) do { if (!(c)) { std::cerr << "FAIL[" << __LINE__ << "]: " << (m) << "\n"; return 1; } } while (0)

int test_footprint_and_descriptors() {
    CHECK(sizeof(PooledQsaBlock4) == 256 && alignof(PooledQsaBlock4) == 16, "Block4 256B/16B");
    CHECK(sizeof(PooledQsaBlock4) / kPoolStride == 64, "64 B/tok/layer");
    CHECK(pooled_indexer_bytes(524288ULL, 10U) == 320ULL * 1024ULL * 1024ULL, "320 MiB @ 512K x 10L");
    CHECK((HostColdKvFetchDesc{4096ULL, 12U, 7U, 3U, 256U, 1U, 1ULL}).is_coalesced_16b(), "16B desc ok");
    CHECK(!(HostColdKvFetchDesc{4098ULL, 12U, 7U, 3U, 256U, 1U, 2ULL}).is_coalesced_16b(), "VA align check");
    CHECK(!(HostColdKvFetchDesc{4096ULL, 12U, 7U, 3U, 250U, 1U, 3ULL}).is_coalesced_16b(), "Len align check");
    return 0;
}

int test_norm_imrope_and_pooling() {
    float raw[kPoolStride * kIndexDim], w[kIndexDim], normed[kIndexDim], rot[kIndexDim];
    for (uint32_t d = 0; d < kIndexDim; ++d) w[d] = 1.0f + 0.01f * static_cast<float>(d % 7U);
    for (uint32_t t = 0; t < kPoolStride; ++t)
        for (uint32_t d = 0; d < kIndexDim; ++d)
            raw[t * kIndexDim + d] = std::sin(0.17f * static_cast<float>(d + 1U) + 0.43f * static_cast<float>(t));

    const float rms = index_k_norm(raw, w, normed);
    float sq = 0.0f;
    for (uint32_t d = 0; d < kIndexDim; ++d) sq += raw[d] * raw[d];
    CHECK(std::fabs(rms - std::sqrt(sq / static_cast<float>(kIndexDim) + kRmsEps)) < 1e-5f, "RMS mismatch");

    std::copy(normed, normed + kIndexDim, rot);
    apply_imrope_partial(rot, 13U, 7U, 29U);
    for (uint32_t p = 0; p < kRotaryDim / 2U; ++p) {
        const float n0 = normed[2U * p] * normed[2U * p] + normed[2U * p + 1U] * normed[2U * p + 1U];
        const float n1 = rot[2U * p] * rot[2U * p] + rot[2U * p + 1U] * rot[2U * p + 1U];
        CHECK(std::fabs(n0 - n1) < 1e-4f, "IMRoPE pair norm");
    }
    for (uint32_t d = kRotaryDim; d < kIndexDim; ++d) CHECK(rot[d] == normed[d], "Tail pass-through");

    PooledQsaBlock4 blk{};
    pool_block4_key(raw, w, 64U, 4U, blk);
    CHECK(blk.block_id == 16U && blk.token_count == 4U, "Block metadata");
    float ref_mean[kIndexDim]{}, ref_max[kIndexDim];
    std::fill(ref_max, ref_max + kIndexDim, -1e30f);
    for (uint32_t t = 0; t < kPoolStride; ++t) {
        float tmp[kIndexDim];
        index_k_norm(raw + t * kIndexDim, w, tmp);
        apply_imrope_partial(tmp, 64U + t, 64U + t, 64U + t);
        for (uint32_t d = 0; d < kIndexDim; ++d) {
            ref_mean[d] += tmp[d] * 0.25f;
            ref_max[d] = std::max(ref_max[d], tmp[d]);
        }
    }
    for (uint32_t d = 0; d < kIndexDim; ++d) {
        CHECK(std::fabs(blk.k_mean[d] * blk.scale_mean - ref_mean[d]) <= 1.05f * blk.scale_mean + 1e-5f, "Mean err");
        CHECK(std::fabs(blk.k_max[d]  * blk.scale_max  - ref_max[d])  <= 1.05f * blk.scale_max  + 1e-5f, "Max err");
    }
    return 0;
}

int test_topk_recall_vs_bruteforce() {
    constexpr uint32_t kNumBlocks = 2048U;
    constexpr float kBlend = 0.35f;
    std::mt19937 rng(20261209U);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    float q[kIndexDim];
    for (uint32_t d = 0; d < kIndexDim; ++d) q[d] = dist(rng);

    std::vector<PooledQsaBlock4> blocks(kNumBlocks);
    std::vector<ScoredBlock> ref(kNumBlocks);
    std::vector<float> raw(kPoolStride * kIndexDim);
    for (uint32_t b = 0; b < kNumBlocks; ++b) {
        const float sig = (b % 4U == 0U) ? (0.45f + 0.0005f * static_cast<float>(b)) : -0.05f;
        for (uint32_t t = 0; t < kPoolStride; ++t)
            for (uint32_t d = 0; d < kIndexDim; ++d) raw[t * kIndexDim + d] = sig * q[d] + 0.55f * dist(rng);
        pool_block4_key(raw.data(), nullptr, b * kPoolStride, kPoolStride, blocks[b], b == 0U);
        float em[kIndexDim]{}, ex[kIndexDim];
        std::fill(ex, ex + kIndexDim, -1e30f);
        for (uint32_t t = 0; t < kPoolStride; ++t) {
            float tmp[kIndexDim];
            index_k_norm(raw.data() + t * kIndexDim, nullptr, tmp);
            apply_imrope_partial(tmp, b * kPoolStride + t, b * kPoolStride + t, b * kPoolStride + t);
            for (uint32_t d = 0; d < kIndexDim; ++d) { em[d] += tmp[d] * 0.25f; ex[d] = std::max(ex[d], tmp[d]); }
        }
        float dm = 0.0f, dx = 0.0f;
        for (uint32_t d = 0; d < kIndexDim; ++d) { dm += q[d] * em[d]; dx += q[d] * ex[d]; }
        ref[b] = {b, (1.0f - kBlend) * dm + kBlend * dx};
    }
    auto cmp = [](const ScoredBlock& a, const ScoredBlock& b) {
        return a.score != b.score ? a.score > b.score : a.block_id < b.block_id;
    };
    std::sort(ref.begin(), ref.end(), cmp);
    std::unordered_set<uint32_t> ref_top;
    for (uint32_t i = 0; i < kTopKBlocks; ++i) ref_top.insert(ref[i].block_id);

    const auto got = select_topk_blocks_3stage(q, blocks.data(), kNumBlocks, kTopKBlocks, kBlend);
    CHECK(got.size() == kTopKBlocks, "Must select 512 blocks");
    uint32_t overlap = 0U;
    for (size_t i = 0; i < got.size(); ++i) {
        if (i > 0) CHECK(got[i - 1].score >= got[i].score, "Descending order");
        if (ref_top.count(got[i].block_id)) ++overlap;
    }
    const double recall = static_cast<double>(overlap) / static_cast<double>(kTopKBlocks);
    std::cout << "TOPK_RECALL=" << recall << "\n";
    CHECK(recall >= 0.99, "Top-K recall >= 0.99");
    return 0;
}

int test_clock_working_set() {
    ClockWorkingSet ws;
    for (uint32_t tok = 0; tok < 100U; ++tok) ws.push_recent_fp16(tok);
    CHECK(ws.recent_count == 64U && ws.recent_head == 36U && ws.clock_live == 36U, "Recent wrap");
    CHECK(ws.in_recent_ring(99U) && ws.in_recent_ring(36U) && !ws.in_recent_ring(35U), "Recent contents");
    for (uint32_t tok = 1000U; tok < 1000U + (kClockCapacity - 36U); ++tok) CHECK(!ws.touch_or_admit(tok), "Fill miss");
    CHECK(ws.clock_live == kClockCapacity && ws.evictions == 0U, "Fill to 4096");
    CHECK(ws.touch_or_admit(99U) && ws.touch_or_admit(1000U), "Recent+CLOCK hits");
    for (uint32_t tok = 20000U; tok < 20256U; ++tok) {
        uint32_t ev = 0xFFFFFFFFU;
        CHECK(!ws.touch_or_admit(tok, nullptr, &ev) && ev != 0xFFFFFFFFU, "Evict on full miss");
    }
    CHECK(ws.clock_live == kClockCapacity && ws.evictions == 256U, "CLOCK cap & evictions");
    std::unordered_set<uint32_t> uniq;
    for (const auto& s : ws.clock_slots) CHECK(s.valid == 1 && uniq.insert(s.token_id).second, "Unique valid slots");
    return 0;
}

int main() {
    if (test_footprint_and_descriptors() || test_norm_imrope_and_pooling() ||
        test_topk_recall_vs_bruteforce() || test_clock_working_set()) return 1;
    std::cout << "ALL_CPP20_CHECKS_PASS\n";
    return 0;
}
"""


class TestHipProtoPooledQsa(unittest.TestCase):
    def test_rdna3_roofline_static_audit_zero_p0(self) -> None:
        self.assertTrue(PROTO_HEADER.is_file(), f"Missing header: {PROTO_HEADER}")
        report = _load_auditor().audit_paths([PROTO_HEADER])
        self.assertEqual(report["files_scanned"], 1)
        p0 = [f for f in report["findings"] if f["severity"] == "P0"]
        self.assertEqual(len(p0), 0, f"Expected 0 P0 findings, got: {p0}")

    def test_opt_in_default_off_and_cpp20_host_verification(self) -> None:
        inc = str(PROTO_HEADER.parent)
        with tempfile.TemporaryDirectory(prefix="hip_proto_pooled_qsa_", dir=_exec_temp_root()) as tmp:
            tmp_dir = Path(tmp)
            probe_cpp, probe_bin = tmp_dir / "probe.cpp", tmp_dir / "probe"
            probe_cpp.write_text(CPP_DEFAULT_OFF, encoding="utf-8")
            r0 = subprocess.run(["g++", "-std=c++20", "-O2", "-I", inc, str(probe_cpp), "-o", str(probe_bin)],
                                capture_output=True, text=True, check=False)
            self.assertEqual(r0.returncode, 0, f"Default-OFF compile failed:\n{r0.stderr}")

            drv_cpp, drv_bin = tmp_dir / "host_test.cpp", tmp_dir / "host_test"
            drv_cpp.write_text(CPP_HOST_DRIVER, encoding="utf-8")
            rc = subprocess.run(["g++", "-std=c++20", "-O2", "-Wall", "-Wextra",
                                 "-DSTRATA_RX7800XT_POOLED_QSA_INDEXER=1",
                                 "-I", inc, str(drv_cpp), "-o", str(drv_bin)],
                                capture_output=True, text=True, check=False)
            self.assertEqual(rc.returncode, 0, f"Host test compile failed:\n{rc.stderr}")
            rr = subprocess.run([str(drv_bin)], capture_output=True, text=True, check=False)
            self.assertEqual(rr.returncode, 0, f"Host test failed:\n{rr.stdout}\n{rr.stderr}")
            self.assertIn("ALL_CPP20_CHECKS_PASS", rr.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
