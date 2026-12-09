#!/usr/bin/env python3
"""Hardware-free unittest suite for FR-Spec 48K + MTP index_share + CurveK 448B HIP prototype."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
HEADER_PATH = TOOLS_DIR / "patches" / "hip_prototypes" / "frspec48k_mtp_gfx1101.cuh"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import audit_rdna3_roofline as roofline_audit  # noqa: E402
import spec_curvek_sam as curvek_sam  # noqa: E402

CPP_HARNESS_SRC = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>
#include "frspec48k_mtp_gfx1101.cuh"
using namespace strata::rx7800xt::frspec48k;

static uint16_t fp32_to_fp16(float f) {
    uint32_t b = 0; std::memcpy(&b, &f, 4);
    uint32_t s = (b >> 16) & 0x8000u, m = (b >> 13) & 0x03FFu;
    int32_t e = static_cast<int32_t>((b >> 23) & 0xFFu) - 127 + 15;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | m);
}

static Q4KSuperBlock make_q4k(uint32_t seed, float sc, float mn) {
    Q4KSuperBlock blk{};
    blk.d = fp32_to_fp16(sc); blk.dmin = fp32_to_fp16(mn);
    uint32_t s = seed * 1664525u + 1013904223u;
    for (int i = 0; i < 12; ++i) { s = s * 1664525u + 1013904223u; blk.scales[i] = (s >> 16) & 0x3Fu; }
    for (int i = 0; i < 128; ++i) { s = s * 1664525u + 1013904223u; blk.qs[i] = (s >> 24) & 0xFFu; }
    return blk;
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    static_assert(FRSPEC_48K_VOCAB == 49152u && Q4K_ROW_BYTES == 1208u);
    static_assert(FRSPEC_48K_VOCAB * Q4K_ROW_BYTES < 64u * 1024u * 1024u);
    static_assert(sizeof(CurveKWarmStateLut) == 448u);

    const double mall_mib = static_cast<double>(FRSPEC_48K_MALL_BYTES) / (1024.0 * 1024.0);
    if (std::fabs(mall_mib - 56.625) > 1e-9 || mall_mib >= 64.0) return 10;

    uint8_t in_blob[448] = {}, out_blob[448] = {};
    { std::ifstream ifs(argv[1], std::ios::binary); ifs.read(reinterpret_cast<char*>(in_blob), 448);
      if (ifs.gcount() != 448) return 11; }
    CurveKWarmStateLut lut{};
    curvek_lut_from_bytes(in_blob, lut);
    if (lut.verify_lut_ms[0][0] != 0.0 || lut.lut_samples[1][3] != 1.0 || lut.lut_samples[3][5] != 1.0) return 12;
    curvek_update_verify_lut(lut, 2u, 4u, 8.20);
    curvek_lut_to_bytes(lut, out_blob);
    { std::ofstream ofs(argv[2], std::ios::binary); ofs.write(reinterpret_cast<const char*>(out_blob), 448); }

    constexpr uint32_t kBlocks = 4u, kFullRows = 512u, kDraftRows = 64u;
    constexpr uint32_t kTargetFull = 377u, kTargetDraft = 41u, kTargetQwen4Id = 247999u;
    std::vector<Q4KSuperBlock> weights(kFullRows * kBlocks);
    for (uint32_t r = 0; r < kFullRows; ++r)
        for (uint32_t b = 0; b < kBlocks; ++b)
            weights[r * kBlocks + b] = make_q4k(r * 31u + b * 7u + 1u, 0.02f, 0.005f);
    for (uint32_t b = 0; b < kBlocks; ++b) {
        auto& blk = weights[kTargetFull * kBlocks + b];
        blk = make_q4k(9999u + b, 0.25f, 0.001f);
        std::memset(blk.qs, 0xFF, 128); std::memset(blk.scales, 0x3F, 12);
    }
    std::vector<float> hidden(kBlocks * QK_K);
    for (uint32_t i = 0; i < hidden.size(); ++i) hidden[i] = 0.05f + 0.01f * static_cast<float>(i % 17u);

    std::vector<uint32_t> draft_rows(kDraftRows), qwen4_ids(kDraftRows);
    for (uint32_t i = 0; i < kDraftRows; ++i) {
        draft_rows[i] = (i * 7u + 3u) % kFullRows;
        qwen4_ids[i] = 180000u + i * 997u;
    }
    draft_rows[kTargetDraft] = kTargetFull;
    qwen4_ids[kTargetDraft] = kTargetQwen4Id;

    std::vector<float> full_logits(kFullRows, 0.0f), draft_logits(kDraftRows, 0.0f);
    frspec48k_q4k_gemv_host(weights.data(), nullptr, hidden.data(), full_logits.data(), kFullRows, kBlocks);
    frspec48k_q4k_gemv_host(weights.data(), draft_rows.data(), hidden.data(), draft_logits.data(), kDraftRows, kBlocks);

    float max_abs_err = 0.0f;
    for (uint32_t i = 0; i < kDraftRows; ++i)
        max_abs_err = std::fmax(max_abs_err, std::fabs(draft_logits[i] - full_logits[draft_rows[i]]));
    if (max_abs_err >= 1e-5f) return 20;

    const auto argmax = frspec48k_argmax_remap(draft_logits.data(), qwen4_ids.data(), kDraftRows);
    if (argmax.draft_idx != kTargetDraft || argmax.full_token_id != kTargetQwen4Id) return 21;

    std::vector<uint32_t> qsa_topk(MTP_QSA_TOP_K_BLOCKS);
    for (uint32_t i = 0; i < MTP_QSA_TOP_K_BLOCKS; ++i) qsa_topk[i] = i * 3u + 11u;
    MtpIndexShareHandle handle{};
    if (!handle.bind_draft_indices(qsa_topk.data(), MTP_QSA_TOP_K_BLOCKS, 40u, 262144u, 42ULL)) return 30;
    for (uint32_t w = MTP_MIN_VERIFY_WIDTH; w <= MTP_MAX_VERIFY_WIDTH; ++w) {
        for (uint32_t s = 0; s < w; ++s) {
            const auto v = handle.share_for_verify_step(w, s);
            if (!v.valid() || v.topk_block_indices != qsa_topk.data() || v.num_indices != MTP_QSA_TOP_K_BLOCKS ||
                v.verify_width != w || v.step_slot != s || v.generation_epoch != 42ULL) return 31;
            if (v.topk_block_indices[0] != 11u || v.topk_block_indices[2047] != 2047u * 3u + 11u) return 32;
        }
    }
    std::printf("{\"mall_mib\":%.3f,\"lut_bytes\":%zu,\"max_abs_err\":%.9f,\"argmax_full_id\":%u,\"shares\":%u}\n",
                mall_mib, sizeof(CurveKWarmStateLut), max_abs_err, argmax.full_token_id, handle.zero_copy_shares);
    return 0;
}
"""


def _run_binary(bin_path: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run([str(bin_path), *args], check=True, capture_output=True, text=True)
    except PermissionError:
        if not hasattr(os, "memfd_create"):
            raise
        fd = os.memfd_create(bin_path.name)
        try:
            os.write(fd, bin_path.read_bytes())
            return subprocess.run(
                [f"/proc/self/fd/{fd}", *args], check=True, capture_output=True, text=True, pass_fds=(fd,)
            )
        finally:
            os.close(fd)


class TestHipProtoFrSpec48kMtp(unittest.TestCase):
    def test_opt_in_default_off_and_shared_align(self) -> None:
        self.assertTrue(HEADER_PATH.is_file(), f"Missing header: {HEADER_PATH}")
        src = HEADER_PATH.read_text(encoding="utf-8")
        self.assertIn("#ifndef STRATA_RX7800XT_FRSPEC48K_MTP", src)
        self.assertIn("#define STRATA_RX7800XT_FRSPEC48K_MTP 0", src)
        self.assertIn("__shared__ __align__(16)", src)

    def test_roofline_static_audit_zero_p0(self) -> None:
        result = roofline_audit.audit_paths([HEADER_PATH])
        self.assertEqual(result["files_scanned"], 1)
        self.assertEqual(result["counts"]["P0"], 0, f"P0 hazards: {result['findings']}")
        self.assertEqual(result["counts"]["P1"], 0)
        self.assertEqual(result["counts"]["P2"], 0)

    def test_cpp20_host_mall_abi_gemv_and_index_share(self) -> None:
        gxx = shutil.which("g++")
        self.assertIsNotNone(gxx, "g++ is required for hardware-free C++20 host test")
        with tempfile.TemporaryDirectory(prefix="frspec48k_mtp_") as tmp:
            tmp_dir = Path(tmp)
            off_src = tmp_dir / "check_off.cpp"
            off_src.write_text(
                '#include "frspec48k_mtp_gfx1101.cuh"\n'
                'static_assert(STRATA_RX7800XT_FRSPEC48K_MTP == 0);\nint main() { return 0; }\n',
                encoding="utf-8",
            )
            subprocess.run(
                [gxx, "-std=c++20", "-O2", "-Wall", "-Wextra",
                 f"-I{HEADER_PATH.parent}", str(off_src), "-o", str(tmp_dir / "check_off")],
                check=True, capture_output=True, text=True,
            )

            py_ck = curvek_sam.CurveKEvictController()
            py_ck.update_verify_lut(1, 3, 6.75)
            py_ck.update_verify_lut(3, 5, 11.40)
            in_blob = py_ck.to_warm_state_bytes()
            self.assertEqual(len(in_blob), 448)
            self.assertEqual(len(struct.unpack("<28d28d", in_blob)), 56)

            in_lut, out_lut = tmp_dir / "lut_in.bin", tmp_dir / "lut_out.bin"
            in_lut.write_bytes(in_blob)
            harness_src, harness_bin = tmp_dir / "test_proto.cpp", tmp_dir / "test_proto"
            harness_src.write_text(CPP_HARNESS_SRC, encoding="utf-8")

            subprocess.run(
                [gxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-DSTRATA_RX7800XT_FRSPEC48K_MTP=1",
                 f"-I{HEADER_PATH.parent}", str(harness_src), "-o", str(harness_bin)],
                check=True, capture_output=True, text=True,
            )
            proc = _run_binary(harness_bin, [str(in_lut), str(out_lut)])
            metrics = json.loads(proc.stdout.strip())
            self.assertAlmostEqual(metrics["mall_mib"], 56.625, places=6)
            self.assertEqual(metrics["lut_bytes"], 448)
            self.assertLess(metrics["max_abs_err"], 1e-5)
            self.assertEqual(metrics["argmax_full_id"], 247999)
            self.assertEqual(metrics["shares"], 21)

            py_ck.update_verify_lut(2, 4, 8.20)
            cpp_ck = curvek_sam.CurveKEvictController()
            cpp_ck.load_warm_state_bytes(out_lut.read_bytes())
            for b in range(curvek_sam.CURVEK_CTX_BUCKETS):
                for t in range(curvek_sam.CURVEK_LUT_WIDTH):
                    self.assertAlmostEqual(cpp_ck.verify_lut_ms[b][t], py_ck.verify_lut_ms[b][t], places=12)
                    self.assertAlmostEqual(cpp_ck.lut_samples[b][t], py_ck.lut_samples[b][t], places=12)


if __name__ == "__main__":
    unittest.main()
