"""Hardware-free static audit & C++20 host tests for gfx1101 MALL dlc MoE prototype."""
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
PROTO_HEADER = REPO_ROOT / "tools" / "patches" / "hip_prototypes" / "mall_dlc_moe_gfx1101.cuh"


def _locate_audit_script() -> Path:
    for path in (
        REPO_ROOT / "tools" / "audit_rdna3_roofline.py",
        Path("/tmp/strata_r31_stage/tools/audit_rdna3_roofline.py"),
    ):
        if path.is_file():
            return path
    raise FileNotFoundError("audit_rdna3_roofline.py not found")


def _run_compiled_binary(exe: Path) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    except PermissionError:
        if hasattr(os, "memfd_create"):
            fd = os.memfd_create(exe.name)
            try:
                os.write(fd, exe.read_bytes())
                return subprocess.run(
                    [f"/proc/self/fd/{fd}"], capture_output=True, text=True, check=False, pass_fds=(fd,)
                )
            finally:
                os.close(fd)
        raise


HOST_TEST_CPP = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "mall_dlc_moe_gfx1101.cuh"

using namespace strata::gfx1101::mall_dlc;

static int fail(const char* msg) { std::fprintf(stderr, "FAIL: %s\n", msg); return 1; }

static int test_srd_and_bounds() {
    alignas(16) uint32_t buf[8] = {
        0x11223344u, 0x55667788u, 0x99AABBCCu, 0xDDEEFF00u,
        0x10203040u, 0x50607080u, 0x90A0B0C0u, 0xD0E0F001u
    };
    const BufferSrd srd = make_raw_srd(buf, sizeof(buf), 0xFFFFu);
    if (srd.base_address() != static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(buf)))
        return fail("SRD base_address mismatch");
    if (srd.stride_bytes() != kGfx11SrdMaxStride) return fail("SRD stride clamp mismatch");
    if (srd.num_records() != sizeof(buf) || srd.flags() != kGfx11RawSrdWord3)
        return fail("SRD num_records or RDNA3 raw flags mismatch");

    LoadPolicyCounters c{};
    const Vec128 v0 = buffer_load_b128_srd(srd, 0u, LoadCachePolicy::MallBypassDlc, &c);
    const Vec128 v1 = buffer_load_b128_srd(srd, 16u, LoadCachePolicy::MallAllocate, &c);
    if (v0.x != buf[0] || v0.y != buf[1] || v0.z != buf[2] || v0.w != buf[3]) return fail("offset 0 mismatch");
    if (v1.x != buf[4] || v1.y != buf[5] || v1.z != buf[6] || v1.w != buf[7]) return fail("offset 16 mismatch");

    for (uint32_t bad_off : {24u, 32u, 0xFFFFFFF8u}) {
        const Vec128 oob = buffer_load_b128_srd(srd, bad_off, LoadCachePolicy::MallBypassDlc, &c);
        if ((oob.x | oob.y | oob.z | oob.w) != 0u) return fail("OOB load did not zero-clamp");
    }
    if (c.oob_clamped_loads != 3u) return fail("oob_clamped_loads mismatch");
    const BufferSrd empty_srd = make_raw_srd(nullptr, 64u);
    if (empty_srd.num_records() != 0u || srd_in_bounds(empty_srd, 0u, 16u)) return fail("Null SRD clamp failed");
    return 0;
}

static int test_dispatch_policy() {
    const bool macro_on = (STRATA_RX7800XT_MALL_DLC_MOE != 0);
    if (default_mall_dlc_enabled() != macro_on) return fail("default_mall_dlc_enabled mismatch");
    if (select_cache_policy(TensorResidencyClass::ColdRoutedMoeWeight) !=
        (macro_on ? LoadCachePolicy::MallBypassDlc : LoadCachePolicy::MallAllocate))
        return fail("ColdRoutedMoeWeight compile-time policy mismatch");
    if (select_cache_policy(TensorResidencyClass::ColdRoutedMoeWeight, true) != LoadCachePolicy::MallBypassDlc)
        return fail("ColdRoutedMoeWeight must use MallBypassDlc when enabled");
    if (select_cache_policy(TensorResidencyClass::ColdRoutedMoeWeight, false) != LoadCachePolicy::MallAllocate)
        return fail("ColdRoutedMoeWeight must stay MallAllocate when disabled");

    for (TensorResidencyClass hot : {
             TensorResidencyClass::SharedExpertWeight, TensorResidencyClass::RouterGateWeight,
             TensorResidencyClass::KvCacheState, TensorResidencyClass::GdnRecurrentState,
             TensorResidencyClass::FrSpecHotBuffer}) {
        if (select_cache_policy(hot, true) != LoadCachePolicy::MallAllocate ||
            select_cache_policy(hot, false) != LoadCachePolicy::MallAllocate)
            return fail("Hot tensor class must remain MallAllocate");
    }
    return 0;
}

static int test_iq3_dequant_and_wave32_dot() {
    constexpr std::size_t kNumBlocks = 4;
    std::vector<IQ3XxsBlock16B> blocks(kNumBlocks);
    std::vector<float> activations(kNumBlocks * kSuperBlockElems);
    double ref_dot = 0.0;

    for (std::size_t b = 0; b < kNumBlocks; ++b) {
        const float d = 0.03125f * static_cast<float>(b + 1);
        uint8_t sub_scales[kSubBlocksPerSuper] = {}, codes[kSuperBlockElems] = {};
        for (int g = 0; g < kSubBlocksPerSuper; ++g) {
            sub_scales[g] = static_cast<uint8_t>((b * 3 + g * 5 + 1) & 0x0F);
            for (int lane = 0; lane < kSubBlockElems; ++lane) {
                const int idx = g * kSubBlockElems + lane;
                const uint8_t code = static_cast<uint8_t>((b * 7 + g * 3 + lane) & 7);
                codes[idx] = code;
                const float x = std::sin(0.17f * static_cast<float>(b * kSuperBlockElems + idx + 1));
                activations[b * kSuperBlockElems + idx] = x;
                ref_dot += static_cast<double>(decode_iq3_weight(d, sub_scales[g], code)) * static_cast<double>(x);
            }
        }
        pack_iq3_xxs_block(blocks[b], d, sub_scales, codes);
    }

    LoadPolicyCounters cold_cnt{}, hot_cnt{};
    const float got_cold = dequant_dot_iq3_xxs_srd_host(
        blocks.data(), activations.data(), kNumBlocks, TensorResidencyClass::ColdRoutedMoeWeight, true, &cold_cnt);
    const float got_hot = dequant_dot_iq3_xxs_srd_host(
        blocks.data(), activations.data(), kNumBlocks, TensorResidencyClass::SharedExpertWeight, true, &hot_cnt);

    const float err_cold = std::fabs(got_cold - static_cast<float>(ref_dot));
    const float err_hot = std::fabs(got_hot - static_cast<float>(ref_dot));
    if (err_cold >= 1e-5f || err_hot >= 1e-5f) {
        std::fprintf(stderr, "FAIL: err_cold=%g err_hot=%g\n", err_cold, err_hot);
        return 1;
    }
    if (cold_cnt.mall_dlc_loads != kNumBlocks * 7u || cold_cnt.mall_alloc_loads != 0u)
        return fail("Cold routed MoE loads must all use dlc bypass");
    if (hot_cnt.mall_alloc_loads != kNumBlocks * 7u || hot_cnt.mall_dlc_loads != 0u)
        return fail("Hot shared expert loads must all use MALL allocate");

    std::printf("OK macro=%d ref=%.6f got=%.6f max_abs_err=%.3e dlc_loads=%llu\n",
                STRATA_RX7800XT_MALL_DLC_MOE, ref_dot, got_cold,
                static_cast<double>(err_cold), static_cast<unsigned long long>(cold_cnt.mall_dlc_loads));
    return 0;
}

int main() {
    return test_srd_and_bounds() || test_dispatch_policy() || test_iq3_dequant_and_wave32_dot();
}
"""


class TestHipProtoMallDlcMoe(unittest.TestCase):
    def test_static_audit_zero_p0_findings(self) -> None:
        self.assertTrue(PROTO_HEADER.is_file(), f"Missing prototype header: {PROTO_HEADER}")
        proc = subprocess.run(
            [sys.executable, str(_locate_audit_script()), "--audit", str(PROTO_HEADER), "--fail-on", "P0", "--json"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, f"audit_rdna3_roofline.py failed:\n{proc.stderr}\n{proc.stdout}")
        sa = json.loads(proc.stdout)["static_audit"]
        self.assertEqual(sa["files_scanned"], 1)
        self.assertEqual(sa["counts"]["P0"], 0, f"Unexpected P0 findings: {sa['findings']}")
        self.assertEqual(sa["counts"]["P1"], 0, f"Unexpected P1 findings: {sa['findings']}")
        self.assertEqual(sa["counts"]["P2"], 0, f"Unexpected P2 findings: {sa['findings']}")

        src = PROTO_HEADER.read_text(encoding="utf-8")
        for needle in ("#define STRATA_RX7800XT_MALL_DLC_MOE 0", "buffer_load_b128", "offen dlc", "__shared__ __align__(16)"):
            self.assertIn(needle, src)

    def test_cpp20_host_srd_policy_and_iq3_dot(self) -> None:
        gxx = shutil.which("g++")
        self.assertIsNotNone(gxx, "g++ is required for C++20 host verification")
        with tempfile.TemporaryDirectory(prefix="mall_dlc_test_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            cpp_file = tmp_path / "host_test.cpp"
            cpp_file.write_text(HOST_TEST_CPP, encoding="utf-8")
            for macro_val in (0, 1):
                exe = tmp_path / f"host_test_m{macro_val}"
                cproc = subprocess.run(
                    [gxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                     f"-DSTRATA_RX7800XT_MALL_DLC_MOE={macro_val}", f"-I{PROTO_HEADER.parent}",
                     str(cpp_file), "-o", str(exe)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(cproc.returncode, 0, f"g++ compile failed (macro={macro_val}):\n{cproc.stderr}")
                rproc = _run_compiled_binary(exe)
                self.assertEqual(rproc.returncode, 0, f"host test failed (macro={macro_val}):\n{rproc.stderr}\n{rproc.stdout}")
                self.assertIn(f"OK macro={macro_val}", rproc.stdout)


if __name__ == "__main__":
    unittest.main()
