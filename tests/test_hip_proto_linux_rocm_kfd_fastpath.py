"""Unit tests for tools/patches/hip_prototypes/linux_rocm_kfd_fastpath_gfx1101.cuh.

Verifies:
- Hard invariants (pragma once, opt-in default OFF, 16B alignment, VGPR <= 120, spill == 0)
- Zero forbidden instructions/modifiers (slc=1, glc=1, __builtin_nontemporal_, v_dot8_i32_i4, sdot8)
- Linux ROCm 10.2 KFD/amdgpu 4-slot SDMA ring with dlc=1 MALL protection
- 2 MiB HugePage / mlock PLE arena validation (0-SSD invariant)
- Strict OS VRAM cap separation (14848 / 15360 / 15872 MiB)
- Compile-time (#if defined(_WIN32)) and runtime WDDM hipGraph capture block
- Lossless verification (Delta KLD == 0.0) under C++20 host compilation (-Wall -Wextra -Werror)
"""

from __future__ import annotations

import pathlib
import subprocess
import tempfile
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
HEADER_PATH = (
    REPO_ROOT
    / "tools"
    / "patches"
    / "hip_prototypes"
    / "linux_rocm_kfd_fastpath_gfx1101.cuh"
)

FORBIDDEN_TOKENS = (
    "slc=1",
    "glc=1",
    "__builtin_nontemporal_",
    "v_dot8_i32_i4",
    "sdot8",
)


def _compile_and_run_cpp(source: str, extra_flags: list[str] | None = None) -> subprocess.CompletedProcess[str]:
    flags = extra_flags or []
    with tempfile.TemporaryDirectory(prefix="strata_kfd_test_") as tmpdir:
        tmp_path = pathlib.Path(tmpdir)
        src_file = tmp_path / "harness.cpp"
        bin_file = tmp_path / "harness"
        src_file.write_text(source, encoding="utf-8")

        compile_cmd = [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{HEADER_PATH.parent}",
            *flags,
            str(src_file),
            "-o",
            str(bin_file),
        ]
        comp = subprocess.run(
            compile_cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        if comp.returncode != 0:
            raise AssertionError(
                f"g++ compilation failed (rc={comp.returncode}):\n"
                f"CMD: {' '.join(compile_cmd)}\n"
                f"STDOUT:\n{comp.stdout}\n"
                f"STDERR:\n{comp.stderr}"
            )
        if comp.stderr.strip():
            raise AssertionError(f"Expected zero compiler warnings, got:\n{comp.stderr}")

        run = subprocess.run(
            [str(bin_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        if run.returncode != 0:
            raise AssertionError(
                f"Test binary failed (rc={run.returncode}):\n"
                f"STDOUT:\n{run.stdout}\n"
                f"STDERR:\n{run.stderr}"
            )
        return run


class TestLinuxRocmKfdFastpath(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(HEADER_PATH.is_file(), f"Missing header: {HEADER_PATH}")
        self.header_text = HEADER_PATH.read_text(encoding="utf-8")

    def test_static_hard_invariants_and_forbidden_tokens(self) -> None:
        self.assertIn("#pragma once", self.header_text)
        self.assertRegex(
            self.header_text,
            r"#ifndef\s+STRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH",
        )
        self.assertRegex(
            self.header_text,
            r"#define\s+STRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH\s+0",
        )
        self.assertIn("alignas(16)", self.header_text)
        self.assertIn("dlc=1", self.header_text)
        self.assertIn("#if defined(_WIN32)", self.header_text)
        self.assertIn("kVramCapMiB_Win11Wddm = 14848u", self.header_text)
        self.assertIn("kVramCapMiB_LinuxDisplay = 15360u", self.header_text)
        self.assertIn("kVramCapMiB_LinuxHeadless = 15872u", self.header_text)

        for token in FORBIDDEN_TOKENS:
            self.assertNotIn(
                token,
                self.header_text,
                f"Forbidden instruction/modifier found in header: {token}",
            )

    def test_cpp20_default_opt_in_off(self) -> None:
        cpp = r"""
#include "linux_rocm_kfd_fastpath_gfx1101.cuh"
#include <cassert>
#include <iostream>

int main() {
    namespace kfd = strata::hip_proto::linux_rocm_kfd;
    static_assert(STRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH == 0);
    static_assert(!kfd::kFastpathOptInEnabled);
    static_assert(!kfd::kHipGraphCaptureAllowed);
    static_assert(alignof(kfd::SharedTile16B) == 16u);
    static_assert(alignof(kfd::SdmaSlotDescriptor) == 16u);
    static_assert(kfd::kExpectedVgprCount <= 120u);
    static_assert(kfd::kVgprSpillCount == 0u);

    assert(!kfd::can_enable_hip_graph_capture(kfd::OsProfile::kWin11Wddm));
    assert(!kfd::can_enable_hip_graph_capture(kfd::OsProfile::kLinuxDisplay));
    assert(!kfd::can_enable_hip_graph_capture(kfd::OsProfile::kLinuxHeadless));

    kfd::SdmaRing4SlotLinuxKfd ring{};
    assert(!ring.initialize(kfd::OsProfile::kLinuxHeadless));
    assert(!ring.kfd_fastpath_active);
    assert(ring.active_slot_capacity == kfd::kSdmaRingSlots_Win11Wddm);

    std::cout << "DEFAULT_OFF_OK\n";
    return 0;
}
"""
        res = _compile_and_run_cpp(cpp)
        self.assertIn("DEFAULT_OFF_OK", res.stdout)

    def test_cpp20_linux_rocm_kfd_fastpath_opt_in_on(self) -> None:
        cpp = r"""
#include "linux_rocm_kfd_fastpath_gfx1101.cuh"
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>

int main() {
    namespace kfd = strata::hip_proto::linux_rocm_kfd;
    static_assert(STRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH == 1);
    static_assert(kfd::kFastpathOptInEnabled);
    static_assert(kfd::kCompileTimeIsLinuxKfd);
    static_assert(!kfd::kCompileTimeIsWin32);
    static_assert(kfd::kHipGraphCaptureAllowed);
    static_assert(kfd::kExpectedVgprCount <= 120u);
    static_assert(kfd::kVgprSpillCount == 0u);

    // 1. OS VRAM caps strict separation
    static_assert(kfd::kVramCapMiB_Win11Wddm == 14848u);
    static_assert(kfd::kVramCapMiB_LinuxDisplay == 15360u);
    static_assert(kfd::kVramCapMiB_LinuxHeadless == 15872u);
    assert(kfd::vram_cap_mib_for(kfd::OsProfile::kWin11Wddm) == 14848u);
    assert(kfd::vram_cap_mib_for(kfd::OsProfile::kLinuxDisplay) == 15360u);
    assert(kfd::vram_cap_mib_for(kfd::OsProfile::kLinuxHeadless) == 15872u);
    assert(kfd::fits_vram_cap(14848u, kfd::OsProfile::kWin11Wddm));
    assert(!kfd::fits_vram_cap(14849u, kfd::OsProfile::kWin11Wddm));
    assert(kfd::fits_vram_cap(15360u, kfd::OsProfile::kLinuxDisplay));
    assert(!kfd::fits_vram_cap(15361u, kfd::OsProfile::kLinuxDisplay));
    assert(kfd::fits_vram_cap(15872u, kfd::OsProfile::kLinuxHeadless));
    assert(!kfd::fits_vram_cap(15873u, kfd::OsProfile::kLinuxHeadless));

    // 2. hipGraph capture policy: allowed on Linux ROCm 10.2+, blocked on WDDM
    assert(!kfd::can_enable_hip_graph_capture(kfd::OsProfile::kWin11Wddm));
    assert(kfd::can_enable_hip_graph_capture(kfd::OsProfile::kLinuxDisplay));
    assert(kfd::can_enable_hip_graph_capture(kfd::OsProfile::kLinuxHeadless));

    const auto pol_wddm = kfd::evaluate_hip_graph_policy(kfd::OsProfile::kWin11Wddm, 10u, 2u);
    assert(!pol_wddm.runtime_allowed);
    assert(pol_wddm.blocked_by_wddm_guard);

    const auto pol_old_rocm = kfd::evaluate_hip_graph_policy(kfd::OsProfile::kLinuxHeadless, 10u, 1u);
    assert(!pol_old_rocm.runtime_allowed);
    assert(!pol_old_rocm.blocked_by_wddm_guard);

    const auto pol_linux = kfd::evaluate_hip_graph_policy(kfd::OsProfile::kLinuxHeadless, 10u, 2u);
    assert(pol_linux.runtime_allowed);
    assert(!pol_linux.blocked_by_wddm_guard);

    // 3. 4-slot SDMA ring descriptor (PLE Q5_1, Pre-gated MoE, Tier-1 KV, ZR-GDN Anchor)
    kfd::SdmaRing4SlotLinuxKfd ring{};
    assert(!ring.initialize(kfd::OsProfile::kWin11Wddm));
    assert(ring.active_slot_capacity == 2u);

    assert(ring.initialize(kfd::OsProfile::kLinuxHeadless));
    assert(ring.active_slot_capacity == 4u);
    assert(ring.enqueue_lane(kfd::SdmaLane::kPleQ5_1, 0x200000u, 0x400000u, 4096u, 1u));
    assert(ring.enqueue_lane(kfd::SdmaLane::kPreGatedMoe, 0x201000u, 0x401000u, 4096u, 1u));
    assert(ring.enqueue_lane(kfd::SdmaLane::kTier1KvPromote, 0x202000u, 0x402000u, 4096u, 1u));
    assert(ring.enqueue_lane(kfd::SdmaLane::kZrGdnAnchor, 0x203000u, 0x403000u, 4096u, 1u));

    // Reject non-dlc=1 flag
    kfd::SdmaRing4SlotLinuxKfd dlc_check_ring{};
    assert(dlc_check_ring.initialize(kfd::OsProfile::kLinuxDisplay));
    assert(!dlc_check_ring.enqueue_lane(kfd::SdmaLane::kPleQ5_1, 0x200000u, 0x400000u, 4096u, 0u));

    const auto summary = ring.inspect_pipeline();
    assert(summary.valid);
    assert(summary.active_slots == 4u);
    assert(summary.contention_count == 0u);
    assert(summary.all_dlc_protected);

    // 4. 2 MiB HugePage / mlock PLE arena validation (0-SSD)
    constexpr std::uintptr_t kValidBase = 16u * kfd::kHugePageSizeBytes;
    constexpr std::size_t kValidSize = 512u * kfd::kHugePageSizeBytes;  // 1 GiB
    kfd::PleHugePageArenaDesc valid_arena{
        kValidBase,
        kValidSize,
        true,
        true,
        true,
        0u,
    };
    assert(kfd::validate_ple_hugepage_arena(valid_arena, kfd::OsProfile::kLinuxDisplay) ==
           kfd::ArenaValidationStatus::kOk);
    assert(kfd::validate_ple_hugepage_arena(valid_arena, kfd::OsProfile::kWin11Wddm) ==
           kfd::ArenaValidationStatus::kBlockedByWddm);

    auto bad_base = valid_arena;
    bad_base.base_addr += 4096u;
    assert(kfd::validate_ple_hugepage_arena(bad_base, kfd::OsProfile::kLinuxHeadless) ==
           kfd::ArenaValidationStatus::kNullOrMisalignedBase);

    auto bad_size = valid_arena;
    bad_size.size_bytes += 4096u;
    assert(kfd::validate_ple_hugepage_arena(bad_size, kfd::OsProfile::kLinuxHeadless) ==
           kfd::ArenaValidationStatus::kZeroOrMisalignedSize);

    auto not_mlocked = valid_arena;
    not_mlocked.mlock_pinned = false;
    assert(kfd::validate_ple_hugepage_arena(not_mlocked, kfd::OsProfile::kLinuxHeadless) ==
           kfd::ArenaValidationStatus::kNotMlockPinned);

    auto not_huge = valid_arena;
    not_huge.hugepage_2mib_backed = false;
    assert(kfd::validate_ple_hugepage_arena(not_huge, kfd::OsProfile::kLinuxHeadless) ==
           kfd::ArenaValidationStatus::kNotHugePageBacked);

    auto ssd_fault = valid_arena;
    ssd_fault.ssd_page_faults = 1u;
    assert(kfd::validate_ple_hugepage_arena(ssd_fault, kfd::OsProfile::kLinuxHeadless) ==
           kfd::ArenaValidationStatus::kSsdPagingViolation);

    // 5. Lossless verification (Delta KLD == 0.0)
    std::array<float, 128u> logits{};
    for (std::size_t i = 0u; i < logits.size(); ++i) {
        logits[i] = static_cast<float>((static_cast<int>(i) - 64) * 0.125f);
    }
    const auto verify = kfd::verify_lossless_fastpath(
        logits.data(), logits.size(), kfd::OsProfile::kLinuxHeadless);
    assert(verify.passed);
    assert(verify.delta_kld == 0.0);
    assert(verify.max_abs_diff == 0.0f);
    assert(verify.verified_elements == logits.size());
    assert(verify.vgpr_count <= 120u);
    assert(verify.vgpr_spill_count == 0u);

    // WDDM must refuse lossless fastpath staging
    const auto verify_wddm = kfd::verify_lossless_fastpath(
        logits.data(), logits.size(), kfd::OsProfile::kWin11Wddm);
    assert(!verify_wddm.passed);

    std::cout << "LINUX_KFD_FASTPATH_OK delta_kld=" << verify.delta_kld << "\n";
    return 0;
}
"""
        res = _compile_and_run_cpp(
            cpp,
            extra_flags=["-DSTRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH=1"],
        )
        self.assertIn("LINUX_KFD_FASTPATH_OK delta_kld=0", res.stdout)

    def test_cpp20_win32_compile_time_wddm_hard_block(self) -> None:
        cpp = r"""
#include "linux_rocm_kfd_fastpath_gfx1101.cuh"
#include <cassert>
#include <iostream>

int main() {
    namespace kfd = strata::hip_proto::linux_rocm_kfd;
    // Even with opt-in macro forced to 1, _WIN32 must structurally block hipGraph & KFD fastpath
    static_assert(STRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH == 1);
    static_assert(kfd::kCompileTimeIsWin32);
    static_assert(!kfd::kCompileTimeIsLinuxKfd);
    static_assert(!kfd::kHipGraphCaptureAllowed);

    assert(!kfd::can_enable_hip_graph_capture(kfd::OsProfile::kWin11Wddm, true));
    assert(!kfd::can_enable_hip_graph_capture(kfd::OsProfile::kLinuxDisplay, true));
    assert(!kfd::can_enable_hip_graph_capture(kfd::OsProfile::kLinuxHeadless, true));

    const auto pol = kfd::evaluate_hip_graph_policy(kfd::OsProfile::kLinuxHeadless, 10u, 2u, true);
    assert(!pol.compile_time_allowed);
    assert(!pol.runtime_allowed);
    assert(pol.blocked_by_wddm_guard);

    kfd::SdmaRing4SlotLinuxKfd ring{};
    assert(!ring.initialize(kfd::OsProfile::kLinuxHeadless, true));
    assert(!ring.kfd_fastpath_active);
    assert(ring.active_slot_capacity == 2u);

    kfd::PleHugePageArenaDesc arena{
        16u * kfd::kHugePageSizeBytes,
        64u * kfd::kHugePageSizeBytes,
        true,
        true,
        true,
        0u,
    };
    assert(kfd::validate_ple_hugepage_arena(arena, kfd::OsProfile::kLinuxHeadless, true) ==
           kfd::ArenaValidationStatus::kBlockedByWddm);

    std::cout << "WIN32_HARD_BLOCK_OK\n";
    return 0;
}
"""
        res = _compile_and_run_cpp(
            cpp,
            extra_flags=[
                "-D_WIN32",
                "-DSTRATA_RX7800XT_LINUX_ROCM_KFD_FASTPATH=1",
            ],
        )
        self.assertIn("WIN32_HARD_BLOCK_OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
