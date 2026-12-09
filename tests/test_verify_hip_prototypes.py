#!/usr/bin/env python3
"""Unit tests for `tools/verify_hip_prototypes.py`."""
from __future__ import annotations

import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

# Ensure `tools/` is importable regardless of working directory
REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import verify_hip_prototypes as vhp  # noqa: E402


CLEAN_CUH = """#pragma once

#ifndef STRATA_RX7800XT_SAMPLE_PROTO
#define STRATA_RX7800XT_SAMPLE_PROTO 0
#endif

#include <cstdint>

namespace strata::rx7800xt::sample {

struct alignas(16) TileConfig {
    uint32_t tile_m = 64;
    uint32_t tile_n = 64;
    uint32_t lds_bytes = 32256;
    uint32_t group_size = 8;
};

constexpr bool kDefaultEnabled = (STRATA_RX7800XT_SAMPLE_PROTO != 0);

#if STRATA_RX7800XT_SAMPLE_PROTO
__device__ inline void kernel_body() {
    __shared__ __align__(16) float smem[256];
    float4 v{};
    smem[0] = v.x;
}
#endif

}  // namespace strata::rx7800xt::sample
"""


class VerifyHipPrototypesTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_cuh(self, name: str, content: str) -> Path:
        path = self.root / name
        path.write_text(content, encoding="utf-8")
        return path

    def _run_cli(self, *args: str) -> tuple[int, str, str]:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with mock.patch("sys.stdout", out_buf), mock.patch("sys.stderr", err_buf):
            code = vhp.main(list(args))
        return code, out_buf.getvalue(), err_buf.getvalue()

    def test_clean_cuh_passes_without_syntax_check(self) -> None:
        self._write_cuh("clean_proto_gfx1101.cuh", CLEAN_CUH)
        code, stdout, stderr = self._run_cli("--dir", str(self.root), "--json")
        self.assertEqual(code, 0, f"Expected PASS, got stderr={stderr} stdout={stdout}")
        data = json.loads(stdout)
        self.assertEqual(data["status"], "PASS")
        self.assertEqual(data["files_checked"], 1)
        self.assertEqual(data["passed_files"], 1)
        self.assertEqual(data["failed_files"], 0)
        self.assertEqual(data["p0_findings"], 0)
        self.assertTrue(data["results"][0]["has_pragma_once"])
        self.assertEqual(data["results"][0]["opt_in_guards"], ["STRATA_RX7800XT_SAMPLE_PROTO"])

    def test_missing_pragma_once_fails(self) -> None:
        no_pragma = CLEAN_CUH.replace("#pragma once", "// no pragma once")
        self._write_cuh("no_pragma_gfx1101.cuh", no_pragma)
        code, stdout, _ = self._run_cli("--dir", str(self.root), "--json")
        self.assertEqual(code, 1)
        data = json.loads(stdout)
        self.assertEqual(data["status"], "FAIL")
        codes = {v["code"] for v in data["results"][0]["violations"]}
        self.assertIn("MISSING_PRAGMA_ONCE", codes)

    def test_missing_opt_in_guard_fails(self) -> None:
        no_guard = """#pragma once
#include <cstdint>
namespace strata { constexpr uint32_t kWaveSize = 32; }
"""
        self._write_cuh("missing_guard_gfx1101.cuh", no_guard)
        code, stdout, _ = self._run_cli("--dir", str(self.root), "--json")
        self.assertEqual(code, 1)
        data = json.loads(stdout)
        self.assertEqual(data["status"], "FAIL")
        codes = {v["code"] for v in data["results"][0]["violations"]}
        self.assertIn("MISSING_OPT_IN_GUARD", codes)

    def test_default_on_opt_in_guard_fails(self) -> None:
        default_on = """#pragma once
#ifndef STRATA_RX7800XT_BAD_DEFAULT
#define STRATA_RX7800XT_BAD_DEFAULT 1
#endif
"""
        self._write_cuh("default_on_gfx1101.cuh", default_on)
        code, stdout, _ = self._run_cli("--dir", str(self.root), "--json")
        self.assertEqual(code, 1)
        data = json.loads(stdout)
        codes = {v["code"] for v in data["results"][0]["violations"]}
        self.assertIn("MISSING_OPT_IN_GUARD", codes)
        self.assertIn("OPT_IN_GUARD_DEFAULT_ON", codes)

    def test_p0_hazard_strata_kv_fp8_fails(self) -> None:
        fp8_hazard = """#pragma once
#ifndef STRATA_RX7800XT_FP8_HAZARD
#define STRATA_RX7800XT_FP8_HAZARD 0
#endif
#define STRATA_KV_FP8 1
"""
        self._write_cuh("fp8_hazard_gfx1101.cuh", fp8_hazard)
        code, stdout, _ = self._run_cli("--dir", str(self.root), "--json")
        self.assertEqual(code, 1)
        data = json.loads(stdout)
        self.assertEqual(data["status"], "FAIL")
        self.assertGreaterEqual(data["p0_findings"], 1)
        codes = {v["code"] for v in data["results"][0]["violations"]}
        self.assertIn("GFX1101_STRATA_KV_FP8", codes)

    def test_p0_hazard_unaligned_shared_with_vec16_fails(self) -> None:
        unaligned_shared = """#pragma once
#ifndef STRATA_RX7800XT_UNALIGNED_SMEM
#define STRATA_RX7800XT_UNALIGNED_SMEM 0
#endif
#if STRATA_RX7800XT_UNALIGNED_SMEM
__device__ inline void bad_kernel() {
    __shared__ float smem[256];
    float4 v{};
    smem[0] = v.x;
}
#endif
"""
        self._write_cuh("unaligned_smem_gfx1101.cuh", unaligned_shared)
        code, stdout, _ = self._run_cli("--dir", str(self.root), "--json")
        self.assertEqual(code, 1)
        data = json.loads(stdout)
        self.assertEqual(data["status"], "FAIL")
        self.assertGreaterEqual(data["p0_findings"], 1)
        codes = {v["code"] for v in data["results"][0]["violations"]}
        self.assertIn("GFX1101_SHARED_UNALIGNED_16B", codes)

    def test_p0_hazard_nontemporal_and_sdot8_fail(self) -> None:
        isa_hazard = """#pragma once
#ifndef STRATA_RX7800XT_ISA_HAZARD
#define STRATA_RX7800XT_ISA_HAZARD 0
#endif
#if STRATA_RX7800XT_ISA_HAZARD
__device__ inline int bad_isa(const int* p, int a, int b, int c) {
    int x = __builtin_nontemporal_load(p);
    return __builtin_amdgcn_sdot8(a, b, c + x, false);
}
#endif
"""
        self._write_cuh("isa_hazard_gfx1101.cuh", isa_hazard)
        code, stdout, _ = self._run_cli("--dir", str(self.root), "--json")
        self.assertEqual(code, 1)
        data = json.loads(stdout)
        self.assertGreaterEqual(data["p0_findings"], 2)
        codes = {v["code"] for v in data["results"][0]["violations"]}
        self.assertIn("GFX1101_NONTEMPORAL_SLC_MISUSE", codes)
        self.assertIn("GFX1101_FORBIDDEN_CDNA_SDOT8", codes)

    @unittest.skipUnless(shutil.which("g++") is not None, "g++ is required for --check-syntax tests")
    def test_check_syntax_clean_cuh_passes_with_gpp(self) -> None:
        self._write_cuh("syntax_ok_gfx1101.cuh", CLEAN_CUH)
        code, stdout, stderr = self._run_cli("--dir", str(self.root), "--check-syntax", "--json")
        self.assertEqual(code, 0, f"Expected g++ PASS, got stderr={stderr} stdout={stdout}")
        data = json.loads(stdout)
        self.assertEqual(data["status"], "PASS")
        self.assertTrue(data["check_syntax"])
        syn = data["results"][0]["syntax_check"]
        self.assertIsNotNone(syn)
        self.assertTrue(syn["ran"])
        self.assertTrue(syn["passed"])
        self.assertEqual(syn["returncode"], 0)

    @unittest.skipUnless(shutil.which("g++") is not None, "g++ is required for --check-syntax tests")
    def test_check_syntax_broken_cuh_fails_with_gpp(self) -> None:
        broken_cuh = """#pragma once
#ifndef STRATA_RX7800XT_BROKEN_SYNTAX
#define STRATA_RX7800XT_BROKEN_SYNTAX 0
#endif

namespace strata {
    int broken_fn(int x { return x + ; }
}
"""
        self._write_cuh("syntax_bad_gfx1101.cuh", broken_cuh)
        code, stdout, _ = self._run_cli("--dir", str(self.root), "--check-syntax", "--json")
        self.assertEqual(code, 1)
        data = json.loads(stdout)
        self.assertEqual(data["status"], "FAIL")
        syn = data["results"][0]["syntax_check"]
        self.assertTrue(syn["ran"])
        self.assertFalse(syn["passed"])
        self.assertNotEqual(syn["returncode"], 0)
        codes = {v["code"] for v in data["results"][0]["violations"]}
        self.assertIn("SYNTAX_CHECK_FAILED", codes)

    def test_empty_and_missing_directories_fail(self) -> None:
        # Empty directory
        code_empty, stdout_empty, _ = self._run_cli("--dir", str(self.root), "--json")
        self.assertEqual(code_empty, 1)
        data_empty = json.loads(stdout_empty)
        self.assertEqual(data_empty["status"], "FAIL")
        self.assertEqual(data_empty["directory_violations"][0]["code"], "NO_CUH_FILES")

        # Missing directory
        missing_dir = self.root / "does_not_exist"
        code_missing, stdout_missing, _ = self._run_cli("--dir", str(missing_dir), "--json")
        self.assertEqual(code_missing, 1)
        data_missing = json.loads(stdout_missing)
        self.assertEqual(data_missing["status"], "FAIL")
        self.assertEqual(data_missing["directory_violations"][0]["code"], "DIRECTORY_NOT_FOUND")

    def test_all_9_round31_prototypes_batch_with_require_all_9(self) -> None:
        for filename, spec in vhp.ROUND31_PROTOTYPES.items():
            macro = spec.guard_macro if hasattr(spec, "guard_macro") else str(spec)
            stub = (
                "#pragma once\n"
                f"#ifndef {macro}\n"
                f"#define {macro} 0\n"
                "#endif\n"
                "#include <cstdint>\n"
                f"namespace strata::r31 {{ constexpr uint32_t kGuard_{macro} = {macro}; }}\n"
            )
            self._write_cuh(filename, stub)

        args = ["--dir", str(self.root), "--require-all-9", "--json"]
        if shutil.which("g++") is not None:
            args.append("--check-syntax")
        code, stdout, stderr = self._run_cli(*args)
        self.assertEqual(code, 0, f"Expected all-9 PASS, stderr={stderr} stdout={stdout}")
        data = json.loads(stdout)
        self.assertEqual(data["status"], "PASS")
        self.assertEqual(data["files_checked"], 9)
        self.assertEqual(data["passed_files"], 9)
        self.assertEqual(data["p0_findings"], 0)


if __name__ == "__main__":
    unittest.main()
