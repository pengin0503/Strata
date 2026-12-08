"""Unit tests for Round 25 P0 guardrails in tools/strata_guard.py and tools/strata_tune.py."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.append(str(Path(__file__).resolve().parents[1] / "tools"))
import strata_guard as SG  # noqa: E402
import strata_tune as TUNE  # noqa: E402

GOOD_R25_ENV = {
    "STRATA_HC_Q8": "0",
    "STRATA_HIP_GRAPH": "0",
    "STRATA_HIP_VMM": "0",
    "STRATA_VERIFY_ASYNC_LAUNCH": "0",
    "PAL_DISABLE_SDMA": "1",
}

VALID_STRATA_ARGS = [
    "--model", "K:/models/Qwen4-35B-A3B-UD-IQ3_XXS.gguf",
    "--ple-io", "ram",
    "--conversation-spill-mib", "0",
    "--conversation-cache-min-free-mib", "6656",
]

VALID_Q4_LITE_ARGS = [
    *VALID_STRATA_ARGS,
    "--mtp-vocab", "0",
    "--mtp-conf", "0.30",
]


class TestRound25Guardrails(unittest.TestCase):
    def test_preflight_enforces_strata_rdna23_spec_unset(self) -> None:
        rep_ok = SG.run_preflight(env=GOOD_R25_ENV)
        self.assertTrue(rep_ok.ok)
        spec_checks = [c for c in rep_ok.checks if c.name == "STRATA_RDNA23_SPEC"]
        self.assertEqual(len(spec_checks), 1)
        self.assertEqual(spec_checks[0].status, "PASS")

        rep_empty = SG.run_preflight(env={**GOOD_R25_ENV, "STRATA_RDNA23_SPEC": ""})
        self.assertTrue(rep_empty.ok)

        for bad_val in ("1", "0", "auto"):
            rep_bad = SG.run_preflight(env={**GOOD_R25_ENV, "STRATA_RDNA23_SPEC": bad_val})
            self.assertFalse(rep_bad.ok, f"STRATA_RDNA23_SPEC={bad_val!r} must fail preflight")
            failed = [c for c in rep_bad.checks if c.name == "STRATA_RDNA23_SPEC"]
            self.assertEqual(failed[0].status, "FAIL")
            self.assertIn("0.20", failed[0].detail)

    def test_strata_tune_blocks_rdna23_spec_in_session_and_promotion(self) -> None:
        self.assertEqual(TUNE.validate_runtime_flags(GOOD_R25_ENV), [])
        viols = TUNE.validate_runtime_flags({**GOOD_R25_ENV, "STRATA_RDNA23_SPEC": "1"})
        self.assertTrue(any("STRATA_RDNA23_SPEC" in v for v in viols))

        with tempfile.TemporaryDirectory() as td:
            layout = TUNE.StateLayout(Path(td) / "state", Path(td) / "LEDGER.md")
            called: list[dict[str, str]] = []

            def eval_fn(cand: dict[str, str]) -> dict[str, float]:
                called.append(cand)
                return {"ja_toks": 145.0, "code_toks": 185.0, "p16k_toks": 4300.0}

            res = TUNE.run_tuning_session(
                layout,
                minutes=1,
                candidates=[
                    {"STRATA_RDNA23_SPEC": "1"},
                    {"STRATA_Q8_WAVE": "1"},
                ],
                evaluator=eval_fn,
                lever="runtime_flags",
            )
            self.assertEqual(res["pruned"], 1)
            self.assertEqual(len(called), 1)
            self.assertEqual(called[0], {"STRATA_Q8_WAVE": "1"})

            with self.assertRaises(TUNE.GuardrailViolationError):
                TUNE.promote_lever(
                    layout,
                    lever="runtime_flags",
                    new_lever_value={"STRATA_RDNA23_SPEC": "1"},
                )

    def test_audit_launch_args_strata_and_q4_lite(self) -> None:
        ok_strata = SG.audit_launch_args(VALID_STRATA_ARGS, binary_kind="strata")
        self.assertTrue(ok_strata.ok)

        eq_form = [
            "--ple-io=ram",
            "--conversation-spill-mib=0",
            "--conversation-cache-min-free-mib=6656",
        ]
        self.assertTrue(SG.audit_launch_args(eq_form, binary_kind="strata").ok)

        bad_spill = SG.audit_launch_args(["--ple-io", "ram", "--conversation-cache-min-free-mib", "6656"])
        self.assertFalse(bad_spill.ok)

        bad_free = SG.audit_launch_args(
            ["--ple-io", "ram", "--conversation-spill-mib", "0", "--conversation-cache-min-free-mib", "4096"]
        )
        self.assertFalse(bad_free.ok)

        ok_q4 = SG.audit_launch_args(VALID_Q4_LITE_ARGS, binary_kind="strata-q4-lite")
        self.assertTrue(ok_q4.ok)

        bad_q4_vocab = SG.audit_launch_args([*VALID_STRATA_ARGS, "--mtp-vocab", "65536", "--mtp-conf", "0.30"], binary_kind="strata-q4-lite")
        self.assertFalse(bad_q4_vocab.ok)

        bad_q4_conf = SG.audit_launch_args([*VALID_STRATA_ARGS, "--mtp-vocab", "0", "--mtp-conf", "0.50"], binary_kind="strata-q4-lite")
        self.assertFalse(bad_q4_conf.ok)

    def test_estimate_batch_ram_gib_b2_512k_fail_and_256k_4bit_pass(self) -> None:
        rep_512k = SG.estimate_batch_ram_gib(512, 4, batch_size=2, base_ram_gib=18.0)
        self.assertFalse(rep_512k.ok)
        self.assertEqual(rep_512k.status, "FAIL")
        self.assertEqual(rep_512k.sessions, 3)
        self.assertGreater(rep_512k.total_ram_gib, 25.50)

        rep_256k_q8 = SG.estimate_batch_ram_gib(256, 8, batch_size=2, base_ram_gib=16.0)
        self.assertFalse(rep_256k_q8.ok)
        self.assertTrue(rep_256k_q8.requires_4bit_kv)

        rep_256k_q4_no_env = SG.estimate_batch_ram_gib(256, 4, batch_size=2, base_ram_gib=17.0, env={})
        self.assertFalse(rep_256k_q4_no_env.ok)
        self.assertEqual(rep_256k_q4_no_env.required_env, {"STRATA_BATCH_MTP": "1"})

        rep_256k_q4_ok = SG.estimate_batch_ram_gib(
            256, 4, batch_size=2, base_ram_gib=17.0, env={"STRATA_BATCH_MTP": "1"}
        )
        self.assertTrue(rep_256k_q4_ok.ok)
        self.assertLessEqual(rep_256k_q4_ok.total_ram_gib, 25.50)

    def test_cli_subcommands_audit_args_and_batch_ram(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = SG.main(["audit-args", "--binary-kind", "strata-q4-lite", "--", *VALID_Q4_LITE_ARGS])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])

        buf2 = io.StringIO()
        with patch("sys.stdout", buf2):
            rc2 = SG.main(["batch-ram", "--ctx-k", "512", "--kv-bits", "4", "--batch-size", "2"])
        self.assertEqual(rc2, 1)
        payload2 = json.loads(buf2.getvalue())
        self.assertEqual(payload2["status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
