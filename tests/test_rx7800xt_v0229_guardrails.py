"""Round 27 Strata v0.2.29 assimilation unit tests (Python).

Covers:
  - EMPTY-0229 (a16119dac5): glued code-fence + </think> & multi-token MTP parity
  - #7682: STRATA_DRIVE_TEMP unset 0-SSD guardrail
  - PR #8737: Win11 gfx1101 blocked MTP flags & STRATA_MTP_STOCH_TAU exactness gate
  - #8132: Windows non-ASCII --model / --ple-* path guardrail
  - #8719: --custom-label prepared/ isolation guardrail
  - 43e971d6 R2: 20000-29999 non-ephemeral tuner port & BadStatusLine loopback wrap
  - #8489: hand_set profile override & lever preservation
  - #7911: cross-model run-config collision guard
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import socket
import sys
import tempfile
import threading
import unittest
import urllib.error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "terminal"))

import strata_guard as SG  # noqa: E402
import strata_tune as TUNE  # noqa: E402
_SERVE_IMPORT_ERROR: ModuleNotFoundError | None = None
try:
    from serve.frontend import OutputParser  # noqa: E402
except ModuleNotFoundError as exc:
    OutputParser = None  # type: ignore[assignment]
    _SERVE_IMPORT_ERROR = exc

GOOD_V0229_ENV = {
    "STRATA_HC_Q8": "0",
    "STRATA_HIP_GRAPH": "0",
    "STRATA_HIP_VMM": "0",
    "STRATA_VERIFY_ASYNC_LAUNCH": "0",
    "PAL_DISABLE_SDMA": "1",
}

BASE_Q4_LITE_ARGS = [
    "--conversation-spill-mib", "0",
    "--ple-io", "ram",
    "--conversation-cache-min-free-mib", "6656",
    "--mtp-vocab", "0",
    "--mtp-conf", "0.30",
]


def _feed_chunks(text: str, chunks: list[str]) -> tuple[str, str]:
    if OutputParser is None:
        raise unittest.SkipTest(f"Optional serve dependency unavailable: {_SERVE_IMPORT_ERROR}")
    parser = OutputParser(thinking=True)
    content, reasoning = [], []
    for ch in chunks:
        for ev in parser.feed(ch):
            if ev.kind == "content":
                content.append(ev.text)
            elif ev.kind == "reasoning":
                reasoning.append(ev.text)
    for ev in parser.finish():
        if ev.kind == "content":
            content.append(ev.text)
        elif ev.kind == "reasoning":
            reasoning.append(ev.text)
    return "".join(content), "".join(reasoning)


class TestEmpty0229ThinkFenceFix(unittest.TestCase):
    def test_empty0229_surgical_patch_present_and_well_formed(self) -> None:
        patch_path = ROOT / "tools" / "patches" / "rx7800xt_empty0229_think_fence.patch"
        self.assertTrue(patch_path.exists())
        body = patch_path.read_text(encoding="utf-8")
        self.assertIn("EMPTY-0229", body)
        self.assertIn("terminal/serve/frontend.py", body)

    def test_glued_code_fence_ends_thinking_across_every_split(self) -> None:
        fe_src = (ROOT / "terminal" / "serve" / "frontend.py").read_text(encoding="utf-8")
        if "EMPTY-0229" not in fe_src:
            self.skipTest("frontend.py is pre-v0.2.29; apply tools/patches/rx7800xt_empty0229_think_fence.patch")
        text = "draft\n```python\nx=1\n```</think>```python\ny=2\n```"
        for k in range(len(text) + 1):
            content, reasoning = _feed_chunks(text, [text[:k], text[k:]])
            self.assertEqual(content, "```python\ny=2\n```", f"failed at split k={k}")
            self.assertIn("x=1", reasoning)

    def test_multiline_fence_and_think_tag_mtp_delta_parity(self) -> None:
        fe_src = (ROOT / "terminal" / "serve" / "frontend.py").read_text(encoding="utf-8")
        if "EMPTY-0229" not in fe_src:
            self.skipTest("frontend.py is pre-v0.2.29; apply tools/patches/rx7800xt_empty0229_think_fence.patch")
        text = "draft\n```\ncode\n```\n</think>\n```python\nans()\n```"
        for k in range(len(text) + 1):
            content, _ = _feed_chunks(text, [text[:k], text[k:]])
            self.assertEqual(content, "```python\nans()\n```", f"failed at split k={k}")

    def test_single_backtick_prose_quote_stays_reasoning(self) -> None:
        text = "the closing tag `</think>` ends thinking</think>final answer"
        content, reasoning = _feed_chunks(text, [text])
        self.assertEqual(content, "final answer")
        self.assertIn("`</think>`", reasoning)


class TestV0229PreflightAndMtpGuardrails(unittest.TestCase):
    def test_strata_drive_temp_unset_guardrail(self) -> None:
        ok_rep = SG.run_preflight(env=GOOD_V0229_ENV)
        self.assertTrue(ok_rep.ok)
        chk = next(c for c in ok_rep.checks if c.name == "STRATA_DRIVE_TEMP")
        self.assertEqual(chk.status, "PASS")

        bad_rep = SG.run_preflight(env={**GOOD_V0229_ENV, "STRATA_DRIVE_TEMP": "1"})
        self.assertFalse(bad_rep.ok)
        bad_chk = next(c for c in bad_rep.checks if c.name == "STRATA_DRIVE_TEMP")
        self.assertEqual(bad_chk.status, "FAIL")
        self.assertIn("#7682", bad_chk.detail)

    def test_pr8737_blocked_mtp_flags_rejected_in_preflight_and_tune(self) -> None:
        for flag in ("STRATA_MTP_COND_GRAPH", "STRATA_MTP_DUAL_STREAM", "STRATA_MTP_FAST_PROB_SAMPLE"):
            rep = SG.run_preflight(env={**GOOD_V0229_ENV, flag: "1"})
            self.assertFalse(rep.ok, f"{flag}=1 must fail preflight")
            viols = TUNE.validate_runtime_flags({**GOOD_V0229_ENV, flag: "1"})
            self.assertTrue(any(flag in v for v in viols))
            # Explicit "0" is permitted
            self.assertTrue(SG.run_preflight(env={**GOOD_V0229_ENV, flag: "0"}).ok)
            self.assertEqual(TUNE.validate_runtime_flags({**GOOD_V0229_ENV, flag: "0"}), [])

    def test_pr8737_stoch_tau_requires_top_prob_gate(self) -> None:
        bad = SG.run_preflight(env={
            **GOOD_V0229_ENV,
            "STRATA_SPEC_PROB": "1",
            "STRATA_MTP_STOCH_TAU": "0.15",
            "STRATA_SPEC_PROB_GATE": "pick",
        })
        self.assertFalse(bad.ok)
        ok = SG.run_preflight(env={
            **GOOD_V0229_ENV,
            "STRATA_SPEC_PROB": "1",
            "STRATA_MTP_STOCH_TAU": "0.15",
            "STRATA_SPEC_PROB_GATE": "top",
        })
        self.assertTrue(ok.ok)


class TestV0229PathAndPreparedIsolationGuardrails(unittest.TestCase):
    def _get(self, rep: SG.LaunchArgsAuditReport, name: str) -> SG.CheckResult:
        return next(c for c in rep.checks if c.name == name)

    def test_windows_non_ascii_paths_rejected_and_ascii_passes(self) -> None:
        ok_args = BASE_Q4_LITE_ARGS + [
            "--model", r"K:\Strata\models\Qwen4-35B-A3B-IQ3_XXS.gguf",
            "--ple-gguf", r"K:\Strata\models\Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf",
        ]
        rep_ok = SG.audit_launch_args(ok_args, binary_kind="strata-q4-lite", platform="win32")
        self.assertTrue(rep_ok.ok)
        self.assertEqual(self._get(rep_ok, "windows-ascii-paths").status, "PASS")

        bad_args = BASE_Q4_LITE_ARGS + [
            "--model", r"K:\Strata\models\qwen4.gguf",
            "--ple-gguf", r"C:\Users\太郎\Documents\Strata\PLE-Q8_0.gguf",
        ]
        rep_bad = SG.audit_launch_args(bad_args, binary_kind="strata-q4-lite", platform="win32")
        self.assertFalse(rep_bad.ok)
        self.assertEqual(self._get(rep_bad, "windows-ascii-paths").status, "FAIL")
        self.assertIn("#8132", self._get(rep_bad, "windows-ascii-paths").detail)

    def test_custom_label_prepared_isolation(self) -> None:
        bad_no_dir = SG.audit_launch_args(
            BASE_Q4_LITE_ARGS + ["--custom-label", "ud-akkv3"],
            binary_kind="strata-q4-lite",
            platform="win32",
        )
        self.assertFalse(bad_no_dir.ok)
        self.assertEqual(self._get(bad_no_dir, "custom-label-prepared-isolation").status, "FAIL")

        bad_shared = SG.audit_launch_args(
            BASE_Q4_LITE_ARGS + [
                "--custom-label", "ud-akkv3",
                "--data-dir", r"K:\Strata\data-ud-akkv3",
                "--native", r"K:\Strata\data\models\qwen4-35b-a3b\prepared\UD-Q4_K_XL\trunk40.gguf",
            ],
            binary_kind="strata-q4-lite",
            platform="win32",
        )
        self.assertFalse(bad_shared.ok)

        ok_iso = SG.audit_launch_args(
            BASE_Q4_LITE_ARGS + [
                "--custom-label", "ud-akkv3",
                "--data-dir", r"K:\Strata\custom\ud-akkv3",
                "--model", r"K:\Strata\models\qwen4-ja-ft\shard1.gguf",
            ],
            binary_kind="strata-q4-lite",
            platform="win32",
            default_data_dir=r"K:\Strata\data",
        )
        self.assertTrue(ok_iso.ok)
        self.assertEqual(self._get(ok_iso, "custom-label-prepared-isolation").status, "PASS")



    def test_pr8282_draft_vocab_and_embed_host_guardrails(self) -> None:
        base = [
            "--conversation-spill-mib", "0",
            "--ple-io", "ram",
            "--conversation-cache-min-free-mib", "6656",
            "--mtp-conf", "0.30",
        ]
        # --draft-vocab without --embed-host off fails on 14.50 GiB RX 7800 XT
        bad_eh = SG.audit_launch_args(base + ["--draft-vocab", r"K:\Strata\vocab.bin"], binary_kind="strata-q4-lite", platform="win32")
        self.assertFalse(bad_eh.ok)
        # --draft-vocab + --mtp-screen fails
        bad_scr = SG.audit_launch_args(base + ["--draft-vocab", r"K:\Strata\vocab.bin", "--mtp-screen", "--embed-host", "off"], binary_kind="strata-q4-lite", platform="win32")
        self.assertFalse(bad_scr.ok)
        # --draft-vocab + --embed-host off passes
        ok_dv = SG.audit_launch_args(base + ["--draft-vocab", r"K:\Strata\vocab.bin", "--embed-host", "off"], binary_kind="strata-q4-lite", platform="win32")
        self.assertTrue(ok_dv.ok)

    def test_pr8737_conf_tau_and_2tier_q8_sm60_guardrails(self) -> None:
        bad_conf = SG.run_preflight(env={**GOOD_V0229_ENV, "STRATA_SPEC_PROB": "1", "STRATA_MTP_CONF_TAU": "0.85", "STRATA_SPEC_PROB_GATE": "pick"})
        self.assertFalse(bad_conf.ok)
        bad_sm60 = SG.run_preflight(env={**GOOD_V0229_ENV, "STRATA_MTP_2TIER_VOCAB": "1", "STRATA_MTP_Q8_SM60": "1"})
        self.assertFalse(bad_sm60.ok)

    def test_custom_label_non_ascii_hash_and_token_boundary(self) -> None:
        # Loose substring 'v1' inside 'v10' must fail
        bad_sub = SG.audit_launch_args(
            BASE_Q4_LITE_ARGS + ["--custom-label", "v1", "--data-dir", r"K:\Strata\data-v10"],
            binary_kind="strata-q4-lite",
            platform="win32",
        )
        self.assertFalse(bad_sub.ok)
        # Non-ASCII label falls back to deterministic 8-hex hash token
        import hashlib
        h = hashlib.sha256("日本語テスト".encode("utf-8")).hexdigest()[:8]
        ok_ja = SG.audit_launch_args(
            BASE_Q4_LITE_ARGS + ["--custom-label", "日本語テスト", "--data-dir", rf"K:\Strata\custom-{h}"],
            binary_kind="strata-q4-lite",
            platform="win32",
        )
        self.assertTrue(ok_ja.ok)


class TestV0229TunerPortHandSetAndCollision(unittest.TestCase):
    def test_tuner_port_range_and_allocator(self) -> None:
        self.assertEqual(TUNE.validate_tuner_port(20000), 20000)
        self.assertEqual(TUNE.validate_tuner_port(29999), 29999)
        for bad in (0, 8080, 19999, 30000, 32768, 49152, True):
            with self.assertRaises(TUNE.TunerPortRangeError):
                TUNE.validate_tuner_port(bad)  # type: ignore[arg-type]
        port = TUNE.allocate_tuner_port(rng=random.Random(7))
        self.assertTrue(20000 <= port <= 29999)

    def test_loopback_urlopen_safe_wraps_bad_status_line(self) -> None:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        self.addCleanup(server.close)

        def echo_req() -> None:
            conn, _ = server.accept()
            conn.recv(4096)
            conn.sendall(b"GET /health HTTP/1.1\r\n\r\n")
            conn.close()

        threading.Thread(target=echo_req, daemon=True).start()
        with self.assertRaises(urllib.error.URLError) as cm:
            TUNE.loopback_urlopen_safe(f"http://127.0.0.1:{port}/health", timeout=3.0)
        self.assertIn("BadStatusLine", str(cm.exception))

    def test_hand_set_preservation_and_run_config_collision(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            layout = TUNE.StateLayout(Path(td) / "state", Path(td) / "LEDGER.md")
            layout.ensure_dirs()
            base = TUNE.default_active_profile()
            base["model_name"] = "qwen4-35b-a3b-gsq-rco-iq3_xxs"
            base["levers"]["spec_stack"]["spec_max_k"] = 3
            base = TUNE.mark_hand_set(base, lever="spec_stack", keys=["spec_max_k"])
            layout.active_json.write_text(json.dumps(base, indent=2), encoding="utf-8")

            res = TUNE.promote_lever(
                layout,
                lever="spec_stack",
                new_lever_value={"draft_vocab_size": 0, "spec_max_k": 5, "curvek_enabled": False},
                model_name="qwen4-35b-a3b-gsq-rco-iq3_xxs",
            )
            self.assertEqual(res["preserved_hand_set"], ["spec_max_k"])
            active = json.loads(layout.active_json.read_text(encoding="utf-8"))
            self.assertEqual(active["levers"]["spec_stack"]["spec_max_k"], 3)

            with self.assertRaises(TUNE.RunConfigCollisionError):
                TUNE.promote_lever(
                    layout,
                    lever="spec_stack",
                    new_lever_value={"draft_vocab_size": 0, "spec_max_k": 4, "curvek_enabled": True},
                    model_name="qwen3.8-flash-next-ud-iq4_xs",
                )

            cfg_path = Path(td) / "ud-iq4_xs-256k.json"
            TUNE.write_run_config_safe(cfg_path, {"model_name": "qwen4-35b-a3b-ud-iq4_xs", "port": 24000})
            with self.assertRaises(TUNE.RunConfigCollisionError):
                TUNE.write_run_config_safe(cfg_path, {"model_name": "qwen3.8-flash-next-ud-iq4_xs", "port": 24001})


if __name__ == "__main__":
    unittest.main()
