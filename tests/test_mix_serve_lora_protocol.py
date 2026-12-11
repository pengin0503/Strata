"""Hardware-free unit tests for strata-mix --serve LoRA wire protocol."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVE_DIR = REPO_ROOT / "terminal" / "serve"
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

from mix_serve_adapter import (  # noqa: E402
    LoraAdapterSpec,
    MockMixServeSession,
    parse_mix_serve_line,
)


class MixServeLoraProtocolParseTests(unittest.TestCase):
    def test_parse_info_with_loras_field(self) -> None:
        ev = parse_mix_serve_line(
            "INFO engine=strata-mix-serve-0 arch=qwen4exp_mix1 backend=hip kv=k8v4 loras=2"
        )
        self.assertEqual(ev["kind"], "INFO")
        fields = ev["fields"]
        self.assertEqual(fields["engine"], "strata-mix-serve-0")
        self.assertEqual(fields["arch"], "qwen4exp_mix1")
        self.assertEqual(fields["backend"], "hip")
        self.assertEqual(fields["kv"], "k8v4")
        self.assertEqual(fields["loras"], "2")

    def test_parse_ok_lora_scale_and_generic_ok(self) -> None:
        ev_scale = parse_mix_serve_line("OK LORA_SCALE idx=1 scale=0.75")
        self.assertEqual(
            ev_scale,
            {
                "kind": "OK",
                "command": "LORA_SCALE",
                "fields": {"idx": "1", "scale": "0.75"},
            },
        )

        ev_list = parse_mix_serve_line("OK LORA_LIST count=2")
        self.assertEqual(
            ev_list,
            {
                "kind": "OK",
                "command": "LORA_LIST",
                "fields": {"count": "2"},
            },
        )

        ev_bare_cmd = parse_mix_serve_line("OK PING")
        self.assertEqual(
            ev_bare_cmd,
            {
                "kind": "OK",
                "command": "PING",
                "fields": {},
            },
        )

    def test_parse_lora_line(self) -> None:
        ev = parse_mix_serve_line("LORA 0 scale=1 path=/models/os-ja.gguf")
        self.assertEqual(
            ev,
            {
                "kind": "LORA",
                "index": 0,
                "fields": {"scale": "1", "path": "/models/os-ja.gguf"},
            },
        )

        ev_bad_idx = parse_mix_serve_line("LORA notanint scale=1")
        self.assertEqual(ev_bad_idx["kind"], "UNKNOWN")

    def test_parse_err_line(self) -> None:
        ev = parse_mix_serve_line("ERR lora index out of range: 5 (count=2)")
        self.assertEqual(
            ev,
            {
                "kind": "ERR",
                "message": "lora index out of range: 5 (count=2)",
            },
        )

        ev_empty = parse_mix_serve_line("ERR")
        self.assertEqual(ev_empty, {"kind": "ERR", "message": ""})


class MockMixServeLoraSessionTests(unittest.TestCase):
    def _two_lora_session(self) -> MockMixServeSession:
        return MockMixServeSession(
            max_ctx=196608,
            kv_format="k8v4",
            loras=[
                LoraAdapterSpec(path="/models/os-ja.gguf", scale=1.0, vram_mib=240.0),
                LoraAdapterSpec(path="/models/omp-v3.gguf", scale=0.85, vram_mib=48.0),
            ],
        )

    def test_startup_info_with_zero_and_two_loras(self) -> None:
        s0 = MockMixServeSession()
        info0 = parse_mix_serve_line(s0.startup_lines()[0])
        self.assertEqual(info0["kind"], "INFO")
        self.assertEqual(info0["fields"]["engine"], "strata-mix-serve-0")
        self.assertEqual(info0["fields"]["arch"], "qwen4exp_mix1")
        self.assertEqual(info0["fields"]["backend"], "hip")
        self.assertEqual(info0["fields"]["kv"], "k8v4")
        self.assertEqual(info0["fields"]["loras"], "0")

        s2 = self._two_lora_session()
        info2 = parse_mix_serve_line(s2.startup_lines()[0])
        self.assertEqual(info2["kind"], "INFO")
        self.assertEqual(info2["fields"]["kv"], "k8v4")
        self.assertEqual(info2["fields"]["loras"], "2")

    def test_lora_list_empty_and_populated(self) -> None:
        s0 = MockMixServeSession()
        out0 = [parse_mix_serve_line(line) for line in s0.handle_command("LORA_LIST")]
        self.assertEqual(
            out0,
            [{"kind": "OK", "command": "LORA_LIST", "fields": {"count": "0"}}],
        )

        s2 = self._two_lora_session()
        out2 = [parse_mix_serve_line(line) for line in s2.handle_command("LORA_LIST")]
        self.assertEqual(
            out2,
            [
                {
                    "kind": "LORA",
                    "index": 0,
                    "fields": {"scale": "1", "path": "/models/os-ja.gguf"},
                },
                {
                    "kind": "LORA",
                    "index": 1,
                    "fields": {"scale": "0.85", "path": "/models/omp-v3.gguf"},
                },
                {"kind": "OK", "command": "LORA_LIST", "fields": {"count": "2"}},
            ],
        )

    def test_lora_scale_updates_and_persists_in_lora_list(self) -> None:
        session = self._two_lora_session()

        res1 = [parse_mix_serve_line(line) for line in session.handle_command("LORA_SCALE 1 0.5")]
        self.assertEqual(
            res1,
            [
                {
                    "kind": "OK",
                    "command": "LORA_SCALE",
                    "fields": {"idx": "1", "scale": "0.5"},
                }
            ],
        )
        self.assertEqual(session.loras[1].scale, 0.5)
        self.assertEqual(session.loras[1].vram_mib, 48.0)

        res2 = [parse_mix_serve_line(line) for line in session.handle_command("LORA_SCALE 0 0")]
        self.assertEqual(
            res2,
            [
                {
                    "kind": "OK",
                    "command": "LORA_SCALE",
                    "fields": {"idx": "0", "scale": "0"},
                }
            ],
        )

        listed = [parse_mix_serve_line(line) for line in session.handle_command("LORA_LIST")]
        self.assertEqual(listed[0]["fields"]["scale"], "0")
        self.assertEqual(listed[1]["fields"]["scale"], "0.5")
        self.assertEqual(listed[2], {"kind": "OK", "command": "LORA_LIST", "fields": {"count": "2"}})

    def test_lora_scale_validation_errors_do_not_crash(self) -> None:
        session = self._two_lora_session()
        bad_cmds = [
            "LORA_SCALE -1 0.5",
            "LORA_SCALE 2 0.5",
            "LORA_SCALE 99 1.0",
            "LORA_SCALE 0 nan",
            "LORA_SCALE 0 NaN",
            "LORA_SCALE 0 inf",
            "LORA_SCALE 0 -inf",
            "LORA_SCALE 0 +inf",
            "LORA_SCALE",
            "LORA_SCALE 0",
            "LORA_SCALE 0 0.5 extra",
            "LORA_SCALE abc 0.5",
            "LORA_SCALE 0 notfloat",
            "LORA_LIST extra",
        ]
        for cmd in bad_cmds:
            with self.subTest(cmd=cmd):
                out = session.handle_command(cmd)
                self.assertEqual(len(out), 1)
                parsed = parse_mix_serve_line(out[0])
                self.assertEqual(parsed["kind"], "ERR")
                self.assertTrue(bool(parsed["message"]))

        # Original scales remain untouched after rejected commands
        self.assertEqual(session.loras[0].scale, 1.0)
        self.assertEqual(session.loras[1].scale, 0.85)

        # Empty session rejects index 0
        empty_session = MockMixServeSession()
        err = parse_mix_serve_line(empty_session.handle_command("LORA_SCALE 0 1.0")[0])
        self.assertEqual(err["kind"], "ERR")

    def test_multiturn_gen_and_resume_after_lora_scale(self) -> None:
        session = self._two_lora_session()

        # Turn 1: initial GEN
        t1 = [
            parse_mix_serve_line(line)
            for line in session.handle_command("GEN 4 temperature=0.6 10,20,30")
        ]
        self.assertFalse(any(ev["kind"] == "RESUME" for ev in t1))
        tokens_t1 = [ev["token_id"] for ev in t1 if ev["kind"] == "T"]
        self.assertEqual(tokens_t1, [1001, 1002, 1003, 1004])

        # Adjust LoRA scale mid-session
        scale_ev = parse_mix_serve_line(session.handle_command("LORA_SCALE 1 1.25")[0])
        self.assertEqual(scale_ev["kind"], "OK")
        self.assertEqual(scale_ev["command"], "LORA_SCALE")
        self.assertEqual(scale_ev["fields"], {"idx": "1", "scale": "1.25"})

        # Turn 2: strict prefix extension still emits RESUME 7
        t2_cmd = "GEN 2 temperature=0.0 10,20,30,1001,1002,1003,1004,40,50"
        t2 = [parse_mix_serve_line(line) for line in session.handle_command(t2_cmd)]
        resume_events = [ev for ev in t2 if ev["kind"] == "RESUME"]
        self.assertEqual(len(resume_events), 1)
        self.assertEqual(resume_events[0]["reused_tokens"], 7)

        # Verify LORA_LIST reflects updated scale after multi-turn GEN
        listed = [parse_mix_serve_line(line) for line in session.handle_command("LORA_LIST")]
        self.assertEqual(listed[1]["fields"]["scale"], "1.25")


class MockMixServeAlphaStackLoraTests(unittest.TestCase):
    """Protocol tests for dynamic multi-LoRA scaling workflows on the +alpha stack."""

    ALPHA_STACK_SPECS = (
        LoraAdapterSpec(
            path="/models/loras/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf",
            scale=1.0,
            vram_mib=240.0,
        ),
        LoraAdapterSpec(
            path="/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf",
            scale=0.8,
            vram_mib=48.0,
        ),
        LoraAdapterSpec(
            path="/models/loras/Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf",
            scale=0.7,
            vram_mib=43.0,
        ),
        LoraAdapterSpec(
            path="/models/loras/qwen4_stem_rft_v4.gguf",
            scale=0.5,
            vram_mib=1.0,
        ),
        LoraAdapterSpec(
            path="/models/loras/qwen4_cot_compress_rft.gguf",
            scale=0.8,
            vram_mib=2.0,
        ),
        LoraAdapterSpec(
            path="/models/loras/Qwen4-35B-A3B-Uncensored-LoRA.gguf",
            scale=0.5,
            vram_mib=138.0,
        ),
        LoraAdapterSpec(
            path="/models/loras/Qwen4-35B-A3B-Pi-LoRA-f16.gguf",
            scale=0.5,
            vram_mib=48.0,
        ),
    )
    STEM_RFT_V4_IDX = 3

    def _alpha_stack_session(self, count: int = 7) -> MockMixServeSession:
        return MockMixServeSession(
            max_ctx=196608,
            kv_format="k8v4",
            loras=list(self.ALPHA_STACK_SPECS[:count]),
        )

    def test_lora_list_alpha_stack_4_to_7_adapters(self) -> None:
        for count in (4, 5, 6, 7):
            with self.subTest(count=count):
                session = self._alpha_stack_session(count)
                info = parse_mix_serve_line(session.startup_lines()[0])
                self.assertEqual(info["kind"], "INFO")
                self.assertEqual(info["fields"]["loras"], str(count))

                listed = [parse_mix_serve_line(line) for line in session.handle_command("LORA_LIST")]
                self.assertEqual(len(listed), count + 1)

                lora_events = listed[:-1]
                for idx, ev in enumerate(lora_events):
                    expected = self.ALPHA_STACK_SPECS[idx]
                    self.assertEqual(ev["kind"], "LORA")
                    self.assertEqual(ev["index"], idx)
                    self.assertEqual(ev["fields"]["path"], expected.path)
                    self.assertEqual(ev["fields"]["scale"], f"{expected.scale:g}")

                paths = [ev["fields"]["path"] for ev in lora_events]
                self.assertTrue(any(p.endswith("qwen4_stem_rft_v4.gguf") for p in paths))
                self.assertTrue(
                    any(p.endswith("Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf") for p in paths)
                )

                self.assertEqual(
                    listed[-1],
                    {"kind": "OK", "command": "LORA_LIST", "fields": {"count": str(count)}},
                )

    def test_dynamic_vision_safe_stem_rft_v4_toggle_without_restart(self) -> None:
        session = self._alpha_stack_session(7)
        stem_idx = self.STEM_RFT_V4_IDX
        self.assertTrue(session.loras[stem_idx].path.endswith("qwen4_stem_rft_v4.gguf"))
        self.assertEqual(session.loras[stem_idx].scale, 0.5)

        # Turn 1: text/code request with stem_rft_v4 active at 0.5
        t1 = [
            parse_mix_serve_line(line)
            for line in session.handle_command("GEN 4 temperature=0.6 10,20,30")
        ]
        self.assertEqual([ev["token_id"] for ev in t1 if ev["kind"] == "T"], [1001, 1002, 1003, 1004])

        # Disable stem_rft_v4 for multimodal/vision request without restarting
        off_ev = parse_mix_serve_line(session.handle_command(f"LORA_SCALE {stem_idx} 0.0")[0])
        self.assertEqual(
            off_ev,
            {
                "kind": "OK",
                "command": "LORA_SCALE",
                "fields": {"idx": str(stem_idx), "scale": "0"},
            },
        )
        self.assertFalse(session.closed)
        self.assertEqual(session.loras[stem_idx].scale, 0.0)
        self.assertEqual(session.loras[stem_idx].vram_mib, 1.0)

        listed_off = [parse_mix_serve_line(line) for line in session.handle_command("LORA_LIST")]
        self.assertEqual(listed_off[stem_idx]["fields"]["scale"], "0")
        for idx, spec in enumerate(self.ALPHA_STACK_SPECS):
            if idx != stem_idx:
                self.assertEqual(listed_off[idx]["fields"]["scale"], f"{spec.scale:g}")

        # Turn 2: multimodal request continues on the same live session with prefix reuse
        t2 = [
            parse_mix_serve_line(line)
            for line in session.handle_command("GEN 2 temperature=0.0 10,20,30,1001,1002,1003,1004,40,50")
        ]
        resume_t2 = [ev for ev in t2 if ev["kind"] == "RESUME"]
        self.assertEqual(len(resume_t2), 1)
        self.assertEqual(resume_t2[0]["reused_tokens"], 7)

        # Re-enable stem_rft_v4 back to 0.5 for subsequent text/code request without restarting
        on_ev = parse_mix_serve_line(session.handle_command(f"LORA_SCALE {stem_idx} 0.5")[0])
        self.assertEqual(
            on_ev,
            {
                "kind": "OK",
                "command": "LORA_SCALE",
                "fields": {"idx": str(stem_idx), "scale": "0.5"},
            },
        )
        self.assertFalse(session.closed)
        self.assertEqual(session.loras[stem_idx].scale, 0.5)

        listed_on = [parse_mix_serve_line(line) for line in session.handle_command("LORA_LIST")]
        self.assertEqual(listed_on[stem_idx]["fields"]["scale"], "0.5")
        self.assertEqual(
            listed_on[-1],
            {"kind": "OK", "command": "LORA_LIST", "fields": {"count": "7"}},
        )

        # Turn 3: text/code request continues with prefix reuse intact
        t3 = [
            parse_mix_serve_line(line)
            for line in session.handle_command(
                "GEN 2 temperature=0.6 10,20,30,1001,1002,1003,1004,40,50,1001,1002,60"
            )
        ]
        resume_t3 = [ev for ev in t3 if ev["kind"] == "RESUME"]
        self.assertEqual(len(resume_t3), 1)
        self.assertEqual(resume_t3[0]["reused_tokens"], 11)

    def test_seven_lora_stack_out_of_range_index_errors(self) -> None:
        session = self._alpha_stack_session(7)

        # Boundary valid indices (0 and 6) succeed
        ok_first = parse_mix_serve_line(session.handle_command("LORA_SCALE 0 0.9")[0])
        self.assertEqual(
            ok_first,
            {"kind": "OK", "command": "LORA_SCALE", "fields": {"idx": "0", "scale": "0.9"}},
        )
        ok_last = parse_mix_serve_line(session.handle_command("LORA_SCALE 6 0.6")[0])
        self.assertEqual(
            ok_last,
            {"kind": "OK", "command": "LORA_SCALE", "fields": {"idx": "6", "scale": "0.6"}},
        )

        # Out-of-range indices on a 7-LoRA stack return structured ERR without mutating state
        for bad_idx in (-1, 7, 8, 99):
            with self.subTest(bad_idx=bad_idx):
                out = session.handle_command(f"LORA_SCALE {bad_idx} 0.5")
                self.assertEqual(len(out), 1)
                parsed = parse_mix_serve_line(out[0])
                self.assertEqual(parsed["kind"], "ERR")
                self.assertEqual(
                    parsed["message"],
                    f"lora index out of range: {bad_idx} (count=7)",
                )

        # Scales remain intact after rejected out-of-range requests
        expected_scales = [0.9, 0.8, 0.7, 0.5, 0.8, 0.5, 0.6]
        self.assertEqual([spec.scale for spec in session.loras], expected_scales)


if __name__ == "__main__":
    unittest.main()
