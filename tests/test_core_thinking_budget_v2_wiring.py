"""Unit tests for opt-in Thinking Budget Controller v2 wiring in serve.server_parts.core.

Run from repo root (or temp overlay):
    python3 -m unittest tests/test_core_thinking_budget_v2_wiring.py tests/test_core_think_split.py -v
"""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

_TERMINAL_DIR = str(Path(__file__).resolve().parents[1] / "terminal")
if _TERMINAL_DIR not in sys.path:
    sys.path.insert(0, _TERMINAL_DIR)

_SERVE_IMPORT_ERROR: ModuleNotFoundError | None = None
try:
    from serve.server_parts.core import (  # noqa: E402
        THINKING_BUDGET_V2_ENV,
        ThinkSplit,
        create_thinking_budget_v2_controller,
        request_timings,
        think_split_metrics,
        thinking_budget_v2_enabled,
        thinking_budget_v2_summary,
    )
except ModuleNotFoundError as exc:
    _SERVE_IMPORT_ERROR = exc


@unittest.skipIf(
    _SERVE_IMPORT_ERROR is not None,
    f"Optional serve dependency unavailable: {_SERVE_IMPORT_ERROR}",
)
class CoreThinkingBudgetV2WiringTests(unittest.TestCase):
    def test_default_off_zero_overhead_and_parity(self):
        env_off = {THINKING_BUDGET_V2_ENV: "0"}
        req = {
            "messages": [{"role": "user", "content": "Fix TypeError traceback in parser.py"}],
            "preserve_thinking": True,
            "reasoning_effort": "high",
        }
        self.assertFalse(thinking_budget_v2_enabled(req, env={}))
        self.assertFalse(thinking_budget_v2_enabled(req, env=env_off))
        self.assertIsNone(create_thinking_budget_v2_controller(req, env={}))
        self.assertIsNone(create_thinking_budget_v2_controller(req, env=env_off))

        # Verify ThinkSplit with default OFF has zero budget_v2 overhead and never early-stops
        splitter = ThinkSplit(req=req, env=env_off)
        self.assertIsNone(splitter.budget_v2)
        self.assertIsNone(splitter.budget_v2_summary())

        r1 = splitter.push("<think>Wait, let me double check. Therefore the answer is 42. Wait, let me verify again.", tokens=400, entropy=0.05)
        self.assertEqual(r1["think"], "Wait, let me double check. Therefore the answer is 42. Wait, let me verify again.")
        self.assertEqual(r1["answer"], "")
        self.assertFalse(r1["should_close"])
        self.assertEqual(r1["close_sequence"], "")
        self.assertIsNone(r1["decision"])

        r2 = splitter.push("</think>Final answer: 42", tokens=10)
        self.assertEqual(r2["think"], "")
        self.assertEqual(r2["answer"], "Final answer: 42")
        self.assertFalse(r2["should_close"])

        # Exact parity in think_split_metrics & request_timings when OFF
        last = {
            "generated": 200,
            "decode_ms": 4500.0,
            "prompt_ms": 250.0,
            "think_tokens": 120,
            "answer_tokens": 80,
            "think_ms": 2000.0,
            "answer_ms": 2500.0,
        }
        metrics_default = think_split_metrics(last, 200)
        metrics_none = think_split_metrics(last, 200, budget_v2=None)
        self.assertEqual(metrics_default, metrics_none)
        self.assertNotIn("thinking_budget_v2", metrics_default)

        timings_default = request_timings(512, 200, last)
        timings_none = request_timings(512, 200, last, budget_v2=None)
        self.assertEqual(timings_default, timings_none)
        self.assertNotIn("thinking_budget_v2", timings_default)

    def test_zero_import_when_disabled(self):
        saved = sys.modules.pop("serve.thinking_budget_v2", None)
        try:
            ctrl = create_thinking_budget_v2_controller({"prompt": "hello"}, env={THINKING_BUDGET_V2_ENV: "0"})
            self.assertIsNone(ctrl)
            self.assertNotIn("serve.thinking_budget_v2", sys.modules)
        finally:
            if saved is not None:
                sys.modules["serve.thinking_budget_v2"] = saved

    def test_opt_in_activation_via_env_and_request_dict(self):
        req_plain = {"prompt": "Implement a binary search function in Python."}
        ctrl_env = create_thinking_budget_v2_controller(req_plain, env={THINKING_BUDGET_V2_ENV: "1"})
        self.assertIsNotNone(ctrl_env)
        self.assertIsNotNone(ctrl_env.current_plan)
        self.assertEqual(ctrl_env.current_plan.regime.value, "CODE_SINGLE")

        req_bool = {"prompt": "日本語で違いを教えてください", "thinking_budget_v2": True}
        ctrl_req = create_thinking_budget_v2_controller(req_bool, env={THINKING_BUDGET_V2_ENV: "0"})
        self.assertIsNotNone(ctrl_req)
        self.assertEqual(ctrl_req.current_plan.regime.value, "JA_CHAT")

        req_cfg = {
            "prompt": "Summarize this long contract specification.",
            "thinking_budget_v2": {
                "regime": "LONG_DOC_QA",
                "enable_trs": True,
                "min_think_max_tokens": 32768,
            },
        }
        ctrl_cfg = create_thinking_budget_v2_controller(req_cfg, env={THINKING_BUDGET_V2_ENV: "0"})
        self.assertIsNotNone(ctrl_cfg)
        self.assertEqual(ctrl_cfg.current_plan.regime.value, "LONG_DOC_QA")

        # Explicit per-request opt-out overrides env=1
        self.assertIsNone(
            create_thinking_budget_v2_controller(
                {"prompt": "hello", "thinking_budget_v2": False},
                env={THINKING_BUDGET_V2_ENV: "1"},
            )
        )
        self.assertIsNone(
            create_thinking_budget_v2_controller(
                {"prompt": "hello", "thinking_budget_v2": {"enabled": False}},
                env={THINKING_BUDGET_V2_ENV: "1"},
            )
        )

    def test_preserve_thinking_and_reasoning_effort_lock_invariants(self):
        req = {
            "messages": [{"role": "user", "content": "Debug KeyError traceback in worker.py"}],
            "preserve_thinking": True,
            "reasoning_effort": "high",
            "chat_template_kwargs": {"preserve_thinking": True, "reasoning_effort": "high"},
            "thinking_budget_v2": True,
        }
        req_snapshot = copy.deepcopy(req)

        splitter = ThinkSplit(req=req, env={THINKING_BUDGET_V2_ENV: "0"})
        # Request dict must never be mutated
        self.assertEqual(req, req_snapshot)
        self.assertTrue(splitter.preserve_thinking)
        self.assertEqual(splitter.locked_reasoning_effort, "high")

        ok, reason = splitter.check_invariants(req)
        self.assertTrue(ok)
        self.assertEqual(reason, "ok")

        # Detect mid-session reasoning_effort drift (KV-busting violation)
        ok_drift, reason_drift = splitter.check_invariants({"preserve_thinking": True, "reasoning_effort": "low"})
        self.assertFalse(ok_drift)
        self.assertIn("reasoning_effort_locked", reason_drift)

        # Detect preserve_thinking=False violation
        ok_pt, reason_pt = splitter.check_invariants({"preserve_thinking": False, "reasoning_effort": "high"})
        self.assertFalse(ok_pt)
        self.assertEqual(reason_pt, "preserve_thinking_violation")

        summary = splitter.budget_v2_summary()
        self.assertIsNotNone(summary)
        self.assertTrue(summary["preserve_thinking"])
        self.assertEqual(summary["reasoning_effort"], "high")

    def test_decs_nrp_critical_step_protection_and_early_stop(self):
        req = {
            "prompt": "Check file status and emit next read_file step.",
            "thinking_budget_v2": {
                "regime": "AGENT_TOOL_ROUTINE",
                "is_agent_turn": True,
                "last_tool_name": "read_file",
                "last_tool_exit_code": 0,
            },
        }
        splitter = ThinkSplit(in_think=True, req=req, env={THINKING_BUDGET_V2_ENV: "0"})

        # Pre-NRP exploratory markers must be protected (no early stop before conclusion anchor)
        step1 = splitter.push("Wait, let me inspect the directory structure first. ", tokens=30)
        self.assertFalse(step1["should_close"])
        self.assertFalse(step1["decision"].nrp_reached)

        step2 = splitter.push("Alternatively, let me check the line numbers before concluding. ", tokens=30)
        self.assertFalse(step2["should_close"])
        self.assertFalse(step2["decision"].nrp_reached)

        # Unclosed <tool_call> must also be protected even after conclusion anchor
        step3 = splitter.push("Therefore the fix is clear. <tool_call>{\"name\":\"read_file\"", tokens=20)
        self.assertFalse(step3["should_close"])
        self.assertEqual(step3["reason"], "protected_unclosed_structure")

        # Close tool_call and emit post-NRP redundant verification loop -> triggers DECS early stop
        step4 = splitter.push("}</tool_call> Wait, let me double check just to be sure.", tokens=25)
        self.assertTrue(step4["should_close"])
        self.assertEqual(step4["close_sequence"], "</think>\n")
        self.assertTrue(step4["reason"].startswith("decs_"))

        summary = splitter.budget_v2_summary()
        self.assertTrue(summary["nrp_reached"])
        self.assertTrue(summary["early_stopped"])
        self.assertGreaterEqual(summary["post_nrp_redundant_markers"], 1)

    def test_eat_entropy_convergence_early_stop_with_nrp_guard(self):
        req = {
            "prompt": "日本語で結論を教えてください",
            "thinking_budget_v2": {"regime": "JA_CHAT"},
        }
        splitter = ThinkSplit(in_think=True, req=req, env={THINKING_BUDGET_V2_ENV: "0"})

        # Low entropy BEFORE NRP conclusion anchor must NOT early-stop
        for i in range(4):
            res = splitter.push(f"前提条件{i}を確認中。", tokens=20, entropy=0.10)
            self.assertFalse(res["should_close"])

        # Reach NRP conclusion anchor, then sustain low-entropy plateau -> EAT convergence exit
        res_concl = splitter.push("したがって、結論はAです。", tokens=20, entropy=0.10)
        triggered = res_concl["should_close"]
        last_res = res_concl
        for i in range(5):
            if triggered:
                break
            last_res = splitter.push(f"補足{i}を整理した。", tokens=15, entropy=0.10)
            triggered = last_res["should_close"]

        self.assertTrue(triggered)
        self.assertEqual(last_res["reason"], "eat_entropy_converged")
        self.assertEqual(last_res["close_sequence"], "</think>\n")

        summary = splitter.budget_v2_summary()
        self.assertTrue(summary["eat_converged"])
        self.assertTrue(summary["nrp_reached"])
        self.assertTrue(summary["early_stopped"])
        self.assertIsNotNone(summary["eat_entropy_ema"])
        self.assertLessEqual(summary["eat_entropy_ema"], 0.40)

    def test_trs_skill_reuse_summary_metadata_in_timings(self):
        req = {
            "messages": [{"role": "user", "content": "Fix AssertionError traceback bug in pytest unit test"}],
            "preserve_thinking": True,
            "reasoning_effort": "medium",
            "thinking_budget_v2": True,
        }
        splitter = ThinkSplit(in_think=True, req=req, env={THINKING_BUDGET_V2_ENV: "0"})
        plan = splitter.budget_v2.current_plan
        self.assertIsNotNone(plan)
        self.assertGreaterEqual(len(plan.retrieved_skills), 1)
        self.assertLess(plan.effective_soft_close_tokens, plan.base_soft_close_tokens)

        summary = thinking_budget_v2_summary(splitter)
        self.assertIsNotNone(summary)
        self.assertTrue(summary["enabled"])
        self.assertTrue(summary["trs_injection_active"])
        self.assertGreaterEqual(summary["trs_skill_count"], 1)
        self.assertIn("skill_id", summary["trs_skills_used"][0])

        last = {
            "generated": 150,
            "decode_ms": 3000.0,
            "prompt_ms": 200.0,
            "think_tokens": 90,
            "answer_tokens": 60,
            "think_ms": 1800.0,
            "answer_ms": 1200.0,
        }
        timings = request_timings(512, 150, last, budget_v2=splitter)
        self.assertEqual(timings["decode_tok_s"], 50.0)
        self.assertEqual(timings["think_tok_s"], 50.0)
        self.assertEqual(timings["answer_tok_s"], 50.0)
        self.assertIn("thinking_budget_v2", timings)
        self.assertEqual(timings["thinking_budget_v2"]["trs_skill_count"], summary["trs_skill_count"])
        self.assertEqual(timings["thinking_budget_v2"]["reasoning_effort"], "medium")
        self.assertTrue(timings["thinking_budget_v2"]["preserve_thinking"])


if __name__ == "__main__":
    unittest.main()
