"""Hardware-free unit tests for terminal/serve/mix_serve_adapter.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVE_DIR = REPO_ROOT / "terminal" / "serve"
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

from mix_serve_adapter import (  # noqa: E402
    MockMixServeSession,
    build_mix_serve_plan,
    compute_safe_prefill_chunk,
    parse_mix_serve_line,
    select_kv_format,
)


class MixServeAdapterTests(unittest.TestCase):
    def test_fp8_kv_is_strictly_rejected(self) -> None:
        with self.assertRaises(ValueError):
            select_kv_format(32768, "fp8")

    def test_auto_kv_selection_by_context_length(self) -> None:
        self.assertEqual(select_kv_format(16384, "auto"), "fp16")
        self.assertEqual(select_kv_format(32768, "auto"), "fp16")
        self.assertEqual(select_kv_format(98304, "auto"), "int8")
        self.assertEqual(select_kv_format(196608, "auto"), "k8v4")
        self.assertEqual(select_kv_format(262144, "auto"), "k8v4")

    def test_192k_display_and_256k_headless_step_down_prefill_chunk_for_512mib_margin(self) -> None:
        display_192k = compute_safe_prefill_chunk(
            n_ctx=196608,
            kv_format="k8v4",
            os_profile="linux-display",
            requested_chunk=2048,
        )
        self.assertLess(display_192k.prefill_chunk, 2048)
        self.assertTrue(display_192k.fits_with_margin)
        self.assertLessEqual(display_192k.estimated_peak_mib, 15360.0 - 512.0)

        display_256k = compute_safe_prefill_chunk(
            n_ctx=262144,
            kv_format="k8v4",
            os_profile="linux-display",
            requested_chunk=2048,
        )
        self.assertEqual(display_256k.prefill_chunk, 256)
        self.assertFalse(display_256k.fits_with_margin)

        headless_256k = compute_safe_prefill_chunk(
            n_ctx=262144,
            kv_format="k8v4",
            os_profile="linux-headless",
            requested_chunk=2048,
        )
        self.assertEqual(headless_256k.prefill_chunk, 256)
        self.assertTrue(headless_256k.fits_with_margin)
        self.assertLessEqual(headless_256k.estimated_peak_mib, 15872.0 - 512.0)

    def test_schema_os_profile_aliases_resolve_correctly(self) -> None:
        budget_disp = compute_safe_prefill_chunk(
            n_ctx=98304,
            kv_format="int8",
            os_profile="ubuntu_2404_display",
        )
        self.assertEqual(budget_disp.os_profile, "linux-display")
        self.assertEqual(budget_disp.safe_cap_mib, 15360)

        budget_hl = compute_safe_prefill_chunk(
            n_ctx=262144,
            kv_format="k8v4",
            os_profile="ubuntu_2404_headless",
        )
        self.assertEqual(budget_hl.os_profile, "linux-headless")
        self.assertEqual(budget_hl.safe_cap_mib, 15872)
        self.assertTrue(budget_hl.fits_with_margin)

    def test_unknown_os_profile_falls_back_to_win11_wddm_cap(self) -> None:
        budget = compute_safe_prefill_chunk(
            n_ctx=32768,
            kv_format="fp16",
            os_profile="unknown-os",
        )
        self.assertEqual(budget.os_profile, "win11-wddm")
        self.assertEqual(budget.safe_cap_mib, 14848)

    def test_build_plan_enforces_invariants_and_mtp_rejection_sampling(self) -> None:
        plan = build_mix_serve_plan(
            binary_path="/opt/strata/strata-mix",
            model_path="/mnt/k-drive/mix-s.mix",
            ple_path="/mnt/k-drive/ple.gguf",
            n_ctx=98304,
            kv_format="auto",
            os_profile="linux-display",
            frspec_profile="48k-ja",
            temperature=0.6,
            base_env={"STRATA_DRIVE_TEMP": "/tmp/forbidden", "PATH": "/usr/bin"},
        )
        self.assertNotIn("STRATA_DRIVE_TEMP", plan.env)
        self.assertIn("STRATA_DRIVE_TEMP", plan.unset_env)
        self.assertEqual(plan.env["STRATA_HC_Q8"], "0")
        self.assertEqual(plan.env["STRATA_KV_FP8"], "0")
        self.assertEqual(plan.env["STRATA_HIP_SAFE_CAP_MIB"], "15360")
        self.assertEqual(plan.env["STRATA_MTP_FRSPEC_PROFILE"], "48k-ja")
        self.assertEqual(plan.env["STRATA_MTP_REJECTION_SAMPLING"], "1")
        self.assertIn("--serve", plan.argv)
        self.assertIn("int8", plan.argv)

    def test_mock_session_wire_protocol_and_multiturn_resume(self) -> None:
        session = MockMixServeSession(max_ctx=196608, kv_format="k8v4")
        startup = [parse_mix_serve_line(line) for line in session.startup_lines()]
        self.assertEqual(startup[0]["kind"], "INFO")
        self.assertEqual(startup[0]["fields"]["engine"], "strata-mix-serve-0")
        self.assertEqual(startup[1]["kind"], "READY")
        self.assertEqual(startup[1]["max_ctx"], 196608)
        self.assertTrue(startup[1]["supports_stop"])

        # Turn 1: fresh prompt, temperature=0.6 -> rejection-sampling MTP mode
        t1 = [parse_mix_serve_line(line) for line in session.handle_command("GEN 4 temperature=0.6 10,20,30")]
        self.assertFalse(any(ev["kind"] == "RESUME" for ev in t1))
        stat1 = [ev for ev in t1 if ev["kind"] == "STAT"][0]
        self.assertEqual(stat1["fields"]["mtp_mode"], "rejection")

        # Turn 2: strict prefix extension -> RESUME 7 (3 prompt + 4 generated)
        t2_cmd = "GEN 2 temperature=0.0 10,20,30,1001,1002,1003,1004,40,50"
        t2 = [parse_mix_serve_line(line) for line in session.handle_command(t2_cmd)]
        resume_events = [ev for ev in t2 if ev["kind"] == "RESUME"]
        self.assertEqual(len(resume_events), 1)
        self.assertEqual(resume_events[0]["reused_tokens"], 7)

        # Turn 3: diverged prompt -> safe fallback with no RESUME
        t3 = [parse_mix_serve_line(line) for line in session.handle_command("GEN 2 99,100,101")]
        self.assertFalse(any(ev["kind"] == "RESUME" for ev in t3))

        # STOP and QUIT
        stop_out = [parse_mix_serve_line(line) for line in session.handle_command("STOP")]
        self.assertEqual(stop_out[0]["kind"], "DONE")
        self.assertEqual(session.handle_command("QUIT"), [])
        self.assertTrue(session.closed)

    def test_server_parts_wiring_and_strict_resume_guard(self) -> None:
        term_dir = str(REPO_ROOT / "terminal")
        if term_dir not in sys.path:
            sys.path.insert(0, term_dir)
        from serve.server_parts.engines import (
            is_mix_serve_config,
            prepare_mix_serve_launch,
            validate_resume_prefix_extension,
        )
        from serve.server_parts.http_api import apply_rx7800xt_autotune_request_overrides

        cfg = {
            "arch": "qwen4exp_mix1",
            "model": "/home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix",
            "ple": "/home/pengin0503/models/ple.gguf",
            "n_ctx": 196608,
            "kv_format": "auto",
            "os_profile": "ubuntu_2404_display",
            "temperature": 0.6,
        }
        self.assertTrue(is_mix_serve_config(cfg, "/opt/strata/strata-mix"))
        args, env = prepare_mix_serve_launch(
            cfg,
            "/opt/strata/strata-mix",
            {"STRATA_DRIVE_TEMP": "1", "PATH": "/usr/bin"},
        )
        self.assertNotIn("--serve", args)
        self.assertIn("k8v4", args)
        self.assertNotIn("STRATA_DRIVE_TEMP", env)
        self.assertEqual(env["STRATA_HC_Q8"], "0")
        self.assertEqual(env["STRATA_KV_FP8"], "0")
        self.assertEqual(env["STRATA_HIP_SAFE_CAP_MIB"], "15360")

        # Strict prefix-extension guard for RESUME n
        self.assertEqual(validate_resume_prefix_extension([1, 2, 3], [1, 2, 3, 4], 3), 3)
        self.assertEqual(validate_resume_prefix_extension([1, 2, 3], [1, 9, 3, 4], 3), 0)
        self.assertEqual(validate_resume_prefix_extension([1, 2], [1, 2, 3], 5), 0)
        self.assertEqual(validate_resume_prefix_extension([], [1, 2], 1), 0)

        # Desktop rx7800xtAutoTune request override helper
        s1 = apply_rx7800xt_autotune_request_overrides(
            {"rx7800xtAutoTune": {"temperature": 0.55}}, {}
        )
        self.assertAlmostEqual(s1["temperature"], 0.55)
        s2 = apply_rx7800xt_autotune_request_overrides(
            {"temperature": 0.0, "rx7800xtAutoTune": {"temperature": 0.55}},
            {"temperature": 0.0},
        )
        self.assertEqual(s2["temperature"], 0.0)

    def test_track14_default_off_preserves_exact_baseline(self) -> None:
        term_dir = str(REPO_ROOT / "terminal")
        if term_dir not in sys.path:
            sys.path.insert(0, term_dir)
        from serve.server_parts.engines import prepare_mix_serve_launch
        from serve.server_parts.http_api import (
            apply_rx7800xt_autotune_request_overrides,
            extract_mix_track1_4_request_options,
        )

        cfg = {
            "arch": "qwen4exp_mix1",
            "model": "/models/mix-s.mix",
            "ple": "/models/ple.gguf",
            "n_ctx": 32768,
            "kv_format": "auto",
            "os_profile": "linux-display",
            "temperature": 0.6,
        }
        _, env_default = prepare_mix_serve_launch(cfg, "/opt/strata/strata-mix", {"PATH": "/usr/bin"})
        for key in (
            "STRATA_MIX_ENABLE_LOSSLESS_SAMPLER",
            "STRATA_MIX_ENABLE_COMPOSITE_DRAFTER",
            "STRATA_MIX_ENABLE_QUALITY_GUARDS",
            "STRATA_MIX_ENABLE_SERVE_SESSION",
            "STRATA_MIX_ENABLE_YARN_LEANSPARSE",
            "STRATA_MIX_ENABLE_JSON_MASK",
            "STRATA_MIX_SAMPLER_PRESET",
            "STRATA_MIX_YARN_TARGET_CTX",
            "STRATA_LORA_ADAPTERS",
        ):
            self.assertNotIn(key, env_default)

        # Explicit False in cfg also leaves env clean when not already set in base_env
        cfg_off = dict(cfg)
        cfg_off["track1_4"] = {
            "enable_lossless_sampler": False,
            "enable_composite_drafter": False,
            "enable_quality_guards": False,
            "enable_serve_session": False,
            "enable_yarn_leansparse": False,
            "enable_json_grammar_mask": False,
        }
        _, env_off = prepare_mix_serve_launch(cfg_off, "/opt/strata/strata-mix", {"PATH": "/usr/bin"})
        self.assertEqual(env_off, env_default)

        # HTTP request with no Track 1-4 fields returns empty dict and leaves sampling untouched
        self.assertEqual(extract_mix_track1_4_request_options({}), {})
        self.assertEqual(
            extract_mix_track1_4_request_options(
                {"rx7800xtAutoTune": {"temperature": 0.5, "enable_lossless_sampler": False}}
            ),
            {},
        )
        self.assertEqual(
            apply_rx7800xt_autotune_request_overrides({"rx7800xtAutoTune": {}}, {"top_p": 0.9}),
            {"top_p": 0.9},
        )

    def test_track14_opt_in_enablement_and_passthrough(self) -> None:
        term_dir = str(REPO_ROOT / "terminal")
        if term_dir not in sys.path:
            sys.path.insert(0, term_dir)
        from serve.server_parts.engines import prepare_mix_serve_launch
        from serve.server_parts.http_api import (
            apply_rx7800xt_autotune_request_overrides,
            extract_mix_track1_4_request_options,
        )

        cfg = {
            "arch": "qwen4exp_mix1",
            "model": "/models/mix-s.mix",
            "ple": "/models/ple.gguf",
            "n_ctx": 262144,
            "kv_format": "auto",
            "os_profile": "linux-headless",
            "track1_4": {
                "enable_lossless_sampler": True,
                "enable_composite_drafter": True,
                "enable_quality_guards": True,
                "enable_serve_session": True,
                "enable_yarn_leansparse": True,
                "enable_json_grammar_mask": True,
                "sampler_preset": "Code_Json",
                "yarn_target_ctx": 524288,
                "lora_adapters": ["LPFchan-v1"],
            },
        }
        _, env = prepare_mix_serve_launch(cfg, "/opt/strata/strata-mix", {"PATH": "/usr/bin"})
        self.assertEqual(env["STRATA_MIX_ENABLE_LOSSLESS_SAMPLER"], "1")
        self.assertEqual(env["STRATA_MIX_ENABLE_COMPOSITE_DRAFTER"], "1")
        self.assertEqual(env["STRATA_MIX_ENABLE_QUALITY_GUARDS"], "1")
        self.assertEqual(env["STRATA_MIX_ENABLE_SERVE_SESSION"], "1")
        self.assertEqual(env["STRATA_MIX_ENABLE_YARN_LEANSPARSE"], "1")
        self.assertEqual(env["STRATA_MIX_ENABLE_JSON_MASK"], "1")
        self.assertEqual(env["STRATA_MIX_SAMPLER_PRESET"], "code_json")
        self.assertEqual(env["STRATA_MIX_YARN_TARGET_CTX"], "524288")
        self.assertEqual(env["STRATA_LORA_ADAPTERS"], "LPFchan-v1")

        # Explicit False overrides a pre-existing "1" in base_env
        _, env_override = prepare_mix_serve_launch(
            {"arch": "qwen4exp_mix1", "model": "/m.mix", "ple": "/p.gguf", "enable_lossless_sampler": False},
            "/opt/strata/strata-mix",
            {"STRATA_MIX_ENABLE_LOSSLESS_SAMPLER": "1"},
        )
        self.assertEqual(env_override["STRATA_MIX_ENABLE_LOSSLESS_SAMPLER"], "0")

        # HTTP request opt-in extraction and autotune sampler_preset hint
        opts = extract_mix_track1_4_request_options(
            {
                "mixTrack14": {
                    "enable_lossless_sampler": True,
                    "enable_yarn_leansparse": True,
                    "sampler_preset": "ja_chat",
                    "yarn_target_ctx": 1048576,
                    "lora_adapters": "OS-Software-ja",
                }
            }
        )
        self.assertEqual(
            opts,
            {
                "enable_lossless_sampler": True,
                "enable_yarn_leansparse": True,
                "sampler_preset": "ja_chat",
                "yarn_target_ctx": 1048576,
                "lora_adapters": ["OS-Software-ja"],
            },
        )
        sampling = apply_rx7800xt_autotune_request_overrides(
            {"rx7800xtAutoTune": {"temperature": 0.45, "samplerPreset": "think_reasoning"}},
            {},
        )
        self.assertAlmostEqual(sampling["temperature"], 0.45)
        self.assertEqual(sampling["sampler_preset"], "think_reasoning")

    def test_track14_hard_lock_and_validation_errors(self) -> None:
        term_dir = str(REPO_ROOT / "terminal")
        if term_dir not in sys.path:
            sys.path.insert(0, term_dir)
        from serve.server_parts.engines import prepare_mix_serve_launch
        from serve.server_parts.http_api import (
            apply_rx7800xt_autotune_request_overrides,
            extract_mix_track1_4_request_options,
        )

        base_cfg = {
            "arch": "qwen4exp_mix1",
            "model": "/models/mix-s.mix",
            "ple": "/models/ple.gguf",
        }

        # Hard-lock rejections in config
        for bad_override in (
            {"hc_q8": True},
            {"kv_fp8": True},
            {"drive_temp": "/tmp/ssd_swap"},
            {"tree_verify": True},
            {"lora_adapters": ["LPFchan-v1", "OS-Software-v2"]},
            {"sampler_preset": "unknown_preset"},
            {"yarn_target_ctx": 131072},
            {"yarn_target_ctx": True},
            {"track1_4": "not-a-dict"},
        ):
            bad_cfg = dict(base_cfg)
            bad_cfg.update(bad_override)
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_override}"):
                prepare_mix_serve_launch(bad_cfg, "/opt/strata/strata-mix", {})

        # Hard-lock & invalid flag rejections in base_env
        for bad_env in (
            {"STRATA_MIX_TREE_VERIFY": "1"},
            {"STRATA_LORA_ADAPTERS": "lpfchan,os-software"},
            {"STRATA_MIX_SAMPLER_PRESET": "bogus"},
            {"STRATA_MIX_YARN_TARGET_CTX": "999999"},
            {"STRATA_MIX_ENABLE_LOSSLESS_SAMPLER": "maybe"},
        ):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for env {bad_env}"):
                prepare_mix_serve_launch(base_cfg, "/opt/strata/strata-mix", bad_env)

        # Hard-lock & validation rejections in HTTP request helpers
        for bad_req in (
            {"track1_4": {"hc_q8": True}},
            {"track1_4": {"kv_fp8": True}},
            {"track1_4": {"tree_verify": True}},
            {"track1_4": {"drive_temp": "/tmp/swap"}},
            {"track1_4": {"lora_adapters": ["LPFchan", "OS-Software"]}},
            {"track1_4": {"sampler_preset": "invalid"}},
            {"track1_4": {"yarn_target_ctx": 65536}},
            {"track1_4": {"enable_lossless_sampler": "yes"}},
            {"mixTrack14": ["bad"]},
        ):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for req {bad_req}"):
                extract_mix_track1_4_request_options(bad_req)

        with self.assertRaises(ValueError):
            apply_rx7800xt_autotune_request_overrides(
                {"rx7800xtAutoTune": {"sampler_preset": "invalid_preset"}},
                {},
            )


if __name__ == "__main__":
    unittest.main()
