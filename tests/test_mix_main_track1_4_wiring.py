import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest


class TestMixMainTrack14Wiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.test_dir = pathlib.Path(__file__).resolve().parent
        cls.repo_root = cls.test_dir.parent
        cls.mix_main_path = cls.repo_root / "engine" / "src" / "mix" / "mix_main.cpp"
        cls.facade_path = (
            cls.repo_root / "engine" / "src" / "mix" / "mix_track1_4_runtime_facade.hpp"
        )
        cls.mix_main_src = cls.mix_main_path.read_text(encoding="utf-8")

    def test_files_exist(self) -> None:
        self.assertTrue(self.mix_main_path.is_file(), f"Missing {self.mix_main_path}")
        self.assertTrue(self.facade_path.is_file(), f"Missing {self.facade_path}")

    def test_includes_facade_header(self) -> None:
        self.assertIn('#include "mix_track1_4_runtime_facade.hpp"', self.mix_main_src)
        self.assertIn("#include <random>", self.mix_main_src)

    def test_opt_in_default_off_wiring(self) -> None:
        self.assertIn(
            "const auto track14_env = strata::mix::parse_config_from_process_env();",
            self.mix_main_src,
        )
        self.assertIn(
            "const bool track14_active = !track14_cfg.is_exact_baseline_mode();",
            self.mix_main_src,
        )
        self.assertIn(
            "std::unique_ptr<strata::mix::Track14RuntimeFacade> track14_facade;",
            self.mix_main_src,
        )
        self.assertIn("if (track14_active) {", self.mix_main_src)
        # All runtime hooks must be strictly guarded by track14_facade
        self.assertGreaterEqual(self.mix_main_src.count("if (track14_facade"), 4)

    def test_cli_flags_present(self) -> None:
        expected_flags = [
            "--track14-lossless-sampler",
            "--track14-sampler-preset",
            "--track14-composite-drafter",
            "--track14-quality-guards",
            "--track14-json-mask",
            "--track14-serve-session",
            "--track14-yarn-leansparse",
            "--track14-yarn-target-ctx",
            "--track14-seed",
            "--track14-status",
        ]
        for flag in expected_flags:
            self.assertIn(flag, self.mix_main_src, f"Missing CLI flag {flag}")

    def test_hard_lock_and_baseline_invariants_present(self) -> None:
        self.assertIn("STRATA_KV_FP8=0 invariant", self.mix_main_src)
        self.assertIn("strata::mix::validate_config(track14_cfg)", self.mix_main_src)
        self.assertIn("track14_cfg.lora_adapters.size() > 1", self.mix_main_src)
        self.assertIn("single LoRA only invariant violated", self.mix_main_src)
        self.assertIn("0-SSD   : pswpin_delta=%llu, pswpout_delta=%llu (%s)", self.mix_main_src)

    def test_cpp17_wiring_compile_and_behavior(self) -> None:
        cpp_code = r"""
#include "engine/src/mix/mix_track1_4_runtime_facade.hpp"
#include <cassert>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

int main() {
    // 1. Default OFF: empty env -> exact baseline mode, facade not instantiated.
    {
        strata::mix::EnvMap empty_env;
        const auto parsed = strata::mix::parse_config_from_env(empty_env);
        assert(parsed.validation.ok);
        assert(parsed.config.is_exact_baseline_mode());
        const bool track14_active = !parsed.config.is_exact_baseline_mode();
        assert(!track14_active);
        std::unique_ptr<strata::mix::Track14RuntimeFacade> facade;
        assert(facade == nullptr);
    }

    // 2. Hard-lock invariants rejected.
    {
        strata::mix::EnvMap env_q8{{"STRATA_HC_Q8", "1"}};
        assert(!strata::mix::parse_config_from_env(env_q8).validation.ok);

        strata::mix::EnvMap env_fp8{{"STRATA_KV_FP8", "1"}};
        assert(!strata::mix::parse_config_from_env(env_fp8).validation.ok);

        strata::mix::EnvMap env_ssd{{"STRATA_DRIVE_TEMP", "/tmp/ssd_spill"}};
        assert(!strata::mix::parse_config_from_env(env_ssd).validation.ok);

        strata::mix::EnvMap env_tv{{"STRATA_MIX_TREE_VERIFY", "1"}};
        assert(!strata::mix::parse_config_from_env(env_tv).validation.ok);

        strata::mix::EnvMap env_lora{{"STRATA_LORA_ADAPTERS", "lpfchan,os-software"}};
        const auto res_lora = strata::mix::parse_config_from_env(env_lora);
        assert(!res_lora.validation.ok);
        assert(res_lora.config.lora_adapters.size() > 1);
    }

    // 3. Opt-in active path exercises begin_turn, LosslessSampler::sample, propose_speculative_step, commit_turn, status_summary.
    {
        strata::mix::EnvMap opt_env{
            {"STRATA_MIX_ENABLE_LOSSLESS_SAMPLER", "1"},
            {"STRATA_MIX_SAMPLER_PRESET", "code_json"},
            {"STRATA_MIX_ENABLE_COMPOSITE_DRAFTER", "1"},
            {"STRATA_MIX_ENABLE_QUALITY_GUARDS", "1"},
            {"STRATA_MIX_ENABLE_SERVE_SESSION", "1"},
            {"STRATA_MIX_ENABLE_YARN_LEANSPARSE", "1"},
            {"STRATA_MIX_YARN_TARGET_CTX", "524288"},
        };
        const auto parsed = strata::mix::parse_config_from_env(opt_env);
        assert(parsed.validation.ok);
        assert(!parsed.config.is_exact_baseline_mode());

        auto facade = std::make_unique<strata::mix::Track14RuntimeFacade>(parsed.config);
        std::mt19937_64 rng(42ULL);
        std::vector<int32_t> prompt_ids{10, 20, 30, 10, 20};
        const auto tb = facade->begin_turn("Write JSON", prompt_ids);
        assert(!tb.exact_baseline_mode);
        assert(tb.active_preset == strata::mix::SamplerPreset::CodeJson);
        assert(tb.active_yarn_scale > 1.0);

        std::vector<float> logits{0.1f, 5.0f, 0.2f, 0.3f};
        const int32_t tok = strata::mix::LosslessSampler::sample(
            logits, prompt_ids, facade->active_sampler_config(), rng);
        assert(tok >= 0 && tok < 4);

        const auto prop = facade->propose_speculative_step(2);
        assert(!prop.tree_verify_allowed);

        assert(facade->commit_turn(1ULL, prompt_ids, {}));
        const auto st = facade->status_summary();
        assert(!st.exact_baseline_mode);
        assert(st.saved_checkpoints == 1);
        assert(st.yarn_target_ctx == 524288u);
    }

    std::cout << "MIX_MAIN_TRACK1_4_WIRING_OK\n";
    return 0;
}
"""
        gpp = shutil.which("g++")
        if not gpp:
            self.skipTest("g++ not available on this host")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            ext = ".exe" if os.name == "nt" else ""
            src_path = tmp / "check_wiring.cpp"
            bin_path = tmp / f"check_wiring{ext}"
            src_path.write_text(cpp_code, encoding="utf-8")
            compile_proc = subprocess.run(
                [
                    gpp,
                    "-std=c++17",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{self.repo_root}",
                    str(src_path),
                    "-o",
                    str(bin_path),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(
                compile_proc.returncode,
                0,
                f"g++ failed:\nSTDOUT:\n{compile_proc.stdout}\nSTDERR:\n{compile_proc.stderr}",
            )
            self.assertEqual(compile_proc.stderr.strip(), "")
            run_proc = subprocess.run(
                [str(bin_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(
                run_proc.returncode,
                0,
                f"Binary failed:\nSTDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}",
            )
            self.assertIn("MIX_MAIN_TRACK1_4_WIRING_OK", run_proc.stdout)


if __name__ == "__main__":
    unittest.main()
