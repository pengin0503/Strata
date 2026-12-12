"""Cross-language parity tests between Python mix_serve_adapter and Desktop JS bridge."""

from __future__ import annotations

import shutil
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVE_DIR = REPO_ROOT / "terminal" / "serve"
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

from mix_serve_adapter import (  # noqa: E402
    KV_MIB_PER_1K,
    OS_VRAM_CAPS_MIB,
    compute_safe_prefill_chunk,
)

JS_BRIDGE = REPO_ROOT / "app" / "host" / "src" / "lib" / "mixServeDesktopBridge.mjs"
JS_TEST = REPO_ROOT / "app" / "host" / "tests" / "mix-serve-desktop-bridge.test.mjs"
TSX_RING = REPO_ROOT / "app" / "host" / "src" / "components" / "rx7800xt" / "Rx7800XtContextRing.tsx"
TSX_BAR = REPO_ROOT / "app" / "host" / "src" / "components" / "rx7800xt" / "Rx7800XtMixDesktopBar.tsx"
TSX_THINK = REPO_ROOT / "app" / "host" / "src" / "components" / "rx7800xt" / "Rx7800XtThinkingPanel.tsx"
TSX_NATIVE_MODELS = REPO_ROOT / "app" / "host" / "src" / "components" / "NativeModels.tsx"
TSX_CHAT_PICKER = REPO_ROOT / "app" / "host" / "src" / "components" / "ChatModelPicker.tsx"
TSX_REASONING = REPO_ROOT / "app" / "host" / "src" / "components" / "ReasoningBlock.tsx"
TS_STORE = REPO_ROOT / "app" / "host" / "src" / "lib" / "store.ts"


class MixServeDesktopParityTests(unittest.TestCase):
    def test_desktop_files_exist_and_keep_invariants(self) -> None:
        self.assertTrue(JS_BRIDGE.is_file())
        self.assertTrue(JS_TEST.is_file())
        self.assertTrue(TSX_RING.is_file())
        self.assertTrue(TSX_BAR.is_file())
        self.assertTrue(TSX_THINK.is_file())

        bridge_src = JS_BRIDGE.read_text(encoding="utf-8")
        for cap in OS_VRAM_CAPS_MIB.values():
            self.assertIn(str(cap), bridge_src)
        for rate in KV_MIB_PER_1K.values():
            self.assertIn(str(rate), bridge_src)
        self.assertIn("12.437", bridge_src)
        self.assertIn('STRATA_KV_FP8: "0"', bridge_src)
        self.assertNotRegex(bridge_src, r"""STRATA_KV_FP8\s*:\s*["']?1["']?""")
        self.assertIn('unsetEnv: ["STRATA_DRIVE_TEMP"]', bridge_src)
        self.assertNotRegex(bridge_src, r"""STRATA_DRIVE_TEMP\s*:\s*["'][^"']+["']""")
        self.assertIn("saveLastLoadedModel", bridge_src)
        self.assertIn("loadDesktopMixUiPrefs", bridge_src)

        ring_src = TSX_RING.read_text(encoding="utf-8")
        self.assertIn("Rx7800XtMixBarToggleButton", ring_src)
        self.assertIn("Rx7800XtMixDesktopBar", ring_src)
        self.assertIn("strata:rx7800xt-reload-model", ring_src)

        bar_src = TSX_BAR.read_text(encoding="utf-8")
        self.assertIn("Rx7800XtMixBarToggleButton", bar_src)
        self.assertIn('type="range"', bar_src)
        self.assertIn("常時表示", bar_src)

        think_src = TSX_THINK.read_text(encoding="utf-8")
        self.assertIn("Rx7800XtThinkingPanel", think_src)
        self.assertIn("思考を伸ばして再生成", think_src)

        self.assertTrue(TSX_NATIVE_MODELS.is_file())
        native_models_src = TSX_NATIVE_MODELS.read_text(encoding="utf-8")
        self.assertIn("saveLastLoadedModel", native_models_src)
        self.assertIn("saveLastLoadedModel({", native_models_src)

        self.assertTrue(TSX_CHAT_PICKER.is_file())
        chat_picker_src = TSX_CHAT_PICKER.read_text(encoding="utf-8")
        self.assertGreaterEqual(chat_picker_src.count("saveLastLoadedModel({"), 3)

        self.assertTrue(TSX_REASONING.is_file())
        reasoning_src = TSX_REASONING.read_text(encoding="utf-8")
        self.assertIn("<Rx7800XtThinkingPanel", reasoning_src)
        self.assertIn("extendActiveSessionThinkingBudget", reasoning_src)
        self.assertIn("prefillTokS={", reasoning_src)
        self.assertIn("decodeTokS={", reasoning_src)

        self.assertTrue(TS_STORE.is_file())
        store_src = TS_STORE.read_text(encoding="utf-8")
        self.assertIn("strata:rx7800xt-mix-config", store_src)
        self.assertIn("strata:rx7800xt-reload-model", store_src)
        self.assertIn("nativeAction('operations'", store_src)
        self.assertIn("loadVariant(", store_src)

    def test_python_and_js_256k_budget_agree(self) -> None:
        py_display_192k = compute_safe_prefill_chunk(
            n_ctx=196608,
            kv_format="k8v4",
            os_profile="linux-display",
            requested_chunk=2048,
        )
        self.assertTrue(py_display_192k.fits_with_margin)
        self.assertLessEqual(py_display_192k.estimated_peak_mib, 15360.0 - 512.0)

        py_headless_256k = compute_safe_prefill_chunk(
            n_ctx=262144,
            kv_format="k8v4",
            os_profile="linux-headless",
            requested_chunk=2048,
        )
        self.assertTrue(py_headless_256k.fits_with_margin)
        self.assertLessEqual(py_headless_256k.estimated_peak_mib, 15872.0 - 512.0)

        node = shutil.which("node")
        if not node:
            self.skipTest("node not available on this host")

        res = subprocess.run(
            [node, "--test", str(JS_TEST)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)


if __name__ == "__main__":
    unittest.main()
