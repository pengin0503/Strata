import test from "node:test";
import assert from "node:assert/strict";

import {
  buildDesktopMixRuntimeConfig,
  computeDesktopMixVramBudget,
  selectDesktopKvFormat,
} from "../src/lib/mixServeDesktopBridge.mjs";

test("selectDesktopKvFormat rejects fp8 and auto-switches by context length", () => {
  assert.throws(() => selectDesktopKvFormat(32768, "fp8"), /forbidden/i);
  assert.equal(selectDesktopKvFormat(32768, "auto"), "fp16");
  assert.equal(selectDesktopKvFormat(98304, "auto"), "int8");
  assert.equal(selectDesktopKvFormat(196608, "auto"), "k8v4");
  assert.equal(selectDesktopKvFormat(262144, "auto"), "k8v4");
});

test("computeDesktopMixVramBudget caps 256K prefill chunk within 512 MiB safety margin", () => {
  const budget = computeDesktopMixVramBudget({
    nCtx: 262144,
    kvFormat: "k8v4",
    osProfile: "ubuntu_2404_display",
    requestedChunk: 2048,
  });
  assert.ok(budget.prefillChunk < 2048);
  assert.equal(budget.fitsWithMargin, true);
  assert.ok(budget.estimatedPeakMib <= 15360 - 512);
});

test("buildDesktopMixRuntimeConfig enforces Dual-OS separation, 0-SSD, and MTP rejection sampling", () => {
  const linuxChat = buildDesktopMixRuntimeConfig({
    presetId: "chat",
    osProfile: "ubuntu_2404_display",
  });
  assert.equal(linuxChat.thinkBudget, 768);
  assert.equal(linuxChat.env.STRATA_THINK_DEFAULT_BUDGET, "768");
  assert.equal(linuxChat.env.STRATA_HIP_GRAPH, "1");
  assert.equal(linuxChat.env.STRATA_MTP_REJECTION_SAMPLING, "1");
  assert.equal(linuxChat.env.STRATA_HC_Q8, "0");
  assert.equal(linuxChat.env.STRATA_KV_FP8, "0");
  assert.deepEqual(linuxChat.unsetEnv, ["STRATA_DRIVE_TEMP"]);

  const winCode = buildDesktopMixRuntimeConfig({
    presetId: "code",
    osProfile: "windows_11_wddm",
  });
  assert.equal(winCode.thinkBudget, 1536);
  assert.equal(winCode.env.STRATA_HIP_SAFE_CAP_MIB, "14848");
  assert.equal(winCode.env.STRATA_HIP_GRAPH, "0");
});
