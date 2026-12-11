import test from "node:test";
import assert from "node:assert/strict";

import {
  DESKTOP_LORA_PRESETS,
  buildDesktopMixRuntimeConfig,
  clampTemperature,
  clampThinkBudget,
  clearLastLoadedModel,
  computeDesktopMixVramBudget,
  estimateDesktopLorasVramMib,
  extendThinkingBudget,
  clampLoraScale,
  formatDesktopMixLorasEnv,
  formatThinkingSpeedSummary,
  normalizeDesktopMixLoras,
  loadDesktopMixUiPrefs,
  loadLastLoadedModel,
  saveDesktopMixUiPrefs,
  saveLastLoadedModel,
  selectDesktopKvFormat,
  validateDesktopMixLoras,
} from "../src/lib/mixServeDesktopBridge.mjs";

function makeMockStorage() {
  const map = new Map();
  return {
    getItem(k) {
      return map.has(k) ? map.get(k) : null;
    },
    setItem(k, v) {
      map.set(k, String(v));
    },
    removeItem(k) {
      map.delete(k);
    },
  };
}

test("selectDesktopKvFormat rejects fp8 and auto-switches by context length", () => {
  assert.throws(() => selectDesktopKvFormat(32768, "fp8"), /forbidden/i);
  assert.equal(selectDesktopKvFormat(32768, "auto"), "fp16");
  assert.equal(selectDesktopKvFormat(98304, "auto"), "int8");
  assert.equal(selectDesktopKvFormat(196608, "auto"), "k8v4");
  assert.equal(selectDesktopKvFormat(262144, "auto"), "k8v4");
});

test("computeDesktopMixVramBudget caps 192K on display and 256K on headless within 512 MiB safety margin", () => {
  const display192k = computeDesktopMixVramBudget({
    nCtx: 196608,
    kvFormat: "k8v4",
    osProfile: "ubuntu_2404_display",
    requestedChunk: 2048,
  });
  assert.ok(display192k.prefillChunk < 2048);
  assert.equal(display192k.fitsWithMargin, true);
  assert.ok(display192k.estimatedPeakMib <= 15360 - 512);
  assert.equal(display192k.loraVramMib, 0);

  // With accurate 12.437 GiB mix-s base weights, 256K k8v4 exceeds display 14848 MiB safe ceiling
  // and fits within the 512 MiB margin on headless (15360 MiB safe ceiling) at chunk=256.
  const display256k = computeDesktopMixVramBudget({
    nCtx: 262144,
    kvFormat: "k8v4",
    osProfile: "ubuntu_2404_display",
    requestedChunk: 2048,
  });
  assert.equal(display256k.prefillChunk, 256);
  assert.equal(display256k.fitsWithMargin, false);

  const headless256k = computeDesktopMixVramBudget({
    nCtx: 262144,
    kvFormat: "k8v4",
    osProfile: "ubuntu_2404_headless",
    requestedChunk: 2048,
  });
  assert.equal(headless256k.prefillChunk, 256);
  assert.equal(headless256k.fitsWithMargin, true);
  assert.ok(headless256k.estimatedPeakMib <= 15872 - 512);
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

test("slider clamping and 1-click extendThinkingBudget stay within safe bounds", () => {
  assert.equal(clampThinkBudget(100), 256);
  assert.equal(clampThinkBudget(770), 768);
  assert.equal(clampThinkBudget(9999), 4096);

  assert.equal(clampTemperature(-1), 0);
  assert.equal(clampTemperature(0.62), 0.6);
  assert.equal(clampTemperature(2.5), 1.2);

  assert.equal(extendThinkingBudget(768, "step"), 1280);
  assert.equal(extendThinkingBudget(768, "double"), 1536);
  assert.equal(extendThinkingBudget(3840, "step"), 4096);
  assert.equal(extendThinkingBudget(2560, "double"), 4096);
});

test("last-loaded model persistence saves, restores, and clears cleanly", () => {
  const storage = makeMockStorage();
  assert.equal(loadLastLoadedModel(storage), null);

  const saved = saveLastLoadedModel(
    {
      path: "/mnt/k/Models/Qwen4-35B-A3B-mix-s.mix",
      plePath: "/mnt/k/Models/Qwen4-35B-A3B-PLE-Q5_1.gguf",
      format: "mix",
    },
    storage
  );
  assert.ok(saved);
  assert.equal(saved.name, "Qwen4-35B-A3B-mix-s.mix");

  const restored = loadLastLoadedModel(storage);
  assert.equal(restored.path, "/mnt/k/Models/Qwen4-35B-A3B-mix-s.mix");
  assert.equal(restored.plePath, "/mnt/k/Models/Qwen4-35B-A3B-PLE-Q5_1.gguf");
  assert.equal(restored.format, "mix");

  clearLastLoadedModel(storage);
  assert.equal(loadLastLoadedModel(storage), null);
});

test("desktop UI prefs persist alwaysShowMixBar and slider values", () => {
  const storage = makeMockStorage();
  const initial = loadDesktopMixUiPrefs(storage);
  assert.equal(initial.alwaysShowMixBar, false);
  assert.equal(initial.presetId, "chat");

  saveDesktopMixUiPrefs(
    {
      alwaysShowMixBar: true,
      presetId: "code",
      thinkBudget: 1536,
      temperature: 0.25,
      kvFormat: "int8",
    },
    storage
  );

  const loaded = loadDesktopMixUiPrefs(storage);
  assert.equal(loaded.alwaysShowMixBar, true);
  assert.equal(loaded.presetId, "code");
  assert.equal(loaded.thinkBudget, 1536);
  assert.equal(loaded.temperature, 0.25);
  assert.equal(loaded.kvFormat, "int8");
});

test("formatThinkingSpeedSummary formats token count, elapsed time, and live speeds", () => {
  const res = formatThinkingSpeedSummary({
    thinkingTokens: 642,
    elapsedMs: 4820,
    prefillTokS: 1788.6,
    decodeTokS: 136.15,
    truncated: true,
  });
  assert.match(res.headerLabelJa, /642 tok/);
  assert.match(res.headerLabelJa, /上限到達/);
  assert.equal(res.speedBadge, "PP 1789 / TG 136.2 tok/s");
  assert.equal(res.isTruncated, true);
});

test("multi-LoRA stack normalization, env serialization, and persistence work cleanly", () => {
  const storage = makeMockStorage();
  assert.equal(clampLoraScale(-0.5), 0);
  assert.equal(clampLoraScale(0.82), 0.8);
  assert.equal(clampLoraScale(3.5), 2);

  const loras = [
    { path: "/models/os-ja.gguf", scale: 1.0, enabled: true },
    { path: "/models/Qwen4-35B-A3B-omp-v3-lora-f16.gguf", scale: 0.85, enabled: true },
    { path: "/models/off.gguf", scale: 0.5, enabled: false },
  ];
  assert.equal(
    formatDesktopMixLorasEnv(loras),
    "/models/os-ja.gguf@1;/models/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.85"
  );

  // Default OFF when no LoRAs passed
  const baseCfg = buildDesktopMixRuntimeConfig({ presetId: "chat" });
  assert.equal(baseCfg.env.STRATA_MIX_LORAS, undefined);
  assert.equal(baseCfg.loras.length, 0);
  assert.equal(baseCfg.budget.loraVramMib, 0);
  assert.doesNotMatch(baseCfg.summaryBadgeJa, /LoRA:/);

  // Active stacked LoRAs emit STRATA_MIX_LORAS, badge count, and VRAM estimate
  const stackedCfg = buildDesktopMixRuntimeConfig({ presetId: "code", loras });
  assert.equal(
    stackedCfg.env.STRATA_MIX_LORAS,
    "/models/os-ja.gguf@1;/models/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.85"
  );
  assert.equal(stackedCfg.loras.length, 2);
  assert.equal(stackedCfg.budget.loraVramMib, 112); // 64 (default) + 48 (omp-v3)
  assert.match(stackedCfg.summaryBadgeJa, /LoRA:2/);

  // Persisted through UI prefs
  saveDesktopMixUiPrefs({ presetId: "code", loras }, storage);
  const restored = loadDesktopMixUiPrefs(storage);
  assert.equal(restored.loras.length, 3);
  assert.equal(normalizeDesktopMixLoras(restored.loras)[1].scale, 0.85);
});

test("DESKTOP_LORA_PRESETS exposes frozen quick-add templates", () => {
  assert.equal(Object.isFrozen(DESKTOP_LORA_PRESETS), true);
  assert.equal(Object.isFrozen(DESKTOP_LORA_PRESETS.japanese_fix), true);
  assert.equal(Object.isFrozen(DESKTOP_LORA_PRESETS.omp_v3), true);

  assert.deepEqual(DESKTOP_LORA_PRESETS.japanese_fix, {
    id: "japanese_fix",
    labelJa: "日本語Fix LoRA",
    defaultFilename: "Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf",
    scale: 1.0,
    estimatedVramMib: 240,
  });
  assert.deepEqual(DESKTOP_LORA_PRESETS.omp_v3, {
    id: "omp_v3",
    labelJa: "omp-v3 LoRA",
    defaultFilename: "Qwen4-35B-A3B-omp-v3-lora-f16.gguf",
    scale: 1.0,
    estimatedVramMib: 48,
  });
});

test("estimateDesktopLorasVramMib sums active LoRAs with explicit overrides and heuristics", () => {
  assert.equal(estimateDesktopLorasVramMib([]), 0);
  assert.equal(estimateDesktopLorasVramMib(null), 0);

  // Inactive rows (disabled, empty path, scale === 0) contribute 0
  assert.equal(
    estimateDesktopLorasVramMib([
      { path: "/models/a.gguf", scale: 1.0, enabled: false },
      { path: "", scale: 1.0, enabled: true },
      { path: "/models/b.gguf", scale: 0, enabled: true },
    ]),
    0
  );

  // Explicit estimatedVramMib takes precedence over filename heuristic
  assert.equal(
    estimateDesktopLorasVramMib([
      { path: "/models/Qwen4-35B-A3B-omp-v3-lora-f16.gguf", scale: 1.0, enabled: true, estimatedVramMib: 128 },
    ]),
    128
  );

  // Filename heuristics: omp-v3 -> 48, japanese-fix/heretic -> 240, else -> 64
  assert.equal(
    estimateDesktopLorasVramMib([
      { path: "/models/Qwen4-35B-A3B-omp-v3-lora-f16.gguf", scale: 1.0, enabled: true },
      { path: "/models/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", scale: 1.0, enabled: true },
      { path: "/models/custom-heretic-v1.lhl", scale: 0.75, enabled: true },
      { path: "/models/other-adapter.gguf", scale: 0.5, enabled: true },
    ]),
    48 + 240 + 240 + 64
  );
});

test("validateDesktopMixLoras catches unsupported extensions, empty enabled paths, and duplicates", () => {
  assert.deepEqual(validateDesktopMixLoras([]), { valid: true, warnings: [] });

  const validStack = validateDesktopMixLoras([
    { path: "/models/a.gguf", scale: 1.0, enabled: true },
    { path: "/models/b.LHL", scale: 0.8, enabled: true },
    { path: "", scale: 1.0, enabled: false },
  ]);
  assert.equal(validStack.valid, true);
  assert.deepEqual(validStack.warnings, []);

  const invalidStack = validateDesktopMixLoras([
    { path: "", scale: 1.0, enabled: true },
    { path: "/models/bad.safetensors", scale: 1.0, enabled: true },
    { path: "C:\\Models\\dup.gguf", scale: 1.0, enabled: true },
    { path: "c:/models/dup.gguf", scale: 0.5, enabled: true },
  ]);
  assert.equal(invalidStack.valid, false);
  assert.equal(invalidStack.warnings.length, 3);
  assert.match(invalidStack.warnings[0], /empty/i);
  assert.match(invalidStack.warnings[1], /unsupported extension/i);
  assert.match(invalidStack.warnings[2], /duplicate/i);
});

test("computeDesktopMixVramBudget and buildDesktopMixRuntimeConfig incorporate loraVramMib", () => {
  const base = computeDesktopMixVramBudget({
    nCtx: 32768,
    kvFormat: "fp16",
    osProfile: "ubuntu_2404_display",
  });
  const withLora = computeDesktopMixVramBudget({
    nCtx: 32768,
    kvFormat: "fp16",
    osProfile: "ubuntu_2404_display",
    loraVramMib: 288,
  });
  assert.equal(base.loraVramMib, 0);
  assert.equal(withLora.loraVramMib, 288);
  assert.equal(Number((withLora.residentMib - base.residentMib).toFixed(2)), 288);

  const cfgNoLora = buildDesktopMixRuntimeConfig({
    presetId: "chat",
    osProfile: "ubuntu_2404_display",
  });
  const cfgWithPresets = buildDesktopMixRuntimeConfig({
    presetId: "chat",
    osProfile: "ubuntu_2404_display",
    loras: [
      {
        path: `/models/${DESKTOP_LORA_PRESETS.japanese_fix.defaultFilename}`,
        scale: DESKTOP_LORA_PRESETS.japanese_fix.scale,
        enabled: true,
        estimatedVramMib: DESKTOP_LORA_PRESETS.japanese_fix.estimatedVramMib,
      },
      {
        path: `/models/${DESKTOP_LORA_PRESETS.omp_v3.defaultFilename}`,
        scale: DESKTOP_LORA_PRESETS.omp_v3.scale,
        enabled: true,
        estimatedVramMib: DESKTOP_LORA_PRESETS.omp_v3.estimatedVramMib,
      },
    ],
  });
  assert.equal(cfgNoLora.budget.loraVramMib, 0);
  assert.equal(cfgWithPresets.budget.loraVramMib, 288);
  assert.equal(
    Number((cfgWithPresets.budget.residentMib - cfgNoLora.budget.residentMib).toFixed(2)),
    288
  );
});
