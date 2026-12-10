import test from "node:test";
import assert from "node:assert/strict";

import {
  buildDesktopMixRuntimeConfig,
  clampTemperature,
  clampThinkBudget,
  clearLastLoadedModel,
  computeDesktopMixVramBudget,
  extendThinkingBudget,
  formatThinkingSpeedSummary,
  loadDesktopMixUiPrefs,
  loadLastLoadedModel,
  saveDesktopMixUiPrefs,
  saveLastLoadedModel,
  selectDesktopKvFormat,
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
  assert.equal(display192k.safeCeilingMib, 14848);
  assert.ok(display192k.estimatedPeakMib <= display192k.safeCeilingMib);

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
  assert.equal(headless256k.safeCeilingMib, 15360);
  assert.ok(headless256k.estimatedPeakMib <= headless256k.safeCeilingMib);

  const win128k = computeDesktopMixVramBudget({
    nCtx: 131072,
    kvFormat: "k8v4",
    osProfile: "windows_11_wddm",
    requestedChunk: 2048,
  });
  assert.equal(win128k.safeCeilingMib, 14336);
  assert.equal(win128k.fitsWithMargin, true);
  assert.ok(win128k.estimatedPeakMib <= win128k.safeCeilingMib);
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

  saveDesktopMixUiPrefs(
    {
      alwaysShowMixBar: false,
      presetId: "chat",
      thinkBudget: null,
      temperature: "",
      kvFormat: "auto",
    },
    storage
  );
  const nonCoerced = loadDesktopMixUiPrefs(storage);
  assert.equal(nonCoerced.thinkBudget, undefined);
  assert.equal(nonCoerced.temperature, undefined);

  const cfg = buildDesktopMixRuntimeConfig({
    presetId: "code",
    thinkBudget: false,
    temperature: "",
    nCtx: null,
  });
  assert.equal(cfg.thinkBudget, 1536);
  assert.equal(cfg.temperature, 0.15);
  assert.equal(cfg.budget.nCtx, 65536);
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

test("numeric guards reject Infinity, boolean, whitespace-only, array, and Symbol inputs", () => {
  const invalidInputs = [Infinity, -Infinity, true, false, "   ", [], Symbol("x")];
  for (const bad of invalidInputs) {
    assert.equal(clampThinkBudget(bad), 768);
    assert.equal(clampTemperature(bad), 0.6);

    const summary = formatThinkingSpeedSummary({
      thinkingTokens: bad,
      elapsedMs: bad,
      prefillTokS: bad,
      decodeTokS: bad,
    });
    assert.equal(summary.headerLabelJa, "思考 0 tok・0.00秒");
    assert.equal(summary.speedBadge, "");

    const budget = computeDesktopMixVramBudget({
      nCtx: bad,
      requestedChunk: bad,
      osProfile: "ubuntu_2404_display",
    });
    assert.equal(budget.nCtx, 32768);
    assert.equal(budget.prefillChunk, 2048);

    const cfg = buildDesktopMixRuntimeConfig({
      presetId: "code",
      nCtx: bad,
      thinkBudget: bad,
      temperature: bad,
    });
    assert.equal(cfg.thinkBudget, 1536);
    assert.equal(cfg.temperature, 0.15);
    assert.equal(cfg.budget.nCtx, 65536);
  }
});

test("resolveStorage catches SecurityError from restricted WebView localStorage", () => {
  const prevDesc = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    get() {
      const err = new Error("Access denied");
      err.name = "SecurityError";
      throw err;
    },
  });
  try {
    assert.equal(loadLastLoadedModel(), null);
    assert.equal(saveLastLoadedModel({ path: "/models/a.gguf" }), null);
    assert.equal(loadDesktopMixUiPrefs().presetId, "chat");
  } finally {
    if (prevDesc) {
      Object.defineProperty(globalThis, "localStorage", prevDesc);
    } else {
      delete globalThis.localStorage;
    }
  }
});
