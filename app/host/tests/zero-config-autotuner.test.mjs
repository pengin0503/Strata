import test from "node:test";
import assert from "node:assert/strict";
import {
  OS_PROFILES,
  classifyPromptIntent,
  resolveDynamicContext,
  resolveBatchSizes,
  resolveAdaptiveDraftN,
  computeZeroConfigAutoTune,
  applyManualAutoTuneOverrides,
  computeContextRingState,
} from "../src/lib/zeroConfigAutoTuner.mjs";

test("classifyPromptIntent routes code, analysis, creative, and default chat at 0 latency", () => {
  assert.equal(classifyPromptIntent("Fix this TypeScript compile error in App.tsx").id, "code");
  assert.equal(classifyPromptIntent("Compare mix-s and mix-m VRAM trade-off").id, "analysis");
  assert.equal(classifyPromptIntent("短いSF小説の冒頭を創作して").id, "creative");
  assert.equal(classifyPromptIntent("こんにちは、今日の天気は？").id, "chat");
  assert.equal(classifyPromptIntent("").id, "chat");
});

test("resolveDynamicContext expands silently across 0-SSD tiers and respects Dual-OS VRAM caps", () => {
  const stay = resolveDynamicContext({
    usedTokens: 4000,
    currentCtx: 8192,
    osProfile: "ubuntu_2404_headless",
  });
  assert.equal(stay.activeCtx, 8192);
  assert.equal(stay.autoExpanded, false);
  assert.equal(stay.vramBudgetMib, OS_PROFILES.ubuntu_2404_headless.vramBudgetMib);
  assert.equal(stay.zeroSsdGuaranteed, true);

  const grow = resolveDynamicContext({
    usedTokens: 7000,
    currentCtx: 8192,
    osProfile: "ubuntu_2404_headless",
  });
  assert.equal(grow.activeCtx, 32768);
  assert.equal(grow.autoExpanded, true);

  const winCap = resolveDynamicContext({
    usedTokens: 220000,
    currentCtx: 65536,
    osProfile: "windows_11_wddm",
  });
  assert.equal(winCap.activeCtx, 196608);
  assert.equal(winCap.maxCtx, 196608);
  assert.equal(winCap.vramBudgetMib, 14848);

  const linuxCap = resolveDynamicContext({
    usedTokens: 220000,
    currentCtx: 65536,
    osProfile: "ubuntu_2404_headless",
  });
  assert.equal(linuxCap.activeCtx, 262144);
  assert.equal(linuxCap.maxCtx, 262144);
  assert.equal(linuxCap.vramBudgetMib, 15872);
});

test("resolveBatchSizes scales n_batch and n_ubatch with prompt length", () => {
  assert.deepEqual(resolveBatchSizes(256), { nBatch: 512, nUbatch: 256 });
  assert.deepEqual(resolveBatchSizes(1500), { nBatch: 1024, nUbatch: 512 });
  assert.deepEqual(resolveBatchSizes(6000), { nBatch: 2048, nUbatch: 512 });
  assert.deepEqual(resolveBatchSizes(16000), { nBatch: 2048, nUbatch: 1024 });
});

test("resolveAdaptiveDraftN applies EWMA smoothing and bounds draft_n to 0..6", () => {
  assert.equal(resolveAdaptiveDraftN({ observedAcceptanceRate: 0.15 }).draftN, 0);
  assert.equal(resolveAdaptiveDraftN({ observedAcceptanceRate: 0.35 }).draftN, 2);
  assert.equal(resolveAdaptiveDraftN({ observedAcceptanceRate: 0.55 }).draftN, 4);
  assert.equal(resolveAdaptiveDraftN({ observedAcceptanceRate: 0.72 }).draftN, 5);
  assert.equal(resolveAdaptiveDraftN({ observedAcceptanceRate: 0.9 }).draftN, 6);

  const smoothed = resolveAdaptiveDraftN({
    observedAcceptanceRate: 0.2,
    previousEwma: 0.8,
    alpha: 0.3,
  });
  assert.equal(smoothed.ewmaAcceptanceRate, 0.62);
  assert.equal(smoothed.draftN, 4);
});

test("computeContextRingState builds agy-style silent ring geometry and hover tooltip", () => {
  const autoTune = computeZeroConfigAutoTune({
    promptText: "Refactor the ROCm HIP kernel launcher script",
    usedTokens: 7000,
    promptTokens: 1200,
    currentCtx: 8192,
    osProfile: "ubuntu_2404_headless",
    observedAcceptanceRate: 0.75,
  });

  assert.equal(autoTune.intent, "code");
  assert.equal(autoTune.temperature, 0.15);
  assert.equal(autoTune.nCtx, 32768);
  assert.equal(autoTune.autoExpanded, true);
  assert.equal(autoTune.nBatch, 1024);
  assert.equal(autoTune.draftN, 5);

  const ring = computeContextRingState({ usedTokens: 7000, autoTune, radius: 8 });
  assert.equal(ring.percent, 21);
  assert.equal(ring.tierLabel, "32K/256K");
  assert.equal(ring.tone, "growing");
  assert.ok(ring.circumference > 50);
  assert.ok(ring.strokeDashoffset < ring.circumference);
  assert.match(ring.tooltipText, /Auto: Code/);
  assert.match(ring.tooltipText, /T=0\.15/);
  assert.match(ring.tooltipText, /32K\/256K/);
  assert.match(ring.tooltipText, /MTP n=5/);
  assert.match(ring.tooltipText, /0-SSD/);

  const nearCap = computeContextRingState({
    usedTokens: 240000,
    autoTune: { ...autoTune, nCtx: 262144, maxCtx: 262144, autoExpanded: false },
  });
  assert.equal(nearCap.tone, "near-cap");
  assert.equal(nearCap.percent, 92);
});

test("applyManualAutoTuneOverrides clamps values to Dual-OS 0-SSD bounds and resets cleanly", () => {
  const base = computeZeroConfigAutoTune({
    promptText: "Debug HIP kernel",
    usedTokens: 4000,
    osProfile: "ubuntu_2404_headless",
  });

  const overridden = applyManualAutoTuneOverrides(base, {
    temperature: 0.9,
    nCtx: 262144,
    draftN: 9,
    osProfile: "windows_11_wddm",
  });

  assert.equal(overridden.isOverridden, true);
  assert.equal(overridden.osProfile, "windows_11_wddm");
  assert.equal(overridden.vramBudgetMib, 14848);
  assert.equal(overridden.nCtx, 196608);
  assert.equal(overridden.draftN, 6);
  assert.equal(overridden.temperature, 0.9);

  const ring = computeContextRingState({ usedTokens: 4000, autoTune: overridden });
  assert.match(ring.tooltipText, /^Manual: Code/);

  const reset = applyManualAutoTuneOverrides(base, null);
  assert.equal(reset.isOverridden, false);
  assert.equal(reset.temperature, base.temperature);
});
