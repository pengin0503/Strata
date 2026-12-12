// Phase C Desktop App bridge for RX 7800 XT (gfx1101) on Ubuntu 24.04.5 LTS & Win11.
// Keeps Desktop UI presets, KV auto-selection, 256K prefill chunk cap, slider bounds,
// last-loaded model persistence, thinking speed formatting, and temperature > 0 MTP
// rejection-sampling in exact parity with terminal/serve/mix_serve_adapter.py.

export const DESKTOP_OS_CAPS_MIB = Object.freeze({
  windows_11_wddm: 14848,
  ubuntu_2404_display: 15360,
  ubuntu_2404_headless: 15872,
});

const DESKTOP_KV_MIB_PER_1K = Object.freeze({
  fp16: 20.0,
  int8: 11.0,
  k8v4: 7.68,
});

export const DESKTOP_KV_OPTIONS = Object.freeze(["auto", "fp16", "int8", "k8v4"]);

export const DESKTOP_TRACK14_SAMPLER_PRESETS = Object.freeze([
  "exact_greedy",
  "code_json",
  "ja_chat",
  "think_reasoning",
]);

export const DESKTOP_TRACK14_YARN_TARGET_CTX_OPTIONS = Object.freeze([
  262144,
  524288,
  1048576,
]);

export const DEFAULT_TRACK14_OPT_IN = Object.freeze({
  enableLosslessSampler: false,
  enableCompositeDrafter: false,
  enableQualityGuards: false,
  enableJsonGrammarMask: false,
  enableServeSession: false,
  enableYarnLeansparse: false,
  samplerPreset: null,
  yarnTargetCtx: null,
});

export function normalizeTrack14OptIn(raw, { strict = false } = {}) {
  const obj = raw && typeof raw === "object" ? raw : {};
  if (obj.treeVerify === true || obj.tree_verify === true) {
    throw new Error(
      "Tree-Verify is strictly rejected for 30-layer GDN (61.4 MiB state; Linear-Only guard)."
    );
  }
  let samplerPreset = null;
  const rawPreset = obj.samplerPreset ?? obj.sampler_preset ?? null;
  if (rawPreset !== null && rawPreset !== undefined && typeof rawPreset !== "symbol") {
    const clean = String(rawPreset).trim();
    if (clean !== "") {
      if (DESKTOP_TRACK14_SAMPLER_PRESETS.includes(clean)) {
        samplerPreset = clean;
      } else if (strict) {
        throw new Error(`Unsupported Track 1-4 sampler preset: ${clean}`);
      }
    }
  } else if (typeof rawPreset === "symbol" && strict) {
    throw new Error("Unsupported Track 1-4 sampler preset: Symbol");
  }
  let yarnTargetCtx = null;
  const rawYarn = obj.yarnTargetCtx ?? obj.yarn_target_ctx ?? null;
  if (rawYarn !== null && rawYarn !== undefined && rawYarn !== "") {
    const n = isNumericInput(rawYarn) ? Number(rawYarn) : NaN;
    if (Number.isInteger(n) && DESKTOP_TRACK14_YARN_TARGET_CTX_OPTIONS.includes(n)) {
      yarnTargetCtx = n;
    } else if (strict) {
      throw new Error(
        `Unsupported Track 1-4 YaRN target context: ${typeof rawYarn === "symbol" ? "Symbol" : rawYarn} (expected 262144, 524288, or 1048576)`
      );
    }
  }
  return {
    enableLosslessSampler: Boolean(obj.enableLosslessSampler ?? obj.enable_lossless_sampler),
    enableCompositeDrafter: Boolean(obj.enableCompositeDrafter ?? obj.enable_composite_drafter),
    enableQualityGuards: Boolean(obj.enableQualityGuards ?? obj.enable_quality_guards),
    enableJsonGrammarMask: Boolean(obj.enableJsonGrammarMask ?? obj.enable_json_grammar_mask),
    enableServeSession: Boolean(obj.enableServeSession ?? obj.enable_serve_session),
    enableYarnLeansparse: Boolean(obj.enableYarnLeansparse ?? obj.enable_yarn_leansparse),
    samplerPreset,
    yarnTargetCtx,
  };
}

function anyTrack14Enabled(t14) {
  return Boolean(
    t14.enableLosslessSampler ||
      t14.enableCompositeDrafter ||
      t14.enableQualityGuards ||
      t14.enableJsonGrammarMask ||
      t14.enableServeSession ||
      t14.enableYarnLeansparse
  );
}

export const DESKTOP_THINK_BUDGET_SLIDER = Object.freeze({
  min: 256,
  max: 4096,
  step: 128,
  default: 768,
});

export const DESKTOP_TEMPERATURE_SLIDER = Object.freeze({
  min: 0.0,
  max: 1.2,
  step: 0.05,
  default: 0.6,
});

const LAST_LOADED_MODEL_STORAGE_KEY = "strata.rx7800xt.lastLoadedModel.v1";
const DESKTOP_MIX_UI_PREFS_STORAGE_KEY = "strata.rx7800xt.mixUiPrefs.v1";

export const DESKTOP_MIX_PRESETS = Object.freeze({
  chat: Object.freeze({
    id: "chat",
    labelJa: "普段使い",
    labelEn: "Daily Chat",
    temperature: 0.6,
    thinkBudget: 768,
    nCtx: 32768,
    kvFormat: "auto",
    frspecProfile: "48k-ja",
    mtpRejectionSampling: true,
  }),
  code: Object.freeze({
    id: "code",
    labelJa: "コード開発",
    labelEn: "Coding",
    temperature: 0.15,
    thinkBudget: 1536,
    nCtx: 65536,
    kvFormat: "auto",
    frspecProfile: "default",
    mtpRejectionSampling: true,
  }),
  deep: Object.freeze({
    id: "deep",
    labelJa: "深い推論",
    labelEn: "Deep Reasoning",
    temperature: 0.35,
    thinkBudget: 2048,
    nCtx: 98304,
    kvFormat: "auto",
    frspecProfile: "48k-ja",
    mtpRejectionSampling: true,
  }),
  longctx: Object.freeze({
    id: "longctx",
    labelJa: "長文読解 (192K–256K)",
    labelEn: "Long Context",
    temperature: 0.35,
    thinkBudget: 768,
    nCtx: 196608,
    kvFormat: "k8v4",
    frspecProfile: "48k-ja",
    mtpRejectionSampling: true,
  }),
});

// Measured Qwen4-35B-A3B-mix-s resident weights (12.437 GiB) + fixed runtime/state (~0.44 GiB).
const MIX_S_BASE_WEIGHTS_MIB = 12.437 * 1024.0;
const MIX_S_RUNTIME_FIXED_MIB = 0.44 * 1024.0;
const PEAK_VRAM_SAFETY_MARGIN_MIB = 512.0;
const PREFILL_SCRATCH_MIB_PER_TOKEN = 0.45;
const PREFILL_CHUNK_LADDER = Object.freeze([2048, 1536, 1024, 512, 256]);

function resolveStorage(storage) {
  if (storage && typeof storage.getItem === "function" && typeof storage.setItem === "function") {
    return storage;
  }
  try {
    if (typeof globalThis !== "undefined" && globalThis.localStorage) {
      return globalThis.localStorage;
    }
  } catch {
    return null;
  }
  return null;
}

function isNumericInput(v) {
  if (typeof v === "number") return Number.isFinite(v);
  if (typeof v === "string") return v.trim() !== "" && Number.isFinite(Number(v));
  return false;
}

export function clampThinkBudget(value) {
  if (!isNumericInput(value)) {
    return DESKTOP_THINK_BUDGET_SLIDER.default;
  }
  const num = Number(value);
  const snapped = Math.round(num / DESKTOP_THINK_BUDGET_SLIDER.step) * DESKTOP_THINK_BUDGET_SLIDER.step;
  return Math.min(DESKTOP_THINK_BUDGET_SLIDER.max, Math.max(DESKTOP_THINK_BUDGET_SLIDER.min, snapped));
}

export function clampTemperature(value) {
  if (!isNumericInput(value)) {
    return DESKTOP_TEMPERATURE_SLIDER.default;
  }
  const num = Number(value);
  const snapped = Math.round(num / DESKTOP_TEMPERATURE_SLIDER.step) * DESKTOP_TEMPERATURE_SLIDER.step;
  const clamped = Math.min(DESKTOP_TEMPERATURE_SLIDER.max, Math.max(DESKTOP_TEMPERATURE_SLIDER.min, snapped));
  return Number(clamped.toFixed(2));
}

export function extendThinkingBudget(current, mode = "step") {
  const base = clampThinkBudget(current);
  const next = mode === "double" ? base * 2 : base + 512;
  return clampThinkBudget(next);
}

export function saveLastLoadedModel(model, storage) {
  const store = resolveStorage(storage);
  if (!store || !model || typeof model.path !== "string" || model.path.trim() === "") {
    return null;
  }
  const cleanPath = model.path.trim();
  const fallbackName = cleanPath.split(/[\\/]/).filter(Boolean).pop() || cleanPath;
  const record = {
    path: cleanPath,
    name: typeof model.name === "string" && model.name.trim() ? model.name.trim() : fallbackName,
    plePath: typeof model.plePath === "string" && model.plePath.trim() ? model.plePath.trim() : null,
    format: typeof model.format === "string" && model.format.trim() ? model.format.trim() : "auto",
    loadedAt: typeof model.loadedAt === "string" && model.loadedAt.trim()
      ? model.loadedAt.trim()
      : new Date().toISOString(),
  };
  try {
    store.setItem(LAST_LOADED_MODEL_STORAGE_KEY, JSON.stringify(record));
    return record;
  } catch {
    return null;
  }
}

export function loadLastLoadedModel(storage) {
  const store = resolveStorage(storage);
  if (!store) return null;
  try {
    const raw = store.getItem(LAST_LOADED_MODEL_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed.path !== "string" || parsed.path.trim() === "") {
      return null;
    }
    const cleanPath = parsed.path.trim();
    const fallbackName = cleanPath.split(/[\\/]/).filter(Boolean).pop() || cleanPath;
    return {
      path: cleanPath,
      name: typeof parsed.name === "string" && parsed.name.trim() ? parsed.name.trim() : fallbackName,
      plePath: typeof parsed.plePath === "string" && parsed.plePath.trim() ? parsed.plePath.trim() : null,
      format: typeof parsed.format === "string" && parsed.format.trim() ? parsed.format.trim() : "auto",
      loadedAt: typeof parsed.loadedAt === "string" ? parsed.loadedAt : "",
    };
  } catch {
    return null;
  }
}

export function clearLastLoadedModel(storage) {
  const store = resolveStorage(storage);
  if (!store || typeof store.removeItem !== "function") return;
  try {
    store.removeItem(LAST_LOADED_MODEL_STORAGE_KEY);
  } catch {
    // ignore storage errors
  }
}

function normalizeDesktopMixUiPrefs(raw) {
  const obj = raw && typeof raw === "object" ? raw : {};
  const presetId = Object.prototype.hasOwnProperty.call(DESKTOP_MIX_PRESETS, obj.presetId)
    ? obj.presetId
    : "chat";
  const kvFormat = DESKTOP_KV_OPTIONS.includes(obj.kvFormat) ? obj.kvFormat : "auto";
  return {
    alwaysShowMixBar: Boolean(obj.alwaysShowMixBar),
    presetId,
    thinkBudget: isNumericInput(obj.thinkBudget)
      ? clampThinkBudget(obj.thinkBudget)
      : undefined,
    temperature: isNumericInput(obj.temperature)
      ? clampTemperature(obj.temperature)
      : undefined,
    kvFormat,
    track14: normalizeTrack14OptIn(obj.track14, { strict: false }),
  };
}

export function loadDesktopMixUiPrefs(storage) {
  const store = resolveStorage(storage);
  if (!store) return normalizeDesktopMixUiPrefs(null);
  try {
    const raw = store.getItem(DESKTOP_MIX_UI_PREFS_STORAGE_KEY);
    if (!raw) return normalizeDesktopMixUiPrefs(null);
    return normalizeDesktopMixUiPrefs(JSON.parse(raw));
  } catch {
    return normalizeDesktopMixUiPrefs(null);
  }
}

export function saveDesktopMixUiPrefs(prefs, storage) {
  const store = resolveStorage(storage);
  if (!store || !prefs || typeof prefs !== "object") return null;
  const clean = normalizeDesktopMixUiPrefs(prefs);
  try {
    store.setItem(DESKTOP_MIX_UI_PREFS_STORAGE_KEY, JSON.stringify(clean));
    return clean;
  } catch {
    return null;
  }
}

export function formatThinkingSpeedSummary({
  thinkingTokens = 0,
  elapsedMs = 0,
  prefillTokS = null,
  decodeTokS = null,
  truncated = false,
} = {}) {
  const tokens = isNumericInput(thinkingTokens) ? Math.max(0, Math.floor(Number(thinkingTokens))) : 0;
  const sec = isNumericInput(elapsedMs) ? Math.max(0, Number(elapsedMs) / 1000) : 0;
  const secStr = sec >= 10 ? sec.toFixed(1) : sec.toFixed(2);
  const headerLabelJa = truncated
    ? `思考 ${tokens} tok・${secStr}秒（上限到達）`
    : `思考 ${tokens} tok・${secStr}秒`;

  const speedParts = [];
  if (isNumericInput(prefillTokS) && Number(prefillTokS) > 0) {
    speedParts.push(`PP ${Number(prefillTokS).toFixed(0)}`);
  }
  if (isNumericInput(decodeTokS) && Number(decodeTokS) > 0) {
    speedParts.push(`TG ${Number(decodeTokS).toFixed(1)}`);
  }
  const speedBadge = speedParts.length > 0 ? `${speedParts.join(" / ")} tok/s` : "";

  return {
    headerLabelJa,
    speedBadge,
    isTruncated: Boolean(truncated),
  };
}

const OS_PROFILE_ALIASES = Object.freeze({
  windows_11_wddm: "windows_11_wddm",
  win11_wddm: "windows_11_wddm",
  win11: "windows_11_wddm",
  ubuntu_2404_display: "ubuntu_2404_display",
  linux_rocm_display: "ubuntu_2404_display",
  "linux-display": "ubuntu_2404_display",
  ubuntu_2404_headless: "ubuntu_2404_headless",
  linux_rocm_headless: "ubuntu_2404_headless",
  "linux-headless": "ubuntu_2404_headless",
});

export function normalizeDesktopOsProfile(osProfile = "ubuntu_2404_display") {
  if (typeof osProfile === "string") {
    const key = osProfile.trim().toLowerCase();
    if (Object.prototype.hasOwnProperty.call(OS_PROFILE_ALIASES, key)) {
      return OS_PROFILE_ALIASES[key];
    }
  }
  return "windows_11_wddm";
}

function resolveDesktopSafeCapMib(osProfile = "ubuntu_2404_display") {
  return DESKTOP_OS_CAPS_MIB[normalizeDesktopOsProfile(osProfile)];
}

export function selectDesktopKvFormat(nCtx, requested = "auto") {
  const fmt = String(requested ?? "auto").trim().toLowerCase();
  if (fmt === "fp8") {
    throw new Error("KV format 'fp8' is forbidden (STRATA_KV_FP8=0 invariant).");
  }
  if (fmt === "auto") {
    if (nCtx <= 32768) return "fp16";
    if (nCtx <= 98304) return "int8";
    return "k8v4";
  }
  if (!Object.prototype.hasOwnProperty.call(DESKTOP_KV_MIB_PER_1K, fmt)) {
    throw new Error(`Unsupported KV format: ${requested}`);
  }
  return fmt;
}

export function computeDesktopMixVramBudget({
  nCtx = 32768,
  kvFormat = "auto",
  osProfile = "ubuntu_2404_display",
  requestedChunk = 2048,
} = {}) {
  const safeCtx = Math.max(1024, Math.floor((isNumericInput(nCtx) ? Number(nCtx) : 0) || 32768));
  const resolvedKv = selectDesktopKvFormat(safeCtx, kvFormat);
  const safeCapMib = resolveDesktopSafeCapMib(osProfile);
  const residentMib =
    MIX_S_BASE_WEIGHTS_MIB +
    MIX_S_RUNTIME_FIXED_MIB +
    (safeCtx / 1024.0) * DESKTOP_KV_MIB_PER_1K[resolvedKv];
  const ceilingMib = safeCapMib - PEAK_VRAM_SAFETY_MARGIN_MIB;

  const capReq = Math.max(256, Math.floor((isNumericInput(requestedChunk) ? Number(requestedChunk) : 0) || 2048));
  const candidates = PREFILL_CHUNK_LADDER.filter((c) => c <= capReq);
  const ladder = candidates.length > 0 ? candidates : [256];

  let prefillChunk = ladder[ladder.length - 1];
  let estimatedPeakMib = residentMib + prefillChunk * PREFILL_SCRATCH_MIB_PER_TOKEN;
  let fitsWithMargin = false;

  for (const chunk of ladder) {
    const peak = residentMib + chunk * PREFILL_SCRATCH_MIB_PER_TOKEN;
    if (peak <= ceilingMib) {
      prefillChunk = chunk;
      estimatedPeakMib = peak;
      fitsWithMargin = true;
      break;
    }
  }

  return {
    osProfile: normalizeDesktopOsProfile(osProfile),
    safeCapMib,
    safeCeilingMib: ceilingMib,
    nCtx: safeCtx,
    kvFormat: resolvedKv,
    prefillChunk,
    residentMib: Number(residentMib.toFixed(2)),
    estimatedPeakMib: Number(estimatedPeakMib.toFixed(2)),
    fitsWithMargin,
    zeroSsdGuaranteed: true,
  };
}

export function buildDesktopMixRuntimeConfig({
  presetId = "chat",
  osProfile = "ubuntu_2404_display",
  nCtx,
  kvFormat,
  thinkBudget,
  temperature,
  frspecProfile,
  track14,
} = {}) {
  const preset = Object.prototype.hasOwnProperty.call(DESKTOP_MIX_PRESETS, presetId)
    ? DESKTOP_MIX_PRESETS[presetId]
    : DESKTOP_MIX_PRESETS.chat;
  const targetCtx = isNumericInput(nCtx) && Number(nCtx) > 0 ? Number(nCtx) : preset.nCtx;
  const targetKv = kvFormat ?? preset.kvFormat;
  const targetTemp =
    isNumericInput(temperature) && Number(temperature) >= 0
      ? clampTemperature(temperature)
      : preset.temperature;
  const targetThink =
    isNumericInput(thinkBudget) && Number(thinkBudget) >= 0
      ? clampThinkBudget(thinkBudget)
      : preset.thinkBudget;
  const targetFrspec = frspecProfile || preset.frspecProfile;

  const budget = computeDesktopMixVramBudget({
    nCtx: targetCtx,
    kvFormat: targetKv,
    osProfile,
  });

  const isWin11 = budget.osProfile === "windows_11_wddm";
  const mtpMode = targetTemp > 0 ? "rejection" : "greedy";

  const env = {
    STRATA_HC_Q8: "0",
    STRATA_KV_FP8: "0",
    STRATA_HIP_SAFE_CAP_MIB: String(budget.safeCapMib),
    STRATA_HIP_GRAPH: isWin11 ? "0" : "1",
    STRATA_MIX_DEDUP_MOE: "1",
    STRATA_MIX_FUSE_DENSE_PROJ: "1",
    STRATA_MIX_PREFILL_CHUNK: String(budget.prefillChunk),
    STRATA_THINK_DEFAULT_BUDGET: String(targetThink),
    STRATA_MTP_FRSPEC_PROFILE: targetFrspec,
    STRATA_MTP_REJECTION_SAMPLING: mtpMode === "rejection" ? "1" : "0",
  };
  if (targetFrspec === "default") {
    env.STRATA_MTP_FRSPEC_48K = "1";
  }

  const normalizedTrack14 = normalizeTrack14OptIn(track14, { strict: true });
  const track14Argv = [];
  if (anyTrack14Enabled(normalizedTrack14)) {
    env.STRATA_MIX_TREE_VERIFY = "0";
    if (normalizedTrack14.enableLosslessSampler) {
      track14Argv.push("--track14-lossless-sampler");
      env.STRATA_MIX_ENABLE_LOSSLESS_SAMPLER = "1";
    }
    if (normalizedTrack14.enableCompositeDrafter) {
      track14Argv.push("--track14-composite-drafter");
      env.STRATA_MIX_ENABLE_COMPOSITE_DRAFTER = "1";
    }
    if (normalizedTrack14.enableQualityGuards) {
      track14Argv.push("--track14-quality-guards");
      env.STRATA_MIX_ENABLE_QUALITY_GUARDS = "1";
    }
    if (normalizedTrack14.enableJsonGrammarMask) {
      track14Argv.push("--track14-json-mask");
      env.STRATA_MIX_ENABLE_JSON_MASK = "1";
    }
    if (normalizedTrack14.enableServeSession) {
      track14Argv.push("--track14-serve-session");
      env.STRATA_MIX_ENABLE_SERVE_SESSION = "1";
    }
    if (normalizedTrack14.enableYarnLeansparse) {
      track14Argv.push("--track14-yarn-leansparse");
      env.STRATA_MIX_ENABLE_YARN_LEANSPARSE = "1";
      if (normalizedTrack14.yarnTargetCtx !== null) {
        track14Argv.push("--track14-yarn-target-ctx", String(normalizedTrack14.yarnTargetCtx));
        env.STRATA_MIX_YARN_TARGET_CTX = String(normalizedTrack14.yarnTargetCtx);
      }
    }
    if (normalizedTrack14.samplerPreset !== null) {
      env.STRATA_MIX_SAMPLER_PRESET = normalizedTrack14.samplerPreset;
    }
  }

  return {
    presetId: preset.id,
    labelJa: preset.labelJa,
    labelEn: preset.labelEn,
    temperature: targetTemp,
    thinkBudget: targetThink,
    frspecProfile: targetFrspec,
    mtpMode,
    budget,
    env,
    unsetEnv: ["STRATA_DRIVE_TEMP"],
    track14: normalizedTrack14,
    track14Argv,
    summaryBadgeJa: `${preset.labelJa} | KV:${budget.kvFormat.toUpperCase()} | 思考:${targetThink} | Temp:${targetTemp.toFixed(2)} | Chunk:${budget.prefillChunk} | 0-SSD`,
  };
}
