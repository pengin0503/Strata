// Phase C Desktop App bridge for RX 7800 XT (gfx1101) on Ubuntu 24.04.5 LTS & Win11.
// Keeps Desktop UI presets, KV auto-selection, 256K prefill chunk cap, slider bounds,
// last-loaded model persistence, thinking speed formatting, and temperature > 0 MTP
// rejection-sampling in exact parity with terminal/serve/mix_serve_adapter.py.

export const DESKTOP_OS_CAPS_MIB = Object.freeze({
  windows_11_wddm: 14848,
  ubuntu_2404_display: 15360,
  ubuntu_2404_headless: 15872,
});

export const DESKTOP_KV_MIB_PER_1K = Object.freeze({
  fp16: 20.0,
  int8: 11.0,
  k8v4: 7.68,
});

export const DESKTOP_THINK_BUDGET_OPTIONS = Object.freeze([
  512,
  768,
  1536,
  2048,
  4096,
]);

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

export const DESKTOP_LORA_SCALE_SLIDER = Object.freeze({
  min: 0.0,
  max: 2.0,
  step: 0.05,
  default: 1.0,
});

export const DESKTOP_LORA_PRESETS = Object.freeze({
  japanese_fix: Object.freeze({
    id: "japanese_fix",
    labelJa: "日本語Fix LoRA",
    defaultFilename: "Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf",
    scale: 1.0,
    estimatedVramMib: 240,
  }),
  omp_v3: Object.freeze({
    id: "omp_v3",
    labelJa: "omp-v3 LoRA",
    defaultFilename: "Qwen4-35B-A3B-omp-v3-lora-f16.gguf",
    scale: 1.0,
    estimatedVramMib: 48,
  }),
});

export const LAST_LOADED_MODEL_STORAGE_KEY = "strata.rx7800xt.lastLoadedModel.v1";
export const DESKTOP_MIX_UI_PREFS_STORAGE_KEY = "strata.rx7800xt.mixUiPrefs.v1";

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
  if (typeof globalThis !== "undefined" && globalThis.localStorage) {
    return globalThis.localStorage;
  }
  return null;
}

export function clampThinkBudget(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) {
    return DESKTOP_THINK_BUDGET_SLIDER.default;
  }
  const snapped = Math.round(num / DESKTOP_THINK_BUDGET_SLIDER.step) * DESKTOP_THINK_BUDGET_SLIDER.step;
  return Math.min(DESKTOP_THINK_BUDGET_SLIDER.max, Math.max(DESKTOP_THINK_BUDGET_SLIDER.min, snapped));
}

export function clampTemperature(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) {
    return DESKTOP_TEMPERATURE_SLIDER.default;
  }
  const snapped = Math.round(num / DESKTOP_TEMPERATURE_SLIDER.step) * DESKTOP_TEMPERATURE_SLIDER.step;
  const clamped = Math.min(DESKTOP_TEMPERATURE_SLIDER.max, Math.max(DESKTOP_TEMPERATURE_SLIDER.min, snapped));
  return Number(clamped.toFixed(2));
}

export function extendThinkingBudget(current, mode = "step") {
  const base = clampThinkBudget(current);
  const next = mode === "double" ? base * 2 : base + 512;
  return clampThinkBudget(next);
}

export function clampLoraScale(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) {
    return DESKTOP_LORA_SCALE_SLIDER.default;
  }
  const snapped = Math.round(num / DESKTOP_LORA_SCALE_SLIDER.step) * DESKTOP_LORA_SCALE_SLIDER.step;
  const clamped = Math.min(DESKTOP_LORA_SCALE_SLIDER.max, Math.max(DESKTOP_LORA_SCALE_SLIDER.min, snapped));
  return Number(clamped.toFixed(2));
}

export function normalizeDesktopMixLoras(loras) {
  if (!Array.isArray(loras)) return [];
  const out = [];
  for (const item of loras) {
    if (!item || typeof item !== "object") continue;
    const path = typeof item.path === "string" ? item.path.trim() : "";
    const label = typeof item.label === "string" && item.label.trim()
      ? item.label.trim()
      : (path.split(/[\\/]/).filter(Boolean).pop() || "");
    const normalized = {
      path,
      scale: clampLoraScale(item.scale),
      enabled: item.enabled !== false,
      label,
    };
    const est = Number(item.estimatedVramMib);
    if (Number.isFinite(est) && est > 0) {
      normalized.estimatedVramMib = est;
    }
    out.push(normalized);
  }
  return out;
}

export function estimateDesktopLorasVramMib(loras) {
  if (!Array.isArray(loras) || loras.length === 0) return 0;
  let total = 0;
  for (const item of loras) {
    if (!item || typeof item !== "object") continue;
    const enabled = item.enabled !== false;
    const path = typeof item.path === "string" ? item.path.trim() : "";
    const scale = clampLoraScale(item.scale);
    if (!enabled || path.length === 0 || scale === 0) continue;

    const explicit = Number(item.estimatedVramMib);
    if (Number.isFinite(explicit) && explicit > 0) {
      total += explicit;
      continue;
    }

    const filename = (path.split(/[\\/]/).filter(Boolean).pop() || path).toLowerCase();
    if (filename.includes("omp-v3")) {
      total += 48;
    } else if (filename.includes("japanese-fix") || filename.includes("heretic")) {
      total += 240;
    } else {
      total += 64;
    }
  }
  return Number(total.toFixed(2));
}

export function validateDesktopMixLoras(loras) {
  if (!Array.isArray(loras) || loras.length === 0) {
    return { valid: true, warnings: [] };
  }
  const warnings = [];
  const seenNormalizedPaths = new Set();

  loras.forEach((item, index) => {
    if (!item || typeof item !== "object") return;
    const enabled = item.enabled !== false;
    const path = typeof item.path === "string" ? item.path.trim() : "";

    if (enabled && path.length === 0) {
      warnings.push(`LoRA #${index + 1}: path is empty`);
      return;
    }

    if (path.length === 0) {
      return;
    }

    if (!/\.(gguf|lhl)$/i.test(path)) {
      warnings.push(`LoRA #${index + 1} (${path}): unsupported extension (expected .gguf or .lhl)`);
    }

    const normalizedPath = path.replace(/\\/g, "/").toLowerCase();
    if (seenNormalizedPaths.has(normalizedPath)) {
      warnings.push(`LoRA #${index + 1} (${path}): duplicate path`);
    } else {
      seenNormalizedPaths.add(normalizedPath);
    }
  });

  return {
    valid: warnings.length === 0,
    warnings,
  };
}

export function formatDesktopMixLorasEnv(loras) {
  const active = normalizeDesktopMixLoras(loras).filter((item) => item.enabled && item.path.length > 0);
  if (active.length === 0) return "";
  return active.map((item) => `${item.path}@${item.scale}`).join(";");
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

export function loadDesktopMixUiPrefs(storage) {
  const defaults = {
    alwaysShowMixBar: false,
    presetId: "chat",
    thinkBudget: undefined,
    temperature: undefined,
    kvFormat: "auto",
    loras: [],
  };
  const store = resolveStorage(storage);
  if (!store) return defaults;
  try {
    const raw = store.getItem(DESKTOP_MIX_UI_PREFS_STORAGE_KEY);
    if (!raw) return defaults;
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") return defaults;
    const presetId = Object.prototype.hasOwnProperty.call(DESKTOP_MIX_PRESETS, parsed.presetId)
      ? parsed.presetId
      : "chat";
    const kvAllowed = ["auto", "fp16", "int8", "k8v4"];
    const kvFormat = kvAllowed.includes(parsed.kvFormat) ? parsed.kvFormat : "auto";
    return {
      alwaysShowMixBar: Boolean(parsed.alwaysShowMixBar),
      presetId,
      thinkBudget: Number.isFinite(Number(parsed.thinkBudget))
        ? clampThinkBudget(parsed.thinkBudget)
        : undefined,
      temperature: Number.isFinite(Number(parsed.temperature))
        ? clampTemperature(parsed.temperature)
        : undefined,
      kvFormat,
      loras: normalizeDesktopMixLoras(parsed.loras),
    };
  } catch {
    return defaults;
  }
}

export function saveDesktopMixUiPrefs(prefs, storage) {
  const store = resolveStorage(storage);
  if (!store || !prefs || typeof prefs !== "object") return null;
  const presetId = Object.prototype.hasOwnProperty.call(DESKTOP_MIX_PRESETS, prefs.presetId)
    ? prefs.presetId
    : "chat";
  const kvAllowed = ["auto", "fp16", "int8", "k8v4"];
  const kvFormat = kvAllowed.includes(prefs.kvFormat) ? prefs.kvFormat : "auto";
  const clean = {
    alwaysShowMixBar: Boolean(prefs.alwaysShowMixBar),
    presetId,
    thinkBudget: Number.isFinite(Number(prefs.thinkBudget))
      ? clampThinkBudget(prefs.thinkBudget)
      : undefined,
    temperature: Number.isFinite(Number(prefs.temperature))
      ? clampTemperature(prefs.temperature)
      : undefined,
    kvFormat,
    loras: normalizeDesktopMixLoras(prefs.loras),
  };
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
  const tokens = Math.max(0, Math.floor(Number(thinkingTokens) || 0));
  const sec = Math.max(0, (Number(elapsedMs) || 0) / 1000);
  const secStr = sec >= 10 ? sec.toFixed(1) : sec.toFixed(2);
  const headerLabelJa = truncated
    ? `思考 ${tokens} tok・${secStr}秒（上限到達）`
    : `思考 ${tokens} tok・${secStr}秒`;

  const speedParts = [];
  if (Number.isFinite(Number(prefillTokS)) && Number(prefillTokS) > 0) {
    speedParts.push(`PP ${Number(prefillTokS).toFixed(0)}`);
  }
  if (Number.isFinite(Number(decodeTokS)) && Number(decodeTokS) > 0) {
    speedParts.push(`TG ${Number(decodeTokS).toFixed(1)}`);
  }
  const speedBadge = speedParts.length > 0 ? `${speedParts.join(" / ")} tok/s` : "";

  return {
    headerLabelJa,
    speedBadge,
    isTruncated: Boolean(truncated),
  };
}

export function resolveDesktopSafeCapMib(osProfile = "ubuntu_2404_display") {
  if (osProfile && Object.prototype.hasOwnProperty.call(DESKTOP_OS_CAPS_MIB, osProfile)) {
    return DESKTOP_OS_CAPS_MIB[osProfile];
  }
  return DESKTOP_OS_CAPS_MIB.windows_11_wddm;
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
  loraVramMib = 0,
} = {}) {
  const safeCtx = Math.max(1024, Math.floor(Number(nCtx) || 32768));
  const resolvedKv = selectDesktopKvFormat(safeCtx, kvFormat);
  const safeCapMib = resolveDesktopSafeCapMib(osProfile);
  const safeLoraMib =
    Number.isFinite(Number(loraVramMib)) && Number(loraVramMib) > 0
      ? Number(loraVramMib)
      : 0;
  const residentMib =
    MIX_S_BASE_WEIGHTS_MIB +
    MIX_S_RUNTIME_FIXED_MIB +
    (safeCtx / 1024.0) * DESKTOP_KV_MIB_PER_1K[resolvedKv] +
    safeLoraMib;
  const ceilingMib = safeCapMib - PEAK_VRAM_SAFETY_MARGIN_MIB;

  const capReq = Math.max(256, Math.floor(Number(requestedChunk) || 2048));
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
    osProfile: Object.prototype.hasOwnProperty.call(DESKTOP_OS_CAPS_MIB, osProfile)
      ? osProfile
      : "windows_11_wddm",
    safeCapMib,
    nCtx: safeCtx,
    kvFormat: resolvedKv,
    prefillChunk,
    loraVramMib: Number(safeLoraMib.toFixed(2)),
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
  loras = [],
} = {}) {
  const preset = DESKTOP_MIX_PRESETS[presetId] ?? DESKTOP_MIX_PRESETS.chat;
  const targetCtx = Number.isFinite(Number(nCtx)) && Number(nCtx) > 0 ? Number(nCtx) : preset.nCtx;
  const targetKv = kvFormat ?? preset.kvFormat;
  const targetTemp =
    Number.isFinite(Number(temperature)) && Number(temperature) >= 0
      ? clampTemperature(temperature)
      : preset.temperature;
  const targetThink =
    Number.isFinite(Number(thinkBudget)) && Number(thinkBudget) >= 0
      ? clampThinkBudget(thinkBudget)
      : preset.thinkBudget;
  const targetFrspec = frspecProfile || preset.frspecProfile;

  const activeLoras = normalizeDesktopMixLoras(loras).filter((item) => item.enabled && item.path.length > 0);
  const loraVramMib = estimateDesktopLorasVramMib(activeLoras);

  const budget = computeDesktopMixVramBudget({
    nCtx: targetCtx,
    kvFormat: targetKv,
    osProfile,
    loraVramMib,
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
  const loraEnv = formatDesktopMixLorasEnv(activeLoras);
  if (loraEnv) {
    env.STRATA_MIX_LORAS = loraEnv;
  }
  const loraBadge = activeLoras.length > 0 ? ` | LoRA:${activeLoras.length}` : "";

  return {
    presetId: preset.id,
    labelJa: preset.labelJa,
    labelEn: preset.labelEn,
    temperature: targetTemp,
    thinkBudget: targetThink,
    frspecProfile: targetFrspec,
    mtpMode,
    loras: activeLoras,
    budget,
    env,
    unsetEnv: ["STRATA_DRIVE_TEMP"],
    summaryBadgeJa: `${preset.labelJa} | KV:${budget.kvFormat.toUpperCase()} | 思考:${targetThink} | Temp:${targetTemp.toFixed(2)} | Chunk:${budget.prefillChunk}${loraBadge} | 0-SSD`,
  };
}
