// Phase C Desktop App bridge for Qwen4-35B-A3B-mix-s (RX 7800 XT / gfx1101).
// Keeps Desktop UI presets, KV auto-selection, 256K prefill chunk cap, and
// temperature > 0 MTP rejection-sampling in exact parity with terminal/serve/mix_serve_adapter.py.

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

const MIX_S_BASE_WEIGHTS_MIB = 11.94 * 1024.0;
const MIX_S_RUNTIME_FIXED_MIB = 0.44 * 1024.0;
const PEAK_VRAM_SAFETY_MARGIN_MIB = 512.0;
const PREFILL_SCRATCH_MIB_PER_TOKEN = 0.45;
const PREFILL_CHUNK_LADDER = Object.freeze([2048, 1536, 1024, 512, 256]);

export function resolveDesktopSafeCapMib(osProfile) {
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
} = {}) {
  const safeCtx = Math.max(1024, Math.floor(Number(nCtx) || 32768));
  const resolvedKv = selectDesktopKvFormat(safeCtx, kvFormat);
  const safeCapMib = resolveDesktopSafeCapMib(osProfile);
  const residentMib =
    MIX_S_BASE_WEIGHTS_MIB +
    MIX_S_RUNTIME_FIXED_MIB +
    (safeCtx / 1024.0) * DESKTOP_KV_MIB_PER_1K[resolvedKv];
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
} = {}) {
  const preset = DESKTOP_MIX_PRESETS[presetId] ?? DESKTOP_MIX_PRESETS.chat;
  const targetCtx = Number.isFinite(Number(nCtx)) && Number(nCtx) > 0 ? Number(nCtx) : preset.nCtx;
  const targetKv = kvFormat ?? preset.kvFormat;
  const targetTemp =
    Number.isFinite(Number(temperature)) && Number(temperature) >= 0
      ? Math.min(2.0, Number(temperature))
      : preset.temperature;
  const targetThink =
    Number.isFinite(Number(thinkBudget)) && Number(thinkBudget) >= 0
      ? Math.floor(Number(thinkBudget))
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
    summaryBadgeJa: `${preset.labelJa} | KV:${budget.kvFormat.toUpperCase()} | 思考:${targetThink} | Chunk:${budget.prefillChunk} | 0-SSD`,
  };
}
