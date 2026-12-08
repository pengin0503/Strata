/**
 * Zone-A Desktop Host telemetry helper for AMD Radeon RX 7800 XT (gfx1101).
 * Evaluates GDDR6 T_mem thermal ladder, computes wall-power cost in JPY per 1M output tokens,
 * provides a mockable HWiNFO Virtual Sensor Bridge (VSB) poller, and normalizes the unified
 * 6-field telemetry schema across ADLX+DXGI -> HWiNFO64 -> unavailable fallback.
 *
 * Zero external dependencies (Node ESM).
 */

export const TMEM_THRESHOLDS_C = Object.freeze({
  GREEN_MAX: 84,
  AMBER_MIN: 86,
  ORANGE_MIN: 90,
  RED_MIN: 94,
});

export const TJUNCTION_THRESHOLDS_C = Object.freeze({
  NORMAL_MAX: 95,
  WARN_MIN: 100,
  THROTTLE_MIN: 110,
});

export function pickAmdGpuTempC({ junctionC = null, hotspotC = null, edgeC = null, gpuC = null } = {}) {
  const valid = (v) => Number.isFinite(v) && v > 0 && v <= 150;
  for (const candidate of [junctionC, hotspotC, edgeC, gpuC]) {
    if (valid(candidate)) return candidate;
  }
  return null;
}

export function evaluateTjunctionStatus(tJunctionC) {
  if (!Number.isFinite(tJunctionC) || tJunctionC <= 0 || tJunctionC > 150) {
    return { level: 'UNKNOWN', action: 'none' };
  }
  if (tJunctionC >= TJUNCTION_THRESHOLDS_C.THROTTLE_MIN) return { level: 'RED', action: 'emergency_stop' };
  if (tJunctionC >= TJUNCTION_THRESHOLDS_C.WARN_MIN) return { level: 'ORANGE', action: 'boost_cooling' };
  return { level: 'GREEN', action: 'none' };
}

export const TELEMETRY_SOURCES = Object.freeze([
  'adlx+dxgi',
  'hwinfo64',
  'unavailable',
]);

function roundTo2(value) {
  return Math.round((value + Number.EPSILON) * 100) / 100;
}

function roundTo4(value) {
  return Math.round((value + Number.EPSILON) * 10000) / 10000;
}

export function evaluateTmemLadder(tMemC, consecutiveAmberSessions = 0) {
  if (!Number.isFinite(tMemC)) {
    return { level: 'UNKNOWN', action: 'none' };
  }
  if (tMemC >= TMEM_THRESHOLDS_C.RED_MIN) {
    return { level: 'RED', action: 'emergency_stop' };
  }
  if (tMemC >= TMEM_THRESHOLDS_C.ORANGE_MIN) {
    return { level: 'ORANGE', action: 'boost_cooling' };
  }
  if (tMemC >= TMEM_THRESHOLDS_C.AMBER_MIN) {
    const amberCount =
      Number.isFinite(consecutiveAmberSessions) && consecutiveAmberSessions > 0
        ? Math.floor(consecutiveAmberSessions)
        : 0;
    if (amberCount >= 5) return { level: 'YELLOW', action: 'persistent_cool_lock' };
    if (amberCount >= 3) return { level: 'YELLOW', action: 'switch_summer_cool' };
    return { level: 'YELLOW', action: 'monitor' };
  }
  return { level: 'GREEN', action: 'none' };
}

export function computeJpyPer1MOut({
  gpuW,
  cpuW,
  decodeTokS,
  baseSystemW = 35,
  psuEfficiency = 0.90,
  jpyPerKwh = 31,
}) {
  if (!Number.isFinite(gpuW) || !Number.isFinite(cpuW) || !Number.isFinite(baseSystemW)) {
    throw new RangeError('gpuW, cpuW, and baseSystemW must be finite numbers');
  }
  if (!Number.isFinite(psuEfficiency) || psuEfficiency <= 0 || psuEfficiency > 1) {
    throw new RangeError('psuEfficiency must be a finite number in (0, 1]');
  }
  if (!Number.isFinite(jpyPerKwh) || jpyPerKwh < 0) {
    throw new RangeError('jpyPerKwh must be a non-negative finite number');
  }

  const rawWallW = (gpuW + cpuW + baseSystemW) / psuEfficiency;
  const wallW = roundTo2(rawWallW);

  if (!Number.isFinite(decodeTokS) || decodeTokS <= 0) {
    return { wallW, jpyPer1MOut: null };
  }

  const hoursPer1MOut = 1_000_000 / decodeTokS / 3600;
  const jpyPer1MOut = roundTo2(hoursPer1MOut * (rawWallW / 1000) * jpyPerKwh);

  return { wallW, jpyPer1MOut };
}

export function computeSessionJpyDelta({
  tbpWatts,
  cpuW = 20,
  baseSystemW = 35,
  psuEfficiency = 0.90,
  elapsedSec = 0,
  jpyPerKwh = 31,
}) {
  if (!Number.isFinite(tbpWatts) || !Number.isFinite(elapsedSec) || elapsedSec <= 0) {
    return 0;
  }
  const wallW = (tbpWatts + cpuW + baseSystemW) / psuEfficiency;
  const kwh = (wallW / 1000) * (elapsedSec / 3600);
  return roundTo4(kwh * jpyPerKwh);
}

export function normalizeTelemetrySnapshot(raw = null, { source = 'unavailable', sessionJpy = 0 } = {}) {
  const safeSource = TELEMETRY_SOURCES.includes(source) ? source : 'unavailable';
  const tbpWatts = Number.isFinite(raw?.tbp_watts)
    ? raw.tbp_watts
    : Number.isFinite(raw?.gpuW)
      ? raw.gpuW
      : null;
  const tMemC = Number.isFinite(raw?.t_mem_c)
    ? raw.t_mem_c
    : Number.isFinite(raw?.tMemC)
      ? raw.tMemC
      : null;
  const vramGlobalUsedMib = Number.isFinite(raw?.vram_global_used_mib)
    ? raw.vram_global_used_mib
    : Number.isFinite(raw?.vramUsedMib)
      ? raw.vramUsedMib
      : null;
  const dxgiBudgetMib = Number.isFinite(raw?.dxgi_budget_mib)
    ? raw.dxgi_budget_mib
    : Number.isFinite(raw?.vramBudgetMib)
      ? raw.vramBudgetMib
      : 14848;
  const tJunctionC = Number.isFinite(raw?.t_junction_c)
    ? raw.t_junction_c
    : Number.isFinite(raw?.tJunctionC)
      ? raw.tJunctionC
      : Number.isFinite(raw?.hotspot_c)
        ? raw.hotspot_c
        : Number.isFinite(raw?.hotspotC)
          ? raw.hotspotC
          : null;
  const tEdgeC = Number.isFinite(raw?.t_edge_c)
    ? raw.t_edge_c
    : Number.isFinite(raw?.tEdgeC)
      ? raw.tEdgeC
      : null;
  const gpuTempC = pickAmdGpuTempC({ junctionC: tJunctionC, edgeC: tEdgeC });
  const ladder = tMemC !== null
    ? evaluateTmemLadder(tMemC, raw?.consecutiveAmberSessions ?? 0)
    : { level: 'UNKNOWN', action: 'none' };
  const tjStatus = evaluateTjunctionStatus(tJunctionC);
  const rank = { UNKNOWN: 0, GREEN: 1, YELLOW: 2, ORANGE: 3, RED: 4 };
  const computedLevel = (rank[tjStatus.level] ?? 0) > (rank[ladder.level] ?? 0) ? tjStatus.level : ladder.level;
  const ladderState = typeof raw?.ladder_state === 'string'
    ? raw.ladder_state
    : computedLevel;
  const normalizedSessionJpy = Number.isFinite(raw?.session_jpy)
    ? roundTo4(raw.session_jpy)
    : Number.isFinite(sessionJpy)
      ? roundTo4(sessionJpy)
      : 0;

  return {
    source: safeSource,
    tbp_watts: tbpWatts,
    t_mem_c: tMemC,
    t_junction_c: tJunctionC,
    t_edge_c: tEdgeC,
    gpu_temp_c: gpuTempC,
    vram_global_used_mib: vramGlobalUsedMib,
    dxgi_budget_mib: dxgiBudgetMib,
    ladder_state: ladderState,
    session_jpy: normalizedSessionJpy,
  };
}

export async function readTelemetryWithFallback({
  adlxDxgiProvider = null,
  hwinfoProvider = null,
  sessionJpy = 0,
} = {}) {
  if (typeof adlxDxgiProvider === 'function') {
    try {
      const data = await adlxDxgiProvider();
      if (data && typeof data === 'object') {
        return normalizeTelemetrySnapshot(data, { source: 'adlx+dxgi', sessionJpy });
      }
    } catch {
      // Fall through to HWiNFO64
    }
  }
  if (typeof hwinfoProvider === 'function') {
    try {
      const data = await hwinfoProvider();
      if (data && typeof data === 'object') {
        return normalizeTelemetrySnapshot(data, { source: 'hwinfo64', sessionJpy });
      }
    } catch {
      // Fall through to unavailable
    }
  }
  return normalizeTelemetrySnapshot(null, { source: 'unavailable', sessionJpy });
}

export function createHwinfoPoller({
  readVsbFn = null,
  intervalMs = 2000,
  onSample = null,
  onError = null,
  baseSystemW = 35,
  psuEfficiency = 0.90,
  jpyPerKwh = 31,
} = {}) {
  if (!Number.isFinite(intervalMs) || intervalMs <= 0) {
    throw new RangeError('intervalMs must be a positive finite number');
  }

  let timer = null;
  let inFlight = false;
  let lastSample = null;

  async function sample() {
    const timestamp = new Date().toISOString();
    if (typeof readVsbFn !== 'function') {
      const unavailable = { ok: false, source: 'unavailable', timestamp, raw: null, tmem: null, power: null };
      lastSample = unavailable;
      if (typeof onSample === 'function') onSample(unavailable);
      return unavailable;
    }

    const raw = await readVsbFn();
    const tmem = Number.isFinite(raw?.tMemC)
      ? evaluateTmemLadder(raw.tMemC, raw.consecutiveAmberSessions ?? 0)
      : null;

    const power =
      Number.isFinite(raw?.gpuW) && Number.isFinite(raw?.cpuW)
        ? computeJpyPer1MOut({
            gpuW: raw.gpuW,
            cpuW: raw.cpuW,
            decodeTokS: raw.decodeTokS ?? 0,
            baseSystemW: raw.baseSystemW ?? baseSystemW,
            psuEfficiency: raw.psuEfficiency ?? psuEfficiency,
            jpyPerKwh: raw.jpyPerKwh ?? jpyPerKwh,
          })
        : null;

    const snapshot = { ok: true, source: 'hwinfo-vsb', timestamp, raw, tmem, power };
    lastSample = snapshot;
    if (typeof onSample === 'function') onSample(snapshot);
    return snapshot;
  }

  function start(callback = null) {
    if (timer !== null) return false;
    const tick = async () => {
      if (inFlight) return;
      inFlight = true;
      try {
        const snapshot = await sample();
        if (typeof callback === 'function') callback(snapshot);
      } catch (err) {
        if (typeof onError === 'function') onError(err);
      } finally {
        inFlight = false;
      }
    };
    timer = setInterval(tick, intervalMs);
    if (typeof timer.unref === 'function') timer.unref();
    return true;
  }

  function stop() {
    if (timer === null) return false;
    clearInterval(timer);
    timer = null;
    return true;
  }

  return {
    sample,
    start,
    stop,
    isRunning: () => timer !== null,
    getLastSample: () => lastSample,
  };
}
