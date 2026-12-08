/**
 * Zone-A Desktop Host telemetry helper for AMD Radeon RX 7800 XT (gfx1101).
 * Evaluates GDDR6 T_mem thermal ladder, computes wall-power cost in JPY per 1M output tokens,
 * and provides a mockable HWiNFO Virtual Sensor Bridge (VSB) poller.
 *
 * Zero external dependencies (Node ESM).
 */

export const TMEM_THRESHOLDS_C = Object.freeze({
  GREEN_MAX: 84,
  AMBER_MIN: 86,
  ORANGE_MIN: 90,
  RED_MIN: 94,
});

function roundTo2(value) {
  return Math.round((value + Number.EPSILON) * 100) / 100;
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
