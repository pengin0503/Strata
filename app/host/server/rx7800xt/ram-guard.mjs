/**
 * RX 7800 XT Host RAM admission guard & deterministic 5-step eviction planner (Zone A).
 *
 * 1-rule admission: RAM_used_now + C_req <= 24.50 GiB (hard refusal >= 25.00 GiB).
 * Soft hysteresis band: 22.50 GiB (recover) / 24.00 GiB (warn) / 24.50 GiB (ceiling).
 */
import os from 'node:os';

const GIB = 1024 ** 3;

export const RAM_THRESHOLDS_GIB = Object.freeze({
  SOFT_RECOVER: 22.50,
  SOFT_WARN: 24.00,
  ADMISSION_MAX: 24.50,
  HARD_REFUSE: 25.00,
});

export const MUTEX_MIN_CTX_TOKENS = 512_000;
export const MUTEX_MIN_MULTI_CHAT = 2;
export const REFUSE_940K_CTX_TOKENS = 940_000;
export const BLOCK_GTQ_SUGGESTION = 'Block-GTQ 3.5b';

const roundGiB = n => Number(Number(n ?? 0).toFixed(2));

export function sampleHostRamGiB() {
  const totalGiB = roundGiB(os.totalmem() / GIB);
  const freeGiB = roundGiB(os.freemem() / GIB);
  return { totalGiB, freeGiB, usedGiB: roundGiB(Math.max(0, totalGiB - freeGiB)) };
}

export function evaluateHysteresis(ramUsedGiB, previousState = 'normal', thresholds = RAM_THRESHOLDS_GIB) {
  const used = Number(ramUsedGiB);
  if (!Number.isFinite(used) || used < 0) return 'normal';
  if (used >= thresholds.HARD_REFUSE) return 'hard_refusal';
  if (used >= thresholds.SOFT_WARN) return 'soft_pressure';
  if ((previousState === 'soft_pressure' || previousState === 'hard_refusal') && used > thresholds.SOFT_RECOVER) {
    return 'soft_pressure';
  }
  return 'normal';
}

export function is940kK8v4Request({ ctxTokens = 0, kvCacheType = '', profile = '' } = {}) {
  if (/940k.*k8v4|k8v4.*940k/i.test(String(profile ?? ''))) return true;
  return Number(ctxTokens) >= REFUSE_940K_CTX_TOKENS && /k8v4/i.test(String(kvCacheType ?? ''));
}

function deterministicSort(items) {
  return [...items].sort((a, b) => (Number(a.lastUsedAt ?? 0) - Number(b.lastUsedAt ?? 0)) || String(a.id ?? '').localeCompare(String(b.id ?? '')));
}

export function planEvictions({
  ramUsedGiB,
  reqGiB = 0,
  workloads = [],
  ctxTokens = 0,
  multiChatCount,
  requestModality = '',
  kvCacheType = '',
  profile = '',
  thresholds = RAM_THRESHOLDS_GIB,
} = {}) {
  const usedNow = roundGiB(ramUsedGiB);
  const cReq = roundGiB(Math.max(0, Number(reqGiB) || 0));
  const items = Array.isArray(workloads) ? workloads : [];
  const countedMultiChat = Number.isFinite(Number(multiChatCount)) ? Number(multiChatCount) : items.filter(w => w?.kind === 'multi_chat').length;
  const modality = String(requestModality ?? '').toLowerCase();
  const mutexActive = Number(ctxTokens) >= MUTEX_MIN_CTX_TOKENS || countedMultiChat >= MUTEX_MIN_MULTI_CHAT;
  const is940k = is940kK8v4Request({ ctxTokens, kvCacheType, profile });

  const evictions = [];
  const evictedIds = new Set();
  let freedGiB = 0;

  const effectiveUsed = () => roundGiB(Math.max(0, usedNow - freedGiB));
  const projected = () => roundGiB(effectiveUsed() + cReq);
  const needsMoreRam = () => projected() > thresholds.ADMISSION_MAX;
  const evictItem = (item, step, reason) => {
    if (!item || evictedIds.has(item.id)) return;
    evictedIds.add(item.id);
    const ram = Math.max(0, Number(item.ramGiB) || 0);
    freedGiB = roundGiB(freedGiB + ram);
    evictions.push({ step, id: item.id, kind: item.kind, ramGiB: roundGiB(ram), reason });
  };

  const hardRefusal = usedNow >= thresholds.HARD_REFUSE;

  if (needsMoreRam() || hardRefusal) {
    for (const item of deterministicSort(items.filter(w => w?.kind === 'voice' && w?.idle === true))) {
      if (!hardRefusal && !needsMoreRam()) break;
      evictItem(item, 1, 'Idle Voice session evicted first');
      if (hardRefusal && effectiveUsed() <= thresholds.SOFT_RECOVER) break;
    }
  }
  if (needsMoreRam() || (hardRefusal && effectiveUsed() > thresholds.SOFT_RECOVER)) {
    for (const item of deterministicSort(items.filter(w => w?.kind === 'multi_chat' && w?.active !== true))) {
      if (!hardRefusal && !needsMoreRam()) break;
      evictItem(item, 2, 'Inactive Multi-Chat evicted in LRU order');
      if (hardRefusal && effectiveUsed() <= thresholds.SOFT_RECOVER) break;
    }
  }
  if (needsMoreRam() || (hardRefusal && effectiveUsed() > thresholds.SOFT_RECOVER)) {
    for (const item of deterministicSort(items.filter(w => w?.kind === 'prewarm' || w?.kind === 'rag'))) {
      if (!hardRefusal && !needsMoreRam()) break;
      evictItem(item, 3, 'Prewarm/RAG cache evicted');
      if (hardRefusal && effectiveUsed() <= thresholds.SOFT_RECOVER) break;
    }
  }
  if (mutexActive) {
    const live = items.filter(w => !evictedIds.has(w.id));
    if (modality === 'voice') {
      for (const v of deterministicSort(live.filter(w => w.kind === 'vision'))) evictItem(v, 4, 'Voice <-> Vision mutual exclusion');
    } else if (modality === 'vision') {
      for (const v of deterministicSort(live.filter(w => w.kind === 'voice'))) evictItem(v, 4, 'Voice <-> Vision mutual exclusion');
    }
  }

  const finalUsedGiB = effectiveUsed();
  const finalProjectedGiB = projected();

  if (hardRefusal) {
    return { admitted: false, code: 'ram_hard_refusal', step: 5, suggestion: is940k ? BLOCK_GTQ_SUGGESTION : null, ramUsedNowGiB: usedNow, reqGiB: cReq, freedGiB, effectiveUsedGiB: finalUsedGiB, projectedGiB: finalProjectedGiB, evictions };
  }
  if (finalProjectedGiB > thresholds.ADMISSION_MAX) {
    return {
      admitted: false,
      code: is940k ? 'refuse_940k_k8v4' : 'ram_admission_refused',
      step: 5,
      suggestion: (is940k || Number(ctxTokens) >= REFUSE_940K_CTX_TOKENS) ? BLOCK_GTQ_SUGGESTION : null,
      ramUsedNowGiB: usedNow,
      reqGiB: cReq,
      freedGiB,
      effectiveUsedGiB: finalUsedGiB,
      projectedGiB: finalProjectedGiB,
      evictions,
    };
  }
  return {
    admitted: true,
    code: evictions.length > 0 ? 'admitted_with_eviction' : 'admitted',
    step: evictions.length > 0 ? evictions[evictions.length - 1].step : 0,
    suggestion: null,
    ramUsedNowGiB: usedNow,
    reqGiB: cReq,
    freedGiB,
    effectiveUsedGiB: finalUsedGiB,
    projectedGiB: finalProjectedGiB,
    evictions,
  };
}

export function createRamGuard({ sampleRamFn = sampleHostRamGiB, thresholds = RAM_THRESHOLDS_GIB } = {}) {
  let state = 'normal';
  return {
    thresholds,
    get state() { return state; },
    reset() { state = 'normal'; },
    status() {
      const r = sampleRamFn();
      const usedGiB = roundGiB(typeof r === 'number' ? r : r?.usedGiB);
      state = evaluateHysteresis(usedGiB, state, thresholds);
      return { usedGiB, state, thresholds };
    },
    evaluate(request = {}) {
      const ramUsedGiB = Number.isFinite(Number(request.ramUsedGiB)) ? roundGiB(request.ramUsedGiB) : this.status().usedGiB;
      state = evaluateHysteresis(ramUsedGiB, state, thresholds);
      return { ...planEvictions({ ...request, ramUsedGiB, thresholds }), hysteresisState: state };
    },
  };
}
