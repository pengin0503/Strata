/**
 * Zone-A Tier-0 WinRT OCR & Mode-A CPU Vision Router (RX 7800 XT / WDDM 0-SSD)
 */
export const VISION_IDLE_UNLOAD_MS = 120_000;
export const GARBAGE_RATIO_THRESHOLD = 0.20;
export const MODE_A_ESTIMATED_RAM_MIB = 1044;

export const TIER0_ELIGIBLE_HINTS = Object.freeze(['error_dialog', 'terminal', 'log', 'hwinfo']);
const TIER0_HINT_SET = new Set(TIER0_ELIGIBLE_HINTS);

const JP_CHAR_CLASS =
  '[\\u3001-\\u303F\\u3040-\\u309F\\u30A0-\\u30FF\\u31F0-\\u31FF\\u3400-\\u4DBF\\u4E00-\\u9FFF\\uF900-\\uFAFF\\uFF01-\\uFF60\\uFFE0-\\uFFE6]';
const CJK_INTER_SPACE_RE = new RegExp(`(?<=${JP_CHAR_CLASS})[ \\t]+(?=${JP_CHAR_CLASS})`, 'gu');
const CONTROL_OR_REPLACEMENT_RE = /[\uFFFD\u0000-\u001F\u007F-\u009F\uE000-\uF8FF]|\p{Cc}|\p{Cs}|\p{Co}|\p{Cn}/u;
const MOJIBAKE_SYMBOL_RE = /[\u2500-\u25FF\u00A1-\u00AF\u00B4\u00B8\u00BF]/u;
const MEANINGFUL_CHAR_RE = /[\p{L}\p{N}\u3001-\u303F]/u;

export function cleanWinRtOcrJapanese(text) {
  if (typeof text !== 'string' || text.length === 0) return '';
  return text
    .replace(/\r\n?/g, '\n')
    .split('\n')
    .map((line) => line.replace(CJK_INTER_SPACE_RE, '').replace(/[ \t]+$/g, ''))
    .join('\n')
    .trim();
}

export function computeGarbageRatio(text) {
  if (typeof text !== 'string') return 1.0;
  const tokens = text.trim().split(/\s+/).filter(Boolean);
  if (tokens.length === 0) return 1.0;
  let totalChars = 0;
  let garbageChars = 0;
  for (const token of tokens) {
    const chars = [...token];
    totalChars += chars.length;
    if (!MEANINGFUL_CHAR_RE.test(token)) {
      garbageChars += chars.length;
      continue;
    }
    for (const ch of chars) {
      if (CONTROL_OR_REPLACEMENT_RE.test(ch) || MOJIBAKE_SYMBOL_RE.test(ch)) garbageChars += 1;
    }
  }
  return totalChars === 0 ? 1.0 : Math.min(1, Math.max(0, garbageChars / totalChars));
}

export function routeVisionRequest({ hint = '', ocrText = '', hasDiagram = false, width = 0, height = 0 } = {}) {
  const normalizedHint = typeof hint === 'string' ? hint.trim().toLowerCase() : '';
  const cleanedText = cleanWinRtOcrJapanese(ocrText);
  const garbageRatio = computeGarbageRatio(cleanedText);
  void width;
  void height;

  if (TIER0_HINT_SET.has(normalizedHint) && !hasDiagram && cleanedText.length > 0 && garbageRatio < GARBAGE_RATIO_THRESHOLD) {
    return { route: 'tier0_winrt_ocr', gpu: false, vramMib: 0, cleanedText, garbageRatio };
  }
  return {
    route: 'mode_a_cpu_vision',
    gpu: false,
    vramMib: 0,
    detectedLabelsPrefix: cleanedText ? `[Detected Labels]\n${cleanedText}` : '',
    garbageRatio,
  };
}

export function createVisionRouter({ idleUnloadMs = VISION_IDLE_UNLOAD_MS, onUnload = null, nowFn = Date.now } = {}) {
  const normalizedIdleMs = Number.isFinite(idleUnloadMs) && idleUnloadMs >= 0 ? idleUnloadMs : VISION_IDLE_UNLOAD_MS;
  let loaded = false;
  let lastUsedAt = null;
  let loadCount = 0;
  let unloadCount = 0;
  let timer = null;

  function clearIdleTimer() {
    if (timer !== null) { clearTimeout(timer); timer = null; }
  }

  function unload(reason = 'manual', now = nowFn()) {
    clearIdleTimer();
    if (!loaded) return false;
    loaded = false;
    lastUsedAt = null;
    unloadCount += 1;
    if (typeof onUnload === 'function') onUnload({ reason, unloadedAt: now, unloadCount });
    return true;
  }

  function scheduleIdleTimer(delayMs = normalizedIdleMs) {
    clearIdleTimer();
    if (!loaded || !Number.isFinite(delayMs)) return;
    timer = setTimeout(() => {
      timer = null;
      if (!loaded || lastUsedAt === null) return;
      const now = nowFn();
      const elapsed = now - lastUsedAt;
      if (elapsed >= normalizedIdleMs) unload('idle_timeout', now);
      else scheduleIdleTimer(Math.max(1, normalizedIdleMs - elapsed));
    }, Math.max(0, delayMs));
    if (typeof timer.unref === 'function') timer.unref();
  }

  function tick(now = nowFn()) {
    if (!loaded || lastUsedAt === null) return false;
    return now - lastUsedAt >= normalizedIdleMs ? unload('idle_timeout', now) : false;
  }

  function route(request = {}) {
    const decision = routeVisionRequest(request);
    if (decision.route === 'mode_a_cpu_vision') {
      const now = nowFn();
      if (!loaded) { loaded = true; loadCount += 1; }
      lastUsedAt = now;
      scheduleIdleTimer(normalizedIdleMs);
    }
    return { ...decision, loaded };
  }

  function getStatus(now = nowFn()) {
    const idleMs = loaded && lastUsedAt !== null ? Math.max(0, now - lastUsedAt) : 0;
    const residentRamMib = loaded ? MODE_A_ESTIMATED_RAM_MIB : 0;
    return {
      zone: 'zone_a',
      component: 'vision_router',
      loaded,
      gpu: false,
      vramMib: 0,
      ramMib: residentRamMib,
      estimatedRamGib: loaded ? 1.02 : 0,
      idleUnloadMs: normalizedIdleMs,
      lastUsedAt,
      idleMs,
      loadCount,
      unloadCount,
      canEvict: loaded,
      ramGuard: { component: 'zone_a_cpu_vision', residentRamMib, vramMib: 0, loaded, evictable: loaded },
    };
  }

  return { get loaded() { return loaded; }, route, tick, unload, getStatus, dispose: () => unload('dispose') };
}
