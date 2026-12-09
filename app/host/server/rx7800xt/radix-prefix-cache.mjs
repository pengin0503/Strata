/**
 * SGLang RadixAttention-inspired CPU-only Prefix Cache & Immutable Prompt Normalizer
 * for AMD Radeon RX 7800 XT (gfx1101) — 0 MiB VRAM, Node.js ESM standard APIs only.
 *
 * Capabilities:
 *  1. Token / chunk-level CPU RadixTree with Longest Common Prefix (LCP) search,
 *     automatic edge splitting, partial-page tail matching, reference counting,
 *     LRU leaf eviction, and 2-hit promotion filter for `.strata-snap` cross-session snapshots.
 *  2. Complete elimination of cache-busting factors:
 *     - Canonical sorting of system prompt & tool definitions (recursive JSON key sort).
 *     - Automatic deferral of volatile metadata (timestamps, `<environment_details>`, etc.)
 *       to a trailing suffix outside the immutable prefix.
 *     - Deterministic Write-Once tool output compaction (byte-identical on re-evaluation).
 *     - `preserve_thinking: true` enforcement & mid-session `reasoning_effort` mutation blocking.
 */

import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

export const VRAM_USAGE_MIB = 0;
export const DEFAULT_CHUNK_SIZE = 1;
export const DEFAULT_MAX_CACHED_TOKENS = 262_144; // 256K context target
export const DEFAULT_SNAP_MIN_TOKENS = 32_768;
export const DEFAULT_SNAP_MAX_INDEX_ENTRIES = 256;
export const DEFAULT_SNAP_MAX_DISK_BYTES = 8 * 1024 ** 3; // 8 GiB strict LRU quota
export const DEFAULT_COMPACTOR_MAX_ENTRIES = 2048;
export const DEFAULT_MAX_SESSIONS = 1024;
export const DEFAULT_MAX_VIOLATIONS_PER_SESSION = 64;
export const DEFAULT_MAX_PARTIAL_TAILS_PER_NODE = 32;

function parsePositiveInt(value, fallback) {
  const n = Number(value);
  if (!Number.isFinite(n) || n < 1) return fallback;
  return Math.floor(n);
}

function parseNonNegativeInt(value, fallback = 0) {
  const n = Number(value);
  if (!Number.isFinite(n) || n < 0) return fallback;
  return Math.floor(n);
}

const DEFAULT_VOLATILE_BLOCK_PATTERNS = Object.freeze([
  /<environment_details\b[^>]*>[\s\S]*?<\/environment_details>\n?/gi,
  /<current_time\b[^>]*>[\s\S]*?<\/current_time>\n?/gi,
  /<system_clock\b[^>]*>[\s\S]*?<\/system_clock>\n?/gi,
  /<volatile_metadata\b[^>]*>[\s\S]*?<\/volatile_metadata>\n?/gi,
  /^#{1,6}\s*(?:Current\s+Time|Current\s+Date|Timestamp|現在時刻|現在日時)[^\n]*(?:\n(?![#\n])[^\n]*)*\n?/gim,
  /^(?:Current\s+Time|Current\s+Date|Timestamp|Request\s*ID|Trace\s*ID|Session\s+Time|Uptime|現在時刻|現在日時)\s*[:：]\s*[^\n]+\n?/gim,
]);

const DIAGNOSTIC_LINE_RE =
  /(?:error|exception|traceback|assertionerror|failed|fail\b|fatal|panic|segfault|exit\s+code\s+[1-9]|\b[a-zA-Z0-9_./-]+\.(?:mjs|js|ts|tsx|py|cpp|hpp|c|h|rs|java|cs):\d+)/i;

function sha256Hex(input) {
  return createHash('sha256').update(input, 'utf8').digest('hex');
}

function normalizeLineEndings(text) {
  return String(text ?? '').replace(/\r\n/g, '\n').replace(/\r/g, '\n');
}

function resolveEnvFingerprintString(envFingerprint) {
  if (!envFingerprint) return 'default';
  if (typeof envFingerprint === 'string') return envFingerprint.trim() || 'default';
  if (typeof envFingerprint === 'object' && typeof envFingerprint.fingerprint === 'string') {
    return envFingerprint.fingerprint.trim() || 'default';
  }
  return sha256Hex(canonicalJsonStringify(envFingerprint));
}

/**
 * Recursively sorts object keys lexicographically and serializes to canonical JSON.
 * Handles arrays deterministically; optionally sorts JSON-Schema `required` string arrays.
 */
export function canonicalizeValue(
  value,
  { sortSchemaRequired = true, parentKey = '', _seen = null } = {},
) {
  if (value === null || value === undefined) return value;
  if (typeof value === 'number') {
    return Number.isFinite(value) ? value : null;
  }
  if (typeof value !== 'object') return value;
  if (value instanceof Date) {
    return Number.isFinite(value.getTime()) ? value.toISOString() : null;
  }

  const seen = _seen ?? new WeakSet();
  if (seen.has(value)) return '[Circular]';
  seen.add(value);

  try {
    if (Array.isArray(value)) {
      const mapped = value.map((item) =>
        canonicalizeValue(item, { sortSchemaRequired, _seen: seen }),
      );
      if (
        sortSchemaRequired &&
        parentKey === 'required' &&
        mapped.every((item) => typeof item === 'string')
      ) {
        return [...mapped].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
      }
      return mapped;
    }

    const sorted = {};
    const keys = Object.keys(value).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    for (const key of keys) {
      const v = value[key];
      if (v === undefined || typeof v === 'function' || typeof v === 'symbol') continue;
      sorted[key] = canonicalizeValue(v, { sortSchemaRequired, parentKey: key, _seen: seen });
    }
    return sorted;
  } finally {
    seen.delete(value);
  }
}

export function canonicalJsonStringify(value, options = {}) {
  return JSON.stringify(canonicalizeValue(value, options));
}

function extractToolName(tool) {
  if (!tool || typeof tool !== 'object') return '';
  if (typeof tool.function?.name === 'string') return tool.function.name;
  if (typeof tool.name === 'string') return tool.name;
  return '';
}

/**
 * Canonically sorts tool definitions by tool name (tie-breaking by canonical JSON)
 * and recursively sorts all schema keys inside each tool definition.
 */
export function canonicalizeTools(tools = []) {
  if (!Array.isArray(tools) || tools.length === 0) {
    return {
      tools: [],
      canonicalJson: '[]',
      hash: sha256Hex('[]'),
    };
  }

  const normalized = tools.map((tool) => {
    const canonicalObj = canonicalizeValue(tool, { sortSchemaRequired: true });
    const serialized = JSON.stringify(canonicalObj);
    return {
      name: extractToolName(canonicalObj),
      canonicalObj,
      serialized,
    };
  });

  normalized.sort((a, b) => {
    if (a.name < b.name) return -1;
    if (a.name > b.name) return 1;
    if (a.serialized < b.serialized) return -1;
    if (a.serialized > b.serialized) return 1;
    return 0;
  });

  const sortedTools = normalized.map((item) => item.canonicalObj);
  const canonicalJson = JSON.stringify(sortedTools);
  return {
    tools: sortedTools,
    canonicalJson,
    hash: sha256Hex(canonicalJson),
  };
}

/**
 * Extracts volatile metadata blocks (current time, `<environment_details>`, trace IDs, etc.)
 * from text and returns a clean immutable body plus the extracted items to defer to a trailing suffix.
 */
export function extractAndDeferVolatileMetadata(text, { extraPatterns = [] } = {}) {
  const normalized = normalizeLineEndings(text);
  const extracted = [];
  let stable = normalized;

  const applyPattern = (re) => {
    re.lastIndex = 0;
    stable = stable.replace(re, (match) => {
      const trimmed = match.trim();
      if (trimmed.length > 0) extracted.push(trimmed);
      return '';
    });
  };

  for (let i = 0; i < DEFAULT_VOLATILE_BLOCK_PATTERNS.length; i++) {
    applyPattern(DEFAULT_VOLATILE_BLOCK_PATTERNS[i]);
  }

  if (Array.isArray(extraPatterns) && extraPatterns.length > 0) {
    for (const pattern of extraPatterns) {
      if (!(pattern instanceof RegExp)) continue;
      const re = pattern.flags.includes('g')
        ? pattern
        : new RegExp(pattern.source, `${pattern.flags}g`);
      applyPattern(re);
    }
  }

  // Collapse excess blank lines left behind by stripped volatile blocks deterministically.
  stable = stable.replace(/\n{3,}/g, '\n\n').trim();

  const deferredSuffix =
    extracted.length > 0
      ? `<deferred_volatile_suffix>\n${extracted.join('\n')}\n</deferred_volatile_suffix>`
      : '';

  return {
    stableText: stable,
    deferredSuffix,
    extractedItems: extracted,
    volatileCount: extracted.length,
  };
}

/**
 * Canonically normalizes a system prompt by stripping volatile metadata (for trailing suffix
 * deferral) and normalizing line endings and whitespace.
 */
export function canonicalizeSystemPrompt(systemPrompt, options = {}) {
  const { stableText, deferredSuffix, extractedItems, volatileCount } =
    extractAndDeferVolatileMetadata(systemPrompt, options);
  return {
    stableSystemPrompt: stableText,
    deferredSuffix,
    extractedItems,
    volatileCount,
    hash: sha256Hex(stableText),
  };
}

/**
 * Deterministic token estimator / tokenizer for CPU-only prefix indexing when caller
 * supplies raw text instead of pre-tokenized token IDs.
 * Uses deterministic word/punctuation/CJK segmentation hashed to 32-bit unsigned token IDs.
 */
export function deterministicTokenize(text) {
  const normalized = normalizeLineEndings(text);
  if (!normalized) return [];
  const rawUnits =
    normalized.match(/[\u3040-\u30ff\u3400-\u9fff]|[A-Za-z0-9_]+|[^\sA-Za-z0-9_\u3040-\u30ff\u3400-\u9fff]+|\s+/g) ?? [];
  const tokens = new Array(rawUnits.length);
  for (let i = 0; i < rawUnits.length; i++) {
    const str = rawUnits[i];
    let h = 0x811c9dc5;
    for (let j = 0; j < str.length; j++) {
      h ^= str.charCodeAt(j);
      h = Math.imul(h, 0x01000193) >>> 0;
    }
    tokens[i] = h;
  }
  return tokens;
}

/**
 * Converts a token sequence into full-chunk descriptors plus any partial trailing tokens
 * (`tailTokens.length < chunkSize`). When `chunkSize === 1`, every token is a unit and `tailTokens` is empty.
 */
export function toRadixUnits(tokens, chunkSize = DEFAULT_CHUNK_SIZE) {
  if (!Array.isArray(tokens) || tokens.length === 0) {
    return { units: [], tailTokens: [] };
  }
  const size = parsePositiveInt(chunkSize, DEFAULT_CHUNK_SIZE);
  if (size === 1) {
    return {
      units: tokens.map((tok) => ({ key: tok, tokenCount: 1 })),
      tailTokens: [],
    };
  }

  const alignedLen = Math.floor(tokens.length / size) * size;
  const units = [];
  for (let i = 0; i < alignedLen; i += size) {
    const slice = tokens.slice(i, i + size);
    const hash = createHash('sha256')
      .update(slice.join(','), 'utf8')
      .digest('hex')
      .slice(0, 16);
    units.push({
      key: `c${size}:${hash}`,
      tokenCount: size,
    });
  }
  const tailTokens = alignedLen < tokens.length ? tokens.slice(alignedLen) : [];
  return { units, tailTokens };
}

/**
 * Pure deterministic tool output compactor.
 * Preserves head lines, critical diagnostic/error lines, and tail lines within budget,
 * guaranteeing byte-identical output for identical inputs across re-evaluations.
 */
export function compactToolOutputDeterministic(
  rawOutput,
  {
    maxChars = 2048,
    headLines = 12,
    tailLines = 12,
    maxDiagnosticLines = 24,
    spoolPath = null,
  } = {},
) {
  const normalized = normalizeLineEndings(rawOutput);
  const budget = Math.max(128, parsePositiveInt(maxChars, 2048));
  const safeHeadLines = parseNonNegativeInt(headLines, 12);
  const safeTailLines = parseNonNegativeInt(tailLines, 12);
  const safeMaxDiag = parseNonNegativeInt(maxDiagnosticLines, 24);
  if (normalized.length <= budget) {
    const byteLen = Buffer.byteLength(normalized, 'utf8');
    return {
      text: normalized,
      truncated: false,
      originalBytes: byteLen,
      compactedBytes: byteLen,
      sha256: sha256Hex(normalized),
    };
  }

  const lines = normalized.split('\n');
  const pickedIndices = new Set();

  const headCount = Math.min(safeHeadLines, lines.length);
  for (let i = 0; i < headCount; i++) pickedIndices.add(i);

  let diagCount = 0;
  const tailStart = Math.max(headCount, lines.length - safeTailLines);
  for (let i = headCount; i < tailStart; i++) {
    if (diagCount >= safeMaxDiag) break;
    if (DIAGNOSTIC_LINE_RE.test(lines[i])) {
      pickedIndices.add(i);
      diagCount++;
    }
  }
  for (let i = tailStart; i < lines.length; i++) pickedIndices.add(i);

  const sortedIndices = Array.from(pickedIndices).sort((a, b) => a - b);
  const outParts = [];
  let prevIdx = -1;
  for (const idx of sortedIndices) {
    if (prevIdx !== -1 && idx > prevIdx + 1) {
      outParts.push(`... [${idx - prevIdx - 1} lines omitted] ...`);
    }
    outParts.push(lines[idx]);
    prevIdx = idx;
  }

  const footer = spoolPath
    ? `\n[compacted: ${lines.length} lines, sha256=${sha256Hex(normalized).slice(0, 12)}, spool=${spoolPath}]`
    : `\n[compacted: ${lines.length} lines, sha256=${sha256Hex(normalized).slice(0, 12)}]`;

  let body = outParts.join('\n');
  const maxBodyLen = Math.max(64, budget - footer.length);
  if (body.length > maxBodyLen) {
    const keepHead = Math.floor(maxBodyLen * 0.6);
    const keepTail = Math.max(0, maxBodyLen - keepHead - 24);
    body = `${body.slice(0, keepHead)}\n...[truncated]...\n${body.slice(body.length - keepTail)}`;
  }

  const compacted = `${body}${footer}`;
  return {
    text: compacted,
    truncated: true,
    originalBytes: Buffer.byteLength(normalized, 'utf8'),
    compactedBytes: Buffer.byteLength(compacted, 'utf8'),
    sha256: sha256Hex(compacted),
  };
}

/**
 * Write-Once Tool Output Compactor.
 * Once a tool output is compacted for a given key (e.g. toolCallId), the compacted bytes
 * are frozen forever so re-evaluation in the same or later turns is 100% byte-identical.
 */
export class WriteOnceToolCompactor {
  constructor(defaultOptions = {}) {
    const { maxEntries = DEFAULT_COMPACTOR_MAX_ENTRIES, ...rest } = defaultOptions || {};
    this._defaultOptions = { ...rest };
    this._maxEntries = parsePositiveInt(maxEntries, DEFAULT_COMPACTOR_MAX_ENTRIES);
    this._store = new Map();
    this._hits = 0;
    this._writes = 0;
    this._evictions = 0;
    this._bytesSaved = 0;
  }

  compact(key, rawOutput, options = {}) {
    const storeKey = String(key ?? '');
    if (!storeKey) {
      throw new Error('WriteOnceToolCompactor.compact requires a non-empty key');
    }

    const existing = this._store.get(storeKey);
    if (existing) {
      this._store.delete(storeKey);
      this._store.set(storeKey, existing);
      this._hits++;
      return {
        ...existing,
        fromWriteOnceCache: true,
      };
    }

    const mergedOpts = { ...this._defaultOptions, ...options };
    const result = compactToolOutputDeterministic(rawOutput, mergedOpts);
    const frozenBuffer = Buffer.from(result.text, 'utf8');
    const record = Object.freeze({
      key: storeKey,
      text: result.text,
      buffer: frozenBuffer,
      sha256: result.sha256,
      truncated: result.truncated,
      originalBytes: result.originalBytes,
      compactedBytes: result.compactedBytes,
    });

    while (this._store.size >= this._maxEntries) {
      const oldestKey = this._store.keys().next().value;
      if (oldestKey === undefined) break;
      this._store.delete(oldestKey);
      this._evictions++;
    }

    this._store.set(storeKey, record);
    this._writes++;
    this._bytesSaved += Math.max(0, record.originalBytes - record.compactedBytes);

    return {
      ...record,
      fromWriteOnceCache: false,
    };
  }

  get(key) {
    const storeKey = String(key ?? '');
    const existing = this._store.get(storeKey);
    if (!existing) return null;
    this._store.delete(storeKey);
    this._store.set(storeKey, existing);
    return existing;
  }

  has(key) {
    return this._store.has(String(key ?? ''));
  }

  verifyByteIdentical(key, candidateText) {
    const existing = this.get(key);
    if (!existing) return false;
    const candidateBuf = Buffer.from(String(candidateText ?? ''), 'utf8');
    return Buffer.compare(existing.buffer, candidateBuf) === 0;
  }

  stats() {
    return {
      entries: this._store.size,
      maxEntries: this._maxEntries,
      writes: this._writes,
      writeOnceHits: this._hits,
      evictions: this._evictions,
      bytesSaved: this._bytesSaved,
    };
  }
}

/**
 * Enforces `preserve_thinking: true` and blocks mid-session `reasoning_effort` mutations
 * (preventing Qwen4 Jinja template `"Reasoning effort is set to <level>"` prefix invalidation).
 */
export class SessionPrefixGuard {
  constructor({
    throwOnViolation = false,
    defaultReasoningEffort = 'high',
    maxSessions = DEFAULT_MAX_SESSIONS,
    maxViolationsPerSession = DEFAULT_MAX_VIOLATIONS_PER_SESSION,
  } = {}) {
    this._throwOnViolation = Boolean(throwOnViolation);
    this._defaultReasoningEffort = String(defaultReasoningEffort).trim().toLowerCase() || 'high';
    this._maxSessions = parsePositiveInt(maxSessions, DEFAULT_MAX_SESSIONS);
    this._maxViolationsPerSession = parsePositiveInt(
      maxViolationsPerSession,
      DEFAULT_MAX_VIOLATIONS_PER_SESSION,
    );
    this._sessions = new Map();
    this._preserveThinkingEnforcedCount = 0;
    this._blockedReasoningEffortChanges = 0;
  }

  enforce(sessionId, payload = {}) {
    const sid = String(sessionId ?? 'default').trim() || 'default';
    let session = this._sessions.get(sid);
    if (session) {
      this._sessions.delete(sid);
      this._sessions.set(sid, session);
    } else {
      while (this._sessions.size >= this._maxSessions) {
        const oldestSid = this._sessions.keys().next().value;
        if (oldestSid === undefined) break;
        this._sessions.delete(oldestSid);
      }
      session = {
        sessionId: sid,
        lockedReasoningEffort: null,
        turns: 0,
        violations: [],
      };
      this._sessions.set(sid, session);
    }

    const violations = [];
    const out = { ...payload };

    // 1. Enforce preserve_thinking = true unconditionally
    const topPreserve = out.preserve_thinking;
    const kwPreserve = out.chat_template_kwargs?.preserve_thinking;
    if (topPreserve === false || kwPreserve === false) {
      this._preserveThinkingEnforcedCount++;
      violations.push({
        code: 'PRESERVE_THINKING_FORCED_TRUE',
        action: 'ENFORCED',
        requested: false,
        enforced: true,
      });
    }
    out.preserve_thinking = true;
    if (out.chat_template_kwargs && typeof out.chat_template_kwargs === 'object') {
      out.chat_template_kwargs = {
        ...out.chat_template_kwargs,
        preserve_thinking: true,
      };
    } else {
      out.chat_template_kwargs = { preserve_thinking: true };
    }

    // 2. Lock reasoning_effort on first turn and block mid-session changes
    const hasRequestedEffort =
      out.reasoning_effort !== undefined &&
      out.reasoning_effort !== null &&
      String(out.reasoning_effort).trim() !== '';
    const requestedEffort = hasRequestedEffort
      ? String(out.reasoning_effort).trim().toLowerCase()
      : null;

    let reasoningEffortBlocked = false;
    if (session.lockedReasoningEffort === null) {
      session.lockedReasoningEffort = requestedEffort ?? this._defaultReasoningEffort;
      out.reasoning_effort = session.lockedReasoningEffort;
    } else if (requestedEffort !== null && requestedEffort !== session.lockedReasoningEffort) {
      reasoningEffortBlocked = true;
      this._blockedReasoningEffortChanges++;
      const violation = {
        code: 'REASONING_EFFORT_MID_SESSION_CHANGE_BLOCKED',
        action: 'BLOCK',
        locked: session.lockedReasoningEffort,
        requested: requestedEffort,
      };
      violations.push(violation);
      if (session.violations.length >= this._maxViolationsPerSession) {
        session.violations.shift();
      }
      session.violations.push(violation);
      out.reasoning_effort = session.lockedReasoningEffort;

      if (this._throwOnViolation) {
        const err = new Error(
          `Mid-session reasoning_effort change blocked for session "${sid}": locked="${session.lockedReasoningEffort}", requested="${requestedEffort}"`,
        );
        err.code = violation.code;
        throw err;
      }
    } else {
      out.reasoning_effort = session.lockedReasoningEffort;
    }

    session.turns++;
    return {
      payload: out,
      sessionId: sid,
      lockedReasoningEffort: session.lockedReasoningEffort,
      preserveThinking: true,
      blocked: reasoningEffortBlocked,
      violations,
    };
  }

  getSessionState(sessionId) {
    const session = this._sessions.get(String(sessionId ?? 'default').trim() || 'default');
    if (!session) return null;
    return {
      sessionId: session.sessionId,
      lockedReasoningEffort: session.lockedReasoningEffort,
      turns: session.turns,
      violations: [...session.violations],
    };
  }

  resetSession(sessionId) {
    return this._sessions.delete(String(sessionId ?? 'default').trim() || 'default');
  }

  stats() {
    return {
      activeSessions: this._sessions.size,
      preserveThinkingEnforcedCount: this._preserveThinkingEnforcedCount,
      blockedReasoningEffortChanges: this._blockedReasoningEffortChanges,
    };
  }
}

/**
 * Node in the CPU RadixTree.
 * Stores compressed edge units (`units: Array<{ key, tokenCount }>`) and optional
 * partial-page tail sequences (for `chunkSize > 1`) plus CPU-only metadata.
 */
export class RadixNode {
  constructor({ id, parent = null, units = [], meta = null, lastAccessTick = 0 } = {}) {
    this.id = id;
    this.parent = parent;
    this.units = units; // Array<{ key: number|string, tokenCount: number }>
    this.tokenCount = units.reduce((acc, u) => acc + u.tokenCount, 0);
    this.children = new Map(); // first unit key -> RadixNode
    this.partialTails = []; // Array<Array<number|string>> for sub-chunk tails (< chunkSize)
    this.partialTailTokens = 0; // max cached tail token accounting on this node
    this.refCount = 0;
    this.pinned = false;
    this.hitCount = 0;
    this.lastAccessTick = lastAccessTick;
    this.lastAccessAt = Date.now();
    this.meta = meta;
  }

  get isRoot() {
    return this.parent === null;
  }

  get isLeaf() {
    return this.children.size === 0;
  }

  get isEvictableLeaf() {
    return !this.isRoot && this.isLeaf && this.refCount === 0 && !this.pinned;
  }
}

function commonTokenPrefixLength(a, b, bOffset = 0) {
  const bLen = b.length - bOffset;
  if (bLen <= 0) return 0;
  const limit = Math.min(a.length, bLen);
  let i = 0;
  while (i < limit && a[i] === b[bOffset + i]) i++;
  return i;
}

/**
 * SGLang RadixAttention-inspired CPU RadixTree.
 * Supports:
 *  - Token or chunk granularity (`chunkSize = 1` for exact token IDs, `> 1` for paged/chunked keys
 *    with token-exact partial-tail matching across chunk boundaries)
 *  - Longest Common Prefix (LCP) search including mid-edge matches
 *  - Compressed edge splitting on insert
 *  - Path reference counting (`acquire` / `release`) to protect in-flight requests
 *  - Pinning (`pin` / `unpin`) for Tier-0 Repo-Map / System Prompt checkpoints
 *  - Deterministic LRU leaf-only eviction walking from branch tips toward root
 */
export class RadixTree {
  constructor({
    maxCachedTokens = DEFAULT_MAX_CACHED_TOKENS,
    chunkSize = DEFAULT_CHUNK_SIZE,
    maxPartialTailsPerNode = DEFAULT_MAX_PARTIAL_TAILS_PER_NODE,
  } = {}) {
    this.maxCachedTokens = parsePositiveInt(maxCachedTokens, DEFAULT_MAX_CACHED_TOKENS);
    this.chunkSize = parsePositiveInt(chunkSize, DEFAULT_CHUNK_SIZE);
    this.maxPartialTailsPerNode = parsePositiveInt(
      maxPartialTailsPerNode,
      DEFAULT_MAX_PARTIAL_TAILS_PER_NODE,
    );
    this._nextNodeId = 1;
    this._tick = 0;
    this.root = new RadixNode({ id: 0, parent: null, units: [], lastAccessTick: 0 });
    this.totalCachedTokens = 0;
    this.nodeCount = 1; // includes root
    this.evictedTokens = 0;
    this.evictedNodes = 0;
    this.insertCount = 0;
    this.lookupCount = 0;
  }

  _advanceTick() {
    this._tick += 1;
    return this._tick;
  }

  _touchNode(node, tick, incrementHit = true) {
    node.lastAccessTick = tick;
    node.lastAccessAt = Date.now();
    if (incrementHit && !node.isRoot) {
      node.hitCount += 1;
    }
  }

  _decompose(tokensOrUnits) {
    if (!Array.isArray(tokensOrUnits) || tokensOrUnits.length === 0) {
      return { units: [], tailTokens: [], rawTokens: [] };
    }
    const first = tokensOrUnits[0];
    if (first && typeof first === 'object' && 'key' in first && 'tokenCount' in first) {
      return { units: tokensOrUnits, tailTokens: [], rawTokens: null };
    }
    const { units, tailTokens } = toRadixUnits(tokensOrUnits, this.chunkSize);
    return { units, tailTokens, rawTokens: tokensOrUnits };
  }

  _matchPartialTail(node, rawTokens, startOffset = 0) {
    if (!rawTokens || startOffset >= rawTokens.length || node.partialTails.length === 0) {
      return 0;
    }
    let best = 0;
    for (let i = 0; i < node.partialTails.length; i++) {
      const m = commonTokenPrefixLength(node.partialTails[i], rawTokens, startOffset);
      if (m > best) best = m;
    }
    return best;
  }

  _recordPartialTail(node, tailTokens) {
    if (!tailTokens || tailTokens.length === 0) return 0;

    // Check if an existing stored tail is a prefix of `tailTokens` (in-place extension)
    let bestOverlap = 0;
    let extendIdx = -1;
    for (let i = 0; i < node.partialTails.length; i++) {
      const existing = node.partialTails[i];
      const lcp = commonTokenPrefixLength(existing, tailTokens);
      if (lcp > bestOverlap) bestOverlap = lcp;
      if (lcp === existing.length && existing.length <= tailTokens.length) {
        extendIdx = i;
      }
      if (lcp === tailTokens.length) {
        // Already completely covered by an existing partial tail
        return 0;
      }
    }

    const newlyAdded = tailTokens.length - bestOverlap;
    if (extendIdx >= 0) {
      node.partialTails[extendIdx] = [...tailTokens];
    } else {
      if (node.partialTails.length >= this.maxPartialTailsPerNode) {
        const evicted = node.partialTails.shift();
        if (evicted && evicted.length > 0) {
          const drop = Math.min(node.partialTailTokens, evicted.length);
          node.partialTailTokens -= drop;
          this.totalCachedTokens = Math.max(0, this.totalCachedTokens - drop);
        }
      }
      node.partialTails.push([...tailTokens]);
    }

    if (newlyAdded > 0) {
      node.partialTailTokens += newlyAdded;
      this.totalCachedTokens += newlyAdded;
    }
    return newlyAdded;
  }

  /**
   * Longest Common Prefix (LCP) search.
   * Returns matched token count, hit rate, deepest matched node, edge offset, and remainder.
   */
  matchPrefix(tokensOrUnits, { touch = true, lock = false } = {}) {
    this.lookupCount++;
    const { units, tailTokens, rawTokens } = this._decompose(tokensOrUnits);
    const totalTokens = rawTokens
      ? rawTokens.length
      : units.reduce((acc, u) => acc + u.tokenCount, 0) + tailTokens.length;

    if (totalTokens === 0) {
      return {
        matchedTokens: 0,
        totalTokens: 0,
        hitRate: 1,
        node: this.root,
        matchedEdgeOffset: 0,
        matchedUnits: 0,
        isExact: true,
        path: [this.root],
        remainderUnits: [],
      };
    }

    const tick = touch ? this._advanceTick() : this._tick;
    let current = this.root;
    const pathNodes = [this.root];
    let unitIdx = 0;
    let matchedTokens = 0;
    let matchedEdgeOffset = 0;

    while (unitIdx < units.length) {
      const nextUnit = units[unitIdx];
      const child = current.children.get(nextUnit.key);
      if (!child) break;

      let edgeIdx = 0;
      while (
        edgeIdx < child.units.length &&
        unitIdx + edgeIdx < units.length &&
        child.units[edgeIdx].key === units[unitIdx + edgeIdx].key
      ) {
        matchedTokens += child.units[edgeIdx].tokenCount;
        edgeIdx++;
      }

      if (touch) this._touchNode(child, tick, true);
      pathNodes.push(child);
      current = child;
      unitIdx += edgeIdx;
      matchedEdgeOffset = edgeIdx;

      if (edgeIdx < child.units.length) {
        break;
      }
      matchedEdgeOffset = child.units.length;
    }

    // Check sub-chunk partial tails at exact node boundary when chunkSize > 1
    if (
      rawTokens &&
      matchedTokens < totalTokens &&
      (current === this.root || matchedEdgeOffset === current.units.length)
    ) {
      const tailMatch = this._matchPartialTail(current, rawTokens, matchedTokens);
      matchedTokens += tailMatch;
    }

    if (lock && current !== this.root) {
      this.acquire(current);
    }

    return {
      matchedTokens,
      totalTokens,
      hitRate: totalTokens > 0 ? matchedTokens / totalTokens : 1,
      node: current,
      matchedEdgeOffset,
      matchedUnits: unitIdx,
      isExact: matchedTokens === totalTokens,
      path: pathNodes,
      remainderUnits: units.slice(unitIdx),
    };
  }

  /**
   * Inserts a token/unit sequence into the radix tree, splitting existing edges when
   * diverging mid-edge, and automatically evicting LRU unlocked leaves if over budget.
   */
  insert(tokensOrUnits, { meta = null, pin = false, lock = false } = {}) {
    this.insertCount++;
    const { units, tailTokens, rawTokens } = this._decompose(tokensOrUnits);
    const totalInputTokens = rawTokens
      ? rawTokens.length
      : units.reduce((acc, u) => acc + u.tokenCount, 0) + tailTokens.length;

    if (totalInputTokens === 0) {
      return {
        node: this.root,
        insertedTokens: 0,
        alreadyCachedTokens: 0,
        evictedTokens: 0,
        evictedNodes: 0,
      };
    }

    const tick = this._advanceTick();
    let current = this.root;
    let unitIdx = 0;
    let alreadyCachedTokens = 0;
    let targetNode = null;
    let insertedFullTokens = 0;

    while (unitIdx < units.length) {
      const nextUnit = units[unitIdx];
      const child = current.children.get(nextUnit.key);

      if (!child) {
        const remainingUnits = units.slice(unitIdx);
        const newNode = new RadixNode({
          id: this._nextNodeId++,
          parent: current,
          units: remainingUnits,
          meta,
          lastAccessTick: tick,
        });
        newNode.pinned = Boolean(pin);
        current.children.set(remainingUnits[0].key, newNode);
        this.nodeCount++;
        this.totalCachedTokens += newNode.tokenCount;
        insertedFullTokens = newNode.tokenCount;
        targetNode = newNode;
        break;
      }

      let edgeIdx = 0;
      while (
        edgeIdx < child.units.length &&
        unitIdx + edgeIdx < units.length &&
        child.units[edgeIdx].key === units[unitIdx + edgeIdx].key
      ) {
        alreadyCachedTokens += child.units[edgeIdx].tokenCount;
        edgeIdx++;
      }

      if (edgeIdx === child.units.length) {
        this._touchNode(child, tick, false);
        current = child;
        unitIdx += edgeIdx;
        continue;
      }

      // Split `child` at `edgeIdx`
      const prefixUnits = child.units.slice(0, edgeIdx);
      const suffixUnits = child.units.slice(edgeIdx);

      const splitNode = new RadixNode({
        id: this._nextNodeId++,
        parent: current,
        units: prefixUnits,
        meta: null,
        lastAccessTick: Math.max(child.lastAccessTick, tick),
      });
      splitNode.refCount = child.refCount;
      splitNode.pinned = child.pinned;
      splitNode.hitCount = child.hitCount;

      child.parent = splitNode;
      child.units = suffixUnits;
      child.tokenCount = suffixUnits.reduce((acc, u) => acc + u.tokenCount, 0);

      current.children.set(prefixUnits[0].key, splitNode);
      splitNode.children.set(suffixUnits[0].key, child);
      this.nodeCount++;

      unitIdx += edgeIdx;
      if (unitIdx === units.length) {
        if (meta !== null) splitNode.meta = meta;
        if (pin) splitNode.pinned = true;
        targetNode = splitNode;
        break;
      }

      const branchUnits = units.slice(unitIdx);
      const newBranch = new RadixNode({
        id: this._nextNodeId++,
        parent: splitNode,
        units: branchUnits,
        meta,
        lastAccessTick: tick,
      });
      newBranch.pinned = Boolean(pin);
      splitNode.children.set(branchUnits[0].key, newBranch);
      this.nodeCount++;
      this.totalCachedTokens += newBranch.tokenCount;
      insertedFullTokens = newBranch.tokenCount;
      targetNode = newBranch;
      break;
    }

    if (!targetNode) {
      targetNode = current;
      if (meta !== null) targetNode.meta = meta;
      if (pin) this.pin(targetNode);
    }

    const tailAdded = this._recordPartialTail(targetNode, tailTokens);
    const totalInserted = insertedFullTokens + tailAdded;
    const totalAlreadyCached = totalInputTokens - totalInserted;

    if (lock && targetNode !== this.root) this.acquire(targetNode);
    const evictRes = this._enforceBudget(targetNode);

    return {
      node: targetNode,
      insertedTokens: totalInserted,
      alreadyCachedTokens: totalAlreadyCached,
      evictedTokens: evictRes.evictedTokens,
      evictedNodes: evictRes.evictedNodes,
    };
  }

  /**
   * Increments reference count along the path from `node` up to root (excluding root).
   */
  acquire(node) {
    let cur = node;
    while (cur && !cur.isRoot) {
      cur.refCount += 1;
      cur = cur.parent;
    }
  }

  /**
   * Decrements reference count along the path from `node` up to root (clamped at 0).
   */
  release(node) {
    let cur = node;
    while (cur && !cur.isRoot) {
      if (cur.refCount > 0) cur.refCount -= 1;
      cur = cur.parent;
    }
  }

  /**
   * Pins a node and its ancestors so they are exempt from LRU eviction.
   */
  pin(node) {
    let cur = node;
    while (cur && !cur.isRoot) {
      cur.pinned = true;
      cur = cur.parent;
    }
  }

  /**
   * Unpins a single node (does not unpin ancestors that may be shared with other pinned branches).
   */
  unpin(node) {
    if (node && !node.isRoot) {
      node.pinned = false;
    }
  }

  _collectEvictableLeaves(excludeNode = null) {
    const leaves = [];
    const stack = [this.root];
    while (stack.length > 0) {
      const node = stack.pop();
      if (node !== excludeNode && node.isEvictableLeaf) {
        leaves.push(node);
        continue;
      }
      for (const child of node.children.values()) {
        stack.push(child);
      }
    }
    return leaves;
  }

  /**
   * Evicts the single least-recently-used evictable leaf node in O(N) without sorting.
   */
  evictOneLeaf(excludeNode = null) {
    let victim = null;
    const stack = [this.root];
    while (stack.length > 0) {
      const node = stack.pop();
      if (node !== excludeNode && node.isEvictableLeaf) {
        if (
          victim === null ||
          node.lastAccessTick < victim.lastAccessTick ||
          (node.lastAccessTick === victim.lastAccessTick && node.id < victim.id)
        ) {
          victim = node;
        }
        continue;
      }
      for (const child of node.children.values()) {
        stack.push(child);
      }
    }
    if (victim === null) return null;
    const parent = victim.parent;
    if (parent) {
      parent.children.delete(victim.units[0].key);
    }
    victim.parent = null;

    const freed = victim.tokenCount + victim.partialTailTokens;
    this.totalCachedTokens = Math.max(0, this.totalCachedTokens - freed);
    this.nodeCount -= 1;
    this.evictedTokens += freed;
    this.evictedNodes += 1;
    return { node: victim, freedTokens: freed };
  }

  /**
   * Evicts LRU leaf nodes (walking branch tips toward root) until at least `tokensToFree`
   * have been reclaimed or no evictable leaves remain.
   */
  evict(tokensToFree, { excludeNode = null } = {}) {
    const raw = Number(tokensToFree);
    const target = Number.isFinite(raw) ? Math.max(0, Math.floor(raw)) : (raw === Infinity ? Infinity : 0);
    let freedTokens = 0;
    let freedNodes = 0;
    const victims = [];

    while (freedTokens < target) {
      const evicted = this.evictOneLeaf(excludeNode);
      if (!evicted) {
        return {
          evictedTokens: freedTokens,
          evictedNodes: freedNodes,
          remainingTokens: this.totalCachedTokens,
          exhausted: true,
          victims,
        };
      }
      freedTokens += evicted.freedTokens;
      freedNodes += 1;
      victims.push(evicted.node.id);
    }

    return {
      evictedTokens: freedTokens,
      evictedNodes: freedNodes,
      remainingTokens: this.totalCachedTokens,
      exhausted: false,
      victims,
    };
  }

  _enforceBudget(newlyInsertedNode = null) {
    if (this.totalCachedTokens <= this.maxCachedTokens) {
      return { evictedTokens: 0, evictedNodes: 0 };
    }
    const overflow = this.totalCachedTokens - this.maxCachedTokens;
    return this.evict(overflow, { excludeNode: newlyInsertedNode });
  }

  clear() {
    this.root = new RadixNode({ id: 0, parent: null, units: [], lastAccessTick: 0 });
    this.totalCachedTokens = 0;
    this.nodeCount = 1;
  }

  stats() {
    return {
      vramMiB: VRAM_USAGE_MIB,
      chunkSize: this.chunkSize,
      maxCachedTokens: this.maxCachedTokens,
      totalCachedTokens: this.totalCachedTokens,
      nodeCount: this.nodeCount,
      evictedTokens: this.evictedTokens,
      evictedNodes: this.evictedNodes,
      insertCount: this.insertCount,
      lookupCount: this.lookupCount,
    };
  }
}

/**
 * 2-Hit Promotion Filter for `.strata-snap` cross-session prefix snapshots.
 * - Maintains `prefix_index` bounded to `<= 256` entries (LRU evicted).
 * - Keys by SHA-256 of `(envFingerprint, prefixHash)`.
 * - 1st hit: writes 0 B to disk, records `hits = 1`.
 * - 2nd hit: promotes to `.strata-snap` eligible within strict `<= 8 GiB` LRU disk quota.
 * - Auto-prunes stale entries on `envFingerprint` mismatch.
 */
export class StrataSnapPromotionFilter {
  constructor({
    minTokens = DEFAULT_SNAP_MIN_TOKENS,
    maxIndexEntries = DEFAULT_SNAP_MAX_INDEX_ENTRIES,
    maxDiskBytes = DEFAULT_SNAP_MAX_DISK_BYTES,
    snapDir = '.strata-snap',
  } = {}) {
    this.minTokens = parsePositiveInt(minTokens, DEFAULT_SNAP_MIN_TOKENS);
    this.maxIndexEntries = parsePositiveInt(maxIndexEntries, DEFAULT_SNAP_MAX_INDEX_ENTRIES);
    this.maxDiskBytes = parsePositiveInt(maxDiskBytes, DEFAULT_SNAP_MAX_DISK_BYTES);
    this.snapDir = String(snapDir || '.strata-snap');

    this._entries = new Map(); // compositeKey -> entry
    this._tick = 0;
    this._diskUsedBytes = 0;
    this._prunedMismatchCount = 0;
    this._evictedSnapCount = 0;
  }

  computeKey(envFingerprint, prefixHash) {
    const fp = resolveEnvFingerprintString(envFingerprint);
    return sha256Hex(`${fp}::${String(prefixHash ?? '')}`);
  }

  recordPrefix({
    envFingerprint,
    prefixHash,
    tokenCount,
    estimatedSnapBytes = 0,
    sessionId = null,
  }) {
    const fp = resolveEnvFingerprintString(envFingerprint);
    const tokens = parseNonNegativeInt(tokenCount, 0);
    if (tokens < this.minTokens) {
      return {
        eligible: false,
        reason: 'below_min_tokens',
        hits: 0,
        promoted: false,
        justPromoted: false,
        diskWriteBytes: 0,
        snapPath: null,
        evictedSnaps: [],
      };
    }

    this._tick += 1;
    const key = this.computeKey(fp, prefixHash);
    let entry = this._entries.get(key);

    if (!entry) {
      this._evictIndexOverflowIfNeeded();
      entry = {
        key,
        envFingerprint: fp,
        prefixHash: String(prefixHash),
        tokenCount: tokens,
        hits: 1,
        promoted: false,
        snapBytes: 0,
        snapPath: null,
        firstSeenSessionId: sessionId,
        lastSeenSessionId: sessionId,
        lastAccessTick: this._tick,
        lastAccessAt: Date.now(),
      };
      this._entries.set(key, entry);
      // 1st hit strictly writes 0 B
      return {
        eligible: true,
        reason: 'first_hit_zero_write',
        key,
        hits: 1,
        promoted: false,
        justPromoted: false,
        diskWriteBytes: 0,
        snapPath: null,
        evictedSnaps: [],
      };
    }

    entry.hits += 1;
    entry.lastSeenSessionId = sessionId;
    entry.lastAccessTick = this._tick;
    entry.lastAccessAt = Date.now();
    entry.tokenCount = Math.max(entry.tokenCount, tokens);

    let justPromoted = false;
    let diskWriteBytes = 0;
    let evictedSnaps = [];

    if (!entry.promoted && entry.hits >= 2) {
      const rawBytes = Number(estimatedSnapBytes);
      const bytesToAllocate =
        rawBytes === Infinity ? Infinity : parseNonNegativeInt(estimatedSnapBytes, 0);
      if (bytesToAllocate > this.maxDiskBytes) {
        return {
          eligible: true,
          reason: 'exceeds_disk_quota',
          key,
          hits: entry.hits,
          promoted: false,
          justPromoted: false,
          diskWriteBytes: 0,
          snapPath: null,
          evictedSnaps: [],
        };
      }

      evictedSnaps = this.enforceDiskQuota(bytesToAllocate, key);
      entry.promoted = true;
      entry.snapBytes = bytesToAllocate;
      entry.snapPath = path.posix.join(this.snapDir, `${key.slice(0, 16)}.strata-snap`);
      this._diskUsedBytes += bytesToAllocate;
      justPromoted = true;
      diskWriteBytes = bytesToAllocate;
    }

    return {
      eligible: true,
      reason: justPromoted ? 'promoted_on_second_hit' : 'already_promoted',
      key,
      hits: entry.hits,
      promoted: entry.promoted,
      justPromoted,
      diskWriteBytes,
      snapPath: entry.snapPath,
      evictedSnaps,
    };
  }

  isPromoted(envFingerprint, prefixHash) {
    const entry = this._entries.get(this.computeKey(envFingerprint, prefixHash));
    return Boolean(entry?.promoted);
  }

  getEntry(envFingerprint, prefixHash) {
    const entry = this._entries.get(this.computeKey(envFingerprint, prefixHash));
    return entry ? { ...entry } : null;
  }

  _evictIndexOverflowIfNeeded() {
    while (this._entries.size >= this.maxIndexEntries) {
      let oldest = null;
      for (const entry of this._entries.values()) {
        if (!oldest || entry.lastAccessTick < oldest.lastAccessTick) {
          oldest = entry;
        }
      }
      if (!oldest) break;
      if (oldest.promoted && oldest.snapBytes > 0) {
        this._diskUsedBytes = Math.max(0, this._diskUsedBytes - oldest.snapBytes);
        this._evictedSnapCount += 1;
      }
      this._entries.delete(oldest.key);
    }
  }

  enforceDiskQuota(incomingBytes = 0, excludeKey = null) {
    const safeIncoming = parseNonNegativeInt(incomingBytes, 0);
    const evicted = [];
    while (this._diskUsedBytes + safeIncoming > this.maxDiskBytes) {
      let oldestPromoted = null;
      for (const entry of this._entries.values()) {
        if (entry.key === excludeKey || !entry.promoted) continue;
        if (!oldestPromoted || entry.lastAccessTick < oldestPromoted.lastAccessTick) {
          oldestPromoted = entry;
        }
      }
      if (!oldestPromoted) break;
      this._diskUsedBytes = Math.max(0, this._diskUsedBytes - oldestPromoted.snapBytes);
      oldestPromoted.promoted = false;
      const freedPath = oldestPromoted.snapPath;
      oldestPromoted.snapBytes = 0;
      oldestPromoted.snapPath = null;
      this._evictedSnapCount += 1;
      evicted.push({ key: oldestPromoted.key, snapPath: freedPath });
    }
    return evicted;
  }

  /**
   * Auto-prunes all index entries whose `envFingerprint` does not match `activeEnvFingerprint`.
   */
  pruneByEnvFingerprint(activeEnvFingerprint) {
    const activeFp = resolveEnvFingerprintString(activeEnvFingerprint);
    const pruned = [];
    for (const [key, entry] of this._entries.entries()) {
      if (entry.envFingerprint !== activeFp) {
        if (entry.promoted && entry.snapBytes > 0) {
          this._diskUsedBytes = Math.max(0, this._diskUsedBytes - entry.snapBytes);
        }
        pruned.push({ key, snapPath: entry.snapPath, envFingerprint: entry.envFingerprint });
        this._entries.delete(key);
        this._prunedMismatchCount += 1;
      }
    }
    return {
      activeEnvFingerprint: activeFp,
      prunedCount: pruned.length,
      pruned,
    };
  }

  exportIndex() {
    return {
      version: 1,
      minTokens: this.minTokens,
      maxIndexEntries: this.maxIndexEntries,
      maxDiskBytes: this.maxDiskBytes,
      diskUsedBytes: this._diskUsedBytes,
      entries: Array.from(this._entries.values()).map((e) => ({ ...e })),
    };
  }

  importIndex(data) {
    this._entries.clear();
    this._diskUsedBytes = 0;
    const entries = Array.isArray(data?.entries) ? data.entries.slice(0, this.maxIndexEntries) : [];
    for (const e of entries) {
      if (!e || typeof e.key !== 'string') continue;
      const copy = {
        ...e,
        hits: parseNonNegativeInt(e.hits, 0),
        tokenCount: parseNonNegativeInt(e.tokenCount, 0),
        snapBytes: parseNonNegativeInt(e.snapBytes, 0),
        lastAccessTick: parseNonNegativeInt(e.lastAccessTick, 0),
      };
      this._entries.set(copy.key, copy);
      if (copy.promoted && copy.snapBytes > 0) {
        this._diskUsedBytes += copy.snapBytes;
      }
      if (copy.lastAccessTick > this._tick) {
        this._tick = copy.lastAccessTick;
      }
    }
  }

  saveIndexToFile(filePath) {
    const dir = path.dirname(filePath);
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(filePath, `${canonicalJsonStringify(this.exportIndex())}\n`, 'utf8');
  }

  loadIndexFromFile(filePath) {
    const raw = fs.readFileSync(filePath, 'utf8');
    this.importIndex(JSON.parse(raw));
  }

  stats() {
    let promotedCount = 0;
    for (const entry of this._entries.values()) {
      if (entry.promoted) promotedCount += 1;
    }
    return {
      indexEntries: this._entries.size,
      maxIndexEntries: this.maxIndexEntries,
      promotedCount,
      diskUsedBytes: this._diskUsedBytes,
      maxDiskBytes: this.maxDiskBytes,
      prunedMismatchCount: this._prunedMismatchCount,
      evictedSnapCount: this._evictedSnapCount,
    };
  }
}

/**
 * Normalizes a multi-turn chat/agent request into an immutable prefix + trailing volatile suffix:
 *  - Canonically sorts system prompt & tool definitions.
 *  - Extracts volatile metadata (`<environment_details>`, `# Current Time`, etc.) from system
 *    prompt & messages and defers them to a single trailing suffix outside the cached prefix.
 *  - Compacts tool role outputs deterministically via WriteOnceToolCompactor.
 *  - Enforces `preserve_thinking: true` and blocks mid-session `reasoning_effort` changes.
 */
export function normalizePromptRequest(
  request = {},
  {
    sessionId = 'default',
    compactor = null,
    sessionGuard = null,
    extraVolatilePatterns = [],
    toolCompactionOptions = {},
  } = {},
) {
  const activeCompactor = compactor ?? new WriteOnceToolCompactor(toolCompactionOptions);
  const activeGuard = sessionGuard ?? new SessionPrefixGuard();

  const guardResult = activeGuard.enforce(sessionId, {
    preserve_thinking: request.preserve_thinking,
    reasoning_effort: request.reasoning_effort,
    chat_template_kwargs: request.chat_template_kwargs,
  });

  const sysResult = canonicalizeSystemPrompt(request.systemPrompt ?? '', {
    extraPatterns: extraVolatilePatterns,
  });
  const toolsResult = canonicalizeTools(request.tools ?? []);

  const deferredItems = [...sysResult.extractedItems];
  const normalizedMessages = [];
  const rawMessages = Array.isArray(request.messages) ? request.messages : [];

  for (let i = 0; i < rawMessages.length; i++) {
    const msg = rawMessages[i];
    if (!msg || typeof msg !== 'object') continue;
    const role = String(msg.role ?? 'user');
    const rawContent = typeof msg.content === 'string' ? msg.content : canonicalJsonStringify(msg.content ?? '');

    if (role === 'tool') {
      const toolKey =
        msg.tool_call_id ??
        msg.toolCallId ??
        `${sessionId}:tool:${msg.name ?? 'unknown'}:${i}:${sha256Hex(rawContent).slice(0, 12)}`;
      const compacted = activeCompactor.compact(toolKey, rawContent, toolCompactionOptions);
      normalizedMessages.push({
        role: 'tool',
        name: msg.name ?? undefined,
        tool_call_id: String(toolKey),
        content: compacted.text,
        sha256: compacted.sha256,
      });
      continue;
    }

    const stripped = extractAndDeferVolatileMetadata(rawContent, {
      extraPatterns: extraVolatilePatterns,
    });
    if (stripped.extractedItems.length > 0) {
      deferredItems.push(...stripped.extractedItems);
    }

    const cleanMsg = {
      role,
      content: stripped.stableText,
    };
    if (msg.name !== undefined) cleanMsg.name = msg.name;
    if (msg.tool_calls !== undefined) {
      cleanMsg.tool_calls = canonicalizeValue(msg.tool_calls);
    }
    if (msg.reasoning_content !== undefined) {
      cleanMsg.reasoning_content = normalizeLineEndings(msg.reasoning_content);
    }
    normalizedMessages.push(cleanMsg);
  }

  const trailingVolatileSuffix =
    deferredItems.length > 0
      ? `<deferred_volatile_suffix>\n${deferredItems.join('\n')}\n</deferred_volatile_suffix>`
      : '';

  const immutablePrefixEnvelope = {
    systemPrompt: sysResult.stableSystemPrompt,
    tools: toolsResult.tools,
    reasoning_effort: guardResult.lockedReasoningEffort,
    preserve_thinking: true,
    messages: normalizedMessages,
  };

  const canonicalPrefixText = [
    `[SYSTEM]\n${sysResult.stableSystemPrompt}`,
    `[TOOLS]\n${toolsResult.canonicalJson}`,
    `[POLICY]\nreasoning_effort=${guardResult.lockedReasoningEffort};preserve_thinking=true`,
    ...normalizedMessages.map((m) => {
      const thinkPart = m.reasoning_content ? `<think>${m.reasoning_content}</think>\n` : '';
      const toolCallsPart = m.tool_calls ? `\n<tool_calls>${canonicalJsonStringify(m.tool_calls)}</tool_calls>` : '';
      return `[${m.role.toUpperCase()}${m.name ? `:${m.name}` : ''}]\n${thinkPart}${m.content}${toolCallsPart}`;
    }),
  ].join('\n\n');

  const prefixHash = sha256Hex(canonicalPrefixText);

  return {
    immutablePrefixEnvelope,
    canonicalPrefixText,
    prefixHash,
    trailingVolatileSuffix,
    volatileDeferredCount: deferredItems.length,
    systemPromptHash: sysResult.hash,
    toolsHash: toolsResult.hash,
    guard: guardResult,
    requestPayload: {
      ...request,
      systemPrompt: sysResult.stableSystemPrompt,
      tools: toolsResult.tools,
      messages: normalizedMessages,
      trailingVolatileSuffix,
      preserve_thinking: true,
      reasoning_effort: guardResult.lockedReasoningEffort,
      chat_template_kwargs: guardResult.payload.chat_template_kwargs,
    },
  };
}

/**
 * End-to-end RadixPrefixCache engine combining:
 *  - Immutable Prompt Normalizer (canonical sort, volatile suffix deferral, Write-Once compaction)
 *  - SessionPrefixGuard (`preserve_thinking` + `reasoning_effort` lock)
 *  - CPU RadixTree (LCP search, refCount, LRU leaf eviction)
 *  - 2-Hit `.strata-snap` Promotion Filter
 *  - Cache hit rate & cache-bust telemetry
 */
export class RadixPrefixCache {
  constructor({
    maxCachedTokens = DEFAULT_MAX_CACHED_TOKENS,
    chunkSize = DEFAULT_CHUNK_SIZE,
    envFingerprint = 'default',
    snapMinTokens = DEFAULT_SNAP_MIN_TOKENS,
    snapMaxIndexEntries = DEFAULT_SNAP_MAX_INDEX_ENTRIES,
    snapMaxDiskBytes = DEFAULT_SNAP_MAX_DISK_BYTES,
    snapDir = '.strata-snap',
    throwOnGuardViolation = false,
    defaultReasoningEffort = 'high',
    toolCompactionOptions = {},
    extraVolatilePatterns = [],
    maxSessions = DEFAULT_MAX_SESSIONS,
  } = {}) {
    this.envFingerprint = resolveEnvFingerprintString(envFingerprint);
    this._maxSessions = parsePositiveInt(maxSessions, DEFAULT_MAX_SESSIONS);
    this.tree = new RadixTree({ maxCachedTokens, chunkSize });
    this.snapFilter = new StrataSnapPromotionFilter({
      minTokens: snapMinTokens,
      maxIndexEntries: snapMaxIndexEntries,
      maxDiskBytes: snapMaxDiskBytes,
      snapDir,
    });
    this.compactor = new WriteOnceToolCompactor(toolCompactionOptions);
    this.sessionGuard = new SessionPrefixGuard({
      throwOnViolation: throwOnGuardViolation,
      defaultReasoningEffort,
      maxSessions: this._maxSessions,
    });
    this._extraVolatilePatterns = extraVolatilePatterns;

    this._sessionLastTokens = new Map();
    this._totalPromptTokens = 0;
    this._totalMatchedTokens = 0;
    this._totalReusablePrefixTokens = 0;
    this._cacheBustCount = 0;
    this._volatileDeferredTotal = 0;
    this._requestsProcessed = 0;
  }

  /**
   * Pre-warms a static Tier-0 prefix (e.g. Repo-Map + canonical system prompt + tools)
   * into the RadixTree, optionally pinning it against LRU eviction.
   */
  warmPrefix(tokens, { pin = true, meta = { tier: 'tier0_repo_map' } } = {}) {
    return this.tree.insert(tokens, { pin, meta });
  }

  /**
   * Updates the active environment fingerprint and auto-prunes stale `.strata-snap` entries.
   */
  setEnvFingerprint(nextEnvFingerprint) {
    this.envFingerprint = resolveEnvFingerprintString(nextEnvFingerprint);
    return this.snapFilter.pruneByEnvFingerprint(this.envFingerprint);
  }

  /**
   * Normalizes a request, runs LCP lookup on the CPU RadixTree, inserts new tail tokens,
   * evaluates the 2-hit `.strata-snap` filter, and records hit-rate & cache-bust metrics.
   */
  prepareRequest(sessionId, request = {}, {
    prefixTokens = null,
    lock = false,
    pin = false,
    estimatedSnapBytes = 0,
    recordSnap = true,
  } = {}) {
    const sid = String(sessionId ?? 'default').trim() || 'default';
    const normalized = normalizePromptRequest(request, {
      sessionId: sid,
      compactor: this.compactor,
      sessionGuard: this.sessionGuard,
      extraVolatilePatterns: this._extraVolatilePatterns,
    });

    const tokens = Array.isArray(prefixTokens)
      ? prefixTokens
      : deterministicTokenize(normalized.canonicalPrefixText);

    const lcp = this.tree.matchPrefix(tokens, { touch: true, lock: false });

    const prev = this._sessionLastTokens.get(sid);
    let cacheBusted = false;
    let missReason = 'none';
    const expectedReusable = prev ? Math.min(prev.tokenLength, tokens.length) : lcp.matchedTokens;

    if (prev && lcp.matchedTokens < expectedReusable) {
      cacheBusted = true;
      this._cacheBustCount += 1;
      if (prev.systemHash !== normalized.systemPromptHash) {
        missReason = 'system_prompt_mutated';
      } else if (prev.toolsHash !== normalized.toolsHash) {
        missReason = 'tools_mutated';
      } else {
        missReason = 'prefix_evicted_or_diverged';
      }
    } else if (lcp.matchedTokens === 0 && tokens.length > 0) {
      missReason = 'cold_start';
    }

    const insertRes = this.tree.insert(tokens, {
      pin,
      lock,
      meta: {
        sessionId: sid,
        prefixHash: normalized.prefixHash,
        tokenLength: tokens.length,
      },
    });

    if (this._sessionLastTokens.has(sid)) {
      this._sessionLastTokens.delete(sid);
    } else {
      while (this._sessionLastTokens.size >= this._maxSessions) {
        const oldestSid = this._sessionLastTokens.keys().next().value;
        if (oldestSid === undefined) break;
        this._sessionLastTokens.delete(oldestSid);
      }
    }
    this._sessionLastTokens.set(sid, {
      tokenLength: tokens.length,
      systemHash: normalized.systemPromptHash,
      toolsHash: normalized.toolsHash,
    });

    const snapDecision = recordSnap
      ? this.snapFilter.recordPrefix({
          envFingerprint: this.envFingerprint,
          prefixHash: normalized.prefixHash,
          tokenCount: tokens.length,
          estimatedSnapBytes,
          sessionId: sid,
        })
      : null;

    this._requestsProcessed += 1;
    this._totalPromptTokens += tokens.length;
    this._totalMatchedTokens += lcp.matchedTokens;
    this._totalReusablePrefixTokens += expectedReusable;
    this._volatileDeferredTotal += normalized.volatileDeferredCount;

    return {
      normalized,
      tokens,
      lcp,
      insert: insertRes,
      node: insertRes.node,
      cacheBusted,
      missReason,
      snapDecision,
      release: (() => {
        let released = false;
        return () => {
          if (lock && !released) {
            released = true;
            this.tree.release(insertRes.node);
          }
        };
      })(),
    };
  }

  getMetrics() {
    const tokenCacheHitRate =
      this._totalPromptTokens > 0 ? this._totalMatchedTokens / this._totalPromptTokens : 1;
    const reusablePrefixHitRate =
      this._totalReusablePrefixTokens > 0
        ? Math.min(1, this._totalMatchedTokens / this._totalReusablePrefixTokens)
        : 1;

    return {
      vramMiB: VRAM_USAGE_MIB,
      requestsProcessed: this._requestsProcessed,
      totalPromptTokens: this._totalPromptTokens,
      totalMatchedTokens: this._totalMatchedTokens,
      totalReusablePrefixTokens: this._totalReusablePrefixTokens,
      tokenCacheHitRate,
      reusablePrefixHitRate,
      cacheBustCount: this._cacheBustCount,
      volatileDeferredTotal: this._volatileDeferredTotal,
      guard: this.sessionGuard.stats(),
      compactor: this.compactor.stats(),
      tree: this.tree.stats(),
      snap: this.snapFilter.stats(),
    };
  }
}

export function createRadixPrefixCache(options = {}) {
  return new RadixPrefixCache(options);
}
