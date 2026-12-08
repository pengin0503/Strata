/**
 * Zone-A Desktop Host environment fingerprint & selective cache quarantine module
 * for AMD Radeon RX 7800 XT (gfx1101).
 */
import { createHash } from 'node:crypto';

const FINGERPRINT_KEYS = Object.freeze([
  'rocmVersion',
  'adrenalinVersion',
  'modelHash',
  'pleHash',
  'gpuArch',
]);

const QUARANTINE_RULES = Object.freeze({
  rocmVersion: Object.freeze(['hipblaslt_cache', 'miopen_cache']),
  adrenalinVersion: Object.freeze(['hipblaslt_cache', 'miopen_cache']),
  modelHash: Object.freeze(['prompt_cache', 'strata_snap']),
  pleHash: Object.freeze(['prompt_cache', 'strata_snap']),
  gpuArch: Object.freeze(['hipblaslt_cache', 'miopen_cache', 'prompt_cache', 'strata_snap']),
});

function normalizeField(value, fallback = '') {
  if (value === null || value === undefined) return fallback;
  return String(value).trim();
}

function normalizeConfig({
  rocmVersion = '',
  adrenalinVersion = '',
  modelHash = '',
  pleHash = '',
  gpuArch = 'gfx1101',
} = {}) {
  return Object.freeze({
    rocmVersion: normalizeField(rocmVersion, ''),
    adrenalinVersion: normalizeField(adrenalinVersion, ''),
    modelHash: normalizeField(modelHash, ''),
    pleHash: normalizeField(pleHash, ''),
    gpuArch: normalizeField(gpuArch, 'gfx1101') || 'gfx1101',
  });
}

function resolveFingerprintRecord(input) {
  if (!input || typeof input !== 'object') return computeEnvFingerprint({});
  if (typeof input.fingerprint === 'string' && input.config && typeof input.config === 'object') {
    return { fingerprint: input.fingerprint, config: normalizeConfig(input.config) };
  }
  return computeEnvFingerprint(input);
}

export function computeEnvFingerprint({
  rocmVersion = '',
  adrenalinVersion = '',
  modelHash = '',
  pleHash = '',
  gpuArch = 'gfx1101',
} = {}) {
  const config = normalizeConfig({ rocmVersion, adrenalinVersion, modelHash, pleHash, gpuArch });
  const canonicalPayload = JSON.stringify(FINGERPRINT_KEYS.map((key) => [key, config[key]]));
  const fingerprint = createHash('sha256').update(canonicalPayload, 'utf8').digest('hex');
  return Object.freeze({ fingerprint, algorithm: 'sha256', config });
}

export function diffEnvFingerprint(prev, next) {
  const prevRecord = resolveFingerprintRecord(prev);
  const nextRecord = resolveFingerprintRecord(next);

  const changedKeys = [];
  const changes = {};
  const targetSet = new Set();

  for (const key of FINGERPRINT_KEYS) {
    const before = prevRecord.config[key];
    const after = nextRecord.config[key];
    if (before !== after) {
      changedKeys.push(key);
      changes[key] = { before, after };
      for (const target of QUARANTINE_RULES[key] ?? []) targetSet.add(target);
    }
  }

  return {
    changed: changedKeys.length > 0,
    prevFingerprint: prevRecord.fingerprint,
    nextFingerprint: nextRecord.fingerprint,
    changedKeys,
    changes,
    quarantineTargets: Array.from(targetSet),
  };
}
