import { execFile } from 'node:child_process';
import { randomBytes, randomUUID } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

export const DEFAULT_LOCAL_RLHF_SETTINGS = Object.freeze({
  enabled: false,
  autoTest: false,
  alphaRlvr: 0.6,
  minPairsToTrain: 20,
  activeAdapter: null,
});

const VALID_VOTES = new Set(['A', 'B', 'tie']);
const ROUTE_PREFIX = '/api/local-rlhf/';

function clampUnit(value, fallback) {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return fallback;
  }
  return Math.min(1, Math.max(0, value));
}

function roundScore(value) {
  return Math.round(value * 1e6) / 1e6;
}

export function normalizeLocalRlhfSettings(raw) {
  const input = raw && typeof raw === 'object' ? raw : {};
  const enabled =
    typeof input.enabled === 'boolean'
      ? input.enabled
      : DEFAULT_LOCAL_RLHF_SETTINGS.enabled;
  const autoTest =
    typeof input.autoTest === 'boolean'
      ? input.autoTest
      : DEFAULT_LOCAL_RLHF_SETTINGS.autoTest;
  const alphaRlvr = clampUnit(
    input.alphaRlvr,
    DEFAULT_LOCAL_RLHF_SETTINGS.alphaRlvr,
  );
  const minPairsToTrain =
    typeof input.minPairsToTrain === 'number' &&
    Number.isFinite(input.minPairsToTrain) &&
    input.minPairsToTrain >= 1
      ? Math.floor(input.minPairsToTrain)
      : DEFAULT_LOCAL_RLHF_SETTINGS.minPairsToTrain;
  const activeAdapter =
    typeof input.activeAdapter === 'string' &&
    input.activeAdapter.trim().length > 0
      ? input.activeAdapter.trim()
      : null;

  return {
    enabled,
    autoTest,
    alphaRlvr,
    minPairsToTrain,
    activeAdapter,
  };
}

function computeHybridScores(vote, alphaRlvr, rlvrScoreA, rlvrScoreB) {
  let humanA = 0.5;
  let humanB = 0.5;
  if (vote === 'A') {
    humanA = 1.0;
    humanB = 0.0;
  } else if (vote === 'B') {
    humanA = 0.0;
    humanB = 1.0;
  }

  const verifiedA = clampUnit(rlvrScoreA, 0.5);
  const verifiedB = clampUnit(rlvrScoreB, 0.5);
  const weightRlvr = clampUnit(
    alphaRlvr,
    DEFAULT_LOCAL_RLHF_SETTINGS.alphaRlvr,
  );
  const weightHuman = 1 - weightRlvr;

  return {
    rlvrScoreA: verifiedA,
    rlvrScoreB: verifiedB,
    hybridScoreA: roundScore(weightRlvr * verifiedA + weightHuman * humanA),
    hybridScoreB: roundScore(weightRlvr * verifiedB + weightHuman * humanB),
  };
}

export function createLocalRlhfStore(dataDir) {
  if (typeof dataDir !== 'string' || dataDir.trim().length === 0) {
    throw new TypeError('dataDir must be a non-empty string');
  }

  const resolvedDir = path.resolve(dataDir);
  const settingsPath = path.join(resolvedDir, 'rlhf-settings.json');
  const preferencesPath = path.join(resolvedDir, 'preferences.jsonl');

  function ensureDir() {
    fs.mkdirSync(resolvedDir, { recursive: true });
  }

  function loadSettings() {
    if (!fs.existsSync(settingsPath)) {
      return normalizeLocalRlhfSettings({});
    }
    try {
      const raw = JSON.parse(fs.readFileSync(settingsPath, 'utf8'));
      return normalizeLocalRlhfSettings(raw);
    } catch {
      return normalizeLocalRlhfSettings({});
    }
  }

  function saveSettings(settings) {
    ensureDir();
    const normalized = normalizeLocalRlhfSettings(settings);
    fs.writeFileSync(
      settingsPath,
      `${JSON.stringify(normalized, null, 2)}\n`,
      'utf8',
    );
    return normalized;
  }

  function readPreferences() {
    if (!fs.existsSync(preferencesPath)) {
      return [];
    }
    const content = fs.readFileSync(preferencesPath, 'utf8');
    if (!content.trim()) {
      return [];
    }
    const entries = [];
    for (const line of content.split('\n')) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        entries.push(JSON.parse(trimmed));
      } catch {
        // Skip malformed trailing line
      }
    }
    return entries;
  }

  function countPairs() {
    if (!fs.existsSync(preferencesPath)) {
      return 0;
    }
    const content = fs.readFileSync(preferencesPath, 'utf8');
    if (!content.trim()) {
      return 0;
    }
    let count = 0;
    for (const line of content.split('\n')) {
      if (line.trim().length > 0) {
        count += 1;
      }
    }
    return count;
  }

  function getStatus() {
    const settings = loadSettings();
    const pairCount = countPairs();
    return {
      enabled: settings.enabled,
      autoTest: settings.autoTest,
      alphaRlvr: settings.alphaRlvr,
      minPairsToTrain: settings.minPairsToTrain,
      pairCount,
      rewardModelReady: settings.enabled && pairCount >= settings.minPairsToTrain,
      activeAdapter: settings.activeAdapter,
      deltaKldWhenOff: 0.0,
    };
  }

  function updateSettings(patch) {
    const current = loadSettings();
    const merged =
      patch && typeof patch === 'object' ? { ...current, ...patch } : current;
    return saveSettings(merged);
  }

  function recordVote(entry) {
    const settings = loadSettings();
    if (settings.enabled !== true) {
      return { ok: false, reason: 'disabled' };
    }

    if (!entry || typeof entry !== 'object' || !VALID_VOTES.has(entry.vote)) {
      return { ok: false, reason: 'invalid_vote' };
    }

    const rawRlvrA =
      typeof entry.rlvrScoreA === 'number' ? entry.rlvrScoreA : entry.rlvrA;
    const rawRlvrB =
      typeof entry.rlvrScoreB === 'number' ? entry.rlvrScoreB : entry.rlvrB;

    const scores = computeHybridScores(
      entry.vote,
      settings.alphaRlvr,
      rawRlvrA,
      rawRlvrB,
    );

    const record = {
      id: randomUUID(),
      timestamp: new Date().toISOString(),
      prompt: typeof entry.prompt === 'string' ? entry.prompt : '',
      responseA: typeof entry.responseA === 'string' ? entry.responseA : '',
      responseB: typeof entry.responseB === 'string' ? entry.responseB : '',
      vote: entry.vote,
      alphaRlvr: settings.alphaRlvr,
      rlvrScoreA: scores.rlvrScoreA,
      rlvrScoreB: scores.rlvrScoreB,
      hybridScoreA: scores.hybridScoreA,
      hybridScoreB: scores.hybridScoreB,
    };

    if (entry.metadata && typeof entry.metadata === 'object') {
      record.metadata = entry.metadata;
    }

    ensureDir();
    fs.appendFileSync(preferencesPath, `${JSON.stringify(record)}\n`, 'utf8');

    return {
      ok: true,
      entry: record,
      pairCount: countPairs(),
    };
  }

  function rollbackAdapter() {
    const current = loadSettings();
    const previousAdapter = current.activeAdapter;
    saveSettings({ ...current, activeAdapter: null });
    return {
      ok: true,
      previousAdapter,
      activeAdapter: null,
      deltaKld: 0.0,
    };
  }

  return {
    dataDir: resolvedDir,
    settingsPath,
    preferencesPath,
    getSettings: loadSettings,
    getStatus,
    updateSettings,
    recordVote,
    rollbackAdapter,
    readPreferences,
  };
}

function runCommandVerifier(bin, args, timeoutMs) {
  return new Promise((resolve) => {
    execFile(
      bin,
      args,
      { timeout: timeoutMs, windowsHide: true },
      (error, stdout, stderr) => {
        const exitCode = error ? (typeof error.code === 'number' ? error.code : 1) : 0;
        resolve({
          ok: true,
          passed: exitCode === 0,
          exitCode,
          rlvrScore: exitCode === 0 ? 1.0 : 0.0,
          stdout: String(stdout ?? ''),
          stderr: String(stderr ?? ''),
        });
      },
    );
  });
}

function readJsonBody(req) {
  if (req && req.body !== undefined) {
    return Promise.resolve(req.body);
  }
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on('data', (chunk) => {
      chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk)));
    });
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8').trim();
      if (!raw) {
        resolve({});
        return;
      }
      try {
        resolve(JSON.parse(raw));
      } catch (err) {
        reject(err);
      }
    });
    req.on('error', reject);
  });
}

function sendJson(res, statusCode, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(statusCode, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': Buffer.byteLength(body),
  });
  res.end(body);
}

export function createLocalRlhfHandler(opts = {}) {
  const store = opts.store ?? createLocalRlhfStore(opts.dataDir);
  const verifierTimeoutMs =
    typeof opts.verifierTimeoutMs === 'number' && opts.verifierTimeoutMs > 0
      ? opts.verifierTimeoutMs
      : 10_000;

  return async function localRlhfHandler(req, res) {
    const urlPath = new URL(req.url || '/', 'http://localhost').pathname;
    if (!urlPath.startsWith(ROUTE_PREFIX)) {
      return false;
    }

    const method = (req.method || 'GET').toUpperCase();

    if (method === 'GET' && urlPath === '/api/local-rlhf/status') {
      sendJson(res, 200, store.getStatus());
      return true;
    }

    let body = {};
    if (method === 'POST') {
      try {
        body = await readJsonBody(req);
      } catch {
        sendJson(res, 400, { ok: false, reason: 'invalid_json' });
        return true;
      }
    }

    if (method === 'POST' && urlPath === '/api/local-rlhf/settings') {
      const settings = store.updateSettings(body);
      sendJson(res, 200, { ok: true, settings, status: store.getStatus() });
      return true;
    }

    if (method === 'POST' && urlPath === '/api/local-rlhf/vote') {
      const result = store.recordVote(body);
      if (!result.ok) {
        const statusCode = result.reason === 'disabled' ? 409 : 400;
        sendJson(res, statusCode, result);
        return true;
      }
      sendJson(res, 200, result);
      return true;
    }

    if (method === 'POST' && urlPath === '/api/local-rlhf/verify') {
      const status = store.getStatus();
      if (status.enabled !== true) {
        sendJson(res, 409, { ok: false, reason: 'disabled' });
        return true;
      }
      if (status.autoTest !== true) {
        sendJson(res, 409, { ok: false, reason: 'auto_test_disabled' });
        return true;
      }

      if (typeof opts.runVerifier === 'function') {
        const result = await opts.runVerifier(body, status);
        sendJson(res, 200, { ok: true, ...result });
        return true;
      }

      if (typeof opts.verifierBin === 'string' && opts.verifierBin.length > 0) {
        const args = Array.isArray(body.args)
          ? body.args.map((a) => String(a))
          : [];
        const result = await runCommandVerifier(
          opts.verifierBin,
          args,
          verifierTimeoutMs,
        );
        sendJson(res, 200, result);
        return true;
      }

      const passed =
        typeof body.passed === 'boolean' ? body.passed : true;
      const rlvrScore =
        typeof body.rlvrScore === 'number'
          ? clampUnit(body.rlvrScore, passed ? 1.0 : 0.0)
          : passed
            ? 1.0
            : 0.0;
      sendJson(res, 200, {
        ok: true,
        passed,
        rlvrScore,
      });
      return true;
    }

    if (method === 'POST' && urlPath === '/api/local-rlhf/train') {
      const status = store.getStatus();
      if (status.enabled !== true) {
        sendJson(res, 409, { ok: false, reason: 'disabled' });
        return true;
      }

      if (status.pairCount < status.minPairsToTrain && body.force !== true) {
        sendJson(res, 409, {
          ok: false,
          reason: 'insufficient_pairs',
          pairCount: status.pairCount,
          minPairsToTrain: status.minPairsToTrain,
        });
        return true;
      }

      if (typeof opts.runTrainer === 'function') {
        const result = await opts.runTrainer(body, status, store);
        sendJson(res, 200, { ok: true, ...result, status: store.getStatus() });
        return true;
      }

      const adapterId =
        typeof body.adapterId === 'string' && body.adapterId.trim().length > 0
          ? body.adapterId.trim()
          : `local-rlhf-${Date.now()}-${randomBytes(4).toString('hex')}`;
      store.updateSettings({ activeAdapter: adapterId });
      sendJson(res, 200, {
        ok: true,
        adapterId,
        pairCount: status.pairCount,
        alphaRlvr: status.alphaRlvr,
        status: store.getStatus(),
      });
      return true;
    }

    if (method === 'POST' && urlPath === '/api/local-rlhf/rollback') {
      const result = store.rollbackAdapter();
      sendJson(res, 200, { ...result, status: store.getStatus() });
      return true;
    }

    sendJson(res, 404, { ok: false, reason: 'not_found' });
    return true;
  };
}
