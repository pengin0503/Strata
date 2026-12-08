/**
 * Loopback-only `/api/rx7800xt/*` router (Zone A).
 *
 * Core routes:
 *   - GET  /api/rx7800xt/health
 *   - GET  /api/rx7800xt/boot-check
 *   - GET  /api/rx7800xt/profiles
 *   - POST /api/rx7800xt/profiles
 * Lazy zero-VRAM feature endpoints:
 *   - GET  /api/rx7800xt/docs/status
 *   - POST /api/rx7800xt/docs/search
 *   - POST /api/rx7800xt/docs/read
 * Extended lazy-loaded routes (dynamic `import()` or DI loaders):
 *   - GET  /api/rx7800xt/telemetry      -> hwinfo-vsb.mjs
 *   - POST /api/rx7800xt/security/check -> security/sandbox.mjs
 *   - POST /api/rx7800xt/vision/route   -> vision-router.mjs
 *   - GET  /api/rx7800xt/voice/status   -> voice-engine.mjs
 *   - POST /api/rx7800xt/backup/plan    -> backup-power.mjs
 *   - POST /api/rx7800xt/tune/start     -> 15-min tuner control
 *   - POST /api/rx7800xt/tune/stop      -> 15-min tuner stop
 */
import { createRamGuard } from './ram-guard.mjs';
import { createDocsPackEngine } from './docs-pack.mjs';

const LOOPBACK_ADDRS = new Set(['127.0.0.1', '::1', '::ffff:127.0.0.1', 'localhost']);
const DEFAULT_JPY_PER_KWH = 31;

function isLoopbackReq(req) {
  const addr = req?.socket?.remoteAddress ?? req?.remoteAddress ?? '127.0.0.1';
  return LOOPBACK_ADDRS.has(String(addr));
}

function sendJson(res, status, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
  res.end(body);
}

async function readJsonBody(req) {
  if (req?.body && typeof req.body === 'object') return req.body;
  const chunks = [];
  for await (const chunk of req) chunks.push(typeof chunk === 'string' ? Buffer.from(chunk) : chunk);
  const raw = Buffer.concat(chunks).toString('utf8').trim();
  return raw ? JSON.parse(raw) : {};
}

function parseOptionalNumber(value, fallback = null) {
  if (value === null || value === undefined || value === '') return fallback;
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function createLazyModule(name, loaderFn) {
  let cachedPromise = null;
  return async function load() {
    if (!cachedPromise) {
      cachedPromise = Promise.resolve()
        .then(() => loaderFn())
        .catch(err => {
          cachedPromise = null;
          const wrapped = new Error(err instanceof Error ? err.message : String(err));
          wrapped.code = 'MODULE_UNAVAILABLE';
          wrapped.moduleName = name;
          throw wrapped;
        });
    }
    return cachedPromise;
  };
}

export function createRx7800xtRouter({
  env = process.env,
  ramGuard = createRamGuard(),
  docsEngine = createDocsPackEngine({ env }),
  healthProvider = null,
  profilesStore = null,
  telemetryProvider = null,
  tunerController = null,
  workspaceRoot = process.cwd(),
  telemetryLoader = () => import('./hwinfo-vsb.mjs'),
  securityLoader = () => import('./security/sandbox.mjs'),
  visionLoader = () => import('./vision-router.mjs'),
  voiceLoader = () => import('./voice-engine.mjs'),
  backupLoader = () => import('./backup-power.mjs'),
} = {}) {
  const memProfiles = profilesStore ?? {
    activeId: 'balanced_40_40_20',
    mtpEnabled: true,
    profiles: [
      { id: 'balanced_40_40_20', name: 'バランス（40% JA / 40% Code / 20% 長文）', active: true },
      { id: 'vram_fast_256k', name: '256K VRAM高速（Block-GTQ 3.5b）', active: false },
      { id: 'max_ctx_1m', name: '1M 超長文（0-SSD）', active: false },
    ],
  };

  const loadTelemetry = createLazyModule('hwinfo-vsb', telemetryLoader);
  const loadSecurity = createLazyModule('security/sandbox', securityLoader);
  const loadVision = createLazyModule('vision-router', visionLoader);
  const loadVoice = createLazyModule('voice-engine', voiceLoader);
  const loadBackup = createLazyModule('backup-power', backupLoader);

  let voiceInstance = null;
  let tunerState = { running: false, minutes: 15, startedAt: null, stopRequested: false };

  async function readBodyOr400(req, res) {
    try {
      return { ok: true, body: await readJsonBody(req) };
    } catch {
      sendJson(res, 400, { error: 'invalid_json' });
      return { ok: false, body: null };
    }
  }

  return async function handleRx7800xtRoute(req, res) {
    if (!isLoopbackReq(req)) {
      return sendJson(res, 403, { error: 'loopback_only' });
    }
    const url = new URL(req.url || '/', 'http://127.0.0.1');
    const path = url.pathname;
    const method = String(req.method || 'GET').toUpperCase();

    if (method === 'GET' && path === '/api/rx7800xt/health') {
      const ram = ramGuard.status();
      const base = healthProvider ? await healthProvider() : {};
      return sendJson(res, 200, {
        level: base.level ?? (ram.state === 'hard_refusal' ? 'RED' : ram.state === 'soft_pressure' ? 'YELLOW' : 'GREEN'),
        vramUsedGib: base.vramUsedGib ?? 0,
        vramBudgetGib: base.vramBudgetGib ?? 14.5,
        zeroSsdOk: base.zeroSsdOk ?? true,
        sdmaInflight: base.sdmaInflight ?? 0,
        tMemC: base.tMemC ?? null,
        jpyPer1MOut: base.jpyPer1MOut ?? null,
        ramUsedGib: ram.usedGiB,
        ramState: ram.state,
        updatedAt: new Date().toISOString(),
      });
    }

    if (method === 'GET' && path === '/api/rx7800xt/boot-check') {
      const items = [
        { id: 'gpu_max_hw_queues', label: 'GPU_MAX_HW_QUEUES unset', ok: !env.GPU_MAX_HW_QUEUES, detail: env.GPU_MAX_HW_QUEUES || 'UNSET' },
        { id: 'strata_hc_q8', label: 'STRATA_HC_Q8=0 (#8345)', ok: env.STRATA_HC_Q8 === '0', detail: env.STRATA_HC_Q8 ?? '<unset>' },
        { id: 'strata_hip_graph', label: 'STRATA_HIP_GRAPH=0', ok: env.STRATA_HIP_GRAPH === '0', detail: env.STRATA_HIP_GRAPH ?? '<unset>' },
      ];
      return sendJson(res, 200, { ok: items.every(i => i.ok), items });
    }

    if (method === 'GET' && path === '/api/rx7800xt/profiles') {
      return sendJson(res, 200, memProfiles);
    }

    if (method === 'POST' && path === '/api/rx7800xt/profiles') {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const body = parsed.body;
      if (body.action === 'rollback') {
        memProfiles.activeId = 'balanced_40_40_20';
        for (const p of memProfiles.profiles) p.active = p.id === memProfiles.activeId;
        return sendJson(res, 200, { ok: true, rolledBackTo: memProfiles.activeId });
      }
      if (body.activeId) {
        const found = memProfiles.profiles.find(p => p.id === body.activeId);
        if (!found) return sendJson(res, 404, { error: 'profile_not_found' });
        memProfiles.activeId = found.id;
        for (const p of memProfiles.profiles) p.active = p.id === found.id;
      }
      return sendJson(res, 200, { ok: true, activeId: memProfiles.activeId });
    }

    if (method === 'GET' && path === '/api/rx7800xt/docs/status') {
      return sendJson(res, 200, await docsEngine.status());
    }

    if (method === 'POST' && path === '/api/rx7800xt/docs/search') {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      return sendJson(res, 200, await docsEngine.search(parsed.body));
    }

    if (method === 'POST' && path === '/api/rx7800xt/docs/read') {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      return sendJson(res, 200, await docsEngine.read(parsed.body));
    }

    if (method === 'GET' && path === '/api/rx7800xt/telemetry') {
      let mod;
      try {
        mod = await loadTelemetry();
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'hwinfo-vsb', detail: err.message });
      }
      const sample = telemetryProvider ? (await telemetryProvider()) ?? {} : {};
      const q = url.searchParams;
      const tMemC = parseOptionalNumber(q.get('tMemC') ?? q.get('t_mem_c'), sample.tMemC ?? null);
      const consecutiveAmberSessions = parseOptionalNumber(q.get('consecutiveAmberSessions'), sample.consecutiveAmberSessions ?? 0);
      const gpuW = parseOptionalNumber(q.get('gpuW'), sample.gpuW ?? 0);
      const cpuW = parseOptionalNumber(q.get('cpuW'), sample.cpuW ?? 0);
      const decodeTokS = parseOptionalNumber(q.get('decodeTokS') ?? q.get('tps'), sample.decodeTokS ?? sample.tps ?? 0);
      const jpyPerKwh = parseOptionalNumber(q.get('jpyPerKwh') ?? q.get('yenPerKwh'), sample.jpyPerKwh ?? DEFAULT_JPY_PER_KWH);

      const tmemLadder = await mod.evaluateTmemLadder(tMemC, consecutiveAmberSessions);
      const power = await mod.computeJpyPer1MOut({ gpuW, cpuW, decodeTokS, jpyPerKwh });

      return sendJson(res, 200, {
        ok: true,
        tMemC,
        tmemLadder,
        power: { gpuW, cpuW, decodeTokS, jpyPerKwh, ...power },
        jpyPer1MOut: power?.jpyPer1MOut ?? null,
        updatedAt: new Date().toISOString(),
      });
    }

    if (method === 'POST' && path === '/api/rx7800xt/security/check') {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const body = parsed.body;
      const targetPath = body.path ?? body.targetPath ?? null;
      const command = body.command ?? body.cmd ?? null;
      if (targetPath === null && command === null) {
        return sendJson(res, 400, { error: 'missing_path_or_command' });
      }
      let mod;
      try {
        mod = await loadSecurity();
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'security/sandbox', detail: err.message });
      }
      const pathAccess = targetPath !== null && typeof mod.evaluatePathAccess === 'function'
        ? await mod.evaluatePathAccess(targetPath, {
            workspaceRoot: body.workspaceRoot ?? workspaceRoot,
            extraDeny: Array.isArray(body.extraDeny) ? body.extraDeny : [],
          })
        : null;
      const commandRisk = command !== null && typeof mod.classifyCommandRisk === 'function'
        ? await mod.classifyCommandRisk(command)
        : null;

      const pathOk = pathAccess ? pathAccess.allowed !== false : true;
      const cmdOk = commandRisk ? commandRisk.risk !== 'RED' : true;

      return sendJson(res, 200, {
        ok: true,
        allowed: pathOk && cmdOk,
        pathAccess,
        commandRisk,
      });
    }

    if (method === 'POST' && path === '/api/rx7800xt/vision/route') {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      let mod;
      try {
        mod = await loadVision();
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'vision-router', detail: err.message });
      }
      const decision = await mod.routeVisionRequest(parsed.body);
      return sendJson(res, 200, { ok: true, ...decision });
    }

    if (method === 'GET' && path === '/api/rx7800xt/voice/status') {
      let mod;
      try {
        mod = await loadVoice();
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'voice-engine', detail: err.message });
      }
      let voiceStatus;
      if (typeof mod.status === 'function') {
        voiceStatus = await mod.status();
      } else if (typeof mod.createVoiceEngine === 'function') {
        if (!voiceInstance) voiceInstance = mod.createVoiceEngine({ ramGuard });
        voiceStatus = await voiceInstance.status();
      } else {
        return sendJson(res, 503, { error: 'module_unavailable', module: 'voice-engine', detail: 'status() export not found' });
      }
      const onnxOptions = mod.VOICE_ONNX_SESSION_OPTIONS ?? voiceStatus?.onnxOptions ?? null;
      return sendJson(res, 200, {
        ok: true,
        ...(voiceStatus && typeof voiceStatus === 'object' ? voiceStatus : { status: voiceStatus }),
        VOICE_ONNX_SESSION_OPTIONS: onnxOptions,
      });
    }

    if (method === 'POST' && path === '/api/rx7800xt/backup/plan') {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      let mod;
      try {
        mod = await loadBackup();
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'backup-power', detail: err.message });
      }
      const entries = Array.isArray(parsed.body?.entries) ? parsed.body.entries : [];
      const opts = parsed.body?.maxBytes !== undefined ? { maxBytes: parsed.body.maxBytes } : {};
      const plan = await mod.planPortableBackup(entries, opts);
      return sendJson(res, 200, plan);
    }

    if (method === 'POST' && path === '/api/rx7800xt/tune/start') {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const minutes = Math.max(5, Math.min(60, parseOptionalNumber(parsed.body?.minutes, 15)));
      if (tunerController && typeof tunerController.start === 'function') {
        const result = await tunerController.start({ minutes, lever: parsed.body?.lever ?? 'runtime_flags' });
        return sendJson(res, 200, { ok: true, ...result });
      }
      tunerState = { running: true, minutes, startedAt: new Date().toISOString(), stopRequested: false };
      return sendJson(res, 200, { ok: true, ...tunerState });
    }

    if (method === 'POST' && path === '/api/rx7800xt/tune/stop') {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      if (tunerController && typeof tunerController.stop === 'function') {
        const result = await tunerController.stop();
        return sendJson(res, 200, { ok: true, ...result });
      }
      tunerState = { ...tunerState, running: false, stopRequested: true };
      return sendJson(res, 200, { ok: true, ...tunerState });
    }

    return sendJson(res, 404, { error: 'not_found', path });
  };
}

const defaultRouter = createRx7800xtRouter();
export async function handleRx7800xtRoute(req, res) {
  return defaultRouter(req, res);
}
