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
 *   - GET  /api/rx7800xt/telemetry         -> hwinfo-vsb.mjs (unified 6-field + camelCase)
 *   - GET  /api/rx7800xt/telemetry/events  -> SSE telemetry stream (?once=1 supported)
 *   - POST /api/rx7800xt/security/check    -> security/sandbox.mjs
 *   - POST /api/rx7800xt/vision/route      -> vision-router.mjs
 *   - GET  /api/rx7800xt/voice/status      -> voice-engine.mjs
 *   - POST /api/rx7800xt/voice/start       -> voice-engine.mjs (acquire + startListening)
 *   - POST /api/rx7800xt/voice/stop        -> voice-engine.mjs (unload)
 *   - POST /api/rx7800xt/voice/barge-in    -> voice-engine.mjs (bargeIn)
 *   - POST /api/rx7800xt/voice/speak       -> voice-engine.mjs (startSpeaking)
 *   - GET  /api/rx7800xt/voice/events      -> SSE voice state stream (?once=1 supported)
 *   - POST /api/rx7800xt/backup/plan       -> backup-power.mjs
 */
import {
  VRAM_CAP_GIB,
  VRAM_CAP_MIB,
  RAM_HARD_CAP_GIB,
  checkMemoryCaps,
  createRamGuard,
} from './ram-guard.mjs';
import { createDocsPackEngine } from './docs-pack.mjs';
import { createSseHub, createSseStream } from './sse-guard.mjs';
import { RX7800XT_GSQ_RCO_PROFILES } from './gsq-rco-parity.mjs';
import { validateRx7800xtEnv } from './env-fingerprint.mjs';

const LOOPBACK_ADDRS = new Set(['127.0.0.1', '::1', '::ffff:127.0.0.1', 'localhost']);
const DEFAULT_JPY_PER_KWH = 31;
const DEFAULT_MAX_BODY_BYTES = 1024 * 1024; // 1 MiB

function isLoopbackReq(req) {
  const addr = req?.socket?.remoteAddress ?? req?.remoteAddress ?? '127.0.0.1';
  return LOOPBACK_ADDRS.has(String(addr));
}

function sendJson(res, status, payload) {
  if (!res || res.writableEnded || res.destroyed) return;
  const body = JSON.stringify(payload);
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
  res.end(body);
}

function assertPlainJsonObject(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    const err = new Error('JSON body must be an object');
    err.code = 'INVALID_JSON_OBJECT';
    throw err;
  }
  return value;
}

async function readJsonBody(req, { maxBytes = DEFAULT_MAX_BODY_BYTES } = {}) {
  if (req?.body !== undefined) {
    if (typeof req.body === 'string') {
      if (Buffer.byteLength(req.body, 'utf8') > maxBytes) {
        const err = new Error('Payload too large');
        err.code = 'PAYLOAD_TOO_LARGE';
        throw err;
      }
      const trimmed = req.body.trim();
      return trimmed ? assertPlainJsonObject(JSON.parse(trimmed)) : {};
    }
    return assertPlainJsonObject(req.body);
  }
  if (typeof req?.[Symbol.asyncIterator] !== 'function') {
    return {};
  }
  const chunks = [];
  let totalBytes = 0;
  for await (const chunk of req) {
    const buf = typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : Buffer.from(chunk);
    totalBytes += buf.length;
    if (totalBytes > maxBytes) {
      const err = new Error('Payload too large');
      err.code = 'PAYLOAD_TOO_LARGE';
      throw err;
    }
    chunks.push(buf);
  }
  const raw = Buffer.concat(chunks).toString('utf8').trim();
  return raw ? assertPlainJsonObject(JSON.parse(raw)) : {};
}

function trackEarlyDisconnect(req, res) {
  let disconnected = false;
  const mark = () => { disconnected = true; };
  req?.once?.("close", mark);
  req?.once?.("aborted", mark);
  res?.once?.("close", mark);
  return {
    get disconnected() {
      return disconnected || Boolean(req?.aborted || res?.writableEnded || res?.destroyed || res?.closed);
    },
    cleanup() {
      req?.off?.("close", mark);
      req?.removeListener?.("close", mark);
      req?.off?.("aborted", mark);
      req?.removeListener?.("aborted", mark);
      res?.off?.("close", mark);
      res?.removeListener?.("close", mark);
    },
  };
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
  adlxDxgiProvider = null,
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
    mtpRefreshDate: '2026-12-07',
    profiles: [
      { id: 'balanced_40_40_20', name: 'バランス（40% JA / 40% Code / 20% 長文）', active: true },
      { id: 'vram_fast_256k', name: '256K VRAM高速（Block-GTQ 3.5b）', active: false },
      { id: 'max_ctx_1m', name: '1M 超長文（0-SSD）', active: false },
      ...RX7800XT_GSQ_RCO_PROFILES.map(p => ({ ...p })),
    ],
  };

  const loadTelemetry = createLazyModule('hwinfo-vsb', telemetryLoader);
  const loadSecurity = createLazyModule('security/sandbox', securityLoader);
  const loadVision = createLazyModule('vision-router', visionLoader);
  const loadVoice = createLazyModule('voice-engine', voiceLoader);
  const loadBackup = createLazyModule('backup-power', backupLoader);

  let voiceInstance = null;
  const voiceEventLog = [];
  const voiceSseHub = createSseHub();
  let tunerState = { running: false, minutes: 15, startedAt: null, stopRequested: false };

  function broadcastVoiceEvent(eventName, data) {
    const entry = { event: eventName, data, timestamp: new Date().toISOString() };
    voiceEventLog.push(entry);
    if (voiceEventLog.length > 50) voiceEventLog.shift();
    voiceSseHub.broadcast(eventName, entry);
  }

  async function ensureVoiceEngine() {
    const mod = await loadVoice();
    if (!voiceInstance && typeof mod.createVoiceEngine === 'function') {
      voiceInstance = mod.createVoiceEngine({
        ramGuard,
        onStateChange: (ev) => broadcastVoiceEvent('state', ev),
      });
    }
    return { mod, engine: voiceInstance };
  }

  async function readBodyOr400(req, res) {
    try {
      return { ok: true, body: await readJsonBody(req) };
    } catch (err) {
      if (err?.code === 'PAYLOAD_TOO_LARGE') {
        sendJson(res, 413, { error: 'payload_too_large' });
      } else {
        sendJson(res, 400, { error: 'invalid_json' });
      }
      return { ok: false, body: null };
    }
  }

  return async function handleRx7800xtRoute(req, res) {
    if (!isLoopbackReq(req)) {
      return sendJson(res, 403, { error: 'loopback_only' });
    }
    let url;
    try {
      url = new URL(req.url || '/', 'http://127.0.0.1');
    } catch {
      return sendJson(res, 400, { error: 'invalid_url' });
    }
    const path = url.pathname;
    const method = String(req.method || 'GET').toUpperCase();

    if (method === 'GET' && path === '/api/rx7800xt/health') {
      const ram = ramGuard.status();
      const base = healthProvider ? (await healthProvider()) ?? {} : {};
      const vramUsedGib = parseOptionalNumber(base.vramUsedGib, 0);
      const requestedBudget = parseOptionalNumber(base.vramBudgetGib, VRAM_CAP_GIB);
      const vramBudgetGib = Math.min(VRAM_CAP_GIB, Math.max(0, requestedBudget));
      const caps = checkMemoryCaps({
        ramUsedGiB: ram.usedGiB,
        vramUsedGib,
        vramBudgetGib,
      });
      const derivedLevel = (caps.vramCapExceeded || caps.ramCapExceeded || ram.state === 'hard_refusal')
        ? 'RED'
        : (base.level ?? (ram.state === 'soft_pressure' ? 'YELLOW' : 'GREEN'));
      return sendJson(res, 200, {
        level: derivedLevel,
        vramUsedGib,
        vramBudgetGib,
        vramCapExceeded: caps.vramCapExceeded,
        zeroSsdOk: base.zeroSsdOk ?? true,
        sdmaInflight: base.sdmaInflight ?? 0,
        tMemC: base.tMemC ?? null,
        jpyPer1MOut: base.jpyPer1MOut ?? null,
        ramUsedGib: ram.usedGiB,
        ramCapGib: RAM_HARD_CAP_GIB,
        ramCapExceeded: caps.ramCapExceeded,
        ramState: ram.state,
        updatedAt: new Date().toISOString(),
      });
    }

    if (method === 'GET' && path === '/api/rx7800xt/boot-check') {
      const gwTimeoutRaw = env.STRATA_GATEWAY_HEADERS_TIMEOUT_MS;
      const gwTimeoutNum = gwTimeoutRaw !== undefined && gwTimeoutRaw !== '' ? Number(gwTimeoutRaw) : null;
      const gwTimeoutOk = gwTimeoutNum === null || gwTimeoutNum === 0 || (Number.isFinite(gwTimeoutNum) && gwTimeoutNum >= 60_000);
      const envValidation = validateRx7800xtEnv(env);
      const items = [
        { id: 'gpu_max_hw_queues', label: 'GPU_MAX_HW_QUEUES unset', ok: !env.GPU_MAX_HW_QUEUES, detail: env.GPU_MAX_HW_QUEUES || 'UNSET' },
        { id: 'strata_rdna23_spec', label: 'STRATA_RDNA23_SPEC unset', ok: !env.STRATA_RDNA23_SPEC, detail: env.STRATA_RDNA23_SPEC || 'UNSET' },
        ...envValidation.checks,
        { id: 'strata_hc_q8', label: 'STRATA_HC_Q8=0 (#8345)', ok: env.STRATA_HC_Q8 === '0', detail: env.STRATA_HC_Q8 ?? '<unset>' },
        { id: 'strata_hip_graph', label: 'STRATA_HIP_GRAPH=0', ok: env.STRATA_HIP_GRAPH === '0', detail: env.STRATA_HIP_GRAPH ?? '<unset>' },
        { id: 'strata_hip_vmm', label: 'STRATA_HIP_VMM!=1 (#8720)', ok: env.STRATA_HIP_VMM !== '1', detail: env.STRATA_HIP_VMM ?? '<default-off>' },
        { id: 'strata_no_qwen4_memory_guard', label: 'STRATA_NO_QWEN4_MEMORY_GUARD!=0 (#8676)', ok: env.STRATA_NO_QWEN4_MEMORY_GUARD !== '0', detail: env.STRATA_NO_QWEN4_MEMORY_GUARD ?? '<unset>' },
        { id: 'strata_gateway_headers_timeout_ms', label: 'STRATA_GATEWAY_HEADERS_TIMEOUT_MS >= 60s or 0 (#8711)', ok: gwTimeoutOk, detail: gwTimeoutRaw ?? '900000 (default)' },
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
      if (body.activeId !== undefined) {
        if (typeof body.activeId !== 'string' || !body.activeId.trim()) {
          return sendJson(res, 400, { error: 'invalid_profile_id' });
        }
        const found = memProfiles.profiles.find(p => p.id === body.activeId);
        if (!found) return sendJson(res, 404, { error: 'profile_not_found' });
        if (Number.isFinite(Number(found.vramBudgetGib)) && Number(found.vramBudgetGib) > VRAM_CAP_GIB) {
          return sendJson(res, 400, { error: 'vram_cap_exceeded', vramCapGib: VRAM_CAP_GIB });
        }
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
      let source = 'unavailable';
      let sample = {};
      if (typeof adlxDxgiProvider === 'function') {
        try {
          const adlx = await adlxDxgiProvider();
          if (adlx && typeof adlx === 'object') {
            sample = adlx;
            source = 'adlx+dxgi';
          }
        } catch {
          // Fall back to telemetryProvider (HWiNFO64)
        }
      }
      if (source === 'unavailable' && typeof telemetryProvider === 'function') {
        try {
          const hw = await telemetryProvider();
          if (hw && typeof hw === 'object') {
            sample = hw;
            source = 'hwinfo64';
          }
        } catch {
          source = 'unavailable';
        }
      }

      const q = url.searchParams;
      const tMemC = parseOptionalNumber(q.get('tMemC') ?? q.get('t_mem_c'), sample.tMemC ?? sample.t_mem_c ?? null);
      const consecutiveAmberSessions = parseOptionalNumber(q.get('consecutiveAmberSessions'), sample.consecutiveAmberSessions ?? 0);
      const gpuW = parseOptionalNumber(q.get('gpuW') ?? q.get('tbp_watts'), sample.gpuW ?? sample.tbp_watts ?? 0);
      const cpuW = parseOptionalNumber(q.get('cpuW'), sample.cpuW ?? 0);
      const decodeTokS = parseOptionalNumber(q.get('decodeTokS') ?? q.get('tps'), sample.decodeTokS ?? sample.tps ?? 0);
      const jpyPerKwh = parseOptionalNumber(q.get('jpyPerKwh') ?? q.get('yenPerKwh'), sample.jpyPerKwh ?? DEFAULT_JPY_PER_KWH);

      const tmemLadder = await mod.evaluateTmemLadder(tMemC, consecutiveAmberSessions);
      const power = await mod.computeJpyPer1MOut({ gpuW, cpuW, decodeTokS, jpyPerKwh });
      const unified = typeof mod.normalizeTelemetrySnapshot === 'function'
        ? mod.normalizeTelemetrySnapshot(
            {
              ...sample,
              tbp_watts: sample.tbp_watts ?? (gpuW > 0 ? gpuW : sample.gpuW ?? null),
              t_mem_c: tMemC,
              ladder_state: tmemLadder?.level ?? 'UNKNOWN',
            },
            { source, sessionJpy: sample.session_jpy ?? sample.sessionJpy ?? 0 },
          )
        : {
            source,
            tbp_watts: gpuW,
            t_mem_c: tMemC,
            vram_global_used_mib: sample.vram_global_used_mib ?? null,
            dxgi_budget_mib: sample.dxgi_budget_mib ?? VRAM_CAP_MIB,
            ladder_state: tmemLadder?.level ?? 'UNKNOWN',
            session_jpy: sample.session_jpy ?? 0,
          };

      const clampedBudgetMib = Math.min(VRAM_CAP_MIB, parseOptionalNumber(unified.dxgi_budget_mib, VRAM_CAP_MIB));
      const vramCapExceeded = unified.vram_global_used_mib !== null &&
        unified.vram_global_used_mib !== undefined &&
        Number(unified.vram_global_used_mib) > VRAM_CAP_MIB;

      return sendJson(res, 200, {
        ok: true,
        source: unified.source,
        tbp_watts: unified.tbp_watts,
        t_mem_c: unified.t_mem_c,
        t_junction_c: unified.t_junction_c ?? null,
        t_edge_c: unified.t_edge_c ?? null,
        gpu_temp_c: unified.gpu_temp_c ?? null,
        vram_global_used_mib: unified.vram_global_used_mib,
        dxgi_budget_mib: clampedBudgetMib,
        vramCapExceeded,
        ladder_state: unified.ladder_state,
        session_jpy: unified.session_jpy,
        tMemC,
        tmemLadder,
        power: { gpuW, cpuW, decodeTokS, jpyPerKwh, ...power },
        jpyPer1MOut: power?.jpyPer1MOut ?? null,
        updatedAt: new Date().toISOString(),
      });
    }

    if (method === 'GET' && path === '/api/rx7800xt/telemetry/events') {
      const early = trackEarlyDisconnect(req, res);
      let mod;
      try {
        mod = await loadTelemetry();
      } catch (err) {
        early.cleanup();
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'hwinfo-vsb', detail: err.message });
      }
      if (early.disconnected) {
        early.cleanup();
        return;
      }
      const sampleTelemetry = async () => {
        let source = 'unavailable';
        let sample = {};
        if (typeof adlxDxgiProvider === 'function') {
          try {
            const adlx = await adlxDxgiProvider();
            if (adlx && typeof adlx === 'object') { sample = adlx; source = 'adlx+dxgi'; }
          } catch {}
        }
        if (source === 'unavailable' && typeof telemetryProvider === 'function') {
          try {
            const hw = await telemetryProvider();
            if (hw && typeof hw === 'object') { sample = hw; source = 'hwinfo64'; }
          } catch {}
        }
        const tMemC = sample.tMemC ?? sample.t_mem_c ?? null;
        const tmemLadder = await mod.evaluateTmemLadder(tMemC, sample.consecutiveAmberSessions ?? 0);
        return typeof mod.normalizeTelemetrySnapshot === 'function'
          ? mod.normalizeTelemetrySnapshot({ ...sample, t_mem_c: tMemC, ladder_state: tmemLadder?.level ?? 'UNKNOWN' }, { source, sessionJpy: sample.session_jpy ?? sample.sessionJpy ?? 0 })
          : { source, tbp_watts: sample.tbp_watts ?? null, t_mem_c: tMemC, vram_global_used_mib: sample.vram_global_used_mib ?? null, dxgi_budget_mib: Math.min(VRAM_CAP_MIB, parseOptionalNumber(sample.dxgi_budget_mib, VRAM_CAP_MIB)), ladder_state: tmemLadder?.level ?? 'UNKNOWN', session_jpy: sample.session_jpy ?? 0 };
      };
      const stream = createSseStream(req, res);
      early.cleanup();
      if (stream.closed) return;
      if (url.searchParams.get('once') === '1') {
        const snap = await sampleTelemetry();
        if (!stream.closed) stream.end('telemetry', snap);
        return;
      }
      const initialSnap = await sampleTelemetry();
      if (stream.closed || stream.signal.aborted) return;
      stream.send('telemetry', initialSnap);
      if (stream.closed || stream.signal.aborted) return;

      const intervalMs = Math.max(50, Math.min(60_000, parseOptionalNumber(url.searchParams.get('intervalMs'), 1000)));
      let inFlight = false;
      const timer = setInterval(async () => {
        if (stream.closed || stream.signal.aborted) { clearInterval(timer); return; }
        if (inFlight) return;
        inFlight = true;
        try {
          const snap = await sampleTelemetry();
          if (!stream.closed) stream.send('telemetry', snap);
        } catch {
          stream.close('telemetry_error');
        } finally {
          inFlight = false;
        }
      }, intervalMs);
      timer.unref?.();
      stream.signal.addEventListener('abort', () => clearInterval(timer), { once: true });
      return;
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
      let engine;
      try {
        ({ mod, engine } = await ensureVoiceEngine());
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'voice-engine', detail: err.message });
      }
      let voiceStatus;
      if (typeof mod.status === 'function') {
        voiceStatus = await mod.status();
      } else if (engine && typeof engine.status === 'function') {
        voiceStatus = await engine.status();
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

    if (method === 'POST' && path === '/api/rx7800xt/voice/start') {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      let engine;
      try {
        ({ engine } = await ensureVoiceEngine());
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'voice-engine', detail: err.message });
      }
      if (!engine) return sendJson(res, 503, { error: 'module_unavailable', module: 'voice-engine' });
      const acq = engine.acquire(parsed.body ?? {});
      if (!acq.ok) {
        return sendJson(res, 409, { ok: false, error: 'ram_guard_denied', ...acq });
      }
      const listen = parsed.body?.listen === false ? { ok: true, state: engine.status().state } : engine.startListening();
      return sendJson(res, 200, { ok: true, acquired: acq, ...listen, status: engine.status() });
    }

    if (method === 'POST' && path === '/api/rx7800xt/voice/stop') {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      let engine;
      try {
        ({ engine } = await ensureVoiceEngine());
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'voice-engine', detail: err.message });
      }
      if (!engine) return sendJson(res, 503, { error: 'module_unavailable', module: 'voice-engine' });
      const resUnload = engine.unload(parsed.body?.reason ?? 'manual');
      return sendJson(res, 200, { ...resUnload, status: engine.status() });
    }

    if (method === 'POST' && path === '/api/rx7800xt/voice/barge-in') {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      let engine;
      try {
        ({ engine } = await ensureVoiceEngine());
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'voice-engine', detail: err.message });
      }
      if (!engine) return sendJson(res, 503, { error: 'module_unavailable', module: 'voice-engine' });
      const barge = engine.bargeIn();
      return sendJson(res, barge.ok ? 200 : 409, { ...barge, status: engine.status() });
    }

    if (method === 'POST' && path === '/api/rx7800xt/voice/speak') {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      let engine;
      try {
        ({ engine } = await ensureVoiceEngine());
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'voice-engine', detail: err.message });
      }
      if (!engine) return sendJson(res, 503, { error: 'module_unavailable', module: 'voice-engine' });
      if (engine.status().state === 'unloaded') {
        const acq = engine.acquire({});
        if (!acq.ok) return sendJson(res, 409, { ok: false, error: 'ram_guard_denied', ...acq });
      }
      const sp = engine.startSpeaking(parsed.body?.text ?? '', parsed.body?.chunkOptions);
      if (!sp.ok) return sendJson(res, 400, { ok: false, reason: sp.reason, state: sp.state });
      broadcastVoiceEvent('speak', { utteranceId: sp.utteranceId, chunks: sp.chunks });
      return sendJson(res, 200, {
        ok: true,
        state: sp.state,
        utteranceId: sp.utteranceId,
        chunks: sp.chunks,
        timestamp: sp.timestamp,
      });
    }

    if (method === 'GET' && path === '/api/rx7800xt/voice/events') {
      const early = trackEarlyDisconnect(req, res);
      let engine;
      try {
        ({ engine } = await ensureVoiceEngine());
      } catch (err) {
        early.cleanup();
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'voice-engine', detail: err.message });
      }
      if (early.disconnected) {
        early.cleanup();
        return;
      }
      early.cleanup();
      const snapshot = engine ? engine.status() : { state: 'unloaded' };
      const payload = { status: snapshot, recentEvents: voiceEventLog.slice(-10) };
      if (url.searchParams.get('once') === '1') {
        const stream = createSseStream(req, res);
        stream.end('snapshot', payload);
        return;
      }
      const stream = voiceSseHub.subscribe(req, res);
      if (!stream) {
        return sendJson(res, 503, { error: 'sse_client_limit_reached' });
      }
      stream.send('snapshot', payload);
      return;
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
