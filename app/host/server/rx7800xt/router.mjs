/**
 * Loopback-only `/api/rx7800xt/*` router (Zone A).
 *
 * Core 3 routes:
 *   - GET  /api/rx7800xt/health
 *   - GET  /api/rx7800xt/boot-check
 *   - GET  /api/rx7800xt/profiles
 *   - POST /api/rx7800xt/profiles
 * Lazy zero-VRAM feature endpoints:
 *   - GET  /api/rx7800xt/docs/status
 *   - POST /api/rx7800xt/docs/search
 *   - POST /api/rx7800xt/docs/read
 */
import { createRamGuard } from './ram-guard.mjs';
import { createDocsPackEngine } from './docs-pack.mjs';

const LOOPBACK_ADDRS = new Set(['127.0.0.1', '::1', '::ffff:127.0.0.1', 'localhost']);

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

export function createRx7800xtRouter({
  env = process.env,
  ramGuard = createRamGuard(),
  docsEngine = createDocsPackEngine({ env }),
  healthProvider = null,
  profilesStore = null,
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
      const body = await readJsonBody(req);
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
      const body = await readJsonBody(req);
      return sendJson(res, 200, await docsEngine.search(body));
    }

    if (method === 'POST' && path === '/api/rx7800xt/docs/read') {
      const body = await readJsonBody(req);
      return sendJson(res, 200, await docsEngine.read(body));
    }

    return sendJson(res, 404, { error: 'not_found', path });
  };
}

const defaultRouter = createRx7800xtRouter();
export async function handleRx7800xtRoute(req, res) {
  return defaultRouter(req, res);
}
