import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import {
  computeSessionJpyDelta,
  normalizeTelemetrySnapshot,
  readTelemetryWithFallback,
} from '../app/host/server/rx7800xt/hwinfo-vsb.mjs';
import { createRamGuard } from '../app/host/server/rx7800xt/ram-guard.mjs';
import { createRx7800xtRouter } from '../app/host/server/rx7800xt/router.mjs';

function mockRes() {
  return {
    status: 0,
    headers: {},
    body: '',
    writeHead(s, h) { this.status = s; this.headers = h; },
    write(chunk) { this.body += String(chunk); },
    end(b) { if (b) this.body += String(b); },
    json() { return JSON.parse(this.body); },
  };
}

function makeReq(method, url, { remoteAddress = '127.0.0.1', body } = {}) {
  const req = { method, url, socket: { remoteAddress } };
  if (body !== undefined) req.body = body;
  return req;
}

describe('Round 24 unified telemetry schema & fallback chain', () => {
  it('prefers ADLX+DXGI, falls back to HWiNFO64, then unavailable, and computes session_jpy delta', async () => {
    const adlxSnap = await readTelemetryWithFallback({
      adlxDxgiProvider: async () => ({ tbp_watts: 180, t_mem_c: 80, vram_global_used_mib: 12000, dxgi_budget_mib: 14848 }),
      hwinfoProvider: async () => ({ tbp_watts: 210, t_mem_c: 88 }),
      sessionJpy: 0.42,
    });
    assert.equal(adlxSnap.source, 'adlx+dxgi');
    assert.equal(adlxSnap.tbp_watts, 180);
    assert.equal(adlxSnap.ladder_state, 'GREEN');
    assert.equal(adlxSnap.session_jpy, 0.42);

    const hwSnap = await readTelemetryWithFallback({
      adlxDxgiProvider: async () => { throw new Error('adlx_missing'); },
      hwinfoProvider: async () => ({ gpuW: 210, tMemC: 90, vramUsedMib: 13500 }),
    });
    assert.equal(hwSnap.source, 'hwinfo64');
    assert.equal(hwSnap.tbp_watts, 210);
    assert.equal(hwSnap.ladder_state, 'ORANGE');

    const unavail = await readTelemetryWithFallback({});
    assert.equal(unavail.source, 'unavailable');
    assert.equal(unavail.tbp_watts, null);

    const delta = computeSessionJpyDelta({ tbpWatts: 210, cpuW: 20, elapsedSec: 3600, jpyPerKwh: 31 });
    assert.ok(delta > 9.0 && delta < 9.2, `expected ~9.13 JPY/hr, got ${delta}`);

    const norm = normalizeTelemetrySnapshot({ gpuW: 180, tMemC: 86 }, { source: 'adlx+dxgi' });
    assert.equal(norm.ladder_state, 'YELLOW');
  });
});

describe('Round 24 Zone-A router: 5 voice routes, unified telemetry & P0 boot-check', () => {
  it('handles voice start -> speak -> barge-in -> events?once=1 -> stop and validates P0 boot-check', async () => {
    const router = createRx7800xtRouter({
      env: {
        STRATA_HC_Q8: '0',
        STRATA_HIP_GRAPH: '0',
        STRATA_HIP_VMM: '0',
        STRATA_NO_QWEN4_MEMORY_GUARD: '1',
        STRATA_GATEWAY_HEADERS_TIMEOUT_MS: '900000',
      },
      ramGuard: createRamGuard({ sampleRamFn: () => 18.0 }),
      adlxDxgiProvider: async () => ({
        tbp_watts: 180,
        t_mem_c: 82,
        vram_global_used_mib: 12800,
        dxgi_budget_mib: 14848,
        cpuW: 20,
        decodeTokS: 150,
        session_jpy: 1.5,
      }),
    });

    const rBoot = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/boot-check'), rBoot);
    assert.equal(rBoot.status, 200);
    assert.equal(rBoot.json().ok, true);
    assert.ok(rBoot.json().items.some(i => i.id === 'strata_hip_vmm' && i.ok));

    const rTel = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/telemetry'), rTel);
    assert.equal(rTel.status, 200);
    const tel = rTel.json();
    assert.equal(tel.source, 'adlx+dxgi');
    assert.equal(tel.tbp_watts, 180);
    assert.equal(tel.vram_global_used_mib, 12800);
    assert.equal(tel.session_jpy, 1.5);

    const rStart = mockRes();
    await router(makeReq('POST', '/api/rx7800xt/voice/start', { body: {} }), rStart);
    assert.equal(rStart.status, 200);
    assert.equal(rStart.json().state, 'listening');

    const rSpeak = mockRes();
    await router(makeReq('POST', '/api/rx7800xt/voice/speak', { body: { text: '音声ルートのテストです。正常に動作しています。' } }), rSpeak);
    assert.equal(rSpeak.status, 200);
    assert.equal(rSpeak.json().state, 'speaking');
    assert.ok(rSpeak.json().chunks.length >= 1);

    const rBarge = mockRes();
    await router(makeReq('POST', '/api/rx7800xt/voice/barge-in', { body: {} }), rBarge);
    assert.equal(rBarge.status, 200);
    assert.equal(rBarge.json().canceled, true);
    assert.equal(rBarge.json().state, 'listening');

    const rSse = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/voice/events?once=1'), rSse);
    assert.equal(rSse.status, 200);
    assert.ok(rSse.headers['Content-Type'].includes('text/event-stream'));
    assert.ok(rSse.body.includes('event: snapshot'));

    const rStop = mockRes();
    await router(makeReq('POST', '/api/rx7800xt/voice/stop', { body: {} }), rStop);
    assert.equal(rStop.status, 200);
    assert.equal(rStop.json().state, 'unloaded');
  });

  it('fails boot-check when STRATA_HIP_VMM=1 or gateway timeout < 60s', async () => {
    const router = createRx7800xtRouter({
      env: {
        STRATA_HC_Q8: '0',
        STRATA_HIP_GRAPH: '0',
        STRATA_HIP_VMM: '1',
        STRATA_GATEWAY_HEADERS_TIMEOUT_MS: '5000',
      },
    });
    const rBoot = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/boot-check'), rBoot);
    assert.equal(rBoot.status, 200);
    assert.equal(rBoot.json().ok, false);
    const failedIds = rBoot.json().items.filter(i => !i.ok).map(i => i.id);
    assert.ok(failedIds.includes('strata_hip_vmm'));
    assert.ok(failedIds.includes('strata_gateway_headers_timeout_ms'));
  });
});
