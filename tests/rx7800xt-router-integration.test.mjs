import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { createRamGuard } from '../app/host/server/rx7800xt/ram-guard.mjs';
import { createRx7800xtRouter } from '../app/host/server/rx7800xt/router.mjs';

function mockRes() {
  return {
    status: 0,
    headers: {},
    body: '',
    writeHead(s, h) { this.status = s; this.headers = h; },
    end(b) { this.body = b; },
    json() { return JSON.parse(this.body); },
  };
}

function makeReq(method, url, { remoteAddress = '127.0.0.1', body } = {}) {
  const req = { method, url, socket: { remoteAddress } };
  if (body !== undefined) req.body = body;
  return req;
}

describe('rx7800xt locales: ja/en 100% key parity', () => {
  it('matches all keys and {n} placeholders between rx7800xt-ja.json and rx7800xt-en.json', () => {
    const ja = JSON.parse(readFileSync(new URL('../app/host/src/locales/rx7800xt-ja.json', import.meta.url), 'utf8'));
    const en = JSON.parse(readFileSync(new URL('../app/host/src/locales/rx7800xt-en.json', import.meta.url), 'utf8'));
    assert.deepEqual(Object.keys(en), Object.keys(ja));
    for (const k of Object.keys(ja)) {
      const jaPh = [...ja[k].matchAll(/\{\d+\}/g)].map(m => m[0]).sort();
      const enPh = [...en[k].matchAll(/\{\d+\}/g)].map(m => m[0]).sort();
      assert.deepEqual(enPh, jaPh, `placeholder mismatch on ${k}`);
    }
  });
});

describe('rx7800xt extended router: live lazy-loaded modules & loopback guard', () => {
  it('blocks non-loopback requests with 403 and serves all 5 extended endpoints via real lazy imports', async () => {
    const router = createRx7800xtRouter({
      env: { STRATA_HC_Q8: '0', STRATA_HIP_GRAPH: '0' },
      ramGuard: createRamGuard({ sampleRamFn: () => 18.0 }),
      workspaceRoot: 'K:\\Strata',
      telemetryProvider: async () => ({ tMemC: 86, consecutiveAmberSessions: 3, gpuW: 140, cpuW: 25, decodeTokS: 143.7 }),
    });

    const r403 = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/telemetry', { remoteAddress: '192.168.1.20' }), r403);
    assert.equal(r403.status, 403);

    const rTel = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/telemetry'), rTel);
    assert.equal(rTel.status, 200);
    assert.equal(rTel.json().tmemLadder.action, 'switch_summer_cool');
    assert.equal(rTel.json().jpyPer1MOut, 13.32);

    const rSec = mockRes();
    await router(makeReq('POST', '/api/rx7800xt/security/check', { body: { path: 'K:\\Strata\\.env', command: 'git status' } }), rSec);
    assert.equal(rSec.status, 200);
    assert.equal(rSec.json().allowed, false);
    assert.equal(rSec.json().pathAccess.reason, 'immutable_denylist');
    assert.equal(rSec.json().commandRisk.risk, 'GREEN');

    const rVis = mockRes();
    await router(makeReq('POST', '/api/rx7800xt/vision/route', { body: { hint: 'hwinfo', ocrText: 'GPU 温 度 65 C' } }), rVis);
    assert.equal(rVis.status, 200);
    assert.equal(rVis.json().route, 'tier0_winrt_ocr');
    assert.equal(rVis.json().vramMib, 0);

    const rVoice = mockRes();
    await router(makeReq('GET', '/api/rx7800xt/voice/status'), rVoice);
    assert.equal(rVoice.status, 200);
    assert.equal(rVoice.json().VOICE_ONNX_SESSION_OPTIONS.enableCpuMemArena, false);

    const rBkp = mockRes();
    await router(makeReq('POST', '/api/rx7800xt/backup/plan', {
      body: { entries: [{ path: 'profiles/a.json', sizeBytes: 1024, category: 'profiles' }, { path: '.env', sizeBytes: 100, category: 'settings' }] },
    }), rBkp);
    assert.equal(rBkp.status, 200);
    assert.equal(rBkp.json().ok, true);
    assert.equal(rBkp.json().included.length, 1);
    assert.equal(rBkp.json().excluded[0].reason, 'sensitive_pattern');
  });
});
