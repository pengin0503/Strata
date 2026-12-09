import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import { createRamGuard, evaluateHysteresis, planEvictions, BLOCK_GTQ_SUGGESTION } from '../app/host/server/rx7800xt/ram-guard.mjs';
import { createDocsPackEngine, toSqliteReadOnlyUri } from '../app/host/server/rx7800xt/docs-pack.mjs';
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

describe('ram-guard: 1-rule admission, hysteresis & 5-step eviction', () => {
  it('enforces 22.50 / 24.00 / 24.50 / 25.00 GiB hysteresis', () => {
    assert.equal(evaluateHysteresis(22.0, 'normal'), 'normal');
    assert.equal(evaluateHysteresis(24.1, 'normal'), 'soft_pressure');
    assert.equal(evaluateHysteresis(23.2, 'soft_pressure'), 'soft_pressure');
    assert.equal(evaluateHysteresis(22.5, 'soft_pressure'), 'normal');
    assert.equal(evaluateHysteresis(25.0, 'normal'), 'hard_refusal');
  });

  it('evicts deterministically in 5-step order and refuses 940K k8v4 with Block-GTQ suggestion', () => {
    const workloads = [
      { id: 'voice-idle', kind: 'voice', ramGiB: 0.7, idle: true, lastUsedAt: 10 },
      { id: 'chat-old', kind: 'multi_chat', ramGiB: 1.4, active: false, lastUsedAt: 5 },
      { id: 'rag-1', kind: 'rag', ramGiB: 0.5, lastUsedAt: 15 },
    ];
    const dec = planEvictions({ ramUsedGiB: 24.2, reqGiB: 1.5, workloads });
    assert.equal(dec.admitted, true);
    assert.deepEqual(dec.evictions.map(e => e.step), [1, 2]);

    const ref940k = planEvictions({ ramUsedGiB: 24.0, reqGiB: 2.0, ctxTokens: 940_000, kvCacheType: 'k8v4' });
    assert.equal(ref940k.admitted, false);
    assert.equal(ref940k.code, 'refuse_940k_k8v4');
    assert.equal(ref940k.suggestion, BLOCK_GTQ_SUGGESTION);
  });

  it('enforces Voice <-> Vision mutual exclusion at ctx >= 512K', () => {
    const dec = planEvictions({
      ramUsedGiB: 18.0,
      reqGiB: 1.0,
      ctxTokens: 524_288,
      requestModality: 'vision',
      workloads: [{ id: 'v1', kind: 'voice', ramGiB: 0.68, idle: false }],
    });
    assert.equal(dec.admitted, true);
    assert.equal(dec.evictions.length, 1);
    assert.equal(dec.evictions[0].step, 4);
  });
});

describe('docs-pack: read-only SQLite URI & graceful BM25 CJK fallback', () => {
  it('builds read-only immutable SQLite URI and searches CJK + technical terms in fallback mode', async () => {
    assert.equal(toSqliteReadOnlyUri('C:\\Strata\\packs\\rocm.pack.db'), 'file:/C:/Strata/packs/rocm.pack.db?mode=ro&immutable=1');
    const engine = createDocsPackEngine({
      env: { STRATA_DOC_PACKS: '1' },
      sqliteLoader: async () => null,
      fallbackDocs: [
        { doc_id: 'hip-1', pack: 'rocm', title: 'RX 7800 XT gfx1101 HIP Guide', body: 'Wave32 64 MiB MALL と 日本語検索テスト の最適化ガイド' },
        { doc_id: 'mc-1', pack: 'neoforge', title: 'NeoForge EventBus', body: 'Register server events on Minecraft NeoForge.' },
      ],
    });
    const res = await engine.search({ query: '日本語検索テスト gfx1101' });
    assert.equal(res.backend, 'memory-bm25');
    assert.equal(res.results[0].doc_id, 'hip-1');
    const doc = await engine.read({ doc_id: 'hip-1' });
    assert.ok(doc.document.content.includes('Wave32'));
  });
});

describe('rx7800xt router: loopback-only 3 core routes + lazy docs', () => {
  it('serves health, boot-check, profiles and blocks non-loopback requests', async () => {
    const router = createRx7800xtRouter({
      env: { STRATA_HC_Q8: '0', STRATA_HIP_GRAPH: '0', STRATA_DOC_PACKS: '1' },
      ramGuard: createRamGuard({ sampleRamFn: () => 18.5 }),
    });

    const r403 = mockRes();
    await router({ method: 'GET', url: '/api/rx7800xt/health', socket: { remoteAddress: '192.168.1.50' } }, r403);
    assert.equal(r403.status, 403);

    const rHealth = mockRes();
    await router({ method: 'GET', url: '/api/rx7800xt/health', socket: { remoteAddress: '127.0.0.1' } }, rHealth);
    assert.equal(rHealth.status, 200);
    assert.equal(rHealth.json().level, 'GREEN');

    const rBoot = mockRes();
    await router({ method: 'GET', url: '/api/rx7800xt/boot-check', socket: { remoteAddress: '127.0.0.1' } }, rBoot);
    assert.equal(rBoot.status, 200);
    assert.equal(rBoot.json().ok, true);

    const rProf = mockRes();
    await router({ method: 'POST', url: '/api/rx7800xt/profiles', body: { activeId: 'vram_fast_256k' }, socket: { remoteAddress: '127.0.0.1' } }, rProf);
    assert.equal(rProf.status, 200);
    assert.equal(rProf.json().activeId, 'vram_fast_256k');
  });
});
