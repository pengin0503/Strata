import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Readable } from 'node:stream';

import { createDocsPackEngine } from '../app/host/server/rx7800xt/docs-pack.mjs';
import { createRx7800xtRouter } from '../app/host/server/rx7800xt/router.mjs';

function makeReq(method, url, body = null) {
  const chunks = body === null ? [] : [Buffer.from(JSON.stringify(body))];
  const req = Readable.from(chunks);
  req.method = method;
  req.url = url;
  req.socket = { remoteAddress: '127.0.0.1' };
  return req;
}

function makeRes() {
  let status = 0;
  let body = '';
  return {
    writeHead(s) { status = s; },
    end(b) { body = String(b || ''); },
    json() { return { status, data: JSON.parse(body) }; },
  };
}

test('docs-pack queries sqliteHandles when sqlite-fts5 backend is active', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-pack-'));
  try {
    writeFileSync(join(dir, 'rocm.pack.db'), '');
    class MockDatabaseSync {
      exec() {}
      prepare(sql) {
        if (sql.includes('ENABLE_FTS5')) return { get: () => ({ fts5: 1 }) };
        if (sql.includes('LIMIT 0')) return { all: () => [] };
        if (sql.includes('bm25(docs_fts)')) {
          return {
            all: (q) => [{ doc_id: 'rocm-1', title: 'ROCm 10.2 Note', url: 'https://example.invalid/rocm', snippet: `Matched ${q}`, rank: -3.25 }],
          };
        }
        if (sql.includes('FROM docs WHERE doc_id = ?')) {
          return {
            get: (id) => id === 'rocm-1' ? { doc_id: 'rocm-1', title: 'ROCm 10.2 Note', url: 'https://example.invalid/rocm', body: 'Full ROCm 10.2 body text.' } : null,
          };
        }
        return { all: () => [], get: () => null };
      }
      close() {}
    }

    const engine = createDocsPackEngine({
      env: { STRATA_DOC_PACKS: '1' },
      packsDir: dir,
      sqliteLoader: async () => ({ DatabaseSync: MockDatabaseSync }),
    });
    const st = await engine.status();
    assert.equal(st.backend, 'sqlite-fts5');

    const res = await engine.search({ query: 'wmma', limit: 5 });
    assert.equal(res.backend, 'sqlite-fts5');
    assert.equal(res.total, 1);
    assert.equal(res.results[0].doc_id, 'rocm-1');
    assert.equal(res.results[0].score, 3.25);

    const doc = await engine.read({ doc_id: 'rocm-1' });
    assert.equal(doc.document.content, 'Full ROCm 10.2 body text.');
    engine.close();
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('router exposes jpyPer1MOut in health and supports /tune/start & /tune/stop', async () => {
  const router = createRx7800xtRouter({
    healthProvider: async () => ({ vramUsedGib: 12.5, tMemC: 76.0, jpyPer1MOut: 13.3 }),
  });

  const resHealth = makeRes();
  await router(makeReq('GET', '/api/rx7800xt/health'), resHealth);
  const h = resHealth.json();
  assert.equal(h.status, 200);
  assert.equal(h.data.jpyPer1MOut, 13.3);

  const resStart = makeRes();
  await router(makeReq('POST', '/api/rx7800xt/tune/start', { minutes: 15 }), resStart);
  const s = resStart.json();
  assert.equal(s.status, 200);
  assert.equal(s.data.ok, true);
  assert.equal(s.data.running, true);
  assert.equal(s.data.minutes, 15);

  const resStop = makeRes();
  await router(makeReq('POST', '/api/rx7800xt/tune/stop', {}), resStop);
  const p = resStop.json();
  assert.equal(p.status, 200);
  assert.equal(p.data.ok, true);
  assert.equal(p.data.running, false);
  assert.equal(p.data.stopRequested, true);
});
