import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import {
  InMemoryDocsIndex,
  sanitizeFts5Query,
  tokenizeText,
} from '../app/host/server/rx7800xt/docs-pack.mjs';

describe('Round 25 Track 9: docs-pack FTS5 sanitization & CJK/identifier recall', () => {
  it('quotes FTS5 operator characters (-, =, :, .) without breaking plain identifiers', () => {
    assert.equal(sanitizeFts5Query('gfx1101'), 'gfx1101');
    assert.equal(sanitizeFts5Query('STRATA_HC_Q8=0'), '"STRATA_HC_Q8=0"');
    assert.equal(sanitizeFts5Query('docs-pack'), '"docs-pack"');
    assert.equal(sanitizeFts5Query('ＲＸ７８００ＸＴ docs-pack'), '"RX7800XT" "docs-pack"');
  });

  it('normalizes NFKC full-width ASCII and splits _.- sub-tokens for high technical recall', () => {
    const toks = tokenizeText('STRATA_HC_Q8 gfx1101_vmm_fix ＲＸ７８００ＸＴ 日本語複合語');
    assert.ok(toks.includes('strata_hc_q8'));
    assert.ok(toks.includes('q8'));
    assert.ok(toks.includes('vmm'));
    assert.ok(toks.includes('rx7800xt'));
    assert.ok(toks.includes('複合語'));

    const idx = new InMemoryDocsIndex([
      { doc_id: 'd1', pack: 'rocm', title: 'STRATA_HC_Q8=0 on gfx1101_vmm_fix', body: 'RX7800XT 向け 日本語複合語 最適化ガイド' },
    ]);
    assert.equal(idx.search('HC_Q8')[0]?.doc_id, 'd1');
    assert.equal(idx.search('vmm')[0]?.doc_id, 'd1');
    assert.equal(idx.search('ＲＸ７８００ＸＴ')[0]?.doc_id, 'd1');
    assert.equal(idx.search('複合語')[0]?.doc_id, 'd1');
  });
});
