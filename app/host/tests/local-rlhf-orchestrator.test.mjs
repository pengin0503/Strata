import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import {
  AB_MODE_ALL_TURNS,
  FIXED_BASELINE_KLD_GOLD_CAP,
  FIXED_BASELINE_KLD_SILVER_CAP,
  classifyAdapterKldTier,
  evaluateAdapterPromotion,
  orchestrateRlhfTurn,
} from '../server/local-rlhf-orchestrator.mjs';

describe('Strata Desktop Local RLHF Orchestrator & Fixed-Baseline KLD Gate', () => {
  it('OFF mode: 5 consecutive turns call generateCandidate exactly once per turn with runAb === false and deltaKld === 0', async () => {
    const status = { enabled: false, abMode: AB_MODE_ALL_TURNS, alphaRlvr: 0.6 };
    const calls = [];
    const generateCandidate = async (params) => {
      calls.push(params);
      return `single-response-turn-${params.turnIndex}`;
    };

    for (let turn = 0; turn < 5; turn += 1) {
      const beforeCount = calls.length;
      const result = await orchestrateRlhfTurn({
        status,
        prompt: `Prompt ${turn}`,
        generateCandidate,
        codeVerifier: async () => { throw new Error('codeVerifier must not run when OFF'); },
        jaScorer: async () => { throw new Error('jaScorer must not run when OFF'); },
        turnIndex: turn,
        baseSeed: 100,
      });
      assert.equal(calls.length - beforeCount, 1);
      assert.equal(result.mode, 'single');
      assert.equal(result.runAb, false);
      assert.equal(result.deltaKld, 0);
      assert.equal(result.candidates, null);
    }
    assert.equal(calls.length, 5);
  });

  it('ON mode (abMode: all_turns): 5 consecutive turns all run dual-candidate A/B with distinct seeds, RLVR + JA badges, and blended autoHint', async () => {
    const status = { enabled: true, abMode: 'all_turns', alphaRlvr: 0.6 };
    const seenSeeds = new Set();
    let totalCalls = 0;

    const generateCandidate = async ({ prompt, label, seed, temperature, turnIndex }) => {
      totalCalls += 1;
      return { text: `[${label}] turn=${turnIndex} seed=${seed} temp=${temperature} :: ${prompt}` };
    };
    const codeVerifier = async ({ label }) =>
      label === 'A'
        ? { passed: true, rlvrScore: 1.0, badge: 'RLVR PASS' }
        : { passed: false, rlvrScore: 0.25, badge: 'RLVR FAIL' };
    const jaScorer = async ({ label }) =>
      label === 'A'
        ? { jaScore: 0.8, badge: 'JA 80%' }
        : { jaScore: 0.95, badge: 'JA 95%' };

    for (let turn = 0; turn < 5; turn += 1) {
      const beforeCalls = totalCalls;
      const result = await orchestrateRlhfTurn({
        status,
        prompt: `Rustの非同期関数を最適化して (turn ${turn})`,
        generateCandidate,
        codeVerifier,
        jaScorer,
        turnIndex: turn,
        baseSeed: 500,
      });

      assert.equal(totalCalls - beforeCalls, 2);
      assert.equal(result.mode, 'ab_all_turns');
      assert.equal(result.runAb, true);
      assert.notEqual(result.candidateA.seed, result.candidateB.seed);
      seenSeeds.add(result.candidateA.seed);
      seenSeeds.add(result.candidateB.seed);

      assert.equal(result.candidateA.badges.codeRlvr, 'RLVR PASS');
      assert.equal(result.candidateA.badges.jaQuality, 'JA 80%');
      assert.equal(result.autoHint.scoreA, 0.92);
      assert.equal(result.autoHint.scoreB, 0.53);
      assert.equal(result.autoHint.recommended, 'A');
      assert.equal(result.autoHint.margin, 0.39);
    }

    assert.equal(totalCalls, 10);
    assert.equal(seenSeeds.size, 10);
  });

  it('Fixed-Baseline Adapter Promotion Gate: enforces Gold, Silver, Reject + rollback, and non-rebasing across sequential versions', () => {
    assert.equal(FIXED_BASELINE_KLD_GOLD_CAP, 0.001);
    assert.equal(FIXED_BASELINE_KLD_SILVER_CAP, 0.005);

    const FIXED_BASELINE_KLD = 0.01;
    let rollbackCount = 0;
    const store = {
      activeAdapter: null,
      activate(adapterId) { this.activeAdapter = adapterId; },
      rollback() { rollbackCount += 1; this.activeAdapter = null; },
    };

    const goldPromo = evaluateAdapterPromotion({ candidateKld: 0.0107, fixedBaselineKld: FIXED_BASELINE_KLD, adapterId: 'adapter-v1-gold', store });
    assert.deepEqual(goldPromo, { promoted: true, tier: 'GOLD_AUTO_ACCEPT', deltaKld: 0.0007, activeAdapter: 'adapter-v1-gold' });
    assert.equal(store.activeAdapter, 'adapter-v1-gold');

    const silverPromo = evaluateAdapterPromotion({ candidateKld: 0.0135, fixedBaselineKld: FIXED_BASELINE_KLD, adapterId: 'adapter-v2-silver', store });
    assert.deepEqual(silverPromo, { promoted: true, tier: 'SILVER_ACCEPTABLE', silverNotice: true, deltaKld: 0.0035, activeAdapter: 'adapter-v2-silver' });

    assert.deepEqual(classifyAdapterKldTier(0.0152, FIXED_BASELINE_KLD), { deltaKld: 0.0052, tier: 'REJECT', allowed: false });
    const rejectPromo = evaluateAdapterPromotion({ candidateKld: 0.0152, fixedBaselineKld: FIXED_BASELINE_KLD, adapterId: 'adapter-v3-drifted', store });
    assert.deepEqual(rejectPromo, { promoted: false, tier: 'REJECT', rolledBack: true, deltaKld: 0.0052, activeAdapter: null });
    assert.equal(store.activeAdapter, null);
    assert.equal(rollbackCount, 1);
  });
});
