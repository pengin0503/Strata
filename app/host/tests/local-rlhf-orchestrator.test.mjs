import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import {
  AB_MODE_ALL_TURNS,
  FIXED_BASELINE_KLD_GOLD_CAP,
  FIXED_BASELINE_KLD_SILVER_CAP,
  classifyAdapterKldTier,
  evaluateAdapterPromotion,
  orchestrateRlhfTurn,
  orchestrateRsdDraftStep,
} from '../server/local-rlhf-orchestrator.mjs';

describe('Strata Desktop Local RLHF Unified Pipeline (Classic A/B + Adaptive BoN + RSD + Fixed-Baseline KLD Gate)', () => {
  it('1) OFF mode: 5 consecutive turns call generateCandidate exactly once per turn with runAb === false and deltaKld === 0', async () => {
    const status = {
      enabled: false,
      abMode: AB_MODE_ALL_TURNS,
      alphaRlvr: 0.6,
    };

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
        codeVerifier: async () => {
          throw new Error('codeVerifier must not run when OFF');
        },
        jaScorer: async () => {
          throw new Error('jaScorer must not run when OFF');
        },
        turnIndex: turn,
        baseSeed: 100,
      });

      assert.equal(calls.length - beforeCount, 1);
      assert.equal(result.mode, 'single');
      assert.equal(result.runAb, false);
      assert.equal(result.deltaKld, 0);
      assert.equal(result.candidates, null);
      assert.equal(result.response, `single-response-turn-${turn}`);
    }

    assert.equal(calls.length, 5);
  });

  it('2) Classic ON mode (abMode: all_turns): 5 consecutive turns all run dual-candidate A/B with distinct seeds, RLVR + JA badges, and blended autoHint', async () => {
    const status = {
      enabled: true,
      abMode: 'all_turns',
      alphaRlvr: 0.6,
    };

    const seenSeeds = new Set();
    let totalCalls = 0;

    const generateCandidate = async ({ prompt, label, seed, temperature, turnIndex }) => {
      totalCalls += 1;
      return {
        text: `[${label}] turn=${turnIndex} seed=${seed} temp=${temperature} :: ${prompt}`,
      };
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
      assert.equal(result.abMode, 'all_turns');

      assert.notEqual(result.candidateA.seed, result.candidateB.seed);
      assert.equal(seenSeeds.has(result.candidateA.seed), false);
      assert.equal(seenSeeds.has(result.candidateB.seed), false);
      seenSeeds.add(result.candidateA.seed);
      seenSeeds.add(result.candidateB.seed);

      assert.equal(result.candidateA.badges.codeRlvr, 'RLVR PASS');
      assert.equal(result.candidateA.badges.jaQuality, 'JA 80%');
      assert.equal(result.candidateB.badges.codeRlvr, 'RLVR FAIL');
      assert.equal(result.candidateB.badges.jaQuality, 'JA 95%');

      assert.equal(result.autoHint.alpha, 0.6);
      assert.equal(result.autoHint.scoreA, 0.92);
      assert.equal(result.autoHint.scoreB, 0.53);
      assert.equal(result.autoHint.recommended, 'A');
      assert.equal(result.autoHint.margin, 0.39);
    }

    assert.equal(totalCalls, 10);
    assert.equal(seenSeeds.size, 10);
  });

  it('3) Unified Adaptive BoN ON mode: pairCount=5 -> N=4, maps top-2 winner/runnerUp to candidateA/candidateB with badges and baseWeightDeltaKld === 0', async () => {
    const status = {
      enabled: true,
      abMode: AB_MODE_ALL_TURNS,
      alphaRlvr: 0.6,
    };

    const batchCandidates = [
      { id: 'cand-0', text: 'Draft 0', rm: 0.60, rlvr: 0.40, ja: 0.80 },
      { id: 'cand-1', text: 'Draft 1', rm: 0.90, rlvr: 1.00, ja: 0.80 },
      { id: 'cand-2', text: 'Draft 2', rm: 0.30, rlvr: 0.20, ja: 0.50 },
      { id: 'cand-3', text: 'Draft 3', rm: 0.80, rlvr: 0.80, ja: 0.90 },
    ];

    let observedN = 0;
    let observedSeeds = [];

    const result = await orchestrateRlhfTurn({
      status,
      prompt: 'RDNA3 gfx1101 の wave32 最適化を日本語で解説して',
      useAdaptiveBon: true,
      pairCount: 5,
      generateBatch: async ({ n, seeds }) => {
        observedN = n;
        observedSeeds = seeds;
        return batchCandidates;
      },
      rewardScorer: async (cand) => cand.rm,
      codeVerifier: async (cand) => ({
        passed: cand.rlvr >= 0.5,
        rlvrScore: cand.rlvr,
        badge: cand.rlvr >= 0.5 ? 'RLVR PASS' : 'RLVR FAIL',
      }),
      jaScorer: async (cand) => ({
        jaScore: cand.ja,
        badge: `JA ${Math.round(cand.ja * 100)}%`,
      }),
    });

    assert.equal(result.mode, 'adaptive_bon');
    assert.equal(result.runAb, true);
    assert.equal(result.abMode, AB_MODE_ALL_TURNS);
    assert.equal(result.deltaKld, 0.0);

    assert.equal(observedN, 4);
    assert.equal(new Set(observedSeeds).size, 4);

    assert.equal(result.candidateA.label, 'A');
    assert.equal(result.candidateA.response.id, 'cand-1');
    assert.equal(result.candidateA.badges.codeRlvr, 'RLVR PASS');
    assert.equal(result.candidateA.badges.jaQuality, 'JA 80%');
    assert.equal(result.candidateA.blendedScore, 0.92);

    assert.equal(result.candidateB.label, 'B');
    assert.equal(result.candidateB.response.id, 'cand-3');
    assert.equal(result.candidateB.badges.codeRlvr, 'RLVR PASS');
    assert.equal(result.candidateB.badges.jaQuality, 'JA 90%');
    assert.equal(result.candidateB.blendedScore, 0.815);

    assert.equal(result.bonMeta.n, 4);
    assert.equal(result.bonMeta.margin, 0.105);
    assert.equal(result.bonMeta.baseWeightDeltaKld, 0.0);
    assert.equal(result.bonMeta.rankedCount, 4);

    assert.equal(result.autoHint.recommended, 'A');
    assert.equal(result.autoHint.margin, 0.105);
  });

  it('4) RSD draft step wrapper: honors OFF bypass (zero overhead) and ON accept/refine gating', async () => {
    const draftSegments = [
      'Seg 1: verified hipBLASLt tile',
      'Seg 2: low-confidence register guess',
      'Seg 3: exact wave32 shuffle',
      'Seg 4: valid JSON verdict',
    ];

    let offRewardCalls = 0;
    let offRefineCalls = 0;
    const offRes = await orchestrateRsdDraftStep({
      status: { enabled: false },
      draftSegments,
      rewardModel: async () => {
        offRewardCalls += 1;
        return 0.9;
      },
      refineWithTarget: async (seg) => {
        offRefineCalls += 1;
        return `refined:${seg}`;
      },
    });

    assert.equal(offRes.enabled, false);
    assert.equal(offRes.mode, 'single');
    assert.equal(offRes.acceptedCount, 0);
    assert.equal(offRes.refinedCount, 0);
    assert.equal(offRes.estimatedFlopsSavingsRatio, 0);
    assert.deepEqual(offRes.outputSegments, draftSegments);
    assert.equal(offRewardCalls, 0);
    assert.equal(offRefineCalls, 0);

    const rewards = [0.85, 0.40, 0.72, 0.91];
    const refinedIndices = [];
    const onRes = await orchestrateRsdDraftStep({
      status: { enabled: true },
      draftSegments,
      acceptThreshold: 0.70,
      rewardModel: async (_seg, { index }) => rewards[index],
      refineWithTarget: async (seg, { index }) => {
        refinedIndices.push(index);
        return `refined[${index}]: ${seg}`;
      },
    });

    assert.equal(onRes.enabled, true);
    assert.equal(onRes.mode, 'rsd');
    assert.equal(onRes.acceptedCount, 3);
    assert.equal(onRes.refinedCount, 1);
    assert.deepEqual(refinedIndices, [1]);
    assert.equal(onRes.acceptRate, 0.75);
    assert.equal(onRes.estimatedFlopsSavingsRatio, 0.625);
    assert.equal(onRes.outputSegments[0], draftSegments[0]);
    assert.match(onRes.outputSegments[1], /^refined\[1\]:/);
    assert.equal(onRes.outputSegments[2], draftSegments[2]);
    assert.equal(onRes.outputSegments[3], draftSegments[3]);
  });

  it('5) Fixed-Baseline Adapter Promotion Gate: enforces Gold, Silver, Reject + rollback, and non-rebasing across sequential versions', () => {
    assert.equal(FIXED_BASELINE_KLD_GOLD_CAP, 0.001);
    assert.equal(FIXED_BASELINE_KLD_SILVER_CAP, 0.005);

    const FIXED_BASELINE_KLD = 0.01;
    let rollbackCount = 0;

    const store = {
      activeAdapter: null,
      activate(adapterId) {
        this.activeAdapter = adapterId;
      },
      rollback() {
        rollbackCount += 1;
        this.activeAdapter = null;
      },
    };

    const goldClass = classifyAdapterKldTier(0.0107, FIXED_BASELINE_KLD);
    assert.deepEqual(goldClass, {
      deltaKld: 0.0007,
      tier: 'GOLD_AUTO_ACCEPT',
      allowed: true,
    });

    const goldPromo = evaluateAdapterPromotion({
      candidateKld: 0.0107,
      fixedBaselineKld: FIXED_BASELINE_KLD,
      adapterId: 'adapter-v1-gold',
      store,
    });
    assert.deepEqual(goldPromo, {
      promoted: true,
      tier: 'GOLD_AUTO_ACCEPT',
      deltaKld: 0.0007,
      activeAdapter: 'adapter-v1-gold',
    });
    assert.equal(store.activeAdapter, 'adapter-v1-gold');
    assert.equal(rollbackCount, 0);

    const silverClass = classifyAdapterKldTier(0.0135, FIXED_BASELINE_KLD);
    assert.deepEqual(silverClass, {
      deltaKld: 0.0035,
      tier: 'SILVER_ACCEPTABLE',
      allowed: true,
    });

    const silverPromo = evaluateAdapterPromotion({
      candidateKld: 0.0135,
      fixedBaselineKld: FIXED_BASELINE_KLD,
      adapterId: 'adapter-v2-silver',
      store,
    });
    assert.deepEqual(silverPromo, {
      promoted: true,
      tier: 'SILVER_ACCEPTABLE',
      silverNotice: true,
      deltaKld: 0.0035,
      activeAdapter: 'adapter-v2-silver',
    });
    assert.equal(store.activeAdapter, 'adapter-v2-silver');
    assert.equal(rollbackCount, 0);

    const rejectClass = classifyAdapterKldTier(0.0152, FIXED_BASELINE_KLD);
    assert.deepEqual(rejectClass, {
      deltaKld: 0.0052,
      tier: 'REJECT',
      allowed: false,
    });

    const rejectPromo = evaluateAdapterPromotion({
      candidateKld: 0.0152,
      fixedBaselineKld: FIXED_BASELINE_KLD,
      adapterId: 'adapter-v3-drifted',
      store,
    });
    assert.deepEqual(rejectPromo, {
      promoted: false,
      tier: 'REJECT',
      rolledBack: true,
      deltaKld: 0.0052,
      activeAdapter: null,
    });
    assert.equal(store.activeAdapter, null);
    assert.equal(rollbackCount, 1);
  });
});
