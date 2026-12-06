import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeAdaptiveN,
  runAdaptiveBestOfN,
  runRewardGuidedSpeculativeStep,
} from '../server/local-rlhf-bon-rsd.mjs';
import {
  RX7800XT_SAFE_HIP_CAP_MIB,
  computeVramHeadroom,
  createWddmVramSupervisor,
} from '../server/wddm-vram-supervisor.mjs';

test('W2-11: Adaptive Best-of-N schedule & default-OFF zero-cost bypass', () => {
  assert.equal(computeAdaptiveN(0, { enabled: false }), 1);
  assert.equal(computeAdaptiveN(5, { enabled: true }), 4);
  assert.equal(computeAdaptiveN(25, { enabled: true }), 3);
  assert.equal(computeAdaptiveN(75, { enabled: true }), 2);
  assert.equal(computeAdaptiveN(NaN, { enabled: true }), 4);
  assert.equal(computeAdaptiveN(-10, { enabled: true, maxN: 2 }), 2);
});

test('W2-11: runAdaptiveBestOfN preserves baseWeightDeltaKld === 0.0 and scales cleanly', async () => {
  const scores = { 'candidate 0': 0.42, 'candidate 1': 0.91, 'candidate 2': 0.77, 'candidate 3': 0.25 };
  const t0 = performance.now();
  let last = null;
  for (let i = 0; i < 200; i++) {
    last = await runAdaptiveBestOfN({
      status: { enabled: true },
      pairCount: 5,
      prompt: 'テスト応答',
      generateBatch: async ({ n }) =>
        Array.from({ length: n }, (_, k) => ({ id: `c${k}`, text: `candidate ${k}` })),
      rewardScorer: async (cand) => scores[typeof cand === 'string' ? cand : cand.text] ?? 0.1,
      jaScorer: async () => 0.9,
    });
  }
  const elapsedMs = performance.now() - t0;
  assert.equal(last.baseWeightDeltaKld, 0.0);
  assert.equal(last.winner.text, 'candidate 1');
  assert.equal(last.runnerUp.text, 'candidate 2');
  assert.ok(elapsedMs < 1500, `200 BoN runs took ${elapsedMs.toFixed(2)}ms (expected <1500ms)`);
});

test('W2-11: runRewardGuidedSpeculativeStep early-accept & target-fallback invariants', async () => {
  const res = await runRewardGuidedSpeculativeStep({
    enabled: true,
    acceptThreshold: 0.70,
    draftSegments: ['step A', 'step B'],
    rewardModel: async (seg) => (seg === 'step A' ? 0.85 : 0.40),
    refineWithTarget: async (seg) => `refined:${seg}`,
  });
  assert.equal(res.enabled, true);
  assert.equal(res.acceptedCount, 1);
  assert.equal(res.refinedCount, 1);
  assert.deepEqual(res.outputSegments, ['step A', 'refined:step B']);
});

test('W2-11: WDDM VRAM supervisor enforces RX 7800 XT 14848 MiB safe cap headroom', () => {
  assert.equal(RX7800XT_SAFE_HIP_CAP_MIB, 14848);
  const sup = createWddmVramSupervisor();
  assert.equal(sup.enabled, false);
  const okHeadroom = computeVramHeadroom({ dedicatedMiB: 14200 });
  assert.equal(okHeadroom.safeCapMiB, 14848);
  assert.equal(okHeadroom.headroomMiB, 648);
  assert.equal(okHeadroom.withinSafeCap, true);

  const overHeadroom = computeVramHeadroom({ dedicatedMiB: 15000 });
  assert.equal(overHeadroom.withinSafeCap, false);
});
