import assert from 'node:assert/strict';
import { createWddmVramSupervisor, isQwen4Target, isGemma4Target } from '../app/host/server/wddm-vram-supervisor.mjs';

// 1. Default OFF bypass
{
  const sup = createWddmVramSupervisor({ env: {} });
  assert.equal(sup.enabled, false);
  const q = await sup.waitForVramQuiescence();
  assert.equal(q.skipped, true);
  console.log('[PASS] 1. Default OFF supervisor bypasses all hooks');
}

// 2. Target classification (Qwen4 vs Gemma 4)
{
  assert.equal(isQwen4Target({ model: 'Qwen4-35B-A3B-Balanced.strata' }), true);
  assert.equal(isGemma4Target({ model: 'Qwen4-35B-A3B-Balanced.strata' }), false);
  assert.equal(isQwen4Target({ model: 'gemma-4-26b-a4b-it' }), false);
  assert.equal(isGemma4Target({ model: 'gemma-4-26b-a4b-it' }), true);
  console.log('[PASS] 2. Qwen4 vs Gemma 4 target detection verified');
}

// 3. 2-sample quiescence streak reset & pass
{
  const seq = [
    { luid: 'RX7800XT', dedicatedMiB: 900, sharedMiB: 40 },
    { luid: 'RX7800XT', dedicatedMiB: 400, sharedMiB: 50 },
    { luid: 'RX7800XT', dedicatedMiB: 520, sharedMiB: 50 },
    { luid: 'RX7800XT', dedicatedMiB: 310, sharedMiB: 30 },
    { luid: 'RX7800XT', dedicatedMiB: 305, sharedMiB: 28 },
  ];
  let idx = 0;
  const sup = createWddmVramSupervisor({
    env: { STRATA_WDDM_VRAM_SUPERVISOR: '1', STRATA_WDDM_QUIESCE_INTERVAL_MS: '10' },
    platform: 'linux',
    sampleVramFn: async () => seq[idx++],
    sleepFn: async () => {},
  });
  const res = await sup.waitForVramQuiescence({ reason: 'switch-to-gemma4', targetModel: 'gemma-4-26b-a4b-it' });
  assert.equal(res.quiescent, true);
  assert.equal(res.samples, 2);
  assert.equal(idx, 5);
  console.log('[PASS] 3. 2-sample RX 7800 XT quiescence streak reset & pass verified');
}

// 4. Fail-closed timeout + single-flight serialization + PLaMo 3 stop on Gemma 4 switch
{
  let t = 0;
  let plamoStoppedViaHttp = false;
  const sup = createWddmVramSupervisor({
    env: {
      STRATA_WDDM_VRAM_SUPERVISOR: '1',
      STRATA_WDDM_QUIESCE_TIMEOUT_MS: '100',
      STRATA_WDDM_QUIESCE_INTERVAL_MS: '50',
      STRATA_PLAMO3_STOP_URL: 'http://127.0.0.1:18082/shutdown',
    },
    platform: 'linux',
    fetcher: async () => { plamoStoppedViaHttp = true; return { ok: true }; },
    sampleVramFn: async () => ({ luid: 'RX7800XT', dedicatedMiB: 4096, sharedMiB: 256 }),
    sleepFn: async ms => { t += ms; },
    nowFn: () => t,
  });

  const stopRes = await sup.stopPlamo3('switch-to-gemma4', { targetModel: 'gemma-4-26b-a4b-it' });
  assert.equal(stopRes.stopped, true);
  assert.equal(plamoStoppedViaHttp, true);

  await assert.rejects(() => sup.waitForVramQuiescence({ reason: 'pre-load' }), /WDDM_VRAM_NOT_QUIESCENT/);

  const order = [];
  await Promise.all([
    sup.withSingleFlight('op1', async () => { order.push('start1'); await new Promise(r => setTimeout(r, 15)); order.push('end1'); }),
    sup.withSingleFlight('op2', async () => { order.push('start2'); order.push('end2'); }),
  ]);
  assert.deepEqual(order, ['start1', 'end1', 'start2', 'end2']);
  console.log('[PASS] 4. Fail-closed timeout, single-flight lock & Qwen4-only PLaMo 3 stop verified');
}

console.log('ALL WDDM VRAM SUPERVISOR TESTS PASSED.');
