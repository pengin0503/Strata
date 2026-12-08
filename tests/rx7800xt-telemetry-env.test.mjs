import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import { TMEM_THRESHOLDS_C, evaluateTmemLadder, computeJpyPer1MOut, createHwinfoPoller } from '../app/host/server/rx7800xt/hwinfo-vsb.mjs';
import { computeEnvFingerprint, diffEnvFingerprint } from '../app/host/server/rx7800xt/env-fingerprint.mjs';

describe('hwinfo-vsb: T_mem 4-stage ladder & 31 JPY/kWh cost', () => {
  it('enforces 4-stage T_mem ladder including 3x/5x Amber escalation', () => {
    assert.deepEqual(TMEM_THRESHOLDS_C, { GREEN_MAX: 84, AMBER_MIN: 86, ORANGE_MIN: 90, RED_MIN: 94 });
    assert.deepEqual(evaluateTmemLadder(84), { level: 'GREEN', action: 'none' });
    assert.deepEqual(evaluateTmemLadder(85.5), { level: 'GREEN', action: 'none' });
    assert.deepEqual(evaluateTmemLadder(86, 1), { level: 'YELLOW', action: 'monitor' });
    assert.deepEqual(evaluateTmemLadder(86, 3), { level: 'YELLOW', action: 'switch_summer_cool' });
    assert.deepEqual(evaluateTmemLadder(87, 5), { level: 'YELLOW', action: 'persistent_cool_lock' });
    assert.deepEqual(evaluateTmemLadder(90, 0), { level: 'ORANGE', action: 'boost_cooling' });
    assert.deepEqual(evaluateTmemLadder(94, 0), { level: 'RED', action: 'emergency_stop' });
  });

  it('computes ~13.3 JPY/1M out at 222.2W wall / 143.7 tok/s and handles decodeTokS <= 0', () => {
    const res = computeJpyPer1MOut({ gpuW: 140, cpuW: 25, decodeTokS: 143.7 });
    assert.equal(res.wallW, 222.22);
    assert.ok(Math.abs(res.jpyPer1MOut - 13.32) < 0.02);
    assert.equal(computeJpyPer1MOut({ gpuW: 15, cpuW: 20, decodeTokS: 0 }).jpyPer1MOut, null);
  });

  it('samples mocked VSB telemetry via poller', async () => {
    const poller = createHwinfoPoller({
      readVsbFn: async () => ({ tMemC: 88, consecutiveAmberSessions: 3, gpuW: 140, cpuW: 25, decodeTokS: 143.7 }),
    });
    const snap = await poller.sample();
    assert.equal(snap.ok, true);
    assert.equal(snap.tmem.action, 'switch_summer_cool');
    assert.equal(snap.power.jpyPer1MOut, 13.32);
  });
});

describe('env-fingerprint: selective cache quarantine', () => {
  const base = { rocmVersion: '10.2.0', adrenalinVersion: '26.11.2', modelHash: 'sha256:q4', pleHash: 'sha256:ple', gpuArch: 'gfx1101' };

  it('quarantines kernel caches on driver/ROCm change and prompt caches on model/PLE change', () => {
    const fp1 = computeEnvFingerprint(base);
    assert.match(fp1.fingerprint, /^[0-9a-f]{64}$/);
    assert.deepEqual(diffEnvFingerprint(fp1, base).quarantineTargets, []);
    assert.deepEqual(diffEnvFingerprint(fp1, { ...base, rocmVersion: '10.2.1' }).quarantineTargets, ['hipblaslt_cache', 'miopen_cache']);
    assert.deepEqual(diffEnvFingerprint(fp1, { ...base, modelHash: 'sha256:q4v2' }).quarantineTargets, ['prompt_cache', 'strata_snap']);
  });
});
