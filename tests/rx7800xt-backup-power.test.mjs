import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import { MAX_BACKUP_BYTES, POWER_THRESHOLDS_MS, planPortableBackup, verifyBackupManifest, createPowerSaver } from '../app/host/server/rx7800xt/backup-power.mjs';
import {
  DEFAULT_JPY_PER_KWH,
  computeJpyPer1MOut,
  computeTokPerJoule,
  computeSessionJpyDelta,
  evaluateTmemLadder,
  evaluateTjunctionStatus,
  pickAmdGpuTempC,
  normalizeTelemetrySnapshot,
  createHwinfoPoller,
} from '../app/host/server/rx7800xt/hwinfo-vsb.mjs';

const MiB = 1024 * 1024;

describe('backup-power: <20 MiB portable backup & 2-stage power saver', () => {
  it('excludes secrets/GGUF and selects by priority within 20 MiB', () => {
    assert.equal(MAX_BACKUP_BYTES, 20 * MiB);
    const plan = planPortableBackup([
      { path: '.env', sizeBytes: 256, category: 'settings' },
      { path: 'models/qwen4.gguf', sizeBytes: 8 * MiB, category: 'memory' },
      { path: 'settings/ui.json', sizeBytes: 4 * MiB, category: 'settings' },
      { path: 'bench/ledger.jsonl', sizeBytes: 5 * MiB, category: 'bench_ledger' },
      { path: 'memory/facts.json', sizeBytes: 6 * MiB, category: 'memory' },
      { path: 'skills/rx.md', sizeBytes: 5 * MiB, category: 'skills' },
      { path: 'profiles/default.json', sizeBytes: 4 * MiB, category: 'profiles', sha256: 'abc123' },
    ]);
    assert.equal(plan.ok, true);
    assert.equal(plan.totalBytes, 20 * MiB);
    assert.deepEqual(plan.included.map(e => e.category), ['profiles', 'skills', 'memory', 'bench_ledger']);
    const verifyOk = verifyBackupManifest({ included: [plan.included[0]] }, { 'profiles/default.json': 'ABC123' });
    assert.equal(verifyOk.ok, true);
    const verifyBad = verifyBackupManifest({ included: [plan.included[0]] }, { 'profiles/default.json': 'deadbeef' });
    assert.equal(verifyBad.ok, false);
    assert.equal(verifyBad.mismatched.length, 1);
  });

  it('rejects path traversal, null bytes, extra secret/model patterns, and invalid manifest entries', () => {
    const plan = planPortableBackup([
      { path: '../../.env', sizeBytes: 128, category: 'settings' },
      { path: 'profiles/../escape.json', sizeBytes: 128, category: 'profiles' },
      { path: 'profiles/bad\0.json', sizeBytes: 128, category: 'profiles' },
      { path: 'ssh/id_ed25519', sizeBytes: 512, category: 'settings' },
      { path: 'certs/client.p12', sizeBytes: 512, category: 'settings' },
      { path: 'config/api_key.json', sizeBytes: 256, category: 'settings' },
      { path: 'weights/model.safetensors', sizeBytes: 1024, category: 'memory' },
      { path: 'packs/rocm.pack.db', sizeBytes: 1024, category: 'memory' },
      { path: 'profiles/valid.json', sizeBytes: 512, category: 'profiles', sha256: 'ff00' },
      { path: 'profiles/valid.json', sizeBytes: 512, category: 'profiles' },
    ]);
    assert.equal(plan.ok, true);
    assert.equal(plan.included.length, 1);
    assert.equal(plan.included[0].path, 'profiles/valid.json');
    const reasons = Object.fromEntries(plan.excluded.map(e => [e.path, e.reason]));
    assert.equal(reasons['../../.env'], 'invalid_entry');
    assert.equal(reasons['profiles/../escape.json'], 'invalid_entry');
    assert.equal(reasons['profiles/bad\0.json'], 'invalid_entry');
    assert.equal(reasons['ssh/id_ed25519'], 'sensitive_pattern');
    assert.equal(reasons['certs/client.p12'], 'sensitive_pattern');
    assert.equal(reasons['config/api_key.json'], 'sensitive_pattern');
    assert.equal(reasons['weights/model.safetensors'], 'large_model_or_cache');
    assert.equal(reasons['packs/rocm.pack.db'], 'large_model_or_cache');

    const mapVerify = verifyBackupManifest(
      { included: [{ path: 'profiles/valid.json', sha256: 'FF00' }, { path: '' }] },
      new Map([['profiles/valid.json', ' ff00 ']]),
    );
    assert.equal(mapVerify.ok, false);
    assert.deepEqual(mapVerify.missing, ['']);
    assert.equal(mapVerify.mismatched.length, 0);
  });

  it('transitions active (222W) -> unload_model (14W @15m) -> allow_sleep (4W @30m) and protects active streams', () => {
    let now = 1_700_000_000_000;
    const saver = createPowerSaver({ nowFn: () => now });
    assert.equal(saver.evaluate().stage, 'active');
    now += POWER_THRESHOLDS_MS.IDLE_UNLOAD_MS;
    assert.deepEqual(saver.evaluate(), { stage: 'unload_model', idleMs: 15 * 60_000, estimatedWatts: 14 });
    saver.recordActivity('tailscale_v1');
    assert.equal(saver.evaluate().stage, 'active');
    saver.setActiveStream(true);
    now += 120 * 60_000;
    assert.equal(saver.evaluate().stage, 'active');
    saver.setActiveStream(false);
    now += POWER_THRESHOLDS_MS.IDLE_SLEEP_MS;
    assert.deepEqual(saver.evaluate(), { stage: 'allow_sleep', idleMs: 30 * 60_000, estimatedWatts: 4 });

    assert.throws(() => saver.recordActivity('unknown_source'), RangeError);
    assert.throws(() => saver.recordActivity('local', Number.NaN), RangeError);
    assert.throws(() => saver.evaluate(Number.POSITIVE_INFINITY), RangeError);
  });
});

describe('hwinfo-vsb: 31 JPY/kWh electricity, tok/J & #7198 junction-first temp', () => {
  it('computes 31 JPY/kWh wall cost, tok/J efficiency, and rejects negative power bounds', () => {
    assert.equal(DEFAULT_JPY_PER_KWH, 31);
    const res = computeJpyPer1MOut({ gpuW: 140, cpuW: 25, decodeTokS: 143.7 });
    assert.equal(res.wallW, 222.22);
    assert.equal(res.jpyPer1MOut, 13.32);
    assert.equal(res.tokPerJ, 0.6467);
    assert.equal(computeTokPerJoule({ decodeTokS: 143.7, watts: 222.222222 }), 0.6467);
    assert.equal(computeTokPerJoule({ decodeTokS: 0, watts: 222 }), null);

    assert.throws(() => computeJpyPer1MOut({ gpuW: -1, cpuW: 20, decodeTokS: 100 }), RangeError);
    assert.throws(() => computeJpyPer1MOut({ gpuW: 140, cpuW: -5, decodeTokS: 100 }), RangeError);
    assert.equal(computeSessionJpyDelta({ tbpWatts: -10, elapsedSec: 60 }), 0);
    assert.equal(computeSessionJpyDelta({ tbpWatts: 100, psuEfficiency: 0, elapsedSec: 60 }), 0);
  });

  it('enforces #7198 junction-first priority and thermal bounds across T_mem and T_junction', async () => {
    assert.equal(pickAmdGpuTempC({ junctionC: 96, hotspotC: 90, edgeC: 48, gpuC: 45 }), 96);
    assert.equal(pickAmdGpuTempC({ junctionC: 0, hotspotC: 88, edgeC: 48 }), 88);
    assert.equal(pickAmdGpuTempC({ junctionC: null, edgeC: null, gpuC: 52 }), 52);
    assert.equal(pickAmdGpuTempC({ junctionC: 200, edgeC: -1 }), null);

    assert.equal(evaluateTmemLadder(0).level, 'UNKNOWN');
    assert.equal(evaluateTmemLadder(999).level, 'UNKNOWN');
    assert.equal(evaluateTjunctionStatus(105).level, 'ORANGE');

    const snap = normalizeTelemetrySnapshot({
      t_mem_c: 82,
      t_junction_c: 112,
      t_edge_c: 55,
      gpu_temp_c: 54,
      tbp_watts: -5,
      ladder_state: 'INVALID_STATE',
    }, { source: 'hwinfo64' });
    assert.equal(snap.gpu_temp_c, 112);
    assert.equal(snap.tbp_watts, null);
    assert.equal(snap.ladder_state, 'RED');

    const poller = createHwinfoPoller({ readVsbFn: async () => null });
    const emptySnap = await poller.sample();
    assert.equal(emptySnap.ok, false);
    assert.equal(emptySnap.source, 'unavailable');
  });
});
