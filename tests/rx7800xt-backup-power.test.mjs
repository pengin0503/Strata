import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import { MAX_BACKUP_BYTES, POWER_THRESHOLDS_MS, planPortableBackup, verifyBackupManifest, createPowerSaver } from '../app/host/server/rx7800xt/backup-power.mjs';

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
  });
});
