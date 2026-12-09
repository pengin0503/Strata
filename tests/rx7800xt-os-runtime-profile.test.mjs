import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import {
  OS_RUNTIME_PROFILES,
  OS_RUNTIME_PROFILE_IDS,
  getOsRuntimeProfile,
  detectOsRuntimeProfile,
  validateRuntimeEnvForProfile,
  buildDrawerOsSummary,
} from '../app/host/server/rx7800xt/os-runtime-profile.mjs';

describe('OS_RUNTIME_PROFILES: strict separation & immutability', () => {
  it('exposes exactly the three strictly separated OS profiles and freezes table and entries', () => {
    assert.deepEqual(OS_RUNTIME_PROFILE_IDS, [
      'win11_wddm',
      'linux_rocm_display',
      'linux_rocm_headless',
    ]);
    assert.equal(Object.isFrozen(OS_RUNTIME_PROFILES), true);
    assert.equal(Object.isFrozen(OS_RUNTIME_PROFILE_IDS), true);

    for (const id of OS_RUNTIME_PROFILE_IDS) {
      assert.equal(Object.isFrozen(OS_RUNTIME_PROFILES[id]), true);
      assert.throws(() => {
        OS_RUNTIME_PROFILES[id].vramCapGiB = 99;
      }, TypeError);
    }

    assert.throws(() => {
      OS_RUNTIME_PROFILES.win11_wddm = {};
    }, TypeError);
  });

  it('defines exact win11_wddm numeric and runtime parameters', () => {
    const p = OS_RUNTIME_PROFILES.win11_wddm;
    assert.equal(p.id, 'win11_wddm');
    assert.equal(p.vramCapGiB, 14.50);
    assert.equal(p.vramCapMiB, 14848);
    assert.equal(p.ramSoftCapGiB, 24.50);
    assert.equal(p.ramHardCapGiB, 25.50);
    assert.equal(p.telemetrySource, 'hwinfo_vsb');
    assert.equal(p.hipGraphAllowed, false);
    assert.equal(p.palDisableSdma, true);
    assert.equal(p.defaultModelsDir, 'K:\\Models');
    assert.equal(p.tMemMaxC, 84);
    assert.equal(p.pptMaxW, 212);
    assert.equal(p.electricityRateJpyPerKwh, 31);
  });

  it('defines exact linux_rocm_display numeric and runtime parameters', () => {
    const p = OS_RUNTIME_PROFILES.linux_rocm_display;
    assert.equal(p.id, 'linux_rocm_display');
    assert.equal(p.vramCapGiB, 15.00);
    assert.equal(p.vramCapMiB, 15360);
    assert.equal(p.ramSoftCapGiB, 25.50);
    assert.equal(p.ramHardCapGiB, 26.50);
    assert.equal(p.telemetrySource, 'linux_sysfs_amdsmi');
    assert.equal(p.hipGraphAllowed, true);
    assert.equal(p.hipGraphDefault, false);
    assert.equal(p.palDisableSdma, false);
    assert.equal(p.defaultModelsDir, '/mnt/win_k/Models');
    assert.equal(p.tMemMaxC, 84);
    assert.equal(p.pptMaxW, 212);
    assert.equal(p.electricityRateJpyPerKwh, 31);
  });

  it('defines exact linux_rocm_headless numeric and runtime parameters', () => {
    const p = OS_RUNTIME_PROFILES.linux_rocm_headless;
    assert.equal(p.id, 'linux_rocm_headless');
    assert.equal(p.vramCapGiB, 15.50);
    assert.equal(p.vramCapMiB, 15872);
    assert.equal(p.ramSoftCapGiB, 25.50);
    assert.equal(p.ramHardCapGiB, 26.50);
    assert.equal(p.telemetrySource, 'linux_sysfs_amdsmi');
    assert.equal(p.hipGraphAllowed, true);
    assert.equal(p.hipGraphDefault, false);
    assert.equal(p.palDisableSdma, false);
    assert.equal(p.defaultModelsDir, '/mnt/win_k/Models');
    assert.equal(p.tMemMaxC, 84);
    assert.equal(p.pptMaxW, 212);
    assert.equal(p.electricityRateJpyPerKwh, 31);
  });

  it('keeps distinct references and distinct VRAM caps across all three profiles', () => {
    const { win11_wddm, linux_rocm_display, linux_rocm_headless } = OS_RUNTIME_PROFILES;
    assert.notEqual(win11_wddm, linux_rocm_display);
    assert.notEqual(win11_wddm, linux_rocm_headless);
    assert.notEqual(linux_rocm_display, linux_rocm_headless);

    assert.equal(win11_wddm.vramCapMiB < linux_rocm_display.vramCapMiB, true);
    assert.equal(linux_rocm_display.vramCapMiB < linux_rocm_headless.vramCapMiB, true);
    assert.equal(getOsRuntimeProfile('win11_wddm'), win11_wddm);
    assert.throws(() => getOsRuntimeProfile('unknown_os'), RangeError);
  });
});

describe('detectOsRuntimeProfile', () => {
  it('selects win11_wddm on win32 regardless of displayAttachedOnDgpu', () => {
    const p1 = detectOsRuntimeProfile({ platform: 'win32', displayAttachedOnDgpu: true, env: {} });
    const p2 = detectOsRuntimeProfile({ platform: 'win32', displayAttachedOnDgpu: false, env: {} });
    assert.equal(p1, OS_RUNTIME_PROFILES.win11_wddm);
    assert.equal(p2, OS_RUNTIME_PROFILES.win11_wddm);
  });

  it('selects linux_rocm_display or linux_rocm_headless based on displayAttachedOnDgpu on linux', () => {
    const displayProfile = detectOsRuntimeProfile({
      platform: 'linux',
      displayAttachedOnDgpu: true,
      env: {},
    });
    const headlessProfile = detectOsRuntimeProfile({
      platform: 'linux',
      displayAttachedOnDgpu: false,
      env: { DISPLAY: ':0' },
    });
    assert.equal(displayProfile, OS_RUNTIME_PROFILES.linux_rocm_display);
    assert.equal(headlessProfile, OS_RUNTIME_PROFILES.linux_rocm_headless);
  });

  it('infers Linux display vs headless from env when displayAttachedOnDgpu is omitted', () => {
    assert.equal(
      detectOsRuntimeProfile({ platform: 'linux', env: { DISPLAY: ':0' } }),
      OS_RUNTIME_PROFILES.linux_rocm_display,
    );
    assert.equal(
      detectOsRuntimeProfile({ platform: 'linux', env: { WAYLAND_DISPLAY: 'wayland-0' } }),
      OS_RUNTIME_PROFILES.linux_rocm_display,
    );
    assert.equal(
      detectOsRuntimeProfile({ platform: 'linux', env: {} }),
      OS_RUNTIME_PROFILES.linux_rocm_headless,
    );
    assert.equal(
      detectOsRuntimeProfile({ platform: 'linux', env: { STRATA_DGPU_DISPLAY: '1' } }),
      OS_RUNTIME_PROFILES.linux_rocm_display,
    );
    assert.equal(
      detectOsRuntimeProfile({
        platform: 'linux',
        env: { DISPLAY: ':0', STRATA_DGPU_DISPLAY: '0' },
      }),
      OS_RUNTIME_PROFILES.linux_rocm_headless,
    );
  });

  it('enforces strict OS separation on explicit STRATA_OS_PROFILE override and unsupported platforms', () => {
    assert.equal(
      detectOsRuntimeProfile({
        platform: 'linux',
        env: { STRATA_OS_PROFILE: 'linux_rocm_headless' },
      }),
      OS_RUNTIME_PROFILES.linux_rocm_headless,
    );
    assert.throws(
      () => detectOsRuntimeProfile({
        platform: 'win32',
        env: { STRATA_OS_PROFILE: 'linux_rocm_headless' },
      }),
      RangeError,
    );
    assert.throws(
      () => detectOsRuntimeProfile({
        platform: 'linux',
        env: { STRATA_OS_PROFILE: 'win11_wddm' },
      }),
      RangeError,
    );
    assert.throws(
      () => detectOsRuntimeProfile({ platform: 'darwin', env: {} }),
      RangeError,
    );
  });
});

describe('validateRuntimeEnvForProfile', () => {
  it('passes when no forbidden environment variables are active', () => {
    const cleanEnv = {
      STRATA_KV_FP8: '0',
      STRATA_HC_Q8: 'false',
      STRATA_HIP_GRAPH: '0',
      STRATA_DRIVE_TEMP: '',
    };

    for (const id of OS_RUNTIME_PROFILE_IDS) {
      const res = validateRuntimeEnvForProfile(id, cleanEnv);
      assert.equal(res.ok, true);
      assert.equal(res.profileId, id);
      assert.deepEqual(res.violations, []);
      assert.equal(Object.isFrozen(res), true);
      assert.equal(Object.isFrozen(res.violations), true);
    }
  });

  it('flags all five global forbidden environment variables on every OS profile', () => {
    const badEnv = {
      STRATA_KV_FP8: '1',
      STRATA_HC_Q8: '1',
      STRATA_DRIVE_TEMP: '1',
      GPU_MAX_HW_QUEUES: '4',
      HSA_OVERRIDE_GFX_VERSION: '11.0.0',
    };

    for (const id of OS_RUNTIME_PROFILE_IDS) {
      const res = validateRuntimeEnvForProfile(id, badEnv);
      assert.equal(res.ok, false);
      const keys = res.violations.map((v) => v.key);
      assert.deepEqual(keys, [
        'STRATA_KV_FP8',
        'STRATA_HC_Q8',
        'STRATA_DRIVE_TEMP',
        'GPU_MAX_HW_QUEUES',
        'HSA_OVERRIDE_GFX_VERSION',
      ]);
      for (const v of res.violations) {
        assert.equal(v.scope, 'all_os');
        assert.equal(Object.isFrozen(v), true);
        assert.ok(v.reasonJa.length > 0);
        assert.ok(v.reasonEn.length > 0);
      }
    }
  });

  it('forbids STRATA_HIP_GRAPH=1 only on win11_wddm while allowing it on Linux ROCm profiles', () => {
    const hipGraphEnv = { STRATA_HIP_GRAPH: '1' };

    const winRes = validateRuntimeEnvForProfile('win11_wddm', hipGraphEnv);
    assert.equal(winRes.ok, false);
    assert.equal(winRes.violations.length, 1);
    assert.equal(winRes.violations[0].key, 'STRATA_HIP_GRAPH');
    assert.equal(winRes.violations[0].scope, 'win11_wddm_only');
    assert.equal(winRes.violations[0].code, 'FORBIDDEN_FLAG_WIN11_WDDM');

    const linuxDisplayRes = validateRuntimeEnvForProfile('linux_rocm_display', hipGraphEnv);
    assert.equal(linuxDisplayRes.ok, true);
    assert.deepEqual(linuxDisplayRes.violations, []);

    const linuxHeadlessRes = validateRuntimeEnvForProfile('linux_rocm_headless', hipGraphEnv);
    assert.equal(linuxHeadlessRes.ok, true);
    assert.deepEqual(linuxHeadlessRes.violations, []);
  });

  it('throws RangeError for unknown profile IDs', () => {
    assert.throws(() => validateRuntimeEnvForProfile('macos_metal', {}), RangeError);
  });
});

describe('buildDrawerOsSummary', () => {
  it('builds a frozen bilingual summary for win11_wddm', () => {
    const summary = buildDrawerOsSummary(OS_RUNTIME_PROFILES.win11_wddm);
    assert.equal(Object.isFrozen(summary), true);
    assert.equal(Object.isFrozen(summary.items), true);
    assert.equal(summary.profileId, 'win11_wddm');
    assert.equal(summary.items.length, 5);

    assert.equal(summary.os.labelJa, 'OS名');
    assert.equal(summary.os.labelEn, 'OS');
    assert.match(summary.os.valueJa, /Windows 11/);

    assert.equal(summary.vramCap.labelJa, 'VRAM上限');
    assert.equal(summary.vramCap.labelEn, 'VRAM Cap');
    assert.equal(summary.vramCap.valueJa, '14.50 GiB (14848 MiB)');
    assert.equal(summary.vramCap.valueEn, '14.50 GiB (14848 MiB)');

    assert.equal(summary.telemetrySource.labelJa, 'テレメトリソース');
    assert.equal(summary.telemetrySource.labelEn, 'Telemetry Source');
    assert.equal(summary.telemetrySource.sourceId, 'hwinfo_vsb');

    assert.equal(summary.displayOutput.labelJa, '画面出力状態');
    assert.equal(summary.displayOutput.labelEn, 'Display Output');
    assert.equal(summary.displayOutput.displayAttachedOnDgpu, true);

    assert.equal(summary.modelsPath.labelJa, 'NTFS読み取り専用モデルパス');
    assert.equal(summary.modelsPath.labelEn, 'Read-Only NTFS Models Path');
    assert.equal(summary.modelsPath.path, 'K:\\Models');
    assert.equal(summary.modelsPath.readOnly, true);
  });

  it('builds distinct bilingual summaries for linux_rocm_display and linux_rocm_headless', () => {
    const displaySummary = buildDrawerOsSummary(OS_RUNTIME_PROFILES.linux_rocm_display);
    const headlessSummary = buildDrawerOsSummary(OS_RUNTIME_PROFILES.linux_rocm_headless);

    assert.equal(displaySummary.vramCap.valueEn, '15.00 GiB (15360 MiB)');
    assert.equal(displaySummary.telemetrySource.sourceId, 'linux_sysfs_amdsmi');
    assert.equal(displaySummary.displayOutput.displayAttachedOnDgpu, true);
    assert.equal(displaySummary.modelsPath.path, '/mnt/win_k/Models');
    assert.equal(displaySummary.modelsPath.readOnly, true);

    assert.equal(headlessSummary.vramCap.valueEn, '15.50 GiB (15872 MiB)');
    assert.equal(headlessSummary.telemetrySource.sourceId, 'linux_sysfs_amdsmi');
    assert.equal(headlessSummary.displayOutput.displayAttachedOnDgpu, false);
    assert.equal(headlessSummary.modelsPath.path, '/mnt/win_k/Models');
    assert.equal(headlessSummary.modelsPath.readOnly, true);
    assert.match(headlessSummary.displayOutput.valueJa, /ヘッドレス/);
    assert.match(headlessSummary.displayOutput.valueEn, /Headless/);
  });

  it('accepts profileId string and rejects invalid inputs', () => {
    const summary = buildDrawerOsSummary('linux_rocm_headless');
    assert.equal(summary.profileId, 'linux_rocm_headless');
    assert.throws(() => buildDrawerOsSummary('invalid'), RangeError);
    assert.throws(() => buildDrawerOsSummary(null), RangeError);
  });
});
