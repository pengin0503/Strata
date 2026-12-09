import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import {
  VISION_IDLE_UNLOAD_MS,
  GARBAGE_RATIO_THRESHOLD,
  MAX_OCR_TEXT_CHARS,
  AMD_HIP_VISION_GUARD_REASON,
  STRATA_VISION_BACKENDS,
  cleanWinRtOcrJapanese,
  computeGarbageRatio,
  stripNativeStrataVisionArgs,
  evaluateStrataNativeVisionPolicy,
  buildNoVisionRetryPlan,
  routeVisionRequest,
  createVisionRouter,
} from '../app/host/server/rx7800xt/vision-router.mjs';
import {
  MAX_DOCS_QUERY_CHARS,
  InMemoryDocsIndex,
  sanitizeFts5Query,
  toSqliteReadOnlyUri,
} from '../app/host/server/rx7800xt/docs-pack.mjs';

describe('vision-router: WinRT CJK OCR cleanup, routing & 120s idle unload', () => {
  it('cleans WinRT CJK spaces while preserving ASCII/code spaces', () => {
    assert.equal(cleanWinRtOcrJapanese('エ ラ ー が 発 生 し ま し た 。'), 'エラーが発生しました。');
    assert.equal(cleanWinRtOcrJapanese('RX 7800 XT の VRAM 使 用 量 は 12.4 GB で す 。'), 'RX 7800 XT の VRAM 使用量は 12.4 GB です。');
    assert.equal(cleanWinRtOcrJapanese('0x80070005 ACCESS_DENIED 1024 MiB'), '0x80070005 ACCESS_DENIED 1024 MiB');
  });

  it('routes clean text dialogs to Tier-0 OCR and game UI / garbled text to Mode-A CPU Vision (0 MiB VRAM)', () => {
    assert.equal(computeGarbageRatio('正常テキスト'), 0);
    assert.ok(computeGarbageRatio('ab\uFFFD\uFFFD') >= GARBAGE_RATIO_THRESHOLD);

    const t0 = routeVisionRequest({ hint: 'hwinfo', ocrText: 'GPU 温 度 ： 62.5 C' });
    assert.equal(t0.route, 'tier0_winrt_ocr');
    assert.equal(t0.gpu, false);
    assert.equal(t0.vramMib, 0);
    assert.equal(t0.nativeVision.enabled, false);
    assert.equal(t0.nativeVision.reason, AMD_HIP_VISION_GUARD_REASON);

    const ma = routeVisionRequest({ hint: 'rimworld', ocrText: 'コ ロ ニ ー 状 態 良 好' });
    assert.equal(ma.route, 'mode_a_cpu_vision');
    assert.equal(ma.vramMib, 0);
    assert.equal(ma.detectedLabelsPrefix, '[Detected Labels]\nコロニー状態良好');
    assert.equal(ma.nativeVision.enabled, false);
    assert.equal(ma.nativeVision.reason, AMD_HIP_VISION_GUARD_REASON);
  });

  it('lazy-loads Mode-A only on demand and auto-unloads after 120s idle', () => {
    let now = 10_000;
    const router = createVisionRouter({ idleUnloadMs: VISION_IDLE_UNLOAD_MS, nowFn: () => now });
    assert.equal(router.getStatus().nativeVisionPolicy.nativeVisionAllowed, false);
    assert.equal(router.getStatus().nativeVisionPolicy.reason, AMD_HIP_VISION_GUARD_REASON);

    router.route({ hint: 'terminal', ocrText: 'build ok' });
    assert.equal(router.loaded, false);
    router.route({ hint: 'minecraft', ocrText: '' });
    assert.equal(router.loaded, true);
    now += VISION_IDLE_UNLOAD_MS - 1;
    assert.equal(router.tick(), false);
    now += 1;
    assert.equal(router.tick(), true);
    assert.equal(router.loaded, false);
    assert.equal(router.route(null).loaded, true);
    router.dispose();
  });

  it('bounds oversized OCR text inputs and validates nowFn', () => {
    const oversized = 'A'.repeat(MAX_OCR_TEXT_CHARS + 500);
    assert.equal(cleanWinRtOcrJapanese(oversized).length, MAX_OCR_TEXT_CHARS);
    assert.equal(computeGarbageRatio(oversized), 0);
    assert.throws(() => createVisionRouter({ nowFn: 'invalid' }), TypeError);
  });
});

describe('vision-router: Strata v0.2.29 AMD HIP vision guardrail (455f54978f & 6ea47f11ad)', () => {
  it('pins STRATA_VISION_BACKENDS to cuda/metal only and disables hip/sycl by default', () => {
    assert.equal(STRATA_VISION_BACKENDS.cuda, true);
    assert.equal(STRATA_VISION_BACKENDS.hip, false);
    assert.equal(STRATA_VISION_BACKENDS.sycl, false);
    assert.equal(STRATA_VISION_BACKENDS.metal, true);
  });

  it('defaults AMD HIP .strata tiers to vision OFF with amd_hip_vision_reserve_eviction and strips vision CLI flags', () => {
    const savedArgs = [
      '--model', '/m/Qwen4-35B-A3B-Ultra.strata',
      '--max-ctx', '8192',
      '--vision', '/m/Qwen4-35B-A3B-Vision.strata',
      '--vision-device', 'gpu',
      '--vision-reserve-mib=0',
    ];

    for (const tier of ['compact', 'balanced', 'ultra', 'custom_tier']) {
      for (const requestedVision of ['yes', 'cpu', 'auto', 'no']) {
        const res = evaluateStrataNativeVisionPolicy({
          backend: 'hip',
          modelFormat: 'strata',
          tier,
          requestedVision,
          args: savedArgs,
        });
        assert.equal(res.nativeVisionAllowed, false);
        assert.equal(res.visionReady, false);
        assert.equal(res.overridden, false);
        assert.equal(res.reason, 'amd_hip_vision_reserve_eviction');
        assert.equal(res.fallbackRoute, 'external_zero_vram');
        assert.deepEqual(res.sanitizedArgs, ['--model', '/m/Qwen4-35B-A3B-Ultra.strata', '--max-ctx', '8192']);
      }
    }

    const rocm = evaluateStrataNativeVisionPolicy({ backend: 'rocm', modelPath: '/m/Qwen4-35B-A3B-Compact.strata' });
    assert.equal(rocm.backend, 'hip');
    assert.equal(rocm.nativeVisionAllowed, false);
    assert.equal(rocm.reason, 'amd_hip_vision_reserve_eviction');
  });

  it('allows AMD HIP native vision only when explicitly overridden or when Control supports --vision-reserve-mib on HIP', () => {
    const savedArgs = ['--model', '/m/Qwen4-35B-A3B-Compact.strata', '--vision', '/m/Vision.strata'];

    const overridden = evaluateStrataNativeVisionPolicy({
      backend: 'hip',
      tier: 'compact',
      requestedVision: 'yes',
      allowAmdHipNativeVision: true,
      args: savedArgs,
    });
    assert.equal(overridden.nativeVisionAllowed, true);
    assert.equal(overridden.reason, 'explicit_amd_hip_override');
    assert.deepEqual(overridden.sanitizedArgs, savedArgs);

    const reserveSupported = evaluateStrataNativeVisionPolicy({
      backend: 'hip',
      tier: 'ultra',
      requestedVision: 'yes',
      visionReserveMibSupported: true,
      args: savedArgs,
    });
    assert.equal(reserveSupported.nativeVisionAllowed, true);
    assert.equal(reserveSupported.reason, 'hip_vision_reserve_supported');
  });

  it('builds one-shot non-persistent no-vision retry plan when .strata launch carries --vision', () => {
    const plan = buildNoVisionRetryPlan({
      modelPath: '/m/Qwen4-35B-A3B-Compact.strata',
      args: ['--model', '/m/Qwen4-35B-A3B-Compact.strata', '--vision', '/m/Vision.strata', '--vision-device', 'gpu'],
    });
    assert.equal(plan.shouldRetry, true);
    assert.equal(plan.persistConfig, false);
    assert.deepEqual(plan.retryArgs, ['--model', '/m/Qwen4-35B-A3B-Compact.strata']);
    assert.deepEqual(stripNativeStrataVisionArgs(['--a', '1', '--vision-reserve-mib=0']), ['--a', '1']);
    assert.deepEqual(stripNativeStrataVisionArgs(['--vision', '-m', 'model.strata']), ['-m', 'model.strata']);
  });
});

describe('docs-pack: input bounds & read-only URI sanitization', () => {
  it('bounds FTS5 queries, strips null bytes, and validates read/search bounds', () => {
    const longQ = 'a'.repeat(MAX_DOCS_QUERY_CHARS + 100);
    assert.equal(sanitizeFts5Query(longQ).length, MAX_DOCS_QUERY_CHARS);
    assert.equal(sanitizeFts5Query('abc\0def'), 'abcdef');
    assert.equal(toSqliteReadOnlyUri('C:\\Strata\\packs\\a;b#1.pack.db'), 'file:/C:/Strata/packs/a%3Bb%231.pack.db?mode=ro&immutable=1');

    const idx = new InMemoryDocsIndex([{ doc_id: 'd1', pack: 'core', title: 'Test', body: 'hello world' }]);
    assert.equal(idx.read('', { pack: 'core' }), null);
    assert.equal(idx.read(null), null);
    assert.equal(idx.search('hello', null).length, 1);
  });
});
