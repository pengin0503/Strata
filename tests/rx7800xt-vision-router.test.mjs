import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import { VISION_IDLE_UNLOAD_MS, GARBAGE_RATIO_THRESHOLD, cleanWinRtOcrJapanese, computeGarbageRatio, routeVisionRequest, createVisionRouter } from '../app/host/server/rx7800xt/vision-router.mjs';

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

    const ma = routeVisionRequest({ hint: 'rimworld', ocrText: 'コ ロ ニ ー 状 態 良 好' });
    assert.equal(ma.route, 'mode_a_cpu_vision');
    assert.equal(ma.vramMib, 0);
    assert.equal(ma.detectedLabelsPrefix, '[Detected Labels]\nコロニー状態良好');
  });

  it('lazy-loads Mode-A only on demand and auto-unloads after 120s idle', () => {
    let now = 10_000;
    const router = createVisionRouter({ idleUnloadMs: VISION_IDLE_UNLOAD_MS, nowFn: () => now });
    router.route({ hint: 'terminal', ocrText: 'build ok' });
    assert.equal(router.loaded, false);
    router.route({ hint: 'minecraft', ocrText: '' });
    assert.equal(router.loaded, true);
    now += VISION_IDLE_UNLOAD_MS - 1;
    assert.equal(router.tick(), false);
    now += 1;
    assert.equal(router.tick(), true);
    assert.equal(router.loaded, false);
    router.dispose();
  });
});
