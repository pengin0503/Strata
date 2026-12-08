import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import { VOICE_ONNX_SESSION_OPTIONS, VOICE_RAM_ESTIMATE_GIB, splitJapaneseUtteranceChunks, createVoiceEngine } from '../app/host/server/rx7800xt/voice-engine.mjs';
import { createRamGuard } from '../app/host/server/rx7800xt/ram-guard.mjs';

describe('voice-engine: ONNX leak guard, Japanese chunking, barge-in & ram-guard integration', () => {
  it('enforces VOICEVOX#1691 ONNX CPU leak guard options', () => {
    assert.deepEqual(VOICE_ONNX_SESSION_OPTIONS, {
      intraOpNumThreads: 4,
      interOpNumThreads: 1,
      enableCpuMemArena: false,
      enableMemPattern: false,
      executionProviders: ['cpu'],
    });
    assert.equal(VOICE_RAM_ESTIMATE_GIB, 0.68);
  });

  it('splits Japanese utterances into <600ms streaming chunks', () => {
    const longSentence = 'まずローカル環境でモデルの量子化パラメータを確認し、次にVRAMの使用量とコンテキスト長の上限を計測してから、最後に音声ストリーミングの遅延を検証します。';
    const chunks = splitJapaneseUtteranceChunks(longSentence, { minChars: 12, maxChars: 48 });
    assert.equal(chunks.join(''), longSentence);
    assert.ok(chunks.length >= 2);
    for (const c of chunks) assert.ok(Array.from(c).length <= 48);
  });

  it('handles barge-in TTS cancellation and integrates with real ram-guard.mjs', () => {
    const ramGuard = createRamGuard({ sampleRamFn: () => 18.0 });
    const engine = createVoiceEngine({ ramGuard });

    const denied = engine.acquire({ ctxTokens: 64_000, ramUsedGiB: 25.2 });
    assert.equal(denied.allowed, false);
    assert.equal(engine.status().state, 'unloaded');

    const ok = engine.acquire({
      ctxTokens: 524_288,
      ramUsedGiB: 18.0,
      workloads: [{ id: 'vis-1', kind: 'vision', ramGiB: 1.02 }],
    });
    assert.equal(ok.allowed, true);
    assert.equal(ok.decision.evictions[0].step, 4);

    engine.startListening();
    const sp = engine.startSpeaking('音声会話モードを開始します。何かお手伝いできますか？');
    assert.equal(sp.state, 'speaking');
    const bi = engine.bargeIn();
    assert.equal(bi.canceled, true);
    assert.equal(bi.state, 'listening');
    assert.equal(sp.abortSignal.aborted, true);
    engine.unload();
    assert.equal(engine.status().state, 'unloaded');
  });
});
