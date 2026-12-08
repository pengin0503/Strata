import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import {
  VOICE_ONNX_SESSION_OPTIONS,
  VOICE_RAM_ESTIMATE_GIB,
  MAX_VOICE_TEXT_CHARS,
  MAX_CHUNK_CHARS,
  splitJapaneseUtteranceChunks,
  createVoiceEngine,
} from '../app/host/server/rx7800xt/voice-engine.mjs';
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

  it('splits Japanese utterances into <600ms streaming chunks and enforces input bounds', () => {
    const longSentence = 'まずローカル環境でモデルの量子化パラメータを確認し、次にVRAMの使用量とコンテキスト長の上限を計測してから、最後に音声ストリーミングの遅延を検証します。';
    const chunks = splitJapaneseUtteranceChunks(longSentence, { minChars: 12, maxChars: 48 });
    assert.equal(chunks.join(''), longSentence);
    assert.ok(chunks.length >= 2);
    for (const c of chunks) assert.ok(Array.from(c).length <= 48);

    assert.deepEqual(splitJapaneseUtteranceChunks('テスト文です。', null), ['テスト文です。']);
    const clampedChunks = splitJapaneseUtteranceChunks('あ'.repeat(600), { maxChars: 9999 });
    assert.ok(clampedChunks.every(c => Array.from(c).length <= MAX_CHUNK_CHARS));
  });

  it('handles barge-in TTS cancellation and integrates with real ram-guard.mjs', () => {
    const ramGuard = createRamGuard({ sampleRamFn: () => 18.0 });
    const engine = createVoiceEngine({ ramGuard });

    // Refused when host RAM is at hard refusal (25.2 GiB)
    const denied = engine.acquire({ ctxTokens: 64_000, ramUsedGiB: 25.2 });
    assert.equal(denied.allowed, false);
    assert.equal(engine.status().state, 'unloaded');

    // Allowed at 18.0 GiB (evicts Vision at ctx >= 512K via step 4 mutex)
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

  it('enforces utterance_too_long bound, idle timeout, and finishSpeaking/transition guards', () => {
    let now = 50_000;
    const transitions = [];
    const engine = createVoiceEngine({
      idleUnloadMs: 120_000,
      nowFn: () => now,
      onStateChange: (ev) => transitions.push(`${ev.from}->${ev.to}`),
    });

    assert.equal(engine.acquire(null).ok, true);
    const tooLong = engine.startSpeaking('あ'.repeat(MAX_VOICE_TEXT_CHARS + 1));
    assert.equal(tooLong.ok, false);
    assert.equal(tooLong.reason, 'utterance_too_long');

    const sp = engine.startSpeaking('こんにちは。');
    assert.equal(sp.ok, true);
    assert.equal(engine.finishSpeaking(sp.utteranceId + 99).reason, 'utterance_id_mismatch');
    assert.equal(engine.finishSpeaking(sp.utteranceId).state, 'idle');

    now += 119_999;
    assert.equal(engine.checkIdleTimeout().unloaded, false);
    now += 1;
    const idleOut = engine.checkIdleTimeout();
    assert.equal(idleOut.unloaded, true);
    assert.equal(idleOut.state, 'unloaded');
    assert.deepEqual(transitions, ['unloaded->idle', 'idle->speaking', 'speaking->idle', 'idle->unloaded']);
    assert.throws(() => createVoiceEngine({ nowFn: null }), TypeError);
  });
});
