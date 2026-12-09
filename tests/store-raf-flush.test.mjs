import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

function createQueueCoalescer({ onDelta, onReasoning, raf, cancelRaf }) {
  const waiting = [];
  let cancelScheduled = null;
  let hasFlushedFirst = false;
  let lastKind = null;

  const flushWaiting = () => {
    if (cancelScheduled !== null) {
      const cancel = cancelScheduled;
      cancelScheduled = null;
      cancel();
    }
    for (const [kind, text] of waiting.splice(0)) {
      if (kind === 'delta') onDelta(text);
      else onReasoning(text);
    }
  };

  const scheduleFlush = () => {
    if (cancelScheduled !== null) return;
    if (typeof raf === 'function') {
      const id = raf(() => { cancelScheduled = null; flushWaiting(); });
      cancelScheduled = () => { if (typeof cancelRaf === 'function') cancelRaf(id); };
    } else {
      const id = setTimeout(() => { cancelScheduled = null; flushWaiting(); }, 32);
      cancelScheduled = () => clearTimeout(id);
    }
  };

  const queueText = (kind, text) => {
    if (!text) return;
    const last = waiting[waiting.length - 1];
    if (last && last[0] === kind) last[1] += text;
    else waiting.push([kind, text]);
    const leading = !hasFlushedFirst || (lastKind === 'reasoning' && kind === 'delta');
    hasFlushedFirst = true;
    lastKind = kind;
    if (leading) flushWaiting();
    else scheduleFlush();
  };

  return { queueText, flushWaiting };
}

describe('store.ts rAF leading-edge coalescing', () => {
  it('flushes first token and reasoning->delta transition synchronously, coalescing subsequent tokens on rAF', () => {
    const events = [];
    const frames = [];
    const q = createQueueCoalescer({
      onReasoning: t => events.push(['reasoning', t]),
      onDelta: t => events.push(['delta', t]),
      raf: cb => { frames.push(cb); return frames.length; },
      cancelRaf: () => {},
    });

    q.queueText('reasoning', '考え中');
    assert.deepEqual(events, [['reasoning', '考え中']]); // leading-edge synchronous!

    q.queueText('reasoning', '…1');
    q.queueText('reasoning', '…2');
    assert.equal(events.length, 1); // coalesced until rAF
    assert.equal(frames.length, 1);

    // reasoning -> delta boundary flushes immediately (cancelling pending rAF)
    q.queueText('delta', '答え');
    assert.deepEqual(events, [
      ['reasoning', '考え中'],
      ['reasoning', '…1…2'],
      ['delta', '答え'],
    ]);

    q.queueText('delta', 'です');
    q.queueText('delta', '。');
    assert.equal(events.length, 3);
    frames[frames.length - 1]();
    assert.deepEqual(events[3], ['delta', 'です。']);
  });
});
