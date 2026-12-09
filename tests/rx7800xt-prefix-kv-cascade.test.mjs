import test from 'node:test';
import assert from 'node:assert/strict';

import {
  KV_TIERS,
  CODECS,
  RX7800XT_DEFAULTS,
  GIB,
  computeCanonicalPrefixHash,
  estimateKvBytes,
  createPrefixKvCascade,
} from '../app/host/server/rx7800xt/prefix-kv-cascade.mjs';

function makePrefixTokens(seed, length = 32) {
  const tokens = new Array(length);
  for (let i = 0; i < length; i += 1) {
    tokens[i] = seed * 1000 + i + 1;
  }
  return tokens;
}

test('Tier 0 -> Tier 1 transcode saves ~42% KV RAM while preserving 100% logical prefix hash (0 cache busts)', () => {
  const cascade = createPrefixKvCascade({ baseRamGiB: 4.0 });
  const tokens = makePrefixTokens(1, 64);
  const expectedHash = computeCanonicalPrefixHash(tokens);

  // 512K context = 524,288 tokens => 6.00 GiB in Tier 0 (k8v4)
  const admit = cascade.admitSession({
    sessionId: 'chat-alpha',
    prefixTokens: tokens,
    tokenCount: 524288,
    active: true,
  });

  assert.equal(admit.admitted, true);
  assert.equal(admit.session.physicalTier, KV_TIERS.TIER0_HOT_K8V4);
  assert.equal(admit.session.logicalPrefixHash, expectedHash);
  assert.equal(admit.session.physicalKvBytes, 6 * GIB);

  // Mark inactive so it becomes warm and eligible for Tier 1 in-place transcode
  cascade.setSessionActive('chat-alpha', false);
  const transcode = cascade.demoteSessionToTier1('chat-alpha', { warmCodec: 'BLOCK_GTQ_3_5B' });

  // Exact savings: 1 - (7 / 12) = 41.67% (~42%)
  assert.ok(
    transcode.savingsRatio >= 0.41 && transcode.savingsRatio <= 0.43,
    `Expected ~42% savings, got ${(transcode.savingsRatio * 100).toFixed(2)}%`
  );
  assert.equal(transcode.logicalPrefixHash, expectedHash);
  assert.equal(transcode.cacheBusted, false);
  assert.equal(transcode.newTier, KV_TIERS.TIER1_WARM_BLOCK_GTQ);
  assert.equal(transcode.codec, CODECS.BLOCK_GTQ_3_5B.id);

  // Logical prefix lookup still matches 100% with 0 cache busts
  const lookup = cascade.lookupPrefix(tokens, { isDecode: true });
  assert.equal(lookup.hit, true);
  assert.equal(lookup.exactHashMatch, true);
  assert.equal(lookup.logicalPrefixHash, expectedHash);
  assert.equal(lookup.cacheBust, false);
  assert.equal(lookup.ssdReadsDuringDecode, 0);
  assert.equal(lookup.matchedSessions[0].physicalTier, KV_TIERS.TIER1_WARM_BLOCK_GTQ);

  // Promote back to Tier 0 on reactivation -> exact same hash, 0 cache busts
  const reactivate = cascade.setSessionActive('chat-alpha', true);
  assert.equal(reactivate.promoted, true);
  assert.equal(reactivate.exactHashMatch, true);
  assert.equal(reactivate.cacheBusted, false);
  assert.equal(reactivate.ssdReadsDuringDecode, 0);
  assert.equal(reactivate.session.physicalTier, KV_TIERS.TIER0_HOT_K8V4);

  const metrics = cascade.getMetrics();
  assert.equal(metrics.cacheBusts, 0);
  assert.equal(metrics.tier1Transcodes, 1);
  assert.equal(metrics.tier0Promotions, 1);
  assert.equal(metrics.zeroSsdInvariantHeld, true);

  // Also verify Octave K3V4 codec achieves ~42% savings with identical hash preservation
  cascade.setSessionActive('chat-alpha', false);
  const octave = cascade.demoteSessionToTier1('chat-alpha', { warmCodec: 'OCTAVE_K3V4' });
  assert.equal(octave.codec, CODECS.OCTAVE_K3V4.id);
  assert.ok(octave.savingsRatio >= 0.41 && octave.savingsRatio <= 0.43);
  assert.equal(octave.logicalPrefixHash, expectedHash);
});

test('Multi-chat 512K pressure triggers deterministic Tier 0 -> Tier 1 -> Tier 2 cascade keeping RAM <= 24.50 GiB and active session untouched', () => {
  function runWorkload() {
    const cascade = createPrefixKvCascade({
      baseRamGiB: 4.0,
      hysteresisLowGiB: 22.5,
      hysteresisHighGiB: 24.0,
      admissionCapGiB: 24.5,
      hardCapGiB: 25.5,
      minFreeRamGiB: 6.5,
    });

    const tokensBySession = new Map();
    const sessionIds = ['chat-1', 'chat-2', 'chat-3', 'chat-4', 'chat-5', 'chat-6'];

    for (let i = 0; i < sessionIds.length; i += 1) {
      const id = sessionIds[i];
      // Deactivate previous active session when user switches chats
      if (i > 0) {
        cascade.setSessionActive(sessionIds[i - 1], false);
      }
      const tokens = makePrefixTokens(i + 10, 48);
      tokensBySession.set(id, tokens);

      const res = cascade.admitSession({
        sessionId: id,
        prefixTokens: tokens,
        tokenCount: 524288, // 512K = 6.00 GiB in Tier 0
        active: true,
      });

      assert.equal(res.admitted, true, `Session ${id} should be admitted via cascade`);
      assert.equal(res.cacheBusted, false);

      const m = cascade.getMetrics();
      assert.ok(m.totalRamGiB <= 24.5, `RAM exceeded admission cap (24.50 GiB): ${m.totalRamGiB.toFixed(3)} GiB`);
      assert.ok(m.totalRamGiB <= 25.5, `RAM exceeded hard cap (25.50 GiB): ${m.totalRamGiB.toFixed(3)} GiB`);
      assert.ok(m.freeRamGiB >= 6.5 - 1e-6, `Free RAM dropped below 6.50 GiB: ${m.freeRamGiB.toFixed(3)} GiB`);
      assert.equal(m.withinAdmissionCap, true);
      assert.equal(m.withinHardCap, true);
      assert.equal(m.freeRamInvariantHeld, true);
      assert.equal(m.zeroSsdInvariantHeld, true);
      assert.equal(m.cacheBusts, 0);

      // Active session must remain untouched in Tier 0 Hot k8v4
      const activeSession = cascade.getSession(id);
      assert.equal(activeSession.active, true);
      assert.equal(activeSession.physicalTier, KV_TIERS.TIER0_HOT_K8V4);
      assert.equal(activeSession.physicalKvBytes, 6 * GIB);
    }

    const finalMetrics = cascade.getMetrics();
    assert.ok(finalMetrics.tier1Transcodes > 0, 'Expected Tier 0 -> Tier 1 transcodes under 512K pressure');
    assert.ok(finalMetrics.tier2KvzipPrunes > 0, 'Expected Tier 1 -> Tier 2 KVzip cold-boundary prunes under 512K pressure');
    assert.equal(finalMetrics.tierCounts[KV_TIERS.TIER0_HOT_K8V4], 1, 'Only the active session should remain in Tier 0');
    assert.equal(finalMetrics.ssdReadsDuringDecode, 0);
    assert.equal(finalMetrics.ssdBytesWritten, 0);

    // Every retained session (across Tier 0, Tier 1, Tier 2) preserves 100% logical prefix hash match
    for (const s of cascade.listSessions()) {
      const tokens = tokensBySession.get(s.sessionId);
      const lookup = cascade.lookupPrefix(tokens, { isDecode: true });
      assert.equal(lookup.hit, true);
      assert.equal(lookup.exactHashMatch, true);
      assert.equal(lookup.cacheBust, false);
    }

    return {
      sessions: cascade.listSessions().map((s) => ({
        id: s.sessionId,
        tier: s.physicalTier,
        bytes: s.physicalKvBytes,
        hash: s.logicalPrefixHash,
      })),
      totalRamGiB: finalMetrics.totalRamGiB,
      tierCounts: finalMetrics.tierCounts,
    };
  }

  const runA = runWorkload();
  const runB = runWorkload();
  assert.deepEqual(runA, runB, 'Cascade decisions must be 100% deterministic');
});

test('KVzip cold-boundary retention and 2-hit .strata-snap cross-session promotion filter', () => {
  const cascade = createPrefixKvCascade({ baseRamGiB: 2.0, snapTwoHitThreshold: 2 });
  const tokens = makePrefixTokens(77, 16);

  cascade.admitSession({
    sessionId: 'cold-chat',
    prefixTokens: tokens,
    tokenCount: 524288,
    active: false,
  });

  // 1st hit was at admission; demote to Tier 2 with explicit query-agnostic importance scores
  const scores = [0.1, 0.95, 0.2, 0.88, 0.05, 0.77, 0.3, 0.65, 0.15, 0.99];
  const demote = cascade.demoteSessionToTier2('cold-chat', {
    retentionRatio: 0.3,
    importanceScores: scores,
  });

  assert.equal(demote.newTier, KV_TIERS.TIER2_COLD_KVZIP_SNAP);
  assert.equal(demote.kvzip.queryAgnostic, true);
  assert.equal(demote.kvzip.retainedCount, 3);
  assert.deepEqual(demote.kvzip.retainedIndices, [1, 3, 9]);
  assert.equal(demote.snapPromoted, false, '1-hit prefix must NOT be promoted to .strata-snap');
  assert.equal(demote.ssdBytesWritten, 0);

  // 2nd cross-session lookup triggers 2-hit filter promotion
  const secondLookup = cascade.lookupPrefix(tokens, { sessionId: 'other-chat', isDecode: true });
  assert.equal(secondLookup.hit, true);
  assert.equal(secondLookup.hitCount, 2);
  assert.equal(secondLookup.snapPromoted, true);
  assert.equal(secondLookup.ssdReadsDuringDecode, 0);

  const metrics = cascade.getMetrics();
  assert.equal(metrics.snapTwoHitPromotions, 1);
  assert.equal(metrics.zeroSsdInvariantHeld, true);
});

test('STRATA_PREFIX_STRICT=1 rejects past-turn mutation while allowing monotonic prefix extension', () => {
  const cascade = createPrefixKvCascade({ strictPrefixMode: true });
  const baseTokens = [10, 20, 30, 40];

  cascade.admitSession({
    sessionId: 'strict-chat',
    prefixTokens: baseTokens,
    tokenCount: 4096,
    active: true,
  });

  // Monotonic extension succeeds
  const extended = cascade.admitSession({
    sessionId: 'strict-chat',
    prefixTokens: [10, 20, 30, 40, 50, 60],
    tokenCount: 6144,
    active: true,
  });
  assert.equal(extended.admitted, true);
  assert.equal(extended.updated, true);

  // Mutating an earlier token fails closed
  assert.throws(
    () =>
      cascade.admitSession({
        sessionId: 'strict-chat',
        prefixTokens: [10, 999, 30, 40, 50, 60],
        tokenCount: 6144,
        active: true,
      }),
    /STRATA_PREFIX_STRICT violation/
  );
  assert.equal(cascade.getMetrics().strictPrefixRejections, 1);
});

test('NaN, Infinity, negative inputs, invalid configs, and active-session demotions fail closed', () => {
  // Invalid constructor options
  for (const bad of [NaN, Infinity, -Infinity, -1, 0]) {
    assert.throws(() => createPrefixKvCascade({ admissionCapGiB: bad }), RangeError);
    assert.throws(() => createPrefixKvCascade({ maxSessions: bad }), RangeError);
  }
  assert.throws(() => createPrefixKvCascade({ baseRamGiB: -0.1 }), RangeError);
  assert.throws(() => createPrefixKvCascade({ baseRamGiB: NaN }), RangeError);
  assert.throws(() => createPrefixKvCascade({ hysteresisLowGiB: 24.0, hysteresisHighGiB: 22.5 }), RangeError);
  assert.throws(() => createPrefixKvCascade({ zeroSsd: false }), RangeError);
  assert.throws(() => createPrefixKvCascade({ warmCodec: 'INVALID_CODEC' }), RangeError);

  // Invalid hash & estimate inputs
  assert.throws(() => computeCanonicalPrefixHash([]), TypeError);
  assert.throws(() => computeCanonicalPrefixHash([1, NaN, 3]), RangeError);
  assert.throws(() => computeCanonicalPrefixHash([1, -5, 3]), RangeError);
  assert.throws(() => computeCanonicalPrefixHash([1, Infinity]), RangeError);
  assert.throws(() => estimateKvBytes({ tokenCount: NaN }), RangeError);
  assert.throws(() => estimateKvBytes({ tokenCount: -100 }), RangeError);
  assert.throws(() => estimateKvBytes({ k8v4Bytes: Infinity }), RangeError);
  assert.throws(() => estimateKvBytes({ k8v4Bytes: -1 }), RangeError);

  const cascade = createPrefixKvCascade({ baseRamGiB: 4.0 });

  // Invalid admitSession inputs
  for (const bad of [NaN, Infinity, -Infinity, -50, 0]) {
    assert.throws(
      () =>
        cascade.admitSession({
          sessionId: 'bad-tok',
          prefixTokens: [1, 2, 3],
          tokenCount: bad,
        }),
      RangeError
    );
    assert.throws(
      () =>
        cascade.admitSession({
          sessionId: 'bad-bytes',
          prefixTokens: [1, 2, 3],
          tokenCount: 100,
          k8v4Bytes: bad,
        }),
      RangeError
    );
  }

  // Active session cannot be demoted
  cascade.admitSession({
    sessionId: 'active-chat',
    prefixTokens: [1, 2, 3, 4],
    tokenCount: 16384,
    active: true,
  });
  assert.throws(() => cascade.demoteSessionToTier1('active-chat'), /Cannot demote active session/);
  assert.throws(() => cascade.demoteSessionToTier2('active-chat'), /Cannot demote active session/);

  // Oversized single session exceeding 24.50 GiB admission cap fails closed without mutating state
  const oversized = cascade.admitSession({
    sessionId: 'huge-chat',
    prefixTokens: [9, 8, 7],
    tokenCount: 1024,
    k8v4Bytes: 22 * GIB, // 4 GiB base + 22 GiB = 26 GiB > 24.50 GiB cap
    active: true,
  });
  assert.equal(oversized.admitted, false);
  assert.equal(oversized.reason, 'RAM_ADMISSION_CAP_EXCEEDED');
  assert.equal(cascade.getSession('huge-chat'), null);
  assert.equal(cascade.getMetrics().admissionRejections, 1);
});

test('Bounded LRU session table and prefix history cap prevent unbounded memory leaks', () => {
  const maxSessions = 8;
  const maxPrefixHistory = 12;
  const cascade = createPrefixKvCascade({
    baseRamGiB: 2.0,
    maxSessions,
    maxPrefixHistory,
  });

  // Pin 1 active session
  cascade.admitSession({
    sessionId: 'pinned-active',
    prefixTokens: makePrefixTokens(999, 12),
    tokenCount: 8192,
    active: true,
  });

  // Stream 40 inactive sessions through the bounded LRU table
  for (let i = 0; i < 40; i += 1) {
    const res = cascade.admitSession({
      sessionId: `stream-${i}`,
      prefixTokens: makePrefixTokens(i + 1, 12),
      tokenCount: 8192,
      active: false,
    });
    assert.equal(res.admitted, true);

    const m = cascade.getMetrics();
    assert.ok(m.sessionCount <= maxSessions, `Session count exceeded LRU cap: ${m.sessionCount}`);
    assert.ok(m.prefixHistorySize <= maxPrefixHistory, `Prefix history exceeded cap: ${m.prefixHistorySize}`);
  }

  // Active session survived all 40 admissions; oldest inactive sessions were evicted in LRU order
  assert.notEqual(cascade.getSession('pinned-active'), null);
  assert.equal(cascade.getSession('stream-0'), null);
  assert.equal(cascade.getSession('stream-32'), null);
  assert.notEqual(cascade.getSession('stream-39'), null);

  const finalMetrics = cascade.getMetrics();
  assert.equal(finalMetrics.sessionCount, maxSessions);
  assert.equal(finalMetrics.prefixHistorySize, maxPrefixHistory);
  assert.equal(finalMetrics.lruEvictions, 33); // 1 active + 40 inactive - 8 max = 33 evictions
  assert.equal(finalMetrics.zeroSsdInvariantHeld, true);
  assert.equal(RX7800XT_DEFAULTS.hardCapGiB, 25.5);
});
