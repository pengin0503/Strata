import { AB_MODE_ALL_TURNS, buildAbTurnPlan, shouldRunAbTurn } from './local-rlhf-wiring.mjs';
import {
  runAdaptiveBestOfN,
  runRewardGuidedSpeculativeStep,
} from './local-rlhf-bon-rsd.mjs';

export { AB_MODE_ALL_TURNS };

export const FIXED_BASELINE_KLD_GOLD_CAP = 0.001;
export const FIXED_BASELINE_KLD_SILVER_CAP = 0.005;

export const DEFAULT_ALPHA_RLVR = 0.6;

function roundNumber(value, precision = 1e9) {
  return Math.round(value * precision) / precision;
}

function clampUnit(value, fallback) {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return fallback;
  }
  return Math.min(1, Math.max(0, value));
}

function extractResponseText(response) {
  if (typeof response === 'string') {
    return response;
  }
  if (response && typeof response === 'object') {
    if (typeof response.text === 'string') {
      return response.text;
    }
    if (typeof response.content === 'string') {
      return response.content;
    }
  }
  return String(response ?? '');
}

function normalizeRlvrResult(raw) {
  if (raw === null || raw === undefined) {
    return null;
  }
  if (typeof raw === 'number' && Number.isFinite(raw)) {
    const score = clampUnit(raw, 0);
    const passed = score >= 0.5;
    return {
      score,
      rlvrScore: score,
      passed,
      badge: passed ? 'RLVR PASS' : 'RLVR FAIL',
    };
  }
  if (typeof raw === 'object') {
    const rawScore =
      typeof raw.rlvrScore === 'number'
        ? raw.rlvrScore
        : typeof raw.score === 'number'
          ? raw.score
          : raw.passed
            ? 1.0
            : 0.0;
    const score = clampUnit(rawScore, 0);
    const passed = typeof raw.passed === 'boolean' ? raw.passed : score >= 0.5;
    const badge =
      typeof raw.badge === 'string' && raw.badge.length > 0
        ? raw.badge
        : passed
          ? 'RLVR PASS'
          : 'RLVR FAIL';
    return {
      ...raw,
      score,
      rlvrScore: score,
      passed,
      badge,
    };
  }
  return null;
}

function normalizeJaResult(raw) {
  if (raw === null || raw === undefined) {
    return null;
  }
  if (typeof raw === 'number' && Number.isFinite(raw)) {
    const score = clampUnit(raw, 0);
    return {
      score,
      jaScore: score,
      badge: `JA ${Math.round(score * 100)}%`,
    };
  }
  if (typeof raw === 'object') {
    const rawScore =
      typeof raw.jaScore === 'number'
        ? raw.jaScore
        : typeof raw.score === 'number'
          ? raw.score
          : 0;
    const score = clampUnit(rawScore, 0);
    const badge =
      typeof raw.badge === 'string' && raw.badge.length > 0
        ? raw.badge
        : `JA ${Math.round(score * 100)}%`;
    return {
      ...raw,
      score,
      jaScore: score,
      badge,
    };
  }
  return null;
}

function computeBlendedScore(alpha, rlvrResult, jaResult) {
  const hasRlvr = rlvrResult !== null;
  const hasJa = jaResult !== null;
  if (hasRlvr && hasJa) {
    return roundNumber(alpha * rlvrResult.score + (1 - alpha) * jaResult.score, 1e6);
  }
  if (hasRlvr) {
    return roundNumber(rlvrResult.score, 1e6);
  }
  if (hasJa) {
    return roundNumber(jaResult.score, 1e6);
  }
  return null;
}

export function classifyAdapterKldTier(candidateKld, fixedBaselineKld) {
  if (typeof candidateKld !== 'number' || !Number.isFinite(candidateKld)) {
    throw new TypeError('candidateKld must be a finite number');
  }
  if (
    typeof fixedBaselineKld !== 'number' ||
    !Number.isFinite(fixedBaselineKld)
  ) {
    throw new TypeError('fixedBaselineKld must be a finite number');
  }

  const deltaKld = roundNumber(candidateKld - fixedBaselineKld, 1e9);

  if (deltaKld <= FIXED_BASELINE_KLD_GOLD_CAP) {
    return {
      deltaKld,
      tier: 'GOLD_AUTO_ACCEPT',
      allowed: true,
    };
  }

  if (deltaKld <= FIXED_BASELINE_KLD_SILVER_CAP) {
    return {
      deltaKld,
      tier: 'SILVER_ACCEPTABLE',
      allowed: true,
    };
  }

  return {
    deltaKld,
    tier: 'REJECT',
    allowed: false,
  };
}

export async function orchestrateRlhfTurn({
  status,
  prompt,
  generateCandidate,
  generateBatch,
  useAdaptiveBon = false,
  pairCount = 0,
  rewardScorer,
  codeVerifier,
  jaScorer,
  weights,
  turnIndex = 0,
  baseSeed = 0,
} = {}) {
  const canUseAdaptiveBon =
    useAdaptiveBon === true &&
    status?.enabled === true &&
    typeof generateBatch === 'function';

  if (!shouldRunAbTurn(status)) {
    if (typeof generateCandidate === 'function') {
      const response = await generateCandidate({
        prompt,
        mode: 'single',
        turnIndex,
      });
      return {
        mode: 'single',
        runAb: false,
        deltaKld: 0.0,
        response,
        candidates: null,
      };
    }

    if (typeof generateBatch === 'function') {
      const offBon = await runAdaptiveBestOfN({
        status: { ...(status && typeof status === 'object' ? status : {}), enabled: false },
        prompt,
        pairCount,
        generateBatch,
      });
      return {
        mode: 'single',
        runAb: false,
        deltaKld: 0.0,
        response: offBon.winner,
        candidates: null,
      };
    }

    throw new TypeError('generateCandidate must be a function');
  }

  const alpha = clampUnit(status?.alphaRlvr, DEFAULT_ALPHA_RLVR);

  if (canUseAdaptiveBon) {
    const rlvrByIndex = new Map();
    const jaByIndex = new Map();

    const bonCodeVerifier =
      typeof codeVerifier === 'function'
        ? async (candidate, ctx) => {
            const raw = await codeVerifier(candidate, ctx);
            const norm = normalizeRlvrResult(raw);
            rlvrByIndex.set(ctx.index, norm);
            return norm ? norm.score : 0;
          }
        : undefined;

    const bonJaScorer =
      typeof jaScorer === 'function'
        ? async (candidate, ctx) => {
            const raw = await jaScorer(candidate, ctx);
            const norm = normalizeJaResult(raw);
            jaByIndex.set(ctx.index, norm);
            return norm ? norm.score : 0;
          }
        : undefined;

    const effectiveBaseSeed = Number.isFinite(status?.baseSeed)
      ? status.baseSeed
      : Number.isFinite(baseSeed) && baseSeed !== 0
        ? baseSeed
        : undefined;

    const bonStatus = {
      ...status,
      enabled: true,
      ...(effectiveBaseSeed !== undefined ? { baseSeed: effectiveBaseSeed } : {}),
    };

    const bonResult = await runAdaptiveBestOfN({
      status: bonStatus,
      prompt,
      pairCount,
      generateBatch,
      rewardScorer,
      codeVerifier: bonCodeVerifier,
      jaScorer: bonJaScorer,
      weights,
    });

    function mapBonEntryToAbCandidate(entry, label) {
      if (!entry) {
        return null;
      }
      const rlvr = rlvrByIndex.get(entry.index) ?? null;
      const jaQuality = jaByIndex.get(entry.index) ?? null;
      const text = entry.text || extractResponseText(entry.candidate);
      return {
        label,
        seed: entry.seed,
        index: entry.index,
        response: entry.candidate,
        text,
        rlvr,
        jaQuality,
        badges: {
          codeRlvr: rlvr ? rlvr.badge : null,
          jaQuality: jaQuality ? jaQuality.badge : null,
        },
        scores: entry.scores,
        rewardScore: entry.rewardScore,
        blendedScore: roundNumber(entry.rewardScore, 1e6),
      };
    }

    const candidateA = mapBonEntryToAbCandidate(bonResult.winner, 'A');
    const candidateB = mapBonEntryToAbCandidate(bonResult.runnerUp, 'B');

    const scoreA = candidateA ? candidateA.blendedScore : null;
    const scoreB = candidateB ? candidateB.blendedScore : null;
    const roundedMargin = roundNumber(bonResult.margin, 1e6);
    let recommended = null;
    if (scoreA !== null && scoreB !== null) {
      if (scoreA > scoreB) {
        recommended = 'A';
      } else if (scoreB > scoreA) {
        recommended = 'B';
      } else {
        recommended = 'tie';
      }
    } else if (scoreA !== null) {
      recommended = 'A';
    }

    return {
      mode: 'adaptive_bon',
      runAb: true,
      abMode: AB_MODE_ALL_TURNS,
      deltaKld: 0.0,
      candidateA,
      candidateB,
      bonMeta: {
        n: bonResult.n,
        pairCount,
        margin: roundedMargin,
        baseWeightDeltaKld: bonResult.baseWeightDeltaKld,
        seeds: bonResult.seeds,
        weights: bonResult.weights,
        rankedCount: bonResult.rankedCandidates.length,
      },
      autoHint: {
        alpha,
        scoreA,
        scoreB,
        recommended,
        margin: roundedMargin,
      },
    };
  }

  if (typeof generateCandidate !== 'function') {
    throw new TypeError('generateCandidate must be a function');
  }

  const plan = buildAbTurnPlan(status, { turnIndex, baseSeed });

  async function evaluateCandidate(planCandidate) {
    const response = await generateCandidate({
      prompt,
      label: planCandidate.label,
      temperature: planCandidate.temperature,
      seed: planCandidate.seed,
      seedOffset: planCandidate.seedOffset,
      turnIndex,
      mode: 'ab_all_turns',
    });

    const text = extractResponseText(response);

    const rlvr =
      typeof codeVerifier === 'function'
        ? normalizeRlvrResult(
            await codeVerifier({
              prompt,
              response,
              text,
              label: planCandidate.label,
              candidate: planCandidate,
            }),
          )
        : null;

    const jaQuality =
      typeof jaScorer === 'function'
        ? normalizeJaResult(
            await jaScorer({
              prompt,
              response,
              text,
              label: planCandidate.label,
              candidate: planCandidate,
            }),
          )
        : null;

    const blendedScore = computeBlendedScore(alpha, rlvr, jaQuality);

    return {
      label: planCandidate.label,
      temperature: planCandidate.temperature,
      seed: planCandidate.seed,
      seedOffset: planCandidate.seedOffset,
      response,
      text,
      rlvr,
      jaQuality,
      badges: {
        codeRlvr: rlvr ? rlvr.badge : null,
        jaQuality: jaQuality ? jaQuality.badge : null,
      },
      blendedScore,
    };
  }

  const candidateA = await evaluateCandidate(plan.candidateA);
  const candidateB = await evaluateCandidate(plan.candidateB);

  const scoreA = candidateA.blendedScore;
  const scoreB = candidateB.blendedScore;
  let recommended = null;
  let margin = null;
  if (scoreA !== null && scoreB !== null) {
    margin = roundNumber(Math.abs(scoreA - scoreB), 1e6);
    if (scoreA > scoreB) {
      recommended = 'A';
    } else if (scoreB > scoreA) {
      recommended = 'B';
    } else {
      recommended = 'tie';
    }
  }

  return {
    mode: 'ab_all_turns',
    runAb: true,
    abMode: AB_MODE_ALL_TURNS,
    candidateA,
    candidateB,
    autoHint: {
      alpha,
      scoreA,
      scoreB,
      recommended,
      margin,
    },
  };
}

export async function orchestrateRsdDraftStep({
  status,
  draftSegments = [],
  rewardModel,
  acceptThreshold,
  refineWithTarget,
  draftFlopsRatio,
} = {}) {
  const enabled = status?.enabled === true;
  return runRewardGuidedSpeculativeStep({
    enabled,
    draftSegments,
    rewardModel,
    acceptThreshold,
    refineWithTarget,
    draftFlopsRatio,
  });
}

function getActiveAdapterFromStore(store) {
  if (!store || typeof store !== 'object') {
    return null;
  }
  if (typeof store.getStatus === 'function') {
    const status = store.getStatus();
    if (status && typeof status === 'object') {
      return status.activeAdapter ?? null;
    }
  }
  if (typeof store.getActiveAdapter === 'function') {
    return store.getActiveAdapter() ?? null;
  }
  return store.activeAdapter ?? null;
}

function activateAdapterInStore(store, adapterId, metadata) {
  if (!store || typeof store !== 'object') {
    return;
  }
  if (typeof store.activate === 'function') {
    store.activate(adapterId, metadata);
    return;
  }
  if (typeof store.setActiveAdapter === 'function') {
    store.setActiveAdapter(adapterId, metadata);
    return;
  }
  if (typeof store.updateSettings === 'function') {
    store.updateSettings({ activeAdapter: adapterId });
    return;
  }
  store.activeAdapter = adapterId;
}

function rollbackAdapterInStore(store) {
  if (!store || typeof store !== 'object') {
    return;
  }
  if (typeof store.rollback === 'function') {
    store.rollback();
    return;
  }
  if (typeof store.rollbackAdapter === 'function') {
    store.rollbackAdapter();
    return;
  }
  if (typeof store.updateSettings === 'function') {
    store.updateSettings({ activeAdapter: null });
    return;
  }
  store.activeAdapter = null;
}

export function evaluateAdapterPromotion({
  candidateKld,
  fixedBaselineKld,
  adapterId,
  store,
} = {}) {
  const classification = classifyAdapterKldTier(candidateKld, fixedBaselineKld);
  const { deltaKld, tier } = classification;

  if (tier === 'GOLD_AUTO_ACCEPT') {
    activateAdapterInStore(store, adapterId, {
      tier,
      deltaKld,
      silverNotice: false,
    });
    return {
      promoted: true,
      tier: 'GOLD_AUTO_ACCEPT',
      deltaKld,
      activeAdapter: adapterId,
    };
  }

  if (tier === 'SILVER_ACCEPTABLE') {
    activateAdapterInStore(store, adapterId, {
      tier,
      deltaKld,
      silverNotice: true,
    });
    return {
      promoted: true,
      tier: 'SILVER_ACCEPTABLE',
      silverNotice: true,
      deltaKld,
      activeAdapter: adapterId,
    };
  }

  const hadActiveAdapter = Boolean(getActiveAdapterFromStore(store));
  if (hadActiveAdapter) {
    rollbackAdapterInStore(store);
  }

  return {
    promoted: false,
    tier: 'REJECT',
    rolledBack: true,
    deltaKld,
    activeAdapter: null,
  };
}
