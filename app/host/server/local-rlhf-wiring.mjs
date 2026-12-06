import { createLocalRlhfHandler, createLocalRlhfStore } from './local-rlhf.mjs';

export const AB_MODE_ALL_TURNS = 'all_turns';

export const DEFAULT_LOCAL_RLHF_WIRING_CONFIG = Object.freeze({
  enabled: false,
  abMode: AB_MODE_ALL_TURNS,
  deltaKldWhenOff: 0.0,
});

export const DEFAULT_AB_CANDIDATE_PARAMS = Object.freeze({
  candidateA: Object.freeze({
    temperature: 0.6,
    seedOffset: 0,
  }),
  candidateB: Object.freeze({
    temperature: 0.85,
    seedOffset: 101,
  }),
});

/**
 * Determine whether the current turn should run dual-candidate A/B generation.
 * Strictly opt-in: returns false whenever Local RLHF is OFF (zero overhead,
 * single normal response, deltaKld: 0.0). When enabled === true, returns true
 * on every turn under abMode: 'all_turns'.
 */
export function shouldRunAbTurn(status) {
  if (!status || typeof status !== 'object') {
    return false;
  }
  if (status.enabled !== true) {
    return false;
  }
  const abMode =
    typeof status.abMode === 'string' ? status.abMode : AB_MODE_ALL_TURNS;
  return abMode === AB_MODE_ALL_TURNS;
}

/**
 * Build the per-turn sampling plan for Strata Desktop.
 * - OFF: single normal response with deltaKld: 0.0.
 * - ON:  dual-candidate A/B sampling parameters on every turn.
 */
export function buildAbTurnPlan(status, turnOptions = {}) {
  const opts = turnOptions && typeof turnOptions === 'object' ? turnOptions : {};
  const abMode =
    status && typeof status.abMode === 'string'
      ? status.abMode
      : AB_MODE_ALL_TURNS;

  if (!shouldRunAbTurn(status)) {
    return {
      enabled: false,
      abMode,
      runAb: false,
      candidateCount: 1,
      deltaKld: 0.0,
      deltaKldWhenOff: 0.0,
      candidateA: null,
      candidateB: null,
      candidates: null,
    };
  }

  const baseSeed =
    typeof opts.baseSeed === 'number' && Number.isFinite(opts.baseSeed)
      ? Math.trunc(opts.baseSeed)
      : 0;
  const turnIndex =
    typeof opts.turnIndex === 'number' && Number.isFinite(opts.turnIndex)
      ? Math.trunc(opts.turnIndex)
      : 0;

  const candidateA = {
    label: 'A',
    temperature: DEFAULT_AB_CANDIDATE_PARAMS.candidateA.temperature,
    seedOffset: DEFAULT_AB_CANDIDATE_PARAMS.candidateA.seedOffset,
    seed: baseSeed + turnIndex * 2 + DEFAULT_AB_CANDIDATE_PARAMS.candidateA.seedOffset,
  };
  const candidateB = {
    label: 'B',
    temperature: DEFAULT_AB_CANDIDATE_PARAMS.candidateB.temperature,
    seedOffset: DEFAULT_AB_CANDIDATE_PARAMS.candidateB.seedOffset,
    seed: baseSeed + turnIndex * 2 + DEFAULT_AB_CANDIDATE_PARAMS.candidateB.seedOffset,
  };

  return {
    enabled: true,
    abMode,
    runAb: true,
    candidateCount: 2,
    candidateA,
    candidateB,
    candidates: [candidateA, candidateB],
  };
}

/**
 * Mount Local RLHF middleware for Strata Desktop's Node.js ESM host server.
 * Designed so app/host/server/index.mjs can wire it in 2 lines with zero risk
 * of interfering with existing routes:
 *
 *   const localRlhf = mountLocalRlhfMiddleware({ dataDir: store.DATA_DIR });
 *   if (await localRlhf.handler(req, res)) return;
 */
export function mountLocalRlhfMiddleware({
  dataDir,
  runVerifier,
  runTrainer,
  verifierBin,
  verifierTimeoutMs,
} = {}) {
  const baseStore = createLocalRlhfStore(dataDir);
  const store = {
    ...baseStore,
    getStatus() {
      return {
        ...baseStore.getStatus(),
        abMode: AB_MODE_ALL_TURNS,
      };
    },
  };

  const handler = createLocalRlhfHandler({
    store,
    runVerifier,
    runTrainer,
    verifierBin,
    verifierTimeoutMs,
  });

  function boundShouldRunAbTurn(status) {
    const resolvedStatus = status !== undefined ? status : store.getStatus();
    return shouldRunAbTurn(resolvedStatus);
  }

  function boundBuildAbTurnPlan(statusOrTurnOptions, maybeTurnOptions) {
    if (
      statusOrTurnOptions &&
      typeof statusOrTurnOptions === 'object' &&
      typeof statusOrTurnOptions.enabled === 'boolean'
    ) {
      return buildAbTurnPlan(statusOrTurnOptions, maybeTurnOptions);
    }
    return buildAbTurnPlan(store.getStatus(), statusOrTurnOptions);
  }

  return {
    store,
    handler,
    shouldRunAbTurn: boundShouldRunAbTurn,
    buildAbTurnPlan: boundBuildAbTurnPlan,
  };
}
