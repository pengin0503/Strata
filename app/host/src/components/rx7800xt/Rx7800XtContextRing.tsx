import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type FC,
} from "react";
import {
  CONTEXT_TIERS,
  DEFAULT_INITIAL_CTX,
  OS_PROFILES,
  applyManualAutoTuneOverrides,
  computeContextRingState,
  computeZeroConfigAutoTune,
  formatCtxK,
} from "../../lib/zeroConfigAutoTuner.mjs";
import type {
  ManualAutoTuneOverrides,
  OsProfileId,
  ZeroConfigAutoTuneResult,
} from "../../lib/zeroConfigAutoTuner.mjs";
import {
  DESKTOP_TEMPERATURE_SLIDER,
  loadDesktopMixUiPrefs,
  saveLastLoadedModel,
  type DesktopMixRuntimeConfig,
  type RememberedModelRecord,
} from "../../lib/mixServeDesktopBridge.mjs";
import {
  Rx7800XtMixBarToggleButton,
  Rx7800XtMixDesktopBar,
} from "./Rx7800XtMixDesktopBar";

export type { OsProfileId };

export interface Rx7800XtContextRingProps {
  usedTokens: number;
  promptText?: string;
  promptTokens?: number;
  currentCtx?: number;
  osProfile?: OsProfileId;
  observedAcceptanceRate?: number;
  previousEwma?: number | null;
  overrides?: ManualAutoTuneOverrides | null;
  onOverridesChange?: (next: ManualAutoTuneOverrides | null) => void;
  onInspect?: (state: ZeroConfigAutoTuneResult) => void;
  currentModelPath?: string | null;
  currentModelName?: string | null;
  onReloadRememberedModel?: (model: RememberedModelRecord) => void;
}

const TONE_COLORS: Record<string, string> = {
  calm: "var(--accent, #38bdf8)",
  growing: "var(--warning, #f59e0b)",
  "near-cap": "var(--danger, #ef4444)",
};

/**
 * agy-style silent circular context ring + Ubuntu RX 7800 XT control-bar toggle
 * mounted right next to the composer Send controls.
 * - Clicking the ring opens the Auto-Tune Inspector popover.
 * - Clicking the adjacent 7800XT toggle button opens Rx7800XtMixDesktopBar directly
 *   above the input box (or keeps it docked when "常時表示" is enabled).
 */
export const Rx7800XtContextRing: FC<Rx7800XtContextRingProps> = ({
  usedTokens,
  promptText = "",
  promptTokens = 0,
  currentCtx = DEFAULT_INITIAL_CTX,
  osProfile = "ubuntu_2404_display",
  observedAcceptanceRate = 0.72,
  previousEwma = null,
  overrides: controlledOverrides,
  onOverridesChange,
  onInspect,
  currentModelPath = null,
  currentModelName = null,
  onReloadRememberedModel,
}) => {
  const [popoverOpen, setPopoverOpen] = useState(false);
  const [mixBarOpen, setMixBarOpen] = useState(false);
  const [alwaysShowMixBar, setAlwaysShowMixBar] = useState<boolean>(() => {
    try { return loadDesktopMixUiPrefs().alwaysShowMixBar; } catch { return false; }
  });
  const [localOverrides, setLocalOverrides] =
    useState<ManualAutoTuneOverrides | null>(null);
  const [rememberedModelRev, setRememberedModelRev] = useState(0);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const popoverId = useId();
  const mixBarId = useId();

  useEffect(() => {
    if (currentModelPath && currentModelPath.trim()) {
      try {
        saveLastLoadedModel({
          path: currentModelPath,
          name: currentModelName ?? undefined,
        });
      } catch { /* restricted WebKitGTK storage */ }
      setRememberedModelRev((rev) => rev + 1);
    }
  }, [currentModelPath, currentModelName]);

  useEffect(() => {
    if ((!popoverOpen && !mixBarOpen) || typeof document === "undefined") return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.isComposing || event.keyCode === 229 || event.key === "Process") return;
      if (event.key === "Escape") {
        setPopoverOpen(false);
        if (!alwaysShowMixBar) {
          setMixBarOpen(false);
        }
      }
    };
    const handlePointerDown = (event: MouseEvent) => {
      if (wrapRef.current && event.target instanceof Node && !wrapRef.current.contains(event.target)) {
        setPopoverOpen(false);
      }
    };
    document.addEventListener("keydown", handleKeyDown);
    document.addEventListener("mousedown", handlePointerDown);
    return () => {
      document.removeEventListener("keydown", handleKeyDown);
      document.removeEventListener("mousedown", handlePointerDown);
    };
  }, [popoverOpen, mixBarOpen, alwaysShowMixBar]);

  const activeOverrides =
    controlledOverrides !== undefined ? controlledOverrides : localOverrides;

  const updateOverrides = useCallback(
    (next: ManualAutoTuneOverrides | null) => {
      if (controlledOverrides === undefined) {
        setLocalOverrides(next);
      }
      onOverridesChange?.(next);
    },
    [controlledOverrides, onOverridesChange]
  );

  const handleMixConfigApply = useCallback(
    (config: DesktopMixRuntimeConfig) => {
      updateOverrides({
        ...activeOverrides,
        temperature: config.temperature,
        nCtx: config.budget.nCtx,
        osProfile: config.budget.osProfile,
      });
      if (typeof window !== "undefined" && typeof CustomEvent !== "undefined") {
        window.dispatchEvent(
          new CustomEvent("strata:rx7800xt-mix-config", { detail: config })
        );
      }
    },
    [activeOverrides, updateOverrides]
  );

  const handleReloadRemembered = useCallback(
    (model: RememberedModelRecord) => {
      if (onReloadRememberedModel) {
        onReloadRememberedModel(model);
        return;
      }
      if (typeof window !== "undefined" && typeof CustomEvent !== "undefined") {
        window.dispatchEvent(
          new CustomEvent("strata:rx7800xt-reload-model", { detail: model })
        );
      }
    },
    [onReloadRememberedModel]
  );

  const safeUsedTokens = typeof usedTokens === "number" && Number.isFinite(usedTokens) && usedTokens >= 0 ? usedTokens : 0;
  const safePromptTokens = typeof promptTokens === "number" && Number.isFinite(promptTokens) && promptTokens >= 0 ? promptTokens : 0;
  const safeCurrentCtx = typeof currentCtx === "number" && Number.isFinite(currentCtx) && currentCtx > 0 ? currentCtx : DEFAULT_INITIAL_CTX;
  const safeAcceptance = typeof observedAcceptanceRate === "number" && Number.isFinite(observedAcceptanceRate) ? Math.min(1, Math.max(0, observedAcceptanceRate)) : 0.72;
  const safePreviousEwma = typeof previousEwma === "number" && Number.isFinite(previousEwma) ? Math.min(1, Math.max(0, previousEwma)) : null;

  const baseAutoTune = useMemo(
    () =>
      computeZeroConfigAutoTune({
        promptText,
        usedTokens: safeUsedTokens,
        promptTokens: safePromptTokens,
        currentCtx: safeCurrentCtx,
        osProfile,
        observedAcceptanceRate: safeAcceptance,
        previousEwma: safePreviousEwma,
      }),
    [
      promptText,
      safeUsedTokens,
      safePromptTokens,
      safeCurrentCtx,
      osProfile,
      safeAcceptance,
      safePreviousEwma,
    ]
  );

  const effectiveTune = useMemo(
    () => applyManualAutoTuneOverrides(baseAutoTune, activeOverrides),
    [baseAutoTune, activeOverrides]
  );

  const ring = useMemo(
    () => computeContextRingState({ usedTokens: safeUsedTokens, autoTune: effectiveTune, radius: 8 }),
    [safeUsedTokens, effectiveTune]
  );

  const safeRadius = Number.isFinite(ring.radius) && ring.radius > 0 ? ring.radius : 8;
  const safeCircumference = Number.isFinite(ring.circumference) && ring.circumference > 0 ? ring.circumference : 2 * Math.PI * safeRadius;
  const safeDashoffset = Number.isFinite(ring.strokeDashoffset) ? Math.min(safeCircumference, Math.max(0, ring.strokeDashoffset)) : safeCircumference;
  const safePercent = Number.isFinite(ring.percent) ? Math.min(100, Math.max(0, Math.round(ring.percent))) : 0;
  const safeTemp = Number.isFinite(effectiveTune.temperature) ? effectiveTune.temperature : DESKTOP_TEMPERATURE_SLIDER.min;
  const safeDraftN = Number.isFinite(effectiveTune.draftN) ? Math.min(6, Math.max(0, Math.round(effectiveTune.draftN))) : 0;

  const strokeColor = TONE_COLORS[ring.tone] ?? TONE_COLORS.calm;
  const safeMaxCtx = Number.isFinite(effectiveTune.maxCtx) && effectiveTune.maxCtx > 0 ? effectiveTune.maxCtx : DEFAULT_INITIAL_CTX;
  const safeNCtx = Number.isFinite(effectiveTune.nCtx) && effectiveTune.nCtx > 0 ? effectiveTune.nCtx : DEFAULT_INITIAL_CTX;
  const safeNBatch = Number.isFinite(effectiveTune.nBatch) && effectiveTune.nBatch >= 0 ? effectiveTune.nBatch : 0;
  const safeNUbatch = Number.isFinite(effectiveTune.nUbatch) && effectiveTune.nUbatch >= 0 ? effectiveTune.nUbatch : 0;
  const allowedTiers = useMemo(
    () => CONTEXT_TIERS.filter((tier) => tier <= safeMaxCtx),
    [safeMaxCtx]
  );

  const showMixBar = mixBarOpen || alwaysShowMixBar;

  return (
    <div
      ref={wrapRef}
      className="strata-composer-context-ring-wrap"
      style={{ position: "relative", display: "inline-flex", alignItems: "center", gap: 6 }}
    >
      <Rx7800XtMixBarToggleButton
        isOpen={mixBarOpen}
        alwaysShow={alwaysShowMixBar}
        aria-controls={showMixBar ? mixBarId : undefined}
        onToggle={() => {
          setPopoverOpen(false);
          setMixBarOpen((prev) => !prev);
        }}
      />

      <button
        type="button"
        className="strata-composer-context-ring"
        data-testid="rx7800xt-context-ring"
        data-tone={ring.tone}
        data-intent={effectiveTune.intent}
        data-ctx={effectiveTune.nCtx}
        data-overridden={effectiveTune.isOverridden ? "true" : "false"}
        title={ring.tooltipText}
        aria-label={ring.ariaLabel}
        aria-expanded={popoverOpen}
        aria-controls={popoverOpen ? popoverId : undefined}
        onClick={() => {
          setPopoverOpen((prev) => !prev);
          onInspect?.(effectiveTune);
        }}
        style={{
          display: "inline-flex",
          alignItems: "center",
          justifyContent: "center",
          width: 24,
          height: 24,
          padding: 0,
          border: "none",
          background: "transparent",
          cursor: "pointer",
          borderRadius: "9999px",
        }}
      >
        <svg
          width="20"
          height="20"
          viewBox="0 0 20 20"
          aria-hidden="true"
          style={{ transform: "rotate(-90deg)" }}
        >
          <circle
            cx="10"
            cy="10"
            r={safeRadius}
            fill="none"
            stroke="currentColor"
            strokeOpacity={0.18}
            strokeWidth={2.2}
          />
          <circle
            cx="10"
            cy="10"
            r={safeRadius}
            fill="none"
            stroke={strokeColor}
            strokeWidth={2.2}
            strokeLinecap="round"
            strokeDasharray={safeCircumference}
            strokeDashoffset={safeDashoffset}
            style={{ transition: "stroke-dashoffset 220ms ease, stroke 220ms ease" }}
          />
        </svg>
      </button>

      {showMixBar && (
        <div
          id={mixBarId}
          data-testid="rx7800xt-mix-bar-dock"
          style={{
            position: "absolute",
            bottom: "calc(100% + 10px)",
            right: 0,
            zIndex: 45,
            width: "min(680px, calc(100vw - 48px))",
            boxShadow: "0 12px 28px rgba(0, 0, 0, 0.38)",
            borderRadius: 10,
          }}
        >
          <Rx7800XtMixDesktopBar
            osProfile={osProfile}
            isOpen={mixBarOpen}
            alwaysShow={alwaysShowMixBar}
            onAlwaysShowChange={setAlwaysShowMixBar}
            currentModelPath={currentModelPath}
            rememberedModelRev={rememberedModelRev}
            onReloadRememberedModel={handleReloadRemembered}
            onApplyConfig={handleMixConfigApply}
          />
        </div>
      )}

      {popoverOpen && (
        <div
          id={popoverId}
          role="dialog"
          aria-modal="false"
          aria-label="RX 7800 XT Auto-Tune Inspector"
          data-testid="rx7800xt-context-popover"
          style={{
            position: "absolute",
            bottom: "calc(100% + 8px)",
            right: 0,
            zIndex: 50,
            width: 268,
            padding: 12,
            borderRadius: 10,
            background: "var(--surface-elevated, #18181b)",
            color: "var(--text-primary, #f4f4f5)",
            border: "1px solid var(--border-subtle, rgba(255,255,255,0.12))",
            boxShadow: "0 12px 28px rgba(0, 0, 0, 0.35)",
            fontSize: 12,
            lineHeight: 1.45,
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: 8,
              fontWeight: 600,
            }}
          >
            <span>
              {effectiveTune.isOverridden
                ? "Manual Override"
                : `Auto (${effectiveTune.intentLabel})`}
            </span>
            <span style={{ opacity: 0.75 }}>
              {safePercent}% · {ring.tierLabel}
            </span>
          </div>

          <label style={{ display: "block", marginBottom: 8 }}>
            <div style={{ display: "flex", justifyContent: "space-between" }}>
              <span>Temperature</span>
              <span>{safeTemp.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={DESKTOP_TEMPERATURE_SLIDER.min}
              max={DESKTOP_TEMPERATURE_SLIDER.max}
              step={DESKTOP_TEMPERATURE_SLIDER.step}
              value={safeTemp}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (!Number.isFinite(v)) return;
                updateOverrides({
                  ...activeOverrides,
                  temperature: v,
                });
              }}
              style={{ width: "100%" }}
            />
          </label>

          <label style={{ display: "block", marginBottom: 8 }}>
            <div>Context Window (0-SSD)</div>
            <select
              value={safeNCtx}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (!Number.isFinite(v) || v <= 0) return;
                updateOverrides({
                  ...activeOverrides,
                  nCtx: v,
                });
              }}
              style={{ width: "100%", marginTop: 2 }}
            >
              {allowedTiers.map((tier) => (
                <option key={tier} value={tier}>
                  {formatCtxK(tier)} ({tier.toLocaleString()} tokens)
                </option>
              ))}
            </select>
          </label>

          <label style={{ display: "block", marginBottom: 8 }}>
            <div style={{ display: "flex", justifyContent: "space-between" }}>
              <span>MTP Draft n</span>
              <span>{safeDraftN}</span>
            </div>
            <input
              type="range"
              min={0}
              max={6}
              step={1}
              value={safeDraftN}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (!Number.isFinite(v)) return;
                updateOverrides({
                  ...activeOverrides,
                  draftN: v,
                });
              }}
              style={{ width: "100%" }}
            />
          </label>

          <label style={{ display: "block", marginBottom: 10 }}>
            <div>OS VRAM Profile</div>
            <select
              value={effectiveTune.osProfile}
              onChange={(e) =>
                updateOverrides({
                  ...activeOverrides,
                  osProfile: e.target.value as OsProfileId,
                })
              }
              style={{ width: "100%", marginTop: 2 }}
            >
              {Object.values(OS_PROFILES).map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label} ({p.vramBudgetMib} MiB)
                </option>
              ))}
            </select>
          </label>

          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ opacity: 0.7 }}>
              Batch {safeNBatch}/{safeNUbatch} · 0-SSD
            </span>
            <button
              type="button"
              onClick={() => updateOverrides(null)}
              disabled={!effectiveTune.isOverridden}
              style={{
                padding: "3px 8px",
                fontSize: 11,
                borderRadius: 6,
                border: "1px solid rgba(255,255,255,0.2)",
                background: "transparent",
                color: "inherit",
                cursor: effectiveTune.isOverridden ? "pointer" : "default",
                opacity: effectiveTune.isOverridden ? 1 : 0.45,
              }}
            >
              Reset to Auto
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
