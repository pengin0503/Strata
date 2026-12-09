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

export type { ManualAutoTuneOverrides, OsProfileId };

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
}

const TONE_COLORS: Record<string, string> = {
  calm: "var(--accent, #38bdf8)",
  growing: "var(--warning, #f59e0b)",
  "near-cap": "var(--danger, #ef4444)",
};

/**
 * agy-style silent circular context ring for Strata's Tauri native desktop composer bar.
 * Displays dynamic 0-SSD context growth on hover with zero toast popups,
 * and opens a compact manual-override popover on click (dismissible via Escape or outside click).
 */
export const Rx7800XtContextRing: FC<Rx7800XtContextRingProps> = ({
  usedTokens,
  promptText = "",
  promptTokens = 0,
  currentCtx = DEFAULT_INITIAL_CTX,
  osProfile = "ubuntu_2404_headless",
  observedAcceptanceRate = 0.72,
  previousEwma = null,
  overrides: controlledOverrides,
  onOverridesChange,
  onInspect,
}) => {
  const [popoverOpen, setPopoverOpen] = useState(false);
  const [localOverrides, setLocalOverrides] =
    useState<ManualAutoTuneOverrides | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const popoverId = useId();

  useEffect(() => {
    if (!popoverOpen) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setPopoverOpen(false);
      }
    };
    const handlePointerDown = (event: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(event.target as Node)) {
        setPopoverOpen(false);
      }
    };
    document.addEventListener("keydown", handleKeyDown);
    document.addEventListener("mousedown", handlePointerDown);
    return () => {
      document.removeEventListener("keydown", handleKeyDown);
      document.removeEventListener("mousedown", handlePointerDown);
    };
  }, [popoverOpen]);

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

  const baseAutoTune = useMemo(
    () =>
      computeZeroConfigAutoTune({
        promptText,
        usedTokens,
        promptTokens,
        currentCtx,
        osProfile,
        observedAcceptanceRate,
        previousEwma,
      }),
    [
      promptText,
      usedTokens,
      promptTokens,
      currentCtx,
      osProfile,
      observedAcceptanceRate,
      previousEwma,
    ]
  );

  const effectiveTune = useMemo(
    () => applyManualAutoTuneOverrides(baseAutoTune, activeOverrides),
    [baseAutoTune, activeOverrides]
  );

  const ring = useMemo(
    () => computeContextRingState({ usedTokens, autoTune: effectiveTune, radius: 8 }),
    [usedTokens, effectiveTune]
  );

  const strokeColor = TONE_COLORS[ring.tone] ?? TONE_COLORS.calm;
  const allowedTiers = useMemo(
    () => CONTEXT_TIERS.filter((tier) => tier <= effectiveTune.maxCtx),
    [effectiveTune.maxCtx]
  );

  return (
    <div
      ref={wrapRef}
      className="strata-composer-context-ring-wrap"
      style={{ position: "relative", display: "inline-flex", alignItems: "center" }}
    >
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
          role="img"
          aria-hidden="true"
          style={{ transform: "rotate(-90deg)" }}
        >
          <circle
            cx="10"
            cy="10"
            r={ring.radius}
            fill="none"
            stroke="currentColor"
            strokeOpacity={0.18}
            strokeWidth={2.2}
          />
          <circle
            cx="10"
            cy="10"
            r={ring.radius}
            fill="none"
            stroke={strokeColor}
            strokeWidth={2.2}
            strokeLinecap="round"
            strokeDasharray={ring.circumference}
            strokeDashoffset={ring.strokeDashoffset}
            style={{ transition: "stroke-dashoffset 220ms ease, stroke 220ms ease" }}
          />
        </svg>
      </button>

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
            zIndex: 40,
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
              {ring.percent}% · {ring.tierLabel}
            </span>
          </div>

          <label style={{ display: "block", marginBottom: 8 }}>
            <div style={{ display: "flex", justifyContent: "space-between" }}>
              <span>Temperature</span>
              <span>{effectiveTune.temperature.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={1.5}
              step={0.05}
              value={effectiveTune.temperature}
              onChange={(e) =>
                updateOverrides({
                  ...activeOverrides,
                  temperature: Number(e.target.value),
                })
              }
              style={{ width: "100%" }}
            />
          </label>

          <label style={{ display: "block", marginBottom: 8 }}>
            <div>Context Window (0-SSD)</div>
            <select
              value={effectiveTune.nCtx}
              onChange={(e) =>
                updateOverrides({
                  ...activeOverrides,
                  nCtx: Number(e.target.value),
                })
              }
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
              <span>{effectiveTune.draftN}</span>
            </div>
            <input
              type="range"
              min={0}
              max={6}
              step={1}
              value={effectiveTune.draftN}
              onChange={(e) =>
                updateOverrides({
                  ...activeOverrides,
                  draftN: Number(e.target.value),
                })
              }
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
              Batch {effectiveTune.nBatch}/{effectiveTune.nUbatch} · 0-SSD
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

export default Rx7800XtContextRing;
