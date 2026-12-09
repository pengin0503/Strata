import React from "react";
import {
  computeContextRingState,
  computeZeroConfigAutoTune,
} from "../lib/zeroConfigAutoTuner.mjs";

export interface Rx7800XtContextRingProps {
  usedTokens: number;
  promptText?: string;
  promptTokens?: number;
  currentCtx?: number;
  osProfile?: "windows_11_wddm" | "ubuntu_2404_display" | "ubuntu_2404_headless";
  observedAcceptanceRate?: number;
  previousEwma?: number | null;
  onInspect?: (state: ReturnType<typeof computeZeroConfigAutoTune>) => void;
}

const TONE_COLORS: Record<string, string> = {
  calm: "var(--accent, #38bdf8)",
  growing: "var(--warning, #f59e0b)",
  "near-cap": "var(--danger, #ef4444)",
};

/**
 * agy-style silent circular context ring for Strata's Tauri native desktop composer bar.
 * Displays dynamic 0-SSD context growth & 5-pillar auto-tune status on hover with zero toast popups.
 */
export const Rx7800XtContextRing: React.FC<Rx7800XtContextRingProps> = ({
  usedTokens,
  promptText = "",
  promptTokens = 0,
  currentCtx = 8192,
  osProfile = "ubuntu_2404_headless",
  observedAcceptanceRate = 0.72,
  previousEwma = null,
  onInspect,
}) => {
  const autoTune = React.useMemo(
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

  const ring = React.useMemo(
    () => computeContextRingState({ usedTokens, autoTune, radius: 8 }),
    [usedTokens, autoTune]
  );

  const strokeColor = TONE_COLORS[ring.tone] ?? TONE_COLORS.calm;

  return (
    <button
      type="button"
      className="strata-composer-context-ring"
      data-testid="rx7800xt-context-ring"
      data-tone={ring.tone}
      data-intent={autoTune.intent}
      data-ctx={autoTune.nCtx}
      title={ring.tooltipText}
      aria-label={ring.ariaLabel}
      onClick={() => onInspect?.(autoTune)}
      style={{
        display: "inline-flex",
        alignItems: "center",
        justifyContent: "center",
        width: 24,
        height: 24,
        padding: 0,
        border: "none",
        background: "transparent",
        cursor: onInspect ? "pointer" : "default",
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
  );
};

export default Rx7800XtContextRing;
