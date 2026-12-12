import { useId, useMemo, useRef, useState, type FC, type KeyboardEvent } from "react";
import {
  clampThinkBudget,
  extendThinkingBudget,
  formatThinkingSpeedSummary,
} from "../../lib/mixServeDesktopBridge.mjs";

export interface Rx7800XtThinkingPanelProps {
  thinkingText: string;
  thinkingTokens: number;
  elapsedMs: number;
  prefillTokS?: number | null;
  decodeTokS?: number | null;
  truncated?: boolean;
  currentThinkBudget?: number;
  defaultOpen?: boolean;
  onOpenChange?: (open: boolean) => void;
  onExtendThinking?: (nextBudget: number) => void;
}

/**
 * Collapsible thinking block for Desktop chat messages.
 * Displays thinking token count, elapsed time, live prefill/decode tok/s,
 * and a 1-click "思考を伸ばして再生成 (+512)" action when truncated.
 */
export const Rx7800XtThinkingPanel: FC<Rx7800XtThinkingPanelProps> = ({
  thinkingText,
  thinkingTokens,
  elapsedMs,
  prefillTokS = null,
  decodeTokS = null,
  truncated = false,
  currentThinkBudget = 768,
  defaultOpen = false,
  onOpenChange,
  onExtendThinking,
}) => {
  const [open, setOpen] = useState<boolean>(defaultOpen);
  const contentId = useId();
  const toggleBtnRef = useRef<HTMLButtonElement>(null);

  const safeTokens = Number.isFinite(thinkingTokens) && thinkingTokens >= 0 ? thinkingTokens : 0;
  const safeElapsedMs = Number.isFinite(elapsedMs) && elapsedMs >= 0 ? elapsedMs : 0;
  const safePrefill = typeof prefillTokS === "number" && Number.isFinite(prefillTokS) && prefillTokS >= 0 ? prefillTokS : null;
  const safeDecode = typeof decodeTokS === "number" && Number.isFinite(decodeTokS) && decodeTokS >= 0 ? decodeTokS : null;
  const safeBudget = Number.isFinite(currentThinkBudget) ? currentThinkBudget : 768;

  const summary = useMemo(
    () =>
      formatThinkingSpeedSummary({
        thinkingTokens: safeTokens,
        elapsedMs: safeElapsedMs,
        prefillTokS: safePrefill,
        decodeTokS: safeDecode,
        truncated,
      }),
    [safeTokens, safeElapsedMs, safePrefill, safeDecode, truncated]
  );

  const clampedCurrentBudget = clampThinkBudget(safeBudget);
  const nextBudget = extendThinkingBudget(clampedCurrentBudget, "step");
  const canExtend = nextBudget > clampedCurrentBudget;

  const handleToggle = () => {
    const next = !open;
    setOpen(next);
    onOpenChange?.(next);
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.nativeEvent.isComposing || e.nativeEvent.keyCode === 229 || e.keyCode === 229 || e.key === "Process") return;
    if (open && e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      setOpen(false);
      onOpenChange?.(false);
      toggleBtnRef.current?.focus();
    }
  };

  return (
    <div
      className="rx7800xt-thinking-panel"
      data-testid="rx7800xt-thinking-panel"
      data-open={String(open)}
      data-truncated={String(summary.isTruncated)}
      onKeyDown={handleKeyDown}
      style={{
        borderRadius: 8,
        border: "1px solid var(--border, rgba(148,163,184,0.25))",
        padding: "6px 10px",
        marginBottom: 8,
        fontSize: 12,
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
        <button
          ref={toggleBtnRef}
          type="button"
          aria-expanded={open}
          aria-controls={contentId}
          onClick={handleToggle}
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: 6,
            background: "transparent",
            border: "none",
            color: "inherit",
            padding: 0,
            cursor: "pointer",
            fontWeight: 600,
          }}
        >
          <span aria-hidden="true">{open ? "▾" : "▸"}</span>
          <span>{summary.headerLabelJa}</span>
        </button>

        {summary.speedBadge && (
          <span
            data-testid="rx7800xt-thinking-speed-badge"
            style={{ opacity: 0.8, fontVariantNumeric: "tabular-nums" }}
          >
            {summary.speedBadge}
          </span>
        )}

        {summary.isTruncated && canExtend && onExtendThinking && (
          <button
            type="button"
            data-testid="rx7800xt-thinking-extend-btn"
            onClick={() => onExtendThinking(nextBudget)}
            style={{
              marginLeft: "auto",
              padding: "2px 8px",
              borderRadius: 6,
              border: "1px solid var(--accent, #38bdf8)",
              background: "rgba(56,189,248,0.14)",
              color: "inherit",
              fontSize: 11,
              cursor: "pointer",
            }}
          >
            思考を伸ばして再生成 ({nextBudget})
          </button>
        )}
      </div>

      {open && (
        <pre
          id={contentId}
          tabIndex={0}
          data-testid="rx7800xt-thinking-content"
          style={{
            marginTop: 8,
            marginBottom: 0,
            whiteSpace: "pre-wrap",
            wordBreak: "break-word",
            fontFamily: "inherit",
            opacity: 0.88,
            maxHeight: 280,
            overflowY: "auto",
          }}
        >
          {thinkingText}
        </pre>
      )}
    </div>
  );
};
