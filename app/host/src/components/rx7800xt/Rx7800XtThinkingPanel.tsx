import { useMemo, useState, type FC } from "react";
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
  const summary = useMemo(
    () =>
      formatThinkingSpeedSummary({
        thinkingTokens,
        elapsedMs,
        prefillTokS,
        decodeTokS,
        truncated,
      }),
    [thinkingTokens, elapsedMs, prefillTokS, decodeTokS, truncated]
  );

  const clampedCurrentBudget = clampThinkBudget(currentThinkBudget);
  const nextBudget = extendThinkingBudget(clampedCurrentBudget, "step");
  const canExtend = nextBudget > clampedCurrentBudget;

  const handleToggle = () => {
    const next = !open;
    setOpen(next);
    onOpenChange?.(next);
  };

  return (
    <div
      className="rx7800xt-thinking-panel"
      data-testid="rx7800xt-thinking-panel"
      data-open={String(open)}
      data-truncated={String(summary.isTruncated)}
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
          type="button"
          aria-expanded={open}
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
