import React from "react";
import {
  buildDesktopMixRuntimeConfig,
  DESKTOP_MIX_PRESETS,
  DESKTOP_THINK_BUDGET_OPTIONS,
  type DesktopKvRequest,
  type DesktopMixPresetId,
  type DesktopMixRuntimeConfig,
  type DesktopOsProfileId,
} from "../../lib/mixServeDesktopBridge.mjs";

export interface Rx7800XtMixDesktopBarProps {
  osProfile?: DesktopOsProfileId;
  initialPreset?: DesktopMixPresetId;
  onApplyConfig?: (config: DesktopMixRuntimeConfig) => void;
}

const PRESET_ORDER: DesktopMixPresetId[] = ["chat", "code", "deep", "longctx"];
const KV_OPTIONS: DesktopKvRequest[] = ["auto", "fp16", "int8", "k8v4"];

/**
 * Compact daily-driver Desktop App control bar for Qwen4-35B-A3B-mix-s on RX 7800 XT.
 * Lets desktop users switch Daily Chat / Coding / Deep Reasoning / Long Context,
 * thinking budget (768..4096), and KV format (auto/fp16/int8/k8v4) with 0-SSD protection.
 */
export const Rx7800XtMixDesktopBar: React.FC<Rx7800XtMixDesktopBarProps> = ({
  osProfile = "ubuntu_2404_display",
  initialPreset = "chat",
  onApplyConfig,
}) => {
  const [presetId, setPresetId] = React.useState<DesktopMixPresetId>(initialPreset);
  const [thinkBudget, setThinkBudget] = React.useState<number | undefined>(undefined);
  const [kvFormat, setKvFormat] = React.useState<DesktopKvRequest | undefined>(undefined);

  const config = React.useMemo(
    () =>
      buildDesktopMixRuntimeConfig({
        presetId,
        osProfile,
        thinkBudget,
        kvFormat,
      }),
    [presetId, osProfile, thinkBudget, kvFormat]
  );

  React.useEffect(() => {
    onApplyConfig?.(config);
  }, [config, onApplyConfig]);

  const handlePresetClick = (id: DesktopMixPresetId) => {
    setPresetId(id);
    setThinkBudget(undefined);
    setKvFormat(undefined);
  };

  return (
    <div
      className="rx7800xt-mix-desktop-bar"
      data-testid="rx7800xt-mix-desktop-bar"
      data-preset={config.presetId}
      data-kv={config.budget.kvFormat}
      data-chunk={config.budget.prefillChunk}
      style={{
        display: "flex",
        flexWrap: "wrap",
        alignItems: "center",
        gap: 8,
        padding: "6px 10px",
        borderRadius: 10,
        border: "1px solid var(--border, rgba(148,163,184,0.25))",
        fontSize: 12,
      }}
    >
      <div role="group" aria-label="mix-s デスクトップモード" style={{ display: "flex", gap: 4 }}>
        {PRESET_ORDER.map((id) => {
          const item = DESKTOP_MIX_PRESETS[id];
          const active = id === presetId;
          return (
            <button
              key={id}
              type="button"
              aria-pressed={active}
              onClick={() => handlePresetClick(id)}
              style={{
                padding: "3px 8px",
                borderRadius: 6,
                border: active
                  ? "1px solid var(--accent, #38bdf8)"
                  : "1px solid transparent",
                background: active ? "rgba(56,189,248,0.16)" : "transparent",
                color: "inherit",
                cursor: "pointer",
                fontWeight: active ? 600 : 400,
              }}
            >
              {item.labelJa}
            </button>
          );
        })}
      </div>

      <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
        <span>思考上限</span>
        <select
          aria-label="思考トークン上限"
          value={config.thinkBudget}
          onChange={(e) => setThinkBudget(Number(e.target.value))}
          style={{ fontSize: 12, padding: "2px 4px", borderRadius: 4 }}
        >
          {DESKTOP_THINK_BUDGET_OPTIONS.map((v) => (
            <option key={v} value={v}>
              {v}
            </option>
          ))}
        </select>
      </label>

      <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
        <span>KV</span>
        <select
          aria-label="KVキャッシュ形式"
          value={kvFormat ?? "auto"}
          onChange={(e) => setKvFormat(e.target.value as DesktopKvRequest)}
          style={{ fontSize: 12, padding: "2px 4px", borderRadius: 4 }}
        >
          {KV_OPTIONS.map((opt) => (
            <option key={opt} value={opt}>
              {opt.toUpperCase()}
            </option>
          ))}
        </select>
      </label>

      <span
        data-testid="rx7800xt-mix-summary-badge"
        title={`ピーク予測 ${config.budget.estimatedPeakMib} / ${config.budget.safeCapMib} MiB (MTP: ${config.mtpMode})`}
        style={{ opacity: 0.85, marginLeft: "auto" }}
      >
        {config.summaryBadgeJa}
      </span>
    </div>
  );
};

export default Rx7800XtMixDesktopBar;
