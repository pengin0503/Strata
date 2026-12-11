import { useEffect, useMemo, useRef, useState, type FC } from "react";
import {
  buildDesktopMixRuntimeConfig,
  clampLoraScale,
  clampTemperature,
  clampThinkBudget,
  clearLastLoadedModel,
  DESKTOP_LORA_SCALE_SLIDER,
  DESKTOP_MIX_PRESETS,
  DESKTOP_TEMPERATURE_SLIDER,
  DESKTOP_THINK_BUDGET_SLIDER,
  extendThinkingBudget,
  loadDesktopMixUiPrefs,
  loadLastLoadedModel,
  saveDesktopMixUiPrefs,
  type DesktopKvRequest,
  type DesktopMixLoraEntry,
  type DesktopMixPresetId,
  type DesktopMixRuntimeConfig,
  type DesktopOsProfileId,
  type RememberedModelRecord,
} from "../../lib/mixServeDesktopBridge.mjs";

export interface Rx7800XtMixBarToggleButtonProps {
  isOpen: boolean;
  alwaysShow: boolean;
  onToggle: () => void;
  summaryHint?: string;
}

/**
 * Compact toggle button intended to sit right next to the composer Send button.
 * Clicking toggles Rx7800XtMixDesktopBar directly above the input box.
 */
export const Rx7800XtMixBarToggleButton: FC<Rx7800XtMixBarToggleButtonProps> = ({
  isOpen,
  alwaysShow,
  onToggle,
  summaryHint,
}) => {
  const active = isOpen || alwaysShow;
  return (
    <button
      type="button"
      className="rx7800xt-mix-bar-toggle-btn"
      data-testid="rx7800xt-mix-bar-toggle"
      aria-expanded={active}
      aria-label={alwaysShow ? "RX 7800 XT 設定バー（常時表示中）" : "RX 7800 XT 設定バーを表示"}
      title={summaryHint ?? (alwaysShow ? "常時表示中（設定から解除可能）" : "クリックで入力欄の上に設定バーを表示")}
      onClick={onToggle}
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: 4,
        padding: "4px 8px",
        borderRadius: 8,
        border: active
          ? "1px solid var(--accent, #38bdf8)"
          : "1px solid var(--border, rgba(148,163,184,0.3))",
        background: active ? "rgba(56,189,248,0.16)" : "transparent",
        color: "inherit",
        fontSize: 12,
        cursor: "pointer",
        whiteSpace: "nowrap",
      }}
    >
      <span>7800XT</span>
      <span aria-hidden="true">{alwaysShow ? "📌" : active ? "▾" : "▴"}</span>
    </button>
  );
};

export interface Rx7800XtMixDesktopBarProps {
  osProfile?: DesktopOsProfileId;
  initialPreset?: DesktopMixPresetId;
  isOpen?: boolean;
  alwaysShow?: boolean;
  onAlwaysShowChange?: (alwaysShow: boolean) => void;
  currentModelPath?: string | null;
  onReloadRememberedModel?: (model: RememberedModelRecord) => void;
  onClearRememberedModel?: () => void;
  onApplyConfig?: (config: DesktopMixRuntimeConfig) => void;
}

const PRESET_ORDER: DesktopMixPresetId[] = ["chat", "code", "deep", "longctx"];
const KV_OPTIONS: DesktopKvRequest[] = ["auto", "fp16", "int8", "k8v4"];

/**
 * Ubuntu-first daily-driver Desktop App control bar rendered directly above the input box.
 * Supports:
 * - Toggleable display (via Rx7800XtMixBarToggleButton near Send) + persisted "常時表示" setting
 * - Range sliders for 思考トークン上限 (256..4096) and Temperature (0.00..1.20)
 * - 1-click Extend Thinking (+512 / 2x)
 * - Last-loaded model chip with 1-click reload (selected from the normal model picker)
 */
export const Rx7800XtMixDesktopBar: FC<Rx7800XtMixDesktopBarProps> = ({
  osProfile = "ubuntu_2404_display",
  initialPreset,
  isOpen = true,
  alwaysShow: controlledAlwaysShow,
  onAlwaysShowChange,
  currentModelPath = null,
  onReloadRememberedModel,
  onClearRememberedModel,
  onApplyConfig,
}) => {
  const savedPrefs = useMemo(() => loadDesktopMixUiPrefs(), []);
  const [presetId, setPresetId] = useState<DesktopMixPresetId>(
    initialPreset ?? savedPrefs.presetId
  );
  const [thinkBudget, setThinkBudget] = useState<number | undefined>(savedPrefs.thinkBudget);
  const [temperature, setTemperature] = useState<number | undefined>(savedPrefs.temperature);
  const [kvFormat, setKvFormat] = useState<DesktopKvRequest>(savedPrefs.kvFormat);
  const [loras, setLoras] = useState<DesktopMixLoraEntry[]>(() => savedPrefs.loras ?? []);
  const [loraPanelOpen, setLoraPanelOpen] = useState<boolean>(false);
  const [internalAlwaysShow, setInternalAlwaysShow] = useState<boolean>(
    savedPrefs.alwaysShowMixBar
  );
  const [rememberedModel, setRememberedModel] = useState<RememberedModelRecord | null>(() =>
    loadLastLoadedModel()
  );

  const alwaysShow = controlledAlwaysShow ?? internalAlwaysShow;

  const config = useMemo(
    () =>
      buildDesktopMixRuntimeConfig({
        presetId,
        osProfile,
        thinkBudget,
        temperature,
        kvFormat,
        loras,
      }),
    [presetId, osProfile, thinkBudget, temperature, kvFormat, loras]
  );

  useEffect(() => {
    saveDesktopMixUiPrefs({
      alwaysShowMixBar: alwaysShow,
      presetId,
      thinkBudget,
      temperature,
      kvFormat,
      loras,
    });
  }, [alwaysShow, presetId, thinkBudget, temperature, kvFormat, loras]);

  const onApplyConfigRef = useRef(onApplyConfig);
  onApplyConfigRef.current = onApplyConfig;

  useEffect(() => {
    onApplyConfigRef.current?.(config);
  }, [config]);

  if (!isOpen && !alwaysShow) {
    return null;
  }

  const handlePresetClick = (id: DesktopMixPresetId) => {
    setPresetId(id);
    setThinkBudget(undefined);
    setTemperature(undefined);
    setKvFormat("auto");
  };

  const handleAlwaysShowToggle = (checked: boolean) => {
    setInternalAlwaysShow(checked);
    onAlwaysShowChange?.(checked);
  };

  const handleForgetModel = () => {
    clearLastLoadedModel();
    setRememberedModel(null);
    onClearRememberedModel?.();
  };

  const handleAddLora = () => {
    setLoras((prev) => [...prev, { path: "", scale: 1.0, enabled: true }]);
    setLoraPanelOpen(true);
  };

  const handleUpdateLora = (idx: number, patch: Partial<DesktopMixLoraEntry>) => {
    setLoras((prev) => prev.map((item, i) => (i === idx ? { ...item, ...patch } : item)));
  };

  const handleRemoveLora = (idx: number) => {
    setLoras((prev) => prev.filter((_, i) => i !== idx));
  };

  const isRememberedCurrentlyLoaded =
    Boolean(rememberedModel) &&
    Boolean(currentModelPath) &&
    rememberedModel?.path === currentModelPath;

  return (
    <div
      className="rx7800xt-mix-desktop-bar"
      data-testid="rx7800xt-mix-desktop-bar"
      data-preset={config.presetId}
      data-kv={config.budget.kvFormat}
      data-chunk={config.budget.prefillChunk}
      data-always-show={String(alwaysShow)}
      style={{
        display: "flex",
        flexDirection: "column",
        gap: 10,
        padding: "12px 14px",
        borderRadius: 14,
        border: "1px solid var(--line, rgba(15, 23, 42, 0.12))",
        background: "var(--surface, #ffffff)",
        color: "var(--ink, #111827)",
        boxShadow: "0 12px 32px rgba(15, 23, 42, 0.12)",
        fontSize: 12,
      }}
    >
      {/* Row 1: Presets, KV selector, Always-Visible toggle */}
      <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 8 }}>
        <div role="group" aria-label="デスクトップモード" style={{ display: "flex", gap: 4 }}>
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
                  padding: "4px 10px",
                  borderRadius: 999,
                  border: active
                    ? "1px solid var(--accent, #2563eb)"
                    : "1px solid var(--line, rgba(15, 23, 42, 0.12))",
                  background: active ? "var(--accent-soft, rgba(37, 99, 235, 0.10))" : "var(--bg-subtle, #f8fafc)",
                  color: active ? "var(--accent, #1d4ed8)" : "inherit",
                  cursor: "pointer",
                  fontWeight: active ? 600 : 500,
                }}
              >
                {item.labelJa}
              </button>
            );
          })}
        </div>

        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
          <span>KV</span>
          <select
            aria-label="KVキャッシュ形式"
            value={kvFormat}
            onChange={(e) => setKvFormat(e.target.value as DesktopKvRequest)}
            style={{
              fontSize: 12,
              padding: "3px 8px",
              borderRadius: 8,
              border: "1px solid var(--line, rgba(15, 23, 42, 0.14))",
              background: "var(--bg-subtle, #f8fafc)",
              color: "inherit",
            }}
          >
            {KV_OPTIONS.map((opt) => (
              <option key={opt} value={opt}>
                {opt.toUpperCase()}
              </option>
            ))}
          </select>
        </label>

        <button
          type="button"
          data-testid="rx7800xt-lora-panel-toggle"
          aria-expanded={loraPanelOpen}
          onClick={() => setLoraPanelOpen((v) => !v)}
          style={{
            padding: "3px 9px",
            borderRadius: 999,
            border: config.loras.length > 0
              ? "1px solid var(--accent, #2563eb)"
              : "1px solid var(--line, rgba(15, 23, 42, 0.14))",
            background: config.loras.length > 0
              ? "var(--accent-soft, rgba(37, 99, 235, 0.10))"
              : "var(--bg-subtle, #f8fafc)",
            color: config.loras.length > 0 ? "var(--accent, #1d4ed8)" : "inherit",
            fontSize: 11,
            cursor: "pointer",
          }}
        >
          {config.loras.length > 0 ? `LoRA (${config.loras.length})` : "LoRA"}
        </button>

        <label
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: 4,
            marginLeft: "auto",
            cursor: "pointer",
          }}
        >
          <input
            type="checkbox"
            data-testid="rx7800xt-always-show-toggle"
            checked={alwaysShow}
            onChange={(e) => handleAlwaysShowToggle(e.target.checked)}
          />
          <span>常時表示</span>
        </label>
      </div>

      {/* Row 2: Sliders for 思考トークン上限 & Temperature + 1-click Extend Thinking */}
      <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 12 }}>
        <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          <span>思考上限</span>
          <input
            type="range"
            aria-label="思考トークン上限"
            data-testid="rx7800xt-think-budget-slider"
            min={0}
            max={DESKTOP_THINK_BUDGET_SLIDER.max}
            step={DESKTOP_THINK_BUDGET_SLIDER.step}
            value={thinkBudget === 0 ? 0 : config.thinkBudget}
            onChange={(e) => {
              const v = Number(e.target.value);
              setThinkBudget(v <= 0 ? 0 : clampThinkBudget(v));
            }}
            style={{ width: 120 }}
          />
          <span style={{ minWidth: 58, fontVariantNumeric: "tabular-nums" }}>
            {thinkBudget === 0 ? "上限なし" : `${config.thinkBudget} tok`}
          </span>
        </label>

        <div style={{ display: "inline-flex", gap: 4 }}>
          <button
            type="button"
            data-testid="rx7800xt-extend-think-step"
            onClick={() => setThinkBudget(extendThinkingBudget(thinkBudget === 0 ? 512 : config.thinkBudget, "step"))}
            style={{
              padding: "3px 8px",
              borderRadius: 999,
              border: "1px solid var(--line, rgba(15, 23, 42, 0.14))",
              background: "var(--bg-subtle, #f8fafc)",
              color: "inherit",
              fontSize: 11,
              cursor: "pointer",
            }}
          >
            +512
          </button>
          <button
            type="button"
            data-testid="rx7800xt-extend-think-double"
            onClick={() => setThinkBudget(extendThinkingBudget(thinkBudget === 0 ? 512 : config.thinkBudget, "double"))}
            style={{
              padding: "3px 8px",
              borderRadius: 999,
              border: "1px solid var(--line, rgba(15, 23, 42, 0.14))",
              background: "var(--bg-subtle, #f8fafc)",
              color: "inherit",
              fontSize: 11,
              cursor: "pointer",
            }}
          >
            2倍
          </button>
        </div>

        <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          <span>Temp</span>
          <input
            type="range"
            aria-label="Temperature"
            data-testid="rx7800xt-temperature-slider"
            min={DESKTOP_TEMPERATURE_SLIDER.min}
            max={DESKTOP_TEMPERATURE_SLIDER.max}
            step={DESKTOP_TEMPERATURE_SLIDER.step}
            value={config.temperature}
            onChange={(e) => setTemperature(clampTemperature(Number(e.target.value)))}
            style={{ width: 96 }}
          />
          <span style={{ minWidth: 34, fontVariantNumeric: "tabular-nums" }}>
            {config.temperature.toFixed(2)}
          </span>
        </label>
      </div>

      {/* Optional Multi-LoRA Stack Panel (OS-Software JA + omp-v3 etc.) */}
      {loraPanelOpen && (
        <div
          data-testid="rx7800xt-lora-panel"
          style={{
            display: "flex",
            flexDirection: "column",
            gap: 6,
            padding: "8px 10px",
            borderRadius: 10,
            border: "1px solid var(--line, rgba(15, 23, 42, 0.12))",
            background: "var(--bg-subtle, #f8fafc)",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
            <span style={{ fontWeight: 600 }}>マルチLoRAスタック（GGUF / .lhl 複数同時適用）</span>
            <button
              type="button"
              data-testid="rx7800xt-lora-add"
              onClick={handleAddLora}
              style={{
                padding: "2px 8px",
                borderRadius: 6,
                border: "1px solid var(--line, rgba(15, 23, 42, 0.16))",
                background: "var(--surface, #ffffff)",
                color: "inherit",
                fontSize: 11,
                cursor: "pointer",
              }}
            >
              + LoRAを追加
            </button>
          </div>
          {loras.length === 0 ? (
            <div style={{ opacity: 0.72, fontSize: 11 }}>
              未設定（日本語Fix LoRA と omp-v3-lora 等を複数行で重ね掛け可能）
            </div>
          ) : (
            loras.map((entry, idx) => (
              <div
                key={idx}
                data-testid={`rx7800xt-lora-row-${idx}`}
                style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 6 }}
              >
                <input
                  type="checkbox"
                  aria-label={`LoRA ${idx + 1} 有効`}
                  checked={entry.enabled}
                  onChange={(e) => handleUpdateLora(idx, { enabled: e.target.checked })}
                />
                <input
                  type="text"
                  aria-label={`LoRA ${idx + 1} パス`}
                  placeholder="/path/to/Qwen4-35B-A3B-omp-v3-lora-f16.gguf"
                  value={entry.path}
                  onChange={(e) => handleUpdateLora(idx, { path: e.target.value })}
                  style={{
                    flex: "1 1 220px",
                    minWidth: 160,
                    padding: "3px 6px",
                    borderRadius: 6,
                    border: "1px solid var(--line, rgba(15, 23, 42, 0.16))",
                    background: "var(--surface, #ffffff)",
                    color: "inherit",
                    fontSize: 11,
                  }}
                />
                <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                  <span style={{ fontSize: 11 }}>倍率</span>
                  <input
                    type="range"
                    aria-label={`LoRA ${idx + 1} 倍率`}
                    min={DESKTOP_LORA_SCALE_SLIDER.min}
                    max={DESKTOP_LORA_SCALE_SLIDER.max}
                    step={DESKTOP_LORA_SCALE_SLIDER.step}
                    value={entry.scale}
                    onChange={(e) => handleUpdateLora(idx, { scale: clampLoraScale(Number(e.target.value)) })}
                    style={{ width: 68 }}
                  />
                  <span style={{ minWidth: 28, fontSize: 11, fontVariantNumeric: "tabular-nums" }}>
                    {entry.scale.toFixed(2)}
                  </span>
                </label>
                <button
                  type="button"
                  aria-label={`LoRA ${idx + 1} を削除`}
                  onClick={() => handleRemoveLora(idx)}
                  style={{ padding: "1px 6px", borderRadius: 4, fontSize: 11, cursor: "pointer" }}
                >
                  ×
                </button>
              </div>
            ))
          )}
        </div>
      )}

      {/* Row 3: Remembered last-loaded model + VRAM/0-SSD summary badge */}
      <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 8 }}>
        {rememberedModel && (
          <div
            data-testid="rx7800xt-remembered-model"
            style={{ display: "inline-flex", alignItems: "center", gap: 6, opacity: 0.92 }}
          >
            <span>前回モデル: {rememberedModel.name}</span>
            {!isRememberedCurrentlyLoaded && onReloadRememberedModel && (
              <button
                type="button"
                data-testid="rx7800xt-reload-remembered-model"
                onClick={() => onReloadRememberedModel(rememberedModel)}
                style={{ padding: "2px 7px", borderRadius: 5, fontSize: 11, cursor: "pointer" }}
              >
                再ロード
              </button>
            )}
            <button
              type="button"
              aria-label="記憶済みモデルをクリア"
              onClick={handleForgetModel}
              style={{ padding: "1px 5px", borderRadius: 4, fontSize: 11, cursor: "pointer" }}
            >
              ×
            </button>
          </div>
        )}

        <span
          data-testid="rx7800xt-mix-summary-badge"
          title={`ピーク予測 ${config.budget.estimatedPeakMib} / ${config.budget.safeCapMib} MiB (MTP: ${config.mtpMode})`}
          style={{ opacity: 0.85, marginLeft: "auto" }}
        >
          {thinkBudget === 0
            ? config.summaryBadgeJa.replace(/思考:\d+/, "思考:上限なし")
            : config.summaryBadgeJa}
        </span>
      </div>
    </div>
  );
};

export default Rx7800XtMixDesktopBar;
