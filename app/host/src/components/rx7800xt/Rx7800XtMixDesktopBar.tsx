import { useEffect, useMemo, useRef, useState, type FC } from "react";
import {
  buildDesktopMixRuntimeConfig,
  clampTemperature,
  clampThinkBudget,
  clearLastLoadedModel,
  DESKTOP_KV_OPTIONS,
  DESKTOP_MIX_PRESETS,
  DESKTOP_TEMPERATURE_SLIDER,
  DESKTOP_THINK_BUDGET_SLIDER,
  DESKTOP_TRACK14_YARN_TARGET_CTX_OPTIONS,
  extendThinkingBudget,
  loadDesktopMixUiPrefs,
  loadLastLoadedModel,
  saveDesktopMixUiPrefs,
  type DesktopKvRequest,
  type DesktopMixPresetId,
  type DesktopMixRuntimeConfig,
  type DesktopOsProfileId,
  type RememberedModelRecord,
  type Track14OptInConfig,
  type Track14YarnTargetCtx,
} from "../../lib/mixServeDesktopBridge.mjs";

export interface Rx7800XtMixBarToggleButtonProps {
  isOpen: boolean;
  alwaysShow: boolean;
  onToggle: () => void;
  summaryHint?: string;
  "aria-controls"?: string;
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
  "aria-controls": ariaControls,
}) => {
  const active = isOpen || alwaysShow;
  return (
    <button
      type="button"
      className="rx7800xt-mix-bar-toggle-btn"
      data-testid="rx7800xt-mix-bar-toggle"
      aria-expanded={active}
      aria-controls={ariaControls}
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
  rememberedModelRev?: number;
  onReloadRememberedModel?: (model: RememberedModelRecord) => void;
  onClearRememberedModel?: () => void;
  onApplyConfig?: (config: DesktopMixRuntimeConfig) => void;
  vramPoolGb?: number;
}

const PRESET_ORDER: DesktopMixPresetId[] = ["chat", "code", "deep", "longctx"];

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
  rememberedModelRev = 0,
  onReloadRememberedModel,
  onClearRememberedModel,
  onApplyConfig,
  vramPoolGb,
}) => {
  const savedPrefs = useMemo(() => {
    try { return loadDesktopMixUiPrefs(); }
    catch {
      return {
        alwaysShowMixBar: false,
        presetId: "chat" as DesktopMixPresetId,
        thinkBudget: undefined,
        temperature: undefined,
        kvFormat: "auto" as DesktopKvRequest,
        track14: {
          enableLosslessSampler: false,
          enableCompositeDrafter: false,
          enableQualityGuards: false,
          enableJsonGrammarMask: false,
          enableServeSession: false,
          enableYarnLeansparse: false,
          yarnTargetCtx: null,
        },
      };
    }
  }, []);
  const [presetId, setPresetId] = useState<DesktopMixPresetId>(
    initialPreset ?? savedPrefs.presetId
  );
  const [thinkBudget, setThinkBudget] = useState<number | undefined>(savedPrefs.thinkBudget);
  const [temperature, setTemperature] = useState<number | undefined>(savedPrefs.temperature);
  const [kvFormat, setKvFormat] = useState<DesktopKvRequest>(savedPrefs.kvFormat);
  const [track14, setTrack14] = useState<Track14OptInConfig>(savedPrefs.track14);
  const [internalAlwaysShow, setInternalAlwaysShow] = useState<boolean>(
    savedPrefs.alwaysShowMixBar
  );
  const [rememberedModel, setRememberedModel] = useState<RememberedModelRecord | null>(() => {
    try { return loadLastLoadedModel(); } catch { return null; }
  });

  const alwaysShow = controlledAlwaysShow ?? internalAlwaysShow;

  const config = useMemo(
    () =>
      buildDesktopMixRuntimeConfig({
        presetId,
        osProfile,
        thinkBudget,
        temperature,
        kvFormat,
        track14,
      }),
    [presetId, osProfile, thinkBudget, temperature, kvFormat, track14]
  );

  useEffect(() => {
    try {
      saveDesktopMixUiPrefs({
        alwaysShowMixBar: alwaysShow,
        presetId,
        thinkBudget,
        temperature,
        kvFormat,
        track14,
      });
    } catch { /* restricted WebKitGTK storage */ }
  }, [alwaysShow, presetId, thinkBudget, temperature, kvFormat, track14]);

  useEffect(() => {
    try { setRememberedModel(loadLastLoadedModel()); } catch { setRememberedModel(null); }
  }, [currentModelPath, isOpen, rememberedModelRev]);

  const onApplyConfigRef = useRef(onApplyConfig);
  onApplyConfigRef.current = onApplyConfig;
  const hasUserInteractedRef = useRef(false);

  useEffect(() => {
    if (!hasUserInteractedRef.current) {
      return;
    }
    onApplyConfigRef.current?.(config);
  }, [config]);

  if (!isOpen && !alwaysShow) {
    return null;
  }

  const handlePresetClick = (id: DesktopMixPresetId) => {
    hasUserInteractedRef.current = true;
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
    try { clearLastLoadedModel(); } catch { /* restricted WebKitGTK storage */ }
    setRememberedModel(null);
    onClearRememberedModel?.();
  };

  const safeThinkBudget = Number.isFinite(config.thinkBudget) ? config.thinkBudget : 1024;
  const safeTemperature = Number.isFinite(config.temperature) ? config.temperature : DESKTOP_TEMPERATURE_SLIDER.min;
  const safePeakMib = Number.isFinite(config.budget.estimatedPeakMib) ? config.budget.estimatedPeakMib : 0;
  const safeCeilingMib = Number.isFinite(config.budget.safeCeilingMib) ? config.budget.safeCeilingMib : 0;
  const safeCapMib = Number.isFinite(config.budget.safeCapMib) ? config.budget.safeCapMib : 0;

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
            if (!item) return null;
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
            onChange={(e) => {
              hasUserInteractedRef.current = true;
              setKvFormat(e.target.value as DesktopKvRequest);
            }}
            style={{
              fontSize: 12,
              padding: "3px 8px",
              borderRadius: 8,
              border: "1px solid var(--line, rgba(15, 23, 42, 0.14))",
              background: "var(--bg-subtle, #f8fafc)",
              color: "inherit",
            }}
          >
            {DESKTOP_KV_OPTIONS.map((opt) => (
              <option key={opt} value={opt}>
                {opt.toUpperCase()}
              </option>
            ))}
          </select>
        </label>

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
            value={thinkBudget === 0 ? 0 : safeThinkBudget}
            onChange={(e) => {
              const v = Number(e.target.value);
              if (!Number.isFinite(v)) return;
              hasUserInteractedRef.current = true;
              setThinkBudget(v <= 0 ? 0 : clampThinkBudget(v));
            }}
            style={{ width: 120 }}
          />
          <span style={{ minWidth: 58, fontVariantNumeric: "tabular-nums" }}>
            {thinkBudget === 0 ? "上限なし" : `${safeThinkBudget} tok`}
          </span>
        </label>

        <div style={{ display: "inline-flex", gap: 4 }}>
          <button
            type="button"
            data-testid="rx7800xt-extend-think-step"
            onClick={() => {
              hasUserInteractedRef.current = true;
              const next = extendThinkingBudget(thinkBudget === 0 ? 512 : safeThinkBudget, "step");
              setThinkBudget(Number.isFinite(next) ? clampThinkBudget(next) : safeThinkBudget);
            }}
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
            onClick={() => {
              hasUserInteractedRef.current = true;
              const next = extendThinkingBudget(thinkBudget === 0 ? 512 : safeThinkBudget, "double");
              setThinkBudget(Number.isFinite(next) ? clampThinkBudget(next) : safeThinkBudget);
            }}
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
            value={safeTemperature}
            onChange={(e) => {
              const v = Number(e.target.value);
              if (!Number.isFinite(v)) return;
              hasUserInteractedRef.current = true;
              setTemperature(clampTemperature(v));
            }}
            style={{ width: 96 }}
          />
          <span style={{ minWidth: 34, fontVariantNumeric: "tabular-nums" }}>
            {safeTemperature.toFixed(2)}
          </span>
        </label>
      </div>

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
          title={`ピーク予測 ${safePeakMib} / ${safeCeilingMib} MiB (上限 ${safeCapMib} MiB, MTP: ${config.mtpMode})${typeof vramPoolGb === "number" && Number.isFinite(vramPoolGb) && vramPoolGb > 16 ? ` · マルチGPUプール ${vramPoolGb.toFixed(1)} GiB` : ""}${config.budget.fitsWithMargin ? "" : " ⚠ 安全マージン超過"}`}
          style={{ opacity: 0.85, marginLeft: "auto" }}
        >
          {typeof config.summaryBadgeJa === "string"
            ? (thinkBudget === 0
              ? config.summaryBadgeJa.replace(/思考:\d+/, "思考:上限なし")
              : config.summaryBadgeJa)
            : ""}
        </span>
      </div>

      {/* Row 4: Collapsible Track 1-4 Opt-In flags (strictly default OFF) */}
      <details data-testid="rx7800xt-track14-optin-panel" style={{ fontSize: 11, opacity: 0.92 }}>
        <summary style={{ cursor: "pointer", userSelect: "none" }}>
          Track 1–4 Opt-In（既定 OFF・Linear-Only）
          {Array.isArray(config.track14Argv) && config.track14Argv.length > 0 ? ` [${config.track14Argv.length}有効]` : ""}
        </summary>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 10, paddingTop: 6 }}>
          {(
            [
              ["enableLosslessSampler", "Lossless Sampler"],
              ["enableCompositeDrafter", "Composite Drafter (Linear)"],
              ["enableQualityGuards", "Quality Guards"],
              ["enableJsonGrammarMask", "JSON Mask"],
              ["enableServeSession", "Serve Session"],
              ["enableYarnLeansparse", "YaRN + LeanSparse"],
            ] as const
          ).map(([key, label]) => (
            <label key={key} style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
              <input
                type="checkbox"
                data-testid={`rx7800xt-track14-${key}`}
                checked={Boolean(track14[key])}
                onChange={(e) => {
                  hasUserInteractedRef.current = true;
                  const checked = e.target.checked;
                  setTrack14((prev) => ({
                    ...prev,
                    [key]: checked,
                    ...(key === "enableYarnLeansparse" && checked && prev.yarnTargetCtx === null
                      ? { yarnTargetCtx: 524288 as Track14YarnTargetCtx }
                      : {}),
                  }));
                }}
              />
              <span>{label}</span>
            </label>
          ))}
          {track14.enableYarnLeansparse && (
            <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
              <span>YaRN Ctx</span>
              <select
                aria-label="YaRN Target Context"
                data-testid="rx7800xt-track14-yarn-ctx"
                value={track14.yarnTargetCtx ?? 524288}
                onChange={(e) => {
                  const nextCtx = Number(e.target.value);
                  if (!Number.isFinite(nextCtx) || nextCtx <= 0) return;
                  hasUserInteractedRef.current = true;
                  setTrack14((prev) => ({
                    ...prev,
                    yarnTargetCtx: nextCtx as Track14YarnTargetCtx,
                  }));
                }}
                style={{ fontSize: 11, borderRadius: 4, padding: "1px 4px" }}
              >
                {DESKTOP_TRACK14_YARN_TARGET_CTX_OPTIONS.map((ctx) => (
                  <option key={ctx} value={ctx}>
                    {ctx === 262144 ? "256K" : ctx === 524288 ? "512K" : "1M"}
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>
      </details>
    </div>
  );
};
