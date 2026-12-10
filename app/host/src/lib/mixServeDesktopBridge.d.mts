export type DesktopOsProfileId =
  | "windows_11_wddm"
  | "ubuntu_2404_display"
  | "ubuntu_2404_headless";

export type DesktopKvFormat = "fp16" | "int8" | "k8v4";
export type DesktopKvRequest = "auto" | DesktopKvFormat;
export type DesktopMixPresetId = "chat" | "code" | "deep" | "longctx";
export type ExtendThinkingMode = "step" | "double";
export type Track14SamplerPreset = "exact_greedy" | "code_json" | "ja_chat" | "think_reasoning";
export type Track14YarnTargetCtx = 262144 | 524288 | 1048576;

export interface Track14OptInConfig {
  enableLosslessSampler: boolean;
  enableCompositeDrafter: boolean;
  enableQualityGuards: boolean;
  enableJsonGrammarMask: boolean;
  enableServeSession: boolean;
  enableYarnLeansparse: boolean;
  samplerPreset: Track14SamplerPreset | null;
  yarnTargetCtx: Track14YarnTargetCtx | null;
}

export type Track14OptInInput = Partial<Track14OptInConfig> & {
  treeVerify?: boolean;
};

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem?(key: string): void;
}

export interface SliderSpec {
  readonly min: number;
  readonly max: number;
  readonly step: number;
  readonly default: number;
}

export interface RememberedModelRecord {
  path: string;
  name: string;
  plePath: string | null;
  format: string;
  loadedAt: string;
}

export interface DesktopMixUiPrefs {
  alwaysShowMixBar: boolean;
  presetId: DesktopMixPresetId;
  thinkBudget?: number;
  temperature?: number;
  kvFormat: DesktopKvRequest;
  track14: Track14OptInConfig;
}

export interface ThinkingSpeedSummary {
  headerLabelJa: string;
  speedBadge: string;
  isTruncated: boolean;
}

export interface DesktopMixPreset {
  readonly id: DesktopMixPresetId;
  readonly labelJa: string;
  readonly labelEn: string;
  readonly temperature: number;
  readonly thinkBudget: number;
  readonly nCtx: number;
  readonly kvFormat: DesktopKvRequest;
  readonly frspecProfile: string;
  readonly mtpRejectionSampling: boolean;
}

export interface DesktopMixVramBudget {
  osProfile: DesktopOsProfileId;
  safeCapMib: number;
  safeCeilingMib: number;
  nCtx: number;
  kvFormat: DesktopKvFormat;
  prefillChunk: number;
  residentMib: number;
  estimatedPeakMib: number;
  fitsWithMargin: boolean;
  zeroSsdGuaranteed: boolean;
}

export interface DesktopMixRuntimeConfig {
  presetId: DesktopMixPresetId;
  labelJa: string;
  labelEn: string;
  temperature: number;
  thinkBudget: number;
  frspecProfile: string;
  mtpMode: "rejection" | "greedy";
  budget: DesktopMixVramBudget;
  env: Record<string, string>;
  unsetEnv: string[];
  track14: Track14OptInConfig;
  track14Argv: string[];
  summaryBadgeJa: string;
}

export const DESKTOP_OS_CAPS_MIB: Readonly<Record<DesktopOsProfileId, number>>;
export const DESKTOP_KV_OPTIONS: readonly DesktopKvRequest[];
export const DESKTOP_THINK_BUDGET_SLIDER: Readonly<SliderSpec>;
export const DESKTOP_TEMPERATURE_SLIDER: Readonly<SliderSpec>;
export const DESKTOP_MIX_PRESETS: Readonly<Record<DesktopMixPresetId, DesktopMixPreset>>;
export const DESKTOP_TRACK14_SAMPLER_PRESETS: readonly Track14SamplerPreset[];
export const DESKTOP_TRACK14_YARN_TARGET_CTX_OPTIONS: readonly Track14YarnTargetCtx[];
export const DEFAULT_TRACK14_OPT_IN: Readonly<Track14OptInConfig>;

export function normalizeTrack14OptIn(
  raw?: Track14OptInInput | null,
  opts?: { strict?: boolean }
): Track14OptInConfig;

export function clampThinkBudget(value: number): number;
export function clampTemperature(value: number): number;
export function extendThinkingBudget(current: number, mode?: ExtendThinkingMode): number;

export function saveLastLoadedModel(
  model: { path: string; name?: string; plePath?: string | null; format?: string; loadedAt?: string },
  storage?: StorageLike
): RememberedModelRecord | null;
export function loadLastLoadedModel(storage?: StorageLike): RememberedModelRecord | null;
export function clearLastLoadedModel(storage?: StorageLike): void;

export function loadDesktopMixUiPrefs(storage?: StorageLike): DesktopMixUiPrefs;
export function saveDesktopMixUiPrefs(
  prefs: Partial<DesktopMixUiPrefs>,
  storage?: StorageLike
): DesktopMixUiPrefs | null;

export function formatThinkingSpeedSummary(opts?: {
  thinkingTokens?: number;
  elapsedMs?: number;
  prefillTokS?: number | null;
  decodeTokS?: number | null;
  truncated?: boolean;
}): ThinkingSpeedSummary;

export function selectDesktopKvFormat(nCtx: number, requested?: string): DesktopKvFormat;
export function computeDesktopMixVramBudget(opts?: {
  nCtx?: number;
  kvFormat?: string;
  osProfile?: string;
  requestedChunk?: number;
}): DesktopMixVramBudget;
export function buildDesktopMixRuntimeConfig(opts?: {
  presetId?: DesktopMixPresetId;
  osProfile?: string;
  nCtx?: number;
  kvFormat?: DesktopKvRequest;
  thinkBudget?: number;
  temperature?: number;
  frspecProfile?: string;
  track14?: Track14OptInInput | null;
}): DesktopMixRuntimeConfig;
