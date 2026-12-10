export type DesktopOsProfileId =
  | "windows_11_wddm"
  | "ubuntu_2404_display"
  | "ubuntu_2404_headless";

export type DesktopKvFormat = "fp16" | "int8" | "k8v4";
export type DesktopKvRequest = "auto" | DesktopKvFormat;
export type DesktopMixPresetId = "chat" | "code" | "deep" | "longctx";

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
  summaryBadgeJa: string;
}

export const DESKTOP_OS_CAPS_MIB: Readonly<Record<DesktopOsProfileId, number>>;
export const DESKTOP_KV_MIB_PER_1K: Readonly<Record<DesktopKvFormat, number>>;
export const DESKTOP_THINK_BUDGET_OPTIONS: readonly number[];
export const DESKTOP_MIX_PRESETS: Readonly<Record<DesktopMixPresetId, DesktopMixPreset>>;

export function resolveDesktopSafeCapMib(osProfile?: string): number;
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
}): DesktopMixRuntimeConfig;
