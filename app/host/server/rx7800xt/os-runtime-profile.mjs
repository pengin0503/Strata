/**
 * RX 7800 XT Dual-OS Auto-Detection & Strictly Separated Runtime Profiles
 * Target repository: pengin0503/Strata (Desktop UI / Host Server)
 *
 * Design invariants:
 * - Zero external dependencies (pure Node.js ESM).
 * - OS numeric profiles are strictly separated (no shared base object / no merge).
 * - All profile tables, profile entries, and returned summaries are frozen via Object.freeze.
 */

export const OS_RUNTIME_PROFILES = Object.freeze({
  win11_wddm: Object.freeze({
    id: 'win11_wddm',
    platform: 'win32',
    displayAttachedOnDgpu: true,
    vramCapGiB: 14.50,
    vramCapMiB: 14848,
    ramSoftCapGiB: 24.50,
    ramHardCapGiB: 25.50,
    telemetrySource: 'hwinfo_vsb',
    hipGraphAllowed: false,
    hipGraphDefault: false,
    palDisableSdma: true,
    defaultModelsDir: 'K:\\Models',
    modelsReadOnly: true,
    tMemMaxC: 84,
    pptMaxW: 212,
    electricityRateJpyPerKwh: 31,
  }),

  linux_rocm_display: Object.freeze({
    id: 'linux_rocm_display',
    platform: 'linux',
    displayAttachedOnDgpu: true,
    vramCapGiB: 15.00,
    vramCapMiB: 15360,
    ramSoftCapGiB: 25.50,
    ramHardCapGiB: 26.50,
    telemetrySource: 'linux_sysfs_amdsmi',
    hipGraphAllowed: true,
    hipGraphDefault: false,
    palDisableSdma: false,
    defaultModelsDir: '/mnt/win_k/Models',
    modelsReadOnly: true,
    tMemMaxC: 84,
    pptMaxW: 212,
    electricityRateJpyPerKwh: 31,
  }),

  linux_rocm_headless: Object.freeze({
    id: 'linux_rocm_headless',
    platform: 'linux',
    displayAttachedOnDgpu: false,
    vramCapGiB: 15.50,
    vramCapMiB: 15872,
    ramSoftCapGiB: 25.50,
    ramHardCapGiB: 26.50,
    telemetrySource: 'linux_sysfs_amdsmi',
    hipGraphAllowed: true,
    hipGraphDefault: false,
    palDisableSdma: false,
    defaultModelsDir: '/mnt/win_k/Models',
    modelsReadOnly: true,
    tMemMaxC: 84,
    pptMaxW: 212,
    electricityRateJpyPerKwh: 31,
  }),
});

export const OS_RUNTIME_PROFILE_IDS = Object.freeze(Object.keys(OS_RUNTIME_PROFILES));

const FORBIDDEN_TRUTHY_ALL_OS_FLAGS = Object.freeze([
  Object.freeze({
    key: 'STRATA_KV_FP8',
    reasonJa: '全OSで KV Cache FP8 量子化（STRATA_KV_FP8=1）は禁止されています。',
    reasonEn: 'KV cache FP8 quantization (STRATA_KV_FP8=1) is forbidden on all OS profiles.',
  }),
  Object.freeze({
    key: 'STRATA_HC_Q8',
    reasonJa: '全OSで HC Q8 モード（STRATA_HC_Q8=1）は禁止されています。',
    reasonEn: 'HC Q8 mode (STRATA_HC_Q8=1) is forbidden on all OS profiles.',
  }),
]);

const FORBIDDEN_PRESENT_ALL_OS_VARS = Object.freeze([
  Object.freeze({
    key: 'STRATA_DRIVE_TEMP',
    reasonJa: '全OSで STRATA_DRIVE_TEMP の設定は禁止されています。',
    reasonEn: 'Setting STRATA_DRIVE_TEMP is forbidden on all OS profiles.',
  }),
  Object.freeze({
    key: 'GPU_MAX_HW_QUEUES',
    reasonJa: '全OSで GPU_MAX_HW_QUEUES の設定は禁止されています。',
    reasonEn: 'Setting GPU_MAX_HW_QUEUES is forbidden on all OS profiles.',
  }),
  Object.freeze({
    key: 'HSA_OVERRIDE_GFX_VERSION',
    reasonJa: '全OSで HSA_OVERRIDE_GFX_VERSION の設定は禁止されています（RX 7800 XT はネイティブ gfx1101）。',
    reasonEn: 'Setting HSA_OVERRIDE_GFX_VERSION is forbidden on all OS profiles (RX 7800 XT is native gfx1101).',
  }),
]);

const FORBIDDEN_TRUTHY_WIN11_WDDM_FLAGS = Object.freeze([
  Object.freeze({
    key: 'STRATA_HIP_GRAPH',
    reasonJa: 'Windows 11 WDDM プロファイルでは STRATA_HIP_GRAPH=1 は禁止されています。',
    reasonEn: 'STRATA_HIP_GRAPH=1 is forbidden on the Windows 11 WDDM profile.',
  }),
]);

function isTruthyFlag(value) {
  if (value === undefined || value === null) {
    return false;
  }
  const normalized = String(value).trim().toLowerCase();
  return normalized === '1' || normalized === 'true' || normalized === 'yes' || normalized === 'on';
}

function isFalsyFlag(value) {
  if (value === undefined || value === null) {
    return false;
  }
  const normalized = String(value).trim().toLowerCase();
  return normalized === '0' || normalized === 'false' || normalized === 'no' || normalized === 'off';
}

function hasNonEmptyValue(value) {
  return value !== undefined && value !== null && String(value).trim().length > 0;
}

function resolveProfile(profileOrId) {
  const id = typeof profileOrId === 'string'
    ? profileOrId
    : (profileOrId && typeof profileOrId === 'object' ? profileOrId.id : null);

  if (typeof id !== 'string' || !Object.prototype.hasOwnProperty.call(OS_RUNTIME_PROFILES, id)) {
    throw new RangeError(`Unknown OS runtime profile: ${String(id)}`);
  }
  return OS_RUNTIME_PROFILES[id];
}

/**
 * Retrieve a frozen OS runtime profile by ID.
 * @param {string} profileId
 */
export function getOsRuntimeProfile(profileId) {
  return resolveProfile(profileId);
}

/**
 * Auto-detect the strictly separated RX 7800 XT OS runtime profile.
 *
 * @param {object} [options]
 * @param {string} [options.platform=process.platform] - Node.js platform string ('win32' | 'linux').
 * @param {boolean} [options.displayAttachedOnDgpu] - Whether a display is attached to the dGPU (Linux only).
 * @param {Record<string, string | undefined>} [options.env=process.env] - Environment variables map.
 * @returns {Readonly<object>} Frozen OS runtime profile.
 */
export function detectOsRuntimeProfile(options = {}) {
  const {
    platform = process.platform,
    displayAttachedOnDgpu,
    env = process.env,
  } = options && typeof options === 'object' ? options : {};
  const safeEnv = env && typeof env === 'object' ? env : {};
  const normalizedPlatform = typeof platform === 'string' ? platform.trim().toLowerCase() : '';

  if (normalizedPlatform !== 'win32' && normalizedPlatform !== 'linux') {
    throw new RangeError(`Unsupported platform for RX 7800 XT runtime profile: ${String(platform)}`);
  }

  const explicitProfile = hasNonEmptyValue(safeEnv.STRATA_OS_PROFILE)
    ? String(safeEnv.STRATA_OS_PROFILE).trim()
    : null;

  if (explicitProfile !== null) {
    const resolved = resolveProfile(explicitProfile);
    if (resolved.platform !== normalizedPlatform) {
      throw new RangeError(
        `Profile "${resolved.id}" cannot be used on platform "${normalizedPlatform}" (strict OS separation).`,
      );
    }
    return resolved;
  }

  if (normalizedPlatform === 'win32') {
    return OS_RUNTIME_PROFILES.win11_wddm;
  }

  // Linux ROCm: strictly separate display-attached vs headless profiles.
  if (typeof displayAttachedOnDgpu === 'boolean') {
    return displayAttachedOnDgpu
      ? OS_RUNTIME_PROFILES.linux_rocm_display
      : OS_RUNTIME_PROFILES.linux_rocm_headless;
  }

  if (isTruthyFlag(safeEnv.STRATA_DGPU_DISPLAY)) {
    return OS_RUNTIME_PROFILES.linux_rocm_display;
  }
  if (isFalsyFlag(safeEnv.STRATA_DGPU_DISPLAY)) {
    return OS_RUNTIME_PROFILES.linux_rocm_headless;
  }

  const hasDisplaySession = hasNonEmptyValue(safeEnv.DISPLAY) || hasNonEmptyValue(safeEnv.WAYLAND_DISPLAY);
  return hasDisplaySession
    ? OS_RUNTIME_PROFILES.linux_rocm_display
    : OS_RUNTIME_PROFILES.linux_rocm_headless;
}

/**
 * Validate runtime environment variables against global and OS-specific forbidden flags.
 *
 * @param {string | Readonly<object>} profileId - Profile ID or profile object.
 * @param {Record<string, string | undefined>} [env={}] - Environment variables to validate.
 * @returns {Readonly<{ ok: boolean, profileId: string, violations: ReadonlyArray<Readonly<object>> }>}
 */
export function validateRuntimeEnvForProfile(profileId, env = {}) {
  const profile = resolveProfile(profileId);
  const safeEnv = env && typeof env === 'object' ? env : {};
  const violations = [];

  for (const rule of FORBIDDEN_TRUTHY_ALL_OS_FLAGS) {
    const rawValue = safeEnv[rule.key];
    if (isTruthyFlag(rawValue)) {
      violations.push(Object.freeze({
        key: rule.key,
        value: String(rawValue),
        scope: 'all_os',
        code: 'FORBIDDEN_FLAG_ALL_OS',
        reasonJa: rule.reasonJa,
        reasonEn: rule.reasonEn,
      }));
    }
  }

  for (const rule of FORBIDDEN_PRESENT_ALL_OS_VARS) {
    const rawValue = safeEnv[rule.key];
    if (hasNonEmptyValue(rawValue)) {
      violations.push(Object.freeze({
        key: rule.key,
        value: String(rawValue),
        scope: 'all_os',
        code: 'FORBIDDEN_VAR_ALL_OS',
        reasonJa: rule.reasonJa,
        reasonEn: rule.reasonEn,
      }));
    }
  }

  if (profile.id === 'win11_wddm') {
    for (const rule of FORBIDDEN_TRUTHY_WIN11_WDDM_FLAGS) {
      const rawValue = safeEnv[rule.key];
      if (isTruthyFlag(rawValue)) {
        violations.push(Object.freeze({
          key: rule.key,
          value: String(rawValue),
          scope: 'win11_wddm_only',
          code: 'FORBIDDEN_FLAG_WIN11_WDDM',
          reasonJa: rule.reasonJa,
          reasonEn: rule.reasonEn,
        }));
      }
    }
  }

  return Object.freeze({
    ok: violations.length === 0,
    profileId: profile.id,
    violations: Object.freeze(violations),
  });
}

const DRAWER_METADATA_BY_PROFILE = Object.freeze({
  win11_wddm: Object.freeze({
    osValueJa: 'Windows 11 (WDDM)',
    osValueEn: 'Windows 11 (WDDM)',
    telemetryValueJa: 'HWiNFO VSB (hwinfo_vsb)',
    telemetryValueEn: 'HWiNFO VSB (hwinfo_vsb)',
    displayValueJa: 'dGPU 画面出力あり (WDDM デスクトップ)',
    displayValueEn: 'dGPU Display Attached (WDDM Desktop)',
    modelsValueJa: 'K:\\Models (NTFS 読み取り専用)',
    modelsValueEn: 'K:\\Models (NTFS Read-Only)',
  }),
  linux_rocm_display: Object.freeze({
    osValueJa: 'Ubuntu Linux (ROCm / 画面出力あり)',
    osValueEn: 'Ubuntu Linux (ROCm / Display Attached)',
    telemetryValueJa: 'Linux sysfs / amd-smi (linux_sysfs_amdsmi)',
    telemetryValueEn: 'Linux sysfs / amd-smi (linux_sysfs_amdsmi)',
    displayValueJa: 'dGPU 画面出力あり (Linux デスクトップ)',
    displayValueEn: 'dGPU Display Attached (Linux Desktop)',
    modelsValueJa: '/mnt/win_k/Models (NTFS 読み取り専用)',
    modelsValueEn: '/mnt/win_k/Models (NTFS Read-Only)',
  }),
  linux_rocm_headless: Object.freeze({
    osValueJa: 'Ubuntu Linux (ROCm / ヘッドレス)',
    osValueEn: 'Ubuntu Linux (ROCm / Headless)',
    telemetryValueJa: 'Linux sysfs / amd-smi (linux_sysfs_amdsmi)',
    telemetryValueEn: 'Linux sysfs / amd-smi (linux_sysfs_amdsmi)',
    displayValueJa: 'ヘッドレス (dGPU 画面出力なし)',
    displayValueEn: 'Headless (No dGPU Display Output)',
    modelsValueJa: '/mnt/win_k/Models (NTFS 読み取り専用)',
    modelsValueEn: '/mnt/win_k/Models (NTFS Read-Only)',
  }),
});

/**
 * Build a bilingual (JA/EN) status summary object for the Desktop UI Drawer.
 *
 * @param {Readonly<object> | string} profile - Frozen runtime profile object or profile ID.
 * @returns {Readonly<object>} Frozen bilingual summary payload for Desktop UI Drawer.
 */
export function buildDrawerOsSummary(profile) {
  const resolved = resolveProfile(profile);
  const meta = DRAWER_METADATA_BY_PROFILE[resolved.id];
  const vramFormatted = `${resolved.vramCapGiB.toFixed(2)} GiB (${resolved.vramCapMiB} MiB)`;

  const os = Object.freeze({
    key: 'os',
    labelJa: 'OS名',
    labelEn: 'OS',
    valueJa: meta.osValueJa,
    valueEn: meta.osValueEn,
  });

  const vramCap = Object.freeze({
    key: 'vramCap',
    labelJa: 'VRAM上限',
    labelEn: 'VRAM Cap',
    valueJa: vramFormatted,
    valueEn: vramFormatted,
    vramCapGiB: resolved.vramCapGiB,
    vramCapMiB: resolved.vramCapMiB,
  });

  const telemetrySource = Object.freeze({
    key: 'telemetrySource',
    labelJa: 'テレメトリソース',
    labelEn: 'Telemetry Source',
    valueJa: meta.telemetryValueJa,
    valueEn: meta.telemetryValueEn,
    sourceId: resolved.telemetrySource,
  });

  const displayOutput = Object.freeze({
    key: 'displayOutput',
    labelJa: '画面出力状態',
    labelEn: 'Display Output',
    valueJa: meta.displayValueJa,
    valueEn: meta.displayValueEn,
    displayAttachedOnDgpu: resolved.displayAttachedOnDgpu,
  });

  const modelsPath = Object.freeze({
    key: 'modelsPath',
    labelJa: 'NTFS読み取り専用モデルパス',
    labelEn: 'Read-Only NTFS Models Path',
    valueJa: meta.modelsValueJa,
    valueEn: meta.modelsValueEn,
    path: resolved.defaultModelsDir,
    readOnly: resolved.modelsReadOnly,
  });

  return Object.freeze({
    profileId: resolved.id,
    os,
    vramCap,
    telemetrySource,
    displayOutput,
    modelsPath,
    items: Object.freeze([os, vramCap, telemetrySource, displayOutput, modelsPath]),
  });
}
