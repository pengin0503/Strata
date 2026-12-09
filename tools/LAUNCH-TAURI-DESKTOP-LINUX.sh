#!/usr/bin/env bash
# Safe Linux launcher for Strata Tauri Native Desktop App on Ubuntu 24.04 + AMD iGPU / Wayland.
# Applies WebKitGTK DMABUF fallback only when unset so explicit user env overrides always win.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RELEASE_DIR="${REPO_ROOT}/app/desktop/src-tauri/target/release"
APP_BIN="${STRATA_DESKTOP_BIN:-}"
DRY_RUN=0
PASS_ARGS=()

for arg in "$@"; do
  if [[ "${arg}" == "--dry-run" ]]; then
    DRY_RUN=1
  else
    PASS_ARGS+=("${arg}")
  fi
done

if [[ -z "${APP_BIN}" ]]; then
  for candidate in "${RELEASE_DIR}/strata-desktop" "${RELEASE_DIR}/strata" "${RELEASE_DIR}/Strata"; do
    if [[ -x "${candidate}" ]]; then
      APP_BIN="${candidate}"
      break
    fi
  done
fi

export WEBKIT_DISABLE_DMABUF_RENDERER="${WEBKIT_DISABLE_DMABUF_RENDERER:-1}"
if [[ "${STRATA_FORCE_CPU_WEBKIT:-0}" == "1" ]]; then
  export WEBKIT_SKIA_ENABLE_CPU_RENDERING="${WEBKIT_SKIA_ENABLE_CPU_RENDERING:-1}"
  export WEBKIT_DISABLE_COMPOSITING_MODE="${WEBKIT_DISABLE_COMPOSITING_MODE:-1}"
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[strata-desktop-launch] DRY_RUN=1"
  echo "  APP_BIN=${APP_BIN:-<not-built-yet>}"
  echo "  WEBKIT_DISABLE_DMABUF_RENDERER=${WEBKIT_DISABLE_DMABUF_RENDERER}"
  echo "  STRATA_FORCE_CPU_WEBKIT=${STRATA_FORCE_CPU_WEBKIT:-0}"
  exit 0
fi

if [[ -z "${APP_BIN}" || ! -x "${APP_BIN}" ]]; then
  echo "[strata-desktop-launch] Native binary not found under ${RELEASE_DIR}." >&2
  echo "  Build first with: bash tools/BUILD-TAURI-DESKTOP-LINUX.sh" >&2
  exit 1
fi

exec "${APP_BIN}" ${PASS_ARGS[@]+"${PASS_ARGS[@]}"}
