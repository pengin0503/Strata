#!/usr/bin/env bash
# One-command local build script for Strata Tauri Native Desktop App (.deb / .AppImage) on Ubuntu 24.04 LTS.
# Builds a standalone native desktop binary (not a browser tab).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST_DIR="${REPO_ROOT}/app/host"
DESKTOP_DIR="${REPO_ROOT}/app/desktop"
CHECK_ONLY=0
BUNDLES="deb,appimage"
SKIP_FRONTEND_INSTALL="${SKIP_FRONTEND_INSTALL:-0}"

for arg in "$@"; do
  case "${arg}" in
    --check-only) CHECK_ONLY=1 ;;
    *) BUNDLES="${arg}" ;;
  esac
done

echo "[strata-desktop-linux] Repo root: ${REPO_ROOT}"

for cmd in node npm cargo rustc pkg-config; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "[strata-desktop-linux] ERROR: '${cmd}' is not installed or not in PATH." >&2
    exit 1
  fi
done

if ! pkg-config --exists webkit2gtk-4.1 2>/dev/null && ! pkg-config --exists webkit2gtk-4.0 2>/dev/null; then
  echo "[strata-desktop-linux] Missing WebKitGTK dev libraries. Install with:" >&2
  echo "  sudo apt-get update && sudo apt-get install -y libwebkit2gtk-4.1-dev build-essential curl wget file libxdo-dev libssl-dev libayatana-appindicator3-dev librsvg2-dev" >&2
  exit 1
fi

if [[ "${BUNDLES}" == *"appimage"* ]] && ! command -v fusermount >/dev/null 2>&1 && ! command -v fusermount3 >/dev/null 2>&1; then
  echo "[strata-desktop-linux] NOTE: FUSE not detected; run AppImage with --appimage-extract-and-run or install libfuse2t64." >&2
fi

echo "[strata-desktop-linux] Node: $(node -v) | Rust: $(rustc --version)"

if [[ "${CHECK_ONLY}" == "1" ]]; then
  echo "[strata-desktop-linux] --check-only preflight passed."
  exit 0
fi

pushd "${HOST_DIR}" >/dev/null
if [[ "${SKIP_FRONTEND_INSTALL}" != "1" ]]; then
  echo "[strata-desktop-linux] Installing app/host dependencies..."
  npm ci
fi
echo "[strata-desktop-linux] Building app/host frontend bundle..."
npm run build
popd >/dev/null

pushd "${DESKTOP_DIR}" >/dev/null
echo "[strata-desktop-linux] Building Tauri native desktop app (bundles=${BUNDLES})..."
if [[ -f "${DESKTOP_DIR}/package.json" ]]; then
  npm ci
  npx tauri build --bundles "${BUNDLES}"
else
  cargo tauri build --bundles "${BUNDLES}"
fi
popd >/dev/null

echo "[strata-desktop-linux] Build complete!"
echo "  Native binary : ${DESKTOP_DIR}/src-tauri/target/release/"
echo "  Bundles       : ${DESKTOP_DIR}/src-tauri/target/release/bundle/"
echo "  Safe launcher : bash tools/LAUNCH-TAURI-DESKTOP-LINUX.sh"
