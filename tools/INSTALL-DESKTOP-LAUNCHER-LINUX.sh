#!/usr/bin/env bash
# Install a user-local Ubuntu .desktop launcher for Strata RX 7800 XT Native Desktop App.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAUNCHER_SH="${REPO_ROOT}/tools/LAUNCH-TAURI-DESKTOP-LINUX.sh"
OUT_FILE="${HOME}/.local/share/applications/strata-rx7800xt.desktop"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT_FILE="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: tools/INSTALL-DESKTOP-LAUNCHER-LINUX.sh [--out <path>] [--dry-run]"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

DESKTOP_CONTENT="[Desktop Entry]
Type=Application
Version=1.0
Name=Strata RX 7800 XT
Comment=Strata Local AI Desktop (Qwen4-35B-A3B mix-s / RX 7800 XT ROCm 10.2)
Exec=/usr/bin/env bash \"${LAUNCHER_SH}\"
Path=${REPO_ROOT}
Terminal=false
Categories=Development;Utility;
StartupNotify=true
"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  printf '%s' "${DESKTOP_CONTENT}"
  exit 0
fi

mkdir -p "$(dirname "${OUT_FILE}")"
printf '%s' "${DESKTOP_CONTENT}" > "${OUT_FILE}"
chmod 644 "${OUT_FILE}"
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$(dirname "${OUT_FILE}")" 2>/dev/null || true
fi
echo "[strata-desktop-linux] Installed launcher: ${OUT_FILE}"
