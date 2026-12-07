#!/usr/bin/env bash
# =============================================================================
# APPLY-WAVE-Z-PATCHES.sh
# Turnkey idempotent patch applier for PR #20 (Wave O-W + Wave Y + Wave Z)
# =============================================================================
# Applies all large-file Wave O-W patches (skipping stale 02_core_mtp_and_cpu_pool
# which is superseded cleanly by Wave Z), Wave Y patches, and all Wave Z
# adversarial-review fix patches cleanly on top of PR #20.
#
# Usage:
#   bash tools/APPLY-WAVE-Z-PATCHES.sh          # apply all patches
#   bash tools/APPLY-WAVE-Z-PATCHES.sh --check  # dry-run verification only
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

CHECK_ONLY=0
if [[ "${1:-}" == "--check" || "${1:-}" == "--dry-run" ]]; then
  CHECK_ONLY=1
fi

# Fast idempotency check: if all Wave Z patches are already applied, exit cleanly.
all_z_applied=1
z_count=0
for p in patches/wave_z/*.patch; do
  [[ -f "$p" ]] || continue
  z_count=$((z_count + 1))
  if ! git apply --reverse --check "$p" >/dev/null 2>&1; then
    all_z_applied=0
    break
  fi
done
if [[ "$z_count" -gt 0 && "$all_z_applied" == "1" ]]; then
  echo "[SKIP] All ${z_count} Wave Z patches are already applied cleanly."
  exit 0
fi

apply_one() {
  local p="$1"
  [[ -f "$p" ]] || return 0
  if git apply --reverse --check "$p" >/dev/null 2>&1; then
    echo "[SKIP] already applied: $p"
    return 0
  fi
  if [[ "$CHECK_ONLY" == "1" ]]; then
    if git apply --check "$p" >/dev/null 2>&1; then
      echo "[OK]   would apply cleanly: $p"
      return 0
    else
      echo "[FAIL] cannot apply: $p" >&2
      git apply --check "$p" >&2 || true
      return 1
    fi
  fi
  git apply "$p"
  echo "[APPLIED] $p"
}

echo "=== Stage 1: Wave O-W large-file patches (01, 03..11; 02 superseded by Wave Z) ==="
for p in patches/wave_ow/*.patch; do
  [[ "$(basename "$p")" == "02_core_mtp_and_cpu_pool.patch" ]] && { echo "[SKIP] superseded by Wave Z: $p"; continue; }
  apply_one "$p"
done

echo "=== Stage 2: Wave Y patches ==="
for p in patches/wave_y/*.patch; do
  apply_one "$p"
done

echo "=== Stage 3: Wave Z adversarial-review fix patches ==="
for p in patches/wave_z/*.patch; do
  apply_one "$p"
done

echo "=== DONE: All Wave O-W / Y / Z patches verified ==="
