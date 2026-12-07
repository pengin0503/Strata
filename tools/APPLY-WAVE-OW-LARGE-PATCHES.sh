#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "${SCRIPT_DIR}/.." rev-parse --show-toplevel 2>/dev/null || (cd "${SCRIPT_DIR}/.." && pwd))"
PATCH_DIR="${REPO_ROOT}/patches/wave_ow"

MODE="apply"

usage() {
  cat <<'EOF'
Usage: APPLY-WAVE-OW-LARGE-PATCHES.sh [OPTIONS]

Idempotently apply, check, dry-run, or reverse Wave OW split large-file patches
located in patches/wave_ow/*.patch (processed in deterministic lexical order).

Options:
  --apply       Apply all unapplied patches idempotently (default)
  --check       Verify whether each patch is already applied or applies cleanly
  --dry-run     Simulate --apply without modifying the working tree
  --reverse     Reverse-apply all applied patches in reverse lexical order
  -h, --help    Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --apply)
      MODE="apply"
      shift
      ;;
    --check)
      MODE="check"
      shift
      ;;
    --dry-run)
      MODE="dry-run"
      shift
      ;;
    --reverse)
      MODE="reverse"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -d "${PATCH_DIR}" ]]; then
  echo "[ERROR] Patch directory not found: ${PATCH_DIR}" >&2
  exit 1
fi

mapfile -t PATCHES < <(LC_ALL=C find "${PATCH_DIR}" -maxdepth 1 -type f -name '*.patch' | LC_ALL=C sort)

if [[ ${#PATCHES[@]} -eq 0 ]]; then
  echo "[ERROR] No .patch files found in ${PATCH_DIR}" >&2
  exit 1
fi

cd "${REPO_ROOT}"

applied_count=0
skipped_count=0
reversed_count=0
ready_count=0
failed_count=0

if [[ "${MODE}" == "reverse" ]]; then
  for (( idx=${#PATCHES[@]}-1; idx>=0; idx-- )); do
    patch="${PATCHES[$idx]}"
    name="$(basename "${patch}")"
    if git apply --reverse --check "${patch}" >/dev/null 2>&1; then
      git apply --reverse "${patch}"
      echo "[REVERSED] ${name}"
      ((reversed_count += 1))
    elif git apply --check "${patch}" >/dev/null 2>&1; then
      echo "[SKIP] not applied: ${name}"
      ((skipped_count += 1))
    else
      echo "[ERROR] cannot reverse or verify state: ${name}" >&2
      git apply --reverse --check "${patch}" || true
      ((failed_count += 1))
    fi
  done
  echo "Summary (reverse): reversed=${reversed_count} skipped=${skipped_count} failed=${failed_count} total=${#PATCHES[@]}"
  [[ ${failed_count} -eq 0 ]]
  exit $?
fi

for patch in "${PATCHES[@]}"; do
  name="$(basename "${patch}")"
  if git apply --reverse --check "${patch}" >/dev/null 2>&1; then
    echo "[SKIP] already applied: ${name}"
    ((skipped_count += 1))
    continue
  fi

  case "${MODE}" in
    apply)
      if git apply "${patch}"; then
        echo "[APPLIED] ${name}"
        ((applied_count += 1))
      else
        echo "[ERROR] failed to apply: ${name}" >&2
        ((failed_count += 1))
        exit 1
      fi
      ;;
    dry-run)
      if git apply --check "${patch}" >/dev/null 2>&1; then
        echo "[DRY-RUN] would apply: ${name}"
        ((ready_count += 1))
      else
        echo "[ERROR] dry-run check failed: ${name}" >&2
        git apply --check "${patch}" || true
        ((failed_count += 1))
      fi
      ;;
    check)
      if git apply --check "${patch}" >/dev/null 2>&1; then
        echo "[READY] applies cleanly: ${name}"
        ((ready_count += 1))
      else
        echo "[ERROR] check failed: ${name}" >&2
        git apply --check "${patch}" || true
        ((failed_count += 1))
      fi
      ;;
  esac
done

echo "Summary (${MODE}): applied=${applied_count} ready=${ready_count} skipped=${skipped_count} failed=${failed_count} total=${#PATCHES[@]}"
[[ ${failed_count} -eq 0 ]]
