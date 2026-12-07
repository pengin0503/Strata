#!/usr/bin/env bash
# Idempotent 1-command applier for Wave O-W + Wave Y + Wave Z + Wave AA patches.
# Usage: bash tools/APPLY-WAVE-AA-PATCHES.sh [--apply | --check | --dry-run]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODE="apply"

for arg in "$@"; do
    case "$arg" in
        --apply) MODE="apply" ;;
        --check) MODE="check" ;;
        --dry-run) MODE="dry-run" ;;
        -h|--help)
            echo "Usage: bash tools/APPLY-WAVE-AA-PATCHES.sh [--apply|--check|--dry-run]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

cd "${REPO_ROOT}"

PATCH_DIR="${REPO_ROOT}/patches/wave_aa"
shopt -s nullglob
AA_PATCHES=("${PATCH_DIR}"/*.patch)
shopt -u nullglob

# Fast idempotency check: if all Wave AA patches are already applied on top of Wave Z,
# skip re-running Wave Z (whose reverse-check would not match Wave AA-modified hunks).
all_aa_applied=1
if [[ "${#AA_PATCHES[@]}" -eq 0 ]]; then
    all_aa_applied=0
else
    for p in "${AA_PATCHES[@]}"; do
        if ! git apply --reverse --check "$p" >/dev/null 2>&1; then
            all_aa_applied=0
            break
        fi
    done
fi

if [[ "${all_aa_applied}" -eq 1 ]]; then
    for p in "${AA_PATCHES[@]}"; do
        echo "[SKIP] wave_aa/$(basename "$p") (already applied)"
    done
    echo "[WAVE-AA] Summary: applied=0 skipped=${#AA_PATCHES[@]} failed=0 total=${#AA_PATCHES[@]} (Wave Z + Wave AA already applied)"
    exit 0
fi

# Step 1: Ensure Wave O-W + Wave Y + Wave Z are applied first
if [[ -f "${REPO_ROOT}/tools/APPLY-WAVE-Z-PATCHES.sh" ]]; then
    if [[ "${MODE}" == "apply" ]]; then
        bash "${REPO_ROOT}/tools/APPLY-WAVE-Z-PATCHES.sh"
    else
        bash "${REPO_ROOT}/tools/APPLY-WAVE-Z-PATCHES.sh" "--${MODE}"
    fi
fi

# Step 2: Apply Wave AA patches idempotently in lexical order
applied=0
skipped=0
failed=0
total="${#AA_PATCHES[@]}"

for p in "${AA_PATCHES[@]}"; do
    name="$(basename "$p")"
    if git apply --reverse --check "$p" >/dev/null 2>&1; then
        echo "[SKIP] wave_aa/${name} (already applied)"
        skipped=$((skipped + 1))
    elif [[ "${MODE}" == "dry-run" || "${MODE}" == "check" ]]; then
        if git apply --check "$p" >/dev/null 2>&1; then
            echo "[OK-CHECK] wave_aa/${name} (ready to apply)"
        else
            echo "[FAIL] wave_aa/${name} (does not apply cleanly)" >&2
            failed=$((failed + 1))
        fi
    else
        if git apply "$p"; then
            echo "[APPLIED] wave_aa/${name}"
            applied=$((applied + 1))
        else
            echo "[FAIL] wave_aa/${name}" >&2
            failed=$((failed + 1))
        fi
    fi
done

echo "[WAVE-AA] Summary: applied=${applied} skipped=${skipped} failed=${failed} total=${total}"
if [[ "${failed}" -ne 0 ]]; then
    exit 1
fi
