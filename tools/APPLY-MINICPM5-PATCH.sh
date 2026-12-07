#!/usr/bin/env bash
set -euo pipefail

# Applies tools/patches/minicpm5_moe_arch.patch idempotently onto strata-llama.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PATCH_FILE="${SCRIPT_DIR}/patches/minicpm5_moe_arch.patch"

if [[ ! -f "${PATCH_FILE}" ]]; then
  echo "ERROR: Patch file not found: ${PATCH_FILE}" >&2
  exit 1
fi

cd "${REPO_ROOT}"
if git apply --reverse --check "${PATCH_FILE}" >/dev/null 2>&1; then
  echo "minicpm5_moe_arch.patch is already applied."
  exit 0
fi

git apply --check "${PATCH_FILE}"
git apply "${PATCH_FILE}"
echo "Applied minicpm5_moe_arch.patch cleanly."
