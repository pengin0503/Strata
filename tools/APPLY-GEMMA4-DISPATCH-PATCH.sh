#!/usr/bin/env bash
# Idempotently applies tools/patches/gemma4_gemma_next_dispatch.patch
# (14-file ggml-cuda / strata-llama / CMakeLists.txt / drafting.py real dispatch wiring).
set -euo pipefail
PATCH_FILE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/patches/gemma4_gemma_next_dispatch.patch"
if git apply --reverse --check "${PATCH_FILE}" 2>/dev/null; then
  echo "[OK] gemma4_gemma_next_dispatch.patch is already applied."
  exit 0
fi
git apply --check "${PATCH_FILE}"
git apply "${PATCH_FILE}"
echo "[OK] Applied gemma4_gemma_next_dispatch.patch cleanly."
