#!/usr/bin/env bash
# ==============================================================================
# INSTALL-SYSTEMD-USER-SERVICE.sh
#
# Renders and installs the `systemd --user` service unit:
#   ~/.config/systemd/user/strata-rx7800xt.service
# from:
#   tools/strata-rx7800xt.service.template
#
# Launches tools/SERVE-RX7800XT-LINUX.sh with matching profile names and CLI
# flags for the bare-metal Linux ROCm + RX 7800 XT local OpenAI-compatible
# server.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TEMPLATE_FILE="${SCRIPT_DIR}/strata-rx7800xt.service.template"
SERVE_SCRIPT="${SCRIPT_DIR}/SERVE-RX7800XT-LINUX.sh"

SERVICE_NAME="strata-rx7800xt.service"
USER_UNIT_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/systemd/user"
TARGET_UNIT="${USER_UNIT_DIR}/${SERVICE_NAME}"

# --- Defaults (aligned 100% with tools/SERVE-RX7800XT-LINUX.sh) ---
PROFILE="256k-coding"
MODEL_PATH=""
NGRAM_PATH=""
NATIVE_HEAD_PATH=""
LORA_PATH=""
SCRIPT_BAN_PATH=""
HOST="127.0.0.1"
PORT="8080"
PYTHON_BIN=""
TUNED=0

DO_ENABLE=0
DO_UNINSTALL=0
DRY_RUN=0

if [[ -t 1 ]]; then
  C_CYAN='\033[0;36m'; C_GREEN='\033[0;32m'; C_YELLOW='\033[0;33m'
  C_RED='\033[0;31m';  C_RESET='\033[0m'
else
  C_CYAN=''; C_GREEN=''; C_YELLOW=''; C_RED=''; C_RESET=''
fi

usage() {
  cat <<'EOF'
Usage: tools/INSTALL-SYSTEMD-USER-SERVICE.sh [OPTIONS]

Renders and installs ~/.config/systemd/user/strata-rx7800xt.service from
tools/strata-rx7800xt.service.template to run tools/SERVE-RX7800XT-LINUX.sh.

Serving Profile & Model Options (passed to SERVE-RX7800XT-LINUX.sh):
  --profile NAME        Serving profile (default: 256k-coding):
                          256k-coding | japanese-chat | 512k-zero-ssd | baseline
  --model PATH          Optional model GGUF shard 1 path override
  --ngram PATH          Optional PLE / n-gram GGUF table path override
  --native-head PATH    Optional native output head GGUF path
  --lora PATH           Optional LM-head LoRA (.lhl) path
  --script-ban PATH     Optional token-ID script ban list path
  --host ADDR           Bind host address (default: 127.0.0.1)
  --port PORT           Bind TCP port 1..65535 (default: 8080)
  --python PATH         Optional Python interpreter for SERVE-RX7800XT-LINUX.sh
  --tuned               Pass --tuned (opt-in RDNA3/Wave X speed flags)

Installer Actions:
  --enable              Reload user systemd and run `systemctl --user enable --now`
  --uninstall           Stop, disable, and remove ~/.config/systemd/user/strata-rx7800xt.service
  --dry-run             Print rendered unit file (or uninstall plan) without modifying ~/.config
  -h, --help            Show this help message

Examples:
  ./tools/INSTALL-SYSTEMD-USER-SERVICE.sh --profile 256k-coding --dry-run
  ./tools/INSTALL-SYSTEMD-USER-SERVICE.sh --profile japanese-chat \
      --native-head /models/Qwen4-35B-A3B-ja-kit/strata/output-head-ja-cond-a20-q6_k.gguf \
      --script-ban /models/Qwen4-35B-A3B-ja-kit/script_ban.txt \
      --enable
  ./tools/INSTALL-SYSTEMD-USER-SERVICE.sh --profile 512k-zero-ssd --host 127.0.0.1 --port 8080 --enable
  ./tools/INSTALL-SYSTEMD-USER-SERVICE.sh --uninstall
EOF
}

require_arg() {
  local flag="$1" val="${2:-}"
  if [[ -z "${val}" || "${val}" == --* ]]; then
    echo -e "${C_RED}Error: ${flag} requires a value.${C_RESET}" >&2
    exit 2
  fi
}

# --- Parse Arguments ---
while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      require_arg "$1" "${2:-}"
      PROFILE="$2"; shift 2 ;;
    --model)
      require_arg "$1" "${2:-}"
      MODEL_PATH="$2"; shift 2 ;;
    --ngram)
      require_arg "$1" "${2:-}"
      NGRAM_PATH="$2"; shift 2 ;;
    --native-head)
      require_arg "$1" "${2:-}"
      NATIVE_HEAD_PATH="$2"; shift 2 ;;
    --lora)
      require_arg "$1" "${2:-}"
      LORA_PATH="$2"; shift 2 ;;
    --script-ban)
      require_arg "$1" "${2:-}"
      SCRIPT_BAN_PATH="$2"; shift 2 ;;
    --host)
      require_arg "$1" "${2:-}"
      HOST="$2"; shift 2 ;;
    --port)
      require_arg "$1" "${2:-}"
      PORT="$2"; shift 2 ;;
    --python)
      require_arg "$1" "${2:-}"
      PYTHON_BIN="$2"; shift 2 ;;
    --tuned)
      TUNED=1; shift ;;
    --enable)
      DO_ENABLE=1; shift ;;
    --uninstall)
      DO_UNINSTALL=1; shift ;;
    --dry-run)
      DRY_RUN=1; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo -e "${C_RED}Error: unknown option '$1'.${C_RESET}" >&2
      usage >&2
      exit 2 ;;
  esac
done

# --- Handle Uninstall ---
if [[ ${DO_UNINSTALL} -eq 1 ]]; then
  if [[ ${DRY_RUN} -eq 1 ]]; then
    echo -e "${C_YELLOW}[DRY-RUN] Would uninstall ${SERVICE_NAME}:${C_RESET}"
    echo "  systemctl --user disable --now ${SERVICE_NAME}"
    echo "  rm -f ${TARGET_UNIT}"
    echo "  systemctl --user daemon-reload"
    exit 0
  fi

  if command -v systemctl >/dev/null 2>&1; then
    systemctl --user disable --now "${SERVICE_NAME}" 2>/dev/null || true
  fi

  if [[ -f "${TARGET_UNIT}" ]]; then
    rm -f "${TARGET_UNIT}"
    echo -e "${C_GREEN}Removed ${TARGET_UNIT}${C_RESET}"
  else
    echo -e "${C_YELLOW}Unit file not found (already removed): ${TARGET_UNIT}${C_RESET}"
  fi

  if command -v systemctl >/dev/null 2>&1; then
    systemctl --user daemon-reload 2>/dev/null || true
  fi
  echo -e "${C_GREEN}Uninstalled ${SERVICE_NAME}.${C_RESET}"
  exit 0
fi

# --- Validate Inputs ---
case "${PROFILE}" in
  256k-coding|japanese-chat|512k-zero-ssd|baseline) ;;
  *)
    echo -e "${C_RED}Error: invalid --profile '${PROFILE}' (expected: 256k-coding | japanese-chat | 512k-zero-ssd | baseline).${C_RESET}" >&2
    exit 2 ;;
esac

if ! [[ "${PORT}" =~ ^[0-9]+$ ]] || (( PORT < 1 || PORT > 65535 )); then
  echo -e "${C_RED}Error: invalid --port '${PORT}' (must be integer 1..65535).${C_RESET}" >&2
  exit 2
fi

if [[ "${PROFILE}" == "baseline" ]] && [[ -n "${NATIVE_HEAD_PATH}" || -n "${LORA_PATH}" || -n "${SCRIPT_BAN_PATH}" ]]; then
  echo -e "${C_YELLOW}Warning: --native-head / --lora / --script-ban are ignored by SERVE-RX7800XT-LINUX.sh in 'baseline' profile.${C_RESET}" >&2
fi

[[ -f "${TEMPLATE_FILE}" ]] || { echo -e "${C_RED}Error: missing template file: ${TEMPLATE_FILE}${C_RESET}" >&2; exit 1; }
[[ -f "${SERVE_SCRIPT}" ]]  || { echo -e "${C_RED}Error: missing serve script: ${SERVE_SCRIPT}${C_RESET}" >&2; exit 1; }

# --- Systemd Escaping & Quoting Helpers ---
# Escape systemd specifiers (%) and quote an ExecStart argument safely.
systemd_quote_arg() {
  local s="$1"
  s="${s//\\/\\\\}"
  s="${s//\"/\\\"}"
  s="${s//%/%%}"
  s="${s//\$/\$\$}"
  if [[ "${s}" =~ [[:space:]\"\'\$\`\\] ]]; then
    printf '"%s"' "${s}"
  else
    printf '%s' "${s}"
  fi
}

systemd_escape_value() {
  local s="$1"
  s="${s//%/%%}"
  printf '%s' "${s}"
}

# Build CLI arguments for SERVE-RX7800XT-LINUX.sh
SERVE_ARG_LIST=(
  --profile "${PROFILE}"
  --host "${HOST}"
  --port "${PORT}"
)
[[ -n "${MODEL_PATH}" ]]       && SERVE_ARG_LIST+=(--model "${MODEL_PATH}")
[[ -n "${NGRAM_PATH}" ]]       && SERVE_ARG_LIST+=(--ngram "${NGRAM_PATH}")
[[ -n "${NATIVE_HEAD_PATH}" ]] && SERVE_ARG_LIST+=(--native-head "${NATIVE_HEAD_PATH}")
[[ -n "${LORA_PATH}" ]]        && SERVE_ARG_LIST+=(--lora "${LORA_PATH}")
[[ -n "${SCRIPT_BAN_PATH}" ]]  && SERVE_ARG_LIST+=(--script-ban "${SCRIPT_BAN_PATH}")
[[ -n "${PYTHON_BIN}" ]]       && SERVE_ARG_LIST+=(--python "${PYTHON_BIN}")
[[ ${TUNED} -eq 1 ]]           && SERVE_ARG_LIST+=(--tuned)

SERVE_ARGS_RENDERED=""
for arg in "${SERVE_ARG_LIST[@]}"; do
  q="$(systemd_quote_arg "${arg}")"
  if [[ -z "${SERVE_ARGS_RENDERED}" ]]; then
    SERVE_ARGS_RENDERED="${q}"
  else
    SERVE_ARGS_RENDERED="${SERVE_ARGS_RENDERED} ${q}"
  fi
done

REPO_ROOT_ESCAPED="$(systemd_escape_value "${REPO_ROOT}")"
SERVE_SCRIPT_ESCAPED="$(systemd_escape_value "${SERVE_SCRIPT}")"
SERVE_SCRIPT_QUOTED="$(systemd_quote_arg "${SERVE_SCRIPT}")"
PROFILE_ESCAPED="$(systemd_escape_value "${PROFILE}")"

# Render unit file from template without modifying ~/.config
render_unit() {
  shopt -u patsub_replacement 2>/dev/null || true
  local line
  while IFS= read -r line || [[ -n "${line}" ]]; do
    line="${line//@PROFILE@/${PROFILE_ESCAPED}}"
    line="${line//@REPO_ROOT@/${REPO_ROOT_ESCAPED}}"
    line="${line//@SERVE_SCRIPT@/${SERVE_SCRIPT_ESCAPED}}"
    line="${line//@SERVE_SCRIPT_QUOTED@/${SERVE_SCRIPT_QUOTED}}"
    line="${line//@SERVE_ARGS@/${SERVE_ARGS_RENDERED}}"
    printf '%s\n' "${line}"
  done < "${TEMPLATE_FILE}"
}

RENDERED_UNIT="$(render_unit)"

if [[ ${DRY_RUN} -eq 1 ]]; then
  echo -e "${C_CYAN}# [DRY-RUN] Target unit path: ${TARGET_UNIT}${C_RESET}" >&2
  printf '%s\n' "${RENDERED_UNIT}"
  exit 0
fi

# --- Install Unit File ---
mkdir -p "${USER_UNIT_DIR}"
printf '%s\n' "${RENDERED_UNIT}" > "${TARGET_UNIT}"
chmod 644 "${TARGET_UNIT}"

echo -e "${C_GREEN}Installed systemd user unit:${C_RESET} ${TARGET_UNIT}"
echo -e "  Profile  : ${PROFILE}"
echo -e "  Endpoint : http://${HOST}:${PORT}/v1"

if command -v systemctl >/dev/null 2>&1; then
  if systemctl --user daemon-reload 2>/dev/null; then
    echo -e "${C_GREEN}Reloaded systemd --user daemon.${C_RESET}"
    if [[ ${DO_ENABLE} -eq 1 ]]; then
      systemctl --user enable --now "${SERVICE_NAME}"
      echo -e "${C_GREEN}Enabled and started ${SERVICE_NAME}.${C_RESET}"
      echo -e "  Status : systemctl --user status ${SERVICE_NAME}"
      echo -e "  Logs   : journalctl --user -u ${SERVICE_NAME} -f"
      echo -e "  Boot   : sudo loginctl enable-linger \"${USER}\"  # optional: auto-start before login"
    else
      echo -e "${C_CYAN}Next steps:${C_RESET}"
      echo -e "  systemctl --user enable --now ${SERVICE_NAME}"
      echo -e "  systemctl --user status ${SERVICE_NAME}"
      echo -e "  journalctl --user -u ${SERVICE_NAME} -f"
    fi
  else
    echo -e "${C_YELLOW}Warning: could not reach systemd --user bus (not in an active user systemd session).${C_RESET}" >&2
    echo -e "Run manually once logged into your desktop/systemd session:" >&2
    echo -e "  systemctl --user daemon-reload" >&2
    echo -e "  systemctl --user enable --now ${SERVICE_NAME}" >&2
  fi
else
  echo -e "${C_YELLOW}Warning: systemctl not found in PATH; unit file written only.${C_RESET}" >&2
fi
