#!/usr/bin/env bash
# ==============================================================================
# SETUP-UBUNTU2404-ROCM102-RX7800XT.sh
#
# Turnkey Bare-Metal Linux System Setup & Tuning Script for Strata on:
#   - OS/Kernel : Ubuntu 24.04.5 LTS (GA 6.8 kernel; warns on HWE DKMS conflicts)
#   - GPU Stack : ROCm 10.2.0 (KFD/AMDGPU, rocminfo, hipcc, rocm-smi)
#   - Hardware  : AMD Radeon RX 7800 XT 16 GiB (Navi 32 / gfx1101)
#                 + AMD Ryzen 7 9700X (8C/16T Zen 5) + 32 GB DDR5-5600
#
# Modes:
#   --check-only  (default) Safe read-only audit of OS, kernel, GRUB params,
#                           groups, /dev/kfd, /dev/dri, ROCm 10.2.0, memlock,
#                           THP, swappiness, strict 0-SSD swap/zram, GPU DPM &
#                           amd-smi AMPP/COMPUTE profile, and CPU governor.
#   --dry-run               Run all checks and print exact commands/file writes
#                           that --apply would perform without modifying the OS.
#   --apply                 Apply system tuning with clear sudo prompts:
#                           - video/render group membership
#                           - /etc/security/limits.d/99-strata-memlock.conf
#                           - THP=madvise (+ /etc/tmpfiles.d/99-strata-thp.conf)
#                           - vm.swappiness=1 (+ /etc/sysctl.d/99-strata-vm.conf)
#                           - Optional RX 7800 XT DPM level (auto|high)
#                           - Optional CPU governor (performance|schedutil)
# ==============================================================================

set -euo pipefail

# --- Target constants ---
EXPECTED_OS_ID="ubuntu"
EXPECTED_OS_VERSION_ID="24.04"
EXPECTED_OS_POINT="24.04.5"
EXPECTED_KERNEL_PREFIX="6.8."
EXPECTED_ROCM_VERSION="10.2.0"
TARGET_ARCH="gfx1101"
PLE_MLOCK_GIB="14.31"
MIN_MEMLOCK_KIB=16777216          # 16 GiB (>= 14.31 GiB Q5_1 PLE table)
TARGET_THP_MODE="madvise"
TARGET_SWAPPINESS="1"
RECOMMENDED_GRUB_PARAMS=(
  "amd_iommu=on"
  "iommu=pt"
  "pcie_aspm=off"
  "amd_pstate=active"
  "transparent_hugepage=madvise"
)

LIMITS_FILE="/etc/security/limits.d/99-strata-memlock.conf"
SYSTEMD_USER_MEMLOCK_FILE="/etc/systemd/user.conf.d/99-strata-memlock.conf"
SYSCTL_FILE="/etc/sysctl.d/99-strata-vm.conf"
TMPFILES_THP_FILE="/etc/tmpfiles.d/99-strata-thp.conf"
THP_SYSFS="/sys/kernel/mm/transparent_hugepage/enabled"

# --- Defaults ---
MODE="check"                      # check | dry-run | apply
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
TARGET_USER="${SUDO_USER:-${USER:-$(id -un 2>/dev/null || echo unknown)}}"
GPU_DPM_TARGET=""                 # "" | auto | high
CPU_GOV_TARGET=""                 # "" | performance | schedutil
ASSUME_YES=0
STRICT=0

# --- Counters ---
PASS_COUNT=0
WARN_COUNT=0
FAIL_COUNT=0
APPLIED_COUNT=0
DRYRUN_COUNT=0
NEEDS_RELOGIN=0

# --- Colors ---
if [[ -t 1 ]]; then
  C_CYAN='\033[0;36m'; C_GREEN='\033[0;32m'; C_YELLOW='\033[0;33m'
  C_RED='\033[0;31m';  C_BLUE='\033[0;34m';  C_GRAY='\033[0;90m'
  C_BOLD='\033[1m';    C_RESET='\033[0m'
else
  C_CYAN=''; C_GREEN=''; C_YELLOW=''; C_RED=''; C_BLUE=''; C_GRAY=''
  C_BOLD=''; C_RESET=''
fi

usage() {
  cat <<'EOF'
Usage: tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh [MODE] [OPTIONS]

Modes (mutually exclusive; default is --check-only):
  --check-only                 Read-only audit of system readiness (default)
  --dry-run                    Audit and print exact actions/files --apply would change
  --apply                      Apply tuning changes (prompts clearly before sudo)

Options:
  --rocm-path DIR              ROCm installation root (default: $ROCM_PATH or /opt/rocm)
  --user NAME                  Target Linux user for video/render groups
                               (default: $SUDO_USER or current user)
  --gpu-dpm MODE               Optional RX 7800 XT power_dpm_force_performance_level:
                                 auto | high
  --cpu-governor GOV           Optional CPU frequency scaling governor helper:
                                 performance | schedutil
  --perf-profile               Shorthand for --gpu-dpm high --cpu-governor performance
  --balanced-profile           Shorthand for --gpu-dpm auto --cpu-governor schedutil
  --strict                     Exit non-zero if any check reports FAIL
  -y, --yes                    Skip interactive confirmation prompt before sudo in --apply
  -h, --help                   Show this help message and exit

Examples:
  # 1. Safe read-only audit (default)
  ./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --check-only

  # 2. Preview all system tuning changes without modifying anything
  ./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --dry-run --gpu-dpm high --cpu-governor performance

  # 3. Apply persistent base tuning (groups, memlock, THP=madvise, swappiness=1)
  ./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --apply

  # 4. Toggle RX 7800 XT + Ryzen 7 9700X into high-performance mode for benchmarking
  ./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --apply --perf-profile

  # 5. Return GPU DPM and CPU governor to balanced defaults
  ./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --apply --balanced-profile
EOF
}

# --- Logging helpers ---
section() {
  printf "\n%b==> %s%b\n" "${C_BOLD}${C_CYAN}" "$1" "${C_RESET}"
}

log_pass() {
  PASS_COUNT=$((PASS_COUNT + 1))
  printf "  %b[PASS]%b    %s\n" "${C_GREEN}" "${C_RESET}" "$1"
}

log_warn() {
  WARN_COUNT=$((WARN_COUNT + 1))
  printf "  %b[WARN]%b    %s\n" "${C_YELLOW}" "${C_RESET}" "$1"
}

log_fail() {
  FAIL_COUNT=$((FAIL_COUNT + 1))
  printf "  %b[FAIL]%b    %s\n" "${C_RED}" "${C_RESET}" "$1"
}

log_info() {
  printf "  %b[INFO]%b    %s\n" "${C_GRAY}" "${C_RESET}" "$1"
}

log_applied() {
  APPLIED_COUNT=$((APPLIED_COUNT + 1))
  printf "  %b[APPLIED]%b %s\n" "${C_BLUE}" "${C_RESET}" "$1"
}

log_dryrun() {
  DRYRUN_COUNT=$((DRYRUN_COUNT + 1))
  printf "  %b[DRY-RUN]%b %s\n" "${C_CYAN}" "${C_RESET}" "$1"
}

# --- Argument parsing ---
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-only)
      MODE="check"
      shift
      ;;
    --dry-run)
      MODE="dry-run"
      shift
      ;;
    --apply)
      MODE="apply"
      shift
      ;;
    --rocm-path)
      [[ $# -ge 2 ]] || { echo "Error: --rocm-path requires a directory argument" >&2; exit 2; }
      ROCM_PATH="$2"
      shift 2
      ;;
    --user)
      [[ $# -ge 2 ]] || { echo "Error: --user requires a username argument" >&2; exit 2; }
      TARGET_USER="$2"
      shift 2
      ;;
    --gpu-dpm)
      [[ $# -ge 2 ]] || { echo "Error: --gpu-dpm requires auto or high" >&2; exit 2; }
      case "$2" in
        auto|high) GPU_DPM_TARGET="$2" ;;
        *) echo "Error: --gpu-dpm must be 'auto' or 'high' (got '$2')" >&2; exit 2 ;;
      esac
      shift 2
      ;;
    --cpu-governor)
      [[ $# -ge 2 ]] || { echo "Error: --cpu-governor requires performance or schedutil" >&2; exit 2; }
      case "$2" in
        performance|schedutil) CPU_GOV_TARGET="$2" ;;
        *) echo "Error: --cpu-governor must be 'performance' or 'schedutil' (got '$2')" >&2; exit 2 ;;
      esac
      shift 2
      ;;
    --perf-profile)
      GPU_DPM_TARGET="high"
      CPU_GOV_TARGET="performance"
      shift
      ;;
    --balanced-profile)
      GPU_DPM_TARGET="auto"
      CPU_GOV_TARGET="schedutil"
      shift
      ;;
    --strict)
      STRICT=1
      shift
      ;;
    -y|--yes)
      ASSUME_YES=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: Unknown option '$1' (use --help for usage)" >&2
      exit 2
      ;;
  esac
done

# --- Privileged execution helper ---
SUDO_READY=0

ensure_sudo() {
  if [[ "$MODE" != "apply" ]]; then
    return 0
  fi
  if [[ "${EUID:-$(id -u)}" -eq 0 ]]; then
    SUDO_READY=1
    return 0
  fi
  if [[ "$SUDO_READY" -eq 1 ]]; then
    return 0
  fi
  if ! command -v sudo >/dev/null 2>&1; then
    log_fail "sudo is not installed and script is not running as root; cannot apply privileged changes."
    return 1
  fi
  if [[ "$ASSUME_YES" -eq 0 ]]; then
    printf "\n%b[SUDO PROMPT]%b Applying system tuning requires elevated privileges (sudo).\n" "${C_BOLD}${C_YELLOW}" "${C_RESET}"
    printf "  Planned target files/settings (only changed if not already configured):\n"
    printf "    - User groups    : usermod -aG video,render %s\n" "$TARGET_USER"
    printf "    - Memlock limits : %s\n" "$LIMITS_FILE"
    printf "    - User systemd   : %s\n" "$SYSTEMD_USER_MEMLOCK_FILE"
    printf "    - THP madvise    : %s + %s\n" "$THP_SYSFS" "$TMPFILES_THP_FILE"
    printf "    - Swappiness=1   : vm.swappiness=1 + %s\n" "$SYSCTL_FILE"
    [[ -n "$GPU_DPM_TARGET" ]] && printf "    - RX 7800 XT DPM : power_dpm_force_performance_level=%s\n" "$GPU_DPM_TARGET"
    [[ -n "$CPU_GOV_TARGET" ]] && printf "    - CPU governor   : scaling_governor=%s\n" "$CPU_GOV_TARGET"
    if [[ -t 0 ]]; then
      local reply=""
      read -r -p "Proceed with sudo authentication and apply changes? [y/N]: " reply
      case "$reply" in
        y|Y|yes|YES) ;;
        *)
          echo "Aborted by user. Re-run with --check-only or --dry-run to inspect safely."
          exit 0
          ;;
      esac
    else
      log_fail "Non-interactive stdin in --apply mode without --yes; refusing to prompt for sudo."
      exit 1
    fi
  fi
  printf "%b[SUDO]%b Requesting sudo credentials...\n" "${C_YELLOW}" "${C_RESET}"
  if sudo -v; then
    SUDO_READY=1
    return 0
  else
    log_fail "sudo authentication failed."
    return 1
  fi
}

run_root() {
  if [[ "${EUID:-$(id -u)}" -eq 0 ]]; then
    "$@"
  else
    sudo "$@"
  fi
}

write_root_file() {
  local dest="$1"
  local content="$2"
  if [[ "$MODE" == "dry-run" ]]; then
    log_dryrun "Would write ${dest}:"
    while IFS= read -r line; do
      printf "      | %s\n" "$line"
    done <<< "$content"
    return 0
  fi
  if [[ "$MODE" == "apply" ]]; then
    ensure_sudo || return 1
    local parent_dir
    parent_dir="$(dirname "$dest")"
    run_root mkdir -p "$parent_dir"
    printf "%s\n" "$content" | run_root tee "$dest" >/dev/null
    run_root chmod 0644 "$dest"
    return 0
  fi
  return 0
}

# --- Header ---
printf "%b==============================================================================%b\n" "${C_BOLD}" "${C_RESET}"
printf "%bStrata Bare-Metal Linux Setup & Tuning (Ubuntu 24.04.5 + ROCm 10.2.0 + RX 7800 XT)%b\n" "${C_BOLD}" "${C_RESET}"
printf "  Mode        : %s\n" "$MODE"
printf "  Target User : %s\n" "$TARGET_USER"
printf "  ROCm Path   : %s\n" "$ROCM_PATH"
printf "  GPU DPM     : %s\n" "${GPU_DPM_TARGET:-audit-only}"
printf "  CPU Gov     : %s\n" "${CPU_GOV_TARGET:-audit-only}"
printf "%b==============================================================================%b\n" "${C_BOLD}" "${C_RESET}"

# ==============================================================================
# 1. OS & Kernel Check (Ubuntu 24.04.5 LTS + GA 6.8 Kernel vs HWE DKMS Conflict)
# ==============================================================================
check_os_and_kernel() {
  section "1. OS & Kernel (Ubuntu ${EXPECTED_OS_POINT} LTS + GA 6.8 Kernel)"

  local os_id="" os_ver="" os_pretty="unknown"
  if [[ -r /etc/os-release ]]; then
    # shellcheck disable=SC1091
    os_id="$(awk -F= '$1=="ID"{gsub(/"/,"",$2); print $2}' /etc/os-release)"
    os_ver="$(awk -F= '$1=="VERSION_ID"{gsub(/"/,"",$2); print $2}' /etc/os-release)"
    os_pretty="$(awk -F= '$1=="PRETTY_NAME"{gsub(/"/,"",$2); print $2}' /etc/os-release)"
  fi

  if [[ "$os_id" == "$EXPECTED_OS_ID" && "$os_ver" == "$EXPECTED_OS_VERSION_ID" ]]; then
    if [[ "$os_pretty" == *"${EXPECTED_OS_POINT}"* ]]; then
      log_pass "OS: ${os_pretty}"
    else
      log_warn "OS: ${os_pretty} (expected Ubuntu ${EXPECTED_OS_POINT} LTS; run 'sudo apt update && sudo apt full-upgrade' if needed)"
    fi
  else
    log_warn "OS: ${os_pretty} (ID=${os_id:-unknown}, VERSION_ID=${os_ver:-unknown}; target is Ubuntu ${EXPECTED_OS_POINT} LTS)"
  fi

  local krel
  krel="$(uname -r 2>/dev/null || echo unknown)"
  local kmaj_min=""
  kmaj_min="$(printf "%s" "$krel" | awk -F. '{print $1"."$2}')"

  if [[ "$krel" == ${EXPECTED_KERNEL_PREFIX}* ]]; then
    log_pass "Kernel: ${krel} (Ubuntu 24.04 GA 6.8 series — compatible with ROCm ${EXPECTED_ROCM_VERSION} amdgpu DKMS)"
  else
    local major minor
    major="$(printf "%s" "$krel" | awk -F. '{print $1}')"
    minor="$(printf "%s" "$krel" | awk -F. '{print $2}')"
    if [[ "$major" =~ ^[0-9]+$ && "$minor" =~ ^[0-9]+$ ]] && { (( major > 6 )) || { (( major == 6 )) && (( minor > 8 )); }; }; then
      log_warn "Kernel: ${krel} (HWE/newer kernel ${kmaj_min} detected — may conflict with ROCm ${EXPECTED_ROCM_VERSION} amdgpu DKMS builds!)"
      log_info "If amdgpu-dkms fails on HWE kernel, install GA 6.8 kernel and select it in GRUB:"
      log_info "  sudo apt-get update && sudo apt-get install -y linux-generic linux-headers-generic"
    else
      log_warn "Kernel: ${krel} (expected Ubuntu 24.04 GA 6.8.x kernel for ROCm ${EXPECTED_ROCM_VERSION})"
    fi
  fi

  if command -v dpkg-query >/dev/null 2>&1; then
    local hwe_pkg=""
    hwe_pkg="$(dpkg-query -W -f='${Status}\n' linux-generic-hwe-24.04 2>/dev/null || true)"
    if [[ "$hwe_pkg" == *"install ok installed"* ]]; then
      log_warn "Package 'linux-generic-hwe-24.04' is installed; unattended HWE kernel upgrades can break ROCm ${EXPECTED_ROCM_VERSION} amdgpu DKMS."
    else
      log_info "HWE meta-package 'linux-generic-hwe-24.04' not installed."
    fi

    local hdr_status=""
    hdr_status="$(dpkg-query -W -f='${Status}\n' "linux-headers-${krel}" 2>/dev/null || true)"
    if [[ "$hdr_status" == *"install ok installed"* ]]; then
      log_pass "Kernel headers installed: linux-headers-${krel}"
    else
      log_info "Kernel headers package 'linux-headers-${krel}' not detected via dpkg (required if building amdgpu-dkms)."
    fi
  fi

  if command -v dkms >/dev/null 2>&1; then
    local dkms_amdgpu=""
    dkms_amdgpu="$(dkms status amdgpu 2>/dev/null || true)"
    if [[ -n "$dkms_amdgpu" ]]; then
      log_info "DKMS amdgpu status: ${dkms_amdgpu//$'\n'/ | }"
    else
      log_info "DKMS installed, no 'amdgpu' module registered (in-kernel amdgpu or ROCm not yet installed)."
    fi
  fi

  # Hardware sanity: CPU & RAM
  local cpu_model="unknown"
  if [[ -r /proc/cpuinfo ]]; then
    cpu_model="$(awk -F: '/model name/{gsub(/^[ \t]+/,"",$2); print $2; exit}' /proc/cpuinfo)"
  fi
  local mem_total_kib=0 mem_avail_kib=0
  if [[ -r /proc/meminfo ]]; then
    mem_total_kib="$(awk '/^MemTotal:/{print $2}' /proc/meminfo)"
    mem_avail_kib="$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)"
  fi
  local mem_total_gib mem_avail_gib
  mem_total_gib="$(awk -v k="$mem_total_kib" 'BEGIN{printf "%.2f", k/1048576}')"
  mem_avail_gib="$(awk -v k="$mem_avail_kib" 'BEGIN{printf "%.2f", k/1048576}')"
  log_info "CPU: ${cpu_model} | RAM: ${mem_total_gib} GiB total, ${mem_avail_gib} GiB available"
  if (( mem_total_kib < 28000000 )); then
    log_warn "System RAM (${mem_total_gib} GiB) is below 32 GB class; locking ${PLE_MLOCK_GIB} GiB PLE table may cause memory pressure."
  fi

  # Verified Bare-Metal Zen 5 + RX 7800 XT GRUB kernel cmdline parameters
  if [[ -r /proc/cmdline ]]; then
    local cmdline_raw missing_grub=() param
    cmdline_raw=" $(cat /proc/cmdline 2>/dev/null || true) "
    for param in "${RECOMMENDED_GRUB_PARAMS[@]}"; do
      if [[ "$cmdline_raw" != *" ${param} "* ]]; then
        missing_grub+=("$param")
      fi
    done
    if (( ${#missing_grub[@]} == 0 )); then
      log_pass "GRUB /proc/cmdline includes all verified Zen 5 + RX 7800 XT params (${RECOMMENDED_GRUB_PARAMS[*]})."
    else
      log_warn "GRUB /proc/cmdline is missing recommended param(s): ${missing_grub[*]}"
      log_info "Recommended /etc/default/grub entry:"
      log_info "  GRUB_CMDLINE_LINUX_DEFAULT=\"quiet splash ${RECOMMENDED_GRUB_PARAMS[*]}\""
      log_info "  Then apply: sudo update-grub && sudo reboot"
    fi
  else
    log_info "/proc/cmdline unreadable; unable to audit GRUB kernel parameters."
  fi
}

# ==============================================================================
# 2. User Groups (video, render) & /dev/kfd + /dev/dri Permissions
# ==============================================================================
check_groups_and_devices() {
  section "2. User Groups (video, render) & /dev/kfd + /dev/dri Permissions"

  local missing_groups=()
  if id "$TARGET_USER" >/dev/null 2>&1; then
    local user_groups
    user_groups=" $(id -nG "$TARGET_USER" 2>/dev/null || true) "
    for grp in video render; do
      if getent group "$grp" >/dev/null 2>&1; then
        if [[ "$user_groups" == *" ${grp} "* ]]; then
          log_pass "User '${TARGET_USER}' is a member of '${grp}' group."
        else
          missing_groups+=("$grp")
          log_fail "User '${TARGET_USER}' is NOT a member of '${grp}' group."
        fi
      else
        log_warn "System group '${grp}' does not exist on this host."
      fi
    done

    if (( ${#missing_groups[@]} > 0 )); then
      local grp_csv
      grp_csv="$(IFS=,; echo "${missing_groups[*]}")"
      if [[ "$MODE" == "dry-run" ]]; then
        log_dryrun "Would run: sudo usermod -aG ${grp_csv} ${TARGET_USER}"
      elif [[ "$MODE" == "apply" ]]; then
        if ensure_sudo; then
          run_root usermod -aG "$grp_csv" "$TARGET_USER"
          log_applied "Added '${TARGET_USER}' to group(s): ${grp_csv} (log out/in or reboot to activate)"
          NEEDS_RELOGIN=1
        fi
      else
        log_info "Remediation: sudo usermod -aG ${grp_csv} ${TARGET_USER}  (then log out and back in)"
      fi
    fi
  else
    log_fail "Target user '${TARGET_USER}' does not exist."
  fi

  # /dev/kfd
  if [[ -e /dev/kfd ]]; then
    local kfd_stat
    kfd_stat="$(stat -c '%A %U:%G' /dev/kfd 2>/dev/null || ls -l /dev/kfd)"
    if [[ -r /dev/kfd && -w /dev/kfd ]]; then
      log_pass "/dev/kfd is readable and writable (${kfd_stat})"
    else
      log_fail "/dev/kfd exists (${kfd_stat}) but is NOT r/w for current user (ensure 'render' group membership & re-login)"
    fi
  else
    log_fail "/dev/kfd not found (amdgpu/KFD driver not loaded or no bare-metal AMD GPU attached)"
  fi

  # /dev/dri
  if [[ -d /dev/dri ]]; then
    local found_render=0
    local dev
    for dev in /dev/dri/renderD* /dev/dri/card*; do
      [[ -e "$dev" ]] || continue
      local dstat
      dstat="$(stat -c '%A %U:%G' "$dev" 2>/dev/null || ls -l "$dev")"
      if [[ "$dev" == /dev/dri/renderD* ]]; then
        found_render=1
        if [[ -r "$dev" && -w "$dev" ]]; then
          log_pass "${dev} is readable and writable (${dstat})"
        else
          log_fail "${dev} exists (${dstat}) but is NOT r/w for current user"
        fi
      else
        log_info "${dev} (${dstat})"
      fi
    done
    if [[ "$found_render" -eq 0 ]]; then
      log_warn "No /dev/dri/renderD* nodes found under /dev/dri"
    fi
  else
    log_fail "/dev/dri directory not found"
  fi
}

# ==============================================================================
# 3. ROCm 10.2.0 Stack: rocminfo (gfx1101), hipcc, rocm-smi
# ==============================================================================
find_rocm_tool() {
  local name="$1"
  if [[ -x "${ROCM_PATH}/bin/${name}" ]]; then
    printf "%s" "${ROCM_PATH}/bin/${name}"
    return 0
  fi
  if command -v "$name" >/dev/null 2>&1; then
    command -v "$name"
    return 0
  fi
  return 1
}

check_rocm_stack() {
  section "3. ROCm ${EXPECTED_ROCM_VERSION} Stack (rocminfo ${TARGET_ARCH}, hipcc, rocm-smi)"

  if [[ -d "$ROCM_PATH" ]]; then
    local rocm_ver=""
    if [[ -r "${ROCM_PATH}/.info/version" ]]; then
      rocm_ver="$(head -n1 "${ROCM_PATH}/.info/version" | tr -d '[:space:]')"
    elif [[ -r "${ROCM_PATH}/.info/version-rocm" ]]; then
      rocm_ver="$(head -n1 "${ROCM_PATH}/.info/version-rocm" | tr -d '[:space:]')"
    fi
    if [[ -n "$rocm_ver" ]]; then
      if [[ "$rocm_ver" == "${EXPECTED_ROCM_VERSION}"* ]]; then
        log_pass "ROCm version at ${ROCM_PATH}: ${rocm_ver}"
      else
        log_warn "ROCm version at ${ROCM_PATH} is '${rocm_ver}' (expected ${EXPECTED_ROCM_VERSION})"
      fi
    else
      log_info "ROCm directory exists at ${ROCM_PATH} (no .info/version file found)"
    fi
  else
    log_fail "ROCm directory not found at ${ROCM_PATH}"
  fi

  # rocminfo + gfx1101
  local rocminfo_bin=""
  if rocminfo_bin="$(find_rocm_tool rocminfo)"; then
    log_pass "rocminfo found: ${rocminfo_bin}"
    local rinfo_out=""
    if rinfo_out="$("$rocminfo_bin" 2>&1)"; then
      if printf "%s\n" "$rinfo_out" | grep -qE "Name:[[:space:]]*${TARGET_ARCH}\b"; then
        local mkt_name
        mkt_name="$(printf "%s\n" "$rinfo_out" | awk -v arch="$TARGET_ARCH" '
          $0 ~ "Name:[[:space:]]*" arch { found=1 }
          found && /Marketing Name:/ { sub(/.*Marketing Name:[[:space:]]*/, ""); print; exit }
        ')"
        log_pass "Detected ${TARGET_ARCH} GPU via rocminfo${mkt_name:+ (${mkt_name})}"
      else
        log_fail "rocminfo ran, but '${TARGET_ARCH}' (RX 7800 XT) was NOT detected in HSA agents."
      fi
    else
      log_fail "rocminfo failed to enumerate GPU agents (check /dev/kfd permissions and amdgpu driver)."
    fi
  else
    log_fail "rocminfo not found in ${ROCM_PATH}/bin or PATH"
  fi

  # hipcc
  local hipcc_bin=""
  if hipcc_bin="$(find_rocm_tool hipcc)"; then
    local hipcc_ver
    hipcc_ver="$("$hipcc_bin" --version 2>/dev/null | head -n1 || echo "version unavailable")"
    log_pass "hipcc found: ${hipcc_bin} (${hipcc_ver})"
  else
    log_fail "hipcc not found in ${ROCM_PATH}/bin or PATH"
  fi

  # rocm-smi
  local rocmsmi_bin=""
  if rocmsmi_bin="$(find_rocm_tool rocm-smi)"; then
    log_pass "rocm-smi found: ${rocmsmi_bin}"
  else
    log_fail "rocm-smi not found in ${ROCM_PATH}/bin or PATH"
  fi
}

# ==============================================================================
# 4. Memlock Limits (/etc/security/limits.d/99-strata-memlock.conf)
# ==============================================================================
check_and_configure_memlock() {
  section "4. Memlock Limits (STRATA_LINUX_PLE_MLOCK=1 -> ${PLE_MLOCK_GIB} GiB Q5_1 PLE)"

  local soft_lim hard_lim
  soft_lim="$(ulimit -Sl 2>/dev/null || ulimit -l 2>/dev/null || echo unknown)"
  hard_lim="$(ulimit -Hl 2>/dev/null || echo unknown)"

  if [[ "$soft_lim" == "unlimited" ]]; then
    log_pass "Current shell ulimit -l (soft): unlimited (hard: ${hard_lim})"
  elif [[ "$soft_lim" =~ ^[0-9]+$ ]] && (( soft_lim >= MIN_MEMLOCK_KIB )); then
    log_pass "Current shell ulimit -l (soft): ${soft_lim} KiB >= ${MIN_MEMLOCK_KIB} KiB (hard: ${hard_lim})"
  else
    log_warn "Current shell ulimit -l (soft=${soft_lim}, hard=${hard_lim}) is below ${MIN_MEMLOCK_KIB} KiB (16 GiB) needed to mlock ${PLE_MLOCK_GIB} GiB PLE table."
  fi

  local has_soft=0 has_hard=0
  if [[ -r "$LIMITS_FILE" ]]; then
    grep -qE '^[[:space:]]*\*[[:space:]]+soft[[:space:]]+memlock[[:space:]]+unlimited([[:space:]]*#.*)?$' "$LIMITS_FILE" && has_soft=1 || true
    grep -qE '^[[:space:]]*\*[[:space:]]+hard[[:space:]]+memlock[[:space:]]+unlimited([[:space:]]*#.*)?$' "$LIMITS_FILE" && has_hard=1 || true
  fi

  if [[ "$has_soft" -eq 1 && "$has_hard" -eq 1 ]]; then
    log_pass "${LIMITS_FILE} already configures '* soft/hard memlock unlimited'."
  else
    if [[ -e "$LIMITS_FILE" ]]; then
      log_warn "${LIMITS_FILE} exists but is missing '* soft memlock unlimited' and/or '* hard memlock unlimited'."
    else
      log_fail "${LIMITS_FILE} not found."
    fi

    local limits_content
    limits_content="# Managed by Strata SETUP-UBUNTU2404-ROCM102-RX7800XT.sh
# Allows STRATA_LINUX_PLE_MLOCK=1 to mlock the ${PLE_MLOCK_GIB} GiB Q5_1 PLE table on 32 GB RAM
* soft memlock unlimited
* hard memlock unlimited"

    if [[ "$MODE" == "dry-run" ]]; then
      write_root_file "$LIMITS_FILE" "$limits_content"
    elif [[ "$MODE" == "apply" ]]; then
      if write_root_file "$LIMITS_FILE" "$limits_content"; then
        log_applied "Wrote ${LIMITS_FILE} (* soft/hard memlock unlimited; re-login to take effect)"
        NEEDS_RELOGIN=1
      fi
    else
      log_info "Remediation: re-run with --apply to create ${LIMITS_FILE}"
    fi
  fi

  local sd_memlock_ok=0
  if [[ -r "$SYSTEMD_USER_MEMLOCK_FILE" ]]; then
    grep -qE '^[[:space:]]*DefaultLimitMEMLOCK[[:space:]]*=[[:space:]]*infinity([[:space:]]*#.*)?$' "$SYSTEMD_USER_MEMLOCK_FILE" && sd_memlock_ok=1 || true
  fi
  if [[ "$sd_memlock_ok" -eq 1 ]]; then
    log_pass "${SYSTEMD_USER_MEMLOCK_FILE} already configures DefaultLimitMEMLOCK=infinity."
  else
    log_info "systemd --user memlock drop-in not yet configured (${SYSTEMD_USER_MEMLOCK_FILE})."
    local sd_memlock_content
    sd_memlock_content="[Manager]
DefaultLimitMEMLOCK=infinity"
    if [[ "$MODE" == "dry-run" ]]; then
      write_root_file "$SYSTEMD_USER_MEMLOCK_FILE" "$sd_memlock_content"
    elif [[ "$MODE" == "apply" ]]; then
      if write_root_file "$SYSTEMD_USER_MEMLOCK_FILE" "$sd_memlock_content"; then
        log_applied "Wrote ${SYSTEMD_USER_MEMLOCK_FILE} (DefaultLimitMEMLOCK=infinity for systemd --user)"
        NEEDS_RELOGIN=1
      fi
    fi
  fi
}

# ==============================================================================
# 5. THP (madvise) & vm.swappiness=1 (0-SSD Swap Avoidance)
# ==============================================================================
check_and_configure_thp_and_swap() {
  section "5. Transparent Huge Pages (madvise) & vm.swappiness=1"

  # --- THP ---
  if [[ -r "$THP_SYSFS" ]]; then
    local thp_raw thp_active
    thp_raw="$(cat "$THP_SYSFS" 2>/dev/null || true)"
    thp_active="$(printf "%s" "$thp_raw" | sed -n 's/.*\[\([^]]*\)\].*/\1/p')"
    if [[ "$thp_active" == "$TARGET_THP_MODE" ]]; then
      log_pass "THP active mode: ${thp_active} (${THP_SYSFS})"
    else
      log_warn "THP active mode: '${thp_active:-unknown}' (raw: '${thp_raw}'; recommended: '${TARGET_THP_MODE}')"
      if [[ "$MODE" == "dry-run" ]]; then
        log_dryrun "Would run: echo ${TARGET_THP_MODE} | sudo tee ${THP_SYSFS}"
      elif [[ "$MODE" == "apply" ]]; then
        if ensure_sudo; then
          printf "%s\n" "$TARGET_THP_MODE" | run_root tee "$THP_SYSFS" >/dev/null
          log_applied "Set ${THP_SYSFS} -> ${TARGET_THP_MODE}"
        fi
      else
        log_info "Remediation: echo ${TARGET_THP_MODE} | sudo tee ${THP_SYSFS}"
      fi
    fi
  else
    log_warn "THP sysfs node not readable: ${THP_SYSFS}"
  fi

  # Persistent THP tmpfiles.d drop-in
  local thp_persist_ok=0
  if [[ -r "$TMPFILES_THP_FILE" ]]; then
    grep -qE "^w[[:space:]]+${THP_SYSFS}[[:space:]]+-[[:space:]]+-[[:space:]]+-[[:space:]]+-[[:space:]]+${TARGET_THP_MODE}$" "$TMPFILES_THP_FILE" && thp_persist_ok=1 || true
  fi
  if [[ "$thp_persist_ok" -eq 1 ]]; then
    log_pass "Persistent THP config present: ${TMPFILES_THP_FILE}"
  else
    log_info "Persistent THP tmpfiles drop-in not yet configured (${TMPFILES_THP_FILE})."
    local tmpfiles_content
    tmpfiles_content="# Managed by Strata SETUP-UBUNTU2404-ROCM102-RX7800XT.sh
w ${THP_SYSFS} - - - - ${TARGET_THP_MODE}"
    if [[ "$MODE" == "dry-run" ]]; then
      write_root_file "$TMPFILES_THP_FILE" "$tmpfiles_content"
    elif [[ "$MODE" == "apply" ]]; then
      if write_root_file "$TMPFILES_THP_FILE" "$tmpfiles_content"; then
        log_applied "Wrote persistent THP rule: ${TMPFILES_THP_FILE}"
      fi
    fi
  fi

  # --- vm.swappiness ---
  local cur_swap=""
  if [[ -r /proc/sys/vm/swappiness ]]; then
    cur_swap="$(tr -d '[:space:]' < /proc/sys/vm/swappiness)"
  elif command -v sysctl >/dev/null 2>&1; then
    cur_swap="$(sysctl -n vm.swappiness 2>/dev/null || true)"
  fi

  if [[ "$cur_swap" == "$TARGET_SWAPPINESS" ]]; then
    log_pass "Live vm.swappiness = ${cur_swap} (0-SSD swap avoidance)"
  else
    log_warn "Live vm.swappiness = '${cur_swap:-unknown}' (recommended: ${TARGET_SWAPPINESS} to prevent SSD swap thrashing with 14.31 GiB PLE)"
    if [[ "$MODE" == "dry-run" ]]; then
      log_dryrun "Would run: sudo sysctl -w vm.swappiness=${TARGET_SWAPPINESS}"
    elif [[ "$MODE" == "apply" ]]; then
      if ensure_sudo; then
        run_root sysctl -w "vm.swappiness=${TARGET_SWAPPINESS}" >/dev/null
        log_applied "Set live vm.swappiness=${TARGET_SWAPPINESS}"
      fi
    else
      log_info "Remediation: sudo sysctl -w vm.swappiness=${TARGET_SWAPPINESS}"
    fi
  fi

  # Persistent sysctl.d drop-in
  local sysctl_persist_ok=0
  if [[ -r "$SYSCTL_FILE" ]]; then
    grep -qE "^[[:space:]]*vm\.swappiness[[:space:]]*=[[:space:]]*${TARGET_SWAPPINESS}([[:space:]]*#.*)?$" "$SYSCTL_FILE" && sysctl_persist_ok=1 || true
  fi
  if [[ "$sysctl_persist_ok" -eq 1 ]]; then
    log_pass "Persistent sysctl config present: ${SYSCTL_FILE}"
  else
    log_info "Persistent sysctl drop-in not yet configured (${SYSCTL_FILE})."
    local sysctl_content
    sysctl_content="# Managed by Strata SETUP-UBUNTU2404-ROCM102-RX7800XT.sh
# Minimize SSD swapping when locking/streaming 14.31 GiB Q5_1 PLE on 32 GB RAM
vm.swappiness = ${TARGET_SWAPPINESS}"
    if [[ "$MODE" == "dry-run" ]]; then
      write_root_file "$SYSCTL_FILE" "$sysctl_content"
    elif [[ "$MODE" == "apply" ]]; then
      if write_root_file "$SYSCTL_FILE" "$sysctl_content"; then
        log_applied "Wrote persistent sysctl config: ${SYSCTL_FILE}"
      fi
    fi
  fi

  # --- Strict 0-SSD Swap & ZRAM Check (swapon --show) ---
  local active_swaps=""
  if command -v swapon >/dev/null 2>&1; then
    active_swaps="$(swapon --show --noheadings 2>/dev/null || true)"
  elif [[ -r /proc/swaps ]]; then
    active_swaps="$(awk 'NR>1 {print $0}' /proc/swaps 2>/dev/null || true)"
  fi

  if [[ -z "$active_swaps" ]]; then
    log_pass "Strict 0-SSD swap/zram check: no active swap or zram devices (swapon --show empty)."
  else
    local swap_lines zram_active=0
    swap_lines="$(printf "%s" "$active_swaps" | tr '
' ';' | sed 's/;*$//')"
    if printf "%s
" "$active_swaps" | grep -qi "zram"; then
      zram_active=1
      log_warn "Active swap/zram detected (zram ENABLED — competes with 14.31 GiB mlocked PLE & Host-DMA): ${swap_lines}"
    else
      log_warn "Active swap detected (strict 0-SSD recommends swapoff -a): ${swap_lines}"
    fi
    if [[ "$MODE" == "dry-run" ]]; then
      log_dryrun "Strict 0-SSD recommendation: sudo swapoff -a (and comment swap entries in /etc/fstab)"
      [[ "$zram_active" -eq 1 ]] && log_dryrun "Disable zram service: sudo systemctl disable --now zramswap.service zram-config.service 2>/dev/null || true"
    else
      log_info "Remediation (strict 0-SSD): sudo swapoff -a  # and comment swap lines in /etc/fstab"
      [[ "$zram_active" -eq 1 ]] && log_info "Disable zram: sudo systemctl disable --now zramswap.service zram-config.service"
    fi
  fi
}

# ==============================================================================
# 6. Optional RX 7800 XT DPM Level (auto/high) & CPU Governor (performance/schedutil)
# ==============================================================================
detect_rx7800xt_dpm_path() {
  local card dev_dir vendor device_id vram_bytes dpm_file

  for card in /sys/class/drm/card[0-9]*; do
    [[ -d "$card/device" ]] || continue
    dev_dir="$card/device"
    [[ -r "$dev_dir/vendor" ]] || continue
    vendor="$(tr -d '[:space:]' < "$dev_dir/vendor" 2>/dev/null || true)"
    [[ "$vendor" == "0x1002" ]] || continue
    dpm_file="$dev_dir/power_dpm_force_performance_level"
    [[ -e "$dpm_file" ]] || continue

    device_id="$(tr -d '[:space:]' < "$dev_dir/device" 2>/dev/null || true)"
    vram_bytes=0
    if [[ -r "$dev_dir/mem_info_vram_total" ]]; then
      vram_bytes="$(tr -d '[:space:]' < "$dev_dir/mem_info_vram_total" 2>/dev/null || echo 0)"
    fi

    # Select only Navi 32 / RX 7800 XT (PCI 0x747e) or discrete AMD GPU with >= 12 GiB VRAM;
    # never fall back to the Ryzen 7 9700X integrated RDNA 2 iGPU.
    if [[ "$device_id" == "0x747e" ]] || { [[ "$vram_bytes" =~ ^[0-9]+$ ]] && (( vram_bytes >= 12884901888 )); }; then
      printf "%s" "$dpm_file"
      return 0
    fi
  done

  return 1
}

check_and_configure_perf_helpers() {
  section "6. Optional Performance Helpers (RX 7800 XT DPM & Ryzen 7 9700X CPU Governor)"

  # --- GPU power_dpm_force_performance_level ---
  local dpm_path=""
  if dpm_path="$(detect_rx7800xt_dpm_path)"; then
    local cur_dpm
    cur_dpm="$(tr -d '[:space:]' < "$dpm_path" 2>/dev/null || echo unknown)"
    log_info "AMD GPU DPM node: ${dpm_path} (current: ${cur_dpm})"

    if [[ -n "$GPU_DPM_TARGET" ]]; then
      if [[ "$cur_dpm" == "$GPU_DPM_TARGET" ]]; then
        log_pass "GPU power_dpm_force_performance_level is already '${GPU_DPM_TARGET}'."
      elif [[ "$MODE" == "dry-run" ]]; then
        log_dryrun "Would run: echo ${GPU_DPM_TARGET} | sudo tee ${dpm_path}"
      elif [[ "$MODE" == "apply" ]]; then
        if ensure_sudo; then
          printf "%s\n" "$GPU_DPM_TARGET" | run_root tee "$dpm_path" >/dev/null
          log_applied "Set ${dpm_path} -> ${GPU_DPM_TARGET}"
        fi
      else
        log_info "To change GPU DPM level, re-run with: --apply --gpu-dpm ${GPU_DPM_TARGET}"
      fi
    else
      log_info "GPU DPM helper idle (pass --apply --gpu-dpm high|auto to switch)."
    fi
  else
    if [[ -n "$GPU_DPM_TARGET" ]]; then
      log_warn "Requested --gpu-dpm ${GPU_DPM_TARGET}, but no AMD GPU sysfs power_dpm_force_performance_level node was found."
    else
      log_info "No AMD GPU sysfs power_dpm_force_performance_level node detected on this host."
    fi
  fi

  # --- ROCm 10.2 amd-smi AMPP / COMPUTE Power Profile Detection ---
  local amdsmi_bin=""
  if amdsmi_bin="$(find_rocm_tool amd-smi)"; then
    log_pass "amd-smi found: ${amdsmi_bin}"
    local ampp_out="" profile_out=""
    ampp_out="$("$amdsmi_bin" static --ampp 2>/dev/null || true)"
    profile_out="$("$amdsmi_bin" static --profile 2>/dev/null || true)"
    if [[ -n "$ampp_out" ]]; then
      if printf "%s
" "$ampp_out" | grep -qiE "COMPUTE.*(active|enabled|true)|active.*COMPUTE"; then
        log_pass "ROCm 10.2 amd-smi AMPP: COMPUTE power profile is active (amd-smi static --ampp)."
      else
        log_warn "ROCm 10.2 amd-smi AMPP detected, but COMPUTE profile is not confirmed active."
        log_info "Inspect/activate: ${amdsmi_bin} static --ampp && sudo ${amdsmi_bin} set --profile COMPUTE"
      fi
    elif [[ -n "$profile_out" ]]; then
      if printf "%s
" "$profile_out" | grep -qiE "COMPUTE.*\*|current.*COMPUTE|active.*COMPUTE"; then
        log_pass "ROCm 10.2 amd-smi power profile: COMPUTE is active (amd-smi static --profile)."
      else
        log_warn "ROCm 10.2 amd-smi power profile is not set to COMPUTE."
        log_info "Recommended: sudo ${amdsmi_bin} set --profile COMPUTE"
      fi
    else
      log_info "amd-smi present, but 'amd-smi static --ampp' / '--profile' returned no data (non-GPU host or driver unsupported)."
    fi
  else
    log_info "amd-smi not found in ${ROCM_PATH}/bin or PATH (on ROCm 10.2.0 bare-metal, check 'amd-smi static --ampp' and 'amd-smi set --profile COMPUTE')."
  fi

  # --- CPU Governor ---
  local gov_files=(/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor)
  if [[ -e "${gov_files[0]}" ]]; then
    local cur_govs avail_govs drv="unknown"
    cur_govs="$((cat /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor 2>/dev/null || true) | sort -u | tr '\n' ' ' | sed 's/[[:space:]]*$//')"
    avail_govs="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors 2>/dev/null || echo unknown)"
    [[ -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver ]] && drv="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver 2>/dev/null || echo unknown)"

    log_info "CPU cpufreq driver: ${drv} | active governor(s): ${cur_govs} | available: ${avail_govs}"

    if [[ -n "$CPU_GOV_TARGET" ]]; then
      if [[ " ${avail_govs} " != *" ${CPU_GOV_TARGET} "* ]]; then
        log_warn "Requested CPU governor '${CPU_GOV_TARGET}' is not listed in available governors (${avail_govs})."
      elif [[ "$cur_govs" == "$CPU_GOV_TARGET" ]]; then
        log_pass "All CPUs are already using governor '${CPU_GOV_TARGET}'."
      elif [[ "$MODE" == "dry-run" ]]; then
        log_dryrun "Would set ${#gov_files[@]} CPU cores: echo ${CPU_GOV_TARGET} | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"
      elif [[ "$MODE" == "apply" ]]; then
        if ensure_sudo; then
          printf "%s\n" "$CPU_GOV_TARGET" | run_root tee /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor >/dev/null
          log_applied "Set CPU governor -> ${CPU_GOV_TARGET} across ${#gov_files[@]} logical CPUs"
        fi
      else
        log_info "To change CPU governor, re-run with: --apply --cpu-governor ${CPU_GOV_TARGET}"
      fi
    else
      if [[ "$cur_govs" == "performance" ]]; then
        log_pass "CPU cpufreq governor is already 'performance' (optimal for Zen 5 AVX-512 low-jitter inference)."
      else
        log_warn "CPU cpufreq governor is '${cur_govs}' (recommend 'performance' for Zen 5 AVX-512; run --apply --cpu-governor performance or --apply --perf-profile)."
      fi
    fi
  else
    if [[ -n "$CPU_GOV_TARGET" ]]; then
      log_warn "Requested --cpu-governor ${CPU_GOV_TARGET}, but /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor is unavailable (container/VM?)."
    else
      log_info "CPU cpufreq sysfs interface not available on this host."
    fi
  fi
}

# --- Run all stages ---
check_os_and_kernel
check_groups_and_devices
check_rocm_stack
check_and_configure_memlock
check_and_configure_thp_and_swap
check_and_configure_perf_helpers

# --- Summary ---
printf "\n%b==============================================================================%b\n" "${C_BOLD}" "${C_RESET}"
printf "%bSummary (mode=%s)%b: PASS=%d  WARN=%d  FAIL=%d" \
  "${C_BOLD}" "$MODE" "${C_RESET}" "$PASS_COUNT" "$WARN_COUNT" "$FAIL_COUNT"
[[ "$MODE" == "apply" ]]   && printf "  APPLIED=%d" "$APPLIED_COUNT"
[[ "$MODE" == "dry-run" ]] && printf "  DRY-RUN=%d" "$DRYRUN_COUNT"
printf "\n"

if [[ "$NEEDS_RELOGIN" -eq 1 ]]; then
  printf "%bAction Required:%b Group membership or PAM memlock limits changed. Log out and back in (or reboot), then verify:\n" "${C_YELLOW}" "${C_RESET}"
  printf "  id -nG && ulimit -l\n"
fi

if [[ "$MODE" == "check" && ( "$FAIL_COUNT" -gt 0 || "$WARN_COUNT" -gt 0 ) ]]; then
  printf "Next Step: Run with --dry-run to preview fixes, or --apply to configure system tuning.\n"
fi
printf "%b==============================================================================%b\n" "${C_BOLD}" "${C_RESET}"

if [[ "$STRICT" -eq 1 && "$FAIL_COUNT" -gt 0 ]]; then
  exit 1
fi
exit 0
