#!/usr/bin/env bash
# ==============================================================================
# Strata RX 7800 XT (gfx1101 / ROCm 10.2) — One-Shot Detailed Benchmark Runner
# Runs ALL unmeasured real-hardware optimization suites (single primary model,
# with thermal cooldown + live sysfs GPU telemetry per stage for accurate A/B) +
# ALL 62-module C++20 unit tests & wiring callsite audit + Desktop UI/Telemetry
# checks, and writes ONE detailed agy-ready report:
#   bench_results/AGY_LATEST_UNMEASURED_BENCH_REPORT.md
#
# Usage:
#   bash tools/RUN-ALL-UNMEASURED-BENCH-LINUX.sh --model /path/to/model.gguf
#   bash tools/RUN-ALL-UNMEASURED-BENCH-LINUX.sh --model /path/to/model.gguf --build
#   bash tools/RUN-ALL-UNMEASURED-BENCH-LINUX.sh --model /path/to/model.gguf --quick
#   bash tools/RUN-ALL-UNMEASURED-BENCH-LINUX.sh --model /path/to/model.gguf --include-sustained
# ==============================================================================

set -u
set -o pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# --- CLI Options ---
MODEL_PATH="${STRATA_MODEL:-${MODEL:-}}"
BIN_PATH="${STRATA_BIN:-}"
OUT_DIR="$REPO_ROOT/bench_results"
RUN_BUILD=0
QUICK_MODE=0
INCLUDE_SUSTAINED=0
SKIP_CPP_TESTS=0
STAGE_TIMEOUT_SEC="${STRATA_BENCH_STAGE_TIMEOUT:-1800}"
COOLDOWN_MAX_SEC="${STRATA_BENCH_COOLDOWN_SEC:-20}"
COOLDOWN_TARGET_TMEM_C="${STRATA_BENCH_COOLDOWN_TMEM_C:-82}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model|-m)
      MODEL_PATH="${2:-}"
      shift 2
      ;;
    --bin|-b)
      BIN_PATH="${2:-}"
      shift 2
      ;;
    --out-dir|-o)
      OUT_DIR="${2:-}"
      shift 2
      ;;
    --build)
      RUN_BUILD=1
      shift
      ;;
    --quick)
      QUICK_MODE=1
      shift
      ;;
    --include-sustained)
      INCLUDE_SUSTAINED=1
      shift
      ;;
    --skip-cpp-tests)
      SKIP_CPP_TESTS=1
      shift
      ;;
    --timeout)
      STAGE_TIMEOUT_SEC="${2:-1800}"
      shift 2
      ;;
    -h|--help)
      sed -n '2,16p' "$0"
      exit 0
      ;;
    *)
      echo "[WARN] Unknown argument ignored: $1" >&2
      shift
      ;;
  esac
done

# --- Hard Invariants (Always Enforced) ---
export STRATA_HC_Q8=0
export STRATA_KV_FP8=0
export STRATA_GDN_QUANT_UNSAFE=0
unset STRATA_DRIVE_TEMP 2>/dev/null || true

# --- Auto-detect Strata Binary ---
detect_strata_bin() {
  local cand
  for cand in \
    "$BIN_PATH" \
    "$REPO_ROOT/build-rocm/bin/strata" \
    "$REPO_ROOT/build-linux-rocm/bin/strata" \
    "$REPO_ROOT/build/bin/strata" \
    "$REPO_ROOT/engine/build/bin/strata" \
    "$REPO_ROOT/build-rocm/strata" \
    "$REPO_ROOT/build/strata"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

# --- Auto-detect RX 7800 XT (AMD 0x1002 / 0x747e) sysfs device dir ---
detect_rx7800xt_sysfs() {
  local card dev ven did
  for card in /sys/class/drm/card[0-9]*; do
    dev="$card/device"
    [[ -r "$dev/vendor" && -r "$dev/device" ]] || continue
    ven="$(tr -d '[:space:]' < "$dev/vendor" 2>/dev/null || true)"
    did="$(tr -d '[:space:]' < "$dev/device" 2>/dev/null || true)"
    if [[ "$ven" == "0x1002" && "$did" == "0x747e" ]]; then
      echo "$dev"
      return 0
    fi
  done
  return 1
}

RX7800XT_SYSFS="$(detect_rx7800xt_sysfs || true)"

read_sysfs_gpu_trio() {
  # Prints: "<vram_mib>|<tmem_c>|<power_w>"
  if [[ -z "$RX7800XT_SYSFS" ]]; then
    echo "—|—|—"
    return 0
  fi
  local vram_b vram_mib="—" tmem_c="—" pwr_w="—" hwmon
  if [[ -r "$RX7800XT_SYSFS/mem_info_vram_used" ]]; then
    vram_b="$(cat "$RX7800XT_SYSFS/mem_info_vram_used" 2>/dev/null || echo 0)"
    vram_mib="$(awk -v b="$vram_b" 'BEGIN { printf "%.0f MiB", b / 1048576.0 }' 2>/dev/null || echo "—")"
  fi
  hwmon="$(ls -d "$RX7800XT_SYSFS"/hwmon/hwmon* 2>/dev/null | head -n 1 || true)"
  if [[ -n "$hwmon" ]]; then
    if [[ -r "$hwmon/temp3_input" ]]; then
      local tm_raw
      tm_raw="$(cat "$hwmon/temp3_input" 2>/dev/null || echo 0)"
      tmem_c="$(awk -v t="$tm_raw" 'BEGIN { printf "%.1f C", t / 1000.0 }' 2>/dev/null || echo "—")"
    fi
    if [[ -r "$hwmon/power1_average" ]]; then
      local pw_raw
      pw_raw="$(cat "$hwmon/power1_average" 2>/dev/null || echo 0)"
      pwr_w="$(awk -v p="$pw_raw" 'BEGIN { printf "%.1f W", p / 1000000.0 }' 2>/dev/null || echo "—")"
    elif [[ -r "$hwmon/power1_input" ]]; then
      local pw_raw
      pw_raw="$(cat "$hwmon/power1_input" 2>/dev/null || echo 0)"
      pwr_w="$(awk -v p="$pw_raw" 'BEGIN { printf "%.1f W", p / 1000000.0 }' 2>/dev/null || echo "—")"
    fi
  fi
  echo "${vram_mib}|${tmem_c}|${pwr_w}"
}

thermal_cooldown_if_hot() {
  [[ -z "$RX7800XT_SYSFS" ]] && return 0
  local hwmon tm_raw tm_c waited=0
  hwmon="$(ls -d "$RX7800XT_SYSFS"/hwmon/hwmon* 2>/dev/null | head -n 1 || true)"
  [[ -n "$hwmon" && -r "$hwmon/temp3_input" ]] || return 0
  while (( waited < COOLDOWN_MAX_SEC )); do
    tm_raw="$(cat "$hwmon/temp3_input" 2>/dev/null || echo 0)"
    tm_c="$(( tm_raw / 1000 ))"
    if (( tm_c < COOLDOWN_TARGET_TMEM_C )); then
      break
    fi
    if (( waited == 0 )); then
      echo "[COOLDOWN] RX 7800 XT T_mem=${tm_c}C >= ${COOLDOWN_TARGET_TMEM_C}C; waiting up to ${COOLDOWN_MAX_SEC}s for accurate A/B..."
    fi
    sleep 2
    waited=$(( waited + 2 ))
  done
}

RUN_T0="$(date +%s)"

if [[ "$RUN_BUILD" -eq 1 && -f "$REPO_ROOT/tools/BUILD-STRATA-LINUX-ROCM102.sh" ]]; then
  echo "[INFO] Running tools/BUILD-STRATA-LINUX-ROCM102.sh..."
  bash "$REPO_ROOT/tools/BUILD-STRATA-LINUX-ROCM102.sh" || echo "[WARN] Build script returned non-zero; continuing to binary detection."
fi

if [[ -z "$BIN_PATH" ]]; then
  BIN_PATH="$(detect_strata_bin || true)"
fi
if [[ -n "$BIN_PATH" ]]; then
  export STRATA_BIN="$BIN_PATH"
fi
if [[ -n "$MODEL_PATH" ]]; then
  export STRATA_MODEL="$MODEL_PATH"
  export MODEL="$MODEL_PATH"
fi

# --- Output Paths ---
TS="$(date +%Y%m%d_%H%M%S)"
TS_ISO="$(date -Iseconds)"
RAW_DIR="$OUT_DIR/raw_${TS}"
STAGES_JSONL="$RAW_DIR/stages.jsonl"
CPP_JSONL="$RAW_DIR/cpp_modules.jsonl"
META_JSON="$RAW_DIR/meta.json"
ARCHIVE_REPORT="$OUT_DIR/agy_unmeasured_bench_${TS}.md"
LATEST_REPORT="$OUT_DIR/AGY_LATEST_UNMEASURED_BENCH_REPORT.md"
mkdir -p "$RAW_DIR"
: > "$STAGES_JSONL"
: > "$CPP_JSONL"

# --- Helper Functions ---
read_swap_used_mib() {
  awk '
    /^SwapTotal:/ { total=$2 }
    /^SwapFree:/  { free=$2 }
    END {
      used = (total - free) / 1024.0;
      if (used < 0) used = 0;
      printf "%.1f", used;
    }
  ' /proc/meminfo 2>/dev/null || echo "0.0"
}

read_gpu_snapshot() {
  local line="N/A"
  if command -v amd-smi >/dev/null 2>&1; then
    line="$(amd-smi static --asic 2>/dev/null | head -n 6 | tr '\n' ' ' | sed 's/  */ /g' || true)"
  elif command -v rocm-smi >/dev/null 2>&1; then
    line="$(rocm-smi --showproductname --showtemp --showmemuse 2>/dev/null | head -n 8 | tr '\n' ' ' | sed 's/  */ /g' || true)"
  fi
  echo "${line:-N/A}"
}

read_nvidia_snapshot() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | tr '\n' '; ' || echo "none"
  else
    echo "none"
  fi
}

append_stage_jsonl() {
  python3 - "$STAGES_JSONL" "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$9" "${10}" <<'PY'
import json, sys
out, sid, label, status, dur, swap_delta, log_file, log_rel, vram_end, tmem_end, pwr_end = sys.argv[1:12]
with open(out, "a", encoding="utf-8") as f:
    f.write(json.dumps({
        "id": sid,
        "label": label,
        "status": status,
        "duration": dur,
        "swap_delta_mib": swap_delta,
        "log_file": log_file,
        "log_rel": log_rel,
        "gpu_vram_end_mib": vram_end,
        "gpu_tmem_end_c": tmem_end,
        "gpu_power_end_w": pwr_end,
    }, ensure_ascii=False) + "\n")
PY
}

SWAP_START_MIB="$(read_swap_used_mib)"

run_stage() {
  local stage_id="$1"
  local stage_label="$2"
  local requires_model="$3"
  shift 3

  local safe_id
  safe_id="$(echo "$stage_id" | tr -cs 'A-Za-z0-9_-' '_')"
  local log_file="$RAW_DIR/${safe_id}.log"
  local log_rel="${log_file#$REPO_ROOT/}"

  echo "================================================================================"
  echo "[STAGE $stage_id] $stage_label"
  echo "================================================================================"

  if [[ "$requires_model" -eq 1 && ( -z "$MODEL_PATH" || ! -e "$MODEL_PATH" ) ]]; then
    echo "[SKIP] Model path not set or missing (--model /path/to/model.gguf)"
    append_stage_jsonl "$stage_id" "$stage_label" "SKIP (no model)" "0s" "0.0" "" "" "—" "—" "—"
    return 0
  fi

  if [[ "$requires_model" -eq 1 ]]; then
    thermal_cooldown_if_hot
  fi

  local swap_before swap_after swap_delta t0 t1 dur rc status gpu_end vram_end tmem_end pwr_end
  swap_before="$(read_swap_used_mib)"
  t0="$(date +%s)"

  if command -v timeout >/dev/null 2>&1; then
    timeout --foreground "${STAGE_TIMEOUT_SEC}s" "$@" >"$log_file" 2>&1
    rc=$?
  else
    "$@" >"$log_file" 2>&1
    rc=$?
  fi

  t1="$(date +%s)"
  dur="$((t1 - t0))s"
  swap_after="$(read_swap_used_mib)"
  swap_delta="$(awk -v a="$swap_after" -v b="$swap_before" 'BEGIN { printf "%.1f", (a - b) }' 2>/dev/null || echo "0.0")"
  gpu_end="$(read_sysfs_gpu_trio)"
  IFS='|' read -r vram_end tmem_end pwr_end <<< "$gpu_end"

  if [[ "$rc" -eq 0 ]]; then
    status="PASS"
  elif [[ "$rc" -eq 124 ]]; then
    status="TIMEOUT(${STAGE_TIMEOUT_SEC}s)"
  else
    status="FAIL(rc=$rc)"
  fi

  echo "[RESULT $stage_id] $status in $dur (swap Δ=${swap_delta} MiB, VRAM=${vram_end}, T_mem=${tmem_end}, Power=${pwr_end})"
  append_stage_jsonl "$stage_id" "$stage_label" "$status" "$dur" "$swap_delta" "$log_file" "$log_rel" "$vram_end" "$tmem_end" "$pwr_end"
}

run_script_if_exists() {
  local stage_id="$1"
  local stage_label="$2"
  local script_rel="$3"
  local requires_model="$4"
  shift 4

  if [[ ! -f "$REPO_ROOT/$script_rel" ]]; then
    append_stage_jsonl "$stage_id" "$stage_label" "SKIP (missing script)" "0s" "0.0" "" "" "—" "—" "—"
    return 0
  fi

  run_stage "$stage_id" "$stage_label" "$requires_model" bash "$REPO_ROOT/$script_rel" "$@"
}

# ==============================================================================
# Stage C++: Full 62-Header Inventory + Parallel C++20 Unit Test Sweep
# ==============================================================================
echo "================================================================================"
echo "[STAGE CPP] Auditing all SOTA/Novel/Runtime headers & running C++20 unit tests..."
echo "================================================================================"

python3 - "$REPO_ROOT" "$CPP_JSONL" "$RAW_DIR" "$SKIP_CPP_TESTS" <<'PY'
import concurrent.futures, json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

repo_root = Path(sys.argv[1])
cpp_jsonl = Path(sys.argv[2])
raw_dir = Path(sys.argv[3])
skip_tests = int(sys.argv[4]) == 1

core_dir = repo_root / "engine" / "include" / "strata" / "core"
tests_dir = repo_root / "engine" / "tests"

seed_names = [
    "sota_common_primitives.hpp",
    "sota_runtime_orchestrator.hpp",
    "sota_profile_presets.hpp",
    "sota_universal_profile_bridge.hpp",
    "sota_session_hook.hpp",
    "sota_verify_hook.hpp",
    "sota_mtp_hook.hpp",
    "sota_expert_cache_hook.hpp",
    "sota_prefill_hook.hpp",
    "paged_kv_defrag_compactor.hpp",
    "dynamic_rope_ntk_yarn_planner.hpp",
    "wave32_warp_fused_norm_quant.hpp",
    "pcie_dual_gpu_kv_pipeline_planner.hpp",
]

seen: set[Path] = set()
queue: list[Path] = [core_dir / n for n in seed_names if (core_dir / n).exists()]
for p in sorted(core_dir.glob("sota_*.hpp")):
    if p not in queue:
        queue.append(p)

for p in sorted(core_dir.glob("*.hpp")):
    try:
        if "sota_common_primitives.hpp" in p.read_text(encoding="utf-8", errors="replace"):
            if p not in queue:
                queue.append(p)
    except OSError:
        pass

while queue:
    cur = queue.pop(0)
    if cur in seen or not cur.exists():
        continue
    seen.add(cur)
    txt = cur.read_text(encoding="utf-8", errors="replace")
    for m in re.finditer(r'#include\s+"(strata/core/[^"]+\.hpp)"', txt):
        cand = repo_root / "engine" / "include" / m.group(1)
        if cand.exists() and cand not in seen:
            queue.append(cand)

headers = sorted(seen, key=lambda p: p.name)
has_gpp = shutil.which("g++") is not None

def test_one(h: Path) -> dict:
    stem = h.stem
    test_cand = tests_dir / f"{stem}_test.cpp"
    res = {
        "header": str(h.relative_to(repo_root)),
        "test_file": str(test_cand.relative_to(repo_root)) if test_cand.exists() else "",
        "test_status": "NO_TEST",
        "duration_ms": "—",
    }
    if not test_cand.exists():
        return res
    if skip_tests or not has_gpp:
        res["test_status"] = "SKIP"
        return res

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as td:
        bin_out = os.path.join(td, f"{stem}_test")
        cmd = [
            "g++", "-std=c++20", "-O2",
            f"-I{repo_root / 'engine' / 'include'}",
            f"-I{repo_root / 'engine' / 'src'}",
            str(test_cand), "-o", bin_out,
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if comp.returncode != 0:
            res["test_status"] = "FAIL"
            res["duration_ms"] = f"{int((time.monotonic() - t0) * 1000)}ms"
            (raw_dir / f"cpp_fail_{stem}.log").write_text(comp.stderr + "\n" + comp.stdout, encoding="utf-8")
            return res
        run = subprocess.run([bin_out], capture_output=True, text=True, timeout=120)
        res["duration_ms"] = f"{int((time.monotonic() - t0) * 1000)}ms"
        if run.returncode == 0:
            res["test_status"] = "PASS"
        else:
            res["test_status"] = "FAIL"
            (raw_dir / f"cpp_fail_{stem}.log").write_text(run.stderr + "\n" + run.stdout, encoding="utf-8")
    return res

max_workers = min(8, os.cpu_count() or 4)
with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
    rows = list(ex.map(test_one, headers))

with open(cpp_jsonl, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

p_cnt = sum(1 for r in rows if r["test_status"] == "PASS")
f_cnt = sum(1 for r in rows if r["test_status"] == "FAIL")
print(f"[STAGE CPP] Inventoried {len(rows)} headers: PASS={p_cnt}, FAIL={f_cnt}")
PY

# ==============================================================================
# Execute Real-Hardware Benchmark Stages (Single Primary Model)
# ==============================================================================

# Stage 0: Environment, GPU, Zero-Spill Pre-Checks
run_script_if_exists "S0a" "ROCm Env Doctor" "tools/ROCM-ENV-DOCTOR-LINUX.sh" 0
run_script_if_exists "S0b" "GFX1101 Display/Headless Detect" "tools/DETECT-GFX1101-HEADLESS-LINUX.sh" 0
run_script_if_exists "S0c" "Zero-Spill SSD Audit" "tools/ZERO-SPILL-AUDIT-LINUX.sh" 0

# Stage 1: Track 1 Cumulative KLD & Zero-Code A/B
run_script_if_exists "S1" "Track 1 Cumulative ΔKLD + Zero-Code A/B" "tools/TRACK1-CUMULATIVE-KLD-AND-ZERO-CODE-AB.sh" 1

# Stage 2: Pack 26-28 Universal Model-Agnostic Profiles A/B
run_script_if_exists "S2" "Universal Model-Agnostic Profiles A/B (Pack 26-28)" "tools/BENCH-UNIVERSAL-MODEL-AGNOSTIC-AB-LINUX.sh" 1

# Stage 3: SOTA Profile Presets A/B
run_script_if_exists "S3" "SOTA Profile Presets A/B" "tools/BENCH-SOTA-PROFILES-AB-LINUX.sh" 1

# Stage 4: Phase C Wave 8-11 & Wave X/Y A/B
run_script_if_exists "S4a" "Phase C Wave 8-11 A/B" "tools/BENCH-PHASE-C-WAVE8-11-LINUX.sh" 1
run_script_if_exists "S4b" "Wave X/Y A/B" "tools/BENCH-WAVE-XY-AB-LINUX.sh" 1

# Stage 5: ROCm HIP Graph A/B
run_script_if_exists "S5" "ROCm HIP Graph A/B" "tools/ROCM-HIPGRAPH-AB-LINUX.sh" 1

# Stage 6-7: Full Standard Suites (LongCtx / Multi-Turn 20T / JA Quality)
if [[ "$QUICK_MODE" -eq 0 ]]; then
  run_script_if_exists "S6a" "Long-Context RX 7800 XT Bench" "tools/BENCH-LONGCTX-RX7800XT-LINUX.sh" 1
  run_script_if_exists "S6b" "Multi-Turn 20T Bench" "tools/BENCH-MULTITURN-20T-LINUX.sh" 1
  run_script_if_exists "S7"  "Japanese Quality Gate Bench" "tools/BENCH-JAPANESE-QUALITY-LINUX.sh" 1
else
  append_stage_jsonl "S6a-S7" "LongCtx / MultiTurn-20T / JA Quality" "SKIP (--quick)" "0s" "0.0" "" "" "—" "—" "—"
fi

# Stage 8: Optional 10-Min Sustained Thermal/Power Run
if [[ "$INCLUDE_SUSTAINED" -eq 1 ]]; then
  run_script_if_exists "S8" "Sustained 10-Min Thermal/Power Bench" "tools/BENCH-SUSTAINED-10M-RX7800XT-LINUX.sh" 1
else
  append_stage_jsonl "S8" "Sustained 10-Min Thermal/Power" "SKIP (opt-in)" "0s" "0.0" "" "" "—" "—" "—"
fi

# Stage 9: Desktop Linux ROCm Telemetry Node Tests
if command -v node >/dev/null 2>&1 && [[ -f "$REPO_ROOT/tests/rx7800xt-linux-rocm-telemetry.test.mjs" ]]; then
  run_stage "S9" "Desktop Linux ROCm Telemetry Tests" 0 \
    node --test "$REPO_ROOT/tests/rx7800xt-linux-rocm-telemetry.test.mjs"
fi

# ==============================================================================
# Build Consolidated Detailed Report via tools/build_agy_unmeasured_report.py
# ==============================================================================
RUN_T1="$(date +%s)"
TOTAL_ELAPSED="$((RUN_T1 - RUN_T0))"
SWAP_END_MIB="$(read_swap_used_mib)"
ZERO_SSD_STATUS="PASS"
if awk -v s="$SWAP_END_MIB" 'BEGIN { exit !(s > 0.0) }' 2>/dev/null; then
  ZERO_SSD_STATUS="WARN (SwapUsed=${SWAP_END_MIB} MiB > 0)"
fi

GIT_BRANCH="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
GIT_HEAD="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
CPU_MODEL="$(lscpu 2>/dev/null | awk -F: '/Model name/ {gsub(/^ +/, "", $2); print $2; exit}' || echo unknown)"
GPU_INFO="$(read_gpu_snapshot)"
NV_INFO="$(read_nvidia_snapshot)"

python3 - "$META_JSON" <<PY
import json, sys
meta = {
    "ts_iso": """${TS_ISO}""",
    "total_elapsed_s": int("""${TOTAL_ELAPSED}"""),
    "git_branch": """${GIT_BRANCH}""",
    "git_head": """${GIT_HEAD}""",
    "bin_path": """${BIN_PATH:-NOT_FOUND}""",
    "model_path": """${MODEL_PATH:-NOT_SET}""",
    "cpu_model": """${CPU_MODEL}""",
    "gpu_info": """${GPU_INFO}""",
    "nv_info": """${NV_INFO}""",
    "swap_start_mib": """${SWAP_START_MIB}""",
    "swap_end_mib": """${SWAP_END_MIB}""",
    "zero_ssd_status": """${ZERO_SSD_STATUS}""",
}
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
PY

python3 "$REPO_ROOT/tools/build_agy_unmeasured_report.py" \
  --repo-root "$REPO_ROOT" \
  --meta-json "$META_JSON" \
  --stages-jsonl "$STAGES_JSONL" \
  --cpp-jsonl "$CPP_JSONL" \
  --out-archive "$ARCHIVE_REPORT" \
  --out-latest "$LATEST_REPORT"

echo "================================================================================"
echo "[DONE] Total elapsed: ${TOTAL_ELAPSED}s"
echo "[AGY REPORT] $LATEST_REPORT"
echo "[ARCHIVE]    $ARCHIVE_REPORT"
echo "================================================================================"
