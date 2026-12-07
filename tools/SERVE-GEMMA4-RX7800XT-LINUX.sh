#!/usr/bin/env bash
# ==============================================================================
# SERVE-GEMMA4-RX7800XT-LINUX.sh
# Turnkey Bare-Metal Ubuntu 24.04.5 LTS + ROCm 10.2.0 OpenAI-Compatible Server
# Launcher for Gemma 4 (26B-A4B, 12B Unified, E4B, E2B) on AMD RX 7800 XT 16 GB
# (gfx1101, 15.50 GiB safe HIP cap) + Ryzen 7 9700X (Zen 5) + 32 GB DDR5 (0-SSD).
# ==============================================================================
set -euo pipefail

VARIANT="26b-a4b"
PRESET="ja-chat"
MODEL_PATH=""
DRAFT_MODEL=""
MMPROJ_PATH=""
NO_MMPROJ_OFFLOAD=0
CTX_LEN=""
KV_TYPE=""
FORCE_UNSAFE_KV=0
SPEC_N=""
NO_MTP=0
MOE_CACHE_MIB=""
N_CPU_MOE=""
PIN_ZEN5_CORES=0
HIPBLASLT_OVERRIDE=""
HOST="127.0.0.1"
PORT="8080"
SERVER_BIN="${LLAMA_SERVER_BIN:-llama-server}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: SERVE-GEMMA4-RX7800XT-LINUX.sh [OPTIONS]

Gemma 4 Turnkey Server Launcher for Ubuntu 24.04.5 + ROCm 10.2.0 + RX 7800 XT (16 GB):
  --variant NAME           26b-a4b | 12b-unified | e4b | e2b (default: 26b-a4b)
  --preset NAME            ja-chat | coding | 256k-vram | baseline (default: ja-chat)
  --model PATH             Path to Gemma 4 GGUF model (required unless --dry-run)
  --draft-model PATH       Optional 4-layer G-MTP drafter GGUF (mtp-gemma-4-*-Q8_0.gguf)
  --mmproj PATH            Optional multimodal projector (e.g. mmproj-gemma-4-12b-it-qat-q4_0.gguf)
  --no-mmproj-offload      Keep gemma4uv/mmproj on CPU (avoids #24251 F16 NaN if seen)
  --ctx N                  Context length override (default: 32768/131072/262144 by variant/preset)
  --kv f16|q8_0            KV cache type (default: f16 for e4b/e2b/12b<=128K, q8_0 for 256K)
  --force-unsafe-kv        Allow q4_0/fp8 KV (NOT recommended on gfx1101 Gemma 4)
  --spec N                 MTP draft length (--spec-draft-n-max; auto: 2 hybrid 26B, 3 VRAM)
  --no-mtp                 Disable MTP speculative decoding
  --moe-cache-mib N        Explicit MoE VRAM cache budget (MiB) for 26B-A4B hybrid mode
  --n-cpu-moe N            Explicit MoE layers offloaded to CPU RAM for 26B-A4B hybrid mode
  --hipblaslt-override F   Path to gemma4_gfx1101_rocm102.txt tuning table
  --pin-zen5-cores         Pin server to Ryzen 7 9700X physical cores 0-6 (taskset -c 0-6)
  --host ADDR              Bind host (default: 127.0.0.1)
  --port N                 Bind port (default: 8080)
  --server-bin PATH        llama-server binary path (default: llama-server)
  --dry-run                Print resolved environment, guardrails, and exact argv
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant)            VARIANT="$2"; shift 2 ;;
    --preset)             PRESET="$2"; shift 2 ;;
    --model)              MODEL_PATH="$2"; shift 2 ;;
    --draft-model)        DRAFT_MODEL="$2"; shift 2 ;;
    --mmproj)             MMPROJ_PATH="$2"; shift 2 ;;
    --no-mmproj-offload)  NO_MMPROJ_OFFLOAD=1; shift ;;
    --ctx)                CTX_LEN="$2"; shift 2 ;;
    --kv)                 KV_TYPE="$2"; shift 2 ;;
    --force-unsafe-kv)    FORCE_UNSAFE_KV=1; shift ;;
    --spec)               SPEC_N="$2"; shift 2 ;;
    --no-mtp)             NO_MTP=1; shift ;;
    --moe-cache-mib)      MOE_CACHE_MIB="$2"; shift 2 ;;
    --n-cpu-moe)          N_CPU_MOE="$2"; shift 2 ;;
    --hipblaslt-override) HIPBLASLT_OVERRIDE="$2"; shift 2 ;;
    --pin-zen5-cores)     PIN_ZEN5_CORES=1; shift ;;
    --host)               HOST="$2"; shift 2 ;;
    --port)               PORT="$2"; shift 2 ;;
    --server-bin)         SERVER_BIN="$2"; shift 2 ;;
    --dry-run)            DRY_RUN=1; shift ;;
    -h|--help)            usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

case "${VARIANT}" in
  26b-a4b|12b-unified|e4b|e2b) ;;
  *) echo "Error: invalid --variant '${VARIANT}' (expected 26b-a4b|12b-unified|e4b|e2b)" >&2; exit 2 ;;
esac
case "${PRESET}" in
  ja-chat|coding|256k-vram|baseline) ;;
  *) echo "Error: invalid --preset '${PRESET}' (expected ja-chat|coding|256k-vram|baseline)" >&2; exit 2 ;;
esac

if [[ -z "${MODEL_PATH}" ]]; then
  if [[ ${DRY_RUN} -eq 1 ]]; then
    MODEL_PATH="gemma-4-${VARIANT}-it.gguf"
  else
    echo "Error: --model PATH is required" >&2
    exit 2
  fi
fi

# Variant-aware defaults
if [[ -z "${CTX_LEN}" ]]; then
  case "${VARIANT}:${PRESET}" in
    26b-a4b:256k-vram|12b-unified:256k-vram) CTX_LEN="262144" ;;
    26b-a4b:*)      CTX_LEN="32768" ;;
    12b-unified:*)  CTX_LEN="131072" ;;
    e4b:*|e2b:*)    CTX_LEN="131072" ;;
  esac
fi

if [[ -z "${KV_TYPE}" ]]; then
  if [[ "${CTX_LEN}" -ge 262144 ]]; then
    KV_TYPE="q8_0"
  elif [[ "${VARIANT}" == "26b-a4b" ]]; then
    KV_TYPE="q8_0"
  else
    KV_TYPE="f16"  # F16 KV beats Q8_0 by +8.5% on RX 7800 XT HIP when VRAM permits
  fi
fi

if [[ "${KV_TYPE}" != "f16" && "${KV_TYPE}" != "q8_0" && ${FORCE_UNSAFE_KV} -eq 0 ]]; then
  echo "Error: KV type '${KV_TYPE}' is rejected on RX 7800 XT Gemma 4 (no native FP8; Q4_0 causes KL=1.088). Use f16 or q8_0, or pass --force-unsafe-kv." >&2
  exit 2
fi

# Auto MTP draft length: 2 for 26B-A4B hybrid, 3 for full-VRAM 12B/E4B/E2B
HYBRID_MOE=0
if [[ "${VARIANT}" == "26b-a4b" && ( -n "${N_CPU_MOE}" || -n "${MOE_CACHE_MIB}" || "${CTX_LEN}" -ge 65536 ) ]]; then
  HYBRID_MOE=1
fi
if [[ -z "${SPEC_N}" ]]; then
  if [[ "${VARIANT}" == "26b-a4b" && ${HYBRID_MOE} -eq 1 ]]; then
    SPEC_N="2"
  else
    SPEC_N="3"
  fi
fi

# Sampling preset (Gemma 4 Japanese optimal: DRY=0, temp=0.6..1.0, top_p=0.95, top_k=64)
TEMP="0.8"; TOP_P="0.95"; TOP_K="64"; MIN_P="0.05"; REPEAT_PEN="1.0"
case "${PRESET}" in
  ja-chat)   TEMP="0.8"; TOP_P="0.95"; TOP_K="64"; MIN_P="0.05"; REPEAT_PEN="1.0" ;;
  coding)    TEMP="0.6"; TOP_P="0.95"; TOP_K="64"; MIN_P="0.0";  REPEAT_PEN="1.0" ;;
  256k-vram) TEMP="0.6"; TOP_P="0.95"; TOP_K="64"; MIN_P="0.0";  REPEAT_PEN="1.0" ;;
  baseline)  TEMP="1.0"; TOP_P="0.95"; TOP_K="64"; MIN_P="0.0";  REPEAT_PEN="1.0" ;;
esac

# ROCm 10.2.0 environment hygiene
ENV_ARGS=(
  -u HSA_OVERRIDE_GFX_VERSION
  -u GPU_MAX_HW_QUEUES
  -u ROCBLAS_USE_HIPBLASLT_BATCHED
)
if [[ "${PRESET}" == "baseline" ]]; then
  ENV_ARGS+=(
    "ROCBLAS_USE_HIPBLASLT=0"
    "STRATA_GEMMA4_KV_RING=0"
    "STRATA_GEMMA4_RDNA3_FA=0"
    "STRATA_GEMMA4_MOE_RDNA3=0"
    "STRATA_GEMMA4_PLE_FUSE=0"
    "STRATA_GEMMA4_MTP_OPT=0"
  )
else
  ENV_ARGS+=("ROCBLAS_USE_HIPBLASLT=1")
  if [[ -n "${HIPBLASLT_OVERRIDE}" ]]; then
    ENV_ARGS+=("HIPBLASLT_TUNING_OVERRIDE_FILE=${HIPBLASLT_OVERRIDE}")
  fi
  # Avoid #26738 page fault when 26B-A4B offloads MoE experts to CPU
  if [[ "${VARIANT}" == "26b-a4b" && ${HYBRID_MOE} -eq 1 ]]; then
    ENV_ARGS+=("GGML_CUDA_DISABLE_GRAPHS=1")
  fi
fi

ARGV=(
  "${SERVER_BIN}"
  -m "${MODEL_PATH}"
  --host "${HOST}"
  --port "${PORT}"
  -c "${CTX_LEN}"
  -np 1
  --no-swa-full
  -ub 512
  -ngl 99
  -fa on
  --jinja
  --no-mmap
  -ctk "${KV_TYPE}"
  -ctv "${KV_TYPE}"
  --temp "${TEMP}"
  --top-p "${TOP_P}"
  --top-k "${TOP_K}"
  --min-p "${MIN_P}"
  --repeat-penalty "${REPEAT_PEN}"
  --dry-multiplier 0
)

if [[ -n "${MMPROJ_PATH}" ]]; then
  ARGV+=(--mmproj "${MMPROJ_PATH}")
  if [[ ${NO_MMPROJ_OFFLOAD} -eq 1 ]]; then
    ARGV+=(--no-mmproj-offload)
  fi
fi

if [[ ${NO_MTP} -eq 0 && -n "${DRAFT_MODEL}" && "${PRESET}" != "baseline" ]]; then
  ARGV+=(--model-draft "${DRAFT_MODEL}" --spec-type draft-mtp --spec-draft-n-max "${SPEC_N}")
fi

if [[ "${VARIANT}" == "26b-a4b" && ${HYBRID_MOE} -eq 1 ]]; then
  ARGV+=(--fit off)
  if [[ -n "${MOE_CACHE_MIB}" ]]; then
    ARGV+=(--moe-cache-mib "${MOE_CACHE_MIB}" --moe-cache-cpu-share 0.90)
  elif [[ -n "${N_CPU_MOE}" ]]; then
    ARGV+=(--n-cpu-moe "${N_CPU_MOE}")
  else
    ARGV+=(--n-cpu-moe 10)
  fi
fi

echo "=== Gemma 4 RX 7800 XT Linux ROCm 10.2.0 Server ==="
echo "  Variant   : ${VARIANT} (preset=${PRESET}, hybrid_moe=${HYBRID_MOE})"
echo "  Context   : ${CTX_LEN} tokens | KV: ${KV_TYPE} | SWA: bounded (--no-swa-full, -np 1, -ub 512)"
echo "  Sampling  : temp=${TEMP}, top_p=${TOP_P}, top_k=${TOP_K}, min_p=${MIN_P}, repeat=${REPEAT_PEN}, DRY=0"
echo "  Contract  : final_logit_softcapping=30.0, attn_scale=1.0, <|channel>thought, strict 0-SSD (--no-mmap)"
echo "  Endpoint  : http://${HOST}:${PORT}/v1"

if [[ ${DRY_RUN} -eq 1 ]]; then
  echo "[DRY-RUN] Command:"
  if [[ ${PIN_ZEN5_CORES} -eq 1 ]]; then
    printf '  taskset -c 0-6 env'
  else
    printf '  env'
  fi
  printf ' %q' "${ENV_ARGS[@]}" "${ARGV[@]}"
  printf '\n'
  exit 0
fi

if [[ ${PIN_ZEN5_CORES} -eq 1 ]] && command -v taskset >/dev/null 2>&1; then
  exec taskset -c 0-6 env "${ENV_ARGS[@]}" "${ARGV[@]}"
fi
exec env "${ENV_ARGS[@]}" "${ARGV[@]}"
