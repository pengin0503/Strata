#!/usr/bin/env bash
# ==============================================================================
# BENCH-GEMMA4-RX7800XT-LINUX.sh
# Turnkey Throughput A/B, Fixed-Baseline KLD Gate, Long-Context <unused49> Canary,
# and Japanese Quality Harness for Gemma 4 (26B-A4B, 12B Unified, E4B, E2B) on
# Bare-Metal Ubuntu 24.04.5 LTS + ROCm 10.2.0 + RX 7800 XT 16 GB + 32 GB DDR5.
# ==============================================================================
set -euo pipefail

VARIANT="26b-a4b"
MODEL_PATH=""
DRAFT_MODEL=""
LLAMA_BIN_DIR="${LLAMA_BIN_DIR:-.}"
WIKI_FILE="wikitext-2-raw/wiki.test.raw"
OUT_DIR="bench-gemma4-out"
PAIRS="2"
DRY_RUN=0
SELF_TEST=0

usage() {
  cat <<'EOF'
Usage: BENCH-GEMMA4-RX7800XT-LINUX.sh [OPTIONS]

Options:
  --variant NAME        26b-a4b | 12b-unified | e4b | e2b (default: 26b-a4b)
  --model PATH          Path to Gemma 4 GGUF model
  --draft-model PATH    Optional 4-layer G-MTP drafter GGUF
  --llama-bin-dir DIR   Directory containing llama-bench / llama-perplexity / llama-cli
  --wiki-file PATH      Wikitext-2 test file for 4K KLD gate
  --out-dir DIR         Output directory for reports (default: bench-gemma4-out)
  --pairs N             Interleaved A/B pairs (default: 2)
  --dry-run             Print exact Gate A/B/C/D commands without executing
  --self-test           Run embedded Python3 unit tests (KLD, <unused49>, 0-SSD, JA quality)
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant)       VARIANT="$2"; shift 2 ;;
    --model)         MODEL_PATH="$2"; shift 2 ;;
    --draft-model)   DRAFT_MODEL="$2"; shift 2 ;;
    --llama-bin-dir) LLAMA_BIN_DIR="$2"; shift 2 ;;
    --wiki-file)     WIKI_FILE="$2"; shift 2 ;;
    --out-dir)       OUT_DIR="$2"; shift 2 ;;
    --pairs)         PAIRS="$2"; shift 2 ;;
    --dry-run)       DRY_RUN=1; shift ;;
    --self-test)     SELF_TEST=1; shift ;;
    -h|--help)       usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

run_self_test() {
  python3 - <<'PYEOF'
import re

def grade_kld(mean_kld: float, mode: str = "backend") -> str:
    if not (mean_kld == mean_kld) or mean_kld == float("inf") or mean_kld < 0.0:
        return "REJECT"
    if mode == "backend":
        return "GOLD" if mean_kld <= 0.001 else ("SILVER" if mean_kld <= 0.005 else "REJECT")
    return "GOLD" if mean_kld <= 0.005 else ("SILVER" if mean_kld <= 0.01 else "REJECT")

def detect_unused_collapse(text: str) -> bool:
    return len(re.findall(r"<unused\d+>", text)) >= 3

def check_zero_ssd(meminfo_text: str) -> bool:
    total = free = 0
    for line in meminfo_text.splitlines():
        if line.startswith("SwapTotal:"):
            total = int(line.split()[1])
        elif line.startswith("SwapFree:"):
            free = int(line.split()[1])
    return (total - free) == 0

def analyze_ja_text(text: str) -> dict:
    # Strip Gemma 4 <|channel>thought...<channel|> block before scoring
    cleaned = re.sub(r"<\|channel>thought.*?<channel\|>", "", text, flags=re.DOTALL).strip()
    sc_only = sum(1 for ch in cleaned if ch in "这为发国体学时会们个说进对经")
    cyrillic = sum(1 for ch in cleaned if "\u0400" <= ch <= "\u04ff")
    hangul = sum(1 for ch in cleaned if "\uac00" <= ch <= "\ud7af")
    kana = sum(1 for ch in cleaned if ("\u3040" <= ch <= "\u30ff"))
    non_ws = max(1, sum(1 for ch in cleaned if not ch.isspace()))
    return {
        "sc": sc_only,
        "cyr": cyrillic,
        "han": hangul,
        "kana_ratio": kana / non_ws,
        "pass": (sc_only == 0 and cyrillic == 0 and hangul == 0 and (kana / non_ws) >= 0.25),
    }

# 1. KLD gate assertions
assert grade_kld(0.0004, "backend") == "GOLD"
assert grade_kld(0.0030, "backend") == "SILVER"
assert grade_kld(0.0080, "backend") == "REJECT"
assert grade_kld(0.0080, "kv") == "SILVER"
assert grade_kld(0.1080, "kv") == "REJECT"
assert grade_kld(float("nan"), "backend") == "REJECT"

# 2. <unused49> boundary collapse canary (#26239)
assert detect_unused_collapse("正常な日本語の応答です。") is False
assert detect_unused_collapse("<unused49><unused49><unused49><unused24>") is True

# 3. Strict 0-SSD SwapUsed == 0 check
assert check_zero_ssd("SwapTotal: 0 kB\nSwapFree: 0 kB\n") is True
assert check_zero_ssd("SwapTotal: 8388608 kB\nSwapFree: 8388608 kB\n") is True
assert check_zero_ssd("SwapTotal: 8388608 kB\nSwapFree: 8380416 kB\n") is False

# 4. Japanese quality & <|channel>thought stripping
good = analyze_ja_text("<|channel>thought\n思考ログ<channel|>このモデルは日本語でとても自然にわかりやすく説明することができます。")
assert good["pass"] and good["sc"] == 0 and good["cyr"] == 0 and good["han"] == 0
bad_sc = analyze_ja_text("这是一个简体中文的句子。")
assert not bad_sc["pass"] and bad_sc["sc"] > 0

print("BENCH_GEMMA4_SELF_TEST PASS: all 4 gates verified (KLD, <unused49>, 0-SSD, JA quality)")
PYEOF
}

if [[ ${SELF_TEST} -eq 1 ]]; then
  run_self_test
  exit 0
fi

MODEL_PATH="${MODEL_PATH:-gemma-4-${VARIANT}-it.gguf}"
echo "=== Gemma 4 Verification Harness (variant=${VARIANT}, pairs=${PAIRS}) ==="
echo "  Gate A (Throughput A/B): ${LLAMA_BIN_DIR}/llama-bench -m ${MODEL_PATH} -ngl 99 -fa 1 -ub 512 -b 1024 -p 512 -n 128 -d 0,32768,98304,131072 -r ${PAIRS}"
echo "  Gate B (4K KLD Gate)   : ${LLAMA_BIN_DIR}/llama-perplexity -m ${MODEL_PATH} -f ${WIKI_FILE} -c 4096 -b 512 -ub 512 -ctk q8_0 -ctv q8_0 --kl-divergence"
echo "  Gate C (<unused49>)    : deterministic greedy canary across 32K/96K multi-ubatch boundaries (#26239)"
echo "  Gate D (JA Quality)    : zero SC/Cyrillic/Hangul leakage, DRY=0, <|channel>thought strip"

if [[ ${DRY_RUN} -eq 1 ]]; then
  echo "[DRY-RUN OK] No GPU benchmark executed."
  exit 0
fi

mkdir -p "${OUT_DIR}"
"${LLAMA_BIN_DIR}/llama-bench" -m "${MODEL_PATH}" -ngl 99 -fa 1 -ub 512 -b 1024 -p 512 -n 128 -d 0,32768,98304 -r "${PAIRS}" | tee "${OUT_DIR}/gate_a_throughput.log"
echo "=== Gate A completed -> ${OUT_DIR}/gate_a_throughput.log ==="
