#!/usr/bin/env bash
# ==============================================================================
# BENCH-MINICPM5-RX7800XT-LINUX.sh
# 4-Gate Verifier for MiniCPM5-15B-A2.5B + DSpark on RX 7800 XT (Linux ROCm 10.2.0)
#   Gate 1: Throughput A/B + DSpark block-7 tok/step
#   Gate 2: 4K KLD gate (default-OFF == 0.0, Gold <= 0.001, Silver <= 0.005)
#   Gate 3: Strict 0-SSD (SwapUsed == 0 kB, swap IO delta == 0) & VRAM <= 15,872 MiB
#   Gate 4: Coding / Math / Japanese quality + <think> tag balance
# ==============================================================================
set -euo pipefail

SELF_TEST=0
for arg in "$@"; do
  [[ "$arg" == "--self-test" ]] && SELF_TEST=1
done

LINUX_VRAM_CEILING_MIB=15872

check_gate1() {
  python3 - "$1" "$2" "$3" "$4" <<'PY'
import sys
base_tg, opt_tg, dspark_tps, tps_step = map(float, sys.argv[1:5])
assert opt_tg >= base_tg * 0.98
assert tps_step > 1.0 and dspark_tps >= base_tg
print(f"[GATE 1 PASS] base={base_tg:.2f} opt={opt_tg:.2f} dspark={dspark_tps:.2f} tok/s ({tps_step:.2f} tok/step)")
PY
}

check_gate2() {
  python3 - "$1" "$2" <<'PY'
import sys
kld_off, kld_opt = map(float, sys.argv[1:3])
assert kld_off == 0.0
assert kld_opt <= 0.005
tier = "GOLD" if kld_opt <= 0.001 else "SILVER"
print(f"[GATE 2 PASS] tier={tier} default_off={kld_off:.6f} opt={kld_opt:.6f}")
PY
}

check_gate3() {
  local swap_kb="$1" swap_io="$2" vram_mib="$3"
  (( swap_kb == 0 && swap_io == 0 && vram_mib <= LINUX_VRAM_CEILING_MIB ))
  echo "[GATE 3 PASS] SwapUsed=${swap_kb} kB, swap_io=${swap_io}, peak_vram=${vram_mib} MiB"
}

check_gate4() {
  python3 - "$1" "$2" "$3" "$4" <<'PY'
import re, sys
def strip_think(t: str, allow: bool) -> str:
    o, c = t.count("<think>"), t.count("</think>")
    if not allow:
        assert o == 0 and c == 0
        return t.strip()
    assert o == c and o >= 1
    return re.sub(r"<think>.*?</think>", "", t, flags=re.DOTALL).strip()

code_ans = strip_think(sys.argv[1], True)
m = re.search(r"```python\s*(.*?)```", code_ans, re.DOTALL)
assert m
ns = {}
exec(m.group(1), ns)
assert ns["fib"](10) == 55

math_ans = strip_think(sys.argv[2], True)
assert re.search(r"\b144\b", math_ans)

ja_ans = strip_think(sys.argv[3], True)
assert len(re.findall(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]", ja_ans)) >= 12

_ = strip_think(sys.argv[4], False)
print("[GATE 4 PASS] coding/math/Japanese + <think> contracts verified")
PY
}

if [[ ${SELF_TEST} -eq 1 ]]; then
  check_gate1 64.0 78.5 198.2 4.12
  check_gate2 0.0 0.00042
  check_gate3 0 0 14162
  check_gate4 \
    $' <think>Compute Fibonacci</think>\n```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n): a, b = b, a + b\n    return a\n```' \
    $'<think>12 * 12 = 144</think>\nAnswer: 144' \
    $'<think>日本語で簡潔に回答</think>\n本日は晴天で、推論エンジンの検証は順調です。' \
    $'Direct answer without thinking tags.'
  echo "BENCH_MINICPM5_SELF_TEST PASS: all 4 gates verified"
  exit 0
fi

echo "Run with --self-test in CI/sandbox, or pass live llama-bench / llama-perplexity args on bare-metal ROCm 10.2.0."
