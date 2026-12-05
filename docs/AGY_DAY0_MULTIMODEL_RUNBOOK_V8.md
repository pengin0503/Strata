# AGY Day-0 Multi-Model Execution Runbook (Wave 8: Qwen4-27B / Flash / 4B & 9B / Gemma 4 & 5)

This companion runbook extends `docs/AGY_EXECUTION_RUNBOOK_V7_LOCAL_PC.md` with **Day-0 commands** for `agy` on the local Windows 11 PC (`K:\Strata`, RX 7800 XT `gfx1101` 16 GB, Ryzen 7 9700X, 32 GB DDR5, ROCm 10.2.0).

---

## Step 0: Verify Wave 8 Modules Locally

```powershell
cd K:\Strata
python tools\vram_planner_rx7800xt.py --self-test
python tools\multi_model_cascade_router.py --self-test
```

---

## Step 1: Day-0 Plan Before Downloading Any New Model

Always check exact Zero-SSD VRAM/RAM fit before pulling weights:

```powershell
# Qwen4-27B Dense @ 128K (100% VRAM) and 512K (Weights VRAM + Pinned DDR5 KV)
python tools\vram_planner_rx7800xt.py --model qwen4-27b --quant IQ3_S-GSQ --ctx 131072 --kv octave_k3v3_compact
python tools\vram_planner_rx7800xt.py --model qwen4-27b --quant IQ3_S-GSQ --ctx 524288 --kv octave_k3v3_compact

# Qwen4-35B-A3B UD-Q4_K_M + NGQ2 2-bit PLE + Co-Resident 4B Sidecar
python tools\vram_planner_rx7800xt.py --model qwen4-35b-a3b --quant UD-Q4_K_M --ctx 131072 --kv q8_0 --ple-bits 2.10 --co-resident-4b

# Qwen4-Flash (125B MoE) with NGQ2 2-bit PLE + REAP-256
python tools\vram_planner_rx7800xt.py --model qwen4-flash-125b --quant REAP256-IQ3_S --ctx 131072 --kv octave_k3v3_compact --ple-bits 2.10

# Gemma 4 12B Unified @ 256K (100% VRAM) & 26B-A4B MoE (Zero-SSD Hybrid)
python tools\vram_planner_rx7800xt.py --model gemma4-12b --quant Q4_0 --ctx 262144 --kv q8_0
python tools\vram_planner_rx7800xt.py --model gemma4-26b-a4b --quant Q4_0 --ctx 131072 --kv q8_0
```

---

## Step 2: Mandatory Windows 11 `gfx1101` Guardrails (All Models)

1. **Always set**:
   ```powershell
   $env:HIP_VISIBLE_DEVICES = "0"
   $env:GPU_MAX_HW_QUEUES = "1"
   $env:STRATA_PARTIAL_PIN_GIB = "13.42"
   $env:STRATA_V8_MULTIMODEL = "1"
   ```
2. **Never use**:
   - `GPU_MAX_HW_QUEUES=6` (causes hangs/crashes on RDNA 3 — TheRock `#9306`)
   - `FP8` weights on `gfx1101` (no native FP8 WMMA — always choose `Q8_0` instead)
   - `GGML_HIP_ROCWMMA_FATTN=ON` (up to `-41%` long-context prefill regression — llama.cpp `#24437`)
   - `TILE` FlashAttention on quantized KV (triggers FP16 dequant OOM — enforce `VEC` inline dequant)
   - `DFlash 2` on partially-offloaded hybrid MoE/27B until upstream AMD fix lands (use built-in MTP `n=2..3`)

---

## Step 3: Co-Resident 4B Sidecar + 35B-A3B Collaborative Stack (~12.0 GiB VRAM)

1. Launch **Primary** (`Qwen4-35B-A3B` `UD-IQ4_XS` or `UD-Q4_K_M` + NGQ2 PLE) with `--moe-cache-mib 2048 --spec-type draft-mtp --spec-draft-n-max 2` (~9.0 GiB VRAM).
2. Launch **Sidecar** (`Qwen4-4B` / `Qwen3.5-4B` `Q4_K_M`, 32K `q8_0` KV) on a second local port (~3.04 GiB VRAM).
3. Route incoming prompts through `tools\multi_model_cascade_router.py`:
   - Simple Japanese chat -> Resident `4B` (~175–205 tok/s w/ MTP)
   - Coding / Agent turns -> `4B -> 35B-A3B` Speculative Thinking + EASD reflection handoff + deterministic ReFold
   - High-stakes / Math / Architecture -> `35B-A3B` (or cold-swap `27B`) + Factored CoVe verification

---

## Step 4: Quality Gate Before Promoting Any Day-0 Model/Quant

Run `python tools\quality_gate_runner.py` and verify:
- `ΔKLD ≤ 0.006` (Octave KV target: `+0.00086–+0.00150` nats)
- Greedy Top-1 parity (and `final_logit_softcapping = 30.0` active for Gemma 4/5)
- 128K / 256K / 512K Needle 3/3
- Japanese Simplified Chinese / Hangul leakage `0.00%`
- Windows Task Manager / PerfMon **NVMe Read = 0 B/s** during inference
