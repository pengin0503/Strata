# Qwen4-35B-A3B (`q4_lite`) on RX 7800 XT (`gfx1101`, HIP) — First Measurements

Date: 2026-12-04  
Branch: `rx7800xt-opt` (PR #7774 intake + `engine/src/prefill/gemm.cu` HIP fallback kernel)  
Hardware: Windows 11, Ryzen 7 9700X, 32 GB DDR5 (31.19 GB usable), AMD Radeon RX 7800 XT (`gfx1101`, 16 GB VRAM / 15,408 MiB WDDM budget)  
Model: `K:\Qwen4-35B-A3B\UD-IQ3_S\` (00001 + 00002), split via `qwen4_split_gguf.py` + `iq_pack.py --compat-bf16` (no requantisation; 40 trunk layers, `blk.40` MTP excluded, PLE direct SSD read from shard 2 at `~100k rows/s`).

---

## 1. Step 3 — Verification Gate vs `llama.cpp` (`b12973` Vulkan)

Greedy (`temperature=0`), `--max-context 32768 --kv int8 --spec 2 --max-new 128`, same prompts as `K:\Qwen4-35B-A3B\RESULTS.md`:

| Prompt | Prompt tokens | First-token match | Greedy 32-tok match | Strata decode (tok/s) | Quality / Collapse |
| :--- | ---: | :---: | ---: | ---: | :--- |
| **a) 日本語** | 38 | **PASS (True)** | **18 / 32** (1–18 exact) | **57.86** | Natural Japanese, zero collapse |
| **b) コード** | 33 | **PASS (True)** | **31 / 32** | **57.02** | Valid Python `merge_sorted_lists`, zero collapse |

First 10 token IDs (identical between `llama.cpp` and Strata):
- `ja`: `[95779, 113652, 247443, 174635, 9616, 33119, 11106, 4744, 5205, 3950]`
- `code`: `[8160, 579, 264, 12654, 709, 421, 78161, 1330, 10300, 10278]`

---

## 2. Step 4 — 32K & Context Sweep Raw Measurements (`STRATA_WMMA_GEMM=1`, `--kv int8`, `--spec 2`)

| Case | `--max-context` | `--kv-resident` | Prompt (tok) | Gen (tok) | Prefill (tok/s) | Decode (tok/s)* | Expert Cache (VRAM) | Peak Sys RAM (GB / 31.19) | Proc WS (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ctx32k_p4k` | 32,768 | — | 4,096 | 64 | **2,045.26** | 136.21 | 7,174 slots (10.12 GiB) | **23.88** | 14.62 |
| `ctx32k_p16k` | 32,768 | — | 16,384 | 32 | **2,213.69** | 111.17 | 7,174 slots (10.12 GiB) | **23.90** | 15.24 |
| `ctx64k_p4k` | 65,536 | 20,480 | 4,096 | 64 | **2,033.09** | 132.94 | 7,225 slots (10.20 GiB) | **24.57** | 14.67 |
| `ctx128k_p4k` | 131,072 | 20,480 | 4,096 | 64 | **2,007.39** | 133.99 | 7,158 slots (10.10 GiB) | **25.03** | 15.34 |
| `ctx256k_p4k` | 262,144 | 20,480 | 4,096 | 64 | **1,975.22** | 132.54 | 7,024 slots (9.91 GiB) | **26.36** | 15.32 |

*\*Note: Synthetic repeating-pattern prompts trigger high `--spec 2` suffix-draft acceptance (~111–136 tok/s). For natural non-repeating generation, use the Step 3 numbers above (**57.0–57.9 tok/s**).*

---

## 3. Comparison vs `llama.cpp` (`b12973` Vulkan) & Inkling (`rx7800xt-opt`)

| Engine / Model | Backend | Context | Prefill (tok/s) | Decode (tok/s) | System RAM (GB / 31.19) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B (`UD-IQ3_S`) — Strata** | **HIP (`gfx1101`)** | **32K** | **2,045–2,214** (4K–16K) | **57.0–57.9** (natural) | **23.88–23.90** |
| **Qwen4-35B-A3B (`UD-IQ3_S`) — Strata** | **HIP (`gfx1101`)** | **256K** | **1,975** (4K) | **132.5** (synth) | **26.36** |
| Qwen4-35B-A3B (`UD-IQ3_S`) — `llama.cpp` b12973 | Vulkan | 32K | 7.3–47.3 (short) | 35.2 (JP) / 36.1 (code) | 29.59–30.13 |
| Qwen4-35B-A3B (`UD-IQ3_S`) — `llama.cpp` MTP ON | Vulkan | 32K | 30.2–41.6 (short) | 36.3 (JP) / 40.8 (code) | 30.33–30.40 |
| Inkling-2-Mini (`IQ3_S`) — Strata (`RDNA3=1`) | HIP (`gfx1101`) | 32K | 1,971.8 (32K) | 53.3 | — |
