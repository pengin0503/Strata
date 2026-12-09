# Strata Zero-Config Auto-Tuner Specification ("おまかせ / Auto" Mode)

**Last Updated**: `2026-12-09`  
**Reference Implementation**: [`tools/strata_zero_config_autotuner.py`](../tools/strata_zero_config_autotuner.py)  
**Target UX**: Everyday local LLM users should never have to manually tune `temperature`, `n_ctx`, `n_batch`, `draft_n`, or `min_p`/`top_p`/`repeat_penalty` per prompt. Strata's **Auto ("おまかせ")** mode computes safe, optimal values automatically while strictly honoring **0-SSD** and OS-specific VRAM caps (`15872 MiB` Ubuntu headless / `15360 MiB` Ubuntu display / `14848 MiB` Win11 WDDM).

---

## 1. Five Automatic Tuning Pillars

| Pillar | Problem Solved | Strata Automatic Policy |
| :--- | :--- | :--- |
| **1. Content-Adaptive `temperature`** | Code/math needs deterministic output while creative writing needs diversity | Zero-latency intent classification (`code_math`: `0.15`, `translation`: `0.25`, `factual_qa`: `0.30`, `reasoning_analysis`: `0.55`, `general_chat`: `0.65`, `creative_roleplay`: `0.85`) |
| **2. Dynamic Context Auto-Growth (`n_ctx`)** | Manual context sizing either wastes VRAM or truncates long conversations | Starts compact (`8192`) and auto-expands in 0-SSD-safe tiers (`8K → 32K → 64K → 96K → 192K → 256K`) when usage exceeds `75%`, capped at `256K` (`linux-headless`) / `192K` (`linux-display` & `win11-wddm`) |
| **3. Prompt-Length-Adaptive Batch (`n_batch` / `n_ubatch`)** | Fixed batch sizes hurt short-prompt TTFT or under-utilize RDNA 3 MALL on long prefill | `<= 512 tok` → `512/256`; `<= 4K` → `1024/512`; `<= 16K` → `2048/512`; `> 16K` → `4096/1024` |
| **4. Acceptance-Rate-Adaptive Drafter `n` (MTP)** | Fixed draft length wastes verify cycles on hard tokens and leaves speed on easy code | Tracks EWMA acceptance rate `alpha` and dynamically scales `draft_n` across `0..6` (`<0.25` auto-pause, `0.62–0.76` → `3`, `>0.93` → `6`) |
| **5. Zero-Jargon `min_p` / `top_p` / `repeat_penalty`** | Non-specialists should not need to understand sampler math | Automatically paired per detected intent (`min_p 0.05–0.08`, `top_p 0.90–0.95`, `repeat_penalty 1.02–1.08`) |

---

## 2. CLI & Server / Desktop UI Integration

### Test Locally (Hardware-Free)
```bash
# Code generation at 12K prompt with high MTP acceptance (0.88)
python3 tools/strata_zero_config_autotuner.py \
  --prompt "Pythonで非同期キャッシュを実装して" \
  --prompt-tokens 12000 \
  --conversation-tokens 28000 \
  --accept-rate 0.88 \
  --os-profile linux-headless \
  --format markdown
```

### Planned Desktop UI & Server Wiring
1. **Single Default Toggle**: Expose **Auto ("おまかせ")** enabled by default in Strata Desktop UI; advanced sliders remain collapsed under "詳細設定 (Expert)" with instant manual override.
2. **Transparent Status Pill**: Show a compact non-intrusive badge per turn (e.g., `Auto: Code | T=0.15 | 32K | MTP n=5 | 0-SSD`).
3. **Optional Pre-Router Hook**: Keep zero-latency heuristic classification as the default (`< 0.1 ms`), with an optional lightweight front-end classifier hook (e.g., small router model) gated behind an opt-in flag so TTFT is never regressed.

---

## 3. Hard Safety Invariants

- Never exceeds `STRATA_HIP_SAFE_CAP_MIB` (`15872` / `15360` / `14848`) or triggers SSD swap.
- Never alters `STRATA_HC_Q8=0` or `STRATA_KV_FP8=0`.
- See [`NEXT_ACTION.md`](NEXT_ACTION.md) and [`RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md`](RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md).
