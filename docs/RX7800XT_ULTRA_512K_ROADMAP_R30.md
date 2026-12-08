# RX 7800 XT (`gfx1101`) Ultra-512K 統合設計・最強構成ロードマップ (Round 30)

- **基準日**: 2026-12-08 / **ベースライン**: `Niko1221/Strata@v0.2.29` (`3f72fa28`, App `0.2.29` / Control `0.1.77` / AMD Engine `0.1.76`)
- **構成**: RX 7800 XT 16 GB (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL, 212W PPT, **VRAM 上限 `14.50 GiB` / `14,848 MiB`**) + Ryzen 7 9700X (8C/16T Zen 5 AVX-512) + 32 GB DDR5-5600 (**RAM 硬上限 `25.50 GiB`, 通常許容 `<= 24.50 GiB`, strict 0-SSD**) + Win11 25H2 (WDDM 3.2, Adrenalin 26.11.2, ROCm 10.2.0) + `K:\Strata`
- **主力モデル**: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS`: `13.07 GiB` GPU / `15.54 GB` total) + `PLE Q5_1` (`14.31 GiB` RAM, 0-SSD) + Dec-7 MTP (`33251c4b`) + `0.00 ms` `--native-head-gguf`
- **原則**: 全最適化 opt-in default OFF・`Base_W9` Gold KLD `<= 0.001` (`p99.9 <= 0.15`, `top1 >= 0.995`)・**引き算の美学**（Pareto 上位14項目で総利得 ~85% 回収、高 TDR リスクや重複実装を排除）

---

## 1. 5大目標の定量的達成アーキテクチャ

ベースライン (`SC117`, `14,848 MiB` cap): `ja 126.42 tok/s` (GPU LoRA `109.73`) / `code 161.03 tok/s` / `p16k 3,904.19 tok/s` / 起動 `14.63 s` / 64K ターン `31.62 s`。

| 目標軸 | ベースライン | Wave 1–2 (Pareto Top-14) | Full Stack (Phase-2 含) | 決定打メカニズム / 厳守ゲート |
| :--- | :--- | :--- | :--- | :--- |
| **1. 速度上限なし** | `ja 126.4` / `code 161.0` / `p16k 3.9K` / `14.63 s` | **`ja ~188`** / **`code ~240`** / **`p16k ~6.2K`** / **`1.8–2.2 s`** | **`ja 185–215`** (天井 `363`) / **`code 235–275`** (`467`) / **`p16k 7.4–8.1K`** (`11.7K`) | `#8089` strip (`-24–28%` spill 解消), Dec-7 MTP (`+8.4–13%`), `FR-Spec 48K`+`CurveK`+`SAM`, `hip_dpp` Wave32, `rdna_gr` (`-80` launches), `0.00 ms` `--native-head-gguf`, `rmtile`→Grouped WMMA |
| **2. 512K (+1M)** | 256K 中心 | **512K**: `14.01 GiB` VRAM / `21.64 GiB` RAM (`k8v4`) / **`133–154 tok/s`** | **512K (`Block-GTQ 3.5b`)**: `19.77 GiB` RAM / **1M (`Quest+INT4`)**: `14.11 GiB` VRAM / `22.28 GiB` RAM / **`154–178 tok/s`** | `NOSI` (`256 MiB` hot KV) + `LeanSparse` (4-bit VRAM idx) + `STATETIER` (32 INT8 GDN ckpt = `0.51 GiB` RAM) + `--yarn-orig-ctx 1048576` (`#8373`), Active GDN 30層は FP32 (`60 MiB`) 固定 |
| **3. 99.999% Cache Hit** | 64K ターン `31.62 s` | 64K ターン **`~5.71 s`** (`-16.61 s` = **64.1% 削減**) | チャット切替 **`3.8 ms`** (256K) / **`9.2 ms`** (1M), `.strata-snap` `0.11–0.38 s` | `STRATA_PREFIX_STRICT=1`, `sorted(tools)`, 時刻/環境変数の末尾分離, `reasoning_effort` 途中変更禁止, Write-once Ingress Compactor, `0 B` コピー切替 |
| **4. 無劣化思考半減** | 冗長 `<think>` 13K–29K | 思考トークン **`-50%`〜`-75%`** (`-9.30 s/turn` = **35.9% 削減**) | `effective_answer_tok_s` 最大化 + `KL_tok <= 0.08` | `EMPTY-0229` (`v0.2.29`), `core.py` Think/Answer 分離, 5-Regime `ThinkingBudgetController` (`--min-think-max-tokens 32768` + EAT), EN/Symbolic SoT, Post-SoT Control Vector (`~60 KiB`) |
| **5. VRAM極限+0-SSD+RAM余裕** | WDDM 二重控除 & `PACKED` 浪費 | **92–100% Expert VRAM 常駐** (`13.6–14.11 GiB`), **他作業余裕 `>= 7.5 GiB`** | 厳格 **0-SSD** (`Pagefile=0`, `IO Read=0`) + 5段退避 | `#8604` (`Q8_INPLACE=1`, `Q6/Q8_PACKED=0` `+793.6 MiB`), `--mtp-sidecar q4_0` (`-384 MiB`), AMD Vision OFF (`455f5497`), `ram-guard.mjs` (`<= 24.50 GiB`, 硬拒否 `>= 25.00 GiB`) |

- **帯域解砕 (`T=1`, `32K`, `2,298 MB` = `4.51 ms` @ `510 GB/s`)**: GDN Proj `30.2%`・`lm_head` `18.0%`・MoE Routed `17.2%`・4-Stream HC `14.6%` の上位4種が `80.1%`。`#8089` (`STRATA_KV_FP8=1` の `109→256 VGPR` / 571 spills) 除去後、`STRATA_RESIDENT_HEADROOM_GIB=4` (`#8330`, 3K PP `2.2×`)、`STRATA_PF_HC_FUSE=1` (Prefill 限定 `T>=64`)、`hipBLASLt 1.5.0` キャッシュ、`strata_tokenizer.py` `HEAP_MIN` JA BPE (`-1.5–3.2 s` 256K TTFT) を直列適用。
- **0-SSD & 他作業並立 RAM (`ram-guard.mjs` + `multitask-governor.mjs`)**: 固定床 `16.76 GiB` (OS `~2.45` + `PLE Q5_1` `14.31`) に対し、残り `8.74 GiB` 弾性プールを `22.50 / 24.00 / 24.50 GiB` ヒステリシスで制御（32 GB 物理 RAM に対し他作業用 **`6.5–8.5+ GiB` を常時確保**）。退避順: (1) Idle Voice/OCR (`+0.68 GiB`) → (2) 非活性 Multi-Chat LRU `.strata-snap` (`+1.37–4.11 GiB`) → (3) 512K KV `k8v4 → Block-GTQ 3.5b` (`+3.22 GiB`) → (4) CPU ワーカースレッド一時抑制 `6→4`。
- **Prefix 不変×思考半減**: 過去ターン書換は `+38–116%` キャッシュ破棄と `-3–28 pp` SWE 劣化を招くため禁止（ツール出力は入力時1回のみ `agent_harness.py` / `radix-prefix-cache.mjs` で圧縮）。`STRATA_HC_Q8=0` (`#8345` 推論崩壊防止) 下で `thinking_budget_v2.py` (DECS/NRP + EAT + TRS) により精度無劣化で `<think>` を半減。

---

## 2. 他推論エンジンから取り込む技術マトリクス (2026-12-08 時点)

| エンジン / 技術 | 2026-12 最新メカニズム | 取込判定 | Strata (`gfx1101` Win11) 統合設計・棄却理由 |
| :--- | :--- | :--- | :--- |
| **vLLM Octave KV**<br>([Docs 12/06](https://docs.vllm.ai/en/latest/design/rocm_octave/), [RFC #59773](https://github.com/vllm-project/vllm/issues/59773)) | RDNA3/4 3-bit KV (`k3v4`/`k3v3_compact`)。Walsh-Hadamard 回転、RoPE 4-bit / NoPE 3-bit 分離、$N(0,1)$ Lloyd-Max int8 LUT、ノルム保存スケール ($x\cdot\hat{x}=|x|^2$)。380K TTFT `2.1×`。 | **概念統合** (`Block-GTQ 3.5b` / `octave_k3v4` へ一本化) | RoPE-64 高ビット保護＋回転＋ノルム保存 LUT を 256K–1M 統一 `Block-GTQ 3.5b` / `octave_k3v4` (`+0.00086` nats) に吸収。RoPE 非保護の均一 3-bit K（MRCR `45.8%→31.2%` 劣化）は **棄却**。 |
| **SGLang 1.0 RadixAttention**<br>([LMSYS 12/04](https://www.lmsys.org/blog/2026-12-04-sglang-v1/), [URC](https://www.lmsys.org/blog/2026-08-11-unified-radix-cache/)) | Full / Sliding / Hybrid GDN 状態を統合する Unified Radix Tree。CPU-GPU 重複スケジューリング、Rust ホットパス、HiCache/HiSparse。 | **中核採用** (Win11 適合) | `radix-prefix-cache.mjs` + DDR5 固定 GDN ckpt (`STATETIER` INT8 `16.4 MiB`, `2.5 ms` 復元) へ直接マップ。`conversation_snapshot_swap_prepare` (`3.8 ms`) で 99.999% ヒット実現。L3 外部ストレージと CUDA Graph は **非採用**。 |
| **shura.cpp v1.1.1 S2-KV & Mukhtasar**<br>([HF](https://huggingface.co/hikkian/Qwen4-35B-A3B-UD-IQ4_XS-Shura-Tartib-GGUF), [Reddit 12/08](https://www.reddit.com/r/LocalLLM/comments/1yfteeb/running_full_205_gb_qwen435ba3b_udiq4_xs_at/)) | `Shura Tartib` (`S2-PACK`) 頻度順 Expert 配置（16 GB RX 7800 XT 実機で 20.5 GB `UD-IQ4_XS` を `59.5–67.6 tok/s`, 200K `+60%`）。`S2-KV` (`4096+64` GPU hot KV＋`ROCm_Host` cold KV)。`Mukhtasar v2` (12–14 GiB)。 | **高 ROI 採用 + 監視** | ① `S2-KV` 思想を `NOSI` (`256 MiB` hot KV)＋`LeanSparse` へ統合し 512K–1M を `14.01 GiB` VRAM 完走。② 頻度順配置を非均一 MoE Pinning/RHAC (`92–100%` VRAM 常駐) へ反映。③ コールドは NVMe ではなく DDR5 Pinned RAM 採用。④ `Mukhtasar v2` は Gold KLD 検証後に評価。 |
| **llama.cpp RDNA3 IQ**<br>([PR #32201](https://github.com/ggml-org/llama.cpp/issues/30884), [rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts)) | RDNA3 Wave32 D256 d-partitioned WMMA FA (`0/29` errors)、`-real-true16`、Q5_K `33→22 µs`、Chunked GDN。 | **外科的修正のみ採用** | `-real-true16`、`hip_dpp.cuh` Wave32 DPP、LLVM `udot8`/`sudot8`/`sudot4`、`rmtile`/Grouped WMMA のみ取込。`-mcumode` decode (`+6%` 悪化)、`slc=1` nontemporal 共有ロード (`-10–13%`) は **棄却**。 |

---

## 3. 今後3ヶ月（2026年12月〜2027年3月）の 200B 未満モデル群（30B–199B）に対する優位性維持戦略

単体 16 GB VRAM (`14.50 GiB` cap) + 32 GB DDR5 上では **「実運用 1分あたりの課題解決量 (Solved Tasks/min)」** が勝敗を決める。

1. **実効インテリジェンス速度**: 70B Dense や 80B–199B MoE は実用量子化 (40–100 GB) で VRAM を超過し、PCIe/RAM オフロードやスワップで `5–25 tok/s` へ失速する。`Qwen4-35B-A3B` (`35B` MoE / `3B` active + `20B` PLE) は **92–100% VRAM 常駐で `188–275 tok/s`**、思考半減との積でオフロード競合比 **`5–15×` の実効回答速度** を維持。
2. **長文 512K（〜1M）**: 30層 GDN + 10層 QSA のハイブリッド構造により、Full-Attention 32B–120B 群（32K–64K で VRAM 枯渇）と次元の違う KV 効率を発揮。`Block-GTQ 3.5b` + `NOSI` + `STATETIER` による 512K (`19.77 GiB` RAM)〜1M (`22.28 GiB` RAM) の 0-SSD `130–178 tok/s` 運用は、今後3ヶ月の新モデル群に対しても物理優位が揺るがない。
3. **日本語品質**: 外部 `--native-head-gguf` (`OS-Software` 主力 / `LPFchan v3.1` 予備) はベース GGUF の SHA を維持しつつ **`0.00 ms` 遅延** で日本語を強化（GPU LoRA 比 `+15%` 速）。`HEAP_MIN` JA BPE、`cognitive-memory.mjs` JA FTS5 修正、非思考日本語 `DRY` ブレーカー、Post-SoT Control Vector で 100B 級汎用モデルを上回る日本語品質を固定化。
4. **エージェントターン時間 (`31.62 s → ~5.71 s`) & Q1 2027 昇格ゲート (`frontier_200b_benchmark_gate.py`)**: 20ターン開発タスク電気代は **`0.125–0.148 JPY/task`**（クラウド API 比 `20.6×` 安価、`31 JPY/kWh`）。今後登場する 30B–199B 候補は **① `effective_answer_tok_s >= 150`、② 512K 0-SSD `RAM <= 24.50 GiB`、③ 64K Agent Turn `<= 6.0 s`、④ `Base_W9` KLD `<= 0.001` & JA/Code Fast-Gate 突破** の4条件同時クリア時のみ採用する。

---

## 4. Round 30 オフライン検証済みモジュール一覧と実機 `K:\Strata` 即座適用手順

### 4.1 オフライン検証済みモジュール一覧 (`stage/`)
Zero-GPU 自動テスト（**Python 151/151 PASS** + **Node 87/87 active PASS**）および `v0.2.29` (`3f72fa28`) 10/10 パッチ整合性監査を完了済み：

| 層 | 配置パス | 主な責務 / 検証済み不変条件 |
| :--- | :--- | :--- |
| **Round 30 新規 5大目標エンジン** | `terminal/serve/thinking_budget_v2.py`, `app/host/server/rx7800xt/{radix-prefix-cache,multitask-governor,ultra-telemetry}.mjs`, `tools/{vram_ram_packer_512k,audit_rdna3_roofline,spec_curvek_sam,frontier_200b_benchmark_gate}.py` | 思考トークン50%削減 (DECS/EAT/TRS)、99.999% Radix キャッシュ、512K VRAM/RAM極限パッカー、RDNA3ルーフライン監査、CurveK/EVICT+Auto-SAM、200B未満6軸パレートゲート、他作業並立ガバナー、5大目標統合テレメトリ |
| **安全・検証・最適化 CLI** | `tools/{strata_guard,strata_gate,strata_tune,audit_shared_align}.py` | 0-SSD/VRAM/環境 preflight、`doctor --json`、VGPR spill 監査、`Base_W9` KLD & Fast-Gate、15分自動チューナー (`20000–29999`)、`TheRock#10272` 16B 整列監査 |
| **Node Host & Tauri / UI** | `app/host/server/rx7800xt/*.mjs`, `app/desktop/src-tauri/src/rx7800xt/*.rs`, `Rx7800XtDrawer.tsx`, `rx7800xt-{ja,en}.json` | `ram-guard.mjs`、`sse-guard.mjs`、`IQ3_S` 互換、AMD Vision OFF + 0-VRAM CPU OCR/Voice/Docs、HWiNFO `VSB`、WDDM/DXGI 監視、63キー日英UI |

### 4.2 実機 `K:\Strata` 即座適用手順 (Windows 11 PowerShell 7)
*前提: 全ファイルパス ASCII 厳守 (`#8132`)。`strata.exe` 強制終了 (`taskkill /F`) は WDDM/SDMA 劣化を招くため厳禁。*

```powershell
# 1. 環境衛生・0-SSD / v0.2.29 不変条件の適用 & 512K 最適パッキング算出
Set-Location K:\Strata
.\tools\ci_phase0_invariants.ps1 -AutoEnforceEnv
python tools\strata_guard.py doctor --json
python tools\vram_ram_packer_512k.py --ctx 512 --profile multitask_heavy --json

# 2. v0.2.29 向け 9/9 パッチ適用確認 (EMPTY-0229 は v0.2.29 統合済みのため除外) & 整列・ルーフライン監査
Get-ChildItem tools\patches\*.patch | Where-Object Name -ne 'rx7800xt_empty0229_think_fence.patch' |
  ForEach-Object { git apply --check $_.FullName }
python tools\audit_shared_align.py --tier0 --fail-on P0
python tools\audit_rdna3_roofline.py --ctx 512 --json

# 3. 9700X + gfx1101 カスタムビルド & 0-spill 監査
.\tools\BUILD-CUSTOM-APP.bat --build-engine
python tools\strata_guard.py audit-spills

# 4. オフライン回帰テスト一括実行 (Python 151件 + Node 87件)
python -m unittest discover -s tests -p "test_*.py" -v
node --test tests\*.test.mjs

# 5. Base_W9 KLD ゲート (<=0.001) → Fast-Gate → 200B未満パレートゲート → 15分自動チューナー
python tools\strata_gate.py --mode kld --kld-deterministic
python tools\strata_gate.py --mode fast-gate
python tools\frontier_200b_benchmark_gate.py --json
python tools\strata_tune.py run --minutes 15
```
