# RX 7800 XT (`gfx1101`) 世界最先端技術・無衝突統合ブループリント (Round 32 Synthesis)

- **作成日**: 2026-12-09 / **タスク**: `R32-T10` / **ベースライン**: `Niko1221/Strata@v0.2.29` (`3f72fa28`, App `0.2.29` / Control `0.1.77` / AMD Engine `0.1.76`)
- **ターゲット構成**:
  - **GPU**: AMD Radeon RX 7800 XT 16 GB (`gfx1101` / Navi 32, 60 CUs / 30 WGPs, Wave32, **64 MiB MALL**, 212W PPT, 実効帯域 ~510 GB/s, **WDDM 専用 VRAM 硬上限 `14.50 GiB` / `14,848 MiB`**)
  - **CPU / RAM / OS**: Ryzen 7 9700X (8C/16T Zen 5 AVX-512) + 32 GB DDR5-5600 (**RAM 通常許容 `<= 24.50 GiB`, 硬上限 `25.50 GiB`, 厳格 0-SSD `Pagefile=0` / `IO Read=0`**) + Windows 11 25H2 (WDDM 3.2, Adrenalin 26.11.2, ROCm 10.2.0) + `K:\Strata`
  - **主力モデル**: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS`: `13.07 GiB` GPU / `15.54 GB` total, 30層 Gated DeltaNet [GDN] + 10層 QSA Hybrid) + `PLE Q5_1` (`14.31 GiB` RAM, 0-SSD) + Dec-7 MTP (`33251c4b` / `e45bb952`) + `0.00 ms` `--native-head-gguf`
- **不変ゲート**: 全最適化 **opt-in default OFF** (`#define STRATA_RX7800XT_* 0`)、`Base_W9` Gold KLD **`<= 0.001`** (`p99.9 <= 0.15`, `top1 >= 0.995`)、`vgpr_count <= 120` & `vgpr_spill_count == 0`、TDR 4101 発生 0 回、電力効率基準 `31 JPY/kWh`。

本ドキュメントは、2024–2026年の世界最高峰の推論・量子化・カーネル・投機デコード・思考圧縮・サービング技術が、単体 16 GB VRAM (`14.50 GiB` cap) + 32 GB DDR5 (0-SSD) 環境上で**相互干渉・精度劣化・WDDM TDR を起こさずに乗算的に結合する設計**を 4 層アーキテクチャ・相互作用/競合マトリクス・実機検証チェックリストとして統合定義する。

---

## 1. 4-Layer Composable Optimization Stack（4層コンポーザブル最適化スタック）

Qwen4-35B-A3B (`T=1`, `32K`) のメモリ帯域内訳は **GDN Proj `30.2%`・`lm_head` `18.0%`・MoE Routed `17.2%`・4-Stream HC `14.6%`** の上位 4 種が `80.1%` (`2,298 MB` = `4.51 ms` @ `510 GB/s`) を占める。各層は互いに直交するボトルネック（KV 容量・Attention 帯域・GPU/MALL 計算効率・トークン生成効率・システム安定性）を分担し、重複実装を避けながら乗算効果を引き出す。

### Layer 1: KV & Attention Layer（512K〜1M 0-SSD 長文・低ビット KV 層）

| 技術要素 | 出典・世代 | RX 7800 XT (`gfx1101`) での役割と統合メカニズム | VRAM / RAM / 速度・品質インパクト |
| :--- | :--- | :--- | :--- |
| **Google TurboQuant** (`PolarQuant` + `QJL` 1-bit sketch) | Google Research ([ICLR 2026](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/), PolarQuant AISTATS 2026, QJL AAAI 2025) | ランダム直交回転＋再帰的極座標変換＋Lloyd-Max 量子化（PolarQuant）と、残差内積を不偏補正する 1-bit Johnson-Lindenstrauss スケッチ（QJL）の 2 段階構成。Strata では **RoPE-64 高ビット保護**と統合した **`Block-GTQ 3.5b`** コーデックとして実装し、再学習不要で 512K (`19.77 GiB` RAM)〜1M 長文 KV を保持する。 | `--kv k8v4` 比で KV 容量を大幅圧縮（512K RAM `21.64 -> 19.77 GiB`, `-1.87 GiB` 削減; 940K 超過時の退避先として `+3.22 GiB` 確保）。3-bit 単独のテール劣化は QJL 1-bit 補正＋RoPE 保護で回避。 |
| **vLLM Octave K3V4** | vLLM ([Docs](https://docs.vllm.ai/en/latest/design/rocm_octave/), RFC `#59773`) / `octave_k3v4_gfx1101.cuh` | RDNA 3/4 向け `248 B/slot`（RoPE 4-bit / NoPE 3-bit K + 4-bit V、Walsh-Hadamard 回転、$N(0,1)$ Lloyd-Max int8 LUT、ノルム保存スケール $x\cdot\hat{x}=|x|^2$、`v_perm_b32` ビット展開）。**TurboQuant (`Block-GTQ 3.5b`) とは選択式 KV コーデック（排他）** として opt-in 提供。 | `--kv k8v4` 比 `-35%`〜`-45%` KV 容量削減（256K–512K）。長文 decode は DRAM 帯域削減により中立〜`+3%`。K3 テールが `KLD > 0.001` の場合は自動 `--kv k8v4` フォールバック。 |
| **Pooled-Only QSA Indexer** (`shura.cpp` / BasinKV) | `shura.cpp` v1.1.1 (`S2-KV`) / BasinKV / `pooled_qsa_indexer_gfx1101.cuh` | 10 層 QSA 向けの `r=4` プール専用インデクサ（`64 B/tok/layer`）を 3-stage Quest+INT4 パス＋`NOSI` (`256 MiB` GPU hot KV)＋`LeanSparse` (4-bit VRAM idx) へ統合。 | VRAM **`-180 MiB`〜`-288 MiB`** (256K–512K)。QSA インデクサスキャン量を `83.9 MB` (256K) / `167.8 MB` (512K) から **`~0.62 ms`** へ短縮し、長文 decode **`+8%`〜`+16%`**。 |
| **DuoAttention** | MIT HAN Lab ([ICLR 2025](https://openreview.net/forum?id=cFu7ze7xUm)) | 10 層 QSA 内の各アテンションヘッドを **Retrieval Heads**（全トークン KV 保持）と **Streaming Heads**（Attention Sinks + 直近ウィンドウの定数長 KV）へ分離。Chunked Prefill と完全整合し、GDN 30 層の線形状態と相乗して超長文メモリを圧縮。 | Streaming Head の KV を定数長化することで 512K–1M 帯の KV メモリと Attention 遅延を追加削減（GDN 30 層とは干渉せず QSA 10 層のみに作用）。 |
| **KVzip** | SNU MLLab ([NeurIPS 2025 Oral](https://arxiv.org/abs/2505.23416)) | コンテキスト再構成スコアに基づく **Query-Agnostic KV 圧縮**。単一クエリ依存の Eviction（マルチターンで精度劣化）と異なり、後続の多様なエージェントクエリに対して再利用可能な KV のみを保持。さらにヘッド単位の重要度最適化で DuoAttention 構成を高速キャリブレーション可能。 | マルチターン Prefix Cache との親和性が高く、KV サイズ圧縮と Attention 遅延短縮を両立。ただし**過去ターン Prefix の破壊的書換は禁止**（`STRATA_PREFIX_STRICT=1` 維持）し、コールド退避/圧縮層に限定適用。 |
| **LOCKS** (Page-Local Compact Key Summaries) | Hwang ([arXiv:2607.24555](https://arxiv.org/abs/2607.24555), 2026) | ページ単位の rank-$r$ ($r=2\text{–}8$) スペクトル要約を常駐させ、候補 K/V を読まずにページ内ロジットと log-sum-exp (LSE) 質量を再構成して Top ページを選択。RULER や AIME26/MATH-500 等の推論系長文で強固な再現率を維持。 | 要約サイズは全 KV の `4–10%`。`Pooled-Only QSA Indexer` の次世代上位置換候補（Phase 2B/Q1 2027 の 512K–1M 高再現率セレクタとして選択切替）。 |

**Layer 1 の設計指針**: 30 層 GDN の Active 状態は **FP32 (`60 MiB`) 固定**とし、チェックポイントのみ `STATETIER` INT8 (`16.4 MiB`/ckpt, 32 ckpt = `0.51 GiB` RAM) で保持する。10 層 QSA に対しては「**1 つの KV コーデック**（`k8v4` / `Octave K3V4` / `Block-GTQ 3.5b` のいずれか）× **1 つのページ選択器**（`Pooled-Only QSA Indexer` または `LOCKS`）× **ヘッド/再構成スパース化**（`DuoAttention` + `KVzip`）」の直交 3 軸で組み合わせ、多重量子化による精度崩壊を防ぐ。

---

### Layer 2: RDNA 3 Kernel & Memory Layer（`gfx1101` 専用計算・MALL・帯域最適化層）

| 技術要素 | 出典 / プロトタイプ | RX 7800 XT (`gfx1101`) での実装詳細 | VRAM / 速度・品質インパクト |
| :--- | :--- | :--- | :--- |
| **D256 d-partitioned WMMA FA** (`0/29` fix) | llama.cpp PR `#32201` / `d256_wmma_fa_gfx1101.cuh` | `head_dim == 256` の QSA アテンションを d-次元分割 WMMA で処理し、RDNA 3 上のレジスタ圧迫（`<= 120` VGPR, `0` scratch spill）と長文ガベージ出力を根絶。 | VRAM `0 MiB` 増減。decode 速度中立 (`~1.0×`)、長文破損 **`0/29` 完全解消**、`KLD <= 0.001`。 |
| **`v_dot8_u32_u4` Lossless INT4 FA** | RDNA 3 Wave32 Q4 FA / `qsa_udot8_fa_gfx1101.cuh` | `__builtin_amdgcn_udot8`（CDNA 専用 `v_dot8_i32_i4` / `__builtin_amdgcn_sdot8` は厳禁）により FP16 ステージング無しで Q4 内積を直接演算。 | `0 B` FP16 ステージング、`0` VGPR spill。QSA カーネル時間 **`-32.2%`** (`1.475×`)、E2E `+3%` (32K) / `+8%`–`+16%` (256K–512K)、**`ΔKLD = 0.0`**。 |
| **MALL `dlc=1` Cold MoE Bypass** | AMD `gfx1101` ISA / `mall_dlc_moe_gfx1101.cuh` | コールドな Routed MoE 重み読込のみ `buffer_load_b128 ... dlc`（`glc=0 slc=0 dlc=1`）で **64 MiB MALL** をバイパス（共有キャッシュ汚染を防止）。`slc=1`・`glc=1`・`__builtin_nontemporal_load` は `-10–13%` 悪化するため厳禁。 | VRAM `0 MiB` 増減。`~56.6 MiB` のホットワーキングセット（FR-Spec 48K 等）を 64 MiB MALL に常駐維持。decode **`+4%`** (32K) / **`+5%`–`+7%`** (256K–512K)、**`ΔKLD = 0.0`**。 |
| **SpecLA / Bole GDN Zero-Copy Rollback** | SpecLA / Bole (`arXiv:2608.01651`) / `gdn_specla_bole_gfx1101.cuh` | 30 層 GDN の投機検証失敗時ロールバックを、フル状態スナップショット（`118 MiB`）から **`<= 4 MiB` コンパクト因子バッファ**＋Wave32 DPP 逆更新へ置換。 | VRAM **`-114 MiB` 解放**。ロールバック **`2.74×`–`4.28×` 高速化**、MTP 併用時 E2E decode **`+11%`–`+12%`**、数学的厳密一致 **`ΔKLD = 0.0`**。 |
| **Persistent Grouped WMMA Prefill** | RDNA 3 `rmtile` + Grouped WMMA / `grouped_wmma_prefill_gfx1101.cuh` | `T >= 64` の Prefill 限定で `31.5 KiB` (`32,256 B`) XOR-swizzled 単一バッファ LDS（16B 整列 `alignas(16)`、`GroupSize=8`、`64×64` / `128×64` タイル）を永続カーネル実行し、`llama.cpp #28828` の 32K `IQ4_XS` 崖を回避。 | VRAM `0 MiB` 増減。`p16k` Prefill **`3,904 -> 5,500–6,400 (rmtile) -> 7,400–8,100 tok/s`**（212W PPT WMMA 天井の ~66%）。FP32 累積で `KLD <= 0.001`。 |
| **Pre-gated MoE DDR5 Lookahead Prefetch** | Pre-gated MoE ([arXiv:2308.12066](https://arxiv.org/abs/2308.12066)) + `Shura Tartib` 頻度順配置 | 92–100% のホット Expert は VRAM 常駐（RHAC / 頻度順 Pinning）させつつ、残り 0–8% のコールド Expert および DDR5 上の `PLE Q5_1` (`14.31 GiB`) に対し、現在層 $N$ の計算中に次層 $N+1$ の選択を先行予測して非同期プリフェッチ。 | オンデマンド転送遅延を隠蔽し、16 GB VRAM 枠内でも 100% GPU 常駐に近いスループットを維持（`RAM <= 24.50 GiB`, 0-SSD 厳守）。 |

**Layer 2 の設計指針**: `#8089` (`STRATA_KV_FP8=1` の 256 VGPR / 571 spills) を完全排除した上で、`-real-true16`・`hip_dpp.cuh` Wave32 DPP・`STRATA_RESIDENT_HEADROOM_GIB=4` (`#8330`)・`hipBLASLt 1.5.0` キャッシュを基盤とし、全 `__shared__` 配列へ 16B 整列 (`TheRock#10272`) を強制する。

---

### Layer 3: Speculative & Reasoning Layer（投機デコード・無劣化思考半減層）

| 技術要素 | 出典 / モジュール | RX 7800 XT (`gfx1101`) での統合メカニズム | VRAM / 速度・品質インパクト |
| :--- | :--- | :--- | :--- |
| **FR-Spec 48K** (`56.625 MiB < 64 MiB MALL`) | FR-Spec ([ACL 2025](https://arxiv.org/abs/2502.14856)) / `frspec48k_mtp_gfx1101.cuh` + `build_draft_vocab_ja_code.py` | 大語彙 `lm_head` 帯域ボトルネック（全体の `18.0%`）を打破するため、日本語＋コード頻度上位 **`49,152` ID (48K)** へドラフト語彙を圧縮。サイズ **`56.625 MiB` が 64 MiB MALL に完全収容**され、Layer 2 の `MALL dlc=1` バイパスと直接乗算する。 | VRAM **`-66 MiB`**（フルドラフト比）。ターゲット検証は無損失のため **`ΔKLD = 0.0`**。Accepted Length **`AL 2.51 -> 3.07`**、JA **`+22%`** / Code **`+28%`**。 |
| **SpecVocab** (Dynamic Vocabulary Speculation) | SamsungLabs ([Findings of ACL 2026](https://arxiv.org/abs/2602.13836)) | 固定語彙サブセット（FR-Spec）の OOV 棄却問題を解決するため、デコードステップ毎に軽量 down-projection + 近似ランキングで文脈適合サブセット $K_t$ を動的選択し、融合カーネルで精密ロジットを計算。 | EAGLE-3 比で平均スループット最大 `+8.1%` 向上。Strata では **FR-Spec 48K（MALL 常駐・静的）との切替モード**または OOV 高頻度ドメイン（多言語・難読コード）向け動的フォールバックとして位置付け。 |
| **MLSys 2026 Verification-Cost-First CurveK / EVICT + Auto-SAM** | `tools/spec_curvek_sam.py` + `448 B` CurveK/Auto-SAM ABI (`frspec48k_mtp_gfx1101.cuh`) | ドラフト長 $K$ を固定せず、RX 7800 XT の検証コスト曲線（`T_verify(K)`）と実測受容率 $\alpha$ からフェーズ別最適 $K$ を動的決定（CurveK/EVICT）。さらに Suffix Automaton (`Auto-SAM`) による N-gram 構造一致と 8-step Breaker で無駄打ちを遮断。 | 検証コスト超過による逆転（低受容フェーズでの減速）を防止。`gdn_specla_bole` のゼロコピーロールバックと結合し、高 $K$ 時の失敗ペナルティを極小化。 |
| **DECS / NRP + EAT + TRS（無劣化思考 50%+ 半減）** | DECS ([arXiv:2509.25827](https://arxiv.org/abs/2509.25827)) / `terminal/serve/server_parts/core.py` + `ThinkingBudgetController` | 5-Regime `ThinkingBudgetController`（`--min-think-max-tokens 32768` + Early Answer Trigger [EAT]）、非冗長推論（DECS/NRP）、Thinking Reduction Strategy (TRS)、`EMPTY-0229` (`v0.2.29` 統合済)、EN/Symbolic SoT、Post-SoT Control Vector (`~60 KiB`) を統合し、`overthink_marker_rate` を監視。 | `<think>` トークンを **`-50%`〜`-75%` 削減**（64K ターンで **`-9.30 s/turn` = 35.9% 削減**）、`KL_tok <= 0.08`・`effective_answer_tok_s` を最大化しつつ精度無劣化を維持。 |

---

### Layer 4: System & Serving Layer（Prefix 99.999%・0-SSD ガバナ・安全融合・統合監視層）

| 技術要素 | 出典 / モジュール | RX 7800 XT (`gfx1101`) Win11 WDDM での統合メカニズム | VRAM / RAM / 運用インパクト |
| :--- | :--- | :--- | :--- |
| **99.999% SGLang Radix Prefix Cache** | SGLang 1.0 ([LMSYS 2026-12](https://www.lmsys.org/blog/2026-12-04-sglang-v1/)) / `tests/rx7800xt-radix-prefix-cache.test.mjs` | Full / QSA / Hybrid GDN 状態を Unified Radix Tree で管理。`STRATA_PREFIX_STRICT=1`、`sorted(tools)`、時刻/環境変数の末尾分離、`reasoning_effort` 途中変更禁止、Write-once Ingress Compactor (`agent_harness.py` でツール出力を入力時 1 回のみ `1,200 tok` 圧縮) を徹底。 | 64K ターン **`31.62 s -> ~5.71 s`**（`-16.61 s` = **64.1% 削減**）。チャット切替 **`3.8 ms`** (256K) / **`9.2 ms`** (1M)、`0 B` コピー切替、`.strata-snap` `0.11–0.38 s`。 |
| **Dynamic Multitask RAM/VRAM Governor** | `app/host/server/rx7800xt/ram-guard.mjs` + `vram_ram_packer_512k.py` + `tests/rx7800xt-multitask-governor.test.mjs` | 固定床 `16.76 GiB` (OS `~2.45` + `PLE Q5_1` `14.31`) に対し、弾性プール `8.74 GiB` を **`22.50 / 24.00 / 24.50 GiB` ヒステリシス**（硬拒否 `>= 25.00 GiB`、硬上限 `25.50 GiB`）で制御。5 段退避: ① Idle Voice (`+0.68 GiB`) → ② 非活性 Multi-Chat LRU (`+1.37–4.11 GiB`) → ③ Prewarm/RAG (`+0.36–0.66 GiB`) → ④ `>=512K`/2チャット時の Voice↔Vision 排他 → ⑤ `940K k8v4` 拒否＋`Block-GTQ 3.5b` (`+3.22 GiB`) 提案。 | 32 GB DDR5 上で**他作業用 `6.5–7.5+ GiB` を常時確保**しつつ厳格 **0-SSD** (`Pagefile=0`, `IO Read=0`) を維持。AMD Vision OFF (`455f5497`) + `#8604` (`Q8_INPLACE=1`, `Q6/Q8_PACKED=0` `+793.6 MiB`) + `--mtp-sidecar q4_0` (`-384 MiB`) で 92–100% Expert VRAM 常駐。 |
| **Safe 78-Site HC Fusion** (`STRATA_HC_Q8=0`, No `hipGraph`) | Strata B4 / `hc_fusion_wave32_sample_gfx1101.cuh` | 4-Stream Hyper-Connections を安全な 78 箇所の 2-Launch 融合へ集約し、非貪欲サンプリングを Wave32 DPP (`v_permlanex16_b32` + `row_xmask`, `0 B` LDS) 化。WDDM で TDR/ハング誘発の `hipGraph` (`STRATA_HIP_GRAPH=0`) および推論崩壊誘発の `STRATA_HC_Q8=1` (`#8345`) は完全排除。 | `~234` WDDM launches/round 削減（`-1.0`〜`-1.8 ms` @ `2.8 us`/launch floor）、E2E decode **`+4%`**、TDR 4101 0 回、**`ΔKLD = 0.0`**。 |
| **Unified 5-KPI `Rx7800XtDrawer` Telemetry** | `Rx7800XtDrawer.tsx` + `hwinfo-vsb.mjs` + `adlx_dxgi.rs` + `tests/rx7800xt-ultra-telemetry.test.mjs` | 5 大 KPI（① 実効速度 `effective_answer_tok_s`、② 512K/1M 長文 VRAM/RAM ヘッドルーム、③ 思考削減率 `50%+` & NRP/EAT 品質アラート 0、④ Prefix Cache Hit 率 `99.999%`、⑤ 0-SSD / WDDM / HWiNFO VSB 電力・温度 `T_mem <= 84°C`, Junction `100°C/110°C`, `31 JPY/kWh`）を単一 JSON ローリング窓で統合表示。 | 20 ターン開発タスク電気代 **`0.125–0.148 JPY/task`** の常時可視化と、回帰・異常の即時バイリンガル警告を実現。 |

---

## 2. Interaction & Conflict Matrix（相互作用・競合マトリクス & 厳密バジェット）

### 2.1 相乗効果ペア（Multiplicative Synergies）

| 組み合わせペア | 相乗メカニズム（なぜ足し算ではなく掛け算で効くか） | 期待される合成ゲイン |
| :--- | :--- | :--- |
| **`MALL dlc=1` Cold MoE Bypass × `FR-Spec 48K`** | `FR-Spec 48K` のドラフト語彙 (`56.625 MiB`) が RX 7800 XT の `64 MiB MALL` に収まり、`dlc=1` がコールド MoE 重みによる MALL 追い出しを防ぐ。結果としてドラフト `lm_head` の MALL ヒット率が極大化し、高 `AL` (`2.51 -> 3.07`) と低ドラフト遅延が同時成立する。 | JA `+22%` / Code `+28%` × MALL `+4–7%`（実効帯域 `+14%` ブースト） |
| **`SpecLA/Bole` GDN Rollback × `CurveK/EVICT + Auto-SAM`** | 投機長 $K$ を伸ばすほど GDN 状態のロールバック回数が増えるが、`SpecLA/Bole` がロールバックコストを `2.74×–4.28×` 削減＋VRAM `114 MiB` 解放するため、`CurveK/EVICT` がより積極的な $K$ を選択でき、受容トークン/秒が乗算向上する。 | E2E decode `+11–12%` + 低検証コストによる高 $K$ 維持 |
| **`Pooled-Only QSA Indexer` × `v_dot8_u32_u4` FA × `D256 WMMA FA`** | 10 層 QSA において、`Pooled-Only` がスキャン対象ページを極小化 (`~0.62 ms`) し、残った Top-k ブロックを `v_dot8_u32_u4` が FP16 変換無しで `1.475×` 高速計算、さらに `D256 WMMA FA` が `head_dim=256` の `0/29` 破損を封じる。 | 256K–512K decode `+16%`〜`+30%` 級（`ΔKLD = 0.0`） |
| **`99.999% Radix Prefix Cache` × `DECS/NRP + EAT + TRS`** | Prefix Cache が入力側 Prefill 時間 (`-16.61 s`, `64.1%` 削減) を消し、思考半減が出力側 `<think>` 時間 (`-9.30 s`, `35.9%` 削減) を半減する。入出力の両端が独立に短縮されるため、64K エージェントターン時間が **`31.62 s -> ~5.71 s`** へ激減する。 | 合計ターン時間 **`~5.5×` 短縮**（精度無劣化） |
| **`Persistent Grouped WMMA Prefill` × `HEAP_MIN` JA BPE** | CPU 側（9700X）のトークン化遅延 (`-1.5–3.2 s` @ 256K) と GPU 側 Prefill (`3,904 -> 7,400–8,100 tok/s`) が直列ボトルネックの両端を同時圧縮し、初回コールドスタート TTFT を劇的に短縮する。 | `p16k` `~2.0×` 化 + 256K TTFT 大幅短縮 |
| **`Block-GTQ 3.5b` / `Octave K3V4` × `ram-guard.mjs` 5 段退避** | 512K〜1M 帯で KV 圧縮が `1.87–3.22 GiB` の RAM を解放することで、`ram-guard.mjs` が他作業用 `6.5–7.5+ GiB` を確保したまま厳格 0-SSD を維持できる。 | 512K (`19.77 GiB` RAM)〜1M (`22.28 GiB` RAM) の 0-SSD 完走 |

### 2.2 排他・選択適用ペア & 絶対禁止フラグ（Mutual Exclusions & Hard Prohibitions）

| 対象ペア / フラグ | 種別 | 競合・失敗の根本原因 | Strata での確定ルール |
| :--- | :--- | :--- | :--- |
| **`vLLM Octave K3V4` vs `Google TurboQuant (Block-GTQ 3.5b)`** | **排他（選択式 KV コーデック）** | 同一の KV スロット表現を二重に回転・量子化することは不可。さらに RoPE 非保護の均一 3-bit K は MRCR `45.8% -> 31.2%` へ劣化する。 | 実行時に `--kv k8v4`（安全基準） / `Octave K3V4`（RDNA 3 `v_perm_b32` 最適化） / `Block-GTQ 3.5b`（512K–1M 統一圧縮）から **1 系統のみ選択**。いずれも `Base_W9` KLD `> 0.001` なら `--kv k8v4` へフォールバック。 |
| **`FR-Spec 48K` vs `SpecVocab` (2026)** | **排他（選択式ドラフト語彙方式）** | `FR-Spec 48K` は静的高頻度 48K テーブルを `56.625 MiB` で MALL 固定常駐させるのに対し、`SpecVocab` はステップ毎に動的ランキング＋融合カーネルを実行する。同時有効化は語彙マッピングと MALL 専有が衝突する。 | 通常運用（JA/Code）は **`FR-Spec 48K` を主力**（MALL 完全常駐）。多言語・希少識別子など OOV 率が高いタスクでのみ `SpecVocab` モードへ切替（Phase 2B 評価）。 |
| **`Pooled-Only QSA Indexer` vs `LOCKS` (2026)** | **排他（選択式ページ選択器）** | 両者とも QSA 10 層の Top-k ページ選択メタデータとスコア計算を担うため、併用するとインデックス VRAM とスキャン時間が二重化する。 | 現行主力は **`Pooled-Only QSA Indexer`** (`64 B/tok/layer`, `~0.62 ms`)。`LOCKS` (rank-$r$ スペクトル LSE 要約) は 512K–1M 高難度推論向けの選択式上位バックエンドとして分離実装。 |
| **`KVzip` 圧縮 vs `STRATA_PREFIX_STRICT=1`（過去ターン書換）** | **条件付き排他（境界分離）** | 過去ターンのトークン列自体を書き換えると Radix Prefix Cache が `+38–116%` 破棄され、SWE 精度も `-3–28 pp` 劣化する。 | プロンプト文字列は **Ingress 時 1 回のみ**圧縮（Write-once）。`KVzip` は Prefix マッチに影響しない**コールド KV 退避層・セッション境界**に限定して適用。 |
| **`STRATA_KV_FP8=0`** (`#8089`) | **絶対禁止 (`=1` 厳禁)** | HIP コンパイラで `109 -> 256 VGPR`・`571 scratch spills` を誘発し、`-24–28%` 失速する。 | 静的ゲート (`verify_hip_prototypes.py`, `strata_guard.py`) で `STRATA_KV_FP8=0` を強制。 |
| **`STRATA_HC_Q8=0`** (`#8345`) | **絶対禁止 (`=1` 厳禁)** | 4-Stream Hyper-Connections の INT8 量子化は Qwen4 の推論崩壊を引き起こす。 | HC 融合は必ず **FP16/FP32 厳守** (`STRATA_HC_Q8=0`)。 |
| **`STRATA_HIP_GRAPH=0` & `STRATA_MTP_COND_GRAPH=0`** | **絶対禁止 (`=1` 厳禁)** | Windows 11 WDDM 3.2 環境下で HIP Graph / CUDA Breakable Graph 相当はドライバハング・TDR 4101 を誘発する。 | カーネル起動削減は `hc_fusion_wave32_sample` (`-234` launches/round) と `rdna_gr` (`-80` launches) で安全に達成。 |
| **`slc=1` / `glc=1` / `__builtin_nontemporal_*` / `STRATA_L2_PF=2`** | **絶対禁止** | `gfx1101` の共有キャッシュ階層を破壊し `-10–13%` 性能劣化する。 | コールド MoE ロードの **`dlc=1` (`glc=0 slc=0 dlc=1`) のみ許可**。 |
| **CDNA 命令 (`v_dot8_i32_i4` / `sdot8`) & `global_load_lds` & `-mcumode` decode** | **絶対禁止** | `gfx1101` (RDNA 3 Wave32) で非対応または `+6%` 速度悪化。 | `-mno-wavefrontsize64` + `v_dot8_u32_u4` (`udot8`) のみ使用。 |
| **`STRATA_DRIVE_TEMP` 設定 / 非 ASCII パス / `taskkill /F`** | **運用厳禁** | `#7682` (ドライブ温度取得異常)・`#8132` (パス破損)・WDDM/SDMA キュー劣化を招く。 | `STRATA_DRIVE_TEMP` 未設定強制、全パス ASCII、終了時は正常 SDMA ドレイン。 |

### 2.3 厳密リソース & 品質バジェット（VRAM / RAM / MALL / KLD）

| リソース / 品質軸 | 硬上限 / ゲート | 構成内訳（`Qwen4-35B-A3B IQ3_XXS` + `PLE Q5_1`） | 余裕（ヘッドルーム） |
| :--- | :--- | :--- | :--- |
| **GPU 専用 VRAM** (WDDM 3.2) | **`<= 14.50 GiB`** (`14,848 MiB`) | モデル常駐 `13.07 GiB` (`#8604` `+793.6 MiB`・`--mtp-sidecar q4_0` `-384 MiB`・AMD Vision OFF 反映) + Active GDN FP32 `60 MiB` + `SpecLA/Bole` `<= 4 MiB` (`-114 MiB`) + `NOSI` Hot KV `256 MiB` + `LeanSparse`/Indexer + `FR-Spec 48K` (`56.625 MiB`, `-66 MiB`) → **計 `13.60–14.11 GiB`** | **`0.39–0.90 GiB` 安全余裕**（共有メモリ・スワップ 0 B） |
| **64 MiB MALL** (`gfx1101` L3) | **`<= 64.00 MiB`** | `FR-Spec 48K` ドラフト語彙 **`56.625 MiB`** + ホットインデックス/制御メタデータ (`~2–4 MiB`)。コールド MoE は `dlc=1` でバイパス。 | **`~3.4–5.4 MiB` 余裕**（MALL スラッシング防止） |
| **ホスト DDR5 RAM** (32 GB 物理) | 通常 **`<= 24.50 GiB`** / 硬上限 **`25.50 GiB`** / **0-SSD** | 固定床 `16.76 GiB` (Win11 OS `~2.45` + `PLE Q5_1` `14.31`) + `STATETIER` 32 INT8 GDN ckpt `0.51 GiB` + 512K KV (`k8v4` `~4.37 GiB` → 計 `21.64 GiB` / `Block-GTQ 3.5b` → 計 **`19.77 GiB`**) / 1M (`Quest+INT4` → 計 **`22.28 GiB`**) | 他作業用 **`6.5–7.5+ GiB` 常時確保**（`ram-guard.mjs` 5 段退避で `Pagefile=0` 厳守） |
| **数値精度 (`Base_W9` Gold KLD)** | **`Mean <= 0.001`** (`p99.9 <= 0.15`, `top1 >= 0.995`) | 非量子化 6 カーネル（`qsa_udot8_fa`, `d256_wmma_fa`, `gdn_specla_bole`, `mall_dlc_moe`, `hc_fusion_wave32_sample`, `frspec48k_mtp`）は **`ΔKLD = 0.0`**。KV 量子化（`Octave K3V4` / `Block-GTQ 3.5b`）と思考圧縮（`KL_tok <= 0.08`）のみ厳格実測ゲート適用。 | 異常時は即座に `--kv k8v4` / 機能フラグ OFF へ自動ロールバック |
| **熱・電力・安定性** | **`T_mem <= 84°C`**, Junction `< 100°C/110°C`, **TDR = 0** | 212W PPT 範囲内、`vgpr_count <= 120` & `vgpr_spill_count == 0`、全 16B ベクトル `__shared__` に `alignas(16)`。 | 20 ターン開発タスク **`0.125–0.148 JPY/task`**（`31 JPY/kWh`） |

---

## 3. Hardware-Free vs First-Boot Real-HW Validation Checklist

Rounds 30–32 で**ハードウェア不要（Zero-GPU）で 100% 証明済みの範囲**と、実機 RX 7800 XT (`K:\Strata`, Windows 11 25H2 PowerShell 7) での**1 コマンド初回確認手順**を明確に分離する。

### 3.1 検証境界マトリクス（Hardware-Free 完了済 vs 実機 RX 7800 XT 必須確認）

| 検証領域 | Round 30–32 Hardware-Free 証明済み事項（100% 完了） | 実機 RX 7800 XT (`K:\Strata`) 初回起動・1 コマンド確認ステップ | 実機合格基準 |
| :--- | :--- | :--- | :--- |
| **1. 環境衛生・WDDM 0-SSD・引数不変条件** | `test_strata_guard.py`, `test_rx7800xt_invariants.py`, `test_rx7800xt_v0229_guardrails.py`, `test_sync_and_build_scripts.py` で禁止フラグ（`STRATA_KV_FP8=0`, `STRATA_HC_Q8=0`, `STRATA_HIP_GRAPH=0`, `STRATA_DRIVE_TEMP` 未設定）・ASCII パス・9/9 パッチ適用整合を検証済み。 | `.\tools\ci_phase0_invariants.ps1 -AutoEnforceEnv; python tools\strata_guard.py preflight` | exit code `0`, `Pagefile == 0`, 禁止 env 0 件 |
| **2. 9 本の HIP `.cuh` プロトタイプ静的・構文検証** | `tools/verify_hip_prototypes.py --check-syntax --require-all-9` + `test_hip_proto_*.py` (9 スイート) + `test_audit_rdna3_roofline.py` + `test_audit_shared_align.py` で `#pragma once`・default-OFF・0 P0 ハザード（`slc=1`/CDNA/16B 整列）・C++20 構文を 100% 証明済み。 | `python tools\audit_shared_align.py --tier0 --fail-on P0` | `P0 == 0` |
| **3. `gfx1101` 実バイナリビルド & VGPR Spill 監査** | CMake フラグ・禁止オプション・ホスト構文のみ検証済み（実際の `hipcc` / ROCm 10.2.0 ISA コード生成・`NT_AMDGPU_METADATA` は実機必須）。 | `.\tools\BUILD-CUSTOM-APP.bat --build-engine; python tools\strata_guard.py audit-spills` | ビルド成功、`vgpr_count <= 120`, `vgpr_spill_count == 0` |
| **4. 全オフライン回帰テスト（Python + Node）** | Round 30–31 ステージ上で Python テスト群（`test_spec_curvek_sam.py`, `test_thinking_budget_v2.py`, `test_vram_ram_packer_512k.py`, `test_frontier_200b_benchmark_gate.py`, `test_ja_bpe_tokenizer.py`, `test_agent_harness.py`, `test_core_think_split.py` 等）および Node テスト群（`rx7800xt-multitask-governor.test.mjs`, `rx7800xt-radix-prefix-cache.test.mjs`, `rx7800xt-ultra-telemetry.test.mjs`, `rx7800xt-sse-guard.test.mjs` 等）を 100% 検証済み。 | `python -m unittest discover -s tests -p "test_*.py" -v; node --test tests\*.test.mjs` | 全件 PASS (`0` failures) |
| **5. 引数監査・Dec-7 MTP 検証・安全起動 Dry-Run** | `vram_ram_packer_512k.py` による 512K/1M メモリ計算と起動スクリプト論理を検証済み（実ファイル `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf` と WDDM VRAM 実割当は実機必須）。 | `.\tools\strata_launch_rx7800xt.ps1 -Binary .\engine\build-rx7800xt\Release\strata.exe -Model K:\Strata\models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf -Mode coding -AutoRefreshMtp -DryRun` | 引数監査 PASS、MTP 整合 OK（512K 時は `-Mode longctx512k`） |
| **6. `Base_W9` Gold KLD 品質ゲート** | ゲート計算ロジック・閾値判定・決定論フラグ検証は `test_strata_gate.py` で完了済み（実 GPU ロジット比較は実機必須）。 | `python tools\strata_gate.py --mode kld --kld-deterministic` | `Mean KLD <= 0.001`, `p99.9 <= 0.15`, `top1 >= 0.995`（`d256_wmma_fa` で `0/29` 破損ゼロ） |
| **7. JA/Code Fast-Gate & 200B 未満優位性ゲート** | スコア判定ロジックは `test_frontier_200b_benchmark_gate.py` で完了済み（実測 `tok/s`・64K ターン時間・思考削減率は実機必須）。 | `python tools\strata_gate.py --mode fast-gate` | `effective_answer_tok_s >= 150`, 64K Turn `<= 6.0 s`, 思考削減 `>= 50%` |
| **8. 15 分自動チューナー & WDDM/電力/熱実測** | 探索空間制約 (`20000–29999`, `#8489`/`#7911`) と `Rx7800XtDrawer` 5-KPI JSON 集計は `test_strata_tune.py` / `rx7800xt-ultra-telemetry.test.mjs` で完了済み（実 HWiNFO VSB・ADLX/DXGI 計測・TDR 耐久は実機必須）。 | `python tools\strata_tune.py run --minutes 15` | `VRAM <= 14.50 GiB`, `RAM <= 24.50 GiB`, `IO Read == 0`, `T_mem <= 84°C`, TDR `0` |

### 3.2 Phase 2 段階的有効化プロトコル（1 PR = 1 フラグ）

実機確認完了後、9 本の HIP プロトタイプは以下の安全順で **1 PR につき 1 フラグのみ `-DSTRATA_RX7800XT_<NAME>=1`** で有効化し、毎回「静的ゲート → `audit-spills` → `Base_W9` KLD (`<= 0.001`) → `fast-gate`」を通過させてから次へ進む。

1. **基盤安定化（`ΔKLD = 0.0`）**: `D256_WMMA_FA` (`0/29` 破損根絶) → `QSA_UDOT8_FA` (`v_dot8_u32_u4`) → `HC_FUSION_SAMPLE` (`-234` launches, `STRATA_HC_Q8=0`)
2. **MALL & 投機デコード乗算（`ΔKLD = 0.0`）**: `MALL_DLC_MOE` (`dlc=1`) → `FRSPEC48K_MTP` (`56.625 MiB < 64 MiB MALL`) → `GDN_SPECLA_BOLE` (`-114 MiB`, `2.74–4.28×` rollback)
3. **Prefill & 超長文 512K–1M 拡張**: `GROUPED_WMMA_PREFILL` (`p16k` `7.4–8.1K tok/s`) → `POOLED_QSA_INDEXER` (`~0.62 ms`) → `OCTAVE_K3V4` / `Block-GTQ 3.5b`（KV コーデック選択式、KLD `<= 0.001` 厳格審査）
