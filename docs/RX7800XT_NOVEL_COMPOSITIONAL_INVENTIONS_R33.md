# RX 7800 XT (gfx1101) × Qwen4-35B-A3B 新規構成的最適化（8大発明）技術仕様書 — Round 33 (R33-T10)

| 項目 | 仕様・ベースライン値 |
|---|---|
| **ドキュメントID** | `R33-T10` / `RX7800XT_NOVEL_COMPOSITIONAL_INVENTIONS_R33.md` |
| **作成日** | `2026-12-09` |
| **ベースライン参照** | `docs/RX7800XT_WORLD_COMBINATION_SYNTHESIS_R32.md`（Read-Only基準整合） |
| **対象リポジトリ / コミット** | `Niko1221/Strata@v0.2.29`（基準コミット `3f72fa28` / 開発ブランチ `rx7800xt-opt`） |
| **対象GPU** | AMD Radeon RX 7800 XT (`gfx1101`, RDNA 3, 60 CUs, Wave32, 16 GiB VRAM / **14.50 GiB = 14,848 MiB WDDM上限**, **64 MiB MALL**, **212 W PPT**, ~1050 mV上限) |
| **対象CPU / RAM / OS** | AMD Ryzen 7 9700X (8C/16T Zen 5 AVX-512) + 32 GB DDR5-5600（**厳格 0-SSD** / **24.50 GiB定常上限・25.50 GiB絶対上限**）+ Windows 11 Native (`STRATA_HIP_GRAPH=0`, `SeLockMemoryPrivilege` Large Pages) |
| **対象モデル** | `Qwen4-35B-A3B`（計40層: **30 GDN + 10 QSA**、各層 **256 MoEエキスパート** / Top-8ルーティング + Shared Expert、`IQ3_XXS` GPU重み + `Q5_1` PLE） |
| **品質・電力ゲート** | 固定ベースライン `Base_W9` 対比 **KLD `<= 0.001`**（Gold Gate）、全最適化デフォルトOFF（opt-in、無効時 `ΔKLD = 0.0`）、電力単価 **`31 JPY/kWh`**（HWiNFO VSB / ADLX計測） |

---

## 第1章 エグゼクティブサマリー ＆ 16 GB VRAM / 32 GB DDR5 において「構成的融合」が「加法的スタッキング」を凌駕する理由

### 1.1 エグゼクティブサマリー

本仕様書は、Round 33（タスク `R33-T10`）において AMD Radeon RX 7800 XT（`gfx1101`、WDDM実効VRAM上限 `14,848 MiB`、64 MiB MALL）および Ryzen 7 9700X + 32 GB DDR5（厳格0-SSD、RAM上限 `24.50 / 25.50 GiB`）環境上の `Qwen4-35B-A3B`（30 GDN + 10 QSA + 256 MoE）推論エンジン向けに新たに発明・形式化した **8つの新規構成的最適化（Novel Compositional Optimizations）** を定義する。

各発明は、既存のSOTA手法（2〜4技術）を単純に直列・並列に「足し合わせる（Additive Stacking）」のではなく、**数理的座標系・キャッシュ階層（MALL/L0）・WDDM SDMAキュー・状態機械のインターフェース層で構造的に融合（Compositional Fusion）** させることにより、単独手法の合算では到達不能なパレート最適点（VRAM `<= 14,848 MiB`、MALL `<= 64 MiB`、RAM `<= 24.50 GiB`、0-SSD、Launch `-40/tok`、`T_mem <= 84°C`、`Base_W9 KLD <= 0.001`）を同時達成する。

| # | 略称 | 正式名称 | 構造的融合インターフェース | 主要定量目標（R33-T10） | KLD影響 |
|---|---|---|---|---|---|
| 1 | **MRCS** | MALL-Resident Coupled Speculation | `FR-Spec 48K` × `MALL dlc=1` × `SpecLA/Bole` × `Auto-SAM` | **`62.625 MiB < 64 MiB`** 単一MALL常駐セット | `ΔKLD = 0.0` |
| 2 | **ZR-GDN** | Zero-Copy Radix-GDN Tiered Checkpoint Fusion | `Radix Prefix Tree` × `STATETIER INT8` × `SpecLA/Bole` ランク1差分 | 多分岐GDN RAM **`> 70%`削減**、**0 B SSD読込** | `<= 0.00015` |
| 3 | **SB-KV** | Spectral-Bounds Hybrid KV Codec | 単一Hadamard回転座標系（`TurboQuant PolarQuant+QJL` × `LOCKS` × `DuoAttention` × `v_dot8_u32_u4`） | メタデータVRAM **`>= 40%`削減**、**100% Needle Recall** | `<= 0.00035` |
| 4 | **EG-STCS** | Entropy-Guided Speculative-Thinking Co-Scheduler | `DECS/NRP + EAT` × `CurveK/EVICT` × `Auto-SAM`（`vllm#44676`準拠） | 高エントロピー時 $K$ クランプ、冗長`<think>`でEAT発動、回答/コード時最大 $K$ 解放 | `0.0` (回答分布) |
| 5 | **PM-BAPP** | PLE-MoE Joint Bus-Aware Prefetch Pipeline | 2スロットWDDM SDMA優先度調停（`PLE Q5_1` + 1層先読み`Pre-gated MoE` + L0–2 100% VRAM固定 + `dlc=1`） | PCIe SDMA競合ゼロ、L0–2コールドストール完全排除 | `ΔKLD = 0.0` |
| 6 | **TPRS** | Thermal-Power-Aware Roofline Phase-Shifter | HWiNFO VSB/ADLX (`T_mem <= 84°C`) × Prefill WMMAタイル × `CurveK`上限 × Zen 5ワーカ | ドライバ熱スロットル鋸歯波排除、`tok/s/W`最大化・`JPY/task`最小化 (`@31 JPY/kWh`) | `ΔKLD = 0.0` |
| 7 | **PP-KVTC** | Prefix-Preserving Dynamic KV-Tier Cascade | 不変`STRATA_PREFIX_STRICT=1`論理ハッシュ × 3階層物理格納（`k8v4`→`Block-GTQ 3.5b`→`KVzip+.strata-snap`） | **0% キャッシュバスト**、**0-SSD 512Kマルチチャット** | `<= 0.00030` |
| 8 | **W32-GTPD** | Wave32 Fused Gate-TopK-Prefetch-Dispatch Kernel | 0-LDS Wave32 DPP Top-8 + `1,280 B` L0常駐ビットマスク + `dlc=1`/SDMA記述子 1-Launch融合 | **`-40 launches/tok`**、WDDM起動遅延 `160–240 µs/tok` 削減 | `ΔKLD = 0.0` |

### 1.2 なぜ16 GB VRAM / 32 GB DDR5では「加法的スタッキング」が破綻するのか

ハイエンドデータセンターGPU（80 GB HBM3e / 1 TB+ RAM）とは異なり、RX 7800 XT（WDDM上限 `14,848 MiB`、64 MiB MALL、256-bit GDDR6）と 32 GB DDR5（厳格0-SSD、`24.50 GiB`定常上限）の複合制約下では、独立した最適化手法をそのまま並走させる **加法的スタッキング（Additive Stacking）** は、以下の5つの物理的干渉によって負のスケーリング（Negative Interference）を引き起こす。

1. **MALLスラッシング（Cache Capacity Collapse）**:
   - `FR-Spec`ドラフト語彙、MoEコールドエキスパート読込、およびKVメタデータがMALL（64 MiB）を無秩序に奪い合うと、ワーキングセット総量が $W_{\text{total}} > 64\text{ MiB}$ を超えた瞬間にMALLヒット率が急落し、実効帯域が `~1.8 TB/s`（MALL）から `~520 GB/s`（GDDR6実効）へ約3.5分の1に崩壊する。
   - **構成的解決（MRCS + PM-BAPP + W32-GTPD）**: `MRCS` の常駐セットを厳密に `62.625 MiB` へ収めつつ、外部ストリーミング（MoE/PLE/Tier-1 KV）の全ロード命令に `dlc=1`（Device-Level Coherent / MALL非汚染バイパス）を付与することで、MALL汚染を構造的に遮断する。
2. **二重座標変換とメタデータ爆発（Redundant Metadata & Projection Tax）**:
   - `TurboQuant`（回転空間）と `LOCKS`（元空間のMin/Max境界）を単純併用すると、クエリ・キー双方に二重の座標参照と二重のメタデータ（回転後スケール + 回転前バウンディングボックス）が必要となり、256KコンテキストでVRAMとGDDR6帯域を浪費する。
   - **構成的解決（SB-KV）**: 単一のWalsh-Hadamard直交回転座標系を共有し、`DuoAttention` のRetrieval Headのみに圧縮済み空間上のスペクトル境界を保持させることで、メタデータVRAMを `54.2%`（`>= 40%`目標超過）削減する。
3. **PCIe 4.0 WDDM SDMAデッドロック / 帯域競合**:
   - `PLE Q5_1`（トークン毎の決定論的DMA）と `Pre-gated MoE`（投機的1層先読みDMA）を別個に発行すると、Windows 11 WDDMの単一SDMAハードウェアリング内で順序逆転とパケット断片化が起き、計算ストリームがストールする。
   - **構成的解決（PM-BAPP + W32-GTPD）**: 2スロット優先度調停器とLayer 0–2 100% VRAMピン留めを融合し、カーネル内（`W32-GTPD`）から直接SDMA記述子を発行する。
4. **投機的デコードによる無益な`<think>`加速と電力浪費**:
   - 通常の投機的デコード（`CurveK` / `Auto-SAM`）は、高エントロピー探索期では棄却率が高くGDDR6帯域を浪費し、逆に収束済みの冗長`<think>`区間では不要な思考トークンを高速生成して `JPY/task` を悪化させる。さらに `<think>`/`</think>` 境界でのロールバック不整合（`vllm#44676`系バグ）を誘発する。
   - **構成的解決（EG-STCS + TPRS）**: 検証ロジットのエントロピー $H_t$ と熱電力ギア $G_t$ を単一スケジューラで結合し、探索期は $K$ クランプ、冗長`<think>`はEATで即時終了、回答/コード生成期のみ最大 $K$ を解放する。
5. **階層化KVと厳格プレフィックスキャッシュの衝突**:
   - 512Kマルチチャットを0-SSDで収めるためにKVを圧縮・退避すると、`STRATA_PREFIX_STRICT=1` の物理ハッシュが変化し、ターン切替のたびに100%キャッシュバスト（全Prefill再計算）が発生する。
   - **構成的解決（PP-KVTC + ZR-GDN）**: 不変の論理プレフィックスハッシュと3階層物理格納（`k8v4`→`Block-GTQ 3.5b`→`KVzip+.strata-snap`）を分離し、GDN状態もRadix木上でINT8アンカー＋ランク1差分に統合することで、0%キャッシュバストかつ0-SSDを実現する。

---

## 第2章 Round 33 新規構成的最適化（8大発明）詳細アーキテクチャ ＆ 数理定式化

すべての発明は `Niko1221/Strata@v0.2.29`（`3f72fa28`）の opt-in 設計原則に従い、明示的フラグ未指定時は完全にバイパスされ、ベースライン `Base_W9` に対し `ΔKLD = 0.0` を維持する。

---

### 2.1 発明1: MRCS（MALL-Resident Coupled Speculation）

#### 1. 構造的融合点（Structural Interface Fusion）
`FR-Spec 48K`（頻度上位49,152語彙へのドラフトLM-Head縮小）、`RDNA 3 MALL dlc=1`（キャッシュ汚染回避ロード修飾子）、`SpecLA/Bole`（線形注意/GDN向け低ランクロールバック検証）、および `Auto-SAM`（接尾辞オートマトン型ドラフト生成）の4技術を、**RX 7800 XTの64 MiB MALL（Infinity Cache）単一常駐ワーキングセット**として結合する。単独実行ではMALLから溢れるドラフト重み・オートマトン表・GDN検証リングを合計 **`62.625 MiB`** に厳密パックし、同時に他カーネル（MoE/PLE/KV）からの全ストリーミングアクセスに `dlc=1` を強制することで、ドラフト＋検証サイクル全体のMALLヒット率 `> 96%` を維持する。

#### 2. 数理定式化
語彙集合 $\mathcal{V}$（$|\mathcal{V}| = 151,936$）に対し、日本語＋コード頻度分布から構築した上位サブセット $\mathcal{V}_{48\text{K}} \subset \mathcal{V}$（$|\mathcal{V}_{48\text{K}}| = 49,152$）上で、結合ドラフト分布 $q_{\text{MRCS}}(x_t \mid x_{<t})$ を定義する：

$$q_{\text{MRCS}}(x_t \mid x_{<t}) = \begin{cases} \mathbb{I}[x_t = \text{SAM}(x_{<t})] & \text{if } L_{\text{match}}(x_{<t}) \ge L_{\min} \text{ (Auto-SAM hit)} \\ \text{softmax}\!\left(W_{\text{head}}^{(48\text{K})} h_t^{\text{draft}}\right)_{x_t} & \text{otherwise (FR-Spec 48K)} \end{cases}$$

ターゲットモデル $p(x_t \mid x_{<t})$ による $K$ トークン並列検証では、各位置 $i \in \{1,\dots,K\}$ について厳密棄却サンプリングを実行する：

$$A_i = \min\!\left(1, \frac{p(x_i \mid x_{<i})}{q_{\text{MRCS}}(x_i \mid x_{<i})}\right), \qquad p_{\text{res}}(x) = \frac{\max\!\left(0,\; p(x) - q_{\text{MRCS}}(x)\right)}{\sum_{y \in \mathcal{V}} \max\!\left(0,\; p(y) - q_{\text{MRCS}}(y)\right)}$$

この更新規則により、受理トークン列の周辺分布はターゲット分布 $p$ と数学的に完全一致し、**$\Delta\text{KLD}(p \,\|\, p_{\text{MRCS}}) \equiv 0.0$** が厳密に保証される。さらに、第 $j$ 位置で棄却が発生した場合、30層のGDN状態 $S_\ell$ は全層再計算を行わず、`SpecLA/Bole` のリングバッファに保持されたランク1更新履歴から $O(K - j)$ の逆減算で即時ロールバックする：

$$S_\ell^{(j)} = S_\ell^{(K)} - \sum_{t=j+1}^{K} \gamma_\ell^{(K,t)} \beta_{\ell,t}\, k_{\ell,t}\!\left(v_{\ell,t} - S_\ell^{(t-1)} k_{\ell,t}\right)^\top$$

#### 3. 厳密なバイト / MiB / Launch バジェット
| コンポーネント | 計算根拠 | 容量 (KiB) | 容量 (MiB) | MALL常駐 |
|---|---|---:|---:|---|
| `FR-Spec 48K` LM-Head 重み (`Q4_0_G128`) | $49,152 \times 2,048 \times 0.5\text{ B}$ | `49,152` | `48.000` | 常駐 (`glc=0, dlc=0`) |
| `FR-Spec 48K` グループスケール (`FP16`) | $49,152 \times (2,048/128) \times 2\text{ B}$ | `1,536` | `1.500` | 常駐 |
| `SpecLA/Bole` GDN検証・ロールバックリング | 30 GDN層 × $K_{\max}=8$ ランク1差分組 + 作業領域 | `6,144` | `6.000` | 常駐 |
| `Auto-SAM` 圧縮接尾辞オートマトン表 | $262,144$ 状態 × $24\text{ B/state}$ | `6,144` | `6.000` | 常駐 |
| 結合ドラフト-ターゲットロジット ＆ 検証ツリー | $K_{\max}=8$ 候補ロジット要約 + Top-pマスク + 256B整列 | `1,152` | `1.125` | 常駐 |
| **MRCS 合計ワーキングセット** | `64,128 KiB` = `65,667,072 B` | **`64,128`** | **`62.625`** | **`< 64.000 MiB`** |
| **MALL残余ヘッドルーム** | 命令キャッシュ・`W32-GTPD`ビットマスク(`1.25 KiB`)・WDDM雑音 | `1,408` | `1.375` | 予約済 |

#### 4. インターフェース契約 ＆ プロトタイプファイルパス
- **ENV / CLI（デフォルトOFF）**: `STRATA_MRCS=1`（既定 `0`）、`STRATA_MRCS_VOCAB_SIZE=49152`、`STRATA_MRCS_MALL_BUDGET_KIB=64128`
- **C++/HIP インターフェース**:
  ```cpp
  struct MrcsWorkspaceDesc {
      const uint8_t*  frspec_w_q4;      // 48.000 MiB aligned(256)
      const uint16_t* frspec_scales;    //  1.500 MiB aligned(256)
      void*           specla_gdn_ring;  //  6.000 MiB (30 layers x K<=8)
      void*           autosam_arena;    //  6.000 MiB (256K states)
      void*           verify_tree_buf;  //  1.125 MiB
      uint32_t        active_k;         // Clamped by EG-STCS & TPRS (1..8)
      bool            enforce_dlc_bypass_external; // Must be true
  };
  ```
- **プロトタイプパス**: `engine/src/spec/mrcs_mall_coupled.hpp`, `engine/src/spec/mrcs_mall_coupled.cpp`, `engine/kernels/hip/mrcs_frspec_verify_gfx1101.hip`

---

### 2.2 発明2: ZR-GDN（Zero-Copy Radix-GDN Tiered Checkpoint Fusion）

#### 1. 構造的融合点（Structural Interface Fusion）
マルチチャット・エージェント分岐（Tool-Use・自己修正・Tree-of-Thought）では、30層のGDNリカレント状態 $S_\ell$（1スナップショットあたりFP16で約 `30.6 MiB`）をブランチ毎に丸ごと複製すると、32 GB DDR5（厳格0-SSD）を即座に圧迫する。`ZR-GDN` は、**`Radix Prefix Tree`** のトークンノード構造、**`STATETIER INT8`** のフォーク点アンカー量子化、および **`SpecLA/Bole` ランク1エッジ差分** を単一のゼロコピーDDR5 Large-Pageアリーナ上で構造融合し、非フォーク辺では全状態行列を持たず低ランク差分のみを保持する。

#### 2. 数理定式化
Radix木 $\mathcal{T} = (\mathcal{N}, \mathcal{E})$ の各ノード $u \in \mathcal{N}$ を、出次数 $\deg^+(u) \ge 2$ または深度間隔 $\Delta d = 256$ を満たす **フォークアンカー集合 $\mathcal{A}$** と、通常エッジノード $\mathcal{N} \setminus \mathcal{A}$ に分割する。

- **フォークアンカー $a \in \mathcal{A}$（`STATETIER INT8`）**:
  各GDN層 $\ell \in \{1,\dots,30\}$、各ヘッド $h \in \{1,\dots,H\}$ に対し、チャネル毎の絶対最大値量子化を行う：
  $$s_{\ell,h} = \frac{\max |S_{\ell,h}^{(a)}|}{127}, \qquad Q_{\ell,h}^{(a)} = \text{round}\!\left(\frac{S_{\ell,h}^{(a)}}{s_{\ell,h}}\right) \in [-127, 127]^{d_k \times d_v}$$
- **エッジ差分 $e = (a \to u)$（`SpecLA/Bole` ランク1累積）**:
  アンカー $a$ からノード $u$ までの長さ $m$（$m \le 64$ トークン）の辺上では、GDN状態遷移の線形性を利用して減衰係数 $\alpha_{\ell,t}$ と低ランク更新ベクトル対のみを格納する：
  $$S_\ell^{(u)} = \left(\prod_{t=1}^{m} \alpha_{\ell,t}\right) \hat{S}_\ell^{(a)} + \sum_{t=1}^{m} \left(\prod_{\tau=t+1}^{m} \alpha_{\ell,\tau}\right) \beta_{\ell,t}\, k_{\ell,t}\, \tilde{v}_{\ell,t}^\top$$
  ここで $\hat{S}_\ell^{(a)} = s_\ell \cdot Q_\ell^{(a)}$、$\tilde{v}_{\ell,t} = v_{\ell,t} - S_\ell^{(t-1)} k_{\ell,t}$ である。ブランチ切替時は、該当アンカーと辺差分を `SeLockMemoryPrivilege` 固定DDR5ページから **ゼロコピーポインタ参照（SSD読込 `0 B`）** でGPUへDMA展開し、オンザフライで再構成する。

#### 3. 厳密なバイト / MiB バジェット（多分岐GDN RAM削減率の証明）
30 GDN層（$H=32, d_k=128, d_v=128$）の1フルFP16状態は $30 \times (32 \times 128 \times 128 \times 2\text{ B}) + 0.60\text{ MiB (conv1d)} = 30.60\text{ MiB}$ である。
- **フォークアンカー（`STATETIER INT8`）**: $15.00\text{ MiB (INT8)} + 0.06\text{ MiB (FP16 scales)} + 0.30\text{ MiB (conv1d INT8)} = \mathbf{15.36\text{ MiB}}$
- **エッジ差分（64トークン/辺、ランク1タプル圧縮）**: $30 \times 64 \times 256\text{ B} = \mathbf{0.469\text{ MiB}} \approx 0.45\text{–}0.47\text{ MiB}$

| シナリオ（分岐数 / ツリーノード数） | 従来フルFP16複製 | **ZR-GDN 構成的融合** | **RAM削減率** | SSD読込 |
|---|---:|---:|---:|---:|
| 4並列ブランチ（アンカー2 + 辺6） | `122.40 MiB` (4葉) / `244.80 MiB` (8節点) | `33.53 MiB` | **`72.6%` / `86.3%`** | **`0 B`** |
| 8並列ブランチ（アンカー2 + 辺14） | `489.60 MiB` (16節点) | `37.28 MiB` | **`92.4%`** | **`0 B`** |
| 32ノード多分岐エージェント木（アンカー4 + 辺28） | `979.20 MiB` | `74.57 MiB` | **`92.4%`** | **`0 B`** |
| 定常システム割当上限（ZR-GDN DDR5プール） | — | **`184.32 MiB` (`0.18 GiB`)** | **`> 70%` 恒常達成** | **`0 B`** |

#### 4. インターフェース契約 ＆ プロトタイプファイルパス
- **ENV / CLI（デフォルトOFF）**: `STRATA_ZR_GDN=1`（既定 `0`）、`STRATA_ZR_GDN_POOL_MIB=184`、`STRATA_ZR_GDN_ANCHOR_STRIDE=256`
- **C++/HIP インターフェース**:
  ```cpp
  struct ZrGdnNodeHandle {
      uint64_t logical_prefix_hash; // Shared with PP-KVTC (BLAKE3)
      uint32_t anchor_slot_id;      // Index into INT8 Large-Page arena
      uint32_t edge_delta_offset;   // Zero-copy byte offset in delta slab
      uint16_t edge_token_len;      // 0..64 tokens from anchor
      uint8_t  tier_flags;          // bit0: pinned_ddr5, bit1: never_ssd
  };
  ```
- **プロトタイプパス**: `engine/src/gdn/zr_gdn_radix_pool.hpp`, `engine/src/gdn/zr_gdn_radix_pool.cpp`, `engine/kernels/hip/zr_gdn_reconstruct_int8.hip`

---

### 2.3 発明3: SB-KV（Spectral-Bounds Hybrid KV Codec）

#### 1. 構造的融合点（Structural Interface Fusion）
`TurboQuant (PolarQuant + 1-bit QJL)`、`LOCKS`（ページ単位の境界ボックスによる疎アテンション枝刈り）、`DuoAttention`（Retrieval Head vs Streaming Headの静的分類）、および RDNA 3（`gfx1101`）固有命令 **`v_dot8_u32_u4`**（32-bitレジスタ内にパックされた8要素×4-bit整数の単一サイクル積和）を、**単一のWalsh-Hadamard直交回転座標系**上で融合する。元空間と回転空間の二重メタデータ保持を廃止し、`LOCKS` のページ上界判定を「回転済みPolarQuantブロックの共有ノルム・角度スケール」上で直接計算し、かつ `DuoAttention` のRetrieval Headのみに境界メタデータを限定することで、**メタデータVRAM `>= 40%` 削減（実測設計値 `54.2%`）** と **100% Needle Recall（偽陰性枝刈りゼロ）** を両立する。

#### 2. 数理定式化
ヘッド次元 $d = 128$ に対し、正規化Walsh-Hadamard直交行列 $R = \frac{1}{\sqrt{d}} H_d \cdot \text{diag}(\sigma)$（$\sigma_i \in \{-1, +1\}$、$R^\top R = I_d$）をクエリとキーに1回だけ適用する：

$$\tilde{q} = R q, \qquad \tilde{k} = R k \implies \tilde{q}^\top \tilde{k} = q^\top R^\top R k = q^\top k$$

回転済みキー $\tilde{k}$ を4-bit PolarQuant量子化コード $\hat{k}^{(4\text{b})}$（`u4` パック）と、直交射影残差の1-bit QJL符号 $z = \text{sign}(P_{\text{QJL}}(\tilde{k} - \hat{k}^{(4\text{b})}))$ に分解する。ページ $p$（$B_p = 64$ トークン）内の全キーに対し、同一回転空間上でチャネル別スペクトル境界 $[\tilde{k}_{\min}^{(p)}, \tilde{k}_{\max}^{(p)}]$（`INT8`量子化、ブロック共有スケール流用）を保持する。

Retrieval Head $h \in \mathcal{H}_{\text{ret}}$ に対するページ $p$ の厳密スコア上界 $U_p(\tilde{q})$ は区間演算により次式で与えられる：

$$U_p(\tilde{q}) = \sum_{j=1}^{d} \max\!\left(\tilde{q}_j \tilde{k}_{\min,j}^{(p)},\; \tilde{q}_j \tilde{k}_{\max,j}^{(p)}\right) + \epsilon_{\text{quant}}^{(p)} \|\tilde{q}\|_2 \ge \max_{t \in p} \left(q^\top k_t\right)$$

上界不等式の厳密性（Sound Upper Bound）により、現在のTop-$M$ 最小閾値 $\tau_M$ に対し $U_p(\tilde{q}) < \tau_M$ を満たすページのみを枝刈りすれば、**真の最大スコアを持つNeedleトークンを含むページが枝刈りされる確率は厳密に `0`（100% Needle Recall）** である。通過したページの内積計算は、FP16逆量子化を介さず RDNA 3 の `v_dot8_u32_u4` 命令で4-bitパック整数のまま実行し、QJL 1-bit補正項のみをXNOR-POPCNTで加算する。一方、Streaming Head $h \in \mathcal{H}_{\text{str}}$（全QSAヘッドの約65〜70%）はSink（先頭4トークン）＋局所窓（直近256トークン）のみを保持し、`LOCKS` 境界メタデータを **`0 B`** とする。

#### 3. 厳密なバイト / MiB メタデータバジェット（10 QSA層・256Kコンテキスト）
- ページ数: $262,144 / 64 = 4,096\text{ pages/layer}$
- 非融合ベースライン（`TurboQuant`メタデータ `128 B/page/head` + 全ヘッド`LOCKS` FP16境界 `256 B/page/head`）: `384 B/page/head`
- **SB-KV 融合後**:
  - Retrieval Head（比率 $\rho = 0.35$）: 共有回転スケール＋INT8スペクトル境界 = `192 B/page/head`
  - Streaming Head（比率 $1 - \rho = 0.65$）: 共有回転スケールのみ（`LOCKS`境界 `0 B`） = `64 B/page/head`（窓外は物理確保なし）
  - 加重平均メタデータ: $0.35 \times 192 + 0.65 \times 64 = \mathbf{108.8\text{ B/page/head}}$（全ヘッド常駐想定でも `176.0 B/page/head`、**メタデータVRAM削減率 `54.2%`〜`71.7%` $\ge 40\%$**）
  - 10 QSA層・256Kコンテキスト総VRAM（ペイロード `k8v4` + SB-KV融合メタデータ）: **`1,120 MiB`**（`<= 1.10 GiB`）

#### 4. インターフェース契約 ＆ プロトタイプファイルパス
- **ENV / CLI（デフォルトOFF）**: `STRATA_SB_KV=1`（既定 `0`）、`STRATA_SB_KV_RET_RATIO=0.35`、`STRATA_SB_KV_V_DOT8=1`
- **C++/HIP インターフェース**:
  ```cpp
  struct SbKvPageHeader {
      uint16_t polar_radial_scale_fp16; // Shared between PolarQuant & LOCKS
      uint16_t qjl_residual_norm_fp16;  // 1-bit QJL unbiased correction norm
      uint32_t locks_bounds_offset;     // 0xFFFFFFFF for DuoAttention Streaming Heads
      uint8_t  head_class_mask;         // 0=Streaming, 1=Retrieval (100% recall bound)
      uint8_t  hadamard_seed_id;        // Single shared orthogonal frame ID
  };
  ```
- **プロトタイプパス**: `engine/src/kv/sb_kv_codec.hpp`, `engine/src/kv/sb_kv_codec.cpp`, `engine/kernels/hip/sb_kv_vdot8_locks_gfx1101.hip`

---

### 2.4 発明4: EG-STCS（Entropy-Guided Speculative-Thinking Co-Scheduler）

#### 1. 構造的融合点（Structural Interface Fusion）
推論思考制御の **`DECS/NRP + EAT`（Entropy-based Adaptive Termination）**、適応的投機長制御の **`CurveK/EVICT`**、および **`Auto-SAM`** を、単一の **トークンエントロピー駆動状態機械** に融合する。さらに、推論エンジン上の既知の重大バグクラス **`vllm#44676`**（`<think>`/`</think>` 特殊制御トークンを跨ぐ投機検証時の状態機械・KV/GDNロールバック破損）を構造的に防止するバリアプロトコルを内蔵する。

#### 2. 数理定式化 ＆ 3フェーズ制御則
MRCSのターゲット検証ロジット $p_t(\cdot)$ から追加パスなしでトークンエントロピー $H_t$ と指数移動平均 $\bar{H}_t$ を算出する：

$$H_t = -\sum_{x \in \mathcal{V}_{\text{top-}64}} p_t(x) \log_2 p_t(x), \qquad \bar{H}_t = (1 - \lambda)\bar{H}_{t-1} + \lambda H_t \quad (\lambda = 0.15)$$

現在の生成モード $M_t \in \{\text{THINK}, \text{ANSWER}, \text{CODE}\}$、TPRS熱電力ギア上限 $K_{\text{TPRS}}$、および `Auto-SAM` 一致長 $L_{\text{SAM}}$ に対し、投機長 $K_t$ とEAT終了トリガを次式で同時決定する：

1. **高エントロピー探索期**（$M_t = \text{THINK}$ かつ $H_t > \tau_{\text{high}} = 2.20\text{ bits}$）:
   - ドラフト受理率が低下し検証コストが支配的になるため、**$K_t = \min(2, K_{\text{TPRS}})$** にクランプし、`Auto-SAM` 積極一致を抑制する。
2. **収束済み冗長 `<think>` 期**（$M_t = \text{THINK}$ かつ $\bar{H}_t < \tau_{\text{low}} = 0.45\text{ bits}$ が連続 $W = 16$ トークン継続、かつ直近ステップで新規記号/数式エントロピー増加なし）:
   - 冗長な自己確認思考を投機加速する代わりに、**$K_t \leftarrow 1$ へ抑制し EAT（Early Answer Transition）を発動**。`</think>` 終了遷移を安全に誘導して不要な思考トークンを平均 `28〜45%` 削減し、タスク総時間と `JPY/task` を大幅圧縮する。
3. **回答 / コードバースト期**（$M_t \in \{\text{ANSWER}, \text{CODE}\}$）:
   - `CurveK` 上限を最大解放し **$K_t = \min\!\left(K_{\text{CurveK}}(H_t, L_{\text{SAM}}),\, K_{\text{TPRS}}\right) \le 8$** へ引き上げ、MALL常駐 `MRCS` のスループットを最大化する。

#### 3. `vllm#44676` 準拠バリアプロトコル（厳密不変条件）
- ドラフト候補列 $\{x_1, \dots, x_K\}$ に特殊制御トークン集合 $\mathcal{T}_{\text{ctrl}} = \{\texttt{<think>}, \texttt{</think>}, \texttt{<|im\_end|>}, \texttt{<tool\_call>}\}$ のいずれかが含まれる位置 $j^*$ を検出した場合、ドラフト展開を即座に $j^*$ で打ち切り（$K_{\text{eff}} = j^*$）、ターゲット検証完了まで後続フェーズ遷移（`THINK → ANSWER`）を遅延確定する。
- これにより、GDN状態とKVキャッシュが未確定の思考/回答境界を跨いでロールバックされる事故（`vllm#44676`）を100%防止する。

#### 4. 厳密なオーバーヘッドバジェット ＆ インターフェース契約
- **追加VRAM / RAM**: `0 MiB`（`4 KiB` CPU側リングバッファのみ）
- **追加Launch数**: `0 launches/tok`（MRCS検証カーネル内でTop-64部分和として同時計算）
- **ENV / CLI（デフォルトOFF）**: `STRATA_EG_STCS=1`（既定 `0`）、`STRATA_EG_STCS_H_HIGH=2.20`、`STRATA_EG_STCS_H_LOW=0.45`、`STRATA_EG_STCS_EAT_WINDOW=16`
- **プロトタイプパス**: `engine/src/scheduler/eg_stcs_controller.hpp`, `engine/src/scheduler/eg_stcs_controller.cpp`

---

### 2.5 発明5: PM-BAPP（PLE-MoE Joint Bus-Aware Prefetch Pipeline）

#### 1. 構造的融合点（Structural Interface Fusion）
`Qwen4-35B-A3B`（`IQ3_XXS` GPU重み + `Q5_1` PLE DDR5常駐 `14.31 GiB`）では、トークン生成の1ステップ中に「全層決定論的に必要な `PLE Q5_1` ストリーミング」と「ルーティング依存で発生するコールドMoEエキスパート読込」の2系統が PCIe 4.0 x16 バス（実効 `~24.5 GB/s`）を奪い合う。`PM-BAPP` は、**2スロット WDDM SDMA 優先度調停器**、**1層先読み `Pre-gated MoE` プリフェッチ**、**Layer 0–2 の100% VRAM固定（ピン留め）**、および **`dlc=1` MALL非汚染ストリーミング** を単一パイプラインとして融合する。

#### 2. 数理定式化（バス帯域・オーバーラップ隠蔽条件）
層 $\ell$ の計算時間 $T_{\text{comp}}(\ell)$ の間に、次層 $\ell+1$ の `PLE Q5_1` 転送時間 $T_{\text{PLE}}(\ell+1)$ と、コールドエキスパート集合 $\mathcal{E}_{\text{cold}}(\ell+1)$ の転送時間 $T_{\text{MoE}}(\ell+1)$ をPCIe実効帯域 $B_{\text{PCIe}}$ 上で完全隠蔽するための必要十分条件は次式で与えられる：

$$T_{\text{SDMA}}(\ell+1) = \frac{S_{\text{PLE}} + |\mathcal{E}_{\text{cold}}(\ell+1)| \cdot S_{\text{exp}}}{B_{\text{PCIe}}} \le T_{\text{comp}}(\ell)$$

- **Layer 0–2 100% VRAMピン留め**: 層 $\ell \in \{0, 1, 2\}$ は先行層が存在しない（$\ell=0$）かゲート予測精度が低い初期特徴抽出層であるため、全256エキスパートを100% VRAMに固定し $|\mathcal{E}_{\text{cold}}(\ell)| = 0$ を保証する。
- **2スロット WDDM SDMA 優先度調停**:
  - **Slot 0（厳格高優先度・決定論的）**: 次層 `PLE Q5_1` ブロックをダブルバッファリング転送（デッドライン絶対遵守）。
  - **Slot 1（機会的プリフェッチ・デッドライン付）**: `W32-GTPD` が発行した1層先読み `Pre-gated MoE` 記述子に従い、コールドエキスパートをVRAMステージングリングへ転送。残り計算予算 $T_{\text{rem}} < T_{\text{exp}}$ の場合のみ優先度順（ゲート重み上位）で打ち切り、Slot 0のストールを防止する。
- **`dlc=1` キャッシュ保護**: ステージングリングからMoE GEMVが重みを読み込む際、全ての `global_load` に `dlc=1` を付与し、`MRCS` の `62.625 MiB` MALL常駐セットへの追い出し（Eviction）を厳密に `0 MiB` に抑える。

#### 3. 厳密なバイト / MiB ステージングバジェット
| バッファ / 領域 | 配置先 | サイズ | 役割 |
|---|---|---:|---|
| Layer 0–2 全MoEエキスパート固定 | VRAM（常駐） | ベース重み `12,600 MiB` に内包 | 初期3層のコールドストール完全排除 |
| SDMA Slot 0 `PLE Q5_1` ダブルバッファ | VRAM（ステージング） | `32.0 MiB` (`2 × 16 MiB`) | 決定論的PLE転送の完全オーバーラップ |
| SDMA Slot 1 `Pre-gated MoE` ステージングリング | VRAM（ステージング、`dlc=1`） | `160.0 MiB` | 1層先読みコールドMoE + PP-KVTC昇格兼用 |
| **PM-BAPP 専用追加VRAM合計** | **VRAM** | **`192.0 MiB`** | `<= 14,848 MiB` WDDM枠内 |
| `PLE Q5_1` 固定アリーナ（Large Pages） | DDR5 RAM（0-SSD） | `14.31 GiB` | ゼロページフォルトDMAソース |

#### 4. インターフェース契約 ＆ プロトタイプファイルパス
- **ENV / CLI（デフォルトOFF）**: `STRATA_PM_BAPP=1`（既定 `0`）、`STRATA_PM_BAPP_PIN_LAYERS=3`、`STRATA_PM_BAPP_STAGING_MIB=192`
- **不変条件**: `STRATA_HIP_GRAPH=0`、`GPU_MAX_HW_QUEUES` 未設定、終了時は `SetConsoleCtrlHandler` 経由で両SDMAスロットを完全ドレインしてから `unregister_arena_ranges()` を実行（WDDMドライバコンテキスト保護）。
- **プロトタイプパス**: `engine/src/io/pm_bapp_sdma_arbiter.hpp`, `engine/src/io/pm_bapp_sdma_arbiter.cpp`

---

### 2.6 発明6: TPRS（Thermal-Power-Aware Roofline Phase-Shifter）

#### 1. 構造的融合点（Structural Interface Fusion）
RX 7800 XT の連続長文生成・Prefillでは、GDDR6メモリジャンクション温度 $T_{\text{mem}}$ が `90〜94°C` に達するとAMDドライバ側の保護スロットルが発動し、クロックが急落→回復を繰り返す **鋸歯波（Thermal Throttle Sawtooth）** が発生して実効スループットと電力効率（`tok/s/W`）が双方悪化する。`TPRS` は、**HWiNFO64 Shared Memory (VSB) / AMD ADLX テレメトリ**（200 ms周期）を、**Prefill WMMAタイル選択**、**`CurveK` 投機上限**、および **Ryzen 7 9700X CPUワーカ数** に直接結合した **4ギア・ヒステリシス制御系** として実装し、$T_{\text{mem}} \le 84^\circ\text{C}$・PPT $\le 212\text{ W}$ の平坦な熱平衡点へ先制シフトする。

#### 2. 数理定式化（`tok/s/W` 最大化 ＆ `JPY/task` 最小化）
システム総消費電力 $P_{\text{total}}(g) = P_{\text{GPU}}(g) + P_{\text{CPU}}(g) + P_{\text{sys}}$（$P_{\text{sys}} \approx 45\text{ W}$）、実効スループット $R(g)$（`tok/s`）、およびタスク完了所要時間 $T_{\text{task}}$（秒）に対し、電力単価 $c_E = 31\text{ JPY/kWh}$ でのタスク当たり電気代は次式となる：

$$\text{JPY/task} = \frac{P_{\text{total}}(g) \cdot T_{\text{task}}}{3.6 \times 10^6} \times 31 = \frac{31}{3.6 \times 10^6} \cdot \frac{N_{\text{tok}}}{\eta_E(g)}, \qquad \eta_E(g) = \frac{R(g)}{P_{\text{total}}(g)}\ \left[\text{tok/s/W}\right]$$

`TPRS` は熱制約 $T_{\text{mem}}(t) \le 84^\circ\text{C}$ および $P_{\text{GPU}}(t) \le 212\text{ W}$ の下で $\eta_E(g)$ を最大化するギア $g \in \{0, 1, 2, 3\}$ をヒステリシス幅 $\Delta T_{\text{hyst}} = 3^\circ\text{C}$ 付きで選択する：

| ギア | 遷移条件（$T_{\text{mem}}$ / PPT） | Prefill WMMAタイル | `CurveK`上限 ($K_{\text{TPRS}}$) | 9700X CPUワーカ | 狙い |
|---|---|---|---|---|---|
| **Gear 3 (Turbo Burst)** | $T_{\text{mem}} < 76^\circ\text{C}$ かつ $P_{\text{GPU}} \le 205\text{ W}$ | `64×64` (チャンク `512`) | `8` | `12T` | 短期バースト・低TTFT最優先 |
| **Gear 2 (Optimal Efficiency)** | $76^\circ\text{C} \le T_{\text{mem}} \le 82^\circ\text{C}$ (`175–195 W`) | `32×64` (チャンク `512`) | `6` | `8C`（物理コア専用） | **`tok/s/W` 最大・定常基準ギア** |
| **Gear 1 (Thermal Guard)** | $82^\circ\text{C} < T_{\text{mem}} \le 84^\circ\text{C}$ | `32×32` (チャンク `256`) | `4` | `8C` | 鋸歯波スロットル発生前の平坦抑制 |
| **Gear 0 (Cooldown)** | $T_{\text{mem}} > 84^\circ\text{C}$ または $P_{\text{GPU}} > 212\text{ W}$ | `32×32` (チャンク `128`) | `2` | `6C` + `10 ms`ペーシング | $T_{\text{mem}} \le 80^\circ\text{C}$ まで緊急冷却 |

#### 3. 厳密なオーバーヘッドバジェット ＆ インターフェース契約
- **追加VRAM / RAM**: `0 MiB` VRAM / `2 MiB` RAM（HWiNFO Shared Memoryマッピング + 統計リング）
- **品質影響**: **`ΔKLD = 0.0`**（計算精度・サンプリング分布は一切不変、タイル形状と投機長上限のみ制御）
- **ENV / CLI（デフォルトOFF）**: `STRATA_TPRS=1`（既定 `0`）、`STRATA_TPRS_TMEM_MAX_C=84`、`STRATA_TPRS_PPT_MAX_W=212`、`STRATA_TPRS_JPY_PER_KWH=31.0`
- **プロトタイプパス**: `engine/src/telemetry/tprs_roofline_shifter.hpp`, `engine/src/telemetry/tprs_roofline_shifter.cpp`, `tools/hwinfo_vsb_bridge.py`

---

### 2.7 発明7: PP-KVTC（Prefix-Preserving Dynamic KV-Tier Cascade）

#### 1. 構造的融合点（Structural Interface Fusion）
`STRATA_PREFIX_STRICT=1`（厳格プレフィックス一致キャッシュ）の下で、複数チャット・最大 **512K 総論理コンテキスト** を **厳格0-SSD**（VRAM `<= 14.50 GiB` + DDR5 `<= 24.50 GiB`）に収容するため、**不変の論理プレフィックスハッシュ** を **3階層物理格納（Tier-0 `k8v4` → Tier-1 `Block-GTQ 3.5b` → Tier-2 `KVzip + .strata-snap`）** から構造的に分離（Decouple）する。物理階層間の降格（Demotion）や昇格（Promotion）が起きても論理IDが変化しないため、**キャッシュバスト率 `0%`** を達成する。

#### 2. 数理定式化（論理-物理分離 ＆ 3階層圧縮カスケード）
トークン列プレフィックス $x_{1:L}$ に対する不変論理キー $H_{\text{logical}}$ を物理量子化形式に非依存な関数として定義する：

$$H_{\text{logical}}(x_{1:L}) = \text{BLAKE3}\!\left(x_{1:L} \;\|\; \text{model\_digest} \;\|\; \text{rope\_theta} \;\|\; \text{strict\_epoch}\right)$$

プレフィックス管理テーブルは写像 $\Phi: H_{\text{logical}} \mapsto (\text{tier} \in \{0,1,2\},\; \text{slab\_ptr},\; \text{sb\_kv\_frame\_id},\; \text{zr\_gdn\_handle})$ を保持する。

- **Tier-0（`k8v4` VRAM・アクティブホット層）**: 現在生成中のチャット（最大256K VRAM-Fast主経路）。`SB-KV` の共有Hadamard座標系と直結し、ゼロコピー参照。
- **Tier-1（`Block-GTQ 3.5b` 圧縮VRAM / 固定DDR5・ウォーム層）**: 直近切替候補のプレフィックスをグループ量子化 3.5 bit/elem（`k8v4`比約 `58%` 容量削減）へ非同期降格。同一Hadamard回転座標を共有するため、昇格時の再回転が不要。
- **Tier-2（`KVzip + .strata-snap` DDR5 RAMスラブ・コールド層）**: 非アクティブチャットおよび512K長文履歴を、重要度ベース圧縮（`KVzip`）＋メモリ内スナップショット形式（`.strata-snap`、ディスク書出なし・厳格DDR5常駐）で保持。

#### 3. 厳密なバイト / MiB バジェット（0-SSD 512Kマルチチャット）
| 階層 | 物理格納先 | 圧縮形式 | 割当上限 | 論理容量目安 | SSD I/O |
|---|---|---|---:|---:|---:|
| **Tier-0** | VRAM | `k8v4` + `SB-KV` | `1,120 MiB` (`1.09 GiB`) | アクティブ 256K | `0 B` |
| **Tier-1** | 固定DDR5 RAM | `Block-GTQ 3.5b` | `1,024 MiB` (`1.00 GiB`) | ウォーム 128K〜192K | `0 B` |
| **Tier-2** | 固定DDR5 RAM | `KVzip + .strata-snap` | `1,434 MiB` (`1.40 GiB`) | コールド 512K+ マルチチャット | `0 B` |
| **PP-KVTC DDR5合計** | **DDR5 RAM** | — | **`2,458 MiB` (`2.40 GiB`)** | **合計 512K+ / 0%キャッシュバスト** | **`0 B`** |

#### 4. インターフェース契約 ＆ プロトタイプファイルパス
- **ENV / CLI（デフォルトOFF）**: `STRATA_PP_KVTC=1`（既定 `0`）、`STRATA_PREFIX_STRICT=1`、`STRATA_PP_KVTC_DDR5_CAP_MIB=2458`、`STRATA_PP_KVTC_ZERO_SSD=1`
- **不変条件**: `.strata-snap` は必ず匿名固定メモリマッピング（`VirtualAlloc(..., MEM_LARGE_PAGES)`）内に生成し、ファイルシステム書出を禁止（`0-SSD` 違反時は即座にアサート停止）。
- **プロトタイプパス**: `engine/src/kv/pp_kvtc_cascade.hpp`, `engine/src/kv/pp_kvtc_cascade.cpp`, `engine/kernels/hip/pp_kvtc_gtq35_codec.hip`

---

### 2.8 発明8: W32-GTPD（Wave32 Fused Gate-TopK-Prefetch-Dispatch Kernel）

#### 1. 構造的融合点（Structural Interface Fusion）
`Qwen4-35B-A3B` は40層すべてに 256 MoEエキスパートを持つため、従来実装では各層で「① Gate GEMV → ② Top-8選出・Softmax・Hot/Cold判定 → ③ SDMAプリフェッチ記述子発行」と複数回のカーネル起動（Launch）とLDS（Shared Memory）同期が発生していた。Windows 11 WDDM環境では1回あたりのHIPカーネル起動遅延が `4〜6 µs` に達するため、40層分で無視できないオーバーヘッドとなる。`W32-GTPD` は、**RDNA 3 Wave32 固有の 0-LDS DPP（Data Parallel Primitives）Top-8選出**、**`1,280 B` L0常駐エキスパート配置ビットマスクによるHot/Cold即座分割**、および **`dlc=1` / PM-BAPP SDMA記述子生成** を **各層1回のカーネル起動（1-Launch）** へ完全融合する。

#### 2. 数理定式化 ＆ ハードウェア実行モデル
1つの Wave32（32レーン、$\text{lane} \in \{0,\dots,31\}$）が1層の全256エキスパートを担当し、各レーンが8エキスパートのゲートロジット $g_{8\cdot\text{lane}+r}$（$r \in \{0,\dots,7\}$）をVGPR上に保持する：

1. **0-LDS Wave32 DPP Top-8 選出**:
   LDSを **`0 B`** に抑え、レーン内ソート後に RDNA 3 の `__shfl_xor` / `v_permlanex16_b32` による5段バタフライ縮約（$\log_2 32 = 5$ ステップ）で上位8組 $(e_1,\dots,e_8)$ と正規化FP32重み $w_k = \frac{\exp(g_{e_k} - m)}{\sum_{j=1}^8 \exp(g_{e_j} - m)}$ を厳密決定論的タイブレーク（同値時は低インデックス優先）で求める。これにより **`ΔKLD = 0.0`**（ビット完全一致）を保証する。
2. **`1,280 B` L0常駐ビットマスクによるHot/Cold分割**:
   全40層×256エキスパートのVRAM常駐ビットマスク総量は厳密に次式となる：
   $$B_{\text{mask}} = \frac{40\text{ layers} \times 256\text{ experts/layer}}{8\text{ bits/byte}} = \mathbf{1,280\text{ Bytes}}\quad (\text{1層あたり } 32\text{ B} = \text{SGPR 8本})$$
   この `1,280 B` はRDNA 3のL0スカラ/ベクトルキャッシュ（32 KiB/CU）に常駐し、単一のビットテスト命令 `(mask[layer][e_k >> 5] >> (e_k & 31)) & 1` で各選出エキスパートを **Hot（VRAM直実行）** と **Cold（`dlc=1` ステージング経由 + PM-BAPP SDMA Slot 1発行）** へ即座に振り分ける。
3. **Launch削減効果**:
   各層で最低1回の独立ディスパッチ/TopKカーネルを消滅させることで、40層合計 **`-40 launches/tok`**（WDDM起動遅延 **`160〜240 µs/tok`** 削減）を実現する。

#### 3. 厳密なバイト / Launch バジェット
| 指標 | 従来（分離起動） | **W32-GTPD（1-Launch融合）** | 改善幅 |
|---|---:|---:|---:|
| MoEルーティング関連Launch数 / トークン | `80 launches/tok` (2/層 × 40層) | **`40 launches/tok`** (1/層 × 40層) | **`-40 launches/tok`** |
| カーネル内 LDS 使用量 | `4,096 B/WG` | **`0 B/WG`** (完全VGPR/DPP) | **`-100%` LDS** |
| 全層常駐ビットマスク容量 | 散在ポインタ表 (`~320 KiB`) | **`1,280 B`** (`1.25 KiB`, L0常駐) | **`-99.6%`** |
| KLD 誤差 (`Base_W9` 対比) | `0.0` | **`0.0`**（FP32厳密タイブレーク） | **完全ロスレス** |

#### 4. インターフェース契約 ＆ プロトタイプファイルパス
- **ENV / CLI（デフォルトOFF）**: `STRATA_W32_GTPD=1`（既定 `0`）
- **C++/HIP インターフェース**:
  ```cpp
  struct alignas(64) W32GtpdResidencyMask {
      uint32_t layer_bits[40][8]; // Exactly 40 * 32 = 1,280 Bytes (L0-resident)
  };
  struct W32GtpdDispatchOut {
      uint16_t hot_ids[8];        // VRAM-resident expert indices
      float    hot_weights[8];    // FP32 normalized softmax weights
      uint16_t cold_ids[8];       // DDR5-resident expert indices -> PM-BAPP Slot 1
      uint8_t  n_hot, n_cold;     // n_hot + n_cold == 8
      uint8_t  dlc_bypass_flag;   // Always 1 for cold_ids staging reads
  };
  ```
- **プロトタイプパス**: `engine/kernels/hip/w32_gtpd_fused_gfx1101.hip`, `engine/src/moe/w32_gtpd_dispatch.hpp`

---

## 第3章 8×8 クロス発明シナジー ＆ 相互排他検証マトリクス

### 3.1 8×8 クロス発明シナジー・競合検証マトリクス

以下のマトリクスは、8発明すべての組合せ（$\binom{8}{2} = 28$ ペア）について、メモリ階層・座標系・実行キュー・品質制約の相互作用を検証した結果である。凡例：**`++`**＝強構成的シナジー（インターフェース直接共有）、**`+`**＝協調シナジー（制約補完）、**`○`**＝直交独立（干渉ゼロ）、**`×`**＝相互排他/競合（**本設計では 0 件**）。

| 発明 | 1. MRCS | 2. ZR-GDN | 3. SB-KV | 4. EG-STCS | 5. PM-BAPP | 6. TPRS | 7. PP-KVTC | 8. W32-GTPD |
|---|---|---|---|---|---|---|---|---|
| **1. MRCS** | — | **`++`** SpecLA/Bole ランク1差分共有 | **`+`** 共通検証パスでKV帯域削減 | **`++`** 検証ロジット $H_t$ ゼロコスト供給 | **`++`** `dlc=1`で62.625 MiB MALL完全保護 | **`++`** $K_{\text{TPRS}}$ でMALL検証負荷平滑化 | **`+`** 論理プレフィックス一致後に即時投機 | **`++`** `dlc=1`出力＋-40 Launchで検証遅延圧縮 |
| **2. ZR-GDN** | **`++`** ランク1ロールバック構造共有 | — | **`○`** GDN(30層)とQSA(10層)で層直交 | **`+`** `vllm#44676`境界でアンカー整合維持 | **`+`** 大ページDDR5アリーナを共有調停 | **`○`** 静的RAM容量制御で熱負荷増なし | **`++`** 同一`BLAKE3`論理ハッシュでGDN+KV同期 | **`○`** ゲート計算と直交（干渉ゼロ） |
| **3. SB-KV** | **`+`** QSA検証時の帯域消費を削減 | **`○`** QSA 10層専任・GDN非干渉 | — | **`+`** 長文思考時のKV帯域圧迫を緩和 | **`+`** 削減VRAMをL0–2ピン留め余力へ還元 | **`+`** `v_dot8_u32_u4`でGDDR6発熱低減 | **`++`** 共有Hadamard座標でTier-0↔1無変換昇格 | **`○`** Attention核とMoE核で直交 |
| **4. EG-STCS** | **`++`** 動的 $K_t$ ＆ Auto-SAM切替制御 | **`+`** EAT終了時に無駄なGDN分岐抑制 | **`+`** 冗長`<think>`削減でKV成長抑制 | — | **`+`** 探索期 $K \le 2$ でPCIeバースト抑制 | **`++`** EAT短縮×Gear 2で`JPY/task`相乗最小化 | **`+`** クリーンな`</think>`境界でスナップショット化 | **`○`** 選出Top-8精度（ΔKLD=0）と直交 |
| **5. PM-BAPP** | **`++`** `dlc=1`でMALL追い出し0 MiB保証 | **`+`** SDMA Slot 1でアンカー非同期転送 | **`+`** ステージング192 MiBを厳密隔離 | **`+`** 探索期低 $K$ 時にSDMA帯域余裕増 | — | **`+`** Gear 1/0時にSDMAバースト上限連動 | **`++`** Slot 1でTier-1/2 KV非同期昇格を調停 | **`++`** 1-Launch内からSlot 1記述子を直接発行 |
| **6. TPRS** | **`++`** 熱ギア上限 $K_{\text{TPRS}}$ をMRCSへ通知 | **`○`** 0-SSD DDR5常駐のため熱影響極小 | **`+`** メモリ温度低下で`T_mem<=84°C`余裕増 | **`++`** 電力効率ギアとEATの同時最適化 | **`+`** 9700Xワーカ数とSDMA供給率を協調 | — | **`+`** 512K再計算回避で高電力Prefillを削減 | **`+`** Launch削減でGPUアイドル電力低減 |
| **7. PP-KVTC** | **`+`** キャッシュバスト0%で即時デコード突入 | **`++`** `ZrGdnNodeHandle`と論理ID統合 | **`++`** Block-GTQ 3.5bが回転座標系を共有 | **`+`** 冗長思考抑制によりTier-0滞在時間延長 | **`++`** PM-BAPP Slot 1経由でゼロ競合昇格 | **`+`** Prefill回避で熱スパイク発生を抑制 | — | **`○`** KV階層管理とMoEゲート核で直交 |
| **8. W32-GTPD** | **`++`** 検証ステップのLaunch遅延を40回削減 | **`○`** GDN状態と完全直交 | **`○`** QSAカーネルと完全直交 | **`○`** エントロピー制御と完全直交 | **`++`** Hot/Cold分割とSDMA発行を1核融合 | **`+`** GPU起動オーバーヘッド削減で`tok/s/W`向上 | **`○`** KV層と完全直交 | — |

**検証結論**: 全28ペア中、**相互排他・競合（`×`）は `0` 件**。11ペアが強構成的シナジー（`++`）として単一データ構造・座標系・ハードウェア修飾子を共有し、残る17ペアも協調（`+`）または層/空間直交（`○`）である。

### 3.2 累積リソース・品質・電力バジェット証明（全8発明同時有効時）

| 制約項目 | ハードウェア / WDDM 上限 | 全8発明同時有効時のピーク使用量 | マージン | 判定 |
|---|---:|---:|---:|---|
| **VRAM（WDDM上限）** | `14,848 MiB` (`14.50 GiB`) | **`14,488 MiB`** (`14.15 GiB`) | `+360 MiB` | **PASS** |
| ├ GPU常駐重み（`IQ3_XXS` + L0–2 100%固定） | — | `12,600 MiB` | — | — |
| ├ Tier-0 KV + SB-KV（10 QSA・256K・メタ-54.2%） | — | `1,120 MiB` | — | — |
| ├ PM-BAPP 2スロットSDMAステージング | — | `192 MiB` | — | — |
| ├ MRCS MALL裏付け(`62.625`) + GDN活性(`30.6`) | — | `96 MiB` | — | — |
| └ 活性スクラッチ + W32-GTPD(`1.25 KiB`) + HIP/WDDM | — | `480 MiB` | — | — |
| **MALL（Infinity Cache）** | `64.000 MiB` | **`62.625 MiB`**（外部全`dlc=1`） | `+1.375 MiB` | **PASS** |
| **DDR5 RAM（定常 / 絶対上限）** | `24.50 GiB` / `25.50 GiB` | **`23.94 GiB`** | `+0.56 GiB` / `+1.56 GiB` | **PASS** |
| ├ `PLE Q5_1` 固定アリーナ（Large Pages） | — | `14.31 GiB` | — | — |
| ├ コールドMoE重み（L3–39 溢れ分） | — | `2.85 GiB` | — | — |
| ├ PP-KVTC Tier-1 (`1.00`) + Tier-2 (`1.40`) | — | `2.40 GiB` | — | — |
| ├ ZR-GDN Radix-GDN プール（>70%削減） | — | `0.18 GiB` | — | — |
| └ Windows 11 OS + Strata Host + HWiNFO | — | `4.20 GiB` | — | — |
| **SSD Pagefile / Swap / スナップ書出** | **`0 B`（厳格 0-SSD）** | **`0 B`** | 厳密一致 | **PASS** |
| **GDDR6 メモリ温度 / GPU電力** | `T_mem <= 84°C` / `<= 212 W` | **`<= 82°C`** (Gear 2定常) / `~185 W` | `-2°C` / `-27 W` | **PASS** |
| **品質ゲート（`Base_W9` 対比 KLD）** | **`<= 0.001`（Gold Gate）** | **`<= 0.00080`**（合算最悪上界） | `+0.00020` | **PASS** |

---

## 第4章 エンドツーエンド初回起動 A/B ロールアウトプロトコル（`tools/rx7800xt_first_boot_ab.py`）

Windows 11（`K:\Strata`）実機環境において、全8発明を安全かつ再現可能に検証・段階導入するための自動A/Bハーネス `tools/rx7800xt_first_boot_ab.py` の運用プロトコルを規定する。

### 4.1 5段階ロールアウトステージ（A/B 差分検証）

| ステージ | 有効化フラグ群 | 検証目的 | 必須合否ゲート（Go / No-Go） |
|---|---|---|---|
| **Stage 0: `Base_W9` 基準測定** | 全R33フラグ `0`（`256K VRAM-Fast` R32基準） | 基準 `tok/s`, `TTFT`, `W`, `T_mem`, `Base_W9` ロジット採取 | VRAM `<= 14,848 MiB`, RAM `<= 24.50 GiB`, 0-SSD |
| **Stage 1: ロスレス中核** | `STRATA_W32_GTPD=1`, `STRATA_PM_BAPP=1`, `STRATA_MRCS=1` | Launch `-40/tok`、MALL `62.625 MiB`常駐、SDMA無競合検証 | **`ΔKLD == 0.00000`**（厳密一致）、Decode速度向上 |
| **Stage 2: メモリ・階層圧縮** | Stage 1 + `STRATA_SB_KV=1`, `STRATA_ZR_GDN=1`, `STRATA_PP_KVTC=1` | メタデータ`-40%`、Needle 100%、多分岐GDN `-70%`、512K 0%バスト | **`Base_W9 KLD <= 0.00080`**、Needle Recall **`100%`**、0-SSD |
| **Stage 3: 適応制御・熱電力** | Stage 2 + `STRATA_EG_STCS=1`, `STRATA_TPRS=1` | EAT冗長思考削減、`vllm#44676`境界耐性、`T_mem <= 84°C`平坦化 | `T_mem_peak <= 84°C`、鋸歯波0回、`JPY/task` 改善 |
| **Stage 4: 30分連続ソーク試験** | 全8発明同時ON（256Kコーディング + 512K日本語マルチチャット） | WDDM長時間安定性・リーク検知・正常終了確認 | メモリリーク `0 MiB`、優雅終了コード `0` |

### 4.2 実行コマンド ＆ 出力テレメトリ契約

```powershell
# Windows 11 PowerShell (K:\Strata) — HWiNFO64 Shared Memory 有効状態
python tools/rx7800xt_first_boot_ab.py `
  --repo-commit 3f72fa28 `
  --baseline-preset base_w9_256k_vram_fast `
  --stages 0,1,2,3,4 `
  --hwinfo-vsb-enable `
  --jpy-per-kwh 31.0 `
  --vram-cap-mib 14848 `
  --ram-cap-gib 24.50 `
  --tmem-max-c 84.0 `
  --kld-gold-gate 0.001 `
  --out-json artifacts/r33_first_boot_ab_report.json
```

### 4.3 Windows 11 WDDM 安全終了・異常時自動フォールバック規約
1. **強制終了の厳禁**: `rx7800xt_first_boot_ab.py` は各ステージ切替時に `Stop-Process -Force` / `taskkill /F` を絶対に使用せず、`CTRL_BREAK_EVENT` を送信して `strata.exe` 内の `SetConsoleCtrlHandler` → SDMA/HIPキュー完全ドレイン → `unregister_arena_ranges()` の完了（タイムアウト最大15秒）を待機する。
2. **環境不変条件の起動前検証**: ハーネスは実行前に `STRATA_HIP_GRAPH=0`、`GPU_MAX_HW_QUEUES` 未設定、`HSA_OVERRIDE_GFX_VERSION` 未設定、Windows Pagefile使用量増加 `== 0 B`、および `SeLockMemoryPrivilege` 有効化を自動検証する。
3. **自動ロールバック**: いずれかのステージで `Base_W9 KLD > 0.001`、VRAM `> 14,848 MiB`、RAM `> 25.50 GiB`、SSD Pagefile I/O `> 0 B`、または `T_mem > 84°C`（10秒連続）を検知した場合、当該ステージを `FAIL` と記録し、直前の合格ステージ設定を安全構成として `artifacts/r33_first_boot_ab_report.json` に確定出力する。
