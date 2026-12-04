# RX 7800 XT + Ryzen 7 9700X 環境特化：Qwen4-35B-A3B ＆ 派生モデル最適化 完全設計書

- **作成日**: 2026-12-04
- **対象リポジトリ**: `pengin0503/Strata`（ブランチ `rx7800xt-opt`）
- **対象ハードウェア / OS**:
  - **OS**: Windows 11
  - **CPU**: AMD Ryzen 7 9700X（Zen 5 / 単一 CCD / 8C16T / 512-bit ネイティブ AVX-512・VNNI・VBMI / 48 KB 12-way L1D / 1 MB L2/core / iGPU を画面出力に使用）
  - **RAM**: 32 GB DDR5-5600（実効 31.19 GB）
  - **GPU**: AMD Radeon RX 7800 XT（Navi 32 / `gfx1101` / 60 CU [30 WGP] / Wave32 / 64 KB LDS/WG 上限 / 64 MB Infinity Cache / 16 GB GDDR6 [15,408 MiB WDDM 枠] / 624 GB/s / **Headless 計算専用**）
  - **ストレージ**: NVMe SSD（`K:` ドライブ、PLE テーブル直読み ~100k rows/s）
- **主対象モデルとベースライン実測**:
  - **Qwen4-35B-A3B (`q4_lite`)**: 40 層（GDN×30 + QSA×10, `qsa_interval=4`）/ `n_embd=2048` / `n_head=16`, `n_head_kv=2` (`G=8`), `head_dim=256`, `idx_top_k=2048` / GDN `ssm_state_size=128`, `HK=16`, `HV=32` / `hc=4`, `hc_lr=256` / 256 experts top-8 + shared (`n_ff=512`) / 語彙 `248,320` / PLE layer 2（0-indexed layer 1）/ ネイティブ MTP 1 層（`blk.40`、未配線）
  - **現行実測（`UD-IQ3_S`, 32K, `--kv int8`, `--spec 2`, `STRATA_WMMA_GEMM=1`）**: decode 自然文 **57.86（日本語）/ 57.02（コード）tok/s**、prefill **2,045（4K）/ 2,214（16K）tok/s**、System RAM **23.88 GB**、ExpertCache **7,174 slots（10.12 GiB / 70.06% カバー、uniform profile）**
  - **参照ベースライン（`llama.cpp` b12973 Vulkan, 同一重み・32K）**: decode 35.2 / 36.1（MTP ON: 36.3 / 40.8 tok/s、コード受理率 ~90%）、RAM 29.6–30.4 GB
- **共通方針**: `ink_*` 経路（Inkling）には一切触れない / 新規スイッチは既定 OFF / 効果には実測値または帯域・VRAM 計算の根拠を添える。量子化非依存の設計を軸にしつつ、環境特化・将来派生モデル向けの量子化特化案も明確に区別して収録。

---

## 1. 最重要発見：実コード精査で判明した「サイレント高速経路落ち」と最終スイープ発掘

`gfx11_extra.hpp` が RX 7800 XT 向けに既定 ON にしている主力カーネルのうち、**複数箇所が Flash-Next 固定寸法（`2560` / `640` / `320`）または HIP/Strix Halo 限定ガードによって、`q4_lite`（`2048` / `512` / `256`）および `gfx1101` でサイレントに脱落している** ことが判明した。

| 対象ファイル・行番号 | 対象機能 / スイッチ | 阻害しているガード | `q4_lite` + `gfx1101` での実態と修正方針 | 難易度 |
| :--- | :--- | :--- | :--- | :---: |
| `engine/src/kernels/cuda/rdna_gr.cu:28` | `STRATA_HIP_FAST_DEC=1` / `STRATA_GR_RDNA=1`（RDNA3 DPP + `ntload` HC read） | `constexpr int N = 2560, HC = 4, LR = 320;` | **100% 脱落**。毎トークン 80 回の HC read が遅い経路に落ちている。`kCompiledGeometry` 参照へ変更（全 5 幾何対応）。 | S |
| `engine/src/kernels/cuda/iq_kernels.cu:4604, 4918, 7192, 7341` | 16-lane / 8-lane sub-warp MoE decode（`gate/up` 全型共通・`down` IQ4_NL/Q2_0・`d_rows`） | `L.n_embd != 2560` / `L.n_ff != 640` | **100% 脱落**し最も遅い `d_rows=8` 旧カーネルへ落ちている。`N % 256 == 0 && FF % 128 == 0` へ一般化。 | S–M |
| `engine/src/kernels/cuda/iq_kernels.cu:7122, 7160-7162` | `STRATA_EXPERT_V2=1`（IQ3_S+IQ4_NL）/ `STRATA_EXPERT_V2K=1`（Q4_K/Q5_K） | `2560 && 640` 固定（`q36geo` は `d_type==13` のみ） | 現行 IQ3_S で `V2` 全滅。将来 UD-Q4_K_M でも `Q5_1 (7)` / `Q8_0 (8)` down 層が全滅。`2048×512`＋`d_type 7/8` を解放。 | S–M |
| `engine/src/kernels/cuda/rdna_mmvq.cu:407, 411` | `rdna_kq_mmvq`（RDNA3 Wave32 DPP decode GEMV: Q4_K / Q5_K / IQ4_XS / IQ3_S） | `ncols < 4 && !getenv("STRATA_RDNA_KQ_ALL")` | **B=1 および `--spec 2` (`T=1..3`) で 100% スキップ**されている。`STRATA_RDNA_KQ_ALL=1` で即解禁可能。 | S（設定のみ） |
| `engine/src/kernels/cuda/native_rope.cu:184-186` | `native_qsa_rms_norm_rope`（RMSNorm + RoPE + q-split 1-launch 融合、bit 一致） | `#if defined(__HIPCC__)` のみ既定 OFF | CUDA 既定 ON の融合が HIP で眠っている。`STRATA_NORM_ROPE=1` + `rope_parity` で即検証可能。 | S（設定のみ） |
| `engine/src/kernels/cuda/native_mmvq.cu:2681, 2850` | `Q8P_PERSIST_GRID = 640`（Q8_0 / Q6_K dense・`lm_head` 永続グリッド） | `640` 固定（96 CU 前提） | RX 7800 XT は **60 CU**（`640 / 60 = 10.67 waves` → 最終波で 20 CU 遊休）。`multiProcessorCount * 10` (= **600**) へ動的化。 | S |
| `engine/src/prefill/moe_fused_iq.cu:3067-3145` | K-quant / Q8_0 / Q5_0 down 向け F16 WMMA prefill（`moe_f16_kq.cu`） | `gfx1151`（Strix Halo）のみ既定 ON | 離散 `gfx1101` では未指定時 OFF。`STRATA_PF_FUSED_KQ=1` / `STRATA_PF_Q8D_F16=1` で将来の UD-Q4_K_M / UD-IQ4_XS 差し替え時に即有効化可能。 | S（設定のみ） |
| `engine/src/prefill/kernels.cu:2221, 2236` | `gfx11` 16-tok WMMA chunked GDN（`STRATA_GDN_CHUNKED=1`） | `gfx11` では既定 OFF ＋ `HV=32` 固定グリッド | **未実装ではなく実装済み**だったが既定 OFF。さらに `HV=32` だと 60 CU 中 28 CU（46.7%）が遊休する（詳細は §3 タスク 7）。 | S–M |

**補足（確認済み正常稼働）**: `qsa_select.cu`（`STRATA_SELECT_WMMA=1`, `STRATA_SEL_GFX11=1`）、`moe_p1a.cu`（`FL=3 IL+DB 32 KB LDS`, `STRATA_PF_P1A=1`）、`megakernel_gdn.cu`（`STRATA_MEGAKERNEL=1`, 動的形状）、`fused_gdn.cu` は `gfx1101` + `q4_lite` で形状ハードコードなしを確認済み。

---

## 2. 今すぐ試せる「コード変更ゼロ」の既存スイッチ一覧（全 21 項目）

### A. 出力不変（bit 一致または FP32 精度内）の即効スイッチ
1. **`STRATA_MEGAKERNEL=1`**（`megakernel_gdn.cu`）— **最優先隠し玉**。30 層の GDN dense チェーンを層あたり 1 回の永続カーネルに統合（CU 12〜96 対応＋Windows WDDM 150 ms ガード付き、動的形状で `q4_lite` そのまま適合）。
2. **`STRATA_RDNA_KQ_ALL=1`**（`rdna_mmvq.cu:407, 411`）— B=1〜3 (`ncols < 4`) でスキップされていた RDNA3 Wave32 DPP decode GEMV を解禁。
3. **`STRATA_NORM_ROPE=1`**（`native_rope.cu:185`）— HIP で既定 OFF だった RMSNorm + RoPE + q-split 融合（bit 一致）と 1-wave/row RoPE を有効化。
4. **`STRATA_VERIFY_DEVICE_HITS=1`**（`verify.cpp:1414`）— `--pcie-frac 0` 時に GPU 常駐ヒット群計画をデバイス完結させ、40 層分のホスト `flagA/flagB` スピンを撤廃（decode +1〜+3%、bit 一致）。
5. **`STRATA_FUSE_WAIT=1`**（`verify.cpp:494, 520`）— プラン待機と CPU ミス行コピーを融合（`gfx12` 既定 ON、bit 一致）。
6. **`STRATA_FUSE_HITS=1`**（`verify.cpp:535`）— `moe_hit_add` を `combine` へ融合（`gfx12` 既定 ON、bit 一致）。
7. **`STRATA_FUSE_DECODE=1`**（`fuse_decode.hpp:2`）— gate/up GEMV + SwiGLU 融合。
8. **`STRATA_FUSE_HEAD_GR=1`**（`verify.cpp:2781`）— 最終層 GR と `lm_head` の融合。
9. **`STRATA_HIP_SWIGLU_FUSED=1`**（`iq_kernels.cu:7321`）— HIP 向け SwiGLU 融合（bit 一致）。
10. **`STRATA_HIP_ROUTER_FAST=1`**（`router_top10.cu:428`）— 高速ルータ top-k カーネル。
11. **`STRATA_GDN_CHUNKED=1`**（`kernels.cu:1873`）— 既存の `gfx11` 16-tok WMMA chunked GDN（R9700 実測: 4K +3.5〜3.9% / 32K +6.1〜10.1%、KLD 要確認）。
12. **`STRATA_ATTN_PRE75=1`**（`qsa_decode_attn.cu:945`）— wave32 DPP decode attention。
13. **`STRATA_PLE_COMPACT=1` + `STRATA_PLE_COPY_STREAM=1`**（`prefill.cpp:294-303`）— PLE が IQ4_NL の場合、PCIe 転送量を 1/7 に圧縮し専用ストリームで非同期転送＋GPU 展開（bit 一致）。
14. **`STRATA_COPY_HIP_PRIO=1`**（`verify.cpp:1337`）— コピーストリームを高優先度 HW キューへ分離。
15. **`STRATA_HIP_ADAPT_KERNEL_COPY=1`**（`generate.cpp:603`）— 適応スワップを SDMA ではなくコンピュートカーネルでコピー（Windows WDDM 競合回避）。
16. **`STRATA_PF_GEMM=0` vs `1` / `STRATA_WMMA_GEMM=1` 切り分け & `STRATA_GFX11_CHUNK=16`**（`gemm.cu:1372`, `gfx11_extra.hpp:134`）— `STRATA_PF_GEMM=1` が `STRATA_WMMA_GEMM=1` より先に評価される競合の A/B 確認と、Windows のチャンク上限（既定 6,144 → 16,384）検証。
17. **`STRATA_FS_SLOTS=4`**（`foresight_swap.hpp`）— 各層 4 スロット（計 ~225 MiB）の Foresight Swap + Router Lookahead 非同期先読み（未到着時は安全に CPU フォールバック。`STRATA_FS_VERIFY=1` + 長文耐久確認必須）。
18. **`STRATA_ROW_PF_HINT=0`（および `STRATA_ROW_PF=2048/4096/8192`）**（`row_prefetch.hpp`）— Zen 5 の 48 KB 12-way L1D + 4 ロードパイプ向けに L1 直送プリフェッチを実測チューニング。

### B. 品質・速度トレードオフ許容の「攻め」スイッチ（個人利用枠）
19. **`STRATA_ROUTE_TAIL_SKIP=7`（または `6`）**（`expert_source.cpp:5484`）— top-8 の最下位ランクに落ちた未常駐 CPU エキスパートをスキップし CPU ミスを 15〜30% 削減（decode +5〜+12%、KLD 要実測）。
20. **`STRATA_ROUTE_RESIDENT=0.05` + `STRATA_ROUTE_RESIDENT_RANKS=6-7`**（`verify.cpp:126`）— 下位ランクに僅かな VRAM 常駐バイアスを加えて CPU ミスを GPU ヒットへ誘導。
21. **`STRATA_KVA=1` / `--kv k8v4` / `--kv-grow`**（`prefill/kva.hpp`, `layer.hpp:223`, `vmm.cpp:156`）— 64K〜256K 超長文脈の近似 prefill 高速化、および K=INT8 / V=回転 Q4_0（KV VRAM -22.7%）と弾性 VMM による VRAM 節約。

---

## 3. 設計タスク 1〜10 詳細仕様（第 1 次・第 2 次・最終調査統合版）

### タスク 1（Decode）: ネイティブ MTP 配線（`nextn.hc_head_*` 適合・`--spec 2` 置換方針）

- **対象ファイル**: `terminal/tools/mtp_rt.py`, `terminal/tools/qwen4_split_gguf.py`, `engine/include/strata/core/mtp.hpp`, `engine/src/core/mtp.cpp`, `engine/src/program/generate.cpp`
- **変更方針**:
  1. `mtp_rt.py:37` の固定寸法（`H=2560, FF=640, NE=512`）を GGUF メタデータ動的読取へ変更し、エキスパート部は量子化非依存の `NativeExpertLayout` を維持。
  2. **`hc_head` の確定数式**（`engine/third_party/strata-llama/src/models/qwen4exp.cpp:159-163, 267-318, 445-448` より確定）を `core/mtp.cpp` へ opt-in 配線（`STRATA_MTP_HC_HEAD=1`, 既定 OFF）:
     - 形状（`q4_lite`: $N=2048, H_c=4, D=8192, L_r=256$）: `hc_head_norm [2048, 4]`（Gemma `+1` 折り込み済み）、`hc_head_down [8192, 256]`、`hc_head_up [256, 8192]`
     - ストリーム別 RMSNorm: $x_n^{(c)} = \text{RMSNorm}(R^{(c)}, \epsilon) \odot w_{\text{norm}}^{(c)}$
     - 低ランク射影（**$1/H_c$ は SiLU の内側**）: $\ell = \text{SiLU}\!\left(\frac{1}{H_c} W_{\text{down}}^\top x_n\right)$
     - ゲート適用＋ストリーム平均: $g = \sigma(W_{\text{up}}^\top \ell), \quad y = \frac{1}{H_c}\sum_{c=0}^{3}(x_n^{(c)} \odot g^{(c)})$
     - 実装前に `tools/strata_inspect.py` でサイドカー GGUF の実テンソル名一覧を 1 回ダンプし、入力側（`eh_proj` vs `fc_*`）と出力側（`nextn.hc_head_*`）のマッピングを確定させる。
  3. **`--spec 2` との置換方針**: MTP 主力＋suffix lookup フォールバックのハイブリッド構成。VRAM 譲歩を抑えるため `--mtp-q4`（約 430 MiB + dense 80 MiB）＋ `--mtp-draft-vocab`（40K 語彙）を併用。
  4. **Draft 深さ $d = 1 / 2 / 3$ トレードオフ**（`t_draft ≈ 2.0 ms/step`、verify 窓の CPU ミス増加率 $T=2/3/4$ で 1.5× / 1.9× / 2.25× 見積もり）:

| 条件（キャッシュ / ドメイン） | 基準 B=1 | $d=1$ ($T=2$) | $d=2$ ($T=3$) | $d=3$ ($T=4$) | 推奨 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Uniform 70% / コード ($\alpha=0.90$) | 57.5 tok/s | 88.4 (+54%) | 107.1 (+86%) | 118.6 (+106%) | $d=2\text{–}3$ |
| Uniform 70% / 日本語 ($\alpha=0.55$) | 57.5 tok/s | 72.1 (+25%) | 73.1 (+27%) | 69.7 (+21%) | $d=1\text{–}2$ |
| T9 頻度 90% / コード ($\alpha=0.90$) | 66.2 tok/s | 105.0 (+59%) | 129.7 (+96%) | 144.5 (+118%) | $d=3$ |
| T9 頻度 90% / 日本語 ($\alpha=0.55$) | 66.2 tok/s | 85.6 (+29%) | 88.5 (+34%) | 84.9 (+28%) | $d=2$ |

  - *現実の $\alpha$ 減衰と MTP の VRAM 消費分を織り込んだ実効見込み*: 既定は最大 **$d=2$ ($T=3$) ＋動的打ち切り（`--spec-min-p 0.5`）** とし、コード **+15〜+35%**、日本語 **+5〜+15%**（根拠: `llama.cpp` 実測 コード +13%・受理率 90%、vLLM 検証 step 1–3 受理率 0.89/0.86/0.85）。
- **リスク / 検証方法 / 難易度**: `1/hc` 位置や `+1` norm の二重適用で受理率低下（ただし verify 層が最終トークンを決めるため品質自体は安全）。`--spec 0` との greedy 一致・`--stats` 受理率・KLD ≤ 0.006 で検証。**難易度: L**。

---

### タスク 2（Decode）: Q8_G32 dense trunk 量子化＋BF16 解放

- **対象ファイル**: `engine/src/core/weights.cpp`, `engine/src/core/native_dense.cpp`, `engine/src/core/layer.cpp`, `engine/src/prefill/gemm.cu`
- **変更方針**: 現行 `native_dense.cpp:71-84` で `STRATA_HC_Q8`（HC 射影の Q8_0 化）は既に `gfx1101` で既定 ON かつ大型射影は GGUF 側で量子化済み。残存 BF16 テンソル（`ssm_alpha`/`ssm_beta`, indexer, `ple_key`/`ple_val` 等。**ルータ `ffn_gate_inp` 40 MiB と norm は除外**）を `STRATA_DENSE_Q8_G32=1`（既定 OFF）でロード時 Q8_G32 化＋BF16 解放する。
- **期待効果（根拠）**: Inkling（BF16 trunk 820 MiB → 435 MiB、decode +24.2%）と異なり、`q4_lite` 現行 GGUF の残存 BF16 は約 180〜350 MiB のため **VRAM 純減 85〜165 MiB、decode +2〜+6%**。将来 BF16 比率が高い重みへ差し替えた際に効果が拡大。
- **リスク / 検証方法 / 難易度**: `ssm_alpha`/`ssm_beta` の長文脈精度低下に備えスキップ用サブスイッチ併設。ΔKLD ≤ 0.001・64K/128K needle テスト。**難易度: M**。

---

### タスク 3（Decode）: wave32 split-KV の QSA decode attention 適用（32K〜256K）

- **対象ファイル**: `engine/src/kernels/cuda/qsa_decode_attn.cu`, `engine/src/kernels/cuda/native_qsa_indexer.cu`
- **変更方針**: `q4_lite` は `n_head_kv=2, G=8, idx_top_k=2048` であり、現行 `CHUNK=64` は 64 blocks（60 CU に対し 1.07 blocks/CU）で遅延隠蔽が薄い。まず既存 `STRATA_ATTN_PRE75=1` を A/B 計測し、必要に応じて `STRATA_QSA_WAVE32_SPLITKV=1`（既定 OFF）で **`CHUNK=32`（128 blocks = 2.13 blocks/CU）・4 wave・DPP reduce** 版を追加。なお 32K〜256K で線形増加するのは attention（20.6 MiB/tok 固定）ではなく **indexer スコア走査（`max_blocks = ctx/4`）** 側。
- **期待効果（根拠）**: attention 単体 1.3〜1.8×、E2E decode **+1〜+3%**（全 10 層 DRAM 下限 0.033 ms/tok）。
- **リスク / 検証方法 / 難易度**: 中間バッファ ~2 MiB 増。`qsa_parity` + 32K/128K/256K A/B 計測。**難易度: S〜M**。

---

### タスク 4（Decode）: HIP グラフ捕捉による B=1 decode 起動オーバーヘッド削減

- **対象ファイル**: `engine/src/core/graph.cpp`, `engine/src/core/session.cpp`, `engine/src/core/verify.cpp`, `engine/include/strata/core/host_graph_launch.hpp`
- **変更方針**: 既存の `TokenGraph` / `Verifier` グラフを前提に、Windows HIP 上で未捕捉のまま残っているステップ末尾処理（sampler / commit 橋渡し / 次ステップ staging）を `STRATA_HIP_FUSED_STEP_GRAPH=1`（既定 OFF）で固定アドレス mapped バッファ経由で統合。`HostGraphLaunch`（スレッド分離）＋`wait_ms`（`hipEventQuery` フラッシュ）で WDDM 固着を防止。
- **期待効果（根拠）**: Windows WDDM 提出コスト 10〜22 µs/call（`graph.hpp` 実測）。既存グラフ有効時は **+1〜+3.5%**、もし層単位 80 グラフへ落ちていた場合は **+5〜+9%**。
- **リスク / 検証方法 / 難易度**: バッファ再確保時の固定アドレス違反防止。完全 bit 一致＋1,000 tok 連続生成で TDR ゼロ確認。**難易度: M**。

---

### タスク 5（Prefill）: WMMA prefill GEMM の `q4_lite` 適合（`hy4flash/skwmma.hip.h` 設計の逆輸入）

- **対象ファイル**: `engine/src/prefill/wmma_gemm.cu`, `engine/src/prefill/gemm.cu`
- **現行 `STRATA_WMMA_GEMM=1` との差分と変更方針**:
  - 現行 `wmma_gemm.cu` は `64T×64N×16K`（`W` のみ 4 KB LDS、`X` は毎回グローバル読込、`K=16` ごとにバリア）。
  - 兄弟エンジン `engine/src/hy4flash/run/skwmma.hip.h:283, 409, 854, 1157` で実績のある RDNA3 最強設計を `STRATA_WMMA_GEMM_V2=1`（既定 OFF）として逆輸入:
    1. **低 LDS 17.4 KB タイル（`64-row × BK=128`, `ws[64][136]`）**: RX 7800 XT の 64 KB LDS に **2〜3 WG/CU 同時常駐**。
    2. **A (`X`) の 4-step レジスタリング・プリフェッチ**: LDS を使わず 8 連続 WMMA ステップを 1 バリアで実行。
    3. **`dequant-once + pure FP16 WMMA` ルール**: `M >= 256` かつ重み ≤ 48 MiB でビット展開重複をゼロ化（量子化非依存）。
- **期待効果（根拠）**: AMD ROCm Blog の RDNA3 FP16 GEMM 最適化実測および `skwmma.hip.h` の 2–3 WG/CU 化より、現行 `wmma_gemm` 比 **prefill +10〜+25%**（量子化非依存の Phase 1）。将来、正式重み 1 形式特化の 16-elem 直展開（Inkling `b76a54224` 実測 +60.7%）を載せればさらに上積み可能。
- **リスク / 検証方法 / 難易度**: VGPR スピル監視（`-Rpass-analysis=kernel-resource-usage`）。`pf_wmma_parity` + 4K/16K prefill + KLD ≤ 0.006。**難易度: M**。

---

### タスク 6（Prefill）: QSA indexer + attention の prefill 融合設計

- **対象ファイル**: `engine/src/kernels/cuda/qsa_prompt_attn.cu`, `engine/src/kernels/cuda/native_qsa_indexer.cu`, `engine/src/prefill/prefill.cpp`
- **変更方針**: 新規 `STRATA_QSA_PREFILL_FUSE_GFX11=1`（既定 OFF）で、(A) `qsa_prompt_attn.cu` の RDNA4 WMMA + 出力ゲート融合を `gfx11` 重複フラグメント配置＋`G=8` へ適合、(B) `indexer_score` + `top-k selection` を単一カーネル融合し 256K 文脈時のスコア行列 DRAM 往復（10 層 × 4K で約 21.5 GB）を撤廃。attention 本体は 64 KB LDS 制限を守るため分離維持。
- **期待効果（根拠）**: RX 9070 XT での `STRATA_HIP_WMMA=1` 実測（4K +68.7% on Flash-Next）および帯域計算より、4K–16K prefill **+5〜+12%**、128K–256K 長文脈 prefill **+5〜+10%**。
- **リスク / 検証方法 / 難易度**: `gfx11` フラグメント配置ミス防止。`qsa_prompt_attn_parity` + `qsa_topk_parity` + 128K needle。**難易度: L**。

---

### タスク 7（Prefill — 第 2 次調査で改訂）: GDN 30 層 chunked prefill の `gfx1101` 64-block 化＋FP16 `h` 融合

- **対象ファイル**: `engine/src/prefill/kernels.cu`（`gdn_wmma_prep_kernel`, `gdn_wmma_scan_kernel`, `gdn_rec_wmma`, `gdn_fused_impl`）
- **裏取り結果**: `gdn_chunk.cu` は Volta 専用で HIP 未実装だが、**`kernels.cu:1873-2239` に `gfx1101` 向け 16-tok WMMA chunked GDN が既に実装済み**。ただし `gfx11` では既定 OFF であり、さらに `gdn_wmma_scan_kernel<<<HV, 256>>>` が `q4_lite` (`HV=32`) では **60 CU 中 32 CU（53.3%）しか使わず 28 CU が遊休** している。
- **パッチ粒度変更方針**:
  1. **Step 0（即効）**: 既存 `STRATA_GDN_CHUNKED=1` をそのまま 4K/16K で A/B＋KLD 計測。
  2. **Step 1（`STRATA_GDN_CHUNKED_SPLIT=1`, 既定 OFF）**: `gdn_wmma_scan_split_kernel`（値列 128 を 2 分割・128 threads/block・LDS ~15.5 KB）を `dim3(HV, 2)` = **64 blocks（60 CU 全稼働）** で起動し、出力 norm は後続 `gdn_out_norm_loop_kernel<true>` へ渡す。
  3. **Step 2（`STRATA_GDN_FUSE_GFX11=1`, 既定 OFF）**: `gdn_wmma12.inc` の `gdn_conv_l2_h16_kernel`（WMMA 非依存）を `gfx11` でも解放し、`h` バッファの DRAM 往復を半減。
- **期待効果（根拠）**: `kernels.cu:1894` の R9700 実測（4K +3.5〜3.9% / 32K +6.1〜10.1%）＋ CU 稼働率 1.88 倍化＋`h` 帯域半減により **4K +5〜+10% / 16K +8〜+14%**。
- **リスク / 検証方法 / 難易度**: FP16 丸めによる KLD 確認（`tests/hip/gdn_chunked.cpp` + `kl_logits.py`）。**難易度: S（Step 0）/ M（Step 1–2）**。

---

### タスク 8（メモリ・KV — 見送り判定）: FP8 KV 保存の QSA 10 層への移植

- **VRAM・帯域見積もり（`q4_lite` QSA 10 層・2 KV heads・`head_dim=256`）**:

| コンテキスト長 | FP16 KV | INT8 KV（現行） | FP8 E4M3 KV | INT8 比削減 |
| :--- | ---: | ---: | ---: | ---: |
| **32K** | 640.0 MiB | **330.0 MiB** | 322.5 MiB | **-7.5 MiB (-2.3%)** |
| **128K** | 2.50 GiB | **1.29 GiB** | 1.26 GiB | **-30.0 MiB (-2.3%)** |
| **256K** | 5.00 GiB | **2.58 GiB** | 2.52 GiB | **-60.0 MiB (-2.3%)** |

- **判定: やるべきでない（見送り）**。対 INT8 で VRAM・帯域ともわずか 2.3% しか減らず、RDNA3 (`gfx1101`) には FP8 ハードウェア命令が無いため `s_e4m3[256]` LDS LUT 復元で逆に演算・LDS 負荷が増える。INT8 で KLD が許容不能な場合のみ再検討。

---

### タスク 9（メモリ・KV — 最優先実装）: Hot-expert 頻度ベース常駐＋リクエスト間安全適応

- **対象ファイル**: `terminal/tools/make_profile.py`, `terminal/tools/make_profile_mix.py`, `engine/src/program/generate.cpp`
- **パッチ粒度変更方針**:
  1. **必須バグ修正**: `make_profile.py:30` の `N_LAYER = 48` ハードコードを解除し、`make_profile.py` / `make_profile_mix.py` の全関数に `--n-layer`（既定 48）を追加。
  2. **頻度プロファイル生成**: `collect_profile_traces.py --mode routing` で日本語・コード・英語均等コーパス（45〜60 本）から `--dump-routing` 採取 → `make_profile_mix.py --n-layer 40 --n-expert 256` で `expert-profile-q4lite-freq.bin` を生成（完全量子化非依存）。
  3. **Windows HIP 安全オンライン適応（`STRATA_ADAPT_BETWEEN_REQ=1`, 既定 OFF）**: `win_hip_risky.hpp` で禁止された `--adapt-async 1` を使わず、**リクエスト完了後（GPU アイドル同期後）にのみ `heat` 上位最大 64 スロット（`STRATA_ADAPT_BETWEEN_SWAPS`）を同期スワップ＋`--expert-profile-save` 永続化**。
- **期待効果（根拠）**: `expert_cache.hpp:13` 実測（16.7% カバーで 0.4864→0.6447、-4 ms/tok）。`q4_lite` の 70.06% カバー域ではヒット率 **70% → 85〜93%**、CPU ミス 50〜75% 減 → **自然文 decode +10〜+18%（約 63〜68 tok/s）**。
- **合否基準**: hold-out ヒット率 ≥ 82%、ΔKLD ≤ 0.0005、decode +8% 以上、50 リクエスト連続で TDR ゼロ。**難易度: S（プロファイル）/ M（リクエスト間適応）**。

---

### タスク 10（メモリ・KV — 最優先実装）: PLE テーブル SSD 直読みオーバーラップ改善

- **対象ファイル**: `engine/src/prefill/prefill.cpp`（295, 2614, 4335, 4390–4590 行付近）
- **パッチ粒度変更方針**: 既存ダブルバッファでチャンク 1 以降は隠蔽済みだが、**チャンク 0 の 4K 読込（~450 ms）がレイヤー 0（~50 ms）の後ろに約 400 ms 露出**している。
  1. `STRATA_PLE_WARM_CHUNK=<512|1024>`（既定 0 = OFF）: チャンクループを可変刻み `c0 += T` 化し、先頭チャンクのみ 512/1024 tok に縮小してチャンク 0 待ちを 56〜110 ms へ圧縮、チャンク 1（4K）を残り 39 層の裏へ隠蔽。
  2. `STRATA_PLE_PREISSUE=1`（既定 OFF）: `ple_next = std::async(...)` を `embed` / `gr_broadcast` 前に前倒し。
  3. `STRATA_PLE_COPY_STREAM_GENERIC=1`（既定 OFF）: `m.ple_copy` の利用条件から `STRATA_PLE_COMPACT`（IQ4_NL 固定）依存を外し、量子化非依存のホスト展開済みバッファでも非同期 H2D 転送を可能にする。
- **期待効果（根拠）**: `prefill.cpp:4528` 実測コメント（0.4 s 露出）＋ 100k rows/s より、**4K TTFT/prefill +12〜+17%（約 2,300〜2,400 tok/s）**、16K +3.5〜+4.5%。
- **合否基準**: 既定 OFF と **完全 bit 一致（ΔKLD = 0）**、冷キャッシュ 4K で `stats_.ms_ple` 半減かつ TTFT -150 ms 以上。**難易度: S**。

---

## 4. ハードウェア・OS・ビルド・上級マイクロアーキテクチャ特化（RX 7800 XT + Ryzen 7 9700X）

### A. OS / BIOS / ドライバ設定（すべてコード改修ゼロ・即効）
1. **Windows Large Pages（2 MB ページ）有効化**: `terminal/tools/windows/enable_large_pages.ps1` を管理者実行＋再サインイン → 23.88 GB エキスパートアリーナの **TLB ミスを 1/512** に削減。
2. **Headless RX 7800 XT 特権 1（`--vram-reserve-mib 192〜256`）**: 画面出力を 9700X iGPU に逃がしているため、DWM 消費がほぼゼロ。256〜320 MiB 浮かすだけで **ExpertCache +180〜230 slots（+1.8〜2.2 pt）即増**。
3. **Headless RX 7800 XT 特権 2（WDDM `TdrDelay=10`）**: レジストリ `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers` の `TdrDelay` を 2 秒→10 秒へ安全に延長し、16K 単一チャンク prefill 等のタイムアウトを根絶。
4. **Ryzen 7 9700X の「88W PPT 壁」解除（BIOS）**: 定格 65W TDP（実測 88W 上限）では AVX-512 全コア稼働時に 4.99 GHz へ垂れる。**105W TDP モード**（または PBO PPT 120–142W + Curve Optimizer Negative -20〜-25）で 5.3〜5.4 GHz を維持し CPU ミス処理 **+6〜+10%**。
5. **RX 7800 XT Adrenalin 最適化**: VRAM OC（19.5 → 20.5〜21.0 Gbps、帯域 **624 → 656–672 GB/s [+5〜+7.7%]**）＋コアアンダーボルト＋電力制限 +15%。B=1 decode は帯域律速のため直結。
6. **BIOS: DDR5-5600 EXPO + UCLK=MCLK 1:1 + FCLK 2000–2133 MHz & Resizable BAR (SAM) 有効化**: CPU ミス帯域と PCIe H2D 転送を最大化。
7. **NVMe (`K:`) 省電力ストール完全封殺**: `STRATA_SSD_KEEPALIVE` + Windows 電源プランの Primary NVMe Idle Timeout 無効化で 50〜150 ms 復帰ストールを根絶。
8. **9700X 物理コア固定（SMT 競合回避）**: 単一 CCD 8 コアのうち Core 0 をホスト、Core 1–7 の 6〜7 物理コアを CPU プールに固定（`--pool-affinity`）。
9. **PLE Row Cache 増量 & 会話キャッシュ**: RAM 31.19 GB の余剰 5–7 GB を活かし PLE Row Cache を 2M–4M 行（~190–380 MiB）へ増量＋`STRATA_CACHE_MESSAGE_BOUNDARY=1`。

### B. あなた専用ビルド ＆ マイクロアーキテクチャ上級改修
10. **単一環境ローカルビルド**: `build_windows.bat` の `-DSTRATA_PORTABLE=ON`・10 アーキ全部入りを止め、**`STRATA_HIP_ARCHS=gfx1101`・`-DSTRATA_PORTABLE=OFF`・`-march=znver5`・`-DSTRATA_NO_VISION=1`・`-DSTRATA_NO_SPLIT=1`** でビルド。併せて `llvm-objdump` で `iq_avx512.cpp` / `kq_avx512.cpp` に `vpdpbusd`（zmm）が確実に発行されていることを監査。`-mcumode` と `--offload-arch=gfx1101:xnack-` の A/B 検証も実施。
11. **`gfx1101` 統合 `hipBLASLt` チューニングテーブル作成**: `terminal/tools/hip/` に欠落している `gfx1101`（60 CU）専用テーブルを `tune_hipblaslt` で実機作成（`q4_lite` + `flash_next` + `q4_mid` の全代表形状を 1 枚に収録）。
12. **`vhead_bitplane.cu`（厳密 2 段階ビットプレーン `lm_head`）の `gfx1101` WMMA 移植**: 語彙 248,320 の `lm_head`（417–541 MiB/tok）を上位 4-bit プレーン走査（`wmma_i32_16x16x16_iu8_w32`）＋ Cauchy-Schwarz 上界（62 KB = L2/Infinity Cache 100% 常駐）で **100% 厳密一致のまま半分の帯域で計算**（**-0.4〜-0.8 ms/tok、E2E decode +2.5〜+5%**、難易度 L）。
13. **64 MB Infinity Cache 保護（`__builtin_nontemporal_load` MoE 移植＋`STRATA_L2_PF` 独立化）**: 1 回読み切りの MoE 重みロードに非テンポラルロード（`rdna_gr.cu` で実績あり）を適用し、ホットな QSA KV（20.6 MiB）と活性化を 64 MB Infinity Cache に温存。`verify.cpp:2837` の L2 プリフェッチを `STRATA_SH_STREAM` 非依存で有効化。
14. **`STRATA_HC_PERSIST=1` の 60 CU 適合**: `fused_gr.cu:5293` の 80 ブロック固定を `60`（1 CU/block）へパラメータ化し、80 回/token の HC read を 1-kernel 永続化。
15. **起動ロード並列化・ツール効率化**: `expert_source.cpp:4752` の 6 スレッド上限を 8 スレッド化＋Windows `PrefetchVirtualMemory()`、`qwen4_split_gguf.py` の 64 MiB ストリーミング書出し＋`--mtp-out` 同時抽出。

---

## 5. 将来の派生モデル横断最適化（`q4_mid` 122B / `Qwen3.6` / `Hy4-Flash` / Vision）

1. **大型派生モデル（100B–220B 級）向け 3-Tier NVMe ストリーミング**: 31.19 GB RAM を超える `q4_mid`（122B）や `Flash-Next`（4-bit）では、既存の `moe_wave_plan.hpp`（`pe128` + Order A）、`router_lookahead_v2.hpp`（L+1/L+2 2 層先読み）、`STRATA_COLD_OVERLAP=1`、`STRATA_IO_PF_THREADS=8`、Direct I/O を組み合わせて「VRAM 10 GB → DDR5 20 GB → NVMe `K:`」の 3 階層を回す。
2. **`Qwen3.6-35B-A3B`（`q36_engine.cu`）との相互移植**: (a) `q36_engine.cu:2003` で `gfx12` 限定になっている `STRATA_PF_FUSED=1` を `gfx1101` へ解放、(b) `q36_engine.cu:1687` の **GDN 状態リングチェックポイント（`STRATA_Q36_CKPT_N`）** を `qwen4exp` 側へ逆移植し、エージェント編集時の途中再開を瞬時化（FP16 化で 32 MiB/ckpt）。
3. **量子化特化カーネルの解禁（正式重み確定後）**: `STRATA_EXPERT_NIBBLE` の HIP 移植（4-bit 系重み）、正式重みの主要 1 形式に特化した 16-elem 直展開 WMMA（Inkling `b76a54224` 方式）、および `STRATA_PF_FUSED_KQ=1` / `STRATA_PF_Q8D_F16=1`（UD-Q4_K_M / UD-IQ4_XS 差し替え時）。
4. **将来の Vision（マルチモーダル）有効化**: `strata-vision-hip.exe` を `gfx1101` 単一ターゲットでビルドし、画像入力時のみオンデマンド起動→即解放する運用でメイン LLM の ExpertCache スロットを死守。

---

## 6. 最終統合ロードマップ（推奨実行順）

| フェーズ | 実施項目 | 期待効果の目安 | リスク |
| :--- | :--- | :--- | :---: |
| **Phase 0（初日・コード変更ゼロ）** | (1) `kl_logits.py` でベースライン KLD 確定<br>(2) OS/BIOS 設定（Large Pages, 9700X 105W, RX 7800 XT VRAM OC, `TdrDelay=10`, `--vram-reserve-mib 256`, NVMe 省電力 OFF）<br>(3) 既存スイッチ一括 1 変数 A/B（**`STRATA_MEGAKERNEL=1`**, **`STRATA_RDNA_KQ_ALL=1`**, **`STRATA_NORM_ROPE=1`**, `STRATA_VERIFY_DEVICE_HITS=1`, `STRATA_FUSE_WAIT=1`, `STRATA_FUSE_HITS=1`, `STRATA_GDN_CHUNKED=1`, `STRATA_PLE_COMPACT=1`+`COPY_STREAM=1`, `STRATA_ROW_PF_HINT=0`） | Decode **+10〜+25%**<br>Prefill **+5〜+15%** | 極低 |
| **Wave 1（最優先・小パッチ）** | (1) **サイレント脱落修正**: `rdna_gr.cu:28` + `iq_kernels.cu`（`2560/640` → 全幾何解放）+ `native_mmvq.cu`（600 grid）<br>(2) **T9**: `make_profile.py` 40 層対応＋頻度プロファイル生成<br>(3) **T10**: PLE チャンク 0 マイクロチャンク＋Pre-issue<br>(4) **専用ビルド**: `gfx1101` 単一 + `-march=znver5` + `gfx1101` hipBLASLt テーブル | Decode **+25〜+45%**（自然文 **70–85 tok/s** 圏）<br>4K Prefill **+15〜+25%** | 低 |
| **Wave 2（Prefill 刷新）** | (1) **T7 改訂**: `gdn_wmma_scan_split_kernel`（64-block 化）＋`gfx11` FP16 `h` 融合<br>(2) **T5**: `skwmma.hip.h` 流の 17.4 KB LDS + 4-step レジスタリング WMMA v2 逆輸入<br>(3) **T6**: QSA `gfx11` WMMA prompt attn + indexer/select 融合 | 4K/16K Prefill **3,000+ tok/s** 圏 | 中 |
| **Wave 3（Decode 天井突破）** | (1) **T1**: ネイティブ MTP `hc_head` 配線（`--mtp-q4`, 最大 $d=2$ + 動的打ち切り）<br>(2) **T9 拡張**: `STRATA_ADAPT_BETWEEN_REQ=1`（リクエスト間同期適応）<br>(3) **Infinity Cache 保護（`nt_moe` 移植）＋ `vhead_bitplane` `gfx1101` 移植** | コード Decode **90〜110+ tok/s** 圏<br>日本語 Decode **75〜90+ tok/s** 圏 | 中–高 |
| **Wave 4（将来モデル・任意）** | 3-Tier NVMe チューニング（122B+ 級）、GDN リングチェックポイント逆移植、正式重み確定後の量子化特化カーネル、`STRATA_ROUTE_TAIL_SKIP` / `STRATA_KVA` | 大型派生モデル対応・超長文脈高速化 | 低–中 |
| **見送り（やらない）** | **T8（FP8 KV 保存）**（対 INT8 で -2.3% かつ RDNA3 に FP8 命令なし）、Windows HIP の `--adapt-async 1` / `STRATA_ADAPT_OVERLAP=1`（WDDM TDR 既知障害） | — | — |

---

## 7. クロスアーキテクチャ差分発掘：他アーキ（NVIDIA CUDA / RDNA4 等）にあって RDNA3 (`gfx1101`) に欠けていた最適化

`nv_defaults.cpp`・`gfx12_extra.hpp`・および `#if !defined(__HIPCC__)` で HIP 除外されている全最適化を横断監査した結果、**RDNA3 (`gfx1101`) だけに抜けていた 8 つの強力な最適化** を追加発掘した。

### A. コード変更ゼロで今すぐ `gfx1101` で試せる他アーキ既定スイッチ（5 項目）

1. **`STRATA_ADAPT_FETCH=2`（16 GB VRAM カード専用の革命的機能 — `nv_defaults.cpp:130-134`）**
   - **他アーキでの実績**: 16 GB 以下の NVIDIA カード（RTX 5060 Ti 16GB / 4080 16GB 等）で既定 ON。PCIe 共有枠で転送したミスエキスパートをそのまま VRAM ExpertCache へ自動昇格させる機構。BW-9 実測（UD-Q4_K_XL, 16 GB カード）で **ExpertCache ヒット率 54.4% → 62.0%、decode +4%〜+43%（中央値 +8.7%〜+32.5%）** を記録。
   - **`gfx1101` での適用**: 16 GB VRAM の RX 7800 XT にそのまま刺さる（単一カード運用）。`STRATA_VERIFY_DEVICE_HITS=1`（`--pcie-frac 0` 前提）とは排他のため、**「`STRATA_ADAPT_FETCH=2`（`--pcie-frac` 有効）」vs「`STRATA_VERIFY_DEVICE_HITS=1`（`--pcie-frac 0`）」の 2 択を実機 A/B 比較** すべき。
2. **`STRATA_PREFILL_CPU_SHARE_MAX=6144` + `STRATA_PREFILL_CPU_SHARE_NT=32`（`nv_defaults.cpp:77, 99-100`）**
   - **他アーキでの実績**: NVIDIA Ada/Blackwell では CPU prefill 共有上限を `6,144` トークンに設定し、RTX 4090 実測で **3K follow-up TTFT -26%** を記録。
   - **`gfx1101` での適用**: `gfx11_extra.hpp:124` では上限が `3,072` トークンに抑えられているが、本環境の CPU は **Zen 5 ネイティブ 512-bit AVX-512（Ryzen 7 9700X）** であり CPU 共有能力が極めて高い。上限を `6144` へ引き上げて実測する価値が大きい。
3. **`--lookup-max-t 12`（`engine/include/strata/core/lookup_default.hpp:1-25`）**
   - **他アーキでの実績**: CUDA serve では既定 `12`（コード編集・コピー多用箇所で最大 12 トークン一括検証）だが、HIP では既定 `0`（`--spec 2` 止まり）に制限されている。
   - **`gfx1101` での適用**: 明示的に `--lookup-max-t 8` または `12` を渡すだけで、MTP 配線前でもコード編集・反復スパンの decode 速度を大きく引き上げられる（追加グラフ 1 サイズあたり VRAM 20〜35 MiB）。
4. **`STRATA_SPEC_COST=1`（実測コスト連動の動的投機窓制御 — `nv_defaults.cpp`）**
   - **他アーキでの実績**: NVIDIA で既定採用されている実測時間ベースの投機長自動調整。受理率が低い日本語区間では深追いを止め、高受理率のコード区間だけ窓を伸ばす。
   - **`gfx1101` での適用**: 現行 `--spec 2` および将来の MTP（T1）の双方で、日本語・コード混在時の平均速度を底上げできる。
5. **CUDA 既定 ON・`gfx11_extra.hpp` 未掲載の軽量スイッチ群（`nv_defaults.cpp`）**
   - **`STRATA_GU_SWIGLU=1`**: gate/up + SwiGLU 融合。
   - **`STRATA_TOPK_SAMPLE=1`**: top-k サンプリング高速化。
   - **`STRATA_SCORES_HALVE=1` / `STRATA_SCORES_THREAD=1` / `STRATA_SELECT_LONG=1`**: 32K〜256K 長文脈 QSA インデクサ・選択の高速化。
   - **`STRATA_SIDE_MIXER=1` / `STRATA_DEQUANT_SIDE=1`**: ミキサーおよびデクオンタイズの別ストリーム並列実行（※Windows WDDM でのマルチストリーム提出コストと要 A/B）。

### B. CUDA 専用（`#if !defined(__HIPCC__)`）で HIP 未実装だが `gfx1101` へ移植価値が高いカーネル（2 項目）

6. **`dense_i8_tc.cu`（全 10 形式対応 INT8 Tensor Core Dense GEMM）の `gfx1101` INT8 WMMA 移植**
   - **対象ファイル**: `engine/src/kernels/cuda/dense_i8_tc.cu:1-49`
   - **内容**: NVIDIA `sm_75+` 専用で実装されている clean-room MIT カーネル。**`Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ4_NL, IQ3_S, IQ4_XS` の全 10 形式** に対応し、`dense_i8_tc_mmvq`（decode/verify）と `dense_i8_tc_prefill`（64×64 INT8 タイルで GGUF ブロックを直接読み込み、**FP16 重み展開の DRAM 往復を完全撤廃**）を提供する。
   - **`gfx1101` 移植性**: RX 7800 XT には `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` があるため移植可能。単一量子化に依存せず **全 10 形式の dense 射影（QKV/O/GDN）を一挙に高速化** できる（難易度: L）。
7. **`native_mmvq_il_pf_kernel`（インターリーブ Q8_1 プリフェッチ MMVQ）の HIP 移植**
   - **対象ファイル**: `engine/src/kernels/cuda/native_mmvq.cu:688, 1745`
   - **内容**: CUDA 専用に実装された、Q8_1 活性化ロードと重みプリフェッチをインターリーブする高帯域 decode MMVQ。`gfx1101` の wave32 `sdot4` ループへ移植することで、dense 射影のメモリ帯域実効効率を引き上げられる（難易度: M）。

### C. ROCm 10.2.0（Windows HIP ビルド）固有の重要知見（Web 確認済み）

8. **ROCm 10.2.0 のストリーム優先度無効化と HIP Graph 高速化**
   - AMD ROCm 10.2.0 リリースノート（`build_windows.bat` が使用する `10.2.0a20260930` 世代）において、**「Stream priority is now disabled（優先度付きストリームは既知のキュー問題回避のため無効化）」** と明記されている。したがって、§2 の `STRATA_COPY_HIP_PRIO=1` は ROCm 10.2.0 上では実質ノーオペレーションとなる（検証優先度を下げてよい）。
   - 一方で ROCm 10.2.0 は **HIP Graph の実行・更新スケーラビリティ（二乗時間コストの排除）を大幅最適化** しているため、`STRATA_MEGAKERNEL=1` および T4（HIP グラフ捕捉）の恩恵が従来 ROCm よりさらに大きく出る環境になっている。


## 8. 最終追加発掘：`hip_unsloth` RDNA3 専用カーネル群・未掲載 CUDA 既定スイッチ・小チャンク MoE 最適化

さらに `engine/src/kernels/hip/` 配下の RDNA3 専用カーネル、`nv_defaults.cpp` と `gfx11_extra.hpp` の残余差分、および `ink_*`（読み取り専用参照）の先進設計を再走査した結果、**9 件の追加最適化候補** を新たに発掘した。

### A. コード変更ゼロで即テストできる未掲載スイッチ群（6 項目）

1. **`STRATA_EXP_MODE=8` ＋ `STRATA_GFX11_EXP8=1` / `STRATA_HIP_EXP8=1`（`iq_kernels.cu:5883-5885, 6765` / `nv_defaults.cpp:70, 92, 117`）**
   - **発見内容**: 融合 MoE 経路 `EXP_MODE=8`（gate+up+SwiGLU+`q8_1` 融合）は `#if 1` で全 HIP アーキテクチャ向けにビルド済みであるにもかかわらず、HIP 側の既定値が `gfx906` 以外で `0` のまま放置されている（NVIDIA Volta/Ampere/Ada/Blackwell では既定 `8`）。
   - **期待効果と適用**: `STRATA_EXP_MODE=8` を `STRATA_GFX11_EXP8=1`（または `STRATA_HIP_EXP8=1`）と併用することで、`gfx1101` 上の MoE decode における中間バッファ DRAM 往復とカーネル起動回数を削減できる。現行重み・差し替え重みの双方で A/B 必須。
2. **`STRATA_QSA_ROWS=1`（`qsa_select.cu:1067, 2203` / `nv_defaults.cpp:57, 88`）**
   - **発見内容**: クエリ数 $NQ \le 4$（decode / verify 窓）に特化した `block_scores_rows_kernel` を有効化するスイッチ。NVIDIA では既定 ON・ビット完全一致だが `gfx11_extra.hpp` から漏れている。
   - **期待効果と適用**: 32K〜256K 長文脈時の QSA 10 層インデクサ計算のレイテンシをノーリスクで短縮できる。
3. **`STRATA_Q80_ROWS1=1`（`native_mmvq.cu:1363, 1401` / `nv_defaults.cpp:69, 91, 115`）**
   - **発見内容**: 1-row `Q8_0` decode GEMV カーネル。小〜中規模の射影行列で Occupancy を引き上げる設計で NVIDIA では既定 ON、`gfx11_extra.hpp` 未掲載。
   - **期待効果と適用**: `q4_lite` の `n_embd=2048` 帯やルータ・GR・`Q8_0` 量子化テンソル（および T2 の `Q8_G32` 周辺）の decode 帯域効率改善が見込める。
4. **`STRATA_GR_NORM_FAST=1` ＆ `STRATA_GR_Q8_DOWN_MODE=2` / `STRATA_GR_Q8_UP_MODE=2`（`fused_gr.cu:1533, 1548, 3996, 4006` / `nv_defaults.cpp:147, 156, 158`）**
   - **発見内容**: CUDA 側で既定採用されている高速 GR 正規化経路および Q8 Hyper-Connection（`hc=4, hc_lr=256`）の down/up 最適化バリアント。HIP ではオプトインのまま未評価。
   - **期待効果と適用**: 40 層すべてを通過する GR オーバーヘッドを微細に削る（要 KLD 確認）。
5. **`STRATA_SPEC_PROB=1` ＋ `STRATA_SPEC_COUPLED=1`（`--coupled-draft`）（`mtp.cpp:782, 844`, `sampler.cu:884`, `generate.cpp:1478`）**
   - **発見内容**: 温度 $> 0$ のサンプリング時に、分布を一切歪めずに投機ドラフトを受理する確率的検証＋結合サンプリング機構。
   - **期待効果と適用**: Qwen4-35B-A3B の実用設定（Thinking `temp=1.0, top_p=0.95` / Non-thinking `temp=0.7, top_p=0.80`）で T1（ネイティブ MTP）を動かした際、greedy 検証より高い実効受理率を維持できる必須スイッチ。
6. **`STRATA_DEFERRED_REGISTER=1`（`engine/src/core/expert_source.cpp:6817`）**
   - **発見内容**: Windows 環境（WDDM）向けに実装されたホスト側エキスパートアリーナの遅延ピン留め・登録機構（Windows RTX 5070 で検証済み）。
   - **期待効果と適用**: 31.19 GB RAM 環境での起動時ロード時間短縮と、WDDM メモリピン競合の緩和に寄与する。

### B. すでに実装済みだが `q4_lite` で未活用の RDNA3 専用カーネル群（2 項目）

7. **`hip_unsloth_wmma.cu`（`engine/src/kernels/hip/hip_unsloth_wmma.cu`）**
   - **内容**: `gfx1100..1151`（RDNA3）および `gfx1200/1201`（RDNA4）向けに書き下ろされた clean-room AMD Wave32 WMMA カーネル群。以下を内包する：
     - Dense FP16/BF16 WMMA（`16×16` 1-wave、`64×64` 4-wave、**`128×128 BK=64` 8-wave レジスタプリフェッチ＋grouped-tile**）
     - INT8 WMMA `Q8_0 × Q8_1` verify GEMM（$T = 1\text{–}16$）
     - **7 つの Unsloth 量子化形式（`Q4_K=12, Q5_K=13, Q6_K=14, Q8_0=8, IQ4_XS=23, IQ3_XXS=18, NVFP4=40`）からの直接 LDS FP16 展開＋Wave32 WMMA prefill GEMM**
   - **活用意義**: 現行の仮重み（`UD-IQ3_S`）から正式重み（`UD-Q4_K_M` / `UD-IQ4_XS` / `Q5_K` / `Q6_K` 等）へ差し替えた瞬間に、単一量子化に縛られず **7 形式まとめて RDNA3 ネイティブ WMMA prefill** の恩恵を受けられる。また `128×128 BK=64` grouped-tile は `STRATA_WMMA_GEMM=1` のさらなる高速化ベンチマーク比較対象として極めて有望。
8. **`hip_unsloth_dp4a.cu`（`engine/src/kernels/hip/hip_unsloth_dp4a.cu`）**
   - **内容**: 上記と同じ 7 形式に対する clean-room AMD Wave32 DP4A decode GEMV、融合 `EXP_MODE=8`（gate+up+SwiGLU+`q8_1`）、および `HipSplit<TY>`（decode-once 最適化）を用いた LDS ステージング down カーネル。
   - **活用意義**: `UD-IQ3_S` 以外の形式へ移行した後、および混在量子化（Unsloth Dynamic Quant）の `Q4_K` / `Q5_K` / `Q6_K` / `IQ4_XS` テンソルで `gfx1101` の decode 帯域を最大限引き出す受け皿になる。

### C. Inkling HIP からの設計逆輸入アイデア（`ink_*` は無改変・参照専用）

9. **小チャンク prefill 専用 MoE トップアップタイル＋将来の外れ値保護 4-bit dense trunk**
   - **小チャンク MoE トップアップタイル（参照元: `ink_hip_moe_topup.hip.h`、難易度: M）**: 通常の `BM=128` prefill タイルは、実利用で最も多い **マルチターン会話・エージェント追加入力（$64 \le B \le 256$ トークン）** において 8 wave 中 6 wave が遊休化してしまう。`ink_hip_moe_topup.hip.h` の **`BM=32, BN=128` 8-wave column-split** 設計を `qwen4exp` 側の prefill（`moe_fused_iq.cu` / `moe_p1a.cu`）へ新設すれば、長文 4K/16K だけでなく日常の短い追加入力 TTFT も大幅に改善できる。
   - **Top-16 外れ値チャネル BF16 保護＋4-bit E2M1（SF4）dense trunk 圧縮（参照元: `ink_hip_strixhalo_megakernel.hip.h`、難易度: L・将来研究枠）**: dense trunk の占有 VRAM を BF16 の約 1.37 GiB から約 355 MiB へ圧縮する手法。将来的に大型派生モデル（`q4_mid` 122B 等）を RX 7800 XT の 16 GB VRAM 枠へ収めつつ ExpertCache スロットを死守するための有望な研究路線となる。


## 9. 第 3 次深掘り発掘：Zen 5 AVX-512・L3/Infinity Cache 協調プリフェッチ・HIP 未開放 CUDA 既定経路

リポジトリ全体の全 1,540 個の `STRATA_` スイッチ、`engine/src/kernels/cpu/`、`engine/src/core/`、`engine/CMakeLists.txt` を網羅的に突合し、未掲載かつ RX 7800 XT（`gfx1101` / 64 MB Infinity Cache）＋ Ryzen 7 9700X（Zen 5 / ネイティブ 512-bit AVX-512 / 32 MB L3）構成に直接効く **10 件の最適化** を新たに発掘した。

### A. コード変更ゼロで即テストできる未掲載スイッチ（7 項目）

1. **`STRATA_IQ512_FUSED_MAX=3`（または `4`）— Zen 5 ネイティブ 512-bit AVX-512 融合 IQ3_S gate+up（`native_expert.cpp:629-653`）**
   - **発見内容**: 既定 OFF（`0`）。`IQ3_XXS / IQ3_S / IQ2_S`（type `18, 21, 22`）の 2〜M トークン窓で、活性化を 1 パスで読みながら gate/up を同時加算する 512-bit AVX-512 融合カーネル（`iq512_fused_gu_rows`）。
   - **根拠と適用**: コード内実測で **Zen 4 の 2〜3 トークン窓において既定カーネル比 1.27〜1.34× 高速**。本環境は **Ryzen 7 9700X（Zen 5 フル幅 512-bit）＋ 現行 `UD-IQ3_S`（type 21）＋ `--spec 2`（2〜3 トークン窓）** であり、CPU 常駐エキスパートの最重量パスにそのまま刺さる（丸め順が変わるため KLD 確認推奨）。
2. **`STRATA_KQ512_MIN=2`（または `4`）— Zen 5 向け `Q4_K` 512-bit VNNI 閾値引き下げ（`native_expert.cpp:660-668`）**
   - **発見内容**: `Q4_K`（type 12）向け 512-bit VNNI カーネル（`kq512_gu_rows`、ビット完全一致）の起動閾値が既定 `8` トークンになっている（Intel Xeon 8352V での 2〜7 トークン低下を回避するため）。
   - **根拠と適用**: クロック低下のない Zen 5 では閾値を `2` または `4` へ下げることで、将来の正式重み（`UD-Q4_K_M` / `UD-Q4_K_XL` 等）移行時の decode 窓でも 512-bit VNNI を活用できる。また、`STRATA_IQ_PREFETCH`（`iq_avx512.cpp:50-53`、既定 `2048` B）も Zen 5 の 48 KB 12-way L1D＋1 MB L2＋Large Pages 環境で `4096` / `0` を A/B 比較する価値がある。
3. **`STRATA_L3_PF=1` ＋ `STRATA_L3_PF_TOP=4`〜`8` — GPU 演算中の次層 CPU エキスパート L3 プリフェッチ（`generate.cpp:10488-10528`, `low_vram_rules.hpp:132-140`）**
   - **発見内容**: 自動有効化条件が `VRAM <= 13 GiB` かつ `常駐率 < 50%` に限定されているため、16 GB VRAM（70% 常駐）の RX 7800 XT では既定 OFF。
   - **根拠と適用**: 各 CPU ワーカーに静的スライス（`STRATA_POOL_STATIC=1` 相当）を割り当て、GPU が現層を処理している間に次層の BF16 ルータ（`q4_lite` 40 層分で約 40 MiB）で上位非定常エキスパートを予測し、**Ryzen 7 9700X の 32 MB L3 キャッシュへ事前読み込み** する（ビット完全一致）。
4. **`STRATA_PREFILL_ROUTED_STREAM=1`（＋ `STRATA_PREFILL_ROUTED_STREAM_DEPTH=16`）— 未ルーティング・エキスパートの PCIe 転送スキップ（`routed_stream.hpp:1-75`）**
   - **発見内容**: 既定 OFF。通常のストリーム prefill ではルータ完了前に全非定常エキスパートを PCIe へ投入するため、**RTX 3090 実測で 1K トークン時 47%、2K 時 35%、8K 時 15% のエキスパートが無駄転送** されている。
   - **根拠と適用**: ルータ完了結果（`RouteGate`）を先に参照して 1 トークンも通過しないエキスパートの H2D コピーを打ち切る（ビット完全一致）。1K〜8K の日常プロンプト prefill で PCIe 帯域を直接節約できる。
5. **`STRATA_ONE_TOKEN_COMMIT=1` — HIP 側のみオプトインの 1 トークン自己コミット（`verify.cpp:553-567`）**
   - **発見内容**: CUDA ビルドでは既定 ON だが、HIP（`STRATA_USE_HIP`）では既定 OFF（`=1` で有効化）のまま残されている。
   - **根拠と適用**: 1 トークン確定時のホスト側同期・往復コストを削減する軽量クロスアーキ差分スイッチ。
6. **`--kv-grow`（`STRATA_KV_GROW=1` / HIP VMM）— 動的 KV 拡張による ExpertCache 増枠（`vmm.cpp:155-205`, `generate.cpp:826`）**
   - **発見内容**: ROCm 6+ の HIP 仮想メモリ API（`hipMemAddressReserve` / `hipMemCreate` / `hipMemMap`）を使い、KV プールを最初から最大文脈分確保せず必要量だけ段階拡張する機能（`STRATA_HIP_VMM` 既定 ON）。
   - **根拠と適用**: `--ctx 131072`〜`262144` の長文脈待機時でも、短い会話中は未使用 KV 分の VRAM を ExpertCache スロット増設へ回せる（ROCm 10.2.0 Windows 環境での `hipDeviceAttributeVirtualMemoryManagementSupported` 対応確認が前提）。
7. **`STRATA_FS_SLOTS=2`〜`4`（`ForesightSwap` ＋ `STRATA_FS_AHEAD=1`）— ルータ先読み連動の VRAM スクラッチスワップ枠（`foresight_swap.hpp:1-80`, `generate.cpp:10296-10300`）**
   - **発見内容**: 既定 OFF。ExpertCache とは別枠で層あたり 2〜4 スロットの VRAM スクラッチを確保し、ミスしたエキスパートや次層ルータ予測を別コピーストリームで先入れして次窓から GPU ヒット扱いに昇格させる機構（`STRATA_VERIFY_DEVICE_PLAN` とは排他）。
   - **根拠と適用**: `win_hip_risky.hpp` の禁止対象外であり、`STRATA_ADAPT_FETCH=2` と並ぶ 16 GB VRAM 向け動的ヒット率改善の有力候補（Windows WDDM での長文安定性は要検証）。

### B. CUDA 専用で HIP 未実装だが RX 7800 XT に極めて刺さる移植・ビルド最適化（3 項目）

8. **`STRATA_L2_PF=1`（次層 dense 重みキャッシュプリフェッチ）の `gfx1101` 64 MB Infinity Cache 向け HIP 移植（`verify.cpp:1553-1565`、難易度: M）**
   - **現状の空白**: `verify.cpp:1561` で `#if defined(STRATA_USE_HIP) constexpr bool l2pf_cuda = false;` として HIP が除外されている。
   - **RX 7800 XT 固有の強力な根拠**: RX 7800 XT はコンシューマ GPU 最大級の **64 MB Infinity Cache（MALL）** を搭載している。`q4_lite` の 1 層あたりの dense 重み（QKV/O・GDN・HC・ルータ・shared expert）は 20〜30 MiB 規模であり **1 層分が丸ごと Infinity Cache に収まる**。GPU が Ryzen 7 9700X の CPU エキスパート完了を待機している遊休時間に、別ストリームの軽量プリフェッチカーネルで層 $L+1$ の dense 重みを Infinity Cache へ先読みすれば、次層 dense 演算の実効帯域を GDDR6（624 GB/s）から Infinity Cache 帯域（約 2 TB/s 級）へ引き上げられる（ビット完全一致）。
9. **`STRATA_Q8_INPLACE=1`（`Q8_0` dense 行列のインプレース再パッキング）の HIP 解放（`native_mmvq.cu:2638-2650`、難易度: S〜M）**
   - **現状の空白**: `native_mmvq.cu:2639` で `#if defined(__HIPCC__) return false;` により HIP が除外されている。
   - **期待効果**: `gfx11_extra.hpp:56` で既定 ON の `STRATA_Q8_PACKED=1` は別バッファへコピーするため VRAM を追加消費するが、インプレース化を HIP へ解放すれば **+0 MiB VRAM** で同じ高速パックレイアウトを維持でき、浮いた VRAM を ExpertCache スロット増設へ回せる。
10. **専用 `gfx1101` ビルド時の HIPCC 最適化フラグ・VGPR スピル監査（`engine/CMakeLists.txt`、難易度: S）**
    - **発見内容**: 現行 `engine/CMakeLists.txt` の Windows HIP ビルドには、RDNA3 向けの `-munsafe-fp-atomics`（FP32 `atomicAdd` のハードウェア命令化）、`-mcumode`（CU モード vs WGP モード比較）、および `-Rpass-analysis=kernel-resource-usage` による VGPR スピル／Occupancy 監査が組み込まれていない。
    - **期待効果**: Wave 1 の `gfx1101` 単一ターゲット専用ビルド時にこれらを検証・適用することで、アルゴリズムを変えずにレジスタ律速カーネル（GDN・QSA・MoE）の Occupancy と FP32 アトミック加算レイテンシを底上げできる。


## 10. 第 4 次徹底発掘：会話キャッシュ／GDN スナップショット・DFlash2 `gfx11` WMMA・残余クロスアーキ差分と Windows 運用防御

エンジン末端の `verify.cpp`・`conversation_cache.hpp`・`conversation_snapshot.hpp`・`dflash2.cu`・`gemm.cu`・`session.cpp` まで総当たり監査を行い、これまで未収録だった **9 件の最適化・将来切り札・運用防御策** を発掘した。

### A. コード変更ゼロで即テストできる未掲載スイッチ（5 項目）

1. **`STRATA_VERIFY_QDEDUP=1` — verify ループ内の `q8_1` 重複量子化排除（`verify.cpp:190`, `shared_expert.cu:223-224`）**
   - **発見内容**: 既定 OFF（`0`）。verify ループ内で `shared_expert` 等が同じ活性化 `x` を毎回 `q8_1` へ再量子化するのを防ぎ、前段で量子化済みの `x_q8_1_ready` をそのまま使い回す（ビット完全一致）。全 40 層で毎ステップ効く軽量削減。
2. **`STRATA_QFUSE_HC=1` — RDNA4 (`gfx12`) 既定 ON・`gfx1101` 既定 OFF の HC 量子化融合（`verify.cpp:221-225`）**
   - **発見内容**: Hyper-Connection の読み出し時に後段コンシューマ用の `q8_1` イメージを直接書き出す融合スイッチ。`gfx12` では既定 ON だが `gfx1101` では既定 OFF のため、単独 A/B で即評価できる。
3. **`STRATA_GR_V3_PF=133` — Blackwell 既定 ON のビット完全一致 GR ロード最適化（`bw_dense_defaults.hpp:14-16`）**
   - **発見内容**: `gr_down_v3` / `gr_up_v3` のバッチステージング・ロード順最適化（bit 0 + bit 2 + bit 7 = `133`、$T \ge 5$ で 2 行/warp 共有読み込み）。現在は Blackwell (`sm_120`) のみ自動有効で、実測 **GR 時間 16.1–19.5 µs → 13.3–15.6 µs（約 18–20% 短縮）**。ビット完全一致であり、明示指定すれば `gfx1101` でもコード変更ゼロで A/B 可能。
4. **`STRATA_DF_BRANCH=1` — グラフ内ミキサー並列ストリーム分岐（`verify.cpp:1364-1376`）**
   - **発見内容**: 既定 OFF。verify グラフ内の独立したミキサー処理を非ブロッキング別ストリーム（`df_side_[0..1]`）へ分岐させて並列実行する。既定 OFF の理由は Linux NVIDIA GSP 環境での `nvidia-smi` 干渉（コメントに *"never seen on Windows"* と明記）。ROCm 10.2.0 で HIP Graph スケーラビリティが改善された Windows `gfx1101` で検証する価値がある。
5. **マルチターン／コーディングエージェント向け会話キャッシュ高速化スイッチ群（`conversation_cache.hpp:51-94`, `conversation_snapshot.hpp:76-107`）**
   - **`STRATA_CKPT_ASYNC=1` ＋ `STRATA_CKPT_VRAM_SLOTS=N`**: GDN 状態チェックポイントの D2H 保存をバックグラウンド化し、さらに直近の GDN 状態を VRAM スロットへ保持して再計算・分岐時のリストアを高速化。
   - **`STRATA_PARK_ASYNC=1` ＋ `STRATA_PARK_VRAM_MIB=N`**: 会話退避（park）時の KV 保存を非同期化し、VRAM に余裕がある範囲でデバイス間コピー（D2D）復帰を可能にする。日常のマルチターン会話やエージェントの連続編集で **体感 TTFT を数秒→数十 ms 級へ短縮** する実運用向け最有力設定（※単一 GPU の VRAM 残量と相談し、ExpertCache を圧迫しない範囲で設定）。

### B. 将来の 3×–6× Decode 切り札＆残余クロスアーキ移植候補（3 項目）

6. **DFlash2（ブロック拡散投機デコード）— `gfx1101` 専用 WMMA カーネルが既に実装済み（`dflash2.cu:91-96`, `gfx11_extra.hpp:106`）**
   - **発見内容**: `dflash2.cu:91-93` に **`STRATA_DF2_WMMA_GFX11`** が `gfx1101` 向けに実装済みであり、`gfx11_extra.hpp:106` でも `STRATA_DFLASH_WMMA=1` が既定 ON になっている。
   - **将来インパクト**: 逐次型 MTP（$O(d)$ 回直列）と異なり、DFlash / DFlash2（ICML 2026、[arXiv:2602.06036](https://arxiv.org/abs/2602.06036)）は **1 回の並列フォワード（$O(1)$）でブロック丸ごとのドラフトトークンを生成** し、EAGLE-3 比最大 2.5×・ベースライン比 **3×〜6× の無損失高速化** を達成する。Qwen4-35B-A3B または将来の派生モデル向けに DFlash2 ドラフト重みが公開された瞬間、RX 7800 XT 上で即座に 150–250+ tok/s 級を狙える基盤が既にリポジトリ内に整っている。
7. **`STRATA_QSA_SPLIT_ATTN=1`（QSA Decode Split-K マトリクスコア融合）の `gfx1101` 移植（`qsa_prompt_attn.hpp:45-51`、難易度: M）**
   - **現状の空白**: 各クエリの 2,048 スパースセルを最大 20 ブロックへ分割し、log-sum-exp マージで統合する `qsa_decode_attn_split` は現在 **CUDA `sm_80+` 専用**。
   - **活用方針**: §1 のタスク 3（wave32 split-KV QSA decode attention）を実装する際、この既存インターフェース（`qsa_decode_attn_split`）をそのまま `gfx1101` Wave32 WMMA へ移植すれば、既存エンジン配線への影響を最小限に抑えられる。
8. **`STRATA_PF_W16_CACHE_MIB`（Prefill FP16 重みキャッシュ）の HIP 解放（`gemm.cu:1664-1690`、難易度: S〜M）**
   - **現状の空白**: `#ifndef STRATA_USE_HIP` により HIP では丸ごと無効化されている。
   - **活用方針**: 複数チャンクに跨る長文 prefill で毎回 dense 射影を FP16 へ再展開するコストを削減する機能。将来の小型モデル運用や T2（dense trunk 圧縮）で空き VRAM が生じた際の prefill 加速オプションとして HIP へ解放できる。

### C. Windows RDNA3 固有の運用・WDDM 防御知見（Web 確認済み）

9. **WDDM HIP メモリプール断片化回避とドアベルポーリング調整（`ROCm/TheRock #9192` / `expert_source.cpp:3053` / `session.cpp:934-937`）**
   - **WDDM 断片化回避**: Windows 上の RDNA3 HIP 環境では、別の VRAM 大量消費アプリ（ComfyUI や `mmap` 有効の他 LLM ローダ等）を先に起動・終了した後に HIP 推論を行うと、WDDM メモリプール断片化により **推論速度が 1/10 以下へ急落する既知障害**（[ROCm/TheRock #9192](https://github.com/ROCm/TheRock/issues/9192)）が報告されている。Strata 本番計測・運用時は競合する GPU アプリを閉じたクリーンな状態で起動し、Strata 既定の `STRATA_STARTUP_UNBUFFERED=1`（Windows で mmap 残留を防ぐ非バッファ読み込み）を維持することが重要。
   - **`STRATA_TG_FLUSH_US`（既定 `2000` µs、`session.cpp:934-937`）**: トークングラフ実行中の WDDM `cudaStreamQuery` フラッシュ間隔。異常なスパイクやレイテンシ揺らぎが出た際の診断・調整ノブとして把握しておくと有用。


## 11. 最終完全発掘：残余 `2560/320` ハードコード脱落 5 箇所＋次期 Qwen4-Flash（`flash_next`）専用最適化ブループリント

全 CUDA/HIP カーネル（`engine/src/kernels/cuda/`・`engine/src/prefill/`）の幾何ハードコード条件を総当たり抽出し、さらに `engine/include/strata/core/geometries/` に定義された次期 **Qwen4-Flash（`flash_next`）** および派生ファミリー（`q4_mid` / `q4_deep` / `q4_big`）に向けた専用最適化戦略を策定した。

### A. 新たに発掘した `q4_lite`（`2048/512/256`）のサイレント高速経路脱落 5 箇所

§4 で発掘した `rdna_gr.cu:28`・`iq_kernels.cu` に加え、さらに **5 箇所の `2560/320/24` ハードコード脱落** を特定した。これらを `kCompiledGeometry` ベースの汎用化（Wave 1 パッチへ合流）で一掃すると、`q4_lite` だけでなく将来の `q4_mid`（`3072/1024/384`）や `Qwen4-27B` 等でも高速経路が自動的に有効化される。

1. **`engine/src/kernels/cuda/native_bf16.cu:72, 142`（`STRATA_SMALL_UNR` bit 0 の脱落）**
   - `if (BLOCK_SIZE == 256 && fast != 0 && n_in == 2560)` により、`gfx11_extra.hpp:70` で既定 ON の `STRATA_SMALL_UNR=3` が `q4_lite`（`n_in = 2048`）の BF16 ルータ射影等でサイレントに無効化されている。`n_in == 2048` 用の定数ループ（4 パス `qq = 0..3`、`n_in / 512` テンプレート化）を追加するだけで全 40 層のルータ読み出しが高速化される（ビット完全一致、難易度: S）。
2. **`engine/src/kernels/cuda/verify_kernels.cu:112`（`STRATA_SMALL_UNR` bit 1 の脱落）**
   - `if (fast != 0 && n == 2560)` により、GDN `a/b` 射影の定数アンロール高速経路が `q4_lite`（`n = 2048`）で脱落している。`n == 2048` 用の 8 パス定数ループ（`jj = 0..7`、`n / 256` テンプレート化）を追加すれば 30 層分の GDN `a/b` が即座に高速化される（ビット完全一致、難易度: S）。
3. **`engine/src/kernels/cuda/fused_gr.cu:1561`（`LR != 320` 脱落）**
   - `if (LR != 320) return false;` により、`q4_lite`（`hc_lr = 256`）および `q4_mid`（`hc_lr = 384`）が `gr_up` の高速テールカーネルから脱落している。`LR = 256` では 8 チャンクの端数自体がゼロ（`256 / 8 = 32`）であるため、`TM = (LR / 8 - 32) / 8`（`fused_gr.cu:2028`）と整合する分岐を追加すれば解決する（難易度: S）。
4. **`engine/src/prefill/wmma_gemm.cu:603` ＆ `engine/src/prefill/gemm.cu:1028`（RDNA3 WMMA HC-down カーネル脱落）**
   - `kernel_hcd_exact`（`STRATA_HCD_EXACT=1`）が `HX_N = 320, HX_K = 10240` に固定されており、`q4_lite`（`N = 256, K = 8192`）では RDNA3 専用 WMMA HC-down カーネルを通らず hipBLAS へ落ちている。`HX_N = 256, HX_BN = 128, HX_K = 8192` テンプレートを追加すれば、60 CU での占有率も `320` より綺麗に割り切れる（難易度: M）。
5. **`engine/src/kernels/cuda/native_flash_attn.cu:196`（`n_head != 24` 脱落）**
   - `shapes.n_head != 24` で固定されており、`q4_lite`（`16` ヘッド）および `q4_mid`（`32` ヘッド）を拒否している。`kCompiledGeometry.n_head` 基準の汎用化対象（難易度: S）。

---

### B. 次期 Qwen4-Flash（`flash_next` 幾何）専用最適化ブループリント（RX 7800 XT 16 GB ＋ 31.19 GB RAM ＋ NVMe `K:` 特化）

Qwen チームが先行公開した `Qwen3.8-Flash-Next`（Strata 幾何名 `flash_next`）は、次期 **Qwen4-Flash** の設計基盤（48 層 = 36 GDN + 12 QSA、`n_embd=2560`、`24:2` ヘッド、`ssm_v_heads=48`、`hc=4, hc_lr=320`、**512 エキスパート top-10 + shared** = 総計 **24,576 エキスパート**、**51B N-gram PLE**、ネイティブ MTP `blk.48`、ネイティブ 262K / YaRN 1M 文脈）である。

**`q4_lite` との決定的な違い**:
- `flash_next` では上記の `2560/640/320/24` 高速経路および `core/mtp.cpp` のネイティブ MTP 配線が **最初からすべて機能する**。
- 一方で、125B 本体（3.5〜4.5 bpw で **約 55〜72 GB**）＋ 51B N-gram PLE は **31.19 GB RAM を大きく超過する** ため、ボトルネックは「GPU 演算」から **「3 階層メモリ（VRAM 10 GB → DDR5 20 GB → NVMe `K:`）のヒット率と I/O 隠蔽」** へ完全に移行する。

この環境で Qwen4-Flash の性能を極限まで引き出す **6 本柱の専用最適化** は以下の通り：

| 柱 | 対象ボトルネック | Qwen4-Flash（`flash_next`）専用設定・実装方針 | 期待効果と根拠 |
| :--- | :--- | :--- | :--- |
| **1. 3 階層 NVMe ストリーミング最適化** | 55〜72 GB 重みの DDR5 超過分を NVMe `K:` から直接供給 | `--direct-io` ＋ `STRATA_IO_PREFETCH=1` ＋ `STRATA_LOOKAHEAD=1`（`STRATA_LOOKAHEAD_K=10..12`）＋ `STRATA_IO_THREADS=8` ＋ `STRATA_EXPERTS_SEQ_READAHEAD` ＋ **`STRATA_RAM_ADAPT=1` / `STRATA_RAM_ADAPT2=1`**（20 GB DDR5 枠へ高頻度エキスパートを動的昇格） | NVMe ランダムリード待ちを次層ルータ先読み＋20 GB RAM 動的適応で隠蔽。実測ベースでコールド層スループットを大幅改善 |
| **2. 24,576 エキスパートの極限ヒット率化** | 10 GB VRAM に全体の約 20〜25% しか常駐不可 | **T9（頻度プロファイル常駐）** ＋ **`STRATA_ADAPT_FETCH=2`**（PCIe ミス昇格）＋ **`STRATA_FS_SLOTS=2..4`**（`ForesightSwap`＋`STRATA_FS_AHEAD=1`）＋ **`STRATA_L3_PF=1`**（`low_vram_rules.hpp:137` の 13 GiB 判定を回避し明示有効化） | 常駐率 20% 台では均等配置と頻度配置の差が極めて大きく、Zipf 集中＋動的昇格＋Zen 5 L3 先読みで **decode +30%〜+80%** 級の効き目 |
| **3. 51B N-gram PLE の NVMe 帯域隠蔽** | `q4_lite` より桁違いに巨大な 51B N-gram テーブルの `K:` 直読み | `--ple-inflight 256`（`generate.cpp:821`：32K で 303→189 ms 実測）＋ `STRATA_PLE_COMPACT=1` ＋ `STRATA_PLE_COPY_STREAM=1` ＋ **T10（チャンク 0 マイクロチャンク＋Pre-issue）** ＋ NVMe `K:` の ASPM/APST 省電力完全 OFF | 大規模 N-gram 読み出しを prefill 演算と完全並列化し、長文 TTFT の I/O 律速を解消 |
| **4. Dense Trunk・KV 圧縮による VRAM 死守** | 48 層・`n_embd=2560`・`ssm_v_heads=48` による VRAM 圧迫（`q4_lite` 比 1.5〜1.8×） | **T2（`Q8_G32` dense trunk＋BF16 解放）** ＋ `--kv int8` ＋ **`--kv-grow`（HIP VMM）** ＋ **`STRATA_Q8_INPLACE=1`（HIP 移植）** ＋ `--vram-reserve-mib 256` | 約 **2.0〜2.5 GiB の VRAM を奪還** し、そのまま ExpertCache **+1,200〜1,600 スロット増設** へ直結 |
| **5. ネイティブ MTP ＋ DFlash2 即戦力化** | 3 階層ストリーミング時のトークン単価（I/O 償却） | `flash_next` 既配線済みの **ネイティブ MTP（`--mtp-q4`）** ＋ `STRATA_SPEC_COST=1` ＋ `STRATA_SPEC_PROB=1` / `--coupled-draft`（温度 $>0$ 実用時）。さらに Qwen4-Flash 用 DFlash2 重み公開と同時に **`dflash2.cu`（`STRATA_DF2_WMMA_GFX11`）** を投入 | 1 回の NVMe/DDR5 エキスパート読み込みで複数トークンを一括検証（I/O コストを $1/(1+\bar{\alpha})$ へ償却）でき、単体 VRAM モデル以上に投機デコードの倍率が跳ね上がる |
| **6. Prefill PCIe 無駄転送の完全排除** | 512 エキスパート構成の 1K〜8K prefill での未ルーティング転送 | **`STRATA_PREFILL_ROUTED_STREAM=1`**（`routed_stream.hpp`）＋ `STRATA_PREFILL_CPU_SHARE_MAX=6144`（Zen 5 AVX-512 共有拡大）＋ `STRATA_WMMA_GEMM=1` ＋ `hip_unsloth_wmma.cu`（7 形式対応） | 512 エキスパート構成では 1K〜4K prefill での未通過エキスパート比率がさらに高く、無駄な PCIe/NVMe 転送を **35〜50% 級で直接削減** |


## 12. 2026 年最前線フロンティア手法の Qwen4 適合＆オリジナル新最適化アーキテクチャ提案

2026 年に発表された最新研究（MoE 投機オフロード・線形アテンション状態圧縮・極座標 KV 量子化・ブロック拡散投機デコード）を精査し、**Qwen4（GDN + QSA + GR + MoE + PLE + MTP）× RX 7800 XT（64 MB Infinity Cache）× Ryzen 7 9700X（Zen 5 512-bit / 32 MB L3）** への適合設計と、既存技術の融合から生まれる **5 つのオリジナル新手法** をまとめた。

### A. 2026 年最新フロンティア技術の Qwen4 / Strata 取り込み設計（4 手法）

1. **MoE-SpAc / SPICE 型「投機デコード連動エキスパート需要予測」（[MoE-SpAc, arXiv:2603.09983](https://arxiv.org/html/2603.09983) / [SPICE, arXiv:2608.21240](https://arxiv.org/abs/2608.21240) / [BigMoMo, arXiv:2609.14643](https://arxiv.org/html/2609.14643v2)）**
   - **最新手法の核心**: 投機デコード（MTP / DFlash）を単なる計算加速ではなく **「メモリ管理のための未来センサー（Speculative Activation Utility）」** として転用し、プリフェッチ・追い出し・CPU/GPU 負荷分割を同一効用空間で統合制御する（MoE-SpAc 実測で SOTA 投機 MoE 比 **+42% TPS**、標準オフロード比 **4.04×**）。
   - **Qwen4 / Strata への取り込み**: 現行 Strata では `MTP/DFlash2`・`ForesightSwap`・`STRATA_ADAPT_FETCH=2`・`STRATA_L3_PF`・`STRATA_IO_PREFETCH` が独立稼働している。MTP/DFlash2 が生成した $d$ トークンのドラフト隠れ状態に対し、全 40/48 層の軽量 BF16 ルータを先行評価して **「検証窓全体で必要なエキスパート集合の和」** を算出し、`ForesightSwap`（VRAM）・`STRATA_L3_PF`（Zen 5 L3）・`STRATA_IO_PREFETCH`（NVMe `K:`）へ一斉供給する統合スケジューラへ発展させる（量子化非依存、難易度: M–L）。
2. **DASC（Decay-Aware State Compression）による GDN チェックポイント 3〜4 倍圧縮（[DASC, arXiv:2608.30386](https://arxiv.org/abs/2608.30386)）**
   - **最新手法の核心**: Gated DeltaNet（GDN）の各ヘッドの減衰パラメータ（`ssm_a` / `dt`）を重みから解析すると、ヘッドごとに情報保持期間（*retention horizon*）が極端に異なる。長期保持ヘッドだけを Ragged レイアウトでスナップショット保存し、短期減衰ヘッドは復元時にゼロ埋め／短いサフィックス再計算で済ませることで、GDN 状態チェックポイントを大幅に圧縮する（学習不要・量子化非依存）。
   - **Qwen4 / Strata への取り込み**: Qwen4-35B-A3B は 30 層、Qwen4-Flash は 36 層の GDN を持つ。Strata の `conversation_cache.hpp`（`STRATA_CKPT_VRAM_SLOTS`）に DASC を組み込めば、**同じ VRAM 枠内に 3〜4 倍の会話／エージェント分岐チェックポイントを常駐** でき、D2H/H2D 保存復帰時間も 1/3〜1/4 へ短縮できる（難易度: M）。
3. **TurboQuant（PolarQuant + QJL）による RDNA3 向け 3-bit 無劣化 QSA KV 圧縮（[Google Research, 2026](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/)）**
   - **最新手法の核心**: ランダム直交（Hadamard）回転後に極座標（半径＋角度）で量子化する **PolarQuant**（ブロックごとのスケール定数不要）と、1-bit 誤差補正で内積を不偏化する **QJL** を組み合わせ、**3〜3.5 bit/要素（FP16 比 6× 圧縮、精度劣化なし）** をオンラインで実現する。
   - **Qwen4 / Strata への取り込み**: §1 タスク 8 で FP8 KV を見送った理由は「RDNA3 に FP8 命令がなく INT8 比 -2.3% しか減らない」点だった。一方 TurboQuant は **`head_dim = 256`（2 の冪で高速 Hadamard 変換に最適、Strata 内に Hadamard 実装既存）** かつ純粋なビット／整数／FP16 演算で動くため、**RDNA3 (`gfx1101`) でもハードウェア制約なく実装可能**。`--kv int8` 比でも **約 2.5× 省メモリ**（256K 文脈で ~2.6 GiB → ~1.0 GiB、浮いた **~1.6 GiB を +1,000 ExpertCache スロットへ転用**）となる（難易度: L）。
4. **DFlash2 + DSpark / XPress 型「エントロピー連動ブロック長制御」（[DFlash, arXiv:2602.06036](https://arxiv.org/abs/2602.06036) / [DSpark, arXiv:2607.05147](https://arxiv.org/pdf/2607.05147)）**
   - **最新手法の核心**: ブロック並列ドラフト（$O(1)$）に加え、トークン確信度に応じて半自己回帰的にドラフト長・洗練ステップを動的スケジューリングし、無駄な検証計算をゼロに近づける。
   - **Qwen4 / Strata への取り込み**: Strata 既存の `dflash2.cu`（`STRATA_DF2_WMMA_GFX11`）と `STRATA_SPEC_COST=1` を拡張し、検証バッチ幅 $T$ を RX 7800 XT の **`rdna_q80_wmma_t8_kernel`（$T=8$）** および Zen 5 の **`STRATA_IQ512_FUSED_MAX`（$T=2..4$）** のハードウェア最適点へ自動スナップさせる（難易度: M）。

---

### B. 既存技術の融合から生み出すオリジナル新最適化 5 案（Qwen4 × RX 7800 XT × Zen 5 専用）

これまで発掘した Strata の内部機構とハードウェア特性を掛け合わせ、従来の LLM 推論エンジンにはない **5 つの独自アーキテクチャ** を提案する。

#### 新提案 1：VRAM 常駐エキスパート限定「完全無損失・自己投機ドラフト（Resident-Only Self-Speculation）」
- **着眼点**: 本環境で decode が律速する最大要因は、VRAM 外（CPU 30%、Qwen4-Flash なら DDR5/NVMe 75–80%）にある非定常エキスパートの待ち時間である。既存の `STRATA_ROUTE_TAIL_SKIP` は常駐外を間引くことで品質をわずかに落とす近似手法だが、**これを「投機ドラフト側だけ」に限定適用し、正規パス（全 top-8/10・CPU/NVMe 込み）で厳密検証すれば、出力分布は数学的に 100% 無損失** になる。
- **仕組み**:
  1. ドラフト生成フェーズ：各層で **VRAM 常駐エキスパートのみを実行（ミスはスキップし残りの重みを再正規化）＋ GPU 完結グラフ** で 2〜4 トークンを **CPU 待ちゼロ・PCIe ゼロ（推定 150〜250 tok/s 級）** で超高速に先読み。
  2. 検証フェーズ：先読みした 2〜4 トークンを正規パス（CPU Zen 5 / NVMe 込み）で 1 回の検証窓にまとめて処理し、標準の投機受理判定（`STRATA_SPEC_PROB=1` / `--coupled-draft` 対応）で厳密受理。
- **最大の強み**: **追加のドラフトモデル重み（MTP / DFlash2）が一切不要（VRAM +0 MiB）** であり、量子化形式にも完全非依存。MTP が未配線・未公開のモデルや、Qwen4-Flash の 3 階層 NVMe 運用時に I/O コストを $1/(1+\bar{\alpha})$ へ直接償却できる。

#### 新提案 2：64 MB Infinity Cache × 32 MB Zen 5 L3「異種デュアルキャッシュ・ピンポン共鳴」
- **着眼点**: RX 7800 XT の **64 MB Infinity Cache（1 層分の dense 重み 20–30 MiB が丸ごと収まる）** と、Ryzen 7 9700X の **32 MB L3 キャッシュ（次層の非定常エキスパート 4–8 個が丸ごと収まる）** は、互いに「相手が計算している間の空き時間」に先読みできる対称構造にある。
- **仕組み**:
  - **GPU 演算フェーズ（層 $L$ の dense ＋常駐 MoE）**: Ryzen 7 9700X が次層 $L+1$ の予測非定常エキスパートを 32 MB L3 へ先読み（`STRATA_L3_PF=1`）。同時に GPU 側の常駐 MoE 読み出しには `nt_load`（§4）を適用し、Infinity Cache 内の次層 dense 重みを追い出さない。
  - **CPU 演算フェーズ（層 $L$ の非定常 MoE を Zen 5 512-bit で実行中）**: RX 7800 XT の遊休 CU が軽量プリフェッチカーネル（`STRATA_L2_PF` の HIP 移植、§9）で **層 $L+1$ の dense 重みを 64 MB Infinity Cache へ先読み**。
- **期待効果**: GPU は次層 dense を GDDR6（624 GB/s）ではなく Infinity Cache 帯域（約 2 TB/s 級）で叩き、CPU は DDR5（~70 GB/s）ではなく L3 帯域（数百 GB/s 級）で叩く「両側キャッシュヒット」状態を作り出せる（ビット完全一致）。

#### 新提案 3：QSA インデクサ連動「長文脈ドメイン先読みエキスパート昇格（QSA-to-MoE Correlation Prefetch）」
- **着眼点**: Qwen4 の QSA 10/12 層は、毎トークン軽量インデクサで過去文脈から「今参照すべき 512 マイクロブロック（2,048 トークン）」を選び出す。長文コードや資料では、**QSA が参照する過去ブロックのドメイン（例：C++ カーネル部 vs 日本語ドキュメント部）と、その直後に MoE ルータが呼ぶ専門エキスパート群には強い相関** がある。
- **仕組み**: Prefill 時に各 QSA マイクロブロックで発火頻度の高かった上位エキスパート ID を軽量テーブル（1 ブロックあたり数バイト）で記録しておき、Decode 時に QSA インデクサが選んだ top-K ブロックのエキスパート分布を集計して、`ForesightSwap` / `STRATA_ADAPT_FETCH=2` / `STRATA_RAM_ADAPT2` の先読み優先度へ注入する。
- **期待効果**: 従来の 1 層先読み（`RouterLookahead`）では捉えきれない「話題転換・長距離参照ジャンプ直後のコールドミス連鎖」を事前回避でき、特に Qwen4-Flash（24,576 エキスパート）の長文エージェント運用で効力を発揮する。

#### 新提案 4：単発ミスエキスパートの「行分割（Row-Split）Zen 5 × RX 7800 XT 異種協調実行」
- **着眼点**: `q4_lite` の 70% 常駐帯では、1 層あたり 1〜2 個だけ発生する CPU ミスエキスパートが全体のテールレイテンシ（straggler）を支配する。現行 Strata は「1 エキスパート丸ごと CPU か GPU」の粗粒度割り当てのみ。
- **仕組み**: 層内で CPU ミスが 1〜2 個のみのとき、エキスパート丸ごと（~1.4 MB）を CPU 単独で計算する代わりに、**gate/up の前半行（例：0..255 行）を Ryzen 7 9700X（Zen 5 512-bit）が DDR5 から即計算し、後半行（256..511 行）だけを PCIe 4.0 x16 経由で RX 7800 XT へ同時転送して GPU が並列計算→SwiGLU 合流** する。
- **期待効果**: 単発ミスエキスパートの最悪レイテンシを理論上 **40〜50% 短縮** し、GPU 待機バブルを大幅に圧縮する（量子化非依存、難易度: L）。

#### 新提案 5：DASC × TurboQuant「超軽量永続コンテキスト・スナップショット（NVMe `K:` 即時復帰）」
- **着眼点**: 上記の **DASC（GDN 状態 3〜4× 圧縮）** と **TurboQuant（QSA KV 3-bit 化、INT8 比 2.5× 圧縮）** を組み合わせると、128K トークン分の完全な推論状態（GDN 30/36 層＋QSA 10/12 層）が **わずか数百 MB** に収まる。
- **仕組み**: `conversation_file.cpp` のセッション永続化フォーマットへ DASC＋TurboQuant 圧縮レイヤーを追加し、頻繁に参照するリポジトリ全体やシステムプロンプトを NVMe `K:` 上に事前プリフィル済みイメージとして保存する。
- **期待効果**: PC 再起動後や別タスク切替時でも、128K コンテキストを **再 prefill ゼロ・約 0.2 秒未満** で即時復帰でき、ローカル LLM の実用上の待機時間を根本から消滅させる。


## 13. 最先端・極限発掘（2026 年 11 月時点）：LeapQuant による GDN 状態 Infinity Cache 常駐・NanoSpec 248K 語彙高速化・REAP による Qwen4-Flash RAM 完全収容

さらに 2026 年後半〜11 月公開の最新論文群（UC Berkeley / MIT / NVIDIA 等）まで掘り下げ、**Qwen4 の 3 大構造ボトルネック（GDN 30–36 層の FP32 状態帯域・248,320 語彙 `lm_head`・Qwen4-Flash の 24,576 エキスパート容量）** を根底から打ち破る 4 つの最先端技術と、それらを融合した **3 つのオリジナル新発明（新提案 6〜8）** を導出した。

### A. 2026 年後半の最新ブレイクスルー 4 手法

1. **LeapQuant — Gated DeltaNet（GDN）状態の学習不要 8-bit 量子化（[arXiv:2609.38166](https://arxiv.org/html/2609.38166v3)、2026 年 11 月改訂・UC Berkeley / MIT / NVIDIA）**
   - **最新手法の核心**: GDN の再帰状態（Recurrent State）を毎トークン量子化すると誤差が累積して崩壊する問題を、(a) **Per-Window Quantization**（複数トークンのウィンドウ内は高精度バッファに更新を保持し、ウィンドウ末尾で 1 回だけ 8-bit 量子化）と、(b) **Compensator Tokens**（状態行列の外れ値行／列だけを少数の高精度補償トークンとして通常更新経路へ合流）で解決。Qwen（GDN）実測で FP32 同等精度のまま **カーネル 2.05〜3.70×、エンドツーエンド 1.47× 高速化** を達成。
   - **RX 7800 XT での決定的価値**: 現行 Strata の FP32 GDN 状態は `q4_lite` で **60 MiB**、`flash_next` で **108 MiB** あり、毎トークン 64 MB Infinity Cache から溢れて GDDR6 へ往復している。LeapQuant の **INT8 化（RDNA3 ネイティブ演算）** で状態を 1/4（**15 MiB / 27 MiB**）へ圧縮すれば、**全層の GDN 状態が 64 MB Infinity Cache に丸ごと常駐** する。
2. **NanoSpec ＋ HNSW-MIPS — 248,320 大語彙 `lm_head` の劇的削減（[NanoSpec, arXiv:2605.26444](https://arxiv.org/html/2605.26444v2) / [Vector Index Output Head, arXiv:2608.27460](https://arxiv.org/html/2608.27460v1)）**
   - **最新手法の核心**: Qwen4 の 248,320 語彙は `lm_head` だけで約 500〜635 MiB に達し、特に軽量ドラフタ（MTP / DFlash2）では `lm_head` が遅延の過半を占める。NanoSpec は「プロンプト出現語彙＋直近生成語彙＋小規模高頻度コア（計 8K〜16K 語）」の動的ミニマル語彙リストでドラフト `lm_head` を **15×〜30× 軽量化** する（検証側は全 248,320 語彙のため **100% 無損失**）。
3. **REAP — Router-Weighted Expert Activation Pruning（[arXiv:2510.13999](https://arxiv.org/abs/2510.13999)、2026 年 5 月改訂）**
   - **最新手法の核心**: MoE の生成タスクではエキスパート統合（merging）より **「ルータゲート重み × 出力活性化ノルム（REAP スコア）」に基づく 1-shot 枝刈り** が圧倒的に優れ、Qwen3-Coder-480B や Kimi-K2 で **50% 枝刈りしてもコード生成がほぼ無劣化** であることを実証。
4. **マルチ領域永続メガカーネル最適化（[ForgeMegakernel, arXiv:2609.12379](https://arxiv.org/html/2609.12379v1) / [One Megakernel is Not Enough, arXiv:2610.35336](https://arxiv.org/html/2610.35336) / [MPK, arXiv:2512.22219](https://arxiv.org/html/2512.22219v2)）**
   - **最新手法の核心**: 単一巨大メガカーネルは VGPR 膨張で Occupancy を落とすため、**3〜4 個の特化型永続サブメガカーネル** に分割し、CU 単位の細粒度依存カウンタでグローバル同期を撤廃する方が高効率（SGLang 比 1.21×、単一メガカーネル比でも高速）。Strata の `STRATA_MEGAKERNEL=1` を `gfx1101` の 64 KB LDS 制約下で **「① GDN+GR 永続ブロック → ② 常駐 MoE＋CPU ドアベル → ③ QSA＋`vhead_bitplane`」の 3 分割永続パイプライン** へ進化させる設計指針となる。

---

### B. 既存機構との融合から生み出すオリジナル新発明 3 案（新提案 6〜8）

#### 新提案 6：LeapQuant ウィンドウ × 投機検証ウィンドウ「ゼロコピー統合（GDN Infinity Cache 完全常駐＋無コピーロールバック）」
- **発明の核心**: LeapQuant の「ウィンドウ内は高精度テンポラリバッファで更新し、ウィンドウ末尾で 1 回だけ INT8 量子化する」構造は、Strata の **投機検証ウィンドウ（$T$ トークン）** と完全に同型である。
- **二重のブレイクスルー**:
  1. **全層 GDN 状態の 64 MB Infinity Cache 常駐**: GDN 状態が 60 MiB → **15 MiB**（Qwen4-Flash でも 108 MiB → **27 MiB**）へ 1/4 縮小し、GDDR6 帯域消費をほぼゼロ化。
  2. **投機ミス時のゼロコピー・ロールバック**: 検証ウィンドウ内の状態更新は高精度テンポラリ上のみで行うため、ドラフトが途中で棄却（reject）されても **INT8 ベース状態（15 MiB）は一切汚れない**。受理長 $k$ 確定後に $k$ ステップ分だけを 1 回コミット量子化するだけで完了し、現行 `verify.cpp:3516` の GDN 状態再リプレイやスナップショットコピーを完全撤廃できる（量子化非依存、難易度: L）。

#### 新提案 7：NanoSpec 動的コンテキスト語彙 × `vhead_bitplane` 連動（MTP / DFlash2 ドラフト `lm_head` の 20 倍高速化）
- **発明の核心**: MTP（T1）および DFlash2 のドラフトステップでは 248,320 語彙すべてを計算する必要がない。プロンプト・直近出力・高頻度日本語／コードトークンから構成した **8K〜16K 語の動的ショートリスト** だけを `lm_head` で評価すれば、読み込み量は **約 20〜30 MiB（64 MB Infinity Cache 内に完全収容）** まで激減する。
- **無損失保証**: 検証フェーズでは Strata 既存の `vhead_bitplane.cu`（全 248,320 語彙）で厳密評価するため、**出力品質は 100% 無損失のままドラフト遅延だけを 10×〜20× 短縮** できる（難易度: M）。

#### 新提案 8：REAP スコア連動「自己投機ドラフト精度ブースト」＆「Qwen4-Flash 31 GB RAM 完全収容」
- **発明の核心**: T9（頻度プロファイル）の常駐指標を単純頻度から **REAP 近似スコア（出現頻度 × 平均ゲート重み × 出力ノルム）** へ格上げし、オンライン・オフラインの 2 段階で活用する。
  1. **オンライン（完全無損失）**: 出力寄与度が最も高いエキスパートを優先的に 10 GB VRAM へ常駐させることで、**新提案 1（VRAM 常駐限定・自己投機ドラフト）のドラフト一致率・受理長を劇的に引き上げる** 相乗効果を生む。
  2. **オフライン（Qwen4-Flash 向け最終兵器）**: 125B（24,576 エキスパート）の Qwen4-Flash に対し、個人の日本語＋コーディング実ログから算出した REAP スコアで下位 30〜40% の未使用エキスパートを 1-shot 枝刈りした個人専用 GGUF を作成する。これにより **Qwen4-Flash を 16 GB VRAM ＋ 31.19 GB DDR5 RAM 内に完全収容（NVMe 読み出しゼロ）** でき、3 階層ストリーミングの壁そのものを突破できる。


## 14. 最後の未踏領域：量子化思考モデル過思考対策（実効回答時間短縮）・BIOS/シリコン最終層

ここまでの 13 セクションで「tok/s（スループット）」と「TTFT（初回遅延）」の理論限界を掘り尽くした。最後に残っていた **2 つの物理・アルゴリズム境界領域（① 回答完了までの総トークン数削減、② BIOS・メモリタイミング・ROCm 10.2.0 シリコン最終層）** を総仕上げとして追記する。

### A. 思考フェーズ（`<think>`）の無駄トークン削減 — 「tok/s × トークン数」の両面最適化（3 手法）

実利用の体感速度は $\text{回答時間} = (\text{思考トークン数} + \text{回答トークン数}) / \text{tok/s}$ で決まる。Qwen4 のような思考（Reasoning）モデルをローカル 3–4 bit 量子化で動かす場合、以下の 2026 年最新手法が tok/s 最適化と **乗算で** 効く。

1. **量子化過思考ペナルティ（Overthinking Marker Logit Penalty — [Meta AI, arXiv:2606.00206](https://arxiv.org/html/2606.00206v1)、2026 年 8 月）**
   - **発見の核心**: 3–4 bit 量子化（PTQ）された思考モデルでは、失敗例の **最大 52%** で「途中の思考で正解に到達していたにもかかわらず、量子化による高 KL エントロピー点で `"wait"`, `"but"`, `"alternatively"` 等の過思考トリガーを引いてしまい、無駄な再検討ループへ陥る」ことが実証された。
   - **Strata での即適用**: 学習不要。`<think>` 中のみ過思考トリガートークン群（英語・日本語の逆接／再検討マーカー）へ軽微な負の logit bias（Strata は `logit_bias` 実装済み）を適用するだけで、**思考トークン数を 12〜23% 削減しつつ、量子化起因の過思考エラーを最大 58% 低減**（高速化と精度向上の両立）。
2. **EAT（Entropy After `</think>`）早期思考終了（[arXiv:2509.26522](https://arxiv.org/html/2509.26522v3)）**
   - 思考途中の節目に `</think>` 後の次トークンエントロピーを監視し、分散が収束した時点で思考を打ち切る学習不要手法。精度無劣化で **総トークン数 -12%〜-22%**。
3. **SpecExit（投機ドラフタ隠れ状態によるゼロオーバーヘッド早期終了 — [OpenReview, 2026](https://openreview.net/pdf?id=OTaUT4J1d4)）**
   - MTP / DFlash2 のドラフト隠れ状態から「思考終了シグナル」を同時予測することで、プロービング負荷ゼロで **生成長を最大 66% 削減（投機デコード単体比でエンドツーエンド最大 2.5× 高速化）**。なお単純な `</think>` 注入は再思考を誘発する場合がある（[arXiv:2609.03633](https://arxiv.org/html/2609.03633v1)）ため、終了直後の遷移バイアスと併用する設計が安全。

---

### B. ハードウェア／BIOS／ROCm 10.2.0 最終層の未掲載チューニング（3 項目）

4. **BIOS の Ryzen 7 9700X 内蔵 iGPU「UMA Framebuffer Size」を `64 MB`〜`128 MB` へ最小化**
   - 本環境は **9700X の iGPU を画面出力に使用** しているため、マザーボード BIOS の既定値（512 MB〜2 GB、または Auto で最大 4 GB）が 31.19 GB の実効 DDR5 RAM から恒常的に差し引かれている。画面表示専用なら `64 MB`〜`128 MB` で十分であり、**即座に 0.5〜1.5 GB の DDR5 RAM を奪還** して Pinned Expert Arena や 128K〜256K 文脈（および Qwen4-Flash）へ回せる。
5. **BIOS「Resizable BAR（Above 4G Decoding）」ON 確認 ＋ DDR5 `UCLK=MCLK` (1:1) ＆ 2 次タイミング（`tREFI` / `tRFC`）最適化**
   - **ReBAR ON**: RX 7800 XT の PCIe BAR 窓を 256 MB 制限から全 16 GB へ開放し、H2D エキスパート転送およびマップドホストメモリのボトルネックを排除。
   - **DDR5 帯域底上げ**: Ryzen 7 9700X 上の CPU 常駐 MoE 計算は完全に **DDR5 メモリ帯域律速** である。BIOS で `UCLK=MCLK`（1:1 同期）を確認した上で、`tREFI` 引き上げ・`tRFC` 詰め・`FCLK` 2000〜2133 MHz 安定化を行うと、Zen 5 の実効メモリ帯域が **+5〜12%** 伸び、そのまま CPU エキスパート decode 速度へ直結する。
6. **ROCm 10.2.0 `hipBLASLt 1.1.0` の `gfx11XX` 向け `swizzleA` / `extop` 活用（[ROCm 10.2.0 Changelog](https://rocm.docs.amd.com/en/latest/release/changelog.html)）**
   - ROCm 10.2.0 の `hipBLASLt 1.1.0` で新たに **`gfx11XX` 向け `extop` と `swizzleA`** が追加された。Wave 1 で `gfx1101` 専用 `hipBLASLt` チューニングテーブルを再生成する際、ROCm 10.2.0 環境で再キャリブレーションを行うことで最新の RDNA3 ソリューションを取り込める。

---

### C. 完全踏破宣言：理論調査の到達点と次のフェーズ

本ガイド（セクション 1〜14）をもって、以下 4 層の理論・コード調査は **完全に掘り切った**：
1. **`pengin0503/Strata`（`rx7800xt-opt`）全コードベース**（全 1,540 個の `STRATA_` スイッチ、全 CUDA/HIP/CPU/Inkling カーネル、全幾何ハードコード脱落、ビルド設定）
2. **本機ハードウェア全層**（RX 7800 XT `gfx1101` 60 CU / 64 KB LDS / 64 MB Infinity Cache / ReBAR ＋ Ryzen 7 9700X Zen 5 512-bit / 32 MB L3 / DDR5 / iGPU UMA ＋ NVMe `K:` ＋ Windows 11 WDDM / ROCm 10.2.0）
3. **2026 年 11 月時点の最新フロンティア論文群**（LeapQuant / DASC / TurboQuant / MoE-SpAc / DFlash2+DSpark / NanoSpec / REAP / ForgeMegakernel / 量子化過思考ペナルティ / EAT・SpecExit）
4. **Qwen4-35B-A3B ＆ 次期 Qwen4-Flash 向けオリジナル新発明 8 案**

これ以上の机上調査は収穫逓減領域に入る。ここからの真のブレイクスルーは、実機上で **Phase 0 の 1 変数 A/B 計測** と **`STRATA_VERIFY_PROFILE=1` / `STRATA_PREFILL_TIMING=1` の実プロファイル取得** を行い、実測データで勝ち残った項目から Wave 1〜3 を実装していくフェーズにある。
