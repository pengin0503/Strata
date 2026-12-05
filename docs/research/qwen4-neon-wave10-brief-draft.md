# AGY_BRIEF_PC_WAVE10_INSTANT_AND_FIXES — Zero-Code 即効施策 & 低リスク不具合修正ブリーフ

対象リポジトリ: `pengin0503/strata`（ブランチ `rx7800xt-opt`、ベースライン `142cdfe` / `w9_final`）
対象環境: Windows 11 / AMD Ryzen 7 9700X（8C/16T, 32 GB DDR5-5600）/ AMD Radeon RX 7800 XT（`gfx1101`, 16 GB GDDR6, WDDM 予算 15,408 MiB, ヘッドレス計算専用）/ NVMe SSD

## 0. 絶対順守ルール（Pre-Flight & 停止条件）

1. **`ink_*` 完全非改変**: 全コミット後に下記 PowerShell チェックを実行し、**出力が 0 行**でなければ即座に作業中止・差し戻しすること。
   ```powershell
   git diff --name-only 142cdfe | Select-String -Pattern '(^|/|\\)ink_'
   ```
2. **全新規コードは opt-in（既定 OFF）**: 環境変数未設定時の挙動・出力トークン列は `142cdfe` とビット完全一致を維持すること。
3. **厳格品質ゲート**:
   - Bit-Exact 項目（Phase 0-A〜D, Phase 1〜3 大半）: **Greedy Top-1 出力 MD5 完全一致**、128K/256K Needle **3/3**、Decode 中の追加 SSD 読込 **0 B**。
   - 非 Bit-Exact 項目（`--kv k8v4`, `STRATA_QSA_IDX_FP16=1`）: 個別測定で **`ΔKLD ≤ 0.006`** かつ 128K/256K Needle **3/3**。
4. **自動計測ツール**: 同梱の `strata_wave_bench.py` を使用し、Decode/Prefill tok/s、VRAM スロット数、Peak Working Set、Peak System RAM、SSD Read/Write バイト数、Greedy Top-1 MD5 を自動記録すること。

## 1. Phase 0: コード変更ゼロ即効 A/B マトリクス（`142cdfe` バイナリそのまま実行）

ベースライン `w9_final` の 12 環境変数＋CLI（`--mtp mtp-rt-q4 --spec 3 --expert-cache auto --kv int8 --prefill 4096 --vram-reserve-mib 512`）に対し、**1 ブロックずつ** A/B 比較し、勝者のみ次ブロックへ繰り越す。

### Phase 0-A: RAM 大幅削減 & SSD ウェア根絶（最優先）

```powershell
# A1: --resident-experts + 起動プローブ停止 + アイドルキープアライブ停止
python strata_wave_bench.py --exe .\build\Release\strata.exe --case-name 32k_ja `
  --cand-label p0a_resident `
  --cand-env STRATA_PLE_PROBE=0 STRATA_SSD_KEEPALIVE=0 `
  --cand-cli --resident-experts

# A2: 余剰 RAM で PLE RowCache を 94 MiB -> 376 MiB へ拡大（SSD ランダムリード削減）
python strata_wave_bench.py --exe .\build\Release\strata.exe --case-name 32k_ja `
  --cand-label p0a_resident_ple376m `
  --cand-env STRATA_PLE_PROBE=0 STRATA_SSD_KEEPALIVE=0 `
  --cand-cli --resident-experts --ple-row-cache 4194304
```

- **採択基準**: Peak Sys RAM が `~24.6 GB → ~14.5–16.5 GB`（Working Set `~14.9 → ~6.5–7.5 GiB`）へ低下し、32K/128K/256K 速度劣化なし（±1% 以内）、Top-1 MD5 一致、Decode 中 SSD I/O 増なし。

### Phase 0-B: `gfx12` 限定だった HIP Graph / Prefill VRAM 既存スイッチ解放（bit-exact）

```powershell
# B1: STRATA_ONE_TOKEN_COMMIT=1 単独安全確認（単体切り分け）
python strata_wave_bench.py --exe .\build\Release\strata.exe --case-name 32k_ja `
  --cand-label p0b1_one_tok_commit --cand-env STRATA_ONE_TOKEN_COMMIT=1

# B2: HIP Graph ノード融合群（verify.cpp:450-567）
python strata_wave_bench.py --exe .\build\Release\strata.exe --case-name 32k_ja `
  --cand-label p0b2_fuse_graph `
  --cand-env STRATA_FUSE_WAIT=1 STRATA_FUSE_HITS=1 STRATA_HEAD_MIX_MULTI=1 STRATA_ONE_TOKEN_COMMIT=1

# B3: Prefill VRAM 削減スイッチ（prefill.cpp:844, 2263, 3759）— 128K / 256K でスロット回復を確認
python strata_wave_bench.py --exe .\build\Release\strata.exe --case-name 128k_needle `
  --cand-label p0b3_pf_vram `
  --cand-env STRATA_PF_HC_REGION=1 STRATA_EMB_REUSE_ACCOUNT=1
```

### Phase 0-C: `STRATA_WMMA_UNSLOTH` vs `STRATA_WMMA_GEMM_V2` シャドウ解消 A/B

`wmma_gemm.cu:430-458` により `UNSLOTH=1` が `V2=1` を完全シャドウしているため、16K Prefill で純粋比較する（Phase 3 の `[68]` 修正後に再度比較）。

```powershell
python strata_wave_bench.py --exe .\build\Release\strata.exe --case-name 16k_prefill `
  --cand-label p0c_wmma_v2_only --cand-env STRATA_WMMA_UNSLOTH=0 STRATA_WMMA_GEMM_V2=1
```

### Phase 0-D: Windows PAL ランタイム & 既存 `STRATA_L3_PF` 検証

```powershell
# D1: PAL_ALWAYS_RESIDENT=1 + PAL_PREPINNED_MEMORY_SIZE=512 (512 KB, 既定64 KBの8倍)
python strata_wave_bench.py --exe .\build\Release\strata.exe --case-name 32k_ja `
  --cand-label p0d1_pal --cand-env PAL_ALWAYS_RESIDENT=1 PAL_PREPINNED_MEMORY_SIZE=512

# D2: GPU_MAX_HW_QUEUES=6 vs 既定 4（32K/128K で tok/s とジッタ比較）
python strata_wave_bench.py --exe .\build\Release\strata.exe --case-name 32k_ja `
  --cand-label p0d2_hwq6 --cand-env GPU_MAX_HW_QUEUES=6

# D3: 既存 CPU L3 プリフェッチ（generate.cpp:1594）の UD-IQ3_S 実測
python strata_wave_bench.py --exe .\build\Release\strata.exe --case-name 128k_needle `
  --cand-label p0d3_l3pf --cand-env STRATA_L3_PF=1
```

### Phase 0-E（分離・非 Bit-Exact）: `--kv k8v4` 単独品質ゲート検証

Phase 1–3 の bit-exact 検証へ誤差を混ぜないため単独評価し、**`ΔKLD ≤ 0.006` かつ 128K/256K Needle 3/3** を満たした場合のみ長文オプションとして記録する。

## 2. Phase 1: Host RAM・OS キャッシュ汚染・起動時間パッチ（全 opt-in, `ΔKLD = 0`）

| 変数名（既定 OFF） | 対象ファイル・行番号 | 実装仕様 | 期待効果 |
|---|---|---|---|
| `STRATA_RESIDENT_SEAL_UNMAPPED=1` | `engine/src/program/generate.cpp:12117`<br>`engine/src/core/expert_source.cpp:3128-3142` | 補集合 100% RAM 常駐完了後、`end_startup_unbuffered()` の `map_view()` 再マップをスキップして `direct_` ハンドルを閉じる `close_startup_unbuffered_no_remap()` を呼ぶ | OS ファイルキャッシュ再膨張を完全遮断（Peak Sys RAM ~12.5–14.5 GB） |
| `STRATA_ARENA_FIX_PIN_FALLBACK=1` | `engine/src/core/expert_source.cpp:6817, 6833, 6918` | `need_ranges.size() > 512` でクリアされた際、`padded_ = false; pad_ = {};` へ戻し通常 `PinnedArena` 経路＋`load_experts_direct` を復活させる | Arena モード時の OS キャッシュ汚染 **-2〜4 GB** 除去＋層単位 PCIe DMA 復活 |
| `STRATA_HIP_ASYNC_PRELOAD=1` | `engine/src/core/expert_cache.cpp:864-898`<br>`engine/src/program/generate.cpp:9793-9816` | `fill_slot_blocking()` を 2 スロット（~4 MiB）ピン留めリング＋専用 `hipStream_t` / `hipEvent_t` でダブルバッファ非同期 H2D 化 | 起動時 VRAM 充填（7,008 スロット）を **~2× 高速化** |
| `STRATA_GGUF_HEADER_CACHE=1` | `engine/include/strata/artifact/gguf_reader.hpp:404` | パス→`std::shared_ptr<const GgufIndex>` のプロセス内キャッシュを追加し 4 回以上の多重パースを 1 回へ集約 | 起動時間 -0.2〜0.5 s、起動時 SSD メタ読込削減 |

## 3. Phase 2: ゼロ劣化 VRAM 回収 & 512K プリフィルピーク対策（全 opt-in）

| 変数名（既定 OFF） | 対象ファイル・行番号 | 実装仕様 | 期待効果・注意点 |
|---|---|---|---|
| `STRATA_MTP_KV_RING=1` | `engine/src/core/layer.cpp:738-756`<br>`engine/src/core/mtp.cpp:513-538` | `g_kv_resident <= 0` でも `ring_cells > 0`（未指定時 4096）なら `mode=2` リング KV を返し、MTP 用フル KV＋未使用 `idx_pooled` を排除 | 512K で **-587 MiB (+408 slots)**、1M で **-1,180 MiB (+819 slots)**、`ΔKLD = 0`（※Wave 11 DFlash 2 予算へ二重計上しないこと） |
| `STRATA_QSA_SEL_BATCH=64` | `engine/src/prefill/prefill.cpp:1596, 1926, 2807, 3770` | `sel_batch`（固定 256）を 64 へ縮小し `bytes_needed_impl` と共通ヘルパ統一 | 512K/1M の `sel_scores` ピークを 128→32 MiB / 256→64 MiB へ抑制（**`PAL_ALWAYS_RESIDENT=1` 512K 検証の必須前提**、`ΔKLD = 0`） |
| `STRATA_QSA_IDX_FP16=1` | `engine/src/core/layer.cpp:799, 898`<br>`engine/src/kernels/cuda/qsa_select.cu` | `idx_pooled` を FP32 → FP16 格納＋スコア計算時 `__half2float` | 512K で **-320 MiB (+222 slots)**、1M で **-640 MiB (+444 slots)**＋帯域半減（※個別に `ΔKLD ≤ 0.006` & Needle 3/3 検証必須） |

## 4. Phase 3: RDNA3 カーネル不具合修正 & 競合マイクロ修正（全 opt-in, `ΔKLD = 0`）

1. **`STRATA_L2_PF=2`（Wave32 コアレス化 MALL プリフェッチ）**: `engine/src/kernels/cuda/verify_kernels.cu:1973-1986` の 16 KB/thread ストライドを `for (uint64_t line = tid; line < total_lines; line += stride)` の連続 128 B ライン走査へ変更。`STRATA_PF_HC_REGION=1` との組合せを A/B 実測（64 MB MALL 競合チェック）。
2. **`STRATA_DP4A_LDS_PAD=1`（LDS バンクコンフリクト修正）**: `engine/src/kernels/hip/hip_unsloth_dp4a.cu:413, 480` の `__shared__ float res[kLdsNt][64]` を `[68]` へ変更。完了後、`UNSLOTH=1 (修正済)` vs `UNSLOTH=0, V2=1` の最終勝者を確定。
3. **`Speedy 6a2ac42` & `Avalon 5f1cdc7` 堅牢化マイクロ修正**: `native_router.cu` の不要ブロックバリア削除、`shared_expert.cu` の `native == nullptr` ガード、`conversation_snapshot.cpp` の短ヘッダ (<512 tok) チェックポイント省略・予備バッファ再利用。

## 5. 最終検証・ロールバック基準

- 各 Phase 完了ごとに `32k_ja`, `32k_code`, `16k_prefill`, `128k_needle`, `256k_needle` を `strata_wave_bench.py` で実行し、結果を `docs/research/qwen4-wave10-results.md` へ記録する。
- **即座ロールバック条件**: (1) `ink_*` 差分が 1 行でも発生、(2) bit-exact 項目で Greedy Top-1 MD5 不一致、(3) 非 bit-exact 項目で `ΔKLD > 0.006` または Needle < 3/3、(4) `PAL_ALWAYS_RESIDENT=1` で WDDM OOM または 32 GB RAM ページング発生、(5) Decode 中に SSD Read が増加。
