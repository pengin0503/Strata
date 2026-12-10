# Track 1 実装ブループリント: RDNA 3 (`gfx1101`) `64x32` WMMA Prefill GEMM + On-the-Fly LDS 復号 + 動的 Prefill Chunk

- **最終更新**: `2026-12-10`
- **対象ノード**: `N5_TRACK1_PREFILL_WMMA_LDS`（最優先・目標: `16K prefill 1,788.6 -> >= 3,000 tok/s`, `ΔKLD <= 0.005`, `0-SSD`）
- **対象ファイル**: `engine/src/prefill/wmma_gemm.cu`, `wmma_gemm.h`, `gemm.cu`, `prefill.cpp`, `prefill_env_config.hpp`（保護パス `engine/src/mix/` は非改変）

---

## 1. `64x32x32` RDNA 3 WMMA タイル設計（Wave32 / 128 threads = 4 warps/WG）

### 1.1 スレッド・ワープ割り当て
- **Block / WG サイズ**: `128 threads`（`4 × Wave32`）
- **出力タイル**: `BM = 64`, `BN = 32`, `BK = 32`
- **ワープ分割**: `2 × 2`（各ワープが `32 × 16` の出力サブタイルを担当）
  - 各ワープは `v_wmma_f32_16x16x16_f16` を M 方向 `2` 枚 × N 方向 `1` 枚 × K 方向 `2` 回（`BK=32`）= **4 WMMA / K-step** 発行
  - アキュムレータ: 各ワープ `2 × 1 × 8 = 16 VGPRs`（`f32` 固定で精度劣化・NaN を防止）
  - A/B フラグメント: 合計 `<= 32 VGPRs` → 総 VGPR 使用量を **`<= 80–96 VGPR/lane`** に収め、スクラッチスピル `0` かつ高占有率を維持

### 1.2 ダブルバッファ LDS レイアウト & バンクコンフリクト回避
- **RDNA 3 LDS**: `64 KiB / CU`（`128 KiB / WGP`）、32 バンク（4 B 幅）
- **パディング幅**: `BK_PAD = BK + 8 = 40 halfs`（`80 B = 20 banks`）
  - 無パディング（`32 halfs = 64 B = 16 banks`）では行間ストライドが 32 バンクの約数になり 2-way/4-way バンク衝突が発生する
  - `40 halfs` パディングにより `ds_read_b128` 時のバンク衝突を解消
- **ダブルバッファ LDS 消費量**:
  - `A_lds[2][64][40]`（FP16） = `2 × 64 × 40 × 2 B = 10,240 B`
  - `B_lds[2][32][40]`（FP16） = `2 × 32 × 40 × 2 B = 5,120 B`
  - **合計**: **`15,360 B`（`15.0 KiB / WG`）** → `64 KiB / CU` に対して最大 **4 WG / CU（16 waves / CU）** が LDS 制約なしで常駐可能

### 1.3 On-the-Fly レジスタ復号（VRAM 追加消費 `0 MiB`）
- 従来の「事前 FP16 展開バッファを VRAM に確保する方式」は 16 GiB VRAM を圧迫するため不採用。
- `global_load_b128` で量子化ウェイト（`MIX1` / `mix.mad1` 対称 `[-126, 126]`）をレジスタへ読み込み、**レジスタ上で FP16 復号してから `B_lds` へ格納**する。
- **利点**:
  1. 追加 VRAM `0 MiB`（`192K/256K` 長文脈でも安全天井を圧迫しない）
  2. Global メモリ帯域を量子化ビット幅のまま維持しつつ、演算器は `v_wmma_f32_16x16x16_f16` でフル稼働

---

## 2. 60-CU Grid 調整（Tail Effect 回避）
- Grid 次元: `grid_x = ceil(N / 32)`, `grid_y = ceil(M / 64)`
- `grid_x × grid_y` が `60` をわずかに超える形状（例: `61–75 WG`）では、2 波目で大半の CU が遊休するため、条件に応じて `Split-K = 2` または `BN = 16` へ切替え、実効波数を `>= 2.0 WG/CU`（`120+ WG`）へ引き上げる。

---

## 3. 16 GiB 動的 Prefill Chunk 計算式（`prefill.cpp`）

```text
safe_ceiling_mib = (os_profile == "ubuntu_2404_headless") ? 15360 : 14848
kv_vram_mib      = (ctx_len / 1024.0) * 7.68   // k8v4 (192K=1474.6 MiB, 256K=1966.1 MiB)
headroom_mib     = safe_ceiling_mib - model_vram_mib - kv_vram_mib - fixed_scratch_mib
chunk_tokens     = clamp(floor(headroom_mib / per_token_act_mib), 128, 2048)
```

| コンテキスト長 | `k8v4` KV 消費 | 推奨 Chunk 上限目安（Display `14,848 MiB`） | 狙い |
| --- | --- | --- | --- |
| `<= 32K` | `<= 246 MiB` | `1024 – 2048` | WMMA 演算密度を最大化（`16K >= 3,000 tok/s`） |
| `64K – 128K` | `492 – 983 MiB` | `512 – 1024` | 速度とピーク VRAM の両立 |
| `192K – 256K` | `1,475 – 1,966 MiB` | `256 – 512`（動的クランプ） | `peak_vram <= safe_ceiling` と `0-SSD` を絶対維持 |

---

## 4. 検証ゲート（順序厳守）
1. 単体パリティ: `gemm_f32_parity.cu` / `gemm_bf16_parity.cu`（`max_abs_err`・NaN 0）
2. ISA 監査: `/opt/rocm/llvm/bin/llvm-objdump -d --mcpu=gfx1101`（`scratch_store/load == 0`, `VGPR <= 96`, `ds_read_b128` 確認）
3. 実測 A/B: `bash tools/BENCH-XESTRATA-MIX-S-AB.sh`（`16K prefill >= 3,000 tok/s`, decode 非劣化）
4. 品質・長文脈ゲート: `python3 tools/agy_kld_regression_guard.py`（`ΔKLD <= 0.005`）+ `bash tools/LINUX-LONGCTX-NEEDLE-BENCH.sh`（Needle `3/3`）+ `bash tools/ZERO-SPILL-AUDIT-LINUX.sh`（`0-SSD`）
