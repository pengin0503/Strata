# AGY Brief: Wave 10+ v7.0 Addendum (RX 7800 XT / Qwen4-35B-A3B / Zero-SSD)

対象ブランチ: `pengin0503/Strata` (`rx7800xt-opt` / PR `feat/qwen4-v7-master-wave10-plus`)
参照マスターレポート: `docs/research/qwen4-35b-a3b-rx7800xt-master-v7-2026-12-05.md`（全56領域・Wave 1〜7 統合）

## 0. 不変ルール（厳守）
1. `ink_*`（188ファイル）は一切編集しない。
2. 新規スイッチ・最適化はすべて既定 OFF（オプトイン）とし、OFF 時は `w9_final` とビット完全一致を維持する。
3. 品質ゲート: `ΔKLD ≤ 0.006`、Greedy Top-1 一致、128K / 256K / 512K Needle 3/3。
4. 推論中 SSD I/O = 0 B（PLE 含め完全脱 SSD）。

## 1. Wave 4–7 監査による Wave 10 既知計画への必須訂正
- **`GPU_MAX_HW_QUEUES=6` は絶対禁止**（TheRock #9306 / #9241 / Strata #3770: ハング・ディスパッチ 2.1→6.8 µs 劣化・100% アイドルスピン）。必ず **`=1`**（VRAM 常駐）または **`=2`**（ハイブリッド＋MTP）で A/B 計測すること。
- **本家 PR `#8020`–`#8023` は `.strata` (`engine/src/q4lite/`) 専用のため cherry-pick 不可**。クリーン適用対象は **`#7999`**（DFlash 2 >8-row ワイド verify）と **`#8028`**（`kv_append_steps` 2D バッチ化）。**`#8024` (`STRATA_GDN_FWD2`)** は `engine/src/prefill/gdn_chunk.cu:535` の HIP スタブ解除コミットを先に移植してから適用すること。
- **RDNA 3 `hipcc` 正しいフラグ**: `-mno-wavefrontsize64`（`-mwavefrontsize32` は不可）、`--offload-arch=gfx1101`（`:xnack-` 不可）。GDN カーネルで `v_dot4_i32_i8` を使う場合は ROCm #6126 回避のため **`__builtin_amdgcn_sudot4`** を必須使用。
- **不採用確定**: OPTIC（$L=1$ で崩壊）、Kascade / HISA（4 層ストライド QSA でドリフト＆Needle Dilution）、DFloat11 / rANS（量子化 GGUF で 0% 圧縮・2.5–3.2× 減速）、9700X iGPU オフロード（表示専用）、512K/1M YaRN（Qwen4 はネイティブ 1M 学習済）。

## 2. 本 PR で追加済みの実装・ツール（PC で即ビルド＆A/B 計測）
1. **`STRATA_PLE_RAM_NOPIN=1`**（`engine/src/ngram/ple_reader.cpp`）:
   - Windows `VirtualAlloc`（`VirtualLock` なし）で PLE-Q4（11.52 GB）を非ピン留め RAM 常駐化し、推論中 SSD I/O を 0 B 化。Wave 10 の `--resident-experts` と併用して Peak RAM 22.5–25.5 GB 圏内で脱 SSD 検証。
2. **`STRATA_MOE_DECOUPLED_K1` / `STRATA_MOE_DECOUPLED_K2`**（`engine/src/kernels/cuda/router_top10.cu`）:
   - Decoupled Reference-Set Renormalization（`arXiv:2609.04575`）。`K1=6, K2=16`（帯域 -25%）および `K1=4, K2=16`（帯域 -50%）を `w9_final` と A/B 比較（KLD・MMLU・Needle 3/3 計測）。
3. **`tools/tune_hipblaslt_safe.ps1`**:
   - Win11 ROCm 10.2.0 で Strata #1233 を回避する 1 ケース 1 プロセス `tune_hipblaslt` ラッパー。生成 JSON を `STRATA_HIPBLASLT_TUNING` へ渡しコールドプリフィル含め A/B 確認。
4. **`tools/zero_spill_audit.ps1`**:
   - `gfx1101` Wave32 カーネルの VGPR/SGPR スピル 0・Scratch 0 を自動監査。
5. **`tools/phase_x_thinking_proxy.py`**:
   - ハード `</think>` 上限、動的 EN Quote-and-Think / Native JA ルーティング、Factored CoVe（$\le 2,048$ tok 密注意検証）、DeepConf-high + V1-Infer を提供するゼロ依存プロキシ。
6. **`tools/shinkaevolve_gfx1101_eval.py`**:
   - 夜間 8 時間で GDN / Octave KV / QSA / MoE の `gfx1101` HIP カーネルを自律進化させる 5 段階評価ハーネス。

## 3. PC での実行チェックリスト（ROCm 10.2.0 / Adrenalin 26.11.2）
```powershell
$env:HIP_VISIBLE_DEVICES = "0"
$env:GPU_MAX_HW_QUEUES = "2"           # ハイブリッド+MTP (=1 for VRAM-only, NEVER 6)
$env:GPU_STREAMOPS_CP_WAIT = "1"
$env:HSA_ENABLE_SDMA_GPU_POLL = "1"
$env:PAL_ALWAYS_RESIDENT = "1"
$env:HIP_FORCE_DEV_KERNARG = "1"
$env:HSA_ENABLE_MWAITX = "0"
$env:HSA_OVERRIDE_CPU_AFFINITY_DEBUG = "0"
$env:STRATA_PLE_RAM_NOPIN = "1"        # 脱SSD検証時
```
- 9700X は 7+1 物理コア固定（Core 0 GPU ディスパッチ専用、Core 1–7 CPU MoE）、日本語運用時は `mattyatea` `NoZhLeak` `w=0` パッチ＋`top_k <= 20` を適用。
