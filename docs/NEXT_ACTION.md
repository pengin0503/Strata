# NEXT ACTION — Windows 11 RX 7800 XT 実行手順（常にこれだけ見ればOK）

**対象ブランチ:** `feat/pr12-rx7800xt-consolidation-ledger-and-upstream-p0`（PR #12: PR #8〜#11 + 上流 #7927/#8212/#8213/#8280 完全統合済み）  
**事前確認:** 過去の成功・失敗と禁止設定は [`docs/RX7800XT_MEASURED_LEDGER.md`](RX7800XT_MEASURED_LEDGER.md) に全集約済み。

---

## Step 1: 1コマンドで全22パッチ適用 ＋ ビルド ＋ ホスト単体テスト

Windows PowerShell（`K:\Strata`）で以下を実行してください。

```powershell
git fetch origin
git checkout feat/pr12-rx7800xt-consolidation-ledger-and-upstream-p0
powershell -ExecutionPolicy Bypass -File .\tools\APPLY-PR12-WIN11.ps1
```

確認事項:
- 全 22 パッチが **0 コンフリクト / `.rej` 0 件** で適用されること
- `GPU_MAX_HW_QUEUES` が **未設定** であること
- `strata.exe`（`gfx1101` Release `-O3`）と Python セルフテスト（`test_make_profile.py` 含む）が全 PASS すること

---

## Step 2: 優先度順の実測（`agy` へそのまま渡せる実行順）

共通厳守ルール:
- `STRATA_HIP_SAFE_CAP_MIB=14848`（14.50 GiB 上限）
- **`GPU_MAX_HW_QUEUES` は絶対に未設定**
- `alesha-v3`（ループ系）・`STRATA_QSA_SEL_BATCH=64`・`STRATA_L2_PF=2` は **不採用確定済みのため測定対象外**
- 各 A/B はウォームアップ 1 回＋交互 3 回の中央値、出力トークンハッシュ（ΔKLD=0 確認）を記録

1. **P0-1: PR #9〜#10 カーネル群 A/B（`BENCH-PR9-PR10-WIN11.ps1` 修正版）**
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\tools\BENCH-PR9-PR10-WIN11.ps1
   ```
   - 対象: `STRATA_ROUTER_W32_NOSPILL=1`, `STRATA_L2_PF=3`, `STRATA_HIP_SPLIT_GREEDY=1`, `STRATA_HIP_WARP_Q8K=1`, `STRATA_GFX1101_EW_FUSE=1`, `STRATA_RDNA3_SCOPED_DOORBELL=1`, `STRATA_GFX1101_MOE_VEC4=1`, `STRATA_ROPE_WAVE32_FAST=1`, `STRATA_QSA_SEL_NT=1`, `STRATA_RDNA_MMVQ_NT=1`
2. **P0-2: Wave 25 RDNA3 カーネル群 A/B（`VERIFY-WAVE25-RX7800XT.ps1`）**
   - 対象: `STRATA_GFX1101_DECODE_BUNDLE=1`, `STRATA_MMVF_WAVE=1`, `STRATA_Q8_WAVE=1`, `STRATA_ATTN_RDNA3_DPP=1`, `STRATA_KV_Q8_RDNA3_WIDE=1`, `STRATA_DP4A_R2=1`, `STRATA_PLE_HOT_CACHE_MB=512`, `STRATA_PF_KQ_OCC=1`（上流 #8280: K-quant Prefill 占有率）
3. **P0-3: DFlash2 Causal（上流 #7927 + Wave 25） vs MTP `--spec 3`**
   - `RadixArk/Qwen4-35B-A3B-Dflash2` パックを用意し、`--draft dflash2 --draft-tap block-input --spec 6 --draft-conf 0.35`（`STRATA_DF2_ATTN_MODE` 既定 = `causal`）で MTP `--spec 3` と速度・空きVRAM・出力一致を比較。
4. **P0-4: Knapsack (`hits/MiB`) プロファイル監査＆再構築（上流 #8213 + #8212）**
   - 既存プロファイルが未校正のダミー配列でないか即時診断:
     ```powershell
     python terminal\tools\make_profile.py --audit K:\Qwen4-35B-A3B\expert-profile.bin
     ```
   - 128K/256K `--kv-grow` や VRAM 逼迫時（部分常駐・Qwen4-Flash 125B）に、`--dump-routing` トレース＋`--gguf` で Knapsack プロファイルを生成し、さらに `--expert-profile-save` 実行時に `STRATA_PROFILE_KNAPSACK=1` で A/B 比較:
     ```powershell
     python terminal\tools\make_profile.py routing.bin --gguf K:\Qwen4-35B-A3B\qwen4-35b-a3b-trunk40.gguf --no-base --out K:\Qwen4-35B-A3B\expert-profile-knapsack.bin
     ```
5. **P1-1: Win11 コールドスタート先読み & Serve SSE / Thinking 効率化**
   - コールドスタート: `STRATA_WIN32_PVM_BLOB=1` + `STRATA_IO_PF_SORT_CONF=1`
   - `strata serve`: `STRATA_SSE_FAST=1` + `STRATA_SSE_COALESCE_FIRST=1`、`STRATA_THINK_HESITATION_PENALTY=-2.0` + `STRATA_THINK_DEFAULT_BUDGET=4096`
6. **P1-2: 勝ちスイッチ全統合 Combo 確定 → `docs/RX7800XT_MEASURED_LEDGER.md` へ追記**

---

## 過去のブリーフ・レポート索引（履歴参照用）
- 詳細計測プロトコル原案: `docs/AGY_BRIEF_PC_PR9_PR11_MEASURE.md`（注: `STRATA_QSA_SEL_BATCH=64` は不採用確定につき省略）
- Wave 10–15 実測レポート: `agy_wave10_to_wave15_bench_report.md`, `agy_rx7800xt_wave15_followup_report.md`
- Wave 1–9 / Wave 25 / 50-Agent 監査レポート: `docs/research/`
