# `strata-q4-lite.exe` (`.strata`) vs `strata.exe` (GGUF) — RX 7800 XT 直接対決ガイド（PR #13）

**目的:** 既存の `strata.exe`（GGUF `UD-IQ3_S`・PR #12 の全最適化）を **一切壊さず・一切改変せず** に、上流 `Niko1221/Strata 0.1.75.2` の独立エンジン **`strata-q4-lite.exe`**（`.strata` Compact / Balanced 専用）を横並びでビルドし、RX 7800 XT 実機で直接 A/B 比較してどちらが優れているかを即決します。

## 含まれる上流 `q4lite` 最新最適化（PR #13 統合済み）

| 上流 PR | 内容 | 狙い（RX 7800 XT 16 GB） | 制御スイッチ |
|---|---|---|---|
| **#8285** | `Q4Mtp::init` の弾性 `KvElastic` 化 | 128K で **-240 MiB**、256K で **-496 MiB** の起動 VRAM 削減（1/1 完全一致） | 既定 ON（比較戻し: `STRATA_Q4_NO_ELASTIC_MTP=1`） |
| **#8284** | ネイティブ BF16 ルータ & GDN a/b | **-47.7 MiB** VRAM 削減、Decode 帯域半減（+0.8–1.4%、ビット完全一致） | 既定 ON（比較戻し: `STRATA_Q4_NO_BF16_ROUTER=1`） |
| **#8282** | `--draft-vocab` ゼロ再パック MTP ヘッド | 多言語（日本語）・コードで **+4.2%〜+12.0%** Decode 向上（VRAM 増加 0.17 MiB） | **opt-in** CLI `--draft-vocab <bin>` |
| **#8236** | `STRATA_Q4_MOE_TC_MODE=20`（HIP 共有メモリ scale） | HIP MoE Prefill のグループスケール読出削減（Radeon 780M で 4K **-5%**） | **opt-in** `STRATA_Q4_MOE_TC_MODE=20` |
| **#8237** | `STRATA_Q4_HC_UPMIX=1`（`gfx11` WMMA 融合） | Hyper-Connection up+mix を `gfx11` WMMA 1 カーネル化（4K **-5%**） | **opt-in** `STRATA_Q4_HC_UPMIX=1` |

## 実行手順（Windows 11 PowerShell / `K:\Strata`）

### 1. 無破壊インポート ＋ ビルド ＋ ホスト単体テスト（1 コマンド）
```powershell
git fetch origin
git checkout feat/pr13-q4lite-side-by-side-rx7800xt
powershell -ExecutionPolicy Bypass -File .\tools\IMPORT-AND-BUILD-Q4LITE-WIN11.ps1
```
- 成果物: `build-q4lite-gfx1101\strata-q4-lite.exe`（既存の `strata.exe` とは完全別ディレクトリ）
- `GPU_MAX_HW_QUEUES` は自動で未設定、ROCm device bitcode（上流 #8010 対策）も自動指定されます。

### 2. `.strata` vs GGUF 直接対決ベンチマーク
```powershell
# まずは Dry-Run でコマンド確認
powershell -ExecutionPolicy Bypass -File .\tools\BENCH-Q4LITE-VS-GGUF-WIN11.ps1 -DryRun

# 実測実行（パスは手元の .strata / PLE / MTP に合わせて調整）
powershell -ExecutionPolicy Bypass -File .\tools\BENCH-Q4LITE-VS-GGUF-WIN11.ps1 `
  -ModelStrata "K:\Qwen4-35B-A3B\Qwen4-35B-A3B-Balanced.strata" `
  -PleGguf "K:\Qwen4-35B-A3B\Qwen4-35B-A3B-PLE-Q4.gguf" `
  -MtpStrata "K:\Qwen4-35B-A3B\Qwen4-35B-A3B-MTP.strata"
```

### 3. 判定基準（`docs/RX7800XT_MEASURED_LEDGER.md` に記録）
- 比較対象: `rx7800xt-opt` / PR #12 の `strata.exe`（GGUF `UD-IQ3_S`: 32K Decode `ja 117.60 / code 142.99 tok/s`, 16K Prefill `3,953–4,086 tok/s`, 96K Prefill `3,639 tok/s`）
- 同じプロンプト・同じ `--max-ctx`（32K / 128K）・同じ Safe HIP Cap（`14848 MiB`）で、**Decode tok/s・Prefill tok/s・空き VRAM・日本語品質** を比較し、勝者を主軸エンジンとして採用してください。
