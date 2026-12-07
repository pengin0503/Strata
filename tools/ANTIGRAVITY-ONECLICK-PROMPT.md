# Google Antigravity (`agy`) ワンクリック検証プロンプト集 — RX 7800 XT Bare-Metal Linux

> **対象環境**: Bare-Metal Ubuntu 24.04.5 LTS (GA 6.8) + ROCm 10.2.0 (`gfx1101`) + AMD Radeon RX 7800 XT 16 GB + AMD Ryzen 7 9700X (8C/16T) + 32 GB DDR5-5600  
> **対象リポジトリ / ブランチ**: `pengin0503/Strata` / `feat/rx7800xt-breakthrough-phase-abc`  
> **共通ハイジーン**: `HSA_OVERRIDE_GFX_VERSION` と `GPU_MAX_HW_QUEUES` は**常に未設定**（ネイティブ `gfx1101` 運用）。

各セクションのコードブロックをそのまま **Google Antigravity (`agy`)** にコピー＆ペーストして実行してください。上から 1 → 2 → 3 → 5 の順に実行し、異常発生時のみ 4 を貼り付けます。

| # | 用途 | 主な対象スクリプト |
|---|---|---|
| **1** | 初回フルセットアップ | `APPLY-WAVE-OW-LARGE-PATCHES.sh --apply` / `SETUP-UBUNTU2404-ROCM102-RX7800XT.sh` |
| **2** | モデル一括ダウンロード | `DOWNLOAD-QWEN4-STACK-LINUX.sh` |
| **3** | 6 ステージ全自動ビルド＆検証 | `AGY-VERIFY-RX7800XT-LINUX.sh --write-report` / `ROCM-TELEMETRY-WATCH-LINUX.sh` / `BENCH-JAPANESE-QUALITY-LINUX.sh` |
| **4** | 失敗時の自動トリアージ | `base_w9` 不変ルール / KLD `> 0.005` ロールバック / `TUNE-HIPBLASLT-GFX1101-LINUX.sh` |
| **5** | 日常運用サーバー起動＆常駐化 | `SERVE-RX7800XT-LINUX.sh` / `INSTALL-SYSTEMD-USER-SERVICE.sh` |

---

## 1. 初回フルセットアップ（リポジトリ同期 ＋ 大型パッチ適用 ＋ OS/ROCm チューニング）

Ubuntu 24.04.5 LTS + ROCm 10.2.0 起動直後に最初に貼り付けます（適用後は `render`/`video` グループと `memlock unlimited` 反映のため再ログイン推奨）。

```text
Bare-Metal Ubuntu 24.04.5 LTS + ROCm 10.2.0 (RX 7800 XT gfx1101 16 GB / Ryzen 7 9700X / 32 GB RAM) 上で、Strata の初回フルセットアップを順番に実行してください。

【前提ルール】
- `HSA_OVERRIDE_GFX_VERSION` と `GPU_MAX_HW_QUEUES` は必ず `unset` を維持すること。
- 変更系スクリプトは原則 `--dry-run`（対応していれば）で事前確認してから `--apply` を実行すること。

【実行手順】
1. リポジトリ同期（`~/Strata` が未作成なら `https://github.com/pengin0503/Strata.git` を clone）:
   - `git fetch origin`
   - `git checkout feat/rx7800xt-breakthrough-phase-abc`
   - `git pull --ff-only origin feat/rx7800xt-breakthrough-phase-abc`
   - `chmod +x tools/*.sh`
2. Wave O–W 大型パッチ適用:
   - `./tools/APPLY-WAVE-OW-LARGE-PATCHES.sh --help`（および `--dry-run` があれば先に確認）
   - `./tools/APPLY-WAVE-OW-LARGE-PATCHES.sh --apply`
   - `git status --short` で意図しない未追跡・競合がないか確認。
3. OS / ROCm 10.2.0 / 権限 / カーネルチューニング:
   - `./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --check-only`
   - `./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --dry-run`
   - 問題なければ `./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --apply` を実行（sudo パスワード入力が必要な場合は私にプロンプトを出してください）。
4. 完了確認:
   - `uname -r`（GA 6.8.x 確認）、`id`（`render` / `video`）、`ulimit -l`（`unlimited`）、`rocminfo | grep -E 'Name:|Marketing Name:|gfx1101'`、`rocm-smi --showmeminfo vram` の結果を表で報告。
   - 再ログイン（または再起動）が必要かどうかも明記してください。
```

---

## 2. モデル一括ダウンロード（`IQ3_XXS` ＋ `Q5_1` PLE ＋ `ja-kit` ネイティブヘッド）

初回セットアップ（および必要に応じた再ログイン）完了後に貼り付けます。空き容量 `>= 36 GB` を事前確認し、公式スタックを一括取得します。

```text
Strata の公式 RX 7800 XT ターゲットスタックを `tools/DOWNLOAD-QWEN4-STACK-LINUX.sh` で一括ダウンロードし、標準パスへ配置・検証してください。

【取得対象スタック】
1. ベースモデル (`IQ3_XXS`, ~15.54 GB):
   - `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`
   - `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`（2 シャード構成の場合は shard 2 も確認）
2. n-gram (PLE) テーブル (`Q5_1`, ~15.36 GB / 14.31 GiB):
   - `ngram/Qwen4-35B-A3B-engram-Q5_1.gguf_file`（※4-bit PLE は非推奨のため使用しない）
3. 日本語出力安定化ヘッド (`ja-kit` v0.4.0, ~397.85 MiB):
   - `executionakata/Qwen4-35B-A3B-ja-kit`
   - `strata/output-head-ja-cond-a20-q6_k.gguf`
   （※多言語 LoRA `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` は任意のため今回は `--with-ja-lora` なしで OK）

【実行手順】
1. 保存先ディレクトリを確認（`/models/Qwen4-35B-A3B-GSQ-RCO` が使えるなら `--models-dir /models/Qwen4-35B-A3B-GSQ-RCO`、権限がなければデフォルト `${HOME}/models/qwen4-35b-a3b` を使用）。
2. 先にドライランで空き容量（>= 36 GB）・ダウンローダー（`hf` / `huggingface-cli` / `curl`）・解決済み URL を確認:
   - `./tools/DOWNLOAD-QWEN4-STACK-LINUX.sh --dry-run`
   （※`--ple-repo` の指定が必要な場合は実行前に私へ確認してください）
3. 問題なければ本番ダウンロードを実行:
   - `./tools/DOWNLOAD-QWEN4-STACK-LINUX.sh`（必要な `--models-dir` / `--ple-repo` を付与）
4. 完了後、取得した各ファイルのフルパスとサイズ (`ls -lh`)、および次ステップでそのまま使える `STRATA_MODEL_SHARD1` / `STRATA_PLE_Q51` / `STRATA_NATIVE_HEAD_GGUF` の `export` 行を一覧で報告してください。
```

---

## 3. 6 ステージ全自動ビルド＆検証（`AGY-VERIFY` ＋ `05b_kld_gate` ＋ テレメトリ ＋ 日本語品質）

モデル配置完了後に貼り付けます。Preflight → Release `gfx1101` ビルド → `ctest` → `hipBLASLt` チューニング → 長文脈ベンチ → Stage `05b_kld_gate` → テレメトリ＆日本語品質検証までを一気通貫で実行します。

```text
Strata リポジトリ（ブランチ `feat/rx7800xt-breakthrough-phase-abc`）で、RX 7800 XT (gfx1101) 向け 6 ステージ全自動ビルド＆検証を実行してください。

【厳守事項】
- `unset HSA_OVERRIDE_GFX_VERSION GPU_MAX_HW_QUEUES` を徹底すること（手動 CMake 構成時は必ず `-DSTRATA_GEOMETRY=q4_lite` を付与すること）。
- KLD 固定ベースライン `bench-results/opt_sweep_phase2/base_w9` は**絶対に上書き・自動リベースしない**こと。
- 判定基準: Gold `ΔKLD <= 0.001` / Silver `<= 0.005` / `> 0.005` は即 REJECT。推論中の NVMe 読込 `0 B/s`・swap `si/so = 0`（厳密 0-SSD）。

【実行手順】
1. まずドライラン＋レポート出力で全 6 ステージの解決済み設定を確認:
   - `./tools/AGY-VERIFY-RX7800XT-LINUX.sh --dry-run --write-report`
2. 並行テレメトリ監視を起動（バックグラウンドで VRAM / GPU 温度・電力 / NVMe I/O / RAM・swap を記録）:
   - `./tools/ROCM-TELEMETRY-WATCH-LINUX.sh --help` で出力先オプションを確認し、検証ログディレクトリへ記録開始。
3. 本番 6 ステージ検証を実行（Stage `05b_kld_gate` を含む）:
   - `./tools/AGY-VERIFY-RX7800XT-LINUX.sh --write-report --use-full-ram-ple --model-shard1 "$STRATA_MODEL_SHARD1" --ple-path "$STRATA_PLE_Q51" --native-head-gguf "$STRATA_NATIVE_HEAD_GGUF"`
   （※ベンチ中の性能安定化が必要なら事前に `./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --apply --perf-profile` を確認）
4. 日本語品質ベンチを実行（`ja-kit` 適用時の簡体字/ハングル混入 0.00% と `presence_penalty=0.0` / `top_k <= 40` 条件を検証）:
   - `./tools/BENCH-JAPANESE-QUALITY-LINUX.sh --help` を確認の上、ビルド済みバイナリと `$STRATA_NATIVE_HEAD_GGUF` を指定して実行。
5. 完了後にバックグラウンドの `ROCM-TELEMETRY-WATCH-LINUX.sh` を正常停止し、以下をサマリー表で報告してください:
   - Stage 1〜6 + Stage `05b_kld_gate` の PASS / FAIL と所要時間
   - `256k_vram_fast`（262,144 tok, VRAM `<= 15.50 GiB`；`--native-head-gguf` 併用時は `+0.39 GiB` 分 Expert キャッシュ縮小）および `512k_zero_ssd`（524,288 tok, Host RAM `~20.68 GiB / 32 GB` = `14.31 + 3.98 + 2.39 GiB`）の実測 tok/s・ピーク VRAM・ピーク RAM・NVMe 読込量
   - `ΔKLD` 実測値（vs `base_w9`）と Gold / Silver / REJECT 判定
   - 日本語品質ベンチ結果（混入率・出力安定性）
   - 生成された `agy_verify_report.md` / `agy_verify_summary.json` / テレメトリログのパス
```

---

## 4. 失敗時の自動トリアージルール（`base_w9` 不変・KLD REJECT ロールバック・`hipBLASLt`/`gfx1101` 修復）

Stage 1〜6 や KLD ゲート、hipBLASLt チューニングでエラーや REJECT が出たときに貼り付けます。

```text
直前の検証で失敗または REJECT が発生しました。以下の自動トリアージルールを厳守して原因特定と安全修復を行ってください。

【絶対ルール（違反厳禁）】
1. KLD 固定ベースライン `bench-results/opt_sweep_phase2/base_w9` は**絶対不変**。いかなる理由でも削除・上書き・自動リベースを行わないこと。
2. Stage `05b_kld_gate`（`tools/verify_kld_gate.py`）で **`ΔKLD > 0.005`（REJECT）** を出したフラグ／最適化アームは、原因調査のために無理に採用せず、**即座にデフォルト OFF（`0`）へ戻して `baseline`（`ΔKLD = 0.0000`）の再現性を確認**すること。
3. `HSA_OVERRIDE_GFX_VERSION` や `GPU_MAX_HW_QUEUES` を設定して回避するワークアラウンドは**禁止**（どちらも常に未設定を維持）。

【障害種別ごとの修復手順】
- **A. KLD REJECT (`ΔKLD > 0.005`) 発生時**:
  1. 該当アームの環境変数（Wave S/T/U や Opt-In フラグ）を特定し、デフォルト OFF へ戻す。
  2. `./tools/SERVE-RX7800XT-LINUX.sh --profile baseline --dry-run` およびベースライン単体テストで `ΔKLD = 0.0000` を再確認。
  3. 犯人フラグを 1 つずつ二分割（または個別 OFF）して最小再現条件と差分ログを記録。
- **B. `hipBLASLt` チューニング失敗・クラッシュ・`gfx1101` 検出異常時**:
  1. 環境ハイジーン確認: `env | grep -E 'HSA_OVERRIDE_GFX_VERSION|GPU_MAX_HW_QUEUES|ROCM_PATH|HIP_VISIBLE_DEVICES'`、`rocminfo | grep gfx1101`、`/dev/kfd` 権限。
  2. バッチ計測で失敗した場合は 1 ケース 1 プロセスの安全モードで再実行:
     `./tools/TUNE-HIPBLASLT-GFX1101-LINUX.sh --build --mode isolated --workspace-mib 32 --stage-to-build`
  3. 生成された `gfx1101-hipblaslt-100500.txt` の行数・ヘッダ（`STRATA_HIPBLASLT_TUNING_V1`）を確認し、異常ファイルが残っていれば退避後に `--skip-build --skip-ctest` で Stage 4 以降を再検証。
- **C. VRAM OOM / 0-SSD 違反（NVMe 読込 > 0 または `si/so > 0`）時**:
  1. `rocm-smi --showmeminfo vram` でディスプレイ占有の有無を確認（iGPU 優先出力かチェック）。
  2. `ulimit -l`（`unlimited`）、`cat /sys/kernel/mm/transparent_hugepage/enabled`（`[madvise]`）、`sysctl vm.swappiness`（`1`）を確認し、不足時は `./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --check-only` で差分を抽出。
  3. `STRATA_HIP_SAFE_CAP_MIB=15616`（既定保守値 `15.25 GiB`；最大 `15872` = `15.50 GiB`）、`STRATA_PF_VRAM_CAP_MIB=2048`、`STRATA_PLE_RAM_NOPIN=1`、`STRATA_STRICT_ZERO_SSD=1` の設定漏れを確認（なお PHOTON 検証時の実環境変数は `STRATA_QSA_PHOTON_HIP=1`、`QsaAttnPools` 永続 atom bank 待ちのため現在は安全フォールバック・`ΔKLD=0.0`）。

最後に「根本原因・実施した修復・再検証結果・未解決事項」を簡潔に報告し、コード変更が必要な場合は修正前に差分案を提示してください。
```

---

## 5. 日常運用サーバー起動 ＆ `systemd` ユーザーサービス常駐化

検証 PASS 後に、OpenAI 互換 API サーバー（`http://127.0.0.1:8080/v1`）を日常起動・常駐化するときに貼り付けます。

```text
検証が完了した Strata を日常運用向けに起動し、`systemd` ユーザーサービスとして常駐化してください。

【利用可能プロファイル（`tools/SERVE-RX7800XT-LINUX.sh`）】
- `256k-coding`（デフォルト・主ターゲット）: 256K VRAM-Fast (`K8V4`, `--spec 3`, `--think-temp 0.9 --answer-temp 0.6`, Wave S/T/U, 0-SSD)
- `japanese-chat`: `256k-coding` ベース ＋ `--native-head`（`output-head-ja-cond-a20-q6_k.gguf`）＋ 任意 `--script-ban`
  （※サンプリングは `presence_penalty=0.0` 必須、`top_k <= 40` または `min_p >= 0.01` 維持）
- `512k-zero-ssd`: 512K Host-RAM KV オフロード（`--kv-resident 32768`, 20.68 GiB / 32 GB RAM, 厳密 0-SSD）
- `baseline`: 全 Opt-In OFF（`ΔKLD = 0.0` リファレンス比較用）

【実行手順】
1. まずドライランで生成される JSON 設定と起動コマンドを確認（用途に合わせてプロファイルを変更可、既定は `256k-coding`）:
   - `./tools/SERVE-RX7800XT-LINUX.sh --profile 256k-coding --host 127.0.0.1 --port 8080 --dry-run`
   - 日本語チャット運用時は次も確認:
     `./tools/SERVE-RX7800XT-LINUX.sh --profile japanese-chat --native-head "$STRATA_NATIVE_HEAD_GGUF" --host 127.0.0.1 --port 8080 --dry-run`
2. 必要なら GPU/CPU を日常バランス設定へ戻す:
   - `./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --apply --balanced-profile`
3. `systemd` ユーザーサービス登録（自動起動・クラッシュ復帰・`LimitMEMLOCK=infinity` 確認）:
   - `./tools/INSTALL-SYSTEMD-USER-SERVICE.sh --help` を確認し、`--dry-run` があれば事前確認してからインストールを実行（対象プロファイル: `256k-coding`、`--host 127.0.0.1 --port 8080`）。
4. 起動・ヘルスチェック確認:
   - `systemctl --user status` と `journalctl --user -n 40 --no-pager` でエラーなしを確認。
   - `curl -sS http://127.0.0.1:8080/v1/models` が正常 JSON を返すことを確認し、利用可能なモデル ID・エンドポイント URL・プロファイル切替コマンドをまとめて報告してください。
```
