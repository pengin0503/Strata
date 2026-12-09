# Google Antigravity (`agy`) Linux Cold-Start Playbook (JP / EN)

**Date**: `2026-12-09`
**Target**: `pengin0503/Strata` — RX 7800 XT (`gfx1101`) on Ubuntu 24.04.5 LTS + apt ROCm 10.2
**Active Stacked PR**: PR #24 (`docs/reorganize-rx7800xt-blueprint` → `rx7800xt-opt`, `RX 7800 XT Hardware-Free Invariants CI` 100% PASS)

## 1. なぜ過去のチャット履歴がゼロでも問題ないのか / Why Zero Chat History Is Needed

Windows 11 から Ubuntu 24.04.5 LTS へ移行した直後は、Google Antigravity (`agy`) の過去チャット履歴が空になっています。しかし、**チャット履歴の引き継ぎは不要**です。すべての設計判断・禁止事項・実測値・最適化手順は、すでに Git リポジトリ自体に永続化（Repo-Backed Memory）されています。

All critical context, hardware invariants, verified Win11 benchmarks, and Linux Day-1 priorities live directly in Git as the single source of truth:

1. **[`AGENTS.md`](../AGENTS.md)** — `agy` が最初に読むリポジトリ全体の憲法（`gfx1101` 専用ルール、`0-SSD` 不変条件、OS 別 VRAM 上限の厳密分離）。
2. **`.agents/rules/`** — 自動適用されるガードレール（WDDM `14848 MiB` と Linux KFD `15360 / 15872 MiB` の混同禁止、NTFS 読み取り専用マウント、`tools/check_links.py` 検証など）。
3. **`.agents/skills/`** — Linux ビルド、ベンチマーク、プロファイリング、A/B 記録、デッドエンド監査の標準手順スキル。
4. **`tools/agy_context_pack.py`** — 新規チャット開始時に 1 コマンドで最新のブランチ状態・環境・直近の実測値・次のアクションを圧縮出力するコンテキスト生成スクリプト。
5. **[`NEXT_ACTION.md`](NEXT_ACTION.md) & [`RX7800XT_MEASURED_LEDGER.md`](RX7800XT_MEASURED_LEDGER.md)** — Win11 (`2026-12-07`) の確定記録と Linux Day-1 優先キューの正本。

> **基本原則 / Golden Rule**: チャット履歴ではなく **Git リポジトリ（コード＋Docs＋Ledger）** を唯一の正本（Single Source of Truth）として扱います。

## 2. Linux 新規チャット用コピペプロンプト 5 選 / 5 Ready-to-Paste Japanese Prompts

Ubuntu 上の `agy` で新しいチャットを開いたら、目的に応じて以下をそのまま貼り付けてください。

### Prompt 1: 初回コールドスタート（環境確認＋最適化再開）
```text
Ubuntu 24.04.5 LTS + apt ROCm 10.2 環境での初回コールドスタートです（Windows 時代のチャット履歴はゼロ前提）。
まず以下を実行して現状を把握し、最適化を再開できる状態にしてください。

1. `AGENTS.md`、`.agents/rules/`、`.agents/skills/`、`docs/NEXT_ACTION.md` を読む（または `/session-resume` を実行）
2. `python3 tools/agy_context_pack.py --compact` を実行して最新コンテキストを取得する
3. `rocminfo` で `Agent 2 = gfx1101` を確認し、`bash tools/MOUNT-WIN-K-MODELS-RO-LINUX.sh` で `/mnt/win-k-models` の読み取り専用マウント状態を確認する
4. 現在のブランチ（PR #24: `docs/reorganize-rx7800xt-blueprint`）と `0-SSD` / VRAM 上限（dGPU 出力時は `15360 MiB`）を確認したうえで、`docs/NEXT_ACTION.md` の Priority 1 に進む準備が整っているか簡潔に報告してください。
```

### Prompt 2: Linux ビルド＆初回ベースライン計測
```text
`docs/NEXT_ACTION.md` の Priority 1（First-boot Linux baseline vs Win11 A/B）を実行してください。

条件:
- OS プロファイル: Ubuntu 24.04.5 LTS + ROCm 10.2（dGPU 表示中）
- `STRATA_HIP_SAFE_CAP_MIB=15360`（15.00 GiB）
- `STRATA_HIP_GRAPH=0`（まずは Win11 と同条件のベースライン）
- `0-SSD` 不変条件を厳守（ディスクスワップ／SSD スピル厳禁）
- モデル参照先: `/mnt/win-k-models`（read-only NTFS マウント）

作業内容:
1. `/linux-build` に従い Linux 向け ROCm 10.2 (`gfx1101`) ビルドを確認・実行する
2. `tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh` と `tools/rx7800xt_dual_os_ab.py` を使って Qwen 4 (`IQ3_XXS` / GPU LoRA 有無 / 16K prefill) の初回 Linux ベースラインを計測する
3. 保存済みの Win11 `2026-12-07` 記録（ja `126.42` / `109.73`、code `161.03`、p16k `3,904.19`、decode `87.21`）との A/B 比較表を作成し、`docs/RX7800XT_MEASURED_LEDGER.md` に記録してください。
```

### Prompt 3: `STRATA_HIP_GRAPH=1` や新カーネルの A/B 最適化ループ
```text
`docs/NEXT_ACTION.md` の Priority 2 に従い、Linux KFD で解禁された `STRATA_HIP_GRAPH=1`（または対象カーネル最適化）の A/B 実験ループを回してください。

厳守事項:
- 着手前に `/dead-end-audit` を実行して 3 行の Go / No-Go 判定を出す
- ベースライン（`STRATA_HIP_GRAPH=0`）と候補（`STRATA_HIP_GRAPH=1`）で、VRAM 上限（`15360 MiB`、iGPU 移行後なら `15872 MiB`）・モデル・プロンプト・シードを完全一致させる
- 出力品質（KLD ゲート／needle またはトークン一致）と `0-SSD` 遵守を必ず確認する
- 改善が確認できた場合のみ採用し、悪化・不安定・メモリリークがあれば即座に切り戻して原因を記録する
- すべての計測結果を `/log-result` に従い `docs/RX7800XT_MEASURED_LEDGER.md` に追記し、`python3 tools/check_links.py` が通ることも確認してください。
```

### Prompt 4: `rocprofv3` によるボトルネック特定
```text
`docs/NEXT_ACTION.md` の Priority 3 と `/linux-profile` に従い、`rocprofv3` を使って Qwen 4 の 40-layer verify window（Win11 基準 `~11.86–12.01 ms/round`）のカーネル内訳を計測してください。

知りたい内訳:
- GDN
- QSA
- MoE
- `lm_head`
- MTP（Win11 基準 `3.0 ms/round`）

計測後、1 ラウンドあたりの所要時間（`ms/round`）と構成比（`%`）を降順テーブルにまとめ、次に手を入れるべき最優先カーネル最適化候補を最大 3 件、期待ゲインの根拠付きで提案してください。
```

### Prompt 5: セッション終了時の知識永続化（次のチャットへの引き継ぎ）
```text
このセッションを終了します。次の新しいチャットで履歴ゼロから即座に再開できるよう、`/log-result` に従って今回の成果をリポジトリに永続化してください。

チェックリスト:
1. 今回の確定計測値（OS プロファイル、`STRATA_HIP_SAFE_CAP_MIB`、`STRATA_HIP_GRAPH`、`0-SSD` 結果）を `docs/RX7800XT_MEASURED_LEDGER.md` に追記する
2. 完了したタスクと次回最優先アクションを `docs/NEXT_ACTION.md` に反映する（Win11 `2026-12-07` の記録やローカルパスは絶対に消さない）
3. `python3 tools/agy_context_pack.py --write-handoff` を実行し、新たに判明した制約があれば `AGENTS.md` または `.agents/rules/` に簡潔に追記する
4. `python3 tools/ci_hardware_free_all.py --quick` と `python3 tools/check_links.py` を実行して PASS を確認し、変更ファイル一覧と次回チャットで最初に実行すべき 1 行を出力してください。
```

## 3. 任意: Windows 側 `knowledge` フォルダの移行について / Optional Migration Tip

どうしても Windows 側 `agy` のローカル知識キャッシュを参照したい場合は、Windows の以下のディレクトリを Linux 側へコピーする選択肢もあります。

- **Windows 側パス**: `%USERPROFILE%\.gemini\antigravity\knowledge`

ただし、**基本はコピー不要（非推奨）**です。ローカルの `knowledge` フォルダには Windows 11 固有の古いパス（`K:\Strata` 等）や WDDM 時代の `14848 MiB` 前提が混在しやすく、Linux KFD（`15360 MiB` / `15872 MiB`）での判断ノイズになるためです。

**推奨運用 / Recommended Practice**:
- 迷ったら Windows の `knowledge` は持ち込まず、**Git 管理されたリポジトリ（[`AGENTS.md`](../AGENTS.md) + `.agents/` + [`NEXT_ACTION.md`](NEXT_ACTION.md) + [`RX7800XT_MEASURED_LEDGER.md`](RX7800XT_MEASURED_LEDGER.md)）を唯一の正本（Single Source of Truth）**として運用してください。

## 4. 関連ドキュメント（検証済みリンク / Verified Links）

- [`AGENTS.md`](../AGENTS.md) — リポジトリ共通エージェント規約
- [`NEXT_ACTION.md`](NEXT_ACTION.md) — Dual-OS 実行ランブック（Win11 記録＋Linux Day-1 キュー）
- [`RX7800XT_MEASURED_LEDGER.md`](RX7800XT_MEASURED_LEDGER.md) — Win11 / Linux 実測値台帳
- [`RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md`](RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md) — Ubuntu 24.04.5 LTS + apt ROCm 10.2 環境構築ガイド
- [`RX7800XT_2026-12-07_SUMMARY.md`](RX7800XT_2026-12-07_SUMMARY.md) — Win11 `2026-12-07` 確定マイルストーン要約
