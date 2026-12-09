# Strata Tauri ネイティブデスクトップアプリ向け Zero-Config Auto-Tuner & 円形コンテキストリング設計

本ドキュメントは、ブラウザタブではなく **Tauri ネイティブ実行ファイル**（`app/desktop/src-tauri` + `app/host/src`）に組み込む Zero-Config Auto-Tuner と `agy` スタイル円形コンテキストリングの確定仕様をまとめる。

## 確定したユーザー要件（Wave 7）

1. **ネイティブデスクトップアプリ統合**: ブラウザで開く Web UI ではなく、Tauri ネイティブアプリ（`.exe` / Linux ネイティブバイナリ）のチャット入力欄（Composer）および設定レイヤーへ直接組み込む。
2. **0 遅延ヒューリスティック意図分類**: 前段に別 LLM を挟まず、UI スレッド上で `< 0.1 ms` で完了するルールベース分類（`Code` / `Analysis` / `Chat` / `Creative`）を採用する。
3. **ポップアップ通知なし・円形コンテキストリング**: コンテキスト長が自動拡張されてもトースト通知は出さず、`agy` と同様に **入力欄内の円形プログレスリング（`Rx7800XtContextRing.tsx`）** で使用率と自動拡張状態を静かに表示する。

## 実装モジュール

- `app/host/src/lib/zeroConfigAutoTuner.mjs`
  - 5 本柱の自動調整ロジック（`Temperature`、0-SSD 動的 `n_ctx` 拡張 `8K → 32K → 64K → 96K → 192K → 256K`、`n_batch`/`n_ubatch`、EWMA 採択率連動 `draft_n` `0..6`、`min_p`/`top_p`/`repeat_penalty`）。
  - OS 別 VRAM 上限（Win11 `14,848 MiB` / Ubuntu Display `15,360 MiB` / Ubuntu Headless `15,872 MiB`）を厳守し、SSD 退避を発生させない。
  - `computeContextRingState()` により SVG リングの進捗・色調（`calm` / `growing` / `near-cap`）・ホバーツールチップ文字列（例: `Auto: Code | T=0.15 | 42% (32K/256K) | MTP n=5 | 0-SSD`）を算出。
- `app/host/src/components/rx7800xt/Rx7800XtContextRing.tsx`
  - Tauri ネイティブアプリの入力欄に配置する `20x20` SVG 円形リングコンポーネント。クリック時に詳細インスペクタへ自動調整スナップショットを渡せる `onInspect` フック付き。
- `app/host/tests/zero-config-autotuner.test.mjs`
  - Node ESM (`node:test` + `node:assert/strict`) による 5 本柱 + 円形リング計算の単体テスト。
