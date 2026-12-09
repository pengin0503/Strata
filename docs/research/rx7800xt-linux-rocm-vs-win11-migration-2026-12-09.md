# RX 7800 XT (`gfx1101`) Linux ROCm 10.2.0 vs Windows 11 WDDM 移行 & D:/K: ストレージ設計ガイド (2026-12-09)

> **対象環境:** `pengin0503/Strata` (branch: `docs/reorganize-rx7800xt-blueprint`)
> **ターゲット構成:** AMD Ryzen 7 9700X (8C/16T Zen 5, 32 GB DDR5-5600) + AMD Radeon RX 7800 XT 16 GiB (Navi 32 / `gfx1101`)
> **参照ベースライン:** `docs/research/rx7800xt-round32-tier-sab-universal-core-2026-12-09.md` / `tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh`
> **不変条件:** 厳格 `0-SSD`（推論中 SSD I/O = 0 B / スワップ・ページファイル未使用）、`Base_W9` Gold `KLD <= 0.001`（非量子化 Tier S は `ΔKLD = 0.0`）、K: ドライブ (NTFS) 完全非破壊

---

## 1. 結論サマリー: Native Ubuntu ROCm 10.2.0 vs WSL2 vs Windows 11 Native

Round 32 で確立した **Universal `gfx1101` + Zen 5 Core (Tier S / Tier A)** の潜在性能を最大限に引き出すには、**D: ドライブ上の 300 GB `ext4` パーティションに導入する Native Ubuntu 24.04.5 LTS + ROCm 10.2.0** が最良の推論・開発環境となる。

| 比較項目 | **Native Ubuntu 24.04.5 LTS + ROCm 10.2.0 (推奨)** | **Ubuntu 26.04 LTS (参考 / 条件付き)** | **WSL2 (Ubuntu + `librocdxg`)** | **Windows 11 25H2 Native (WDDM 3.2)** |
| :--- | :--- | :--- | :--- | :--- |
| **カーネル / ドライバ層** | GA 6.8 カーネル + 公式 `amdgpu-dkms` / KFD 直接制御 | Kernel 7.0 内蔵 `amdgpu`（`amdgpu-dkms` ビルド衝突リスクあり） | Windows WDDM 3.2 + DXG (`librocdxg`) 仮想化経由 | WDDM 3.2 + AMD Adrenalin / HIP SDK |
| **RX 7800 XT (`gfx1101`) サポート** | **ROCm 10.2.0 公式サポート**（`HSA_OVERRIDE_GFX_VERSION` 不要） | ユーザー空間 ROCm のみ導入すれば動作可（DKMS は非推奨） | 動作するが DXG 層起因のハング・TDR リスクが残存 | 動作（WDDM 制約下） |
| **実効利用可能 VRAM** | **約 `15.4 GiB`**（デスクトップ最小構成 / ヘッドレスで最大確保） | 約 `15.4 GiB` | 約 `14.5 GiB` 前後（WDDM 共有制約を継承） | **`14.50 GiB` 安全上限**（DWM / WDDM 予約分） |
| **HIP Graph (`STRATA_HIP_GRAPH`)** | **解禁 (`STRATA_HIP_GRAPH=1`)** — デコード時の CPU dispatch 遅延を劇的に削減 | 解禁可 | 不安定 / CPU 分割グラフ等でハング事例あり | **無効 (`STRATA_HIP_GRAPH=0`)**（WDDM 安定性制約） |
| **DMA パス (`PAL_DISABLE_SDMA`)** | KFD/SDMA ネイティブ制御（`PAL_DISABLE_SDMA=1` ワークアラウンド不要） | 同左 | WDDM/DXG 制約を継承 | **`PAL_DISABLE_SDMA=1` 必須**（CP-DMA 16 GB/s 経路へフォールバック） |
| **GPU プリエンプション / TDR 4101** | **ゼロ**（WDDM Preemption・2 秒 TDR タイムアウトなし） | **ゼロ** | **あり**（ホスト側 WDDM TDR の影響を受ける） | **あり**（長時間カーネルや高負荷で TDR 4101 リスク） |
| **RAM 固定 / HugePages (32 GB DDR5)** | `STRATA_LINUX_PLE_MLOCK=1` (`ulimit -l unlimited` で `14.31 GiB` Q5_1 PLE を完全 `mlock`) + `THP=madvise` | 同左 | ゲスト RAM 上限・`mlock` / 2 MiB THP 制御に制約 | `25.50 GiB` 上限、`VirtualLock` 不可（`ERROR_WORKING_SET_QUOTA 1453` 回避のため non-pinned）、2 MiB Large Pages は特権要 |
| **GPU テレメトリ / プロファイル制御** | `rocm-smi` / `amd-smi` 完全対応（`amd-smi set --profile COMPUTE`・DPM `high`） | 同左 | **`rocm-smi` / `amd-smi` / profiler 非対応**（UKI 制約） | HWiNFO / Adrenalin 経由（CLI 自動化は限定的） |
| **厳格 `0-SSD` 制御** | `vm.swappiness=1` + `swapoff -a` + zram 無効化で完全制御 | 同左 | VHDX / ホストページファイル経由の暗黙 I/O 監視が煩雑 | ページファイル監視・`STRATA_STRICT_ZERO_SSD=1` で運用 |

### なぜ WSL2 ではなく Native Linux なのか
WSL2 の ROCm は Windows ホストの WDDM / DirectX Graphics (`librocdxg`) を経由するため、以下の「Win11 の制約」をそのまま引き継いだ上に Linux 側の強み（KFD 直接制御、`amd-smi`/`rocm-smi` による `COMPUTE` プロファイル切替、確実な HIP Graph 動作、2 MiB HugePage + `mlock` の低ジッタ制御）を失う。したがって、Strata の RX 7800 XT 最適化を本番運用するなら **Win11 Native（日常・比較ベースライン）と Native Ubuntu（本命推論・開発）のデュアルブート** が最適解となる。

---

## 2. Win11 WDDM vs Native Ubuntu ROCm 10.2.0: VRAM / RAM / 機能デルタ詳細

### 2.1 VRAM デルタ (`14.50 GiB` → `~15.4 GiB`, 約 `+0.90 GiB`)
- **Windows 11 WDDM 3.2 (`14.50 GiB`):** WDDM の共有ビデオメモリ管理および DWM (Desktop Window Manager) の常駐予約により、`14.50 GiB` を超える確保はシステム RAM への暗黙退避（WDDM paging）や TDR 4101 を引き起こす。Round 32 の `Win11WddmFixedArena` (Lane 5) もこの `14.50 GiB` 上限を前提に設計されている。
- **Native Ubuntu ROCm 10.2.0 (`~15.4 GiB`):** KFD/AMDGPU により VRAM の直接確保が可能となり、実効上限が **約 `+0.90 GiB` 拡大** する。
  - **256K コンテキスト KV (`k8v4` / `Block-GTQ 3.5b`)** や **追加ホット MoE エキスパートの VRAM 常駐** にそのまま充当できる。
  - 余裕分は常に最低 `~0.6 GiB` 残し、X11/Wayland コンポジタ（または TTY / SSH 実行時はさらに最小化）による断片化を防ぐ。

### 2.2 実行モデル・レイテンシ デルタ
- **HIP Graph 解禁 (`STRATA_HIP_GRAPH=1`):**
  - Win11 WDDM では安定性上の理由から `STRATA_HIP_GRAPH=0` を強いられていたが、Native ROCm 10.2.0 ではデコードグラフ（`Q4Engine` の各セグメント・speculative verify/commit グラフ）をネイティブ実行できる。
  - 40 層 × 複数カーネル起動の CPU dispatch オーバーヘッドが大幅に圧縮され、特に `N=1` デコードおよび小バッチ検証 (`T=1..6`, Round 32 Lane 4) のトークン生成速度と P99 レイテンシが改善する。
- **WDDM Preemption & TDR 4101 からの解放:**
  - 長文プリフィル（`grouped_wmma_prefill` / `d256_wmma_fa`）や持続カーネル実行時に、OS の 2 秒タイムアウトによる GPU リセットが発生しない。
- **DMA & ホストメモリ デルタ (`PAL_DISABLE_SDMA=1` 不要 + `mlock` 解禁):**
  - Win11 では SDMA 安定性回避のため `PAL_DISABLE_SDMA=1`（CP-DMA 16 GB/s）を使用しているが、Native Linux では KFD/SDMA をそのまま活用しつつ、Round 32 Lane 7 (`engine/src/ngram/zen5_avx512_table_lookup.hpp`) の `LargePageTableBuffer`（Linux 側 `posix_memalign(2 MiB)` + `MADV_HUGEPAGE`）および `PinnedCpDmaRing<2>` がそのまま動作する。
  - Linux では `/etc/security/limits.d/99-strata-memlock.conf` (`* soft/hard memlock unlimited`) と `STRATA_LINUX_PLE_MLOCK=1` により、`14.31 GiB` の Q5_1 PLE テーブルを 32 GB DDR5 上に完全ロックでき、OS のページ回収による突発スパイクをゼロにできる。

### 2.3 Ubuntu 24.04.5 LTS (GA 6.8) vs Ubuntu 26.04 LTS (Kernel 7.0) の選定
- **第一推奨: Ubuntu 24.04.5 LTS + GA 6.8 カーネル**
  - リポジトリ同梱の `tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh` が完全検証済み。
  - ROCm 10.2.0 の `amdgpu-dkms` と最も整合性が高い。
  - **重要注意:** `linux-generic-hwe-24.04`（HWE カーネル）が導入されると、カーネル自動更新で `amdgpu-dkms` が破損するリスクがある。セットアップスクリプトの Section 1 チェックに従い、**GA 6.8 (`linux-generic`) を維持**する。
- **Ubuntu 26.04 LTS を使う場合の注意:**
  - Kernel 7.0 には新しいオープンソース `amdgpu` ドライバが標準内蔵されている一方、ROCm インストーラの `amdgpu-dkms` はカーネル API 差分でコンパイルエラーを起こしやすい。
  - 26.04 を選択する場合は DKMS を入れず（`--no-dkms` 相当でユーザー空間 ROCm パッケージのみ導入、またはコンテナ分離）運用する必要がある。再現性・安定性最優先なら **Ubuntu 24.04.5 LTS (GA 6.8)** を選ぶこと。

---

## 3. マルチドライブ・ストレージ設計 (C: / D: 300 GB ext4 / K: NTFS 保護プロトコル)

本機のストレージ構成において、**既存の Windows 環境および K: ドライブ上の資産を 1 バイトも毀損しない** ことが最優先要件となる。

### 3.1 ドライブ別役割と厳守ルール

| ドライブ / パーティション | ファイルシステム | 役割 | 厳守ルール |
| :--- | :---: | :--- | :--- |
| **C: (Windows OS)** | NTFS | Windows 11 25H2 本体・日常環境 | 変更なし。インストール前に「高速スタートアップ」を無効化するのみ。 |
| **D: 既存領域** | NTFS | Windows 側データ領域 | Windows の「ディスクの管理」から末尾 **300 GB** を縮小して未割り当て領域を作成。既存領域はそのまま維持。 |
| **D: 新規 300 GB 領域** | **`ext4`** | **Native Ubuntu 24.04.5 LTS (`/`) + ROCm 10.2.0 + `~/Strata` + ホットモデル** | Ubuntu インストーラの「手動パーティション」で**この 300 GB 未割り当て領域のみ**を指定。**スワップ領域は作らない (厳格 `0-SSD`)**。 |
| **K: (モデル・作業資産)** | NTFS | Windows 側 `K:\Strata`・GGUF モデル保管庫 | **Ubuntu インストール中は完全非接触（マウントしない・フォーマットしない・ブートローダも書かない）**。Linux 起動後の参照は原則「D: へコピー」または「`ro`（読み取り専用）マウント」のみ。 |

### 3.2 D: 300 GB (`ext4`) 内部の推奨容量配分
300 GB の `ext4` 単一パーティション（`/`）を以下のように計画する（スワップなし）：

- **OS + ROCm 10.2.0 + LLVM/HIP/CMake ツールチェーン:** 約 `35–45 GB`
- **`~/Strata` (Git クローン + Linux ネイティブビルド `build-rocm`):** 約 `15–20 GB`
  - Windows 側の `K:\Strata` を直接共有せず、**必ず D: `ext4` 上の `~/Strata` に新規クローン**する（NTFS 上での CMake/Ninja ビルドは極めて遅く、実行権限・シンボリックリンク・改行コード不整合の原因になる）。
- **ホット GGUF モデル格納領域 (`~/models/`):** 約 `100–180 GB`
  - 常用する 13 GB クラスのホット量子化モデルや Q5_1/IQ4_NL PLE テーブル（約 14.3–26.8 GB）を `ext4` 上に配置しても十分な余裕が残る。
- **空きヘッドルーム (ext4 断片化防止・キャッシュ・ログ):** 約 `60–140 GB`

### 3.3 K: (NTFS) 上の GGUF モデル運用: 2 つの安全戦略

#### 戦略 A（最推奨・ゼロリスク）: ホットモデル (~13 GB) を D: `ext4` (`~/models/`) にコピー
- **メリット:**
  - K: ドライブを Linux からマウントする必要自体がなく、NTFS 破損リスクが完全にゼロ。
  - Linux カーネルネイティブの `ext4` 読み込みにより、初回モデルロード（コールドスタート）が最速かつ安定。
  - D: の 300 GB 枠に対して 13 GB のホットモデル（＋必要に応じた PLE テーブル 14.3 GB）は全体の 10% 未満で収まる。

#### 戦略 B（大容量アーカイブ共有・任意）: Windows 高速スタートアップ無効化 ＋ K: の `ro`（読み取り専用）マウント
複数の大型 GGUF（合計 100 GB 超）をコピーせず K: から直接読み込みたい場合のみ、以下の **2 条件を両方満たした上で** 読み取り専用マウントを行う。

1. **Windows 側で高速スタートアップ (Fast Startup) と休止状態を必ず無効化:**
   Windows の管理者 PowerShell / コマンドプロンプトで実行：
   ```powershell
   powercfg /h off
   ```
   *(高速スタートアップが有効だと、Windows シャットダウン後も NTFS のダーティビット／ハイバネーションメタデータが残り、Linux 側からのマウント失敗や最悪時のファイルシステム不整合を招く。)*

2. **Linux 側で K: の UUID を確認し、`ro`（読み取り専用）でマウント:**
   ```bash
   # K: に該当する NTFS パーティションの UUID を確認（サイズ・ラベルで慎重に特定）
   lsblk -f

   # マウントポイント作成
   sudo mkdir -p /mnt/k_models

   # 手動テスト（読み取り専用）
   sudo mount -t ntfs3 -o ro,uid=$(id -u),gid=$(id -g),umask=022 UUID=<K_PARTITION_UUID> /mnt/k_models
   ```
   永続化する場合は `/etc/fstab` に `ro,nofail` 付きで追記する（`nofail` により万一ドライブ未接続でも起動が止まらない）：
   ```fstab
   UUID=<K_PARTITION_UUID>  /mnt/k_models  ntfs3  ro,nofail,uid=1000,gid=1000,umask=022  0  0
   ```
   - **重要:** `rw`（読み書き）マウントは原則禁止。`ro` 固定により、Linux 側から K: の NTFS メタデータを変更する経路を構造的に遮断する。

---

## 4. Step-by-Step 移行 & チューニング手順

### Step 1: Windows 11 側での事前準備
1. 管理者 PowerShell で `powercfg /h off` を実行（高速スタートアップ完全無効化）。
2. 「ディスクの管理 (`diskmgmt.msc`)」で **D: ドライブ** を右クリック →「ボリュームの縮小」→ **307,200 MB (300 GB)** の未割り当て領域を作成。
3. **K: ドライブ** のドライブ番号・容量・ラベルをメモし、Ubuntu インストール時に絶対に選択しないよう識別できるようにしておく。
4. Ubuntu 24.04.5 LTS Desktop/Server ISO の起動 USB を作成（Rufus 等）。

### Step 2: Native Ubuntu 24.04.5 LTS のインストール（D: 300 GB のみ使用）
1. UEFI ブートで Ubuntu 24.04.5 LTS インストーラを起動。
2. パーティション画面で **「手動パーティション (Manual partitioning)」** を選択。
3. D: ドライブ末尾の **300 GB 未割り当て領域** のみを選択し、マウントポイント `/`、ファイルシステム `ext4` を作成。
   - **K: ドライブのパーティションは一切触らない（フォーマットチェックもマウントポイントも空のまま）。**
   - **Swap パーティションは作成しない。**
4. インストール完了・再起動後、カーネルが **GA 6.8 (`6.8.x`)** であることを確認：
   ```bash
   uname -r
   # 6.8.x-generic であれば OK。HWE カーネルが入ってしまった場合は GA 6.8 を導入:
   # sudo apt-get update && sudo apt-get install -y linux-generic linux-headers-generic
   ```

### Step 3: ROCm 10.2.0 導入 & `~/Strata` クローン
1. AMD 公式手順に従い Ubuntu 24.04 (noble) 向け **ROCm 10.2.0**（`amdgpu-dkms` + `rocm`）を導入し、再起動。
2. D: `ext4` 上のホームディレクトリへ Strata をクローン：
   ```bash
   git clone -b docs/reorganize-rx7800xt-blueprint https://github.com/pengin0503/Strata.git ~/Strata
   cd ~/Strata
   ```

### Step 4: `tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh` による環境監査・チューニング
同梱のターンキースクリプトを **Check → Dry-Run → Apply** の 3 段階で実行する：

```bash
cd ~/Strata

# 1. 読み取り専用監査（OS / GA 6.8 / GRUB / video,render / /dev/kfd / ROCm 10.2.0 / memlock / THP / swap / DPM / CPU gov）
./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --check-only

# 2. 変更プレビュー
./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --dry-run --perf-profile

# 3. 永続ベースチューニング適用（video/render グループ、memlock unlimited、THP=madvise、vm.swappiness=1）
./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --apply

# 4. ベンチマーク・推論用の高パフォーマンスプロファイル適用（RX 7800 XT DPM=high + Zen 5 CPU governor=performance）
./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --apply --perf-profile
```

### Step 5: GRUB パラメータ・厳格 `0-SSD`・ROCm 10.2.0 `COMPUTE` プロファイル適用
1. `/etc/default/grub` に検証済み Zen 5 + RX 7800 XT パラメータを設定し再起動：
   ```bash
   # /etc/default/grub の GRUB_CMDLINE_LINUX_DEFAULT に追記:
   GRUB_CMDLINE_LINUX_DEFAULT="quiet splash amd_iommu=on iommu=pt pcie_aspm=off amd_pstate=active transparent_hugepage=madvise"
   sudo update-grub && sudo reboot
   ```
2. 厳格 `0-SSD` の徹底（スワップ・zram が残っている場合のみ無効化）：
   ```bash
   sudo swapoff -a
   sudo systemctl disable --now zramswap.service zram-config.service 2>/dev/null || true
   swapon --show   # 空出力であることを確認
   ```
3. ROCm 10.2.0 GPU 電力プロファイルを `COMPUTE` に設定：
   ```bash
   amd-smi static --ampp
   sudo amd-smi set --profile COMPUTE
   ```

---

## 5. 移行後 Verification Gate（Round 32 Universal Core 準拠）

Native Ubuntu 移行後、以下をすべてパスすれば本稼働準備完了となる：

1. **ハードウェア・OS 準備ゲート:**
   - `./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --check-only --strict` が `FAIL=0` で終了。
   - `rocminfo | grep -E "Name:\s*gfx1101"` が RX 7800 XT を検出（`HSA_OVERRIDE_GFX_VERSION` 未設定で認識）。
   - `ulimit -l` が `unlimited`、`swapon --show` が空。
2. **ROCm `gfx1101` ビルド & レジスタゲート (Round 32 §4):**
   - `-DAMDGPU_TARGETS=gfx1101 -mno-wavefrontsize64 -Xclang -target-feature -Xclang -real-true16` でビルド成功、`vgpr_count <= 120`、`vgpr_spill_count == 0`。
   - `STRATA_HIP_GRAPH=1`（HIP Graph 解禁）、`STRATA_LINUX_PLE_MLOCK=1`、`STRATA_ZEN5_AVX512_TABLE=1`（Round 32 L7）がエラーなく動作。
3. **精度 & 厳格 `0-SSD` ゲート:**
   - Win11 ベースライン出力に対して `Mean KLD <= 0.001` (Gold)、非量子化 Tier S カーネルは `ΔKLD = 0.0`。
   - 推論実行中の NVMe ディスク読み取り = `0 B`（`iostat -dx 1` / `STRATA_STRICT_ZERO_SSD=1` で確認）。
4. **K: ドライブ保護ゲート:**
   - `findmnt /mnt/k_models` が存在しない（戦略 A）か、`ro` オプション付き（戦略 B）であることを確認。
