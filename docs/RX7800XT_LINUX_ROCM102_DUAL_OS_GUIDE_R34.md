# RX 7800 XT (gfx1101) Ubuntu 24.04.5 LTS + ROCm 10.2 × Windows 11 デュアルOS運用・最適化リファレンスガイド (R34)

- **対象リポジトリ**: `pengin0503/Strata`（PR #24 ブランチ: `docs/reorganize-rx7800xt-blueprint` / タスク: R34-T10）
- **対象ファイル**: `docs/RX7800XT_LINUX_ROCM102_DUAL_OS_GUIDE_R34.md`
- **基準日**: 2026-12-09
- **運用方針**: Windows 11 と Ubuntu 24.04.5 LTS + ROCm 10.2 の両OSを維持し、OS 自動検出と**厳密分離された数値プロファイル**によって安全かつ最大の推論効率を引き出す。

## 1. 実機構成と導入前提

本ガイドは以下の実機ハードウェアおよびソフトウェア構成に完全準拠する。

| 項目 | 実機仕様・確定状態 |
| :--- | :--- |
| GPU | AMD Radeon RX 7800 XT 16 GB（`gfx1101` / RDNA 3 / 60 CUs / Wave32 / 64 MiB MALL / PPT 212W / ~1050 mV cap） |
| CPU | AMD Ryzen 7 9700X（8C/16T Zen 5 AVX-512 / 現在 dGPU 画面出力 → 近日 iGPU 画面出力へ移行予定） |
| メモリ | 32 GB DDR5-5600（厳格 0-SSD 運用：`Pagefile / Swap == 0`） |
| ストレージ構成 | Windows 11 + `K:\Strata` + 共有モデル `K:\Models`（`nvme1n1`, NTFS） / Ubuntu 24.04.5 LTS（ext4 `~/Strata`） |
| 電力単価 | `31 JPY/kWh`（省電力・トークン単価テレメトリ基準値） |

### Ubuntu 24.04.5 LTS + ROCm 10.2 ネイティブ導入前提

Ubuntu 24.04.5 LTS 側では、pip / TheRock / Docker 経由ではなく、`apt` による ROCm 10.2 ネイティブパッケージの直接導入を前提とする。

- **導入コマンド（`amdgpu-install` は不可）**: `amdgpu-install` スクリプトは `amdrocm-gfx1101` パッケージが存在しないため失敗する。必ず `apt` で `gfx1101` 向けパッケージを直接指定して導入する。

```bash
sudo apt update
sudo apt install -y amdrocm10.2-gfx1101 amdrocm-core-sdk10.2-gfx1101
```

- **実機認識の確定条件**: `rocminfo` にて以下が確認済みであること（`HSA_OVERRIDE_GFX_VERSION` はネイティブ対応のため**未設定**を維持する）。
  - `Agent 2` = `gfx1101`
  - Marketing Name = `AMD Radeon RX 7800 XT`
  - Feature = `KERNEL_DISPATCH`
- **不変条件（Hard Invariants）**:
  - 厳格 0-SSD（`Pagefile / Swap == 0`、`STRATA_DRIVE_TEMP` 未設定）。
  - `STRATA_HC_Q8=0`、`STRATA_KV_FP8=0`。
  - 新規最適化はすべて opt-in デフォルト OFF（`ΔKLD = 0.0`）とし、固定ベースライン `base_w9` に対する KLD ゲート（Gold `<= 0.001`、Silver `<= 0.005`）を満たすこと。

## 2. 厳密分離された3つのOS数値プロファイル比較

Strata のデュアルOS運用では、VRAM 上限・RAM ソフト/ハード上限・HIP Graph 解禁可否・テレメトリ取得経路を **3つの独立プロファイル** として厳密に分離管理する。

| 項目 | `win11_wddm` | `linux_rocm_display` | `linux_rocm_headless` |
| :--- | :--- | :--- | :--- |
| 対象環境 | Windows 11 (WDDM) | Ubuntu 24.04.5 + ROCm 10.2 (dGPU出力) | Ubuntu 24.04.5 + ROCm 10.2 (iGPU出力) |
| VRAM 予算上限 | `14.50 GiB` (`14,848 MiB`) | `15.00 GiB` (`15,360 MiB`) | `15.50 GiB` (`15,872 MiB`) |
| `win11_wddm` 比余力 | 基準 (`+0 MiB`) | `+512 MiB` (`+0.50 GiB`) | `+1,024 MiB` (`+1.00 GiB`) |
| DDR5 RAM 上限 | Soft `24.50` / Hard `25.50 GiB` | Soft `25.50` / Hard `26.50 GiB` | Soft `25.50` / Hard `26.50 GiB` |
| HIP Graph 設定 | `STRATA_HIP_GRAPH=0` 固定 | `STRATA_HIP_GRAPH=0` 既定 (opt-in可) | `STRATA_HIP_GRAPH=1` opt-in A/B解禁 |
| テレメトリ経路 | HWiNFO64 (Shared Memory / CSV) | sysfs `hwmon` + `amd-smi` | sysfs `hwmon` + `amd-smi` |

### 数値プロファイルを共通化しない設計方針の根拠

1. **WDDM と Linux KFD のメモリ管理構造差**: Windows 11 では DWM（Desktop Window Manager）および WDDM のページング管理が常時 VRAM を占有するため、`14.50 GiB`（`14,848 MiB`）を超過すると共有システムメモリへの暗黙的な退避（Spill）または 2 秒 TDR タイムアウトによるドライバリセットが発生する。この制約値を Linux 側へ共通化すると、ROCm ネイティブ KFD で利用可能な `+512 MiB`〜`+1,024 MiB` の物理 VRAM を死蔵することになる。
2. **dGPU 画面出力の有無によるコンポジタ消費差**: Ubuntu でも RX 7800 XT から画面出力している間（`linux_rocm_display`）は GNOME Shell / Wayland コンポジタのフレームバッファとテクスチャで数百 MiB が消費されるため、`15.00 GiB`（`15,360 MiB`）を安全上限とする。一方、Ryzen 7 9700X 内蔵 iGPU へ画面出力を移管した `linux_rocm_headless` では dGPU の画面予約が消滅し、`15.50 GiB`（`15,872 MiB`）まで引き上げることで **`+1,024 MiB` の追加 Hot MoE エキスパート / KV キャッシュ余力** を確保できる。
3. **HIP Graph の安定性境界**: Windows 11 WDDM では `STRATA_HIP_GRAPH=1` が 2 秒 TDR やキュー競合を誘発するため `STRATA_HIP_GRAPH=0` 固定（かつ `GPU_MAX_HW_QUEUES` 未設定）を強制する。Linux ROCm でも画面出力共有中はコンポジタのプリエンプション影響を避けるため既定 OFF とし、dGPU を推論専用化できる `linux_rocm_headless` でのみ `STRATA_HIP_GRAPH=1` の opt-in A/B 検証を解禁する。

## 3. Ryzen 7 9700X 内蔵GPU（iGPU）への画面出力移行手順とチェックリスト

ディスプレイケーブルを RX 7800 XT（dGPU）からマザーボード側の映像出力（Ryzen 7 9700X 内蔵 iGPU / `gfx1036`）へ移管し、`linux_rocm_headless` プロファイルを有効化する手順は以下の通り。

### 手順 1: BIOS / UEFI 設定の変更

PC 起動時に UEFI 設定画面へ入り、以下の項目を設定して保存する（マザーボードメーカーにより表記が若干異なる）。

1. **Integrated Graphics / iGPU Multi-Monitor**: `Enabled`（または `Force`）に設定し、dGPU 搭載時でも iGPU が無効化されないようにする。
2. **Primary Display / Initiate Graphic Adapter**: `IGFX`（または `IGD` / `Integrated Graphics`）に設定し、POST 画面および OS のプライマリ表示先をマザーボード側へ切り替える。
3. **UMA Frame Buffer Size**: `Auto` または `512 MB`〜`1 GB` の最小限に設定する（32 GB DDR5-5600 RAM のうち 0-SSD 推論用メモリを過剰に圧迫しないため）。

### 手順 2: 物理ケーブルの付け替えと起動確認

1. OS を完全にシャットダウンし、電源オフを確認する。
2. ディスプレイケーブル（DisplayPort / HDMI）を RX 7800 XT 側から抜き、マザーボードのバックパネル側映像出力端子へ接続する。
3. 電源を入れ、UEFI ロゴ・GRUB メニュー・Ubuntu 24.04.5 LTS デスクトップが iGPU 経由で正常表示されることを確認する。

### 手順 3: `ROCR_VISIBLE_DEVICES` による `gfx1101` 固定

iGPU を有効化すると、ROCm は RX 7800 XT（`gfx1101`）と Ryzen 7 9700X 内蔵 iGPU（`gfx1036`）の 2 つの GPU Agent を列挙する。意図せず iGPU 側へ推論カーネルがディスパッチされる事故を防ぐため、環境変数で `gfx1101` のインデックスを明示固定する。

```bash
# 1. GPU Agent の列挙順を確認（gfx1101 の番号を確認）
rocminfo | grep -E "Agent |Name:|Marketing Name:|Device Type:"

# 2. amd-smi でデバイス番号と VRAM 容量（16368 MiB）を照合
amd-smi list
```

`gfx1101` が GPU インデックス `0` である場合、`~/.bashrc`（および起動スクリプト）に以下を設定する。

```bash
export ROCR_VISIBLE_DEVICES=0
export HIP_VISIBLE_DEVICES=0
# HSA_OVERRIDE_GFX_VERSION は設定しない（gfx1101 ネイティブ対応）
unset HSA_OVERRIDE_GFX_VERSION
```

> 注意: マザーボードの PCIe バス列挙順によっては iGPU が `0`、RX 7800 XT が `1` になる場合がある。必ず `rocminfo` と `amd-smi list` の出力で `gfx1101` に対応するインデックスを確認してから数値を設定すること。

### 手順 4: `rocm102_igpu_dgpu_audit.py` によるヘッドレス監査

ケーブル移管後、リポジトリ内の監査スクリプトを実行し、RX 7800 XT が完全にヘッドレス状態であることを検証する。

```bash
cd ~/Strata
python3 tools/rocm102_igpu_dgpu_audit.py
```

### iGPU 移行完了チェックリスト

- [ ] BIOS で `iGPU Multi-Monitor = Enabled` および `Primary Display = IGFX` を設定済み
- [ ] ディスプレイケーブルがマザーボード側端子に接続され、Ubuntu デスクトップが表示されている
- [ ] `rocminfo` で `gfx1101 / AMD Radeon RX 7800 XT / KERNEL_DISPATCH` が確認できる
- [ ] `ROCR_VISIBLE_DEVICES` が `gfx1101` のデバイス番号に固定され、`HSA_OVERRIDE_GFX_VERSION` が未設定である
- [ ] `rocm102_igpu_dgpu_audit.py` で RX 7800 XT の全 DRM コネクタが `disconnected`、`linux_rocm_headless` (`15.50 GiB`) と判定された
- [ ] Windows 11 側でも起動を確認し、必要に応じて dGPU 側を使うアプリ設定を把握済み

## 4. Windows `K:\Models`（`nvme1n1`, NTFS）の読み取り専用マウント手順

量子化モデル（GGUF 等）は Windows 側の `K:\Models`（`nvme1n1`, NTFS）に単一保管し、Ubuntu 側からは**読み取り専用（Read-Only）**でマウントして直接参照する。これにより、大容量モデルを 2 重保存せずに SSD 容量を節約しつつ、NTFS ファイルシステム破損リスクを排除する。

### 前提作業: Windows 側「高速スタートアップ」の完全無効化

Windows の高速スタートアップ（休止状態ファイル `hiberfil.sys`）が有効なままだと、NTFS ボリュームがダーティフラグ付きでロックされ、Linux 側でマウント失敗や不整合の原因となる。Windows 11 の管理者権限 PowerShell またはコマンドプロンプトで必ず無効化する。

```powershell
powercfg /h off
```

実行後、Windows を一度完全にシャットダウンしてから Ubuntu を起動する。

### `/etc/fstab` の安全な `ntfs3` 読み取り専用設定

Ubuntu 24.04.5 LTS ではカーネル組み込みの `ntfs3` ドライバを使用し、書き込みを物理的に禁止する `ro` オプションと起動ブロックを防ぐ `nofail` を付与する。

1. `nvme1n1` の対象パーティション UUID と、自身の `uid` / `gid`（通常は `1000`）を確認する。

```bash
lsblk -f /dev/nvme1n1
id -u && id -g
```

2. マウントポイントを作成する。

```bash
sudo mkdir -p /mnt/win_k
```

3. `/etc/fstab` の末尾に以下を追記する（`<NVME1N1_UUID>` は手順 1 で確認した実際の UUID に置換）。

```text
UUID=<NVME1N1_UUID> /mnt/win_k ntfs3 ro,noatime,nofail,uid=1000,gid=1000 0 0
```

4. systemd を再読み込みし、マウントテストと読み取り専用状態の検証を行う。

```bash
sudo systemctl daemon-reload
sudo mount -a
findmnt /mnt/win_k
ls -la /mnt/win_k/Models
```

`findmnt /mnt/win_k` の `OPTIONS` 列に `ro,noatime` が含まれていれば正常である。

### ゼロ重複シンボリックリンク接続と ext4 配置ルール

リポジトリ付属スクリプトを用いて、モデルディレクトリをコピーなしで Strata 環境へ接続する（既定は `--dry-run` のため安全に確認後 `--apply` で反映する）。

```bash
cd ~/Strata
bash tools/MOUNT-WIN-K-MODELS-RO-LINUX.sh --dry-run
bash tools/MOUNT-WIN-K-MODELS-RO-LINUX.sh --apply
```

- **厳守ルール（NTFS 書き込み禁止）**: Strata の Git リポジトリ、CMake / ROCm ビルド成果物、Node.js / Python 仮想環境、ベンチマーク結果、一時ログは**必ず Ubuntu ネイティブ ext4 上の `~/Strata` に配置する**。`/mnt/win_k` はモデルファイルの読み込み専用として扱い、ビルドや実行ファイル配置には一切使用しない。

## 5. Ubuntu Desktop UI 起動・テレメトリ・初回起動A/B検証コマンド集

### 5.1 厳格 0-SSD システム設定（Swap 無効化・`mlock`・THP）

32 GB DDR5-5600 RAM 上で `Pagefile / Swap == 0` を厳守し、モデルおよび PLE（Per-Layer Embeddings）を SSD スワップへ一切逃がさず RAM 常駐させるための Ubuntu システム設定を行う。

```bash
# 1. vm.swappiness=0 を永続化
echo 'vm.swappiness=0' | sudo tee /etc/sysctl.d/99-strata-zero-ssd.conf
sudo sysctl --system

# 2. スワップが完全に無効であることを確認（出力が空であること）
swapon --show
# スワップが有効な場合は即時停止し、/etc/fstab の swap 行をコメントアウトする
# sudo swapoff -a

# 3. ulimit -l unlimited（mlock 上限撤廃）を永続化
sudo tee /etc/security/limits.d/99-strata-memlock.conf << 'EOF'
* soft memlock unlimited
* hard memlock unlimited
EOF

# 4. Transparent Huge Pages (THP) を madvise に設定（2 MiB HugePages 活用）
echo madvise | sudo tee /sys/kernel/mm/transparent_hugepage/enabled
cat /sys/kernel/mm/transparent_hugepage/enabled
```

再ログイン後、以下で設定反映を確認する。

```bash
sysctl vm.swappiness
ulimit -l
swapon --show
```

### 5.2 Ubuntu Desktop UI 起動コマンド

Ubuntu デスクトップ上で Strata Desktop UI を起動する際は、`tools/LAUNCH-STRATA-DESKTOP-LINUX.sh` を使用する（既定 `--dry-run` で安全確認後、`--execute` で起動）。

```bash
cd ~/Strata

# 起動前プリフライト監査のみ実行
bash tools/LAUNCH-STRATA-DESKTOP-LINUX.sh --check-only

# 起動コマンドと環境変数のドライラン確認
bash tools/LAUNCH-STRATA-DESKTOP-LINUX.sh --mode desktop --dry-run

# Strata Desktop UI を実起動
bash tools/LAUNCH-STRATA-DESKTOP-LINUX.sh --mode desktop --execute
```

### 5.3 Linux ネイティブテレメトリ取得（`app/host/server/rx7800xt/linux-rocm-telemetry.mjs`）

Windows 側の HWiNFO64 に代わり、Ubuntu では sysfs `hwmon`（実測消費電力・接合温度・ファン回転数）と `amd-smi`（VRAM 使用量・GPU 稼働率・クロック）を組み合わせた `app/host/server/rx7800xt/linux-rocm-telemetry.mjs` を使用する。電力単価は `31 JPY/kWh` 基準で算出される。

```bash
cd ~/Strata
node -e "import('./app/host/server/rx7800xt/linux-rocm-telemetry.mjs').then(async m => console.log(JSON.stringify(await m.sampleLinuxRocmTelemetry(), null, 2)))"
```

### 5.4 初回起動 A/B 検証コマンド集（`tools/rx7800xt_dual_os_ab.py`）

OS プロファイルごとの性能・電力効率（tok/W・JPY/1M tok）・0-SSD 遵守・KLD 品質ゲートを検証する。

#### A. 現在の dGPU 画面出力構成（`linux_rocm_display` / 上限 `15.00 GiB`）

```bash
cd ~/Strata
python3 tools/rx7800xt_dual_os_ab.py --os linux_rocm_display --hardware-free --json
```

#### B. iGPU 画面出力移行後のヘッドレス構成（`linux_rocm_headless` / 上限 `15.50 GiB`）

```bash
cd ~/Strata
python3 tools/rocm102_igpu_dgpu_audit.py --json
python3 tools/rx7800xt_dual_os_ab.py --os linux_rocm_headless --hardware-free --json
python3 tools/rx7800xt_dual_os_vram_packer.py --profile all --json
```

### 5.5 検証合格基準（Gate Checklist）

- **0-SSD 遵守**: 推論前後で `swapon --show` が空、かつページスワップ発生回数が `0` であること。
- **VRAM 境界遵守**: `linux_rocm_display` で `<= 15,360 MiB`、`linux_rocm_headless` で `<= 15,872 MiB` に収まり、システム RAM への意図しない退避が発生していないこと。
- **品質ゲート（vs `base_w9`）**: Gold `ΔKLD <= 0.001`、Silver `ΔKLD <= 0.005` を満たし、既定 OFF 時は `ΔKLD = 0.0` を維持すること。
- **電力コスト計測**: sysfs `hwmon` + `amd-smi` から `31 JPY/kWh` 換算の消費電力・電力単価メトリクスが欠損なく記録されていること。
