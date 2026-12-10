# Linux（Ubuntu 24.04.5 LTS）固有最適化 & ROCm 10.2 プロセス限定オーバーレイ深掘りガイド

- **最終更新**: `2026-12-10`
- **対象構成**: AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB) + Ryzen 7 9700X (8C/16T 単一 CCD, 32 MiB L3, 内蔵 iGPU) + 32 GB DDR5-5600 + Ubuntu 24.04.5 LTS + apt ROCm 10.2
- **ユーザー運用境界（`docs/agy/USER_OPERATING_PREFERENCES.json` 準拠）**:
  - システム `/opt/rocm` やカーネルドライバ（`amdgpu.ko`）は改変しない。
  - **Ubuntu 標準基準は Display（安全天井 `14,848 MiB`）**。BIOS/ケーブル変更を伴う iGPU Headless 切替は起動時に自動設定できない限り実施しない。
  - **`0-SSD`** は `mix-s` 等の収まるモデルでは厳守し、物理的に不可能な超巨大モデルでは無理に固執せず許容する。
  - **GPU 電力・電圧変更は保守的に運用**（危険な低電圧・OC・`ppfeaturemask` 手動編集は避け、終了時に自動復元される標準 `COMPUTE` プロファイル程度にとどめる）。

## 1. ROCm 10.2 ユーザー空間オーバーレイ深掘り（推論プロセス限定）

### 1.1 `LD_LIBRARY_PATH` 単体差し替えの落とし穴（`RPATH` vs `RUNPATH`）
`~/strata-rocm-overlay/lib/` に単体ビルドまたは上流 nightly 抽出の `.so`（`libhipblaslt.so`, `libamdhip64.so`, `libhsa-runtime64.so`）を置いても、実行バイナリに `DT_RPATH=/opt/rocm/lib` が焼き込まれていると `LD_LIBRARY_PATH` より `RPATH` が優先されて無視される。

```bash
# 事前確認（RUNPATH なら LD_LIBRARY_PATH が効く / RPATH なら LD_PRELOAD が必要）
readelf -d build-hip/strata-mix | grep -E 'RPATH|RUNPATH'
# 実際にオーバーレイ側の .so が読まれたか確認
LD_LIBRARY_PATH="$HOME/strata-rocm-overlay/lib:${LD_LIBRARY_PATH:-}" ldd build-hip/strata-mix | grep -E 'hip|hsa|blas'
```

### 1.2 `hipBLASLt` Tensile ライブラリ単体オーバーライド（最も安全・高効果）
`libhipblaslt.so` 自体を差し替えなくても、**`HIPBLASLT_TENSILE_LIBPATH`** だけで `gfx1101` 向け TensileLite ライブラリ（`.dat` / `.co`）を推論プロセス限定で差し替え可能（[AMD hipBLASLt Docs](https://rocm.docs.amd.com/projects/hipBLASLt/en/latest/clients.html)）。

```bash
HIPBLASLT_TENSILE_LIBPATH="$HOME/strata-rocm-overlay/hipblaslt/library" \
STRATA_HIPBLASLT_TUNING="$HOME/strata-rocm-overlay/gfx1101-hipblaslt.txt" \
  bash tools/BENCH-XESTRATA-MIX-S-AB.sh
```

### 1.3 ROCm 10.2 起動時限定ランタイム変数 A/B 候補
| 環境変数 | 効果 / 狙い | A/B 注意点 |
| --- | --- | --- |
| `HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0` | RX 7800 XT のみ露出（9700X iGPU への誤プローブ・VRAM 誤帰属防止） | `HSA_OVERRIDE_GFX_VERSION` は未設定を確認 |
| `HIP_FORCE_DEV_KERNARG=1` | カーネル引数をデバイスメモリ配置（起動遅延 2–3 µs 短縮、[ROCm Docs](https://rocm.docs.amd.com/en/latest/reference/environment-variables/index.html)） | ROCm 10.2 既定 `1` の維持を確認 |
| `HSA_NO_SCRATCH_RECLAIM=1` | ディスパッチ間の KFD スクラッチ回収ストールを抑制 | `M13` の `host_dispatch_gap_pct` と VRAM 増減を確認 |
| `HSA_ENABLE_INTERRUPT=0` | 完了待ちを OS 割り込み（IRQ）からビジーポーリングへ切替え、decode 尾遅延を削減 | CPU 1 コア占有と引き換え。9700X の電力・decode 速度を A/B |
| `HSA_ENABLE_SDMA`（`1` vs `0`） | `Q5_1` PLE や小転送で DMA エンジンと blit シェーダの優劣を検証 | `M11` `pcie_h2d_d2h_time_ms` で判定 |

## 2. ROCm 以外に Linux でしかできない安全なシステム最適化

### 2.1 PCIe / IOMMU パススルー & 16 GiB ReBAR 確認（H2D/D2H 帯域・遅延）
- **GRUB カーネル引数 `iommu=pt`**: AMD 公式の `amdgpu` 最適化手順（[AMD GPU Driver System Optimization](https://instinct.docs.amd.com/projects/amdgpu-docs/en/docs-30.20.0/system-optimization/mi300x.html)）。ソフトウェア IOMMU ページテーブル変換をバイパスし、DDR5 (`Q5_1` PLE) ↔ RX 7800 XT 間の PCIe DMA 遅延を削減。`rocm-bandwidth-test` で実測確認。
- **16 GiB Full ReBAR 確認**: `lspci -vv` で `BAR0` が `16G` であることを確認。

### 2.2 `Q5_1` PLE（14.31 GiB RAM）向け 2 MiB HugePages & モデル別 0-SSD 運用
- **Transparent HugePages（2 MiB）**: `14.31 GiB` の PLE テーブルを 4 KiB ページ（約 370 万エントリ）から 2 MiB ページ（約 7,300 エントリ）へ **512 分の 1 に圧縮**し、トークン埋め込み参照時の TLB ミスと DDR5 ランダムアクセス遅延を削減（`M11` `hugepage_2m_hit_rate_pct` で確認）。
- **モデル別の `0-SSD` 適用**: `mix-s`（12.44 GiB VRAM + 14.31 GiB RAM）では `cgroup v2` `MemorySwapMax=0` + `mlockall` で `pgmajfault == 0` を厳守。RAM+VRAM を物理的に超える超巨大モデル実行時のみ緩和を許可。

### 2.3 Ryzen 7 9700X（単一 CCD 8C/16T）CPU 制御（起動時限定・自動復元）
- **`amd_pstate=active` + `EPP=performance`（推論中のみ）**: トークン毎の HIP ディスパッチやデトークナイズ時の CPU クロック立ち上がりジッタを排除（終了時に `balance_performance` へ自動復元）。
- **物理コアピン留め（`taskset`）+ `nice -n -10`**: 単一 CCD（全 8 コアで 32 MiB L3 共有）の物理コアへディスパッチ・PLE 読出しを配置し、SMT 競合やデスクトップ常駐ノイズを隔離。

### 2.4 GPU 電力プロファイル（安全範囲のみ・危険な OC/低電圧は非実施）
- **標準 `COMPUTE` プロファイル（`pp_power_profile_mode = 5`）のみ起動時 A/B**: 終了時に `trap` で必ず `0` + `auto` へ自動復元する安全な範囲に限定。`amdgpu.ppfeaturemask=0xffffffff` を用いた低電圧・手動周波数カーブ編集は不安定化リスクがあるため行わない。
