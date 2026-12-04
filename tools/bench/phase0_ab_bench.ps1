<#
.SYNOPSIS
  Phase 0 自動 1 変数 A/B ベンチマークスクリプト（Qwen4-35B-A3B / RX 7800 XT gfx1101 / Windows 11）
.DESCRIPTION
  pengin0503/Strata (rx7800xt-opt) のコード変更ゼロで試せる Phase 0 最適化スイッチ群を
  クリーンな子プロセスで 1 変数ずつ A/B 計測し、Decode / Prefill 速度・VRAM スロット数・
  ベースラインとの生成テキスト一致（退行検知）を CSV とコンソール表へ出力します。
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\phase0_ab_bench.ps1 `
    -StrataExe "C:\path\to\strata-generate.exe" `
    -ModelArgs "--model K:\Qwen4-35B-A3B\UD-IQ3_S\model.strata --max-context 32768 --kv int8 --spec 2 --max-new 128 --temp 0"
#>

[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [string]$StrataExe = ".\build\bin\Release\strata-generate.exe",

    [Parameter(Mandatory = $false)]
    [string]$ModelArgs = "--max-context 32768 --kv int8 --spec 2 --max-new 128 --temp 0",

    [Parameter(Mandatory = $false)]
    [string]$PromptText = "def merge_sorted_lists(a: list[int], b: list[int]) -> list[int]:`n    # Merge two sorted lists in O(n+m) time",

    [Parameter(Mandatory = $false)]
    [string]$OutDir = ".\phase0_ab_results",

    [Parameter(Mandatory = $false)]
    [int]$CooldownSec = 3
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $StrataExe)) {
    Write-Warning "実行ファイルが見つかりません: $StrataExe"
    Write-Host "使い方例: powershell -ExecutionPolicy Bypass -File .\phase0_ab_bench.ps1 -StrataExe '<strata-generate.exeのパス>' -ModelArgs '<モデルパスと基本引数>'" -ForegroundColor Yellow
    exit 1
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$csvPath = Join-Path $OutDir "phase0_ab_${timestamp}.csv"

# テスト対象ケース一覧（すべて baseline に対する 1 変数 A/B）
# BaseEnv: ベースラインの環境変数
$BaseEnv = @{
    "STRATA_WMMA_GEMM" = "1"
}

$Cases = @(
    @{ Name = "00_baseline";               ExtraArgs = "";                                         Env = @{} }
    @{ Name = "01_vram_reserve_256";       ExtraArgs = "--vram-reserve-mib 256";                   Env = @{} }
    @{ Name = "02_megakernel";             ExtraArgs = "";                                         Env = @{ "STRATA_MEGAKERNEL" = "1" } }
    @{ Name = "03_iq512_fused_max3";       ExtraArgs = "";                                         Env = @{ "STRATA_IQ512_FUSED_MAX" = "3" } }
    @{ Name = "04_exp_mode_8_gfx11";       ExtraArgs = "";                                         Env = @{ "STRATA_EXP_MODE" = "8"; "STRATA_GFX11_EXP8" = "1" } }
    @{ Name = "05_adapt_fetch_2";          ExtraArgs = "";                                         Env = @{ "STRATA_ADAPT_FETCH" = "2" } }
    @{ Name = "06_verify_device_hits";     ExtraArgs = "--pcie-frac 0";                            Env = @{ "STRATA_VERIFY_DEVICE_HITS" = "1" } }
    @{ Name = "07_l3_pf_top4";             ExtraArgs = "";                                         Env = @{ "STRATA_L3_PF" = "1"; "STRATA_L3_PF_TOP" = "4" } }
    @{ Name = "08_rdna_kq_all";            ExtraArgs = "";                                         Env = @{ "STRATA_RDNA_KQ_ALL" = "1" } }
    @{ Name = "09_norm_rope";              ExtraArgs = "";                                         Env = @{ "STRATA_NORM_ROPE" = "1" } }
    @{ Name = "10_qsa_rows";               ExtraArgs = "";                                         Env = @{ "STRATA_QSA_ROWS" = "1" } }
    @{ Name = "11_q80_rows1";              ExtraArgs = "";                                         Env = @{ "STRATA_Q80_ROWS1" = "1" } }
    @{ Name = "12_verify_qdedup";          ExtraArgs = "";                                         Env = @{ "STRATA_VERIFY_QDEDUP" = "1" } }
    @{ Name = "13_qfuse_hc";               ExtraArgs = "";                                         Env = @{ "STRATA_QFUSE_HC" = "1" } }
    @{ Name = "14_gr_v3_pf_133";           ExtraArgs = "";                                         Env = @{ "STRATA_GR_V3_PF" = "133" } }
    @{ Name = "15_fuse_wait_hits";         ExtraArgs = "";                                         Env = @{ "STRATA_FUSE_WAIT" = "1"; "STRATA_FUSE_HITS" = "1" } }
    @{ Name = "16_one_token_commit";       ExtraArgs = "";                                         Env = @{ "STRATA_ONE_TOKEN_COMMIT" = "1" } }
    @{ Name = "17_prefill_routed_stream";  ExtraArgs = "";                                         Env = @{ "STRATA_PREFILL_ROUTED_STREAM" = "1" } }
    @{ Name = "18_cpu_share_6144";         ExtraArgs = "";                                         Env = @{ "STRATA_PREFILL_CPU_SHARE_MAX" = "6144"; "STRATA_PREFILL_CPU_SHARE_NT" = "32" } }
    @{ Name = "19_gdn_chunked";            ExtraArgs = "";                                         Env = @{ "STRATA_GDN_CHUNKED" = "1" } }
    @{ Name = "20_ple_compact_stream";     ExtraArgs = "";                                         Env = @{ "STRATA_PLE_COMPACT" = "1"; "STRATA_PLE_COPY_STREAM" = "1" } }
    @{ Name = "21_row_pf_hint_0";          ExtraArgs = "";                                         Env = @{ "STRATA_ROW_PF_HINT" = "0" } }
    @{ Name = "22_lookup_max_t_12";        ExtraArgs = "--lookup-max-t 12";                        Env = @{ "STRATA_SPEC_COST" = "1" } }
    @{ Name = "23_deferred_register";      ExtraArgs = "";                                         Env = @{ "STRATA_DEFERRED_REGISTER" = "1" } }
    @{ Name = "24_kv_grow";                ExtraArgs = "--kv-grow";                                Env = @{} }
    @{ Name = "25_q8p_grid_600_wave1";     ExtraArgs = "";                                         Env = @{ "STRATA_Q8P_GRID" = "600" } }
)

function Run-BenchCase {
    param($Case)

    $logOut = Join-Path $OutDir "$($Case.Name)_stdout.txt"
    $logErr = Join-Path $OutDir "$($Case.Name)_stderr.txt"

    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = (Resolve-Path $StrataExe).Path
    $escapedPrompt = $PromptText.Replace('"', '\"')
    $allArgs = "$ModelArgs $($Case.ExtraArgs) --prompt `"$escapedPrompt`""
    $psi.Arguments = $allArgs.Trim()
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true

    # クリーンな環境変数を適用（他ケースの STRATA_* 漏れを防止）
    foreach ($k in @($psi.EnvironmentVariables.Keys)) {
        if ($k -like "STRATA_*") { $psi.EnvironmentVariables.Remove($k) }
    }
    foreach ($k in $BaseEnv.Keys) { $psi.EnvironmentVariables[$k] = $BaseEnv[$k] }
    foreach ($k in $Case.Env.Keys) { $psi.EnvironmentVariables[$k] = $Case.Env[$k] }

    Write-Host ("[{0}] Running: {1} ..." -f (Get-Date -Format "HH:mm:ss"), $Case.Name) -ForegroundColor Cyan
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $proc = [System.Diagnostics.Process]::Start($psi)
    $stdoutTask = $proc.StandardOutput.ReadToEndAsync()
    $stderrTask = $proc.StandardError.ReadToEndAsync()
    $proc.WaitForExit()
    $sw.Stop()

    $stdout = $stdoutTask.Result
    $stderr = $stderrTask.Result
    [System.IO.File]::WriteAllText($logOut, $stdout, [System.Text.Encoding]::UTF8)
    [System.IO.File]::WriteAllText($logErr, $stderr, [System.Text.Encoding]::UTF8)

    $combined = "$stdout`n$stderr"

    # ログから代表メトリクスを抽出（Strata 出力形式の揺らぎに対応）
    $decodeTps = ""
    if ($combined -match "(?i)decode[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*tok/s") { $decodeTps = $Matches[1] }
    elseif ($combined -match "(?i)([0-9]+(?:\.[0-9]+)?)\s*tok/s\s*\(decode\)") { $decodeTps = $Matches[1] }

    $prefillTps = ""
    if ($combined -match "(?i)(?:prefill|prompt)[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*tok/s") { $prefillTps = $Matches[1] }

    $slots = ""
    if ($combined -match "(?i)([0-9,]+)\s*slots") { $slots = $Matches[1].Replace(",", "") }

    $envSummary = ($Case.Env.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ";"
    return [PSCustomObject]@{
        Case        = $Case.Name
        ExitCode    = $proc.ExitCode
        WallSec     = [Math]::Round($sw.Elapsed.TotalSeconds, 2)
        DecodeTokS  = $decodeTps
        PrefillTokS = $prefillTps
        CacheSlots  = $slots
        OutputHash  = ([System.BitConverter]::ToString(
                          [System.Security.Cryptography.SHA256]::Create().ComputeHash(
                              [System.Text.Encoding]::UTF8.GetBytes($stdout.Trim())
                          )
                      ).Replace("-", "").Substring(0, 12))
        ExtraArgs   = $Case.ExtraArgs
        EnvVars     = $envSummary
    }
}

$results = @()
$baseHash = $null
$baseDecode = $null

foreach ($c in $Cases) {
    $r = Run-BenchCase -Case $c
    if ($c.Name -eq "00_baseline") {
        $baseHash = $r.OutputHash
        if ($r.DecodeTokS) { $baseDecode = [double]$r.DecodeTokS }
    }
    $matchStr = if ($r.ExitCode -ne 0) { "FAIL" } elseif ($r.OutputHash -eq $baseHash) { "EXACT" } else { "DIFF(check KL)" }
    $deltaPct = ""
    if ($baseDecode -and $r.DecodeTokS) {
        $d = (([double]$r.DecodeTokS - $baseDecode) / $baseDecode) * 100.0
        $deltaPct = ("{0:+0.0;-0.0;0.0}%" -f $d)
    }
    $r | Add-Member -NotePropertyName "DecodeDelta" -NotePropertyValue $deltaPct
    $r | Add-Member -NotePropertyName "Parity"      -NotePropertyValue $matchStr
    $results += $r

    # 途中経過も毎回 CSV 保存（途中で止めてもデータが残る）
    $results | Export-Csv -Path $csvPath -NoTypeInformation -Encoding UTF8
    if ($CooldownSec -gt 0) { Start-Sleep -Seconds $CooldownSec }
}

Write-Host "`n=== Phase 0 1-Variable A/B Summary ===" -ForegroundColor Green
$results | Format-Table Case, ExitCode, DecodeTokS, DecodeDelta, PrefillTokS, CacheSlots, Parity, WallSec -AutoSize
Write-Host "Saved CSV: $csvPath" -ForegroundColor Green
