#!/usr/bin/env pwsh
<#
.SYNOPSIS
  10-minute Sustained Performance (Burst vs Sustained) Benchmark Orchestrator for RX 7800 XT (Windows 11).
  Integrates HWiNFO64 Shared Memory (primary) or CSV fallback + 31 JPY/kWh energy/cost calculation.
#>
param(
    [ValidateSet('HWiNFO_SM2', 'HWiNFO_CSV')]
    [string]$TelemetryMode = 'HWiNFO_SM2',
    [string]$HWiNFOCsvPath = '',
    [string]$BaseUrl = 'http://127.0.0.1:8095',
    [int]$DurationSec = 600,
    [int]$BurstTokens = 256,
    [double]$YenPerKwh = 31.0,
    [string]$OutDir = "bench-results\sustained_10m_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot '..')
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# Win11 WDDM hard invariants
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
$env:STRATA_HIP_GRAPH = '0'
$env:STRATA_HIP_SAFE_CAP_MIB = '14848'
$env:STRATA_PLE_AUTO_RAM = '0'
$env:STRATA_ARENA_RAM_FALLBACK = '0'

if ($TelemetryMode -eq 'HWiNFO_SM2') {
    Write-Host "[Phase 0] Probing HWiNFO64 Shared Memory..."
    python (Join-Path $RepoRoot 'tools\win11_hwinfo_telemetry.py') --probe | Out-File (Join-Path $OutDir 'hwinfo_probe.json') -Encoding utf8
    if ($LASTEXITCODE -ne 0) {
        throw "HWiNFO64 Shared Memory probe failed. Enable Shared Memory Support in HWiNFO64 or pass -TelemetryMode HWiNFO_CSV."
    }
}

$PyScript = @'
import json, statistics, sys, threading, time, urllib.request
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import win11_hwinfo_telemetry as hw

base_url = sys.argv[2]
duration_s = int(sys.argv[3])
burst_tok = int(sys.argv[4])
yen_kwh = float(sys.argv[5])
tel_mode = sys.argv[6]
csv_path = sys.argv[7]
out_dir = Path(sys.argv[8])

def run_completion(max_tokens: int, prompt: str) -> dict:
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    tok_times = []
    usage, timings = {}, {}
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            delta = (ev.get("choices") or [{}])[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                now = time.perf_counter()
                if ttft is None:
                    ttft = now - t0
                tok_times.append(now)
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
    t_end = time.perf_counter()
    return {"t0": t0, "t_end": t_end, "ttft_s": ttft, "tok_times": tok_times, "usage": usage, "timings": timings}

reader = hw.HWiNFOSharedMemoryReader() if tel_mode == "HWiNFO_SM2" else None
sampler = hw.PowerSamplerThread(reader, interval_s=0.2) if reader else None
if sampler:
    sampler.start()

print("[Phase 1] Running 3x Burst (256 tok) baseline...")
burst_prompt = "RX 7800 XT における RDNA 3 Wave32 と LDS 最適化の要点を、自然な日本語で詳しく解説してください。"
burst_runs = []
for i in range(3):
    r = run_completion(burst_tok, burst_prompt)
    tps = r["timings"].get("predicted_per_second") or (len(r["tok_times"]) / max(1e-6, r["t_end"] - r["t0"]))
    burst_runs.append(tps)
burst_p50 = statistics.median(burst_runs)

print(f"[Phase 2] Running {duration_s}s continuous sustained generation...")
t_sust_start = time.perf_counter()
t_sust_epoch_start = time.time()
sust_prompt = (
    "ローカルLLM推論エンジンにおけるメモリ帯域・KVキャッシュ・投機的デコード・熱スロットリングの関係について、"
    "1万字規模の技術解説書を章立てして途切れず詳細に執筆してください。"
)
all_tok_times = []
total_out_tokens = 0
round_idx = 0
while (time.perf_counter() - t_sust_start) < duration_s:
    round_idx += 1
    r = run_completion(2048, f"{sust_prompt} (Part {round_idx})")
    all_tok_times.extend(r["tok_times"])
    total_out_tokens += (r["usage"].get("completion_tokens") or len(r["tok_times"]))
t_sust_end = time.perf_counter()
t_sust_epoch_end = time.time()

samples = sampler.stop() if sampler else hw.load_hwinfo_csv(Path(csv_path), t_sust_epoch_start, t_sust_epoch_end)
if reader:
    reader.close()

# Filter samples to sustained window
if sampler:
    sust_samples = [s for s in samples if t_sust_start <= s.t_mono <= t_sust_end]
else:
    sust_samples = samples

# 30s bucket aggregation
buckets_30s = []
n_buckets = max(1, int((t_sust_end - t_sust_start) // 30) + 1)
for b in range(n_buckets):
    b_start = t_sust_start + b * 30
    b_end = b_start + 30
    b_toks = [t for t in all_tok_times if b_start <= t < b_end]
    if sampler:
        b_samps = [s for s in sust_samples if b_start <= s.t_mono < b_end]
    else:
        b_samps = [s for s in sust_samples if (t_sust_epoch_start + b * 30) <= s.t_mono < (t_sust_epoch_start + (b + 1) * 30)]
    if not b_toks and not b_samps:
        continue
    b_tps = round(len(b_toks) / min(30.0, max(1.0, min(b_end, t_sust_end) - b_start)), 2)
    b_cost = hw.summarize_telemetry_and_cost(b_samps, tokens_out=max(1, len(b_toks)), cfg=hw.CostConfig(yen_per_kwh=yen_kwh))
    buckets_30s.append({
        "bucket_idx": b,
        "window_s": f"{b*30}-{(b+1)*30}s",
        "tok_count": len(b_toks),
        "approx_tok_s": b_tps,
        "sensors": b_cost["sensors"],
    })

overall = hw.summarize_telemetry_and_cost(sust_samples, tokens_out=max(1, total_out_tokens), cfg=hw.CostConfig(yen_per_kwh=yen_kwh))
sust_tps = round(total_out_tokens / max(1e-6, t_sust_end - t_sust_start), 2)
drift_pct = round(((sust_tps - burst_p50) / burst_p50) * 100.0, 2) if burst_p50 > 0 else 0.0

report = {
    "burst_p50_tok_s": round(burst_p50, 2),
    "sustained_tok_s": sust_tps,
    "burst_vs_sustained_drift_pct": drift_pct,
    "total_out_tokens": total_out_tokens,
    "duration_s": round(t_sust_end - t_sust_start, 2),
    "overall_telemetry_and_cost": overall,
    "buckets_30s": buckets_30s,
}
(out_dir / "sustained_10m_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report["overall_telemetry_and_cost"]["energy_and_cost"], ensure_ascii=False, indent=2))
print(f"Burst p50: {burst_p50:.2f} tok/s | Sustained: {sust_tps:.2f} tok/s | Drift: {drift_pct:+.2f}%")
'@

$PyPath = Join-Path $OutDir '_run_sustained.py'
$PyScript | Out-File -FilePath $PyPath -Encoding utf8
python $PyPath (Join-Path $RepoRoot 'tools') $BaseUrl $DurationSec $BurstTokens $YenPerKwh $TelemetryMode $HWiNFOCsvPath $OutDir
