#!/usr/bin/env python3
"""
Unit tests for tools/rx7800xt_power_efficiency_analyzer.py (stdlib-only unittest).
Covers:
  - Win11 HWiNFO64 CSV parsing (unit normalization V->mV, GB->MiB, thermal throttle flag)
  - Linux amdgpu sysfs CSV (ROCM-TELEMETRY-WATCH-LINUX.sh format) + JSONL parsing
  - Linux rocm-smi --json single snapshot & multi-snapshot parsing (iGPU skip >= 8 GiB dGPU)
  - tok/W and JPY per 1M tokens math (default 31.0 JPY/kWh)
  - PPT <= 212W compliance pass/fail
  - Voltage <= 1050 mV cap check pass/fail/unavailable
  - Thermal throttling warning & critical alerts
  - CLI --json and --strict exit code behavior
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

# Ensure sibling import works whether invoked from repo root or tools/
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import rx7800xt_power_efficiency_analyzer as mod


class TestRx7800xtPowerEfficiencyAnalyzer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_win11_hwinfo_csv_compliant_and_cost_math(self) -> None:
        csv_text = (
            "Date,Time,GPU PPT [W],GPU Total Board Power [W],GPU Core Voltage (VDDCR_GFX) [V],"
            "GPU Temperature [°C],GPU Hot Spot Temperature [°C],GPU Memory Junction Temperature [°C],"
            "GPU Clock [MHz],GPU Memory Clock [MHz],GPU D3D Memory Dedicated [GB],CPU Package Power (SMU) [W]\n"
            "09.12.2026,10:00:00.000,200.0,200.0,1.020,68.0,84.0,78.0,2350,1218,12.5,45.0\n"
            "09.12.2026,10:00:05.000,200.0,200.0,1.030,70.0,86.0,80.0,2360,1218,12.5,45.0\n"
            "09.12.2026,10:00:10.000,200.0,200.0,1.045,71.0,88.0,82.0,2340,1218,12.5,45.0\n"
        )
        p = self.tmp_dir / "hwinfo_ok.csv"
        p.write_text(csv_text, encoding="cp1252")

        fmt, samples = mod.load_telemetry(p)
        self.assertEqual(fmt, "hwinfo_csv")
        self.assertEqual(len(samples), 3)
        self.assertAlmostEqual(samples[0].voltage_mv, 1020.0)
        self.assertAlmostEqual(samples[0].vram_used_mib, 12800.0)

        # 10s @ 200 W = 2000 J; 1000 tokens -> 100 tok/s -> 0.5 tok/W -> 2.0 J/tok
        # kWh/1M tok = 2.0 / 3.6 = 0.55555... -> JPY/1M tok = 0.55555... * 31.0 = 17.22 JPY
        report = mod.analyze_samples(samples, tokens=1000, source_label=fmt)
        eff = report["efficiency"]
        comp = report["compliance"]

        self.assertAlmostEqual(report["duration_s"], 10.0, places=2)
        self.assertAlmostEqual(report["tok_per_s"], 100.0, places=2)
        self.assertAlmostEqual(eff["avg_gpu_w"], 200.0, places=2)
        self.assertAlmostEqual(eff["gpu_tok_per_w"], 0.5, places=4)
        self.assertAlmostEqual(eff["gpu_jpy_per_1m_tok"], round((2.0 / 3.6) * 31.0, 2), places=2)

        self.assertTrue(comp["overall_pass"])
        self.assertTrue(comp["ppt"]["compliant"])
        self.assertAlmostEqual(comp["ppt"]["headroom_w"], 12.0, places=2)
        self.assertTrue(comp["voltage"]["compliant"])
        self.assertAlmostEqual(comp["voltage"]["max_mv"], 1045.0, places=2)
        self.assertFalse(comp["thermal_throttling_detected"])
        self.assertEqual(report["alerts"], [])

    def test_ppt_voltage_and_thermal_throttle_violations(self) -> None:
        csv_text = (
            "Date,Time,GPU PPT [W],GPU Core Voltage (VDDCR_GFX) [mV],"
            "GPU Temperature [°C],GPU Hot Spot Temperature [°C],GPU Memory Junction Temperature [°C],"
            "GPU Thermal Throttling [Yes/No]\n"
            "2026-12-09,10:00:00,210.0,1040,78.0,96.0,88.0,No\n"
            "2026-12-09,10:00:01,225.5,1085,91.0,108.5,101.0,Yes\n"
        )
        p = self.tmp_dir / "hwinfo_fail.csv"
        p.write_text(csv_text, encoding="utf-8")

        fmt, samples = mod.load_telemetry(p)
        report = mod.analyze_samples(samples, tokens=120, source_label=fmt)
        comp = report["compliance"]

        self.assertFalse(comp["overall_pass"])
        self.assertFalse(comp["ppt"]["compliant"])
        self.assertEqual(comp["ppt"]["exceedance_count"], 1)
        self.assertAlmostEqual(comp["ppt"]["max_w"], 225.5, places=2)

        self.assertFalse(comp["voltage"]["compliant"])
        self.assertEqual(comp["voltage"]["exceedance_count"], 1)
        self.assertAlmostEqual(comp["voltage"]["max_mv"], 1085.0, places=2)

        self.assertTrue(comp["thermal_throttling_detected"])
        codes = {a["code"] for a in report["alerts"]}
        self.assertIn("HOTSPOT_THROTTLE", codes)
        self.assertIn("EDGE_THROTTLE", codes)
        self.assertIn("MEM_THROTTLE", codes)
        self.assertIn("HW_THERMAL_THROTTLE_FLAG", codes)

    def test_linux_amdgpu_sysfs_csv_parser(self) -> None:
        csv_text = (
            "timestamp,gpu_source,gpu_card,vram_used_mib,vram_total_mib,gpu_busy_pct,"
            "sclk_mhz,mclk_mhz,temp_edge_c,temp_junction_c,power_w,"
            "mem_total_mib,mem_available_mib,mem_used_mib,swap_total_mib,swap_used_mib,zero_ssd_ok\n"
            "2026-12-09T10:00:00+09:00,sysfs,card1,12288.0,16368.0,98,2380,1218,66.0,82.0,208.0,"
            "32000.0,18000.0,14000.0,0.0,0.0,true\n"
            "2026-12-09T10:00:02+09:00,sysfs,card1,12300.0,16368.0,99,2390,1218,68.0,85.0,212.0,"
            "32000.0,17900.0,14100.0,0.0,0.0,true\n"
        )
        p = self.tmp_dir / "rx7800xt_sysfs.csv"
        p.write_text(csv_text, encoding="utf-8")

        fmt, samples = mod.load_telemetry(p)
        self.assertEqual(fmt, "amdgpu_sysfs_csv")
        self.assertEqual(len(samples), 2)

        report = mod.analyze_samples(samples, tokens=210, source_label=fmt)
        self.assertTrue(report["compliance"]["overall_pass"])
        self.assertTrue(report["compliance"]["ppt"]["compliant"])
        self.assertEqual(report["compliance"]["voltage"]["status"], "unavailable")
        self.assertIsNone(report["compliance"]["voltage"]["compliant"])
        self.assertTrue(report["compliance"]["zero_ssd_ok"])
        self.assertAlmostEqual(report["efficiency"]["avg_gpu_w"], 210.0, places=2)
        self.assertAlmostEqual(report["efficiency"]["gpu_tok_per_w"], 0.5, places=4)

    def test_linux_rocm_smi_json_skips_igpu_and_parses_dgpu(self) -> None:
        # card0 is Ryzen 7 9700X iGPU (512 MiB); card1 is RX 7800 XT (16 GiB)
        snapshots = [
            {
                "timestamp": "2026-12-09T10:00:00+09:00",
                "card0": {
                    "VRAM Total Memory (B)": str(512 * 1024 * 1024),
                    "VRAM Total Used Memory (B)": str(128 * 1024 * 1024),
                    "Average Graphics Package Power (W)": "18.0",
                    "Voltage (mV)": "900",
                },
                "card1": {
                    "VRAM Total Memory (B)": str(16 * 1024 * 1024 * 1024),
                    "VRAM Total Used Memory (B)": str(13 * 1024 * 1024 * 1024),
                    "Average Graphics Package Power (W)": "196.0",
                    "Voltage (mV)": "1025",
                    "Temperature (Sensor edge) (C)": "69.0",
                    "Temperature (Sensor junction) (C)": "87.0",
                    "Temperature (Sensor memory) (C)": "80.0",
                    "sclk clock speed:": "(2410Mhz)",
                    "mclk clock speed:": "(1218Mhz)",
                    "GPU use (%)": "99",
                },
            },
            {
                "timestamp": "2026-12-09T10:00:04+09:00",
                "card0": {
                    "VRAM Total Memory (B)": str(512 * 1024 * 1024),
                    "Average Graphics Package Power (W)": "18.0",
                },
                "card1": {
                    "VRAM Total Memory (B)": str(16 * 1024 * 1024 * 1024),
                    "VRAM Total Used Memory (B)": str(13 * 1024 * 1024 * 1024),
                    "Average Graphics Package Power (W)": "204.0",
                    "Voltage (mV)": "1040",
                    "Temperature (Sensor edge) (C)": "71.0",
                    "Temperature (Sensor junction) (C)": "96.0",  # warning only (>= 95, < 105)
                    "Temperature (Sensor memory) (C)": "82.0",
                    "sclk clock speed:": "(2400Mhz)",
                    "mclk clock speed:": "(1218Mhz)",
                    "GPU use (%)": "100",
                },
            },
        ]
        p = self.tmp_dir / "rocm_smi.json"
        p.write_text(json.dumps(snapshots), encoding="utf-8")

        fmt, samples = mod.load_telemetry(p)
        self.assertEqual(fmt, "rocm_smi_json")
        self.assertEqual(len(samples), 2)
        self.assertAlmostEqual(samples[0].ppt_w, 196.0)
        self.assertAlmostEqual(samples[1].voltage_mv, 1040.0)

        report = mod.analyze_samples(samples, tok_per_s=80.0, source_label=fmt)
        self.assertTrue(report["compliance"]["overall_pass"])
        self.assertTrue(report["compliance"]["ppt"]["compliant"])
        self.assertTrue(report["compliance"]["voltage"]["compliant"])
        self.assertFalse(report["compliance"]["thermal_throttling_detected"])
        self.assertEqual(len(report["alerts"]), 1)
        self.assertEqual(report["alerts"][0]["severity"], "warning")
        self.assertEqual(report["alerts"][0]["code"], "HOTSPOT_WARN")
        self.assertAlmostEqual(report["efficiency"]["gpu_tok_per_w"], 80.0 / 200.0, places=4)

    def test_cli_json_and_strict_exit_code(self) -> None:
        snap = {
            "card0": {
                "VRAM Total Memory (B)": str(16 * 1024 * 1024 * 1024),
                "Average Graphics Package Power (W)": "230.0",
                "Voltage (mV)": "1090",
                "Temperature (Sensor junction) (C)": "88.0",
            }
        }
        p = self.tmp_dir / "rocm_fail.json"
        out_p = self.tmp_dir / "report.json"
        p.write_text(json.dumps(snap), encoding="utf-8")

        rc = mod.main([str(p), "--tok-per-s", "90", "--duration-s", "10", "--out-json", str(out_p), "--json", "--strict"])
        self.assertEqual(rc, 2)
        saved = json.loads(out_p.read_text(encoding="utf-8"))
        self.assertFalse(saved["compliance"]["overall_pass"])
        self.assertFalse(saved["compliance"]["ppt"]["compliant"])
        self.assertFalse(saved["compliance"]["voltage"]["compliant"])


if __name__ == "__main__":
    unittest.main()
