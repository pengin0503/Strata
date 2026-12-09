"""Hardware-free unit tests for tools/rocm_power_thermal_cost.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import rocm_power_thermal_cost as ptc  # noqa: E402

SCRIPT = REPO_ROOT / "tools" / "rocm_power_thermal_cost.py"


class TestRocmPowerThermalCost(unittest.TestCase):
    def test_parse_amd_smi_json_and_csv(self) -> None:
        smi_sample, sensors_sample = ptc.get_dry_run_samples()
        gpus = ptc.parse_amd_smi_json(smi_sample)
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0].arch, "gfx1101")
        self.assertAlmostEqual(gpus[0].power_w or 0.0, 212.0, places=2)
        self.assertAlmostEqual(gpus[0].temp_junction_c or 0.0, 82.0, places=2)

        csv_text = (
            "gpu,market_name,gfx_version,average_socket_power,edge,junction,mem,vram_used,gfx_activity\n"
            "0,AMD Radeon RX 7800 XT,gfx1101,210 W,63 C,81 C,75 C,14000 MB,98 %\n"
        )
        csv_gpus = ptc.parse_amd_smi_csv(csv_text)
        self.assertEqual(len(csv_gpus), 1)
        self.assertAlmostEqual(csv_gpus[0].power_w or 0.0, 210.0, places=2)
        self.assertAlmostEqual(csv_gpus[0].temp_mem_c or 0.0, 75.0, places=2)

        sensors = ptc.parse_sensors_json(sensors_sample)
        self.assertEqual(len(sensors.cpus), 1)
        self.assertAlmostEqual(sensors.cpus[0].tctl_c or 0.0, 68.5, places=2)
        self.assertEqual(len(sensors.gpus), 2)

    def test_thermal_gate_pass_and_fail(self) -> None:
        smi_sample, sensors_sample = ptc.get_dry_run_samples()
        checks, passed = ptc.evaluate_thermal_gate(
            ptc.parse_amd_smi_json(smi_sample), ptc.parse_sensors_json(sensors_sample)
        )
        self.assertTrue(passed)
        self.assertGreaterEqual(len(checks), 5)

        hot_sensors = {
            "k10temp-pci-00c3": {"Tctl": {"temp1_input": 92.5}},
            "amdgpu-pci-0300": {"edge": {"temp1_input": 88.0}, "junction": {"temp2_input": 108.0}, "mem": {"temp3_input": 97.0}},
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "hot_sensors.json"
            p.write_text(json.dumps(hot_sensors), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), "--sensors-json", str(p), "--format", "json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2)
            data = json.loads(proc.stdout)
            self.assertFalse(data["thermal_gate_passed"])

    def test_electricity_cost_31_jpy_per_kwh(self) -> None:
        cost = ptc.calculate_electricity_cost(gpu_power_w=212.0, system_overhead_w=65.0, jpy_per_kwh=31.0, tok_s=130.0)
        self.assertAlmostEqual(cost.total_wall_w, 277.0, places=4)
        self.assertAlmostEqual(cost.jpy_per_hour, 0.277 * 31.0, places=4)
        self.assertAlmostEqual(cost.jpy_per_day_24h, 0.277 * 31.0 * 24.0, places=4)
        self.assertIsNotNone(cost.jpy_per_1m_tok)
        self.assertGreater(cost.tok_per_joule or 0.0, 0.0)

    def test_cli_dry_run_json_and_markdown(self) -> None:
        res_json = subprocess.run(
            [sys.executable, str(SCRIPT), "--dry-run", "--tok-s", "125.0", "--format", "json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_json.returncode, 0, res_json.stderr)
        payload = json.loads(res_json.stdout)
        self.assertTrue(payload["thermal_gate_passed"])
        self.assertGreater(payload["cost"]["jpy_per_hour"], 0.0)
        self.assertGreater(payload["cost"]["jpy_per_1m_tok"], 0.0)

        res_md = subprocess.run(
            [sys.executable, str(SCRIPT), "--dry-run", "--format", "markdown"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_md.returncode, 0, res_md.stderr)
        self.assertIn("Thermal Gate: PASS", res_md.stdout)
        self.assertIn("31.00 JPY/kWh", res_md.stdout)


if __name__ == "__main__":
    unittest.main()
