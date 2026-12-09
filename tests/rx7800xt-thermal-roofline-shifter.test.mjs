import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import {
  T_MEM_CAP_C,
  T_JUNCTION_WARN_C,
  T_JUNCTION_CRIT_C,
  PPT_LIMIT_W,
  JPY_PER_KWH,
  DEFAULT_TOKENS_PER_20_TURN_TASK,
  GEARS,
  computePowerEfficiency,
  createThermalRooflineShifter,
} from '../app/host/server/rx7800xt/thermal-roofline-shifter.mjs';

describe('TPRS Constants & RX 7800 XT Hardware Limits', () => {
  it('exports exact RX 7800 XT thermal, PPT, and JPY/kWh constants', () => {
    assert.equal(T_MEM_CAP_C, 84);
    assert.equal(T_JUNCTION_WARN_C, 100);
    assert.equal(T_JUNCTION_CRIT_C, 110);
    assert.equal(PPT_LIMIT_W, 212);
    assert.equal(JPY_PER_KWH, 31);
  });
});

describe('computePowerEfficiency — Roofline Math @ 31 JPY/kWh', () => {
  it('computes exact tok/s/W, JPY/1M tokens, and JPY/20-turn task', () => {
    // 250 W total (200W GPU + 50W CPU), 50 tok/s, 31 JPY/kWh, 20,000 tok/task
    // tokPerWatt = 50 / 250 = 0.2 tok/s/W
    // 1M tokens time = 20,000 s = 5.555555... h => 0.25 kW * 5.555555... h = 1.388888... kWh
    // jpyPer1MTokens = 1.388888... * 31 = 43.055555... JPY
    // jpyPer20TurnTask (20k tokens) = 43.055555... * 0.02 = 0.861111... JPY
    const res = computePowerEfficiency({
      tokPerSec: 50,
      gpuPowerW: 200,
      cpuPowerW: 50,
      jpyPerKwh: JPY_PER_KWH,
      tokensPer20TurnTask: DEFAULT_TOKENS_PER_20_TURN_TASK,
    });

    assert.equal(res.valid, true);
    assert.ok(Math.abs(res.tokPerWatt - 0.2) < 1e-9);
    assert.ok(Math.abs(res.gpuTokPerWatt - 0.25) < 1e-9);
    assert.ok(Math.abs(res.jpyPer1MTokens - (250 * 31) / (3.6 * 50)) < 1e-9);
    assert.ok(
      Math.abs(res.jpyPer20TurnTask - res.jpyPer1MTokens * 0.02) < 1e-9,
    );
  });

  it('fails closed without NaN on zero/negative/NaN/Infinity inputs', () => {
    const badCases = [
      { tokPerSec: 0, gpuPowerW: 180, cpuPowerW: 40 },
      { tokPerSec: -10, gpuPowerW: 180, cpuPowerW: 40 },
      { tokPerSec: NaN, gpuPowerW: 180, cpuPowerW: 40 },
      { tokPerSec: 50, gpuPowerW: Infinity, cpuPowerW: 40 },
      { tokPerSec: 50, gpuPowerW: -5, cpuPowerW: 40 },
      { tokPerSec: 50, gpuPowerW: 0, cpuPowerW: 0 },
      { tokPerSec: 50, gpuPowerW: 180, cpuPowerW: 40, jpyPerKwh: -1 },
    ];

    for (const input of badCases) {
      const res = computePowerEfficiency(input);
      assert.equal(res.valid, false);
      assert.equal(res.tokPerWatt, 0);
      assert.equal(Number.isNaN(res.tokPerWatt), false);
      assert.equal(Number.isNaN(res.jpyPer1MTokens), false);
      assert.equal(res.jpyPer1MTokens, Infinity);
      assert.equal(res.jpyPer20TurnTask, Infinity);
    }
  });
});

describe('Proactive Gear Shift Before T_mem > 84°C', () => {
  it('shifts WMMA tile 128x64 -> 64x64, trims K, and throttles CPU workers 6 -> 4 before 84°C', () => {
    const shifter = createThermalRooflineShifter({
      baseSpecK: 6,
      highCpuWorkers: 6,
      guardedCpuWorkers: 4,
      cooldownHoldTicks: 3,
    });

    // Cool start -> TURBO_PEAK
    const d0 = shifter.update({
      tMemC: 66,
      tJunctionC: 76,
      gpuPowerW: 195,
      cpuPowerW: 55,
      tokPerSec: 68,
    });
    assert.equal(d0.gear, GEARS.TURBO_PEAK);
    assert.equal(d0.prefillTile, '128x64');
    assert.equal(d0.maxSpecK, 6);
    assert.equal(d0.cpuWorkers, 6);
    assert.equal(d0.powerCapRatio, 1.0);
    assert.equal(d0.thermalSafe, true);
    assert.equal(d0.processAlive, true);

    // Warming into roofline zone -> OPTIMAL_EFFICIENCY
    const d1 = shifter.update({
      tMemC: 75,
      tJunctionC: 84,
      gpuPowerW: 205,
      cpuPowerW: 52,
      tokPerSec: 66,
    });
    assert.equal(d1.gear, GEARS.OPTIMAL_EFFICIENCY);
    assert.equal(d1.prefillTile, '128x64');
    assert.equal(d1.maxSpecK, 5);
    assert.equal(d1.cpuWorkers, 6);
    assert.ok(d1.powerCapRatio < 1.0);
    assert.equal(d1.thermalSafe, true);

    // Approaching cap (80.5°C < 84°C) -> proactive THERMAL_GUARD
    const d2 = shifter.update({
      tMemC: 80.5,
      tJunctionC: 91,
      gpuPowerW: 186,
      cpuPowerW: 48,
      tokPerSec: 61,
    });
    assert.equal(d2.gear, GEARS.THERMAL_GUARD);
    assert.equal(d2.prefillTile, '64x64');
    assert.equal(d2.maxSpecK, 4);
    assert.equal(d2.cpuWorkers, 4);
    assert.ok(d2.powerCapRatio < d1.powerCapRatio);
    assert.equal(d2.thermalSafe, true);
    assert.equal(d2.processAlive, true);
  });

  it('triggers predictive THERMAL_GUARD on rapid temperature ramp before hitting 80°C', () => {
    const shifter = createThermalRooflineShifter({ slopeLookaheadTicks: 1.5 });

    shifter.update({
      tMemC: 75,
      tJunctionC: 84,
      gpuPowerW: 200,
      cpuPowerW: 50,
      tokPerSec: 64,
    });

    // +4°C jump in one tick: predicted T_mem = 79 + 4 * 1.5 = 85°C >= 83°C
    const d = shifter.update({
      tMemC: 79,
      tJunctionC: 89,
      gpuPowerW: 205,
      cpuPowerW: 50,
      tokPerSec: 64,
    });
    assert.equal(d.gear, GEARS.THERMAL_GUARD);
    assert.equal(d.prefillTile, '64x64');
    assert.equal(d.cpuWorkers, 4);
    assert.equal(d.thermalSafe, true);
  });
});

describe('Hysteresis & Smooth Cooldown Recovery', () => {
  it('prevents gear oscillation when T_mem fluctuates in the 77°C–83°C band', () => {
    const shifter = createThermalRooflineShifter({ cooldownHoldTicks: 3 });

    // Enter THERMAL_GUARD at 81°C
    const enter = shifter.update({
      tMemC: 81,
      tJunctionC: 91,
      gpuPowerW: 185,
      cpuPowerW: 45,
      tokPerSec: 60,
    });
    assert.equal(enter.gear, GEARS.THERMAL_GUARD);

    // Oscillate around 77°C–83°C (below 84°C cap, above 76°C exit threshold)
    const oscillatingTemps = [82.5, 79.5, 83.0, 80.2, 77.5, 81.8, 78.0, 82.9];
    for (const tMemC of oscillatingTemps) {
      const d = shifter.update({
        tMemC,
        tJunctionC: 88,
        gpuPowerW: 165,
        cpuPowerW: 42,
        tokPerSec: 59,
      });
      assert.equal(
        d.gear,
        GEARS.THERMAL_GUARD,
        `Expected stable THERMAL_GUARD at T_mem=${tMemC}°C, got ${d.gear}`,
      );
      assert.equal(d.prefillTile, '64x64');
      assert.equal(d.cpuWorkers, 4);
      assert.equal(d.thermalSafe, true);
    }
  });

  it('recovers smoothly 1 gear at a time only after cooldownHoldTicks consecutive cool samples', () => {
    const shifter = createThermalRooflineShifter({ cooldownHoldTicks: 3 });

    // Force COOL_RECOVERY via Junction >= 100°C
    const rec = shifter.update({
      tMemC: 84.5,
      tJunctionC: 101,
      gpuPowerW: 210,
      cpuPowerW: 55,
      tokPerSec: 50,
    });
    assert.equal(rec.gear, GEARS.COOL_RECOVERY);
    assert.equal(rec.thermalSafe, false);

    // Feed very cool telemetry (64°C / 72°C / 140W): must step up 1 gear per 3 ticks
    const coolSample = {
      tMemC: 64,
      tJunctionC: 72,
      gpuPowerW: 140,
      cpuPowerW: 35,
      tokPerSec: 55,
    };

    // Ticks 1 & 2: still COOL_RECOVERY
    assert.equal(shifter.update(coolSample).gear, GEARS.COOL_RECOVERY);
    assert.equal(shifter.update(coolSample).gear, GEARS.COOL_RECOVERY);
    // Tick 3: step up to THERMAL_GUARD (never jumps straight to TURBO_PEAK)
    assert.equal(shifter.update(coolSample).gear, GEARS.THERMAL_GUARD);

    // Ticks 4 & 5: still THERMAL_GUARD
    assert.equal(shifter.update(coolSample).gear, GEARS.THERMAL_GUARD);
    assert.equal(shifter.update(coolSample).gear, GEARS.THERMAL_GUARD);
    // Tick 6: step up to OPTIMAL_EFFICIENCY
    assert.equal(shifter.update(coolSample).gear, GEARS.OPTIMAL_EFFICIENCY);

    // Ticks 7 & 8: still OPTIMAL_EFFICIENCY
    assert.equal(shifter.update(coolSample).gear, GEARS.OPTIMAL_EFFICIENCY);
    assert.equal(shifter.update(coolSample).gear, GEARS.OPTIMAL_EFFICIENCY);
    // Tick 9: step up to TURBO_PEAK
    const finalDecision = shifter.update(coolSample);
    assert.equal(finalDecision.gear, GEARS.TURBO_PEAK);
    assert.equal(finalDecision.prefillTile, '128x64');
    assert.equal(finalDecision.cpuWorkers, 6);
    assert.equal(finalDecision.maxSpecK, 6);
  });
});

describe('Closed-Loop Pareto Efficiency vs Unthrottled Thermal-Sawtooth Baseline', () => {
  it('prevents T_mem > 84°C breaches and improves tok/s/W and JPY/task over sawtooth baseline', () => {
    const TOTAL_TICKS = 120;
    const AMBIENT_C = 32;

    /**
     * Simplified RDNA 3 thermal-power plant model for RX 7800 XT + Ryzen 7 9700X:
     * - Unthrottled baseline runs at 212W PPT + 58W CPU until GDDR6 hits >84°C,
     *   triggering abrupt AMD driver thermal throttling (severe clock/throughput collapse
     *   until cooled back below 79°C -> classic thermal sawtooth).
     * - TPRS proactively lowers powerCapRatio, shifts WMMA tile 128x64 -> 64x64,
     *   trims K, and reduces CPU workers 6 -> 4 before 84°C, staying on the high-efficiency
     *   roofline knee with 0 thermal breaches.
     */
    function simulateUnthrottledSawtooth() {
      let tMemC = 72;
      let tJunctionC = 82;
      let driverThrottled = false;
      let breaches = 0;
      let totalTokens = 0;
      let totalEnergyJ = 0;

      for (let i = 0; i < TOTAL_TICKS; i++) {
        if (tMemC > T_MEM_CAP_C || tJunctionC >= T_JUNCTION_WARN_C) {
          driverThrottled = true;
          breaches += 1;
        } else if (driverThrottled && tMemC <= 79.0) {
          driverThrottled = false;
        }

        // Driver sawtooth throttle slashes throughput by ~55% while board+CPU still draw significant power
        const gpuPowerW = driverThrottled ? 148 : 212;
        const cpuPowerW = driverThrottled ? 50 : 58;
        const tokPerSec = driverThrottled ? 28 : 66;

        // Thermal integration (1s per tick)
        const memHeatIn = (gpuPowerW / 212) * 5.65 + (cpuPowerW / 58) * 0.55;
        const memCoolOut = (tMemC - AMBIENT_C) * 0.112;
        tMemC += memHeatIn - memCoolOut;

        const juncHeatIn = (gpuPowerW / 212) * 7.2;
        const juncCoolOut = (tJunctionC - AMBIENT_C) * 0.115;
        tJunctionC += juncHeatIn - juncCoolOut;

        totalTokens += tokPerSec;
        totalEnergyJ += gpuPowerW + cpuPowerW;
      }

      const avgTokPerSec = totalTokens / TOTAL_TICKS;
      const avgPowerW = totalEnergyJ / TOTAL_TICKS;
      const eff = computePowerEfficiency({
        tokPerSec: avgTokPerSec,
        gpuPowerW: avgPowerW,
        cpuPowerW: 0,
        jpyPerKwh: JPY_PER_KWH,
      });

      return { breaches, avgTokPerSec, avgPowerW, eff };
    }

    function simulateTprs() {
      const shifter = createThermalRooflineShifter({ cooldownHoldTicks: 3 });
      let tMemC = 72;
      let tJunctionC = 82;
      let breaches = 0;
      let totalTokens = 0;
      let totalEnergyJ = 0;

      // RDNA 3 roofline performance & power curve by gear
      const gearPhysics = {
        [GEARS.TURBO_PEAK]: { gpuPowerW: 212, cpuPowerW: 58, tokPerSec: 66 },
        [GEARS.OPTIMAL_EFFICIENCY]: { gpuPowerW: 186, cpuPowerW: 52, tokPerSec: 63.5 },
        [GEARS.THERMAL_GUARD]: { gpuPowerW: 165, cpuPowerW: 40, tokPerSec: 58.5 },
        [GEARS.COOL_RECOVERY]: { gpuPowerW: 138, cpuPowerW: 36, tokPerSec: 49.0 },
      };

      let gear = GEARS.TURBO_PEAK;

      for (let i = 0; i < TOTAL_TICKS; i++) {
        const p = gearPhysics[gear];
        const decision = shifter.update({
          tMemC,
          tJunctionC,
          gpuPowerW: p.gpuPowerW,
          cpuPowerW: p.cpuPowerW,
          tokPerSec: p.tokPerSec,
        });
        gear = decision.gear;

        if (tMemC > T_MEM_CAP_C || tJunctionC >= T_JUNCTION_WARN_C) {
          breaches += 1;
        }

        const nextP = gearPhysics[gear];
        // Same thermal plant equations as baseline
        const memHeatIn = (nextP.gpuPowerW / 212) * 5.65 + (nextP.cpuPowerW / 58) * 0.55;
        const memCoolOut = (tMemC - AMBIENT_C) * 0.112;
        tMemC += memHeatIn - memCoolOut;

        const juncHeatIn = (nextP.gpuPowerW / 212) * 7.2;
        const juncCoolOut = (tJunctionC - AMBIENT_C) * 0.115;
        tJunctionC += juncHeatIn - juncCoolOut;

        totalTokens += nextP.tokPerSec;
        totalEnergyJ += nextP.gpuPowerW + nextP.cpuPowerW;
      }

      const avgTokPerSec = totalTokens / TOTAL_TICKS;
      const avgPowerW = totalEnergyJ / TOTAL_TICKS;
      const eff = computePowerEfficiency({
        tokPerSec: avgTokPerSec,
        gpuPowerW: avgPowerW,
        cpuPowerW: 0,
        jpyPerKwh: JPY_PER_KWH,
      });

      return { breaches, avgTokPerSec, avgPowerW, eff };
    }

    const baseline = simulateUnthrottledSawtooth();
    const tprs = simulateTprs();

    // Baseline suffers thermal breaches; TPRS achieves 0 breaches
    assert.ok(baseline.breaches > 0, 'Baseline should breach T_mem > 84°C');
    assert.equal(tprs.breaches, 0, 'TPRS must prevent all T_mem > 84°C breaches');

    // Pareto gain: higher sustained throughput, higher tok/s/W, lower JPY/1M and JPY/20-turn task
    assert.ok(
      tprs.eff.tokPerWatt > baseline.eff.tokPerWatt,
      `Expected TPRS tok/s/W (${tprs.eff.tokPerWatt.toFixed(4)}) > baseline (${baseline.eff.tokPerWatt.toFixed(4)})`,
    );
    assert.ok(
      tprs.eff.jpyPer1MTokens < baseline.eff.jpyPer1MTokens,
      `Expected TPRS JPY/1M (${tprs.eff.jpyPer1MTokens.toFixed(2)}) < baseline (${baseline.eff.jpyPer1MTokens.toFixed(2)})`,
    );
    assert.ok(
      tprs.eff.jpyPer20TurnTask < baseline.eff.jpyPer20TurnTask,
      `Expected TPRS JPY/20-turn (${tprs.eff.jpyPer20TurnTask.toFixed(4)}) < baseline (${baseline.eff.jpyPer20TurnTask.toFixed(4)})`,
    );
    assert.ok(
      tprs.avgTokPerSec > baseline.avgTokPerSec,
      `Expected TPRS avg tok/s (${tprs.avgTokPerSec.toFixed(2)}) > baseline (${baseline.avgTokPerSec.toFixed(2)})`,
    );
  });
});

describe('Fail-Closed Telemetry Guards & Bounded History', () => {
  it('fails closed to COOL_RECOVERY on NaN, Infinity, negative, or missing telemetry', () => {
    const badSamples = [
      null,
      undefined,
      {},
      { tMemC: NaN, tJunctionC: 80, gpuPowerW: 180 },
      { tMemC: 70, tJunctionC: Infinity, gpuPowerW: 180 },
      { tMemC: 70, tJunctionC: 80, gpuPowerW: -Infinity },
      { tMemC: -5, tJunctionC: 80, gpuPowerW: 180 },
      { tMemC: 70, tJunctionC: -1, gpuPowerW: 180 },
      { tMemC: 70, tJunctionC: 80, gpuPowerW: -10 },
      { tMemC: 70, tJunctionC: 80, gpuPowerW: 180, cpuPowerW: NaN },
      { tMemC: 70, tJunctionC: 80, gpuPowerW: 180, tokPerSec: -2 },
    ];

    for (const sample of badSamples) {
      const shifter = createThermalRooflineShifter();
      const d = shifter.update(sample);
      assert.equal(d.gear, GEARS.COOL_RECOVERY);
      assert.equal(d.prefillTile, '64x64');
      assert.equal(d.cpuWorkers, 4);
      assert.equal(d.thermalSafe, false);
      assert.equal(d.telemetryValid, false);
      assert.equal(d.processAlive, true);
      assert.equal(Number.isNaN(d.efficiency.tokPerWatt), false);
    }
  });

  it('keeps history strictly bounded to maxHistory across thousands of ticks', () => {
    const maxHistory = 32;
    const shifter = createThermalRooflineShifter({ maxHistory });

    for (let i = 0; i < 2000; i++) {
      shifter.update({
        tMemC: 70 + (i % 12),
        tJunctionC: 80 + (i % 10),
        gpuPowerW: 170 + (i % 30),
        cpuPowerW: 45,
        tokPerSec: 60,
      });
    }

    const hist = shifter.getHistory();
    assert.equal(hist.length, maxHistory);
    assert.equal(hist[0].tick, 2000 - maxHistory + 1);
    assert.equal(hist[hist.length - 1].tick, 2000);

    // External mutation of returned history copy must not affect internal buffer
    hist.pop();
    assert.equal(shifter.getHistory().length, maxHistory);
  });
});
