import assert from "node:assert/strict";
import test from "node:test";
import { simulateMicrogrid } from "./microgrid-simulator.js";

const battery = {
  capacityWh: 1000,
  initialEnergyWh: 500,
  reserveEnergyWh: 100,
  maxChargePowerW: 500,
  maxDischargePowerW: 500,
  chargeEfficiency: 0.9,
  dischargeEfficiency: 0.9
};

test("renewable generation serves essentials, compute, then charges storage", () => {
  const result = simulateMicrogrid({
    intervalSeconds: 3600,
    battery,
    intervals: [{
      generationW: 1000,
      essentialLoadW: 200,
      computeDemandW: 300,
      gridAvailable: false
    }]
  });
  const interval = result.intervals[0];
  assert.equal(interval.essentialServedW, 200);
  assert.equal(interval.computeServedW, 300);
  assert.equal(interval.batteryChargeInputW, 500);
  assert.equal(interval.curtailedPowerW, 0);
  assert.equal(result.finalBatteryEnergyWh, 950);
  assert.equal(result.totals.generatedEnergyWh, 1000);
  assert.equal(result.controlMode, "simulation_only");
});

test("battery discharge protects essential load but never consumes reserve", () => {
  const result = simulateMicrogrid({
    intervalSeconds: 3600,
    battery: { ...battery, initialEnergyWh: 950 },
    intervals: [{
      generationW: 0,
      essentialLoadW: 600,
      computeDemandW: 200,
      gridAvailable: false
    }]
  });
  const interval = result.intervals[0];
  assert.equal(interval.batteryDischargeOutputW, 500);
  assert.equal(interval.essentialServedW, 500);
  assert.equal(interval.unservedEssentialLoadW, 100);
  assert.equal(interval.computeServedW, 0);
  assert.equal(interval.computeDeferredW, 200);
  assert.ok(result.finalBatteryEnergyWh >= battery.reserveEnergyWh);
});

test("grid import covers an essential deficit when grid is available", () => {
  const result = simulateMicrogrid({
    intervalSeconds: 3600,
    battery: { ...battery, initialEnergyWh: 100 },
    intervals: [{
      generationW: 0,
      essentialLoadW: 250,
      computeDemandW: 0,
      gridAvailable: true
    }]
  });
  assert.equal(result.intervals[0].gridImportW, 150);
  assert.equal(result.intervals[0].unservedEssentialLoadW, 0);
  assert.equal(result.totals.gridImportEnergyWh, 150);
});

test("charging respects battery capacity and reports curtailment", () => {
  const result = simulateMicrogrid({
    intervalSeconds: 3600,
    battery: { ...battery, initialEnergyWh: 990 },
    intervals: [{
      generationW: 1000,
      essentialLoadW: 0,
      computeDemandW: 0,
      gridAvailable: false
    }]
  });
  assert.ok(Math.abs(result.intervals[0].batteryChargeInputW - (10 / 0.9)) < 1e-9);
  assert.ok(Math.abs(result.intervals[0].curtailedPowerW - (1000 - 10 / 0.9)) < 1e-9);
  assert.equal(result.finalBatteryEnergyWh, 1000);
});

test("invalid interval, efficiency and battery configurations are rejected", () => {
  assert.throws(() => simulateMicrogrid({
    intervalSeconds: 0, battery, intervals: [{
      generationW: 0, essentialLoadW: 0, computeDemandW: 0, gridAvailable: false
    }]
  }));
  assert.throws(() => simulateMicrogrid({
    intervalSeconds: 3600,
    battery: { ...battery, chargeEfficiency: 0 },
    intervals: [{
      generationW: 0, essentialLoadW: 0, computeDemandW: 0, gridAvailable: false
    }]
  }));
  assert.throws(() => simulateMicrogrid({
    intervalSeconds: 3600,
    battery: { ...battery, reserveEnergyWh: 600 },
    intervals: [{
      generationW: 0, essentialLoadW: 0, computeDemandW: 0, gridAvailable: false
    }]
  }));
  assert.throws(() => simulateMicrogrid({
    intervalSeconds: 3600,
    battery,
    intervals: [{
      generationW: -1, essentialLoadW: 0, computeDemandW: 0, gridAvailable: false
    }]
  }));
});
