import assert from "node:assert/strict";
import test from "node:test";
import {
  estimateHarvest,
  estimatePhotovoltaicPower,
  estimateWindPower
} from "./harvesting.js";

test("PV estimate uses irradiance, area, efficiency and derate", () => {
  assert.equal(estimatePhotovoltaicPower({
    irradianceWm2: 1000, areaM2: 2, moduleEfficiency: 0.2, systemDerate: 0.9
  }), 360);
});

test("wind estimate respects cut-in, cut-out and rated power", () => {
  const turbine = {
    rotorDiameterM: 10, powerCoefficient: 0.4, ratedPowerW: 5000
  };
  assert.equal(estimateWindPower({ ...turbine, windSpeedMps: 2 }), 0);
  assert.equal(estimateWindPower({ ...turbine, windSpeedMps: 30 }), 0);
  assert.equal(estimateWindPower({ ...turbine, windSpeedMps: 12 }), 5000);
});

test("harvest estimate converts watts over time to watt-hours", () => {
  const result = estimateHarvest({
    durationSeconds: 1800,
    photovoltaic: [{ irradianceWm2: 1000, areaM2: 1, moduleEfficiency: 0.2 }]
  });
  assert.equal(result.totalPowerW, 200);
  assert.equal(result.totalEnergyWh, 100);
});

test("invalid efficiencies and power coefficients are rejected", () => {
  assert.throws(() => estimatePhotovoltaicPower({
    irradianceWm2: 1000, areaM2: 1, moduleEfficiency: 1.1
  }));
  assert.throws(() => estimateWindPower({
    windSpeedMps: 10, rotorDiameterM: 5, powerCoefficient: 0.7
  }));
});
