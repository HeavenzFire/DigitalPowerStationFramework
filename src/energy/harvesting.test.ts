import assert from "node:assert/strict";
import test from "node:test";
import {
  estimateHarvest,
  estimateHydroelectricPower,
  estimatePhotovoltaicPower,
  estimateSolarThermalPower,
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

test("hydroelectric estimate applies density, gravity, flow, head and efficiency", () => {
  const power = estimateHydroelectricPower({
    flowRateM3s: 0.2, netHeadM: 10, turbineGeneratorEfficiency: 0.8
  });
  assert.ok(Math.abs(power - 15690.64) < 0.01);
});

test("hydroelectric estimate respects rated output", () => {
  assert.equal(estimateHydroelectricPower({
    flowRateM3s: 1, netHeadM: 100, turbineGeneratorEfficiency: 0.9, ratedPowerW: 25000
  }), 25000);
});

test("solar thermal estimate returns useful heat output", () => {
  assert.equal(estimateSolarThermalPower({
    irradianceWm2: 800, collectorAreaM2: 10,
    opticalEfficiency: 0.8, thermalEfficiency: 0.5, systemDerate: 0.9
  }), 2880);
});

test("harvest estimate keeps electrical and thermal carriers separate", () => {
  const result = estimateHarvest({
    durationSeconds: 3600,
    photovoltaic: [{ irradianceWm2: 1000, areaM2: 1, moduleEfficiency: 0.2 }],
    hydroelectric: [{ flowRateM3s: 0.1, netHeadM: 5, turbineGeneratorEfficiency: 0.8 }],
    solarThermal: [{
      irradianceWm2: 800, collectorAreaM2: 2,
      opticalEfficiency: 0.8, thermalEfficiency: 0.5
    }]
  });
  assert.ok(Math.abs(result.totalPowerW - (200 + 3922.66)) < 1e-9);
  assert.ok(Math.abs(result.totalEnergyWh - (200 + 3922.66)) < 1e-9);
  assert.equal(result.totalThermalPowerW, 640);
  assert.equal(result.totalThermalEnergyWh, 640);
  assert.deepEqual(
    result.sources.map(({ source, carrier }) => [source, carrier]),
    [
      ["photovoltaic", "electrical"],
      ["hydroelectric", "electrical"],
      ["solar_thermal", "thermal"]
    ]
  );
});

test("invalid efficiencies and power coefficients are rejected", () => {
  assert.throws(() => estimatePhotovoltaicPower({
    irradianceWm2: 1000, areaM2: 1, moduleEfficiency: 1.1
  }));
  assert.throws(() => estimateWindPower({
    windSpeedMps: 10, rotorDiameterM: 5, powerCoefficient: 0.7
  }));
  assert.throws(() => estimateHydroelectricPower({
    flowRateM3s: 1, netHeadM: 10, turbineGeneratorEfficiency: 1.1
  }));
  assert.throws(() => estimateSolarThermalPower({
    irradianceWm2: 800, collectorAreaM2: 10,
    opticalEfficiency: 0.8, thermalEfficiency: -0.1
  }));
});

test("harvest estimate converts watts over time to watt-hours", () => {
  const result = estimateHarvest({
    durationSeconds: 1800,
    photovoltaic: [{ irradianceWm2: 1000, areaM2: 1, moduleEfficiency: 0.2 }]
  });
  assert.equal(result.totalPowerW, 200);
  assert.equal(result.totalEnergyWh, 100);
  assert.equal(result.totalThermalPowerW, 0);
  assert.equal(result.totalThermalEnergyWh, 0);
});
