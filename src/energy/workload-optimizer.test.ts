import assert from "node:assert/strict";
import test from "node:test";
import { planWorkloads } from "./workload-optimizer.js";

test("schedules higher priority workloads within the measured energy budget", () => {
  const plan = planWorkloads({
    surplusPowerW: 100,
    batteryAvailableWh: 50,
    batteryReserveWh: 25,
    horizonSeconds: 3600,
    workloads: [
      { id: "low", estimatedPowerW: 100, runtimeSeconds: 1800, priority: 1, deferrable: true },
      { id: "high", estimatedPowerW: 100, runtimeSeconds: 1800, priority: 5, deferrable: true }
    ]
  });
  assert.equal(plan.energyBudgetWh, 125);
  assert.equal(plan.scheduledEnergyWh, 100);
  assert.equal(plan.decisions.find((item) => item.id === "high")?.decision, "schedule");
  assert.equal(plan.decisions.find((item) => item.id === "low")?.decision, "schedule");
  assert.equal(plan.remainingEnergyWh, 25);
});

test("does not violate battery reserve and blocks required work that cannot fit", () => {
  const plan = planWorkloads({
    surplusPowerW: 0,
    batteryAvailableWh: 20,
    batteryReserveWh: 20,
    horizonSeconds: 3600,
    workloads: [
      { id: "required", estimatedPowerW: 100, runtimeSeconds: 3600, priority: 5, deferrable: false }
    ]
  });
  assert.equal(plan.energyBudgetWh, 0);
  assert.equal(plan.decisions[0].decision, "blocked_by_energy_budget");
});

test("rejects duplicate workload identifiers and invalid reserves", () => {
  assert.throws(() => planWorkloads({
    surplusPowerW: 0, batteryAvailableWh: 1, batteryReserveWh: 2, horizonSeconds: 1, workloads: []
  }));
  assert.throws(() => planWorkloads({
    surplusPowerW: 0, batteryAvailableWh: 1, batteryReserveWh: 0, horizonSeconds: 1,
    workloads: [
      { id: "same", estimatedPowerW: 1, runtimeSeconds: 1, priority: 1, deferrable: true },
      { id: "same", estimatedPowerW: 1, runtimeSeconds: 1, priority: 1, deferrable: true }
    ]
  }));
});
