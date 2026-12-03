import { createHash } from "node:crypto";
import { estimateHarvest } from "../energy/harvesting.js";
import { planWorkloads } from "../energy/workload-optimizer.js";

export const EVIDENCE_SCHEMA_VERSION = "1.0.0";
export const BENCHMARK_ID = "hf-energy-reference-001";

export function sha256(value: string): string {
  return createHash("sha256").update(value, "utf8").digest("hex");
}

/**
 * Deterministic engineering reference scenario. These are declared inputs,
 * not field measurements and not claims of real-world generation.
 */
export function buildReferenceEvidence() {
  const harvestInput = {
    durationSeconds: 3600,
    photovoltaic: [{
      irradianceWm2: 1000,
      areaM2: 10,
      moduleEfficiency: 0.2,
      systemDerate: 0.9
    }],
    wind: [{
      windSpeedMps: 8,
      rotorDiameterM: 4,
      powerCoefficient: 0.35,
      drivetrainEfficiency: 0.9,
      airDensityKgM3: 1.225,
      ratedPowerW: 5000,
      cutInSpeedMps: 3,
      cutOutSpeedMps: 25
    }],
    thermoelectric: [{ voltageV: 24, currentA: 2 }]
  } as const;

  const workloadInput = {
    surplusPowerW: 300,
    batteryAvailableWh: 400,
    batteryReserveWh: 100,
    horizonSeconds: 7200,
    workloads: [
      { id: "local-inference", estimatedPowerW: 150, runtimeSeconds: 3600, priority: 5, deferrable: false },
      { id: "batch-analysis", estimatedPowerW: 250, runtimeSeconds: 3600, priority: 3, deferrable: true },
      { id: "index-refresh", estimatedPowerW: 300, runtimeSeconds: 1800, priority: 1, deferrable: true }
    ]
  } as const;

  const harvest = estimateHarvest(harvestInput);
  const workloadPlan = planWorkloads(workloadInput);

  return {
    schemaVersion: EVIDENCE_SCHEMA_VERSION,
    benchmarkId: BENCHMARK_ID,
    evidenceClass: "deterministic_model_output_not_field_measurement",
    units: {
      power: "W",
      energy: "Wh",
      irradiance: "W/m2",
      area: "m2",
      windSpeed: "m/s",
      duration: "s"
    },
    declaredInputs: {
      harvest: harvestInput,
      workloadPlan: workloadInput
    },
    outputs: {
      harvest: {
        photovoltaicPowerW: harvest.sources.find((s) => s.source === "photovoltaic")?.powerW ?? 0,
        windPowerW: harvest.sources.find((s) => s.source === "wind")?.powerW ?? 0,
        measuredDcPowerW: harvest.sources.find((s) => s.source === "thermoelectric")?.powerW ?? 0,
        totalPowerW: harvest.totalPowerW,
        totalEnergyWh: harvest.totalEnergyWh
      },
      workloadPlan: {
        energyBudgetWh: workloadPlan.energyBudgetWh,
        scheduledEnergyWh: workloadPlan.scheduledEnergyWh,
        remainingEnergyWh: workloadPlan.remainingEnergyWh,
        decisions: workloadPlan.decisions
      }
    },
    assertions: {
      photovoltaicExpectedW: 1800,
      measuredDcExpectedW: 48,
      windPowerBelowRatedLimit: harvest.sources.find((s) => s.source === "wind")!.powerW <= 5000,
      workloadReservePreserved: workloadPlan.remainingEnergyWh >= 0,
      noHardwareActuation: true
    },
    limitations: [
      "PV and wind values are equation-based estimates from declared synthetic inputs.",
      "The 24 V × 2 A DC example is a declared meter-like input, not a physical measurement.",
      "Workload power and runtime are declared estimates, not device telemetry.",
      "The planner returns recommendations only and does not execute or throttle workloads.",
      "This benchmark does not demonstrate net energy creation or field performance."
    ]
  };
}

export function canonicalEvidenceJson(): string {
  return JSON.stringify(buildReferenceEvidence(), null, 2) + "\n";
}

export function buildEvidenceManifest() {
  const evidenceJson = canonicalEvidenceJson();
  return {
    schemaVersion: EVIDENCE_SCHEMA_VERSION,
    benchmarkId: BENCHMARK_ID,
    algorithm: "sha256",
    evidenceFile: "reference-evidence.json",
    sha256: sha256(evidenceJson),
    evidenceClass: "deterministic_model_output_not_field_measurement"
  };
}

export function canonicalManifestJson(): string {
  return JSON.stringify(buildEvidenceManifest(), null, 2) + "\n";
}
