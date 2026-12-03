import assert from "node:assert/strict";
import test from "node:test";
import {
  buildEvidenceManifest,
  buildReferenceEvidence,
  canonicalEvidenceJson,
  canonicalManifestJson,
  sha256
} from "./benchmark.js";

test("reference benchmark produces deterministic evidence and digest", () => {
  const first = canonicalEvidenceJson();
  const second = canonicalEvidenceJson();
  assert.equal(first, second);
  assert.equal(buildEvidenceManifest().sha256, sha256(first));
  assert.equal(canonicalManifestJson(), canonicalManifestJson());
});

test("reference scenario matches declared PV, DC and energy-budget values", () => {
  const evidence = buildReferenceEvidence();
  assert.equal(evidence.outputs.harvest.photovoltaicPowerW, 1800);
  assert.equal(evidence.outputs.harvest.measuredDcPowerW, 48);
  assert.equal(evidence.outputs.workloadPlan.energyBudgetWh, 900);
  assert.equal(evidence.outputs.workloadPlan.scheduledEnergyWh, 550);
  assert.equal(evidence.outputs.workloadPlan.remainingEnergyWh, 350);
  assert.equal(evidence.evidenceClass, "deterministic_model_output_not_field_measurement");
});

test("reference scenario respects turbine rated power and energy reserve", () => {
  const evidence = buildReferenceEvidence();
  assert.equal(evidence.assertions.windPowerBelowRatedLimit, true);
  assert.equal(evidence.assertions.workloadReservePreserved, true);
  assert.equal(evidence.assertions.noHardwareActuation, true);
  assert.ok(evidence.outputs.harvest.windPowerW > 0);
});

test("digest changes when evidence bytes change", () => {
  assert.notEqual(sha256('{"value":1}'), sha256('{"value":2}'));
});
