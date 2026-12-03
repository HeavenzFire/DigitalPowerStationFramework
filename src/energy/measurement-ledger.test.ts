import assert from "node:assert/strict";
import test from "node:test";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { appendMeterObservation, verifyMeterLedger } from "./measurement-ledger.js";

const sample = {
  observationId: "meter-reading-001",
  observedAt: "2026-12-03T18:00:00.000Z",
  meterId: "demo-meter-a",
  channel: "pv-inverter-output",
  source: "photovoltaic" as const,
  metric: "active_power_w" as const,
  value: 142.7,
  uncertaintyPct: 1.5,
  calibrationStatus: "in_date" as const,
  calibrationDueAt: "2027-06-01T00:00:00.000Z",
  rawEvidenceRef: "pilot-day-001.csv#row-17"
};

test("appends observations with a verifiable SHA-256 hash chain", async () => {
  const dir = await mkdtemp(join(tmpdir(), "hf-ledger-"));
  const path = join(dir, "meter.jsonl");
  try {
    const first = await appendMeterObservation(path, sample);
    const second = await appendMeterObservation(path, { ...sample, observationId: "meter-reading-002", value: 141.9 });
    assert.equal(first.sequence, 1);
    assert.equal(second.sequence, 2);
    assert.equal(second.previousHash, first.recordHash);
    assert.deepEqual(await verifyMeterLedger(path), { valid: true, entries: 2 });
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("detects modification of a previously recorded observation", async () => {
  const dir = await mkdtemp(join(tmpdir(), "hf-ledger-tamper-"));
  const path = join(dir, "meter.jsonl");
  try {
    await appendMeterObservation(path, sample);
    const raw = await readFile(path, "utf8");
    const changed = raw.replace('"value":142.7', '"value":999.9');
    await writeFile(path, changed, "utf8");
    const result = await verifyMeterLedger(path);
    assert.equal(result.valid, false);
    assert.equal(result.failureIndex, 1);
    assert.equal(result.reason, "record hash mismatch");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("rejects invalid and untraceable measurement metadata", async () => {
  const dir = await mkdtemp(join(tmpdir(), "hf-ledger-invalid-"));
  const path = join(dir, "meter.jsonl");
  try {
    await assert.rejects(() => appendMeterObservation(path, { ...sample, value: -1 }));
    await assert.rejects(() => appendMeterObservation(path, {
      ...sample, calibrationStatus: "in_date", calibrationDueAt: undefined
    }));
    assert.deepEqual(await verifyMeterLedger(path), { valid: true, entries: 0 });
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
