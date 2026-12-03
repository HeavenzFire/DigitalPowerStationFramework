import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { importMeterCsv } from "./meter-csv-import.js";
import { verifyMeterLedger } from "./measurement-ledger.js";

const header = "observationId,observedAt,meterId,channel,source,metric,value,uncertaintyPct,calibrationStatus,calibrationDueAt\n";
test("imports actual CSV rows with source fingerprint and verifies ledger", async () => {
  const dir = await mkdtemp(join(tmpdir(), "hf-meter-csv-"));
  try {
    const ledger = join(dir, "meter.jsonl");
    const csv = header + "m-001,2026-12-03T12:00:00.000Z,bench-meter,dc-input,compute,active_power_w,42.5,1.2,in_date,2027-01-01T00:00:00.000Z\n";
    const result = await importMeterCsv(csv, ledger);
    assert.equal(result.imported, 1);
    const verification = await verifyMeterLedger(ledger);
    assert.deepEqual(verification, { valid: true, entries: 1 });
    const stored = await readFile(ledger, "utf8");
    assert.match(stored, new RegExp(result.sourceSha256));
  } finally { await rm(dir, { recursive: true, force: true }); }
});
test("rejects malformed rows and missing required columns", async () => {
  const dir = await mkdtemp(join(tmpdir(), "hf-meter-csv-"));
  try {
    await assert.rejects(() => importMeterCsv("observationId,value\nx,1\n", join(dir, "x.jsonl")), /missing required column/);
    await assert.rejects(() => importMeterCsv(header + "only,two\n", join(dir, "x.jsonl")), /fields/);
  } finally { await rm(dir, { recursive: true, force: true }); }
});
test("supports quoted commas in CSV fields", async () => {
  const dir = await mkdtemp(join(tmpdir(), "hf-meter-csv-"));
  try {
    const csv = header + 'm-002,2026-12-03T12:00:00.000Z,"meter, serial 2",dc-input,compute,active_power_w,42.5,1.2,unknown,\n';
    const ledger = join(dir, "meter.jsonl");
    await importMeterCsv(csv, ledger);
    assert.match(await readFile(ledger, "utf8"), /meter, serial 2/);
  } finally { await rm(dir, { recursive: true, force: true }); }
});
