import { createHash } from "node:crypto";
import { appendFile, mkdir, readFile } from "node:fs/promises";
import { dirname } from "node:path";

export type MeterMetric = "active_power_w" | "energy_wh";
export type CalibrationStatus = "in_date" | "expired" | "unknown";

export type MeterObservationInput = {
  observationId: string;
  observedAt: string;
  meterId: string;
  channel: string;
  source: "photovoltaic" | "wind" | "battery" | "compute" | "grid" | "other";
  metric: MeterMetric;
  value: number;
  uncertaintyPct: number;
  calibrationStatus: CalibrationStatus;
  calibrationDueAt?: string;
  rawEvidenceRef?: string;
};

export type MeterLedgerEntry = {
  sequence: number;
  previousHash: string;
  observation: MeterObservationInput;
  recordHash: string;
};

const GENESIS_HASH = "0".repeat(64);

function validateObservation(item: MeterObservationInput): void {
  if (!item.observationId.trim() || !item.meterId.trim() || !item.channel.trim()) {
    throw new Error("observationId, meterId and channel must be non-empty");
  }
  const observed = Date.parse(item.observedAt);
  if (!Number.isFinite(observed) || new Date(observed).toISOString() !== item.observedAt) {
    throw new Error("observedAt must be a valid ISO-8601 UTC timestamp");
  }
  if (!Number.isFinite(item.value) || item.value < 0) {
    throw new Error("value must be finite and non-negative");
  }
  if (!Number.isFinite(item.uncertaintyPct) || item.uncertaintyPct < 0 || item.uncertaintyPct > 100) {
    throw new Error("uncertaintyPct must be between 0 and 100");
  }
  if (item.calibrationStatus === "in_date" && !item.calibrationDueAt) {
    throw new Error("in-date calibration requires calibrationDueAt");
  }
  if (item.calibrationDueAt) {
    const due = Date.parse(item.calibrationDueAt);
    if (!Number.isFinite(due) || new Date(due).toISOString() !== item.calibrationDueAt) {
      throw new Error("calibrationDueAt must be a valid ISO-8601 UTC timestamp");
    }
  }
  if (item.rawEvidenceRef !== undefined && item.rawEvidenceRef.trim() === "") {
    throw new Error("rawEvidenceRef must be non-empty when provided");
  }
}

function hashEntry(sequence: number, previousHash: string, observation: MeterObservationInput): string {
  const payload = JSON.stringify({ sequence, previousHash, observation });
  return createHash("sha256").update(payload, "utf8").digest("hex");
}

/**
 * Append one observation to a JSONL hash chain. Use a single writer per file;
 * coordinate external processes before sharing a ledger path.
 */
export async function appendMeterObservation(
  filePath: string,
  observation: MeterObservationInput
): Promise<MeterLedgerEntry> {
  validateObservation(observation);
  await mkdir(dirname(filePath), { recursive: true });

  let sequence = 1;
  let previousHash = GENESIS_HASH;
  try {
    const existing = await readFile(filePath, "utf8");
    const lines = existing.split("\n").filter(Boolean);
    if (lines.length > 0) {
      const last = JSON.parse(lines[lines.length - 1]) as MeterLedgerEntry;
      sequence = last.sequence + 1;
      previousHash = last.recordHash;
    }
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
  }

  const entry: MeterLedgerEntry = {
    sequence,
    previousHash,
    observation,
    recordHash: hashEntry(sequence, previousHash, observation)
  };
  await appendFile(filePath, JSON.stringify(entry) + "\n", { encoding: "utf8", flag: "a" });
  return entry;
}

export async function verifyMeterLedger(filePath: string): Promise<{
  valid: boolean;
  entries: number;
  failureIndex?: number;
  reason?: string;
}> {
  let content: string;
  try {
    content = await readFile(filePath, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") {
      return { valid: true, entries: 0 };
    }
    throw error;
  }

  const lines = content.split("\n").filter(Boolean);
  let previousHash = GENESIS_HASH;
  for (let index = 0; index < lines.length; index += 1) {
    let entry: MeterLedgerEntry;
    try {
      entry = JSON.parse(lines[index]) as MeterLedgerEntry;
    } catch {
      return { valid: false, entries: index, failureIndex: index + 1, reason: "invalid JSON record" };
    }
    if (entry.sequence !== index + 1 || entry.previousHash !== previousHash) {
      return { valid: false, entries: index, failureIndex: index + 1, reason: "sequence or previous-hash mismatch" };
    }
    try {
      validateObservation(entry.observation);
    } catch (error) {
      return { valid: false, entries: index, failureIndex: index + 1, reason: String(error) };
    }
    const expected = hashEntry(entry.sequence, entry.previousHash, entry.observation);
    if (entry.recordHash !== expected) {
      return { valid: false, entries: index, failureIndex: index + 1, reason: "record hash mismatch" };
    }
    previousHash = entry.recordHash;
  }
  return { valid: true, entries: lines.length };
}
