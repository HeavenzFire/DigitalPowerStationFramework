import { createHash } from "node:crypto";
import { appendMeterObservation, type MeterObservationInput } from "./measurement-ledger.js";

const REQUIRED = [
  "observationId", "observedAt", "meterId", "channel", "source", "metric",
  "value", "uncertaintyPct", "calibrationStatus"
] as const;

function parseCsvRows(input: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < input.length; i += 1) {
    const ch = input[i];
    if (quoted) {
      if (ch === '"' && input[i + 1] === '"') { field += '"'; i += 1; }
      else if (ch === '"') quoted = false;
      else field += ch;
    } else if (ch === '"' && field.length === 0) quoted = true;
    else if (ch === ",") { row.push(field); field = ""; }
    else if (ch === "\n") { row.push(field.replace(/\r$/, "")); rows.push(row); row = []; field = ""; }
    else field += ch;
  }
  if (quoted) throw new Error("CSV contains an unterminated quoted field");
  if (field.length > 0 || row.length > 0) { row.push(field.replace(/\r$/, "")); rows.push(row); }
  return rows.filter((r) => !(r.length === 1 && r[0] === ""));
}

/** Import a vendor-exported CSV without fabricating readings. Raw bytes are SHA-256 fingerprinted. */
export async function importMeterCsv(
  csvText: string,
  ledgerPath: string
): Promise<{ imported: number; sourceSha256: string; ledgerPath: string }> {
  const rows = parseCsvRows(csvText);
  if (rows.length < 2) throw new Error("CSV must contain a header and at least one data row");
  const headers = rows[0].map((h) => h.trim());
  if (new Set(headers).size !== headers.length) throw new Error("CSV contains duplicate column names");
  for (const key of REQUIRED) if (!headers.includes(key)) throw new Error(`CSV missing required column: ${key}`);
  const index = new Map(headers.map((h, i) => [h, i]));
  const digest = createHash("sha256").update(csvText, "utf8").digest("hex");
  let imported = 0;
  for (let rowIndex = 1; rowIndex < rows.length; rowIndex += 1) {
    const row = rows[rowIndex];
    if (row.length !== headers.length) throw new Error(`CSV row ${rowIndex + 1} has ${row.length} fields; expected ${headers.length}`);
    const get = (key: string) => row[index.get(key)!].trim();
    const observation: MeterObservationInput = {
      observationId: get("observationId"),
      observedAt: get("observedAt"),
      meterId: get("meterId"),
      channel: get("channel"),
      source: get("source") as MeterObservationInput["source"],
      metric: get("metric") as MeterObservationInput["metric"],
      value: Number(get("value")),
      uncertaintyPct: Number(get("uncertaintyPct")),
      calibrationStatus: get("calibrationStatus") as MeterObservationInput["calibrationStatus"],
      ...(index.has("calibrationDueAt") && get("calibrationDueAt") ? { calibrationDueAt: get("calibrationDueAt") } : {}),
      rawEvidenceRef: `sha256:${digest}:csv-row:${rowIndex + 1}`
    };
    await appendMeterObservation(ledgerPath, observation);
    imported += 1;
  }
  return { imported, sourceSha256: digest, ledgerPath };
}
