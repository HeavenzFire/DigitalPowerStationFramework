import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { canonicalEvidenceJson, canonicalManifestJson } from "../dist/evidence/benchmark.js";

const evidencePath = resolve(process.cwd(), "artifacts/evidence/reference-evidence.json");
const manifestPath = resolve(process.cwd(), "artifacts/evidence/manifest.json");
const [actualEvidence, actualManifest] = await Promise.all([
  readFile(evidencePath, "utf8"),
  readFile(manifestPath, "utf8")
]);

if (actualEvidence !== canonicalEvidenceJson()) {
  throw new Error("Evidence output does not match the deterministic reference benchmark.");
}
if (actualManifest !== canonicalManifestJson()) {
  throw new Error("Evidence manifest or SHA-256 digest does not match the reference benchmark.");
}
process.stdout.write("Evidence bundle verified: deterministic output and SHA-256 manifest match.\n");
