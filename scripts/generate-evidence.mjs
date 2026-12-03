import { mkdir, readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";

const root = process.cwd();
const evidencePath = resolve(root, "artifacts/evidence/reference-evidence.json");
const manifestPath = resolve(root, "artifacts/evidence/manifest.json");
const expectedEvidence = await readFile(resolve(root, "dist/evidence/benchmark.js"), "utf8");

if (!expectedEvidence.includes("buildReferenceEvidence")) {
  throw new Error("Compiled evidence benchmark is missing. Run npm run build first.");
}

const { canonicalEvidenceJson, canonicalManifestJson } =
  await import("../dist/evidence/benchmark.js");

await mkdir(resolve(root, "artifacts/evidence"), { recursive: true });
await writeFile(evidencePath, canonicalEvidenceJson(), "utf8");
await writeFile(manifestPath, canonicalManifestJson(), "utf8");
process.stdout.write("Generated deterministic evidence bundle.\n");
