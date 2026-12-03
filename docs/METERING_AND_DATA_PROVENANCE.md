# Metering and Measurement Provenance

## Purpose

The append-only JSONL measurement ledger records observations from actual meters. It stores provenance and calibration state and links records with SHA-256 hashes so accidental or unauthorized edits can be detected.

## Observation fields

- Unique observation ID and UTC timestamp.
- Meter identifier and channel.
- Physical source: PV, wind, battery, compute, grid or other.
- Metric and unit: active power in W or interval energy in Wh.
- Reading value and stated uncertainty percentage.
- Calibration status and, when in date, calibration due timestamp.
- Optional pointer to the original meter export or evidence row.

## Integrity model

Each line includes a monotonically increasing sequence, previous record hash, observation payload and SHA-256 record hash. The verifier detects modified records, broken ordering and broken links.

This is tamper-evident, not tamper-proof. Anyone able to rewrite the entire ledger and its storage can recompute the chain. For stronger assurance, periodically sign or externally anchor the final hash, restrict write permissions, and retain independent raw meter exports.

## Operational constraints

- Use one writer per ledger file; this implementation does not provide cross-process locking.
- Preserve original meter exports; ledger entries are not a substitute for raw data.
- Calibration status is supplied by the operator and is not independently certified by this software.
- The ledger validates syntax, provenance fields and hash integrity; it does not certify meter accuracy.
- Keep simulated and model-derived values out of the measured-meter ledger. Store them as separate evidence classes.
- Use appropriate isolated and electrically rated meters. Do not connect prototype software to hazardous electrical systems.
