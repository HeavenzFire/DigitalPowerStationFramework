# Validation and Pitch Evidence Protocol

## Product claim boundary

Current implementation supports equation-based PV, wind and hydroelectric electrical estimates; solar-thermal useful-heat estimates; measured DC input calculations; separate electrical/thermal energy totals; recommendation-only workload planning; deterministic test scenarios; CI execution; and a local append-only meter-observation ledger with SHA-256 chain verification. Live sensor acquisition and host workload execution are not implemented.

## Renewable portfolio model validation\n\nThe portfolio includes deterministic unit tests for the hydroelectric equation and rated-power cap, solar-thermal efficiency factors, and separation of electrical and thermal carriers. These are software-model checks using declared inputs, not field measurements.\n\n## Reproducible software validation

Run:

```bash
npm ci
npm test
npm run evidence:generate
npm run evidence:verify
```

Expected reference assertions:

- PV: 1,800 W from 1,000 W/m² × 10 m² × 20% × 90% derate.
- Declared DC input: 48 W from 24 V × 2 A.
- Workload energy budget: 900 Wh from 300 W surplus over two hours plus 400 Wh battery energy less a 100 Wh protected reserve.
- Scheduled workload energy: 550 Wh.
- Remaining energy budget: 350 Wh.
- Wind estimate remains below the declared 5,000 W rated-power cap.

The wind equation result is computed by the implementation; no wind-tunnel or turbine field result is implied.

## Meter ledger verification\n\nThe ledger library appends observations with meter/channel identity, UTC timestamp, uncertainty, calibration status and optional raw-evidence pointer. Automated tests verify valid append/read integrity and detect edited records. The ledger is tamper-evident rather than tamper-proof and requires a single writer per file. Calibration declarations are supplied by the operator, not certified by this software.\n\n## Evidence bundle

- `artifacts/evidence/reference-evidence.json`: deterministic inputs, outputs, assertions and limitations.
- `artifacts/evidence/manifest.json`: schema version, benchmark ID, evidence classification and SHA-256 digest.

The evidence generator intentionally omits wall-clock timestamps so identical source and runtime semantics produce byte-identical output. Record environment metadata separately in CI and pilot reports.

## Minimum evidence required for an external performance claim

### Physical energy
- Calibrated meter identity and calibration validity.
- Defined electrical measurement boundary and topology.
- Timestamped raw readings and sampling interval.
- AC active power or DC power as appropriate; do not infer AC real power from volts × amps alone.
- Energy integration method and meter accuracy/uncertainty.
- Environmental conditions relevant to PV/wind/thermal inputs.
- Independent reconciliation of input, output, storage change and losses.

### Computational efficiency
- Same hardware, software version, workload and quality target for baseline and optimized runs.
- Metered device energy (Wh), runtime, throughput and output quality.
- Repeated trials and variance reporting.
- Idle/background consumption accounting.
- Clear separation of measured energy from model-estimated energy.
- Report net savings only when the measured baseline and optimized boundaries match.

### Independent review
- Reviewer can clone the repository and reproduce the benchmark.
- Reviewer receives raw inputs, scripts, commit hash, CI run and output hashes.
- Deviations and failed runs remain in the record; do not publish only favorable trials.

## Current status

Automated reference-model checks are available in CI. Live sensor acquisition, device-level power profiling, real workload execution and independent field validation are not yet implemented. The ledger can record observations supplied by an operator or adapter, but no live hardware adapter is included.
