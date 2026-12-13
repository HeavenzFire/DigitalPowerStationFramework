# HeavenzFire Digital Energy & Compute Platform — Pitch Brief

## The problem

Facilities increasingly operate two systems that are planned separately: distributed energy assets (solar, wind, batteries and grid meters) and flexible electrical loads such as AI inference, batch analytics, rendering and data processing. Operators need trustworthy visibility into what energy is available, what computation costs, and which workloads can be shifted without violating operational priorities or storage reserves.

## The product

HeavenzFire is building a measurement-led software platform that connects energy accounting with computational workload planning.

It has four core functions:

1. **Energy estimation:** transparent photovoltaic, wind and hydroelectric equations; solar-thermal useful-heat estimates; and measured DC input calculations.
2. **Measurement provenance:** meter observations carry source, timestamp, channel, uncertainty, calibration state and a tamper-evident SHA-256 record chain.
3. **Compute energy budgeting:** workloads are costed in Wh and planned against available renewable surplus and battery energy while protecting a reserve.
4. **Reproducible evidence:** deterministic benchmark inputs and outputs are packaged with a SHA-256 manifest and run automatically in CI.

## Initial customer hypothesis

The first target is an operator with both on-site or contracted renewable energy and flexible compute demand: edge-compute facilities, research labs, industrial sites, microgrids or small data-center operators.

The initial value proposition to test is better operational visibility and more deliberate scheduling of flexible compute against measured energy availability. Any cost, carbon or energy savings must be established by a controlled pilot; none are claimed from the current model benchmark.

## What exists today

- TypeScript calculation modules for PV, wind, hydroelectric output, solar-thermal useful heat and measured DC input. Electrical and thermal totals remain separate.
- Workload energy-budget planner with reserve preservation.
- Append-only JSONL meter-observation ledger with hash-chain verification.
- Fastify API endpoints for energy estimation and workload planning.
- Deterministic reference benchmark, automated tests and SHA-256 evidence manifest.
- GitHub Actions CI that installs from the lockfile, builds, tests, generates the evidence bundle, verifies it and archives the bundle.

## Reproducible demonstration

Clone the repository and run:

```bash
npm ci
npm test
npm run evidence:generate
npm run evidence:verify
```

The reference case includes a declared PV calculation of 1,800 W, a declared 24 V × 2 A DC input of 48 W, and a workload plan with a 900 Wh budget, 550 Wh scheduled and 350 Wh remaining. These are deterministic model outputs from declared inputs—not field production or measured savings.

CI evidence:
- Pull request: https://github.com/HeavenzFire/DigitalPowerStationFramework/pull/8
- Passing validation run: https://github.com/HeavenzFire/DigitalPowerStationFramework/actions/runs/47168912923
- Evidence artifact: `heavenzfire-energy-evidence` (downloadable from the run's Artifacts section).

## What the pilot must prove

1. A supported, isolated meter adapter records real PV, battery, grid and compute readings.
2. Meter identity, calibration, sampling interval, uncertainty and measurement boundaries are documented.
3. Baseline and optimized compute runs use the same hardware, workload, runtime conditions and output-quality target.
4. Measured Wh, runtime, throughput and quality are compared across repeated trials.
5. The optimizer's recommendations are replayable and do not violate the battery reserve or workload constraints.
6. An independent reviewer can reproduce the data processing and results from the raw exports and pinned commit.

## Roadmap

**Pilot 1 — Measurement:** add read-only adapters for a selected, safe, supported meter; retain raw exports and ledger hashes.

**Pilot 2 — Compute profiling:** measure device-level energy for repeatable local workloads and establish a baseline.

**Pilot 3 — Optimization evaluation:** compare recommendation schedules with a baseline under identical constraints; report measured net energy and task-quality outcomes.

**Pilot 4 — Controlled execution:** only after measurement and authorization controls are proven, add an opt-in workload executor with resource limits, audit logs, cancellation and rollback.

## Claims discipline

The current release is a validated software prototype, not a certified energy-management product. It does not create energy, operate electrical equipment, prove field savings, or autonomously control workloads. The deterministic CI benchmark verifies implementation behavior for a defined reference scenario. Hardware accuracy, operational reliability, savings, carbon impact and commercial demand remain pilot questions.

## The ask

Secure a design partner with a small, instrumented site that has renewable generation or storage and flexible compute loads. The pilot should provide safe read-only meter access, a repeatable workload, and an agreed measurement protocol. The success criterion is independently reproducible evidence—not a predetermined savings percentage.
