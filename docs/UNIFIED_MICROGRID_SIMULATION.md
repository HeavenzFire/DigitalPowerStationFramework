# Unified Microgrid Simulation Engine

## Purpose

The simulator connects renewable electrical generation, essential demand, flexible compute demand, battery storage and optional grid backup in a deterministic time-series model. It is intended for scenario analysis and engineering review. It is not a controller and does not connect to inverters, batteries, building wiring or other equipment.

## Dispatch policy

For each fixed-duration interval, the simulator applies this priority:

1. Serve essential electrical demand directly from renewable generation.
2. If essential demand remains, discharge the battery subject to its reserve, efficiency and maximum discharge-power limits.
3. If a grid connection is declared available, import enough power to cover the remaining essential-load deficit. Otherwise report that deficit as unserved essential load.
4. Serve flexible compute demand only from renewable generation remaining after essential demand.
5. Charge the battery from remaining renewable generation, subject to charge-power and capacity limits.
6. Report remaining generation as curtailed power.

The policy intentionally does not discharge the battery for flexible compute. That keeps compute deferrable and protects the configured battery reserve for essential service.

## Equations

Let interval duration be \(\Delta t\) seconds and \(h=\Delta t/3600\) hours.

Direct renewable power to essential demand:

\[
P_{e,direct}=\min(P_g,P_e)
\]

Battery output is limited by the remaining essential deficit, deliverable energy above reserve, and the discharge-power rating:

\[
E_{b,deliverable}=(E_b-E_{reserve})\eta_d
\]

\[
P_{b,out}=\frac{\min((P_e-P_{e,direct})h,
E_{b,deliverable},P_{b,max}h)}{h}
\]

Stored energy is reduced by the battery-side energy required to deliver that output:

\[
E'_b=E_b-\frac{P_{b,out}h}{\eta_d}
\]

Flexible compute is served only from renewable power left after essential demand:

\[
P_{c,served}=\min(P_{renewable,left},P_{c,demand})
\]

Battery charge input is bounded by renewable surplus, the charge-power rating and remaining capacity:

\[
P_{charge}=\min\left(P_{surplus},P_{charge,max},
\frac{E_{capacity}-E'_b}{h\eta_c}\right)
\]

\[
E''_b=E'_b+P_{charge}h\eta_c
\]

These equations use electrical power and electrical energy only. Solar-thermal heat remains separately accounted for by the renewable portfolio model and is not added to the electrical bus.

## Inputs and outputs

Each interval supplies electrical generation, essential load, compute demand and grid availability. Battery configuration supplies capacity, initial energy, reserve, charge/discharge power limits and efficiencies.

Results include per-interval essential service, compute served/deferred, battery charge/discharge, battery state, grid import, unserved essential load and curtailed generation. Aggregate watt-hour totals are reported for the simulation horizon.

## Assumptions and limitations

- Inputs are interval-average power values; this is not a sub-second transient or power-electronics model.
- Battery efficiency is represented by separate constant charge and discharge efficiencies.
- Battery degradation, temperature, inverter losses, ramp rates, voltage/frequency stability, reactive power, protection coordination and network topology are not modeled.
- The model does not forecast weather. A forecast or measured time series must be supplied by the caller.
- Grid availability is an explicit scenario input, not a live grid-status signal.
- Flexible compute is fully deferrable in this first dispatch policy; job deadlines, partial execution and workload migration are future extensions.
- All values are engineering scenario inputs, not measured production unless independently tied to calibrated meter evidence.

## Verification plan

The test suite covers renewable-first dispatch, reserve-preserving battery discharge, grid fallback, capacity and charge-power limits, curtailment, compute deferral and invalid inputs. Future robustness work should add property-based tests, randomized scenario sweeps, energy-balance invariants, missing-sensor scenarios and comparison against measured site data.

## Safety boundary

The module returns `controlMode: "simulation_only"`. It has no hardware I/O and must remain disconnected from operational control paths unless a separate safety case, protection review, commissioning plan and explicit authorization are completed.
