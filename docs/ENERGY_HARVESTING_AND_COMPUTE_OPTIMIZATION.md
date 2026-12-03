# HeavenzFire Energy Harvesting & Compute Optimization

## Scope

This increment adds auditable engineering estimates for physical renewable-energy inputs and a recommendation-only scheduler for flexible computational workloads. It does not claim that software creates energy, and it does not actuate electrical equipment.

## Physical energy models

- **Photovoltaic:** DC power estimate is plane-of-array irradiance (W/m²) × active module area (m²) × module efficiency × system derate.
- **Wind:** aerodynamic power is ½ × air density × swept rotor area × wind speed³ × power coefficient × drivetrain efficiency. The power coefficient is capped at the Betz limit (16/27); cut-in, cut-out and rated-power limits are applied.
- **Thermoelectric / other measured DC sources:** power is calculated from paired meter readings, P = V × I. This is a measured-input calculation, not a prediction of thermoelectric material performance.
- Energy is power integrated over time: Wh = W × seconds / 3600.

The estimates are only as reliable as their input measurements and model assumptions. Use calibrated, appropriately rated meters for field production records.

## Computational energy optimization

The workload planner estimates task energy as average measured/benchmarked power × runtime. Its budget is surplus power over the planning horizon plus explicitly available battery energy, less a protected reserve. It schedules required and higher-priority work first, defers flexible work that does not fit, and flags required work that exceeds the budget.

The planner returns recommendations only. It does not start, stop, throttle, or reschedule processes on a host. A later executor must have explicit authorization, per-device limits, an audit trail, and a safe rollback path.

## API

- `POST /api/energy/harvest/estimate`: estimate PV, wind and/or measured DC-source output and energy.
- `POST /api/compute/workload-plan`: return a recommendation-only workload schedule.

## Safety and evidence boundaries

- These endpoints are calculation APIs, not grid-tie, inverter, battery-management, or protection-system controllers.
- Do not connect prototype software directly to mains, high-voltage DC, battery packs, inverters, or grid protection equipment.
- Hardware integration requires electrically rated sensors, isolation, certified equipment, installation by qualified personnel, and independent protection systems.
- Keep simulated data, engineering estimates, and calibrated field measurements separately labelled. Never present simulated telemetry as actual generation.
- No free-energy or over-unity claim is made. All measured energy must be accounted for at the system boundary.
