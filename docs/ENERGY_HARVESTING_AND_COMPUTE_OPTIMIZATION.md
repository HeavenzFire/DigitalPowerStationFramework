# HeavenzFire Energy Harvesting & Compute Optimization

## Scope

This increment provides auditable engineering estimates for renewable-energy inputs and a recommendation-only scheduler for flexible computational workloads. It does not claim that software creates energy, and it does not actuate electrical equipment. See [Unified Renewable Portfolio Architecture](./UNIFIED_RENEWABLE_PORTFOLIO.md) for the technology register and staged roadmap.

## Physical energy models

- **Photovoltaic:** DC power estimate is plane-of-array irradiance (W/m²) × active module area (m²) × module efficiency × system derate.
- **Wind:** aerodynamic power is ½ × air density × swept rotor area × wind speed³ × power coefficient × drivetrain efficiency. The power coefficient is capped at the Betz limit (16/27); cut-in, cut-out and rated-power limits are applied.
- **Hydroelectric:** electrical output estimate is water density × gravity × flow rate × net head × combined turbine-generator efficiency, optionally capped at rated power.
- **Solar thermal:** useful heat estimate is irradiance × collector aperture area × optical efficiency × thermal efficiency × system derate. This is thermal output, not electricity.
- **Thermoelectric / other measured DC sources:** power is calculated from paired meter readings, P = V × I. This is a measured-input calculation, not a prediction of thermoelectric material performance.
- Energy is power integrated over a time interval: Wh = W × seconds / 3600.

Electrical and thermal outputs are reported separately. Do not use thermal energy as an electrical compute budget without a separately validated conversion process and accounting for parasitic loads. Estimates are only as reliable as their input measurements and model assumptions. Use calibrated, appropriately rated meters for field production records.

## Computational energy optimization

The workload planner estimates task energy as average measured/benchmarked power × runtime. Its budget is surplus electrical power over the planning horizon plus explicitly available battery energy, less a protected reserve. It schedules required and higher-priority work first, defers flexible work that does not fit, and flags required work that exceeds the budget.

The planner returns recommendations only. It does not start, stop, throttle, or reschedule processes on a host. A later executor must have explicit authorization, per-device limits, an audit trail, and a safe rollback path.

## API

- `POST /api/energy/harvest/estimate`: estimate PV, wind, hydroelectric and measured DC-source electrical output, plus solar-thermal useful heat.
- `POST /api/compute/workload-plan`: return a recommendation-only workload schedule.

## Safety and evidence boundaries

- These endpoints are calculation APIs, not grid-tie, inverter, battery-management, or protection-system controllers.
- Do not connect prototype software directly to mains, high-voltage DC, battery packs, inverters, or grid protection equipment.
- Hardware integration requires electrically rated sensors, isolation, certified equipment, installation by qualified personnel, and independent protection systems.
- Keep simulated data, engineering estimates, and calibrated field measurements separately labelled. Never present simulated telemetry as actual generation.
- No free-energy or over-unity claim is made. All measured energy must be accounted for at the system boundary.
