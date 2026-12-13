# Unified Renewable Portfolio — Architecture and Evidence Plan

## Purpose

Extend the Digital Energy & Compute Platform into a modular, evidence-led renewable-energy portfolio. The software will model only technologies for which inputs and equations are explicit, preserve the distinction between electrical and useful thermal energy, and label every output by evidence class. The platform is a planning and measurement system, not an electrical controller.

## System boundary

1. **Resource inputs:** irradiance, wind speed, water flow/head, declared thermal input, ambient conditions and source-specific constraints.
2. **Conversion models:** technology-specific equations with explicit efficiencies, operating envelopes, rated limits and units.
3. **Meter evidence:** read-only observations with meter/channel identity, timestamp, calibration status, uncertainty and raw-evidence reference.
4. **Storage accounting:** battery state-of-charge and reserve as measured or explicitly assumed inputs; thermal storage tracked separately from electrical storage.
5. **Compute orchestration:** recommendation-only workload planning against available electrical energy and protected reserves.
6. **Evidence and review:** deterministic model fixtures, raw measurement retention, hash manifests, test reports and independent review.

## Technology register

| Technology | Energy carrier / output | Software status | Minimum evidence or model inputs |
|---|---|---|---|
| Photovoltaic solar | Electrical | Implemented estimate | Plane-of-array irradiance, active area, module efficiency, derate |
| Wind | Electrical | Implemented estimate | Wind speed, rotor diameter, power coefficient, air density, cut-in/out and rated limit |
| Hydroelectric / micro-hydro | Electrical | Implemented estimate in this branch | Flow, net head, water density, gravity, combined turbine-generator efficiency and rated limit |
| Solar thermal | Useful heat | Implemented estimate in this branch | Irradiance, collector area, optical and thermal efficiencies, derate |
| Thermoelectric / other DC source | Electrical | Meter-input calculation only | Paired DC voltage and current readings; no material-performance prediction |
| Geothermal | Heat and potentially electricity | Design / measurement phase | Reservoir or loop temperatures, mass flow, heat-exchanger boundary, parasitic loads, conversion technology and measured net output |
| Biomass / biogas | Thermal and potentially electrical | Design / measurement phase | Fuel or gas flow, verified lower heating value, moisture/composition, conversion efficiency, emissions controls and parasitic loads |
| Tidal / wave | Electrical | Design / measurement phase | Site-specific resource time series, device power curve, availability, survivability and marine constraints |
| Heat pumps | Useful heating/cooling | Design / measurement phase | Metered electrical input, delivered thermal output, temperatures, flow and operating mode; report COP with boundaries |
| Batteries | Electrical storage | Accounting / measurement phase | Metered charge/discharge energy, state of charge, usable capacity, power limits, efficiency, reserve and temperature |
| Thermal storage | Stored heat | Accounting / measurement phase | Medium, mass/volume, heat capacity, temperature range, losses and charge/discharge measurements |

"Design / measurement phase" means no validated predictive model or hardware integration is claimed in this release. Technologies are not assumed interchangeable: electrical watts, useful thermal watts and stored energy are reported separately.

## Implemented equations in this increment

### Hydroelectric output

`P_e = rho * g * Q * H_net * eta_total`

- `rho`: water density (kg/m³), default 1000 kg/m³.
- `g`: gravitational acceleration (m/s²), default 9.80665 m/s².
- `Q`: flow rate (m³/s).
- `H_net`: net head after hydraulic losses (m).
- `eta_total`: combined turbine and generator efficiency, 0–1.
- Optional rated output caps the estimate.

This is a steady-state engineering estimate. It does not model seasonal flow, environmental flow restrictions, penstock transients, cavitation, turbine curves, sediment, permitting or ecological impacts.

### Solar-thermal useful heat

`P_th = G * A * eta_optical * eta_thermal * derate`

- `G`: incident irradiance (W/m²).
- `A`: collector aperture area (m²).
- `eta_optical`, `eta_thermal`, `derate`: declared factors from 0–1.

This estimates useful thermal output, not electrical generation. Storage losses, operating temperature, fluid properties, pump energy and time-varying collector performance require separate measurement/modeling.

## Electrical versus thermal accounting

The API retains `totalPowerW` and `totalEnergyWh` as electrical-only totals for compatibility. It adds `totalThermalPowerW` and `totalThermalEnergyWh` for useful heat. Each source record includes an `carrier` field. Do not add the two carriers into one "generation" figure or use thermal energy as an electrical compute budget without a validated conversion process and its parasitic loads.

## Next engineering increments

1. Add interval-based resource series rather than treating one operating point as a forecast.
2. Add geothermal and biomass models only after the measurement boundary and conversion assumptions are defined.
3. Add storage ledgers that distinguish electrical and thermal charge/discharge and round-trip losses.
4. Add read-only adapters for one selected meter, with isolated interfaces and raw-export retention.
5. Add forecast uncertainty and sensitivity analysis before optimization uses predicted resource availability.
6. Add a simulation-only microgrid dispatch sandbox with explicit grid-connected/islanded states, reserve policies and fault scenarios. Keep all actuation disabled.
7. Establish a physical pilot protocol with qualified installers, calibrated meters, independent protection and independent review.

## Safety and interoperability

This software must not directly command inverters, batteries, relays, mains circuits or grid interconnection equipment. A future deployment must be designed against applicable local electrical codes, utility interconnection requirements and relevant standards, including IEEE 1547 for DER interconnection/interoperability, IEEE 1547.1 for conformance testing, IEEE 1547.3 guidance for DER cybersecurity, IEEE 2030.7 for microgrid controller functions and IEEE 2030.8 for controller testing. Confirm current editions and local requirements with qualified engineering and utility personnel before any physical project.

Cybersecurity is a system property: authenticate devices, authorize commands, segment networks, protect keys, log operator actions, monitor updates, and design safe failure modes. No remote-control surface is introduced by this increment.

## Evidence labels

- `simulated`: generated by a simulator.
- `model_estimate`: computed from declared assumptions.
- `measured_uncalibrated`: meter observation without current calibration evidence.
- `measured_calibrated`: observation from an identified meter with in-date, traceable calibration evidence, still subject to boundary and uncertainty review.

Never relabel a model estimate as a field measurement. Preserve failed trials and raw meter exports.
