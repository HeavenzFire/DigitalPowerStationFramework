export type PhotovoltaicInput = {
  irradianceWm2: number;
  areaM2: number;
  moduleEfficiency: number;
  systemDerate?: number;
};

export type WindTurbineInput = {
  windSpeedMps: number;
  rotorDiameterM: number;
  powerCoefficient: number;
  drivetrainEfficiency?: number;
  airDensityKgM3?: number;
  ratedPowerW?: number;
  cutInSpeedMps?: number;
  cutOutSpeedMps?: number;
};

export type HydroelectricInput = {
  flowRateM3s: number;
  netHeadM: number;
  turbineGeneratorEfficiency: number;
  waterDensityKgM3?: number;
  gravityMps2?: number;
  ratedPowerW?: number;
};

export type SolarThermalInput = {
  irradianceWm2: number;
  collectorAreaM2: number;
  opticalEfficiency: number;
  thermalEfficiency: number;
  systemDerate?: number;
};

export type MeasuredElectricalInput = {
  voltageV: number;
  currentA: number;
};

export type HarvestEstimateInput = {
  durationSeconds: number;
  photovoltaic?: PhotovoltaicInput[];
  wind?: WindTurbineInput[];
  hydroelectric?: HydroelectricInput[];
  solarThermal?: SolarThermalInput[];
  thermoelectric?: MeasuredElectricalInput[];
};

export type EnergyCarrier = "electrical" | "thermal";

export type SourceEstimate = {
  source: "photovoltaic" | "wind" | "hydroelectric" | "solar_thermal" | "thermoelectric";
  carrier: EnergyCarrier;
  index: number;
  powerW: number;
  energyWh: number;
};

export type HarvestEstimate = {
  durationSeconds: number;
  sources: SourceEstimate[];
  /** Electrical output only; thermal watts are reported separately. */
  totalPowerW: number;
  /** Electrical energy only; thermal watt-hours are reported separately. */
  totalEnergyWh: number;
  totalThermalPowerW: number;
  totalThermalEnergyWh: number;
  note: string;
};

const BETZ_LIMIT = 16 / 27;
const DEFAULT_WATER_DENSITY_KG_M3 = 1000;
const STANDARD_GRAVITY_MPS2 = 9.80665;

function finiteNonNegative(name: string, value: number): void {
  if (!Number.isFinite(value) || value < 0) {
    throw new Error(`${name} must be a finite, non-negative number`);
  }
}

function finitePositive(name: string, value: number): void {
  if (!Number.isFinite(value) || value <= 0) {
    throw new Error(`${name} must be a finite, positive number`);
  }
}

function efficiency(name: string, value: number, max = 1): void {
  if (!Number.isFinite(value) || value < 0 || value > max) {
    throw new Error(`${name} must be between 0 and ${max}`);
  }
}

function boundedArray<T>(name: string, values: T[] | undefined): T[] {
  const items = values ?? [];
  if (!Array.isArray(items) || items.length > 1000) {
    throw new Error(`${name} must be an array containing at most 1000 entries`);
  }
  return items;
}

export function estimatePhotovoltaicPower(input: PhotovoltaicInput): number {
  finiteNonNegative("irradianceWm2", input.irradianceWm2);
  finiteNonNegative("areaM2", input.areaM2);
  efficiency("moduleEfficiency", input.moduleEfficiency);
  const derate = input.systemDerate ?? 1;
  efficiency("systemDerate", derate);
  return input.irradianceWm2 * input.areaM2 * input.moduleEfficiency * derate;
}

export function estimateWindPower(input: WindTurbineInput): number {
  finiteNonNegative("windSpeedMps", input.windSpeedMps);
  finitePositive("rotorDiameterM", input.rotorDiameterM);
  efficiency("powerCoefficient", input.powerCoefficient, BETZ_LIMIT);
  const drivetrainEfficiency = input.drivetrainEfficiency ?? 1;
  efficiency("drivetrainEfficiency", drivetrainEfficiency);
  const airDensity = input.airDensityKgM3 ?? 1.225;
  finitePositive("airDensityKgM3", airDensity);
  const cutIn = input.cutInSpeedMps ?? 3;
  const cutOut = input.cutOutSpeedMps ?? 25;
  if (!Number.isFinite(cutIn) || cutIn < 0 || !Number.isFinite(cutOut) || cutOut <= cutIn) {
    throw new Error("wind cut-out speed must be greater than a non-negative cut-in speed");
  }
  const ratedPower = input.ratedPowerW;
  if (ratedPower !== undefined) finitePositive("ratedPowerW", ratedPower);
  if (input.windSpeedMps < cutIn || input.windSpeedMps >= cutOut) return 0;

  const sweptArea = Math.PI * (input.rotorDiameterM / 2) ** 2;
  const aerodynamicPower =
    0.5 * airDensity * sweptArea * input.windSpeedMps ** 3 * input.powerCoefficient;
  const electricalPower = aerodynamicPower * drivetrainEfficiency;
  return ratedPower === undefined ? electricalPower : Math.min(electricalPower, ratedPower);
}

/** Estimates hydroelectric electrical output: P = rho * g * Q * H * eta. */
export function estimateHydroelectricPower(input: HydroelectricInput): number {
  finiteNonNegative("flowRateM3s", input.flowRateM3s);
  finiteNonNegative("netHeadM", input.netHeadM);
  efficiency("turbineGeneratorEfficiency", input.turbineGeneratorEfficiency);
  const waterDensity = input.waterDensityKgM3 ?? DEFAULT_WATER_DENSITY_KG_M3;
  const gravity = input.gravityMps2 ?? STANDARD_GRAVITY_MPS2;
  finitePositive("waterDensityKgM3", waterDensity);
  finitePositive("gravityMps2", gravity);
  if (input.ratedPowerW !== undefined) finitePositive("ratedPowerW", input.ratedPowerW);

  const powerW =
    waterDensity * gravity * input.flowRateM3s * input.netHeadM * input.turbineGeneratorEfficiency;
  return input.ratedPowerW === undefined ? powerW : Math.min(powerW, input.ratedPowerW);
}

/** Estimates useful solar-thermal heat, not electricity. */
export function estimateSolarThermalPower(input: SolarThermalInput): number {
  finiteNonNegative("irradianceWm2", input.irradianceWm2);
  finiteNonNegative("collectorAreaM2", input.collectorAreaM2);
  efficiency("opticalEfficiency", input.opticalEfficiency);
  efficiency("thermalEfficiency", input.thermalEfficiency);
  const derate = input.systemDerate ?? 1;
  efficiency("systemDerate", derate);
  return input.irradianceWm2 * input.collectorAreaM2 *
    input.opticalEfficiency * input.thermalEfficiency * derate;
}

export function estimateMeasuredElectricalPower(input: MeasuredElectricalInput): number {
  finiteNonNegative("voltageV", input.voltageV);
  finiteNonNegative("currentA", input.currentA);
  return input.voltageV * input.currentA;
}

export function estimateHarvest(input: HarvestEstimateInput): HarvestEstimate {
  finiteNonNegative("durationSeconds", input.durationSeconds);
  const photovoltaic = boundedArray("photovoltaic", input.photovoltaic);
  const wind = boundedArray("wind", input.wind);
  const hydroelectric = boundedArray("hydroelectric", input.hydroelectric);
  const solarThermal = boundedArray("solarThermal", input.solarThermal);
  const thermoelectric = boundedArray("thermoelectric", input.thermoelectric);
  const sources: SourceEstimate[] = [];
  const add = (
    source: SourceEstimate["source"],
    carrier: EnergyCarrier,
    index: number,
    powerW: number
  ) => {
    sources.push({
      source, carrier, index, powerW,
      energyWh: powerW * input.durationSeconds / 3600
    });
  };

  photovoltaic.forEach((item, index) =>
    add("photovoltaic", "electrical", index, estimatePhotovoltaicPower(item)));
  wind.forEach((item, index) =>
    add("wind", "electrical", index, estimateWindPower(item)));
  hydroelectric.forEach((item, index) =>
    add("hydroelectric", "electrical", index, estimateHydroelectricPower(item)));
  solarThermal.forEach((item, index) =>
    add("solar_thermal", "thermal", index, estimateSolarThermalPower(item)));
  thermoelectric.forEach((item, index) =>
    add("thermoelectric", "electrical", index, estimateMeasuredElectricalPower(item)));

  const electricalSources = sources.filter((item) => item.carrier === "electrical");
  const thermalSources = sources.filter((item) => item.carrier === "thermal");
  const totalPowerW = electricalSources.reduce((sum, item) => sum + item.powerW, 0);
  const totalEnergyWh = electricalSources.reduce((sum, item) => sum + item.energyWh, 0);
  const totalThermalPowerW = thermalSources.reduce((sum, item) => sum + item.powerW, 0);
  const totalThermalEnergyWh = thermalSources.reduce((sum, item) => sum + item.energyWh, 0);

  return {
    durationSeconds: input.durationSeconds,
    sources,
    totalPowerW,
    totalEnergyWh,
    totalThermalPowerW,
    totalThermalEnergyWh,
    note: "Engineering estimates only. Electrical and useful thermal outputs are reported separately. Use calibrated meter readings for actual production; this endpoint does not control hardware."
  };
}
