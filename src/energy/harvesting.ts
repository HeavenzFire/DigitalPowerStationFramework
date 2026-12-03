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

export type MeasuredElectricalInput = {
  voltageV: number;
  currentA: number;
};

export type HarvestEstimateInput = {
  durationSeconds: number;
  photovoltaic?: PhotovoltaicInput[];
  wind?: WindTurbineInput[];
  thermoelectric?: MeasuredElectricalInput[];
};

export type SourceEstimate = {
  source: "photovoltaic" | "wind" | "thermoelectric";
  index: number;
  powerW: number;
  energyWh: number;
};

export type HarvestEstimate = {
  durationSeconds: number;
  sources: SourceEstimate[];
  totalPowerW: number;
  totalEnergyWh: number;
  note: string;
};

const BETZ_LIMIT = 16 / 27;

function finiteNonNegative(name: string, value: number): void {
  if (!Number.isFinite(value) || value < 0) {
    throw new Error(`${name} must be a finite, non-negative number`);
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
  if (!Number.isFinite(input.rotorDiameterM) || input.rotorDiameterM <= 0) {
    throw new Error("rotorDiameterM must be a finite, positive number");
  }
  efficiency("powerCoefficient", input.powerCoefficient, BETZ_LIMIT);
  const drivetrainEfficiency = input.drivetrainEfficiency ?? 1;
  efficiency("drivetrainEfficiency", drivetrainEfficiency);
  const airDensity = input.airDensityKgM3 ?? 1.225;
  if (!Number.isFinite(airDensity) || airDensity <= 0) {
    throw new Error("airDensityKgM3 must be a finite, positive number");
  }
  const cutIn = input.cutInSpeedMps ?? 3;
  const cutOut = input.cutOutSpeedMps ?? 25;
  if (!Number.isFinite(cutIn) || cutIn < 0 || !Number.isFinite(cutOut) || cutOut <= cutIn) {
    throw new Error("wind cut-out speed must be greater than a non-negative cut-in speed");
  }
  const ratedPower = input.ratedPowerW;
  if (ratedPower !== undefined && (!Number.isFinite(ratedPower) || ratedPower <= 0)) {
    throw new Error("ratedPowerW must be a finite, positive number when provided");
  }
  if (input.windSpeedMps < cutIn || input.windSpeedMps >= cutOut) return 0;

  const sweptArea = Math.PI * (input.rotorDiameterM / 2) ** 2;
  const aerodynamicPower =
    0.5 * airDensity * sweptArea * input.windSpeedMps ** 3 * input.powerCoefficient;
  const electricalPower = aerodynamicPower * drivetrainEfficiency;
  return ratedPower === undefined ? electricalPower : Math.min(electricalPower, ratedPower);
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
  const thermoelectric = boundedArray("thermoelectric", input.thermoelectric);
  const sources: SourceEstimate[] = [];
  const add = (source: SourceEstimate["source"], index: number, powerW: number) => {
    sources.push({ source, index, powerW, energyWh: powerW * input.durationSeconds / 3600 });
  };

  photovoltaic.forEach((item, index) => add("photovoltaic", index, estimatePhotovoltaicPower(item)));
  wind.forEach((item, index) => add("wind", index, estimateWindPower(item)));
  thermoelectric.forEach((item, index) => add("thermoelectric", index, estimateMeasuredElectricalPower(item)));

  const totalPowerW = sources.reduce((sum, item) => sum + item.powerW, 0);
  const totalEnergyWh = sources.reduce((sum, item) => sum + item.energyWh, 0);
  return {
    durationSeconds: input.durationSeconds,
    sources,
    totalPowerW,
    totalEnergyWh,
    note: "Engineering estimates only. Use calibrated meter readings for actual production; this endpoint does not control hardware."
  };
}
