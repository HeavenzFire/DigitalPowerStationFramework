export type BatteryConfig = {
  capacityWh: number;
  initialEnergyWh: number;
  reserveEnergyWh: number;
  maxChargePowerW: number;
  maxDischargePowerW: number;
  chargeEfficiency: number;
  dischargeEfficiency: number;
};

export type MicrogridInterval = {
  generationW: number;
  essentialLoadW: number;
  computeDemandW: number;
  gridAvailable: boolean;
};

export type MicrogridInput = {
  intervalSeconds: number;
  battery: BatteryConfig;
  intervals: MicrogridInterval[];
};

export type MicrogridIntervalResult = {
  index: number;
  generationW: number;
  essentialLoadW: number;
  essentialServedW: number;
  computeDemandW: number;
  computeServedW: number;
  computeDeferredW: number;
  batteryChargeInputW: number;
  batteryDischargeOutputW: number;
  batteryEnergyWh: number;
  gridImportW: number;
  unservedEssentialLoadW: number;
  curtailedPowerW: number;
};

export type MicrogridResult = {
  intervalSeconds: number;
  intervals: MicrogridIntervalResult[];
  totals: {
    generatedEnergyWh: number;
    essentialDemandEnergyWh: number;
    essentialServedEnergyWh: number;
    computeDemandEnergyWh: number;
    computeServedEnergyWh: number;
    computeDeferredEnergyWh: number;
    batteryChargedEnergyWh: number;
    batteryDischargedEnergyWh: number;
    gridImportEnergyWh: number;
    unservedEssentialEnergyWh: number;
    curtailedEnergyWh: number;
  };
  finalBatteryEnergyWh: number;
  minimumBatteryEnergyWh: number;
  controlMode: "simulation_only";
  note: string;
};

function finiteNonNegative(name: string, value: number): void {
  if (!Number.isFinite(value) || value < 0) {
    throw new Error(`${name} must be a finite, non-negative number`);
  }
}

function efficiency(name: string, value: number): void {
  if (!Number.isFinite(value) || value <= 0 || value > 1) {
    throw new Error(`${name} must be greater than 0 and at most 1`);
  }
}

function validateBattery(battery: BatteryConfig): void {
  finiteNonNegative("capacityWh", battery.capacityWh);
  finiteNonNegative("initialEnergyWh", battery.initialEnergyWh);
  finiteNonNegative("reserveEnergyWh", battery.reserveEnergyWh);
  finiteNonNegative("maxChargePowerW", battery.maxChargePowerW);
  finiteNonNegative("maxDischargePowerW", battery.maxDischargePowerW);
  efficiency("chargeEfficiency", battery.chargeEfficiency);
  efficiency("dischargeEfficiency", battery.dischargeEfficiency);
  if (battery.capacityWh <= 0) throw new Error("capacityWh must be positive");
  if (battery.initialEnergyWh > battery.capacityWh) {
    throw new Error("initialEnergyWh cannot exceed capacityWh");
  }
  if (battery.reserveEnergyWh > battery.initialEnergyWh) {
    throw new Error("reserveEnergyWh cannot exceed initialEnergyWh");
  }
}

function addEnergy(target: Record<string, number>, key: string, powerW: number, hours: number): void {
  target[key] += powerW * hours;
}

/**
 * Simulates an islandable microgrid over fixed intervals.
 * Dispatch order is: renewable generation -> essential demand -> flexible compute
 * -> battery charging. Battery discharge is reserved for essential demand.
 * Grid import covers an essential-load deficit only when the interval says it is
 * available. This function is a model, not a hardware controller.
 */
export function simulateMicrogrid(input: MicrogridInput): MicrogridResult {
  finiteNonNegative("intervalSeconds", input.intervalSeconds);
  if (input.intervalSeconds <= 0) throw new Error("intervalSeconds must be positive");
  if (!Array.isArray(input.intervals) || input.intervals.length === 0 || input.intervals.length > 10000) {
    throw new Error("intervals must contain between 1 and 10000 entries");
  }
  validateBattery(input.battery);

  const hours = input.intervalSeconds / 3600;
  let batteryEnergyWh = input.battery.initialEnergyWh;
  let minimumBatteryEnergyWh = batteryEnergyWh;
  const totals = {
    generatedEnergyWh: 0,
    essentialDemandEnergyWh: 0,
    essentialServedEnergyWh: 0,
    computeDemandEnergyWh: 0,
    computeServedEnergyWh: 0,
    computeDeferredEnergyWh: 0,
    batteryChargedEnergyWh: 0,
    batteryDischargedEnergyWh: 0,
    gridImportEnergyWh: 0,
    unservedEssentialEnergyWh: 0,
    curtailedEnergyWh: 0
  };

  const results = input.intervals.map((interval, index): MicrogridIntervalResult => {
    finiteNonNegative(`interval[${index}].generationW`, interval.generationW);
    finiteNonNegative(`interval[${index}].essentialLoadW`, interval.essentialLoadW);
    finiteNonNegative(`interval[${index}].computeDemandW`, interval.computeDemandW);
    if (typeof interval.gridAvailable !== "boolean") {
      throw new Error(`interval[${index}].gridAvailable must be boolean`);
    }

    let renewableW = interval.generationW;
    const directEssentialW = Math.min(renewableW, interval.essentialLoadW);
    renewableW -= directEssentialW;
    let essentialServedW = directEssentialW;
    let batteryDischargeOutputW = 0;

    const essentialDeficitW = interval.essentialLoadW - directEssentialW;
    if (essentialDeficitW > 0 && batteryEnergyWh > input.battery.reserveEnergyWh) {
      const deliverableWh = (batteryEnergyWh - input.battery.reserveEnergyWh) *
        input.battery.dischargeEfficiency;
      const powerLimitedWh = input.battery.maxDischargePowerW * hours;
      const dischargeOutputWh = Math.min(
        essentialDeficitW * hours,
        deliverableWh,
        powerLimitedWh
      );
      batteryDischargeOutputW = dischargeOutputWh / hours;
      batteryEnergyWh -= dischargeOutputWh / input.battery.dischargeEfficiency;
      essentialServedW += batteryDischargeOutputW;
      addEnergy(totals, "batteryDischargedEnergyWh", batteryDischargeOutputW, hours);
    }

    const remainingEssentialW = Math.max(0, interval.essentialLoadW - essentialServedW);
    const gridImportW = interval.gridAvailable ? remainingEssentialW : 0;
    const unservedEssentialLoadW = interval.gridAvailable ? 0 : remainingEssentialW;
    essentialServedW += gridImportW;

    const computeServedW = Math.min(renewableW, interval.computeDemandW);
    renewableW -= computeServedW;
    const computeDeferredW = interval.computeDemandW - computeServedW;

    const chargeInputW = Math.min(
      renewableW,
      input.battery.maxChargePowerW,
      Math.max(0, input.battery.capacityWh - batteryEnergyWh) /
        (hours * input.battery.chargeEfficiency)
    );
    batteryEnergyWh += chargeInputW * hours * input.battery.chargeEfficiency;
    renewableW -= chargeInputW;
    const curtailedPowerW = renewableW;

    batteryEnergyWh = Math.min(input.battery.capacityWh, Math.max(input.battery.reserveEnergyWh, batteryEnergyWh));
    minimumBatteryEnergyWh = Math.min(minimumBatteryEnergyWh, batteryEnergyWh);

    addEnergy(totals, "generatedEnergyWh", interval.generationW, hours);
    addEnergy(totals, "essentialDemandEnergyWh", interval.essentialLoadW, hours);
    addEnergy(totals, "essentialServedEnergyWh", essentialServedW, hours);
    addEnergy(totals, "computeDemandEnergyWh", interval.computeDemandW, hours);
    addEnergy(totals, "computeServedEnergyWh", computeServedW, hours);
    addEnergy(totals, "computeDeferredEnergyWh", computeDeferredW, hours);
    addEnergy(totals, "batteryChargedEnergyWh", chargeInputW, hours);
    addEnergy(totals, "gridImportEnergyWh", gridImportW, hours);
    addEnergy(totals, "unservedEssentialEnergyWh", unservedEssentialLoadW, hours);
    addEnergy(totals, "curtailedEnergyWh", curtailedPowerW, hours);

    return {
      index,
      generationW: interval.generationW,
      essentialLoadW: interval.essentialLoadW,
      essentialServedW,
      computeDemandW: interval.computeDemandW,
      computeServedW,
      computeDeferredW,
      batteryChargeInputW: chargeInputW,
      batteryDischargeOutputW,
      batteryEnergyWh,
      gridImportW,
      unservedEssentialLoadW,
      curtailedPowerW
    };
  });

  return {
    intervalSeconds: input.intervalSeconds,
    intervals: results,
    totals,
    finalBatteryEnergyWh: batteryEnergyWh,
    minimumBatteryEnergyWh,
    controlMode: "simulation_only",
    note: "Deterministic planning simulation only. Compute uses renewable surplus after essential demand; battery discharge is reserved for essential demand. No hardware is controlled and no field performance is implied."
  };
}
