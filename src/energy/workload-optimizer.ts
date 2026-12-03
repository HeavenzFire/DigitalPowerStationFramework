export type WorkloadRequest = {
  id: string;
  estimatedPowerW: number;
  runtimeSeconds: number;
  priority: number;
  deferrable: boolean;
  deadlineEpochMs?: number;
};

export type WorkloadPlanInput = {
  surplusPowerW: number;
  batteryAvailableWh: number;
  batteryReserveWh: number;
  horizonSeconds: number;
  workloads: WorkloadRequest[];
};

export type WorkloadDecision = {
  id: string;
  estimatedEnergyWh: number;
  decision: "schedule" | "defer" | "blocked_by_energy_budget";
  reason: string;
};

export type WorkloadPlan = {
  energyBudgetWh: number;
  scheduledEnergyWh: number;
  remainingEnergyWh: number;
  decisions: WorkloadDecision[];
  controlMode: "recommendation_only";
};

function nonNegative(name: string, value: number): void {
  if (!Number.isFinite(value) || value < 0) {
    throw new Error(`${name} must be a finite, non-negative number`);
  }
}

export function planWorkloads(input: WorkloadPlanInput): WorkloadPlan {
  nonNegative("surplusPowerW", input.surplusPowerW);
  nonNegative("batteryAvailableWh", input.batteryAvailableWh);
  nonNegative("batteryReserveWh", input.batteryReserveWh);
  nonNegative("horizonSeconds", input.horizonSeconds);
  if (input.batteryReserveWh > input.batteryAvailableWh) {
    throw new Error("batteryReserveWh cannot exceed batteryAvailableWh");
  }
  if (!Array.isArray(input.workloads) || input.workloads.length > 1000) {
    throw new Error("workloads must be an array containing at most 1000 entries");
  }

  const seen = new Set<string>();
  const tasks = input.workloads.map((task) => {
    if (!task.id.trim() || seen.has(task.id)) throw new Error("workload IDs must be non-empty and unique");
    seen.add(task.id);
    nonNegative(`${task.id}.estimatedPowerW`, task.estimatedPowerW);
    nonNegative(`${task.id}.runtimeSeconds`, task.runtimeSeconds);
    if (!Number.isInteger(task.priority) || task.priority < 1 || task.priority > 5) {
      throw new Error(`${task.id}.priority must be an integer from 1 to 5`);
    }
    if (task.deadlineEpochMs !== undefined && !Number.isFinite(task.deadlineEpochMs)) {
      throw new Error(`${task.id}.deadlineEpochMs must be finite`);
    }
    return {
      ...task,
      estimatedEnergyWh: task.estimatedPowerW * task.runtimeSeconds / 3600
    };
  });

  const availableFromSurplus = input.surplusPowerW * input.horizonSeconds / 3600;
  let remainingWh = Math.max(
    0,
    availableFromSurplus + input.batteryAvailableWh - input.batteryReserveWh
  );
  const ordered = [...tasks].sort((a, b) => {
    if (a.deferrable !== b.deferrable) return Number(a.deferrable) - Number(b.deferrable);
    if (a.priority !== b.priority) return b.priority - a.priority;
    return (a.deadlineEpochMs ?? Number.MAX_SAFE_INTEGER) -
      (b.deadlineEpochMs ?? Number.MAX_SAFE_INTEGER);
  });

  const decisions = new Map<string, WorkloadDecision>();
  let scheduledEnergyWh = 0;
  for (const task of ordered) {
    if (task.estimatedEnergyWh <= remainingWh) {
      remainingWh -= task.estimatedEnergyWh;
      scheduledEnergyWh += task.estimatedEnergyWh;
      decisions.set(task.id, {
        id: task.id,
        estimatedEnergyWh: task.estimatedEnergyWh,
        decision: "schedule",
        reason: "Fits within the energy budget while preserving the configured reserve."
      });
    } else {
      decisions.set(task.id, {
        id: task.id,
        estimatedEnergyWh: task.estimatedEnergyWh,
        decision: task.deferrable ? "defer" : "blocked_by_energy_budget",
        reason: task.deferrable
          ? "Insufficient budget; defer until surplus energy or a larger budget is available."
          : "Required workload exceeds the available budget; operator review is required."
      });
    }
  }

  return {
    energyBudgetWh: Math.max(0, availableFromSurplus + input.batteryAvailableWh - input.batteryReserveWh),
    scheduledEnergyWh,
    remainingEnergyWh: remainingWh,
    decisions: tasks.map((task) => decisions.get(task.id)!),
    controlMode: "recommendation_only"
  };
}
