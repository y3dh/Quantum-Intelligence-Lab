import type { Amplitude, Op } from "../api/types";

/** Gate sequences that prepare single-qubit basis states from |0⟩. */
export const INIT_STATES: Record<string, { label: string; ops: string[] }> = {
  "0": { label: "|0⟩", ops: [] },
  "1": { label: "|1⟩", ops: ["X"] },
  "+": { label: "|+⟩", ops: ["H"] },
  "-": { label: "|−⟩", ops: ["X", "H"] },
  "+i": { label: "|+i⟩", ops: ["H", "S"] },
  "-i": { label: "|−i⟩", ops: ["H", "SDG"] },
};

export function initOps(init: string[]): Op[] {
  const ops: Op[] = [];
  init.forEach((s, q) => INIT_STATES[s].ops.forEach((g) => ops.push({ gate: g, targets: [q], label: "init" })));
  return ops;
}

export function amplitudesFrom(re: number[], im: number[], n: number): Amplitude[] {
  return re.map((r, i) => {
    const m = Math.hypot(r, im[i]);
    return { basis: i.toString(2).padStart(n, "0"), re: r, im: im[i], magnitude: m, phase: m > 1e-12 ? Math.atan2(im[i], r) : 0, probability: m * m };
  });
}

/** Strip UI-only fields before sending to the API. */
export const apiOps = (ops: Op[]) => ops.map(({ gate, targets, controls, params }) => ({ gate, targets, controls: controls ?? [], params: params ?? [] }));
