export const fmt = (v: unknown, digits = 4): string => {
  if (v === null || v === undefined) return "—";
  if (typeof v === "number") {
    if (!Number.isFinite(v)) return String(v);
    if (Number.isInteger(v)) return v.toLocaleString();
    const a = Math.abs(v);
    if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(Math.max(1, digits - 2));
    return v.toFixed(digits);
  }
  if (typeof v === "boolean") return v ? "yes" : "no";
  return String(v);
};

export const complexStr = (re: number, im: number, d = 3) => {
  const r = Math.abs(re) < 5e-13 ? 0 : re;
  const i = Math.abs(im) < 5e-13 ? 0 : im;
  if (i === 0) return r.toFixed(d);
  if (r === 0) return `${i.toFixed(d)}i`;
  return `${r.toFixed(d)} ${i < 0 ? "−" : "+"} ${Math.abs(i).toFixed(d)}i`;
};

export const piStr = (x: number) => {
  const r = x / Math.PI;
  const known: [number, string][] = [[0, "0"], [0.25, "π/4"], [0.5, "π/2"], [0.75, "3π/4"], [1, "π"], [-0.25, "−π/4"], [-0.5, "−π/2"], [-1, "−π"], [1.5, "3π/2"], [2, "2π"]];
  for (const [v, s] of known) if (Math.abs(r - v) < 1e-6) return s;
  return `${r.toFixed(3)}π`;
};

export const moduleLabel: Record<string, string> = {
  simulator: "Quantum Simulator",
  circuit: "Circuit Builder",
  mechanics: "Schrödinger Solver",
  tunneling: "Quantum Tunneling",
  wave_particle: "Wave–Particle Duality",
  entanglement: "Entanglement",
  chsh: "Bell / CHSH Test",
  qml: "Quantum ML",
  benchmark: "Benchmark",
};

export const timeAgo = (iso: string) => {
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(iso).toLocaleDateString();
};
