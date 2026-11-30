import type { Amplitude } from "../../api/types";
import { complexStr } from "../../lib/format";
import { COLORS, Plot } from "../plots/Plot";

export function AmplitudeTable({ amplitudes, maxRows = 64 }: { amplitudes: Amplitude[]; maxRows?: number }) {
  const rows = amplitudes.length > maxRows ? amplitudes.filter((a) => a.probability > 1e-10).slice(0, maxRows) : amplitudes;
  return (
    <div className="max-h-[340px] overflow-auto">
      <table className="w-full text-[12.5px]">
        <thead className="sticky top-0 bg-ink-850 text-left">
          <tr className="text-[11px] uppercase tracking-wider text-slate-500">
            <th className="py-1.5 pr-2 font-medium">Basis</th>
            <th className="pr-2 font-medium">Amplitude α</th>
            <th className="pr-2 text-right font-medium">|α|</th>
            <th className="pr-2 text-right font-medium">arg α</th>
            <th className="w-[30%] font-medium">P = |α|²</th>
          </tr>
        </thead>
        <tbody className="font-mono">
          {rows.map((a) => (
            <tr key={a.basis} className="border-t border-white/[0.04]">
              <td className="py-1 pr-2 text-quantum-cyan">|{a.basis}⟩</td>
              <td className="pr-2 text-slate-200">{complexStr(a.re, a.im)}</td>
              <td className="pr-2 text-right text-slate-300">{a.magnitude.toFixed(4)}</td>
              <td className="pr-2 text-right text-slate-400">{(a.phase / Math.PI).toFixed(3)}π</td>
              <td>
                <div className="flex items-center gap-2">
                  <div className="h-1.5 flex-1 rounded bg-white/5">
                    <div className="h-1.5 rounded bg-gradient-to-r from-quantum-cyan to-quantum-violet" style={{ width: `${a.probability * 100}%` }} />
                  </div>
                  <span className="w-12 text-right text-slate-300">{a.probability.toFixed(4)}</span>
                </div>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {amplitudes.length > maxRows && <p className="mt-2 text-xs text-slate-500">Showing non-zero amplitudes only ({rows.length} of {amplitudes.length}).</p>}
    </div>
  );
}

export function ProbabilityChart({ probabilities, counts, shots, n }: { probabilities: number[]; counts?: Record<string, number>; shots?: number; n: number }) {
  const labels = probabilities.map((_, i) => i.toString(2).padStart(n, "0"));
  const showAll = probabilities.length <= 32;
  const idx = showAll ? labels.map((_, i) => i) : probabilities.map((p, i) => [p, i] as const).filter(([p]) => p > 1e-6).map(([, i]) => i);
  const data: unknown[] = [{
    type: "bar", name: "Exact |α|²", x: idx.map((i) => `|${labels[i]}⟩`), y: idx.map((i) => probabilities[i]),
    marker: { color: COLORS.cyan, opacity: 0.85 }, hovertemplate: "%{x}: %{y:.4f}<extra>exact</extra>",
  }];
  if (counts && shots && Object.keys(counts).length > 0 && Object.keys(counts)[0].length === n) {
    data.push({
      type: "bar", name: `Sampled (${shots} shots)`, x: idx.map((i) => `|${labels[i]}⟩`), y: idx.map((i) => (counts[labels[i]] ?? 0) / shots),
      marker: { color: COLORS.violet, opacity: 0.85 }, hovertemplate: "%{x}: %{y:.4f}<extra>sampled</extra>",
    });
  }
  return <Plot data={data} height={260} layout={{ barmode: "group", yaxis: { title: "probability", range: [0, 1.02] }, margin: { b: 50 } }} />;
}

export function CountsChart({ counts, shots }: { counts: Record<string, number>; shots: number }) {
  const keys = Object.keys(counts).sort();
  return (
    <Plot height={240} data={[{
      type: "bar", x: keys.map((k) => k), y: keys.map((k) => counts[k]), marker: { color: COLORS.violet },
      text: keys.map((k) => (counts[k] / shots).toFixed(3)), textposition: "outside", hovertemplate: "%{x}: %{y} counts<extra></extra>",
    }]} layout={{ yaxis: { title: "counts", range: [0, Math.max(1, ...keys.map((k) => counts[k])) * 1.18] }, xaxis: { type: "category", title: "measured bitstring" } }} />
  );
}

export function MatrixHeatmap({ re, im, labels, title }: { re: number[][]; im?: number[][]; labels: string[]; title?: string }) {
  const mk = (z: number[][], name: string, xaxis: string, yaxis: string, showscale: boolean) => ({
    type: "heatmap", z, x: labels, y: labels, xaxis, yaxis, zmin: -0.5, zmax: 0.5, colorscale: [[0, "#7c3aed"], [0.5, "#0d1424"], [1, "#22d3ee"]],
    showscale, name, hovertemplate: `${name}[%{y},%{x}] = %{z:.4f}<extra></extra>`,
    text: z.map((r) => r.map((v) => (Math.abs(v) < 5e-4 ? "0" : v.toFixed(3)))), texttemplate: labels.length <= 8 ? "%{text}" : undefined,
    colorbar: { thickness: 10, len: 0.8 },
  });
  const data = im ? [mk(re, "Re ρ", "x", "y", false), mk(im, "Im ρ", "x2", "y2", true)] : [mk(re, "ρ", "x", "y", true)];
  return (
    <Plot height={260} data={data} layout={{
      title: title ? { text: title, font: { size: 12 } } : undefined,
      grid: im ? { rows: 1, columns: 2, pattern: "independent" } : undefined,
      yaxis: { autorange: "reversed", type: "category" }, yaxis2: { autorange: "reversed", type: "category" },
      xaxis: { type: "category", title: im ? "Re ρ" : undefined }, xaxis2: { type: "category", title: "Im ρ" }, margin: { t: title ? 30 : 10, l: 40 },
    }} />
  );
}
