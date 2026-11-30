import type { Op } from "../../api/types";
import { piStr } from "../../lib/format";

/** Static SVG circuit diagram; ops are laid out greedily into time columns. */
export function layoutColumns(ops: Op[], nQubits: number) {
  const level = new Array(nQubits).fill(0);
  return ops.map((op) => {
    const qs = [...(op.controls ?? []), ...op.targets];
    const span = op.gate === "MEASURE" || op.gate === "BARRIER" ? qs : range(Math.min(...qs), Math.max(...qs) + 1);
    const col = Math.max(...span.map((q) => level[q]));
    span.forEach((q) => (level[q] = col + 1));
    return col;
  });
}

const range = (a: number, b: number) => Array.from({ length: b - a }, (_, i) => a + i);

const GATE_COLOR: Record<string, string> = {
  H: "#22d3ee", X: "#fb7185", Y: "#fbbf24", Z: "#2dd4bf", S: "#a78bfa", SDG: "#a78bfa", T: "#c084fc", TDG: "#c084fc",
  SX: "#fb7185", RX: "#fb7185", RY: "#fbbf24", RZ: "#2dd4bf", P: "#a78bfa", U: "#60a5fa", I: "#64748b", MEASURE: "#94a3b8",
};
export const gateColor = (g: string) => GATE_COLOR[g.replace(/^C+/, "")] ?? GATE_COLOR[g] ?? "#60a5fa";
export const baseLabel = (g: string) => ({ SDG: "S†", TDG: "T†", SX: "√X", CX: "X", CCX: "X", CY: "Y", CZ: "Z", CH: "H", CRX: "RX", CRY: "RY", CRZ: "RZ", CP: "P" } as Record<string, string>)[g] ?? g;

export function CircuitDiagram({ ops, nQubits, highlight }: { ops: Op[]; nQubits: number; highlight?: number }) {
  const cols = layoutColumns(ops, nQubits);
  const nCols = Math.max(1, ...cols.map((c) => c + 1));
  const W = 56, Hh = 46, left = 46;
  const width = left + nCols * W + 30, height = nQubits * Hh + 16;
  const y = (q: number) => 24 + q * Hh;
  const x = (c: number) => left + c * W + W / 2;
  return (
    <div className="overflow-x-auto">
      <svg width={width} height={height} className="select-none">
        {range(0, nQubits).map((q) => (
          <g key={q}>
            <text x={8} y={y(q) + 4} className="fill-slate-400 font-mono text-[11px]">q{q}</text>
            <line x1={left - 10} x2={width - 10} y1={y(q)} y2={y(q)} stroke="rgba(148,163,184,0.35)" />
          </g>
        ))}
        {ops.map((op, i) => {
          const cx = x(cols[i]);
          const ctrl = op.controls ?? [];
          const color = gateColor(op.gate);
          const hl = highlight === i;
          const all = [...ctrl, ...op.targets];
          const lo = Math.min(...all), hi = Math.max(...all);
          if (op.gate === "MEASURE") {
            return op.targets.map((t) => (
              <g key={`${i}-${t}`}>
                <rect x={cx - 15} y={y(t) - 15} width={30} height={30} rx={5} fill="#0d1424" stroke={color} />
                <path d={`M ${cx - 9} ${y(t) + 6} A 9 9 0 0 1 ${cx + 9} ${y(t) + 6}`} fill="none" stroke={color} />
                <line x1={cx} y1={y(t) + 6} x2={cx + 7} y2={y(t) - 7} stroke={color} />
              </g>
            ));
          }
          const isSwap = op.gate === "SWAP" || op.gate === "CSWAP";
          const isCX = op.gate === "CX" || op.gate === "CCX";
          return (
            <g key={i} opacity={highlight !== undefined && !hl && highlight >= 0 ? 0.55 : 1}>
              {all.length > 1 && <line x1={cx} x2={cx} y1={y(lo)} y2={y(hi)} stroke={color} strokeWidth={1.5} />}
              {ctrl.map((c) => <circle key={c} cx={cx} cy={y(c)} r={4.5} fill={color} />)}
              {isSwap && op.targets.map((t) => (
                <g key={t} stroke={color} strokeWidth={2}>
                  <line x1={cx - 6} y1={y(t) - 6} x2={cx + 6} y2={y(t) + 6} />
                  <line x1={cx - 6} y1={y(t) + 6} x2={cx + 6} y2={y(t) - 6} />
                </g>
              ))}
              {isCX && op.targets.map((t) => (
                <g key={t}>
                  <circle cx={cx} cy={y(t)} r={11} fill="#0d1424" stroke={color} strokeWidth={1.5} />
                  <line x1={cx - 11} x2={cx + 11} y1={y(t)} y2={y(t)} stroke={color} strokeWidth={1.5} />
                  <line x1={cx} x2={cx} y1={y(t) - 11} y2={y(t) + 11} stroke={color} strokeWidth={1.5} />
                </g>
              ))}
              {!isSwap && !isCX && op.targets.map((t) => (
                <g key={t}>
                  <rect x={cx - 19} y={y(t) - 15} width={38} height={30} rx={5} fill="#0d1424" stroke={color} strokeWidth={hl ? 2.2 : 1.3} />
                  <text x={cx} y={y(t) + (op.params?.length || op.label ? -1 : 4)} textAnchor="middle" className="font-mono text-[11px] font-semibold" fill={color}>
                    {baseLabel(op.gate)}
                  </text>
                  {(op.label || (op.params && op.params.length > 0)) && (
                    <text x={cx} y={y(t) + 10} textAnchor="middle" className="fill-slate-400 font-mono text-[8px]">
                      {op.label ?? (op.params!.length === 1 ? piStr(op.params![0]) : "…")}
                    </text>
                  )}
                </g>
              ))}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
