import Plotly from "plotly.js-dist-min";
import { useEffect, useRef } from "react";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Any = any;

export const COLORS = {
  cyan: "#22d3ee", violet: "#a78bfa", teal: "#2dd4bf", rose: "#fb7185", amber: "#fbbf24",
  slate: "#94a3b8", grid: "rgba(148,163,184,0.10)", text: "#cbd5e1",
};
export const SERIES = [COLORS.cyan, COLORS.violet, COLORS.teal, COLORS.amber, COLORS.rose, "#60a5fa", "#f472b6", "#a3e635"];

const baseLayout = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: { family: "Inter, system-ui, sans-serif", size: 11, color: COLORS.text },
  margin: { l: 52, r: 16, t: 24, b: 44 },
  xaxis: { automargin: true, gridcolor: COLORS.grid, zerolinecolor: "rgba(148,163,184,0.25)", linecolor: "rgba(148,163,184,0.25)" },
  yaxis: { automargin: true, gridcolor: COLORS.grid, zerolinecolor: "rgba(148,163,184,0.25)", linecolor: "rgba(148,163,184,0.25)" },
  legend: { bgcolor: "rgba(0,0,0,0)", orientation: "h", y: 1.12, x: 0 },
  hoverlabel: { bgcolor: "#0d1424", bordercolor: "#22d3ee", font: { family: "JetBrains Mono, monospace", size: 11 } },
};

function merge(a: Any, b: Any): Any {
  const out = { ...a };
  for (const k of Object.keys(b ?? {})) {
    out[k] = b[k] && typeof b[k] === "object" && !Array.isArray(b[k]) && a[k] ? merge(a[k], b[k]) : b[k];
  }
  return out;
}

/** Thin, theme-aware wrapper around Plotly.react. */
export function Plot({ data, layout = {}, height = 300, className = "" }: { data: Any[]; layout?: Any; height?: number; className?: string }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    // Plotly mutates the layout it receives, so always pass fresh deep copies.
    const fullLayout = merge(structuredClone(baseLayout), structuredClone({ height, ...layout, autosize: true }));
    Plotly.react(el, data, fullLayout, {
      displaylogo: false, responsive: true,
      modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
      toImageButtonOptions: { format: "png", scale: 2 },
    });
  }, [data, layout, height]);
  useEffect(() => {
    const el = ref.current;
    return () => { if (el) Plotly.purge(el); };
  }, []);
  return <div ref={ref} className={`w-full ${className}`} style={{ minHeight: height }} />;
}
