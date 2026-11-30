import type { History } from "../../api/types";
import { COLORS, Plot } from "./Plot";

export function LearningCurves({ h }: { h: History }) {
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Plot height={250} data={[
        { x: h.epoch, y: h.loss, name: "train loss", line: { color: COLORS.cyan } },
        ...(h.val_loss?.length ? [{ x: h.epoch, y: h.val_loss, name: "test loss", line: { color: COLORS.violet } }] : []),
      ]} layout={{ title: { text: "Binary cross-entropy", font: { size: 12 } }, xaxis: { title: "epoch" }, margin: { t: 30 } }} />
      <Plot height={250} data={[
        { x: h.epoch, y: h.train_accuracy, name: "train accuracy", line: { color: COLORS.cyan } },
        ...(h.val_accuracy?.length ? [{ x: h.epoch, y: h.val_accuracy, name: "test accuracy", line: { color: COLORS.violet } }] : []),
      ]} layout={{ title: { text: "Accuracy", font: { size: 12 } }, xaxis: { title: "epoch" }, yaxis: { range: [0, 1.02] }, margin: { t: 30 } }} />
    </div>
  );
}

export function ConfusionMatrix({ cm, classes, title }: { cm: number[][]; classes: string[]; title: string }) {
  const pred = classes.map((c) => `pred ${c}`), tru = classes.map((c) => `true ${c}`);
  return (
    <Plot height={230} data={[{
      type: "heatmap", z: cm, x: pred, y: tru, colorscale: [[0, "#0d1424"], [1, "#22d3ee"]], showscale: false,
      text: cm.map((r) => r.map(String)), texttemplate: "%{text}", textfont: { size: 14, color: "#f8fafc" }, hovertemplate: "%{y}, %{x}: %{z}<extra></extra>",
    }]} layout={{ title: { text: title, font: { size: 12 } }, yaxis: { autorange: "reversed" }, margin: { t: 30, l: 90 } }} />
  );
}

export function DecisionBoundary({ b, points, features }: {
  b: { x: number[]; y: number[]; z: number[][] }; points: { train: { X: number[][]; y: number[] }; test: { X: number[][]; y: number[] } }; features: string[];
}) {
  const sc = (set: { X: number[][]; y: number[] }, cls: number, name: string, symbol: string, color: string) => {
    const idx = set.y.map((v, i) => (v === cls ? i : -1)).filter((i) => i >= 0);
    return { type: "scatter", mode: "markers", name, x: idx.map((i) => set.X[i][0]), y: idx.map((i) => set.X[i][1]), marker: { symbol, size: 7, color, line: { color: "#04060b", width: 1 } } };
  };
  return (
    <Plot height={360} data={[
      { type: "contour", x: b.x, y: b.y, z: b.z, zmin: 0, zmax: 1, colorscale: [[0, "#4c1d95"], [0.5, "#0d1424"], [1, "#0e7490"]], opacity: 0.85,
        contours: { start: 0, end: 1, size: 0.1 }, line: { width: 0.3 }, colorbar: { title: { text: "p(y=1)", side: "right" }, thickness: 10 }, hovertemplate: "p=%{z:.3f}<extra></extra>" },
      { type: "contour", x: b.x, y: b.y, z: b.z, showscale: false, contours: { start: 0.5, end: 0.5, size: 1, coloring: "none" }, line: { color: "#f8fafc", width: 2 }, hoverinfo: "skip", name: "boundary" },
      sc(points.train, 0, "train y=0", "circle", COLORS.violet), sc(points.train, 1, "train y=1", "circle", COLORS.cyan),
      sc(points.test, 0, "test y=0", "diamond-open", COLORS.violet), sc(points.test, 1, "test y=1", "diamond-open", COLORS.cyan),
    ]} layout={{ xaxis: { title: `${features[0]} (scaled to [0, π])` }, yaxis: { title: `${features[1]} (scaled)` }, legend: { y: 1.15 } }} />
  );
}
