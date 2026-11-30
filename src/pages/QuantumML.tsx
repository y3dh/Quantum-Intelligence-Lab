import { Play } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { api } from "../api/client";
import type { History, Metrics, Op } from "../api/types";
import { ConfusionMatrix, DecisionBoundary, LearningCurves } from "../components/plots/MLPlots";
import { COLORS, Plot } from "../components/plots/Plot";
import { CircuitDiagram } from "../components/quantum/CircuitDiagram";
import { DatasetPicker, type DatasetSource } from "../components/ui/DatasetPicker";
import { ErrorBanner, KV, NumberField, Note, PageHeader, Panel, Select, Spinner, Stat, Toggle } from "../components/ui";
import { useAction, useFetch } from "../hooks/useApi";
import { fmt } from "../lib/format";
import { useSettings } from "../lib/settings";

interface QMLResult {
  model: string; n_qubits: number; n_params: number; history: History | null; train_metrics: Metrics; test_metrics: Metrics;
  train_time_s: number; inference_time_per_sample_ms: number; circuit_evaluations_train: number; experiment_id?: number;
  dataset: { name: string; feature_names: string[]; class_names: string[]; n_train: number; n_test: number; n_features_original: number; pca_explained_variance: number | null; pipeline: string; class_balance_train: number[]; train_subsampled: boolean };
  circuit: { ops: Op[] | null; n_qubits: number; depth: number | null; gate_counts?: Record<string, number>; text_diagram?: string };
  decision_boundary: { x: number[]; y: number[]; z: number[][] } | null;
  points: { train: { X: number[][]; y: number[] }; test: { X: number[][]; y: number[] } } | null;
  kernel_matrix?: number[][]; kernel_labels?: number[]; kernel_target_alignment?: number; n_support_vectors?: number;
  n_quantum_params?: number; hardware_equivalent_evaluations?: number; simulation_note: string;
}

const MODELS = [
  { value: "vqc", label: "Variational Quantum Classifier (NumPy, parameter-shift)" },
  { value: "qnn", label: "Hybrid QNN (PennyLane + PyTorch)" },
  { value: "qkernel", label: "Quantum Kernel SVM (fidelity kernel)" },
] as const;

const DESCRIPTIONS: Record<string, string[]> = {
  vqc: ["|ψ(x;θ)⟩ = W(θ) U_φ(x) |0⟩", "p(y=1|x) = (1 − ⟨Z₀⟩)/2", "∂⟨Z⟩/∂θ = [⟨Z⟩(θ+π/2) − ⟨Z⟩(θ−π/2)]/2"],
  qnn: ["[AngleEmbedding(x) · StronglyEntangling(W_l)]×L", "ŷ = σ(w·⟨Z⟩ + b)", "trained end-to-end with Adam (backprop)"],
  qkernel: ["k(x,x′) = |⟨φ(x)|φ(x′)⟩|²", "SVM with precomputed Gram matrix", "hardware cost: N(N−1)/2 kernel circuits"],
};

export default function QuantumML() {
  const { settings } = useSettings();
  const [model, setModel] = useState<"vqc" | "qnn" | "qkernel">("vqc");
  const [dataset, setDataset] = useState<DatasetSource>({ type: "builtin", name: "moons", n_samples: 200 });
  const [nq, setNq] = useState(2);
  const [layers, setLayers] = useState(3);
  const [fmap, setFmap] = useState<"angle" | "zz">("angle");
  const [reps, setReps] = useState(2);
  const [epochs, setEpochs] = useState(30);
  const [lr, setLr] = useState(0.1);
  const [batch, setBatch] = useState(32);
  const [useShots, setUseShots] = useState(false);
  const [shots, setShots] = useState(1024);
  const [C, setC] = useState(1);
  const [testSize, setTestSize] = useState(0.3);
  const [maxTrain, setMaxTrain] = useState(200);
  const [seed, setSeed] = useState(settings.default_seed);
  const train = useAction((b: unknown) => api.post<QMLResult>("/api/qml/train", b));
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    if (!train.loading) return;
    const t0 = Date.now();
    const t = setInterval(() => setElapsed((Date.now() - t0) / 1000), 200);
    return () => clearInterval(t);
  }, [train.loading]);

  const preview = useFetch(() => (dataset.type === "builtin" ? api.get<{ X: number[][]; y: number[]; feature_names: string[]; n_features: number; class_names: string[] }>(`/api/qml/datasets/builtin/${dataset.name}?n_samples=${dataset.n_samples ?? 200}&seed=${seed}`) : Promise.resolve(null)), [dataset.type, dataset.name, dataset.n_samples, seed]);
  const body = useMemo(() => ({
    model, dataset, n_qubits: nq, layers, feature_map: fmap, reps, epochs, lr: model === "qnn" ? Math.min(lr, 0.5) : lr, batch_size: batch,
    shots: useShots && model !== "qnn" ? shots : null, C, test_size: testSize, max_train: maxTrain, seed,
  }), [model, dataset, nq, layers, fmap, reps, epochs, lr, batch, useShots, shots, C, testSize, maxTrain, seed]);
  const r = train.data;
  const valid = dataset.type === "builtin" || (dataset.dataset_id && dataset.label_column && (dataset.feature_columns?.length ?? 0) > 0);

  return (
    <div className="space-y-5">
      <PageHeader title="Quantum Machine Learning" subtitle="Train parameterised quantum circuits on classical data. Circuits are simulated exactly; optional finite-shot sampling emulates measurement noise. Every model sees the same leakage-free preprocessing pipeline." />
      <div className="grid gap-5 xl:grid-cols-[340px_1fr]">
        <div className="space-y-5">
          <Panel title="Data"><DatasetPicker value={dataset} onChange={setDataset} /></Panel>
          <Panel title="Model">
            <div className="space-y-3">
              <Select label="Architecture" value={model} onChange={(m) => { setModel(m); if (m === "qnn") setLr(0.05); else if (m === "vqc") setLr(0.1); }} options={[...MODELS]} />
              <div className="space-y-0.5 rounded-lg bg-ink-950/60 p-2.5">{DESCRIPTIONS[model].map((d) => <div key={d} className="eq text-[11.5px]">{d}</div>)}</div>
              <NumberField label="Qubits (features after PCA)" value={nq} onChange={(v) => setNq(Math.round(v))} min={1} max={6} step={1} />
              {model !== "qkernel" && <NumberField label="Layers" value={layers} onChange={(v) => setLayers(Math.round(v))} min={1} max={6} step={1} />}
              {model !== "qnn" && <Select label="Feature map" value={fmap} onChange={setFmap} options={[{ value: "angle", label: "Angle encoding ⊗RY(xᵢ)" }, { value: "zz", label: "ZZ feature map (Havlíček et al.)" }]} />}
              {model !== "qnn" && fmap === "zz" && <NumberField label="Feature-map repetitions" value={reps} onChange={(v) => setReps(Math.round(v))} min={1} max={4} step={1} />}
              {model !== "qkernel" ? (
                <>
                  <NumberField label="Epochs" value={epochs} onChange={(v) => setEpochs(Math.round(v))} min={1} max={150} step={1} />
                  <NumberField label="Learning rate (Adam)" value={lr} onChange={setLr} min={0.001} max={1} step={0.001} />
                  <NumberField label="Batch size" value={batch} onChange={(v) => setBatch(Math.round(v))} min={4} max={256} step={1} />
                </>
              ) : <NumberField label="SVM regularisation C" value={C} onChange={setC} min={0.01} max={100} step={0.01} />}
              {model !== "qnn" && (
                <>
                  <Toggle label="Finite-shot estimation" checked={useShots} onChange={setUseShots} />
                  {useShots && <NumberField label="Shots per expectation" value={shots} onChange={(v) => setShots(Math.round(v))} min={10} max={100000} step={10} slider={false} />}
                </>
              )}
            </div>
          </Panel>
          <Panel title="Evaluation protocol">
            <div className="space-y-3">
              <NumberField label="Test fraction" value={testSize} onChange={setTestSize} min={0.1} max={0.5} step={0.05} />
              <NumberField label="Max training samples" value={maxTrain} onChange={(v) => setMaxTrain(Math.round(v))} min={20} max={600} step={10} />
              <NumberField label="Seed" value={seed} onChange={(v) => setSeed(Math.round(v))} min={0} max={1e9} step={1} slider={false} />
              <button className="btn-primary w-full" onClick={() => train.run(body)} disabled={train.loading || !valid}>
                <Play className="h-4 w-4" /> {train.loading ? `Training… ${elapsed.toFixed(1)} s` : "Train model"}
              </button>
              <p className="text-[11px] text-slate-500">{settings.auto_save_ml ? "Runs are saved to the lab notebook automatically (change in Settings)." : "Auto-save is off."}</p>
            </div>
          </Panel>
        </div>

        <div className="space-y-5">
          <ErrorBanner error={train.error} />
          {!r && !train.loading && preview.data && (
            <Panel title={`Dataset preview — ${dataset.name} (raw features, first two dimensions)`}>
              <Plot height={340} data={[0, 1].map((c) => ({
                type: "scatter", mode: "markers", name: preview.data!.class_names[c],
                x: preview.data!.X.filter((_, i) => preview.data!.y[i] === c).map((p) => p[0]), y: preview.data!.X.filter((_, i) => preview.data!.y[i] === c).map((p) => p[1]),
                marker: { color: c ? COLORS.cyan : COLORS.violet, size: 6, opacity: 0.85 },
              }))} layout={{ xaxis: { title: preview.data.feature_names[0] }, yaxis: { title: preview.data.feature_names[1] } }} />
              <p className="text-[11.5px] text-slate-500">{preview.data.n_features} feature(s){preview.data.n_features > nq ? ` → reduced to ${nq} principal components for ${nq} qubits` : ""}.</p>
            </Panel>
          )}
          {train.loading && <Panel><div className="py-10 text-center"><Spinner label={`Simulating quantum circuits and optimising… ${elapsed.toFixed(1)} s`} /></div></Panel>}
          {r && !train.loading && (
            <>
              <div className="grid grid-cols-2 gap-3 md:grid-cols-3 2xl:grid-cols-6">
                <Stat label="Test accuracy" value={r.test_metrics.accuracy.toFixed(3)} sub={`${r.dataset.n_test} held-out samples`} />
                <Stat label="Train accuracy" value={r.train_metrics.accuracy.toFixed(3)} accent="violet" />
                <Stat label="Test F1 / AUC" value={`${r.test_metrics.f1.toFixed(3)} / ${fmt(r.test_metrics.roc_auc, 3)}`} accent="teal" />
                <Stat label="Training time" value={`${r.train_time_s.toFixed(2)} s`} accent="amber" sub="classical simulation" />
                <Stat label="Parameters" value={r.n_params} accent="violet" sub={r.model === "qkernel" ? "dual coefs + bias" : r.n_quantum_params ? `${r.n_quantum_params} quantum` : "trainable angles"} />
                <Stat label="Circuit evaluations" value={fmt(r.circuit_evaluations_train)} sub={r.hardware_equivalent_evaluations ? `HW est. ${fmt(r.hardware_equivalent_evaluations)}` : "training"} />
              </div>
              {r.experiment_id && <p className="text-xs text-emerald-400">Saved to lab notebook as experiment #{r.experiment_id}.</p>}
              {r.history && <Panel title="Learning curves"><LearningCurves h={r.history} /></Panel>}
              <div className="grid gap-5 2xl:grid-cols-2">
                {r.decision_boundary && r.points ? (
                  <Panel title="Decision function p(y=1 | x) in encoded feature space">
                    <DecisionBoundary b={r.decision_boundary} points={r.points} features={r.dataset.feature_names} />
                  </Panel>
                ) : r.kernel_matrix ? null : (
                  <Panel title="Decision boundary"><p className="text-sm text-slate-500">Shown for 2-dimensional (2-qubit) problems only.</p></Panel>
                )}
                {r.kernel_matrix && (
                  <Panel title={`Quantum kernel Gram matrix (train subset, sorted by class)`}>
                    <Plot height={340} data={[{ type: "heatmap", z: r.kernel_matrix, colorscale: [[0, "#04060b"], [0.5, "#6d28d9"], [1, "#22d3ee"]], zmin: 0, zmax: 1, colorbar: { thickness: 10 } }]}
                      layout={{ yaxis: { autorange: "reversed", showticklabels: false }, xaxis: { showticklabels: false } }} />
                    <p className="text-[11.5px] text-slate-500">Kernel–target alignment A = {r.kernel_target_alignment?.toFixed(4)} · {r.n_support_vectors} support vectors. Block structure indicates class separability in Hilbert space.</p>
                  </Panel>
                )}
                <Panel title="Confusion matrices">
                  <div className="grid gap-2 md:grid-cols-2">
                    <ConfusionMatrix cm={r.train_metrics.confusion_matrix} classes={r.dataset.class_names} title="Train" />
                    <ConfusionMatrix cm={r.test_metrics.confusion_matrix} classes={r.dataset.class_names} title="Test" />
                  </div>
                  <KV rows={[["Precision (test)", r.test_metrics.precision.toFixed(4)], ["Recall (test)", r.test_metrics.recall.toFixed(4)], ["Inference / sample", `${r.inference_time_per_sample_ms.toFixed(3)} ms`]]} />
                </Panel>
              </div>
              <div className="grid gap-5 2xl:grid-cols-[1.5fr_1fr]">
                <Panel title={`Circuit (${r.n_qubits} qubits${r.circuit.depth !== null ? `, depth ${r.circuit.depth}` : ""})`}>
                  {r.circuit.ops ? <CircuitDiagram ops={r.circuit.ops} nQubits={r.n_qubits} /> : <pre className="overflow-x-auto font-mono text-[11px] text-slate-300">{r.circuit.text_diagram}</pre>}
                  {r.model === "qkernel" && <p className="mt-2 text-[11.5px] text-slate-500">Feature map U_φ(x) shown; each kernel entry uses U_φ(x′)† U_φ(x) (twice the depth).</p>}
                </Panel>
                <Panel title="Data pipeline">
                  <KV rows={[["Dataset", r.dataset.name], ["Pipeline", r.dataset.pipeline], ["Train / test", `${r.dataset.n_train} / ${r.dataset.n_test}${r.dataset.train_subsampled ? " (subsampled)" : ""}`],
                    ["Class balance (train)", r.dataset.class_balance_train.join(" : ")], ["Original features", r.dataset.n_features_original],
                    ["PCA variance kept", r.dataset.pca_explained_variance === null ? "no PCA" : `${(r.dataset.pca_explained_variance * 100).toFixed(1)} %`]]} />
                </Panel>
              </div>
              <Note>{r.simulation_note} Accuracy on small benchmark datasets says nothing about quantum advantage; compare against classical baselines in <b>Classical vs Quantum</b>.</Note>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
