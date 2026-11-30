export type Complex = { re: number; im: number };

export interface Op {
  gate: string;
  targets: number[];
  controls?: number[];
  params?: number[];
  label?: string;
}

export interface GateInfo {
  name: string;
  label: string;
  n_targets: number;
  n_controls: number;
  n_params: number;
  param_names: string[];
  description: string;
}

export interface QubitInfo {
  qubit: number;
  bloch: [number, number, number];
  purity: number;
  entropy: number;
  p1: number;
}

export interface Amplitude {
  basis: string;
  re: number;
  im: number;
  magnitude: number;
  phase: number;
  probability: number;
}

export interface CircuitResult {
  n_qubits: number;
  ops: Op[];
  depth: number;
  gate_counts: Record<string, number>;
  measured_qubits: number[];
  implicit_measurement: boolean;
  shots: number;
  counts: Record<string, number>;
  sampling_method: string;
  norm_deviation: number;
  statevector: { re: number[]; im: number[] };
  probabilities: number[];
  amplitudes: Amplitude[];
  qubits: QubitInfo[];
  norm: number;
  steps: { index: number; op: Op | null; probabilities: number[]; statevector: { re: number[]; im: number[] }; bloch: [number, number, number][] }[];
}

export interface Experiment {
  id: number;
  module: string;
  name: string;
  created_at: string;
  params: Record<string, unknown>;
  metrics: Record<string, unknown>;
  notes: string;
  tags: string[];
  results?: Record<string, unknown>;
}

export interface Settings {
  default_shots: number;
  default_seed: number;
  auto_save_ml: boolean;
  max_qubits_builder: number;
  plot_precision: number;
}

export interface History {
  epoch: number[];
  loss: number[];
  train_accuracy: number[];
  val_accuracy: number[];
  val_loss?: number[];
}

export interface Metrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc?: number;
  confusion_matrix: number[][];
  n_samples: number;
}
