import { RotateCcw, Save } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { Settings } from "../api/types";
import { ErrorBanner, KV, NumberField, Note, PageHeader, Panel, Toggle } from "../components/ui";
import { useFetch } from "../hooks/useApi";
import { useSettings } from "../lib/settings";

export default function SettingsPage() {
  const { settings, reload } = useSettings();
  const [form, setForm] = useState<Settings>(settings);
  const [status, setStatus] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const info = useFetch(() => api.get<{ libraries: Record<string, string | null>; python: string; conventions: { qubit_ordering: string; physics_units: Record<string, string> } }>("/api/info"));
  useEffect(() => setForm(settings), [settings]);
  const set = <K extends keyof Settings>(k: K, v: Settings[K]) => setForm((f) => ({ ...f, [k]: v }));

  const save = async () => {
    setErr(null);
    try { await api.put("/api/settings", form); reload(); setStatus("Saved."); setTimeout(() => setStatus(null), 2000); }
    catch (e) { setErr(e instanceof Error ? e.message : String(e)); }
  };
  const reset = async () => {
    if (!window.confirm("Reset all settings to defaults?")) return;
    try { await api.post("/api/settings/reset"); reload(); setStatus("Defaults restored."); } catch (e) { setErr(e instanceof Error ? e.message : String(e)); }
  };

  return (
    <div className="space-y-5">
      <PageHeader title="Settings" subtitle="Defaults stored in the backend SQLite database and applied across modules.">
        <button className="btn-secondary" onClick={reset}><RotateCcw className="h-4 w-4" /> Defaults</button>
        <button className="btn-primary" onClick={save}><Save className="h-4 w-4" /> Save settings</button>
      </PageHeader>
      <ErrorBanner error={err} />
      {status && <p className="text-sm text-emerald-400">{status}</p>}
      <div className="grid gap-5 lg:grid-cols-2">
        <Panel title="Simulation defaults">
          <div className="space-y-4">
            <NumberField label="Default shots" value={form.default_shots} onChange={(v) => set("default_shots", Math.round(v))} min={1} max={100000} step={1} slider={false} />
            <NumberField label="Default random seed" value={form.default_seed} onChange={(v) => set("default_seed", Math.round(v))} min={0} max={2147483647} step={1} slider={false} />
            <NumberField label="Max qubits in circuit builder" value={form.max_qubits_builder} onChange={(v) => set("max_qubits_builder", Math.round(v))} min={2} max={12} step={1} />
            <NumberField label="Displayed precision (digits)" value={form.plot_precision} onChange={(v) => set("plot_precision", Math.round(v))} min={1} max={10} step={1} />
            <Toggle label="Auto-save ML training and benchmark runs" checked={form.auto_save_ml} onChange={(v) => set("auto_save_ml", v)} />
          </div>
        </Panel>
        <Panel title="Environment & conventions">
          {info.data ? (
            <div className="space-y-4">
              <KV rows={[["Python", info.data.python], ...Object.entries(info.data.libraries).map(([k, v]) => [k, v ?? "not installed"] as [string, string])]} />
              <div className="space-y-1 text-[12.5px] text-slate-400">
                <div><span className="text-slate-300">Qubit ordering:</span> {info.data.conventions.qubit_ordering}</div>
                <div><span className="text-slate-300">Units:</span> {Object.entries(info.data.conventions.physics_units).map(([k, v]) => `${k}: ${v}`).join(" · ")}</div>
              </div>
            </div>
          ) : <ErrorBanner error={info.error} />}
        </Panel>
      </div>
      <Note>A state vector of n qubits needs 2ⁿ complex amplitudes (16·2ⁿ bytes). The builder limit protects the browser and server; the engine itself supports up to 16 qubits.</Note>
    </div>
  );
}
