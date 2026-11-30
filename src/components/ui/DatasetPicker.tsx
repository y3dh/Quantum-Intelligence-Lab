import { Trash2, Upload } from "lucide-react";
import { useRef, useState } from "react";
import { api } from "../../api/client";
import { useFetch } from "../../hooks/useApi";
import { ErrorBanner, NumberField, Select } from "./index";

export interface DatasetSource {
  type: "builtin" | "upload";
  name?: string;
  n_samples?: number;
  dataset_id?: number;
  label_column?: string;
  feature_columns?: string[];
}
interface Col { name: string; dtype: string; numeric: boolean; n_unique: number; n_missing: number }
interface Upload { id: number; name: string; n_rows: number; columns: Col[]; created_at: string }

/** Built-in dataset or uploaded CSV (with label / feature column selection). */
export function DatasetPicker({ value, onChange }: { value: DatasetSource; onChange: (v: DatasetSource) => void }) {
  const list = useFetch(() => api.get<{ builtin: { name: string; description: string }[]; uploads: Upload[] }>("/api/qml/datasets"));
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const uploads = list.data?.uploads ?? [];
  const current = uploads.find((u) => u.id === value.dataset_id);

  const choose = (u: Upload) => {
    const label = [...u.columns].reverse().find((c) => c.n_unique === 2)?.name ?? u.columns[u.columns.length - 1].name;
    onChange({ type: "upload", dataset_id: u.id, label_column: label, feature_columns: u.columns.filter((c) => c.numeric && c.name !== label).map((c) => c.name) });
  };

  const upload = async (f: File) => {
    setBusy(true); setErr(null);
    try {
      const r = await api.upload<Upload>("/api/qml/datasets/upload", f);
      await list.run();
      choose(r);
    } catch (e) { setErr(e instanceof Error ? e.message : String(e)); }
    finally { setBusy(false); if (fileRef.current) fileRef.current.value = ""; }
  };

  const remove = async (id: number) => {
    if (!window.confirm("Delete this uploaded dataset?")) return;
    try { await api.del(`/api/qml/datasets/uploads/${id}`); await list.run(); onChange({ type: "builtin", name: "moons", n_samples: 200 }); }
    catch (e) { setErr(e instanceof Error ? e.message : String(e)); }
  };

  return (
    <div className="space-y-3">
      <div className="inline-flex w-full rounded-lg border border-white/10 bg-ink-900 p-0.5">
        {(["builtin", "upload"] as const).map((t) => (
          <button key={t} onClick={() => (t === "builtin" ? onChange({ type: "builtin", name: "moons", n_samples: 200 }) : uploads[0] ? choose(uploads[0]) : onChange({ type: "upload" }))}
            className={`flex-1 rounded-md px-2 py-1 text-xs ${value.type === t ? "bg-white/10 text-white" : "text-slate-400"}`}>{t === "builtin" ? "Built-in" : "Uploaded CSV"}</button>
        ))}
      </div>
      {value.type === "builtin" ? (
        <>
          <Select label="Dataset" value={value.name ?? "moons"} onChange={(name) => onChange({ ...value, name })}
            options={(list.data?.builtin ?? [{ name: "moons", description: "" }]).map((b) => ({ value: b.name, label: b.name }))} />
          <p className="text-[11px] text-slate-500">{list.data?.builtin.find((b) => b.name === value.name)?.description}</p>
          {!["iris_binary", "breast_cancer"].includes(value.name ?? "") && (
            <NumberField label="Samples" value={value.n_samples ?? 200} onChange={(v) => onChange({ ...value, n_samples: Math.round(v) })} min={40} max={2000} step={10} />
          )}
        </>
      ) : (
        <>
          <input ref={fileRef} type="file" accept=".csv,text/csv" className="hidden" onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])} />
          <button className="btn-secondary w-full" onClick={() => fileRef.current?.click()} disabled={busy}><Upload className="h-4 w-4" /> {busy ? "Uploading…" : "Upload CSV (≤ 5 MB)"}</button>
          {uploads.length > 0 && (
            <div className="flex items-end gap-2">
              <div className="flex-1">
                <Select label="Dataset" value={value.dataset_id ?? uploads[0].id} onChange={(id) => { const u = uploads.find((x) => x.id === id); if (u) choose(u); }}
                  options={uploads.map((u) => ({ value: u.id, label: `${u.name} (${u.n_rows} rows)` }))} />
              </div>
              {value.dataset_id && <button className="btn-ghost p-2" title="Delete dataset" onClick={() => remove(value.dataset_id!)}><Trash2 className="h-4 w-4" /></button>}
            </div>
          )}
          {current && (
            <>
              <Select label="Label column (binary)" value={value.label_column ?? ""} onChange={(label_column) => onChange({ ...value, label_column, feature_columns: (value.feature_columns ?? []).filter((c) => c !== label_column) })}
                options={current.columns.map((c) => ({ value: c.name, label: `${c.name} (${c.n_unique} unique)` }))} />
              <div>
                <span className="label">Feature columns</span>
                <div className="mt-1.5 flex max-h-36 flex-wrap gap-1 overflow-y-auto">
                  {current.columns.filter((c) => c.name !== value.label_column).map((c) => {
                    const on = value.feature_columns?.includes(c.name);
                    return (
                      <button key={c.name} disabled={!c.numeric} title={c.numeric ? c.dtype : "non-numeric column"}
                        onClick={() => onChange({ ...value, feature_columns: on ? value.feature_columns!.filter((x) => x !== c.name) : [...(value.feature_columns ?? []), c.name] })}
                        className={`rounded px-1.5 py-0.5 font-mono text-[11px] disabled:opacity-30 ${on ? "bg-quantum-cyan/20 text-quantum-cyan" : "bg-white/5 text-slate-400"}`}>{c.name}</button>
                    );
                  })}
                </div>
              </div>
            </>
          )}
          {!uploads.length && <p className="text-[11px] text-slate-500">CSV with a header row, numeric feature columns and one binary label column. Rows with missing values are dropped. Sample files are in <span className="font-mono">datasets/samples/</span>.</p>}
        </>
      )}
      <ErrorBanner error={err ?? list.error} />
    </div>
  );
}
