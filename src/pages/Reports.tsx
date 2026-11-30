import { FileDown, FileSpreadsheet, GitCompare, Pencil, Trash2, X } from "lucide-react";
import { useMemo, useState } from "react";
import { api, download } from "../api/client";
import type { Experiment } from "../api/types";
import { Plot, SERIES } from "../components/plots/Plot";
import { Empty, ErrorBanner, PageHeader, Panel, Select, Spinner } from "../components/ui";
import { useAction, useFetch } from "../hooks/useApi";
import { fmt, moduleLabel } from "../lib/format";

interface Compare { experiments: Experiment[]; metric_keys: string[]; table: { metric: string; values: unknown[] }[] }

export default function Reports() {
  const [module, setModule] = useState("");
  const list = useFetch(() => api.get<{ experiments: Experiment[] }>(`/api/experiments?limit=500${module ? `&module=${module}` : ""}`), [module]);
  const [sel, setSel] = useState<number[]>([]);
  const [detail, setDetail] = useState<Experiment | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const cmp = useAction((ids: number[]) => api.get<Compare>(`/api/experiments/compare?ids=${ids.join(",")}`));
  const exps = list.data?.experiments ?? [];
  const allSel = exps.length > 0 && exps.every((e) => sel.includes(e.id));

  const exportFile = async (kind: "csv" | "pdf") => {
    setErr(null); setBusy(kind);
    try { await download(`/api/reports/${kind}${sel.length ? `?ids=${sel.join(",")}` : ""}`, `qil-report.${kind}`); }
    catch (e) { setErr(e instanceof Error ? e.message : String(e)); }
    finally { setBusy(null); }
  };
  const remove = async (ids: number[]) => {
    if (!window.confirm(`Delete ${ids.length} experiment(s)? This cannot be undone.`)) return;
    try { for (const id of ids) await api.del(`/api/experiments/${id}`); setSel((s) => s.filter((x) => !ids.includes(x))); if (detail && ids.includes(detail.id)) setDetail(null); list.run(); }
    catch (e) { setErr(e instanceof Error ? e.message : String(e)); }
  };
  const open = async (id: number) => {
    try { setDetail(await api.get<Experiment>(`/api/experiments/${id}`)); } catch (e) { setErr(e instanceof Error ? e.message : String(e)); }
  };
  const edit = async (e: Experiment) => {
    const name = window.prompt("Name", e.name); if (name === null) return;
    const notes = window.prompt("Notes", e.notes ?? ""); if (notes === null) return;
    try { const u = await api.patch<Experiment>(`/api/experiments/${e.id}`, { name, notes }); setDetail(u); list.run(); }
    catch (er) { setErr(er instanceof Error ? er.message : String(er)); }
  };

  const numericRows = useMemo(() => (cmp.data?.table ?? []).filter((r) => r.values.some((v) => typeof v === "number")), [cmp.data]);
  const [metric, setMetric] = useState<string>("");
  const chosen = numericRows.find((r) => r.metric === metric) ?? numericRows[0];

  return (
    <div className="space-y-5">
      <PageHeader title="Research Reports" subtitle="Your lab notebook: every saved experiment with its parameters and computed metrics. Compare runs side by side and export CSV tables or a PDF report with figures regenerated from stored results.">
        <button className="btn-secondary" onClick={() => exportFile("csv")} disabled={!exps.length || !!busy}><FileSpreadsheet className="h-4 w-4" /> {busy === "csv" ? "Exporting…" : `CSV${sel.length ? ` (${sel.length})` : " (all)"}`}</button>
        <button className="btn-primary" onClick={() => exportFile("pdf")} disabled={!exps.length || !!busy}><FileDown className="h-4 w-4" /> {busy === "pdf" ? "Rendering…" : `PDF report${sel.length ? ` (${sel.length})` : " (latest 50)"}`}</button>
      </PageHeader>
      <ErrorBanner error={err ?? list.error} />
      <div className="grid gap-5 2xl:grid-cols-[1.3fr_1fr]">
        <Panel title={`Experiments (${exps.length})`} bodyClass="p-0" actions={<>
          <div className="w-48"><Select value={module} onChange={setModule} options={[{ value: "", label: "All modules" }, ...Object.entries(moduleLabel).map(([k, v]) => ({ value: k, label: v }))]} /></div>
          <button className="btn-secondary" disabled={sel.length < 2} onClick={() => cmp.run(sel)}><GitCompare className="h-4 w-4" /> Compare</button>
          <button className="btn-secondary" disabled={!sel.length} onClick={() => remove(sel)}><Trash2 className="h-4 w-4" /></button>
        </>}>
          {list.loading && !exps.length ? <div className="p-6"><Spinner /></div> : exps.length ? (
            <div className="max-h-[560px] overflow-auto">
              <table className="w-full text-[13px]">
                <thead className="sticky top-0 bg-ink-850 text-left text-[10.5px] uppercase tracking-wider text-slate-500">
                  <tr>
                    <th className="w-8 px-3 py-2"><input type="checkbox" className="accent-cyan-400" checked={allSel} onChange={() => setSel(allSel ? [] : exps.map((e) => e.id))} /></th>
                    <th className="py-2">ID</th><th>Name</th><th>Module</th><th>Key metric</th><th>Created</th>
                  </tr>
                </thead>
                <tbody>
                  {exps.map((e) => {
                    const key = Object.entries(e.metrics).find(([k, v]) => typeof v === "number" && /accuracy|S_measured|concurrence|ground|final_transmission|visibility|max_probability|mean_transmission|test_acc/.test(k));
                    return (
                      <tr key={e.id} onClick={() => open(e.id)} className={`cursor-pointer border-t border-white/[0.04] hover:bg-white/[0.02] ${detail?.id === e.id ? "bg-quantum-cyan/[0.06]" : ""}`}>
                        <td className="px-3" onClick={(ev) => ev.stopPropagation()}><input type="checkbox" className="accent-cyan-400" checked={sel.includes(e.id)} onChange={() => setSel((s) => (s.includes(e.id) ? s.filter((x) => x !== e.id) : [...s, e.id]))} /></td>
                        <td className="py-2 font-mono text-slate-500">#{e.id}</td>
                        <td className="max-w-[280px] truncate text-slate-200">{e.name}</td>
                        <td><span className="chip">{moduleLabel[e.module] ?? e.module}</span></td>
                        <td className="font-mono text-[12px] text-slate-300">{key ? `${key[0]} = ${fmt(key[1], 3)}` : "—"}</td>
                        <td className="whitespace-nowrap pr-3 text-[12px] text-slate-500">{new Date(e.created_at).toLocaleString()}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : <div className="p-4"><Empty>No saved experiments{module ? " for this module" : ""} yet.</Empty></div>}
        </Panel>

        <Panel title={detail ? `#${detail.id} — ${detail.name}` : "Experiment details"} actions={detail && <>
          <button className="btn-ghost p-1.5" onClick={() => edit(detail)} title="Rename / notes"><Pencil className="h-4 w-4" /></button>
          <button className="btn-ghost p-1.5" onClick={() => remove([detail.id])} title="Delete"><Trash2 className="h-4 w-4" /></button>
          <button className="btn-ghost p-1.5" onClick={() => setDetail(null)}><X className="h-4 w-4" /></button>
        </>}>
          {detail ? (
            <div className="space-y-4">
              <div className="flex flex-wrap gap-2"><span className="chip">{moduleLabel[detail.module]}</span><span className="chip">{new Date(detail.created_at).toLocaleString()}</span></div>
              {detail.notes && <p className="rounded-lg bg-white/[0.03] p-2 text-[13px] text-slate-300">{detail.notes}</p>}
              <div>
                <div className="label mb-1.5">Metrics</div>
                <dl className="grid grid-cols-[1fr_auto] gap-x-4 gap-y-1 text-[12.5px]">
                  {Object.entries(detail.metrics).map(([k, v]) => <div key={k} className="contents"><dt className="text-slate-400">{k}</dt><dd className="text-right font-mono text-slate-200">{fmt(v)}</dd></div>)}
                </dl>
              </div>
              <div>
                <div className="label mb-1.5">Parameters (reproducibility record)</div>
                <pre className="max-h-64 overflow-auto rounded-lg bg-ink-950 p-3 font-mono text-[11px] text-slate-300">{JSON.stringify(detail.params, null, 2)}</pre>
              </div>
            </div>
          ) : <Empty>Select an experiment to inspect its parameters and metrics.</Empty>}
        </Panel>
      </div>

      {(cmp.data || cmp.loading || cmp.error) && (
        <Panel title="Comparison" actions={<button className="btn-ghost p-1.5" onClick={() => cmp.setData(null)}><X className="h-4 w-4" /></button>}>
          <ErrorBanner error={cmp.error} />
          {cmp.loading && <Spinner />}
          {cmp.data && (
            <div className="grid gap-5 2xl:grid-cols-[1.4fr_1fr]">
              <div className="max-h-[420px] overflow-auto">
                <table className="w-full text-[12.5px]">
                  <thead className="sticky top-0 bg-ink-850 text-left text-[10.5px] uppercase tracking-wider text-slate-500">
                    <tr><th className="py-1.5 pr-3">Metric</th>{cmp.data.experiments.map((e) => <th key={e.id} className="pr-3" title={e.name}>#{e.id}</th>)}</tr>
                  </thead>
                  <tbody className="font-mono">
                    {cmp.data.table.map((r) => (
                      <tr key={r.metric} className="border-t border-white/[0.04]"><td className="py-1 pr-3 font-sans text-slate-400">{r.metric}</td>{r.values.map((v, i) => <td key={i} className="pr-3">{fmt(v)}</td>)}</tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {chosen && (
                <div>
                  <Select label="Chart metric" value={chosen.metric} onChange={setMetric} options={numericRows.map((r) => ({ value: r.metric, label: r.metric }))} />
                  <Plot height={280} data={[{ type: "bar", x: cmp.data.experiments.map((e) => `#${e.id}`), y: chosen.values.map((v) => (typeof v === "number" ? v : null)),
                    text: cmp.data.experiments.map((e) => e.name), marker: { color: cmp.data.experiments.map((_, i) => SERIES[i % SERIES.length]) }, hovertemplate: "%{text}<br>%{y:.5g}<extra></extra>" }]}
                    layout={{ yaxis: { title: chosen.metric }, xaxis: { type: "category" } }} />
                </div>
              )}
            </div>
          )}
        </Panel>
      )}
    </div>
  );
}
