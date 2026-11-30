import { AlertTriangle, Check, Info, Loader2, Save } from "lucide-react";
import { ReactNode, useState } from "react";
import { api } from "../../api/client";

export function Panel({ title, actions, children, className = "", bodyClass = "p-4" }: {
  title?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string; bodyClass?: string;
}) {
  return (
    <section className={`panel fade-in ${className}`}>
      {(title || actions) && (
        <header className="panel-header">
          <h3 className="panel-title">{title}</h3>
          <div className="flex items-center gap-2">{actions}</div>
        </header>
      )}
      <div className={bodyClass}>{children}</div>
    </section>
  );
}

export function PageHeader({ title, subtitle, children }: { title: string; subtitle?: ReactNode; children?: ReactNode }) {
  return (
    <div className="mb-5 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-white">{title}</h1>
        {subtitle && <p className="mt-1 max-w-3xl text-sm text-slate-400">{subtitle}</p>}
      </div>
      <div className="flex items-center gap-2">{children}</div>
    </div>
  );
}

export function NumberField({ label, value, onChange, min, max, step = 0.01, unit, slider = true, hint }: {
  label: string; value: number; onChange: (v: number) => void; min: number; max: number; step?: number;
  unit?: string; slider?: boolean; hint?: string;
}) {
  const [text, setText] = useState<string | null>(null);
  const invalid = text !== null && (isNaN(Number(text)) || Number(text) < min || Number(text) > max);
  return (
    <label className="block space-y-1.5">
      <div className="flex items-baseline justify-between gap-2">
        <span className="label" title={hint}>{label}</span>
        <div className="flex items-center gap-1">
          <input
            className={`input w-24 py-0.5 text-right mono text-xs ${invalid ? "border-rose-500/70" : ""}`}
            value={text ?? String(value)}
            onChange={(e) => {
              setText(e.target.value);
              const v = Number(e.target.value);
              if (e.target.value.trim() !== "" && !isNaN(v) && v >= min && v <= max) onChange(v);
            }}
            onBlur={() => setText(null)}
            inputMode="decimal"
          />
          {unit && <span className="w-10 text-[11px] text-slate-500">{unit}</span>}
        </div>
      </div>
      {slider && (
        <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => { setText(null); onChange(Number(e.target.value)); }} />
      )}
      {invalid && <p className="text-[11px] text-rose-400">Enter a number in [{min}, {max}]</p>}
    </label>
  );
}

export function Select<T extends string | number>({ label, value, onChange, options }: {
  label?: string; value: T; onChange: (v: T) => void; options: { value: T; label: string }[];
}) {
  return (
    <label className="block space-y-1.5">
      {label && <span className="label">{label}</span>}
      <select
        className="input"
        value={String(value)}
        onChange={(e) => {
          const o = options.find((o) => String(o.value) === e.target.value);
          if (o) onChange(o.value);
        }}
      >
        {options.map((o) => <option key={String(o.value)} value={String(o.value)}>{o.label}</option>)}
      </select>
    </label>
  );
}

export function Toggle({ label, checked, onChange }: { label: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="flex cursor-pointer items-center justify-between gap-3">
      <span className="text-sm text-slate-300">{label}</span>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={`relative h-5 w-9 rounded-full transition ${checked ? "bg-quantum-cyan/80" : "bg-white/10"}`}
      >
        <span className={`absolute top-0.5 h-4 w-4 rounded-full bg-white transition ${checked ? "left-[18px]" : "left-0.5"}`} />
      </button>
    </label>
  );
}

export function Tabs<T extends string>({ tabs, value, onChange }: { tabs: { id: T; label: string }[]; value: T; onChange: (t: T) => void }) {
  return (
    <div className="inline-flex rounded-lg border border-white/10 bg-ink-900/80 p-0.5">
      {tabs.map((t) => (
        <button
          key={t.id}
          onClick={() => onChange(t.id)}
          className={`rounded-md px-3 py-1.5 text-[13px] font-medium transition ${value === t.id ? "bg-white/10 text-white shadow-sm" : "text-slate-400 hover:text-slate-200"}`}
        >
          {t.label}
        </button>
      ))}
    </div>
  );
}

export function Stat({ label, value, sub, accent = "cyan" }: { label: string; value: ReactNode; sub?: ReactNode; accent?: "cyan" | "violet" | "teal" | "amber" | "rose" }) {
  const color = { cyan: "text-quantum-cyan", violet: "text-quantum-violet", teal: "text-quantum-teal", amber: "text-quantum-amber", rose: "text-quantum-rose" }[accent];
  return (
    <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2.5">
      <div className="label">{label}</div>
      <div className={`mt-1 font-mono text-lg font-medium ${color}`}>{value}</div>
      {sub && <div className="mt-0.5 text-[11px] text-slate-500">{sub}</div>}
    </div>
  );
}

export function ErrorBanner({ error }: { error: string | null }) {
  if (!error) return null;
  return (
    <div className="flex items-start gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-sm text-rose-200">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
      <span>{error}</span>
    </div>
  );
}

export function Note({ children }: { children: ReactNode }) {
  return (
    <div className="flex items-start gap-2 rounded-lg border border-quantum-cyan/15 bg-quantum-cyan/[0.04] px-3 py-2 text-[12.5px] leading-relaxed text-slate-300">
      <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-quantum-cyan" />
      <div>{children}</div>
    </div>
  );
}

export function Spinner({ label }: { label?: string }) {
  return (
    <span className="inline-flex items-center gap-2 text-sm text-slate-400">
      <Loader2 className="h-4 w-4 animate-spin text-quantum-cyan" /> {label}
    </span>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="grid h-full min-h-[160px] place-items-center rounded-lg border border-dashed border-white/10 p-6 text-center text-sm text-slate-500">{children}</div>;
}

/** Persist a module result to the lab notebook (SQLite) via POST /api/experiments. */
export function SaveButton({ module, params, result, defaultName, disabled }: {
  module: string; params: unknown; result: unknown; defaultName: string; disabled?: boolean;
}) {
  const [state, setState] = useState<"idle" | "saving" | "saved" | "error">("idle");
  const [msg, setMsg] = useState("");
  const save = async () => {
    const name = window.prompt("Experiment name", defaultName);
    if (name === null) return;
    setState("saving");
    try {
      const r = await api.post<{ id: number }>("/api/experiments", { module, name, params, result });
      setState("saved");
      setMsg(`Saved as #${r.id}`);
      setTimeout(() => setState("idle"), 2500);
    } catch (e) {
      setState("error");
      setMsg(e instanceof Error ? e.message : String(e));
    }
  };
  return (
    <span className="inline-flex items-center gap-2">
      <button className="btn-secondary" onClick={save} disabled={disabled || !result || state === "saving"} title="Save to lab notebook">
        {state === "saved" ? <Check className="h-4 w-4 text-emerald-400" /> : <Save className="h-4 w-4" />}
        {state === "saving" ? "Saving…" : "Save experiment"}
      </button>
      {state === "saved" && <span className="text-xs text-emerald-400">{msg}</span>}
      {state === "error" && <span className="text-xs text-rose-400">{msg}</span>}
    </span>
  );
}

export function KV({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-[13px]">
      {rows.map(([k, v]) => (
        <div key={k} className="contents">
          <dt className="text-slate-400">{k}</dt>
          <dd className="text-right font-mono text-slate-200">{v}</dd>
        </div>
      ))}
    </dl>
  );
}
