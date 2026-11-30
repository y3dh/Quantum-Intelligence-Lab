"""CSV and PDF report generation for stored experiments (Matplotlib, Agg backend)."""
from __future__ import annotations

import csv
import io
import json
import textwrap
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

CYAN, VIOLET, GREY = "#0e7490", "#6d28d9", "#64748b"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def experiments_csv(exps: list[dict]) -> str:
    metric_keys: list[str] = []
    param_keys: list[str] = []
    for e in exps:
        for k in e["metrics"]:
            if k not in metric_keys:
                metric_keys.append(k)
        for k in _flatten(e["params"]):
            if k not in param_keys:
                param_keys.append(k)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "module", "name", "created_at", *[f"metric.{k}" for k in metric_keys],
                *[f"param.{k}" for k in param_keys], "notes"])
    for e in exps:
        fp = _flatten(e["params"])
        w.writerow([e["id"], e["module"], e["name"], e["created_at"],
                    *[_cell(e["metrics"].get(k)) for k in metric_keys],
                    *[_cell(fp.get(k)) for k in param_keys], e.get("notes", "")])
    return buf.getvalue()


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, (list, dict)):
        return json.dumps(v)
    return v


# ---------------------------------------------------------------------- PDF
def experiments_pdf(exps: list[dict], title: str = "Quantum Intelligence Lab — Experiment Report") -> bytes:
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        _title_page(pdf, exps, title)
        if len(exps) > 1:
            _comparison_page(pdf, exps)
        for e in exps:
            _experiment_page(pdf, e)
        info = pdf.infodict()
        info["Title"] = title
        info["Creator"] = "Quantum Intelligence Lab"
    return buf.getvalue()


def _text_page(pdf, lines: list[str], heading: str):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.95, heading, fontsize=15, weight="bold", color="#0f172a")
    y = 0.91
    for line in lines:
        for chunk in textwrap.wrap(line, 105) or [""]:
            fig.text(0.08, y, chunk, fontsize=8.5, family="monospace", color="#1e293b")
            y -= 0.017
            if y < 0.05:
                pdf.savefig(fig); plt.close(fig)
                fig = plt.figure(figsize=(8.27, 11.69)); y = 0.95
    pdf.savefig(fig)
    plt.close(fig)


def _title_page(pdf, exps, title):
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [f"Generated: {now}", f"Experiments: {len(exps)}", "",
             "All results were produced by numerical simulation on classical hardware.",
             "Quantum circuits are simulated exactly (state vector) unless a finite shot count is stated.",
             "No result in this report constitutes evidence of quantum computational advantage.", "",
             "Contents:"]
    lines += [f"  #{e['id']:<5} {e['module']:<14} {e['name'][:60]}  ({e['created_at']})" for e in exps]
    _text_page(pdf, lines, title)


def _comparison_page(pdf, exps):
    keys: list[str] = []
    for e in exps:
        for k, v in e["metrics"].items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in keys:
                keys.append(k)
    lines = ["Numeric metrics side by side (blank = not applicable):", ""]
    header = f"{'metric':<38}" + "".join(f"#{e['id']:<13}" for e in exps[:6])
    lines.append(header)
    lines.append("-" * len(header))
    for k in keys:
        row = f"{k[:37]:<38}"
        for e in exps[:6]:
            v = e["metrics"].get(k)
            row += f"{(f'{v:.5g}' if isinstance(v, (int, float)) and v is not None else ''):<14}"
        lines.append(row)
    if len(exps) > 6:
        lines.append(f"(showing first 6 of {len(exps)} experiments; see CSV export for all)")
    _text_page(pdf, lines, "Experiment comparison")


def _experiment_page(pdf, e: dict):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.95, f"#{e['id']}  {e['name']}", fontsize=13, weight="bold")
    fig.text(0.08, 0.93, f"module: {e['module']}    created: {e['created_at']}", fontsize=8.5, color=GREY)
    y = 0.90
    fig.text(0.08, y, "Metrics", fontsize=10, weight="bold"); y -= 0.018
    for k, v in list(e["metrics"].items())[:18]:
        fig.text(0.10, y, f"{k}: {_cell(v)}", fontsize=8, family="monospace"); y -= 0.015
    y -= 0.008
    fig.text(0.08, y, "Parameters", fontsize=10, weight="bold"); y -= 0.018
    for k, v in list(_flatten(e["params"]).items())[:14]:
        fig.text(0.10, y, f"{k}: {str(_cell(v))[:80]}", fontsize=8, family="monospace"); y -= 0.015
    if e.get("notes"):
        y -= 0.008
        fig.text(0.08, y, "Notes: " + e["notes"][:300], fontsize=8, wrap=True)
    ax_area = [0.1, 0.07, 0.82, min(0.38, y - 0.12)]
    try:
        _draw(fig, ax_area, e["module"], e.get("results", {}))
    except Exception as exc:  # a broken figure must not break the whole report
        fig.text(0.1, 0.2, f"(figure unavailable: {exc})", fontsize=8, color="red")
    pdf.savefig(fig)
    plt.close(fig)


def _draw(fig, area, module: str, r: dict):
    if module in ("simulator", "circuit"):
        ax = fig.add_axes(area)
        counts = r.get("counts") or {}
        if counts:
            ks = sorted(counts)
            ax.bar(ks, [counts[k] for k in ks], color=CYAN)
            ax.set_ylabel("counts"); ax.set_title("Measurement outcomes")
            ax.tick_params(axis="x", rotation=90)
        elif r.get("probabilities"):
            p = r["probabilities"]; n = r["n_qubits"]
            ax.bar([format(i, f"0{n}b") for i in range(len(p))], p, color=CYAN)
            ax.set_ylabel("probability")
    elif module == "mechanics":
        ax = fig.add_axes(area)
        x = np.array(r["x"]); V = np.array(r["potential"])
        E = r["energies"]
        span = (max(E) - min(E)) or 1.0
        ax.plot(x, V, color="#0f172a", lw=1.2, label="V(x)")
        for i, (e, d) in enumerate(zip(E, r["densities"])):
            d = np.array(d)
            ax.plot(x, e + d / (d.max() or 1) * span * 0.35, color=plt.cm.viridis(i / max(1, len(r["densities"]))), lw=1)
            ax.axhline(e, color=GREY, lw=0.4, ls=":")
        lo, hi = min(min(E), V.min()) - 0.1 * span, max(E) + 0.6 * span
        ax.set_ylim(lo, hi); ax.set_xlabel("x (nm)"); ax.set_ylabel("energy (eV)")
        ax.set_title("Potential, energy levels and |ψ_n|² (scaled)")
    elif module == "tunneling":
        ax = fig.add_axes(area)
        if "times_fs" in r:
            ax.plot(r["times_fs"], r["transmitted"], color=CYAN, label="transmitted")
            ax.plot(r["times_fs"], r["reflected"], color=VIOLET, label="reflected")
            ax.set_xlabel("t (fs)"); ax.set_ylabel("probability"); ax.legend()
        else:
            ax.plot(r["energies"], r["transmission"], color=CYAN)
            ax.set_xlabel("E (eV)"); ax.set_ylabel("T(E)"); ax.set_ylim(0, 1.05)
    elif module == "wave_particle":
        ax = fig.add_axes(area)
        h = r["histogram"]; edges = np.array(h["edges"])
        ax.bar(edges[:-1], h["counts"], width=np.diff(edges), align="edge", color=CYAN, alpha=0.6, label="detections")
        ax2 = ax.twinx(); ax2.plot(r["y"], r["intensity"], color=VIOLET, lw=1, label="|ψ|²")
        ax.set_xlabel("screen position (nm)"); ax.set_ylabel("counts")
    elif module == "entanglement":
        ax = fig.add_axes([area[0], area[1], area[2] * 0.5, area[3]])
        re = np.array(r["density_matrix"]["re"])
        im = ax.imshow(re, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
        lbl = ["00", "01", "10", "11"]
        ax.set_xticks(range(4), lbl); ax.set_yticks(range(4), lbl); ax.set_title("Re ρ")
        fig.colorbar(im, ax=ax, shrink=0.7)
    elif module == "chsh":
        ax = fig.add_axes(area)
        names = ["theory", "sampled", "lhv"]
        vals = [r["theory"]["S"], r["sampled"]["S"], r["lhv"]["S"]]
        err = [0, r["sampled"].get("S_std_error", 0), 0]
        ax.bar(names, vals, yerr=err, color=[CYAN, VIOLET, GREY], capsize=4)
        ax.axhline(2, color="red", ls="--", lw=1, label="classical bound 2")
        ax.axhline(2 * np.sqrt(2), color="black", ls=":", lw=1, label="Tsirelson 2√2")
        ax.set_ylabel("S"); ax.legend()
    elif module == "qml":
        h = r.get("history")
        if h and h.get("loss"):
            ax = fig.add_axes([area[0], area[1], area[2] * 0.55, area[3]])
            ax.plot(h["epoch"], h["loss"], color=CYAN, label="train loss")
            if h.get("val_loss"):
                ax.plot(h["epoch"], h["val_loss"], color=VIOLET, label="test loss")
            ax.set_xlabel("epoch"); ax.legend(); ax.set_title("Learning curve")
        cm = np.array(r["confusion_matrix"])
        ax2 = fig.add_axes([area[0] + area[2] * 0.65, area[1], area[2] * 0.35, area[3] * 0.6])
        ax2.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax2.text(j, i, str(v), ha="center", va="center")
        ax2.set_xlabel("predicted"); ax2.set_ylabel("true"); ax2.set_title("Confusion (test)")
    elif module == "benchmark":
        ax = fig.add_axes(area)
        s = r["summary"]
        labels = [row["model"] for row in s]
        means = [row["test_accuracy"]["mean"] for row in s]
        stds = [row["test_accuracy"]["std"] or 0 for row in s]
        colors = [VIOLET if row["family"] == "quantum" else CYAN for row in s]
        ax.bar(labels, means, yerr=stds, color=colors, capsize=4)
        ax.set_ylim(0, 1.05); ax.set_ylabel("test accuracy (mean ± std)")
        ax.set_title("Quantum (violet) vs classical (cyan)")
