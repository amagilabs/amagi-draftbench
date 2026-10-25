"""Turn sweep result files into a Markdown table, an HTML chart, and a draft recommendation per VRAM budget.

Reads both this tool's result files and the original draftbench files (which use `mean_tps`).
"""
from __future__ import annotations

import html
import json
import os

DEFAULT_BUDGETS = (8, 12, 16, 24)
MIN_GAIN = 1.05  # a draft has to beat the plain run by this much to be worth its VRAM; smaller gaps are noise
GIB = 1024 ** 3
OVERHEAD_GIB = 1.0  # KV cache + compute buffers at the default context, used only for file-size estimates


def load(paths) -> list:
    """[{'meta': {...}, 'rows': [...]}] for every readable results file."""
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        rows = [normalize(r) for r in data.get("results", []) if "error" not in r]
        meta = {k: v for k, v in data.items() if k != "results"}
        meta["file"] = os.path.basename(p)
        out.append({"meta": meta, "rows": rows})
    return out


def normalize(r: dict) -> dict:
    r = dict(r)
    if r.get("decode_tps") is None and r.get("mean_tps") is not None:  # draftbench (upstream) files
        r["decode_tps"] = r["mean_tps"]
    return r


def fill_speedup(rows: list) -> list:
    base = {r["target"]: r.get("decode_tps") for r in rows if r.get("draft") is None}
    for r in rows:
        b = base.get(r["target"])
        if r.get("draft") is None:
            r["speedup"] = 1.0
        elif r.get("speedup") is None and b and r.get("decode_tps"):
            r["speedup"] = round(r["decode_tps"] / b, 3)
    return rows


def vram_gib(r: dict):
    """(GiB, measured?) for one row: measured peak if the sweep sampled it, else a file-size estimate."""
    if r.get("vram_peak_mib"):
        return r["vram_peak_mib"] / 1024, True
    if r.get("target_bytes"):
        est = (r["target_bytes"] + (r.get("draft_bytes") or 0)) / GIB + OVERHEAD_GIB
        return est, False
    return None, False


def _f(v, fmt):
    return format(v, fmt) if isinstance(v, (int, float)) else "-"


def markdown(dataset: list) -> str:
    lines = []
    for d in dataset:
        m = d["meta"]
        rows = fill_speedup(d["rows"])
        if not rows:
            continue
        lines.append(f"### {m.get('name', m['file'])} ({m.get('hardware', 'unknown')}, {m.get('backend', 'llamacpp')})")
        lines.append("")
        has_power = any(r.get("tok_per_j") for r in rows)
        has_match = any(r.get("output_match") for r in rows)
        head = ["Target", "Draft", "tok/s", "Speedup", "Accepted"]
        if has_power:
            head += ["tok/J", "Watts"]
        head += ["VRAM GiB"]
        if has_match:
            head += ["Same output"]
        lines.append("| " + " | ".join(head) + " |")
        lines.append("|" + "|".join(["---"] * len(head)) + "|")
        for r in rows:
            g, measured = vram_gib(r)
            cells = [r["target"], r.get("draft") or "none (baseline)", _f(r.get("decode_tps"), ".1f"),
                     _f(r.get("speedup"), ".2f") + ("x" if r.get("speedup") else ""),
                     _f(r.get("acceptance_rate"), ".0%")]
            if has_power:
                cells += [_f(r.get("tok_per_j"), ".2f"), _f(r.get("mean_w"), ".0f")]
            cells += [(_f(g, ".1f") + ("" if measured else " est.")) if g else "-"]
            if has_match:
                cells += [r.get("output_match") or "-"]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def by_prompt(dataset: list) -> str:
    """Decode tok/s per prompt (mean over repeats), one table per results file. Shows where a draft helps:
    ngram drafting is fast on edits that repeat the input and does little on fresh text."""
    lines = []
    for d in dataset:
        rows = [r for r in d["rows"] if r.get("requests")]
        if not rows:
            continue
        pids = []
        for r in rows:
            for q in r["requests"]:
                if q.get("prompt_id") not in pids:
                    pids.append(q.get("prompt_id"))
        base = {}
        for r in rows:
            if r.get("draft") is None:
                base[r["target"]] = _per_prompt(r)
        m = d["meta"]
        lines.append(f"### {m.get('name', m['file'])}: tok/s per prompt")
        lines.append("")
        lines.append("| Target | Draft | " + " | ".join(str(p) for p in pids) + " |")
        lines.append("|" + "|".join(["---"] * (len(pids) + 2)) + "|")
        for r in rows:
            per = _per_prompt(r)
            b = base.get(r["target"], {})
            cells = []
            for p in pids:
                v = per.get(p)
                if v is None:
                    cells.append("-")
                elif r.get("draft") is not None and b.get(p):
                    cells.append(f"{v:.0f} ({v / b[p]:.1f}x)")
                else:
                    cells.append(f"{v:.0f}")
            lines.append(f"| {r['target']} | {r.get('draft') or 'none (baseline)'} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n" if lines else ""


def _per_prompt(r: dict) -> dict:
    vals = {}
    for q in r.get("requests", []):
        v = q.get("server_tps") or q.get("client_tps")
        if v:
            vals.setdefault(q.get("prompt_id"), []).append(v)
    return {k: sum(v) / len(v) for k, v in vals.items()}


def recommend(dataset: list, budgets=DEFAULT_BUDGETS, min_gain: float = MIN_GAIN) -> list:
    """For each VRAM budget and target: the fastest measured config that fits, or None.
    A draft only counts if it is at least `min_gain` times faster than the plain run.

    Returns [{'budget': 16, 'target': ..., 'pick': row|None, 'baseline': row, 'measured': bool}].
    """
    rows = []
    for d in dataset:
        rows += fill_speedup(d["rows"])
    targets = []
    for r in rows:
        if r["target"] not in targets:
            targets.append(r["target"])
    out = []
    for b in budgets:
        for t in targets:
            cands = [r for r in rows if r["target"] == t and r.get("decode_tps")]
            base = next((r for r in cands if r.get("draft") is None), None)
            fits = []
            for r in cands:
                g, measured = vram_gib(r)
                gain_ok = r.get("draft") is None or base is None or r["decode_tps"] >= base["decode_tps"] * min_gain
                if g is not None and g <= b and gain_ok:
                    fits.append((r, measured))
            if not fits:
                out.append({"budget": b, "target": t, "pick": None, "baseline": base, "measured": False,
                            "min_gain": min_gain})
                continue
            pick, measured = max(fits, key=lambda x: x[0]["decode_tps"])
            # n-gram wins depend on the reply repeating the prompt, so also name the best real draft model
            models = [r for r, _ in fits if r.get("draft") is not None and not is_ngram(r)]
            model_pick = max(models, key=lambda r: r["decode_tps"]) if models and is_ngram(pick) else None
            out.append({"budget": b, "target": t, "pick": pick, "baseline": base, "measured": measured,
                        "model_pick": model_pick, "min_gain": min_gain})
    return out


def is_ngram(r: dict) -> bool:
    return r.get("draft_kind") == "ngram" or str(r.get("spec_type") or "").startswith("ngram")


def _draft_line(p: dict, base, prefix: str) -> str:
    g, measured = vram_gib(p)
    tag = f"{g:.1f} GiB" + ("" if measured else " est.")
    sp = f"{p['speedup']:.2f}x" if p.get("speedup") else "?"
    acc = f", {p['acceptance_rate']:.0%} accepted" if p.get("acceptance_rate") is not None else ""
    if base:
        return f"{prefix}{p['draft']} -> {p['decode_tps']:.1f} tok/s ({sp} vs {base['decode_tps']:.1f} plain{acc}), {tag}"
    return f"{prefix}{p['draft']} -> {p['decode_tps']:.1f} tok/s, {tag}"


def recommend_text(recs: list) -> str:
    lines = []
    last = None
    ngram_seen = False
    for rec in recs:
        if rec["budget"] != last:
            last = rec["budget"]
            lines.append(f"\n{last:g} GB card:")
        p, base, t = rec["pick"], rec["baseline"], rec["target"]
        if p is None:
            lines.append(f"  {t}: does not fit")
            continue
        g, measured = vram_gib(p)
        tag = f"{g:.1f} GiB" + ("" if measured else " est.")
        if p.get("draft") is None:
            note = f"no draft that fits is at least {rec.get('min_gain', MIN_GAIN) - 1:.0%} faster; run it plain"
            lines.append(f"  {t}: skip drafts ({p['decode_tps']:.1f} tok/s, {tag}) -- {note}")
        else:
            lines.append(_draft_line(p, base, f"  {t}: draft "))
            if is_ngram(p):
                ngram_seen = True
                if rec.get("model_pick"):
                    lines.append(_draft_line(rec["model_pick"], base, "      best draft model: "))
    if ngram_seen:
        lines.append("\nn-gram drafting only pays off when the reply repeats text from the prompt (edits, "
                     "refactors). Check 'report --by-prompt' before relying on it.")
    return "\n".join(lines).lstrip("\n") + "\n"


def html_report(dataset: list) -> str:
    """Self-contained page: one grouped bar chart (speedup per draft, per target) per results file, via Plotly CDN."""
    blocks = []
    for i, d in enumerate(dataset):
        rows = fill_speedup(d["rows"])
        if not rows:
            continue
        m = d["meta"]
        drafts = []
        for r in rows:
            if r.get("draft") and r["draft"] not in drafts:
                drafts.append(r["draft"])
        targets = []
        for r in rows:
            if r["target"] not in targets:
                targets.append(r["target"])
        traces = []
        for t in targets:
            by = {r.get("draft"): r for r in rows if r["target"] == t}
            traces.append({
                "type": "bar", "name": t, "x": drafts,
                "y": [by[x].get("speedup") if x in by else None for x in drafts],
                "customdata": [[by[x].get("decode_tps"), by[x].get("acceptance_rate")] if x in by else [None, None]
                               for x in drafts],
                "hovertemplate": "%{x}<br>%{y:.2f}x, %{customdata[0]:.1f} tok/s, accepted %{customdata[1]:.0%}"
                                 "<extra>" + html.escape(t) + "</extra>",
            })
        layout = {"title": f"{m.get('name', m['file'])} ({m.get('hardware', '')})", "barmode": "group",
                  "yaxis": {"title": "speedup vs no draft"},
                  "shapes": [{"type": "line", "xref": "paper", "x0": 0, "x1": 1, "y0": 1, "y1": 1,
                              "line": {"dash": "dot", "color": "#888"}}],
                  "template": "plotly_white", "height": 460}
        blocks.append(f'<div id="c{i}"></div><script>Plotly.newPlot("c{i}", {json.dumps(traces)}, '
                      f'{json.dumps(layout)}, {{"responsive": true}});</script>')
    body = "\n".join(blocks) or "<p>No results.</p>"
    return ("<!doctype html><html><head><meta charset='utf-8'><title>amagi-draftbench results</title>"
            "<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script>"
            "<style>body{font-family:system-ui,sans-serif;max-width:1100px;margin:2em auto;padding:0 1em}</style>"
            "</head><body><h1>amagi-draftbench results</h1>\n" + body + "\n</body></html>\n")
