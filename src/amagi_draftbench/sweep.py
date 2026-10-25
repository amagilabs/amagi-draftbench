"""Run every target x draft combination from a config file, one server start per combination.

Based on sweep.py from draftbench by Alex Ziskind (MIT). Each target gets a no-draft baseline first, then one
run per draft (a draft GGUF, or n-gram lookup with no draft model). Everything else stays identical, so each row
differs from its baseline in one thing. Results are saved after every run, and a re-run skips finished rows.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone

from . import __version__, bench, power, prompts as prompt_sets, servers

SECRET_SETTINGS = ("llama_bin", "vllm_bin", "server_cmd", "server_cmd_draft", "api_key")


class ConfigError(ValueError):
    pass


def load_config(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
    except FileNotFoundError:
        raise ConfigError(f"config not found: {path}") from None
    except json.JSONDecodeError as e:
        raise ConfigError(f"{path}: invalid JSON at line {e.lineno} col {e.colno}: {e.msg}") from None
    return validate_config(cfg, path)


def validate_config(cfg: dict, where: str = "config") -> dict:
    if not isinstance(cfg, dict):
        raise ConfigError(f"{where}: top level must be an object")
    targets = cfg.get("targets")
    if not isinstance(targets, list) or not targets:
        raise ConfigError(f"{where}: 'targets' must be a non-empty list")
    labels = set()
    for i, t in enumerate(targets):
        if not isinstance(t, dict) or not (t.get("path") or t.get("model")):
            raise ConfigError(f"{where}: targets[{i}] needs a 'path' (GGUF) or 'model' (vLLM id)")
        t.setdefault("label", os.path.basename(str(t.get("path") or t.get("model"))))
        if t["label"] in labels:
            raise ConfigError(f"{where}: duplicate target label {t['label']!r}")
        labels.add(t["label"])
    drafts = cfg.get("drafts", [])
    if not isinstance(drafts, list):
        raise ConfigError(f"{where}: 'drafts' must be a list")
    seen = set()
    parsed = []
    for i, d in enumerate(drafts):
        try:
            dr = servers.Draft.from_config(d)
        except ValueError as e:
            raise ConfigError(f"{where}: drafts[{i}]: {e}") from None
        if dr.label in seen:
            raise ConfigError(f"{where}: duplicate draft label {dr.label!r}")
        seen.add(dr.label)
        parsed.append(dr)
    cfg["_drafts"] = parsed
    settings = cfg.setdefault("settings", {})
    if not isinstance(settings, dict):
        raise ConfigError(f"{where}: 'settings' must be an object")
    backend = cfg.get("backend", "llamacpp")
    if str(backend).replace("-", "").replace("_", "").lower() not in ("llamacpp", "llama", "vllm", "command"):
        raise ConfigError(f"{where}: backend {backend!r} is not llamacpp, vllm or command")
    if not isinstance(settings.get("extra_body", {}), dict):
        raise ConfigError(f"{where}: settings.extra_body must be an object")
    try:
        prompt_sets.get(settings.get("prompts", "all"))
    except ValueError as e:
        raise ConfigError(f"{where}: {e}") from None
    cfg.setdefault("name", os.path.splitext(os.path.basename(where))[0])
    return cfg


def plan(cfg: dict) -> list:
    """[(target_dict, Draft)] in run order: baseline then each draft, per target."""
    out = []
    for t in cfg["targets"]:
        out.append((t, servers.Draft()))
        for d in cfg["_drafts"]:
            out.append((t, d))
    return out


def text_hash(text: str) -> str:
    return hashlib.blake2s(text.encode("utf-8"), digest_size=6).hexdigest() if text else ""


def public_settings(settings: dict) -> dict:
    """Settings as written to the results file: no binary paths or commands (they can name local dirs/hosts)."""
    return {k: v for k, v in settings.items() if k not in SECRET_SETTINGS}


def file_size(path) -> int | None:
    try:
        return os.path.getsize(path) if path and os.path.isfile(path) else None
    except OSError:
        return None


def default_results_path(cfg: dict, out_dir: str = "results") -> str:
    parts = [cfg.get("hardware"), cfg.get("backend", "llamacpp"), cfg.get("name")]
    stem = "_".join(str(p) for p in parts if p).replace(" ", "-").replace("/", "-")
    return os.path.join(out_dir, f"{stem}.json")


def load_results(path: str) -> list:
    if not os.path.isfile(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return []
    return [r for r in data.get("results", []) if "error" not in r]


def save_results(results: list, cfg: dict, path: str) -> None:
    data = {
        "tool": f"amagi-draftbench {__version__}",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "name": cfg.get("name", "unnamed"),
        "hardware": cfg.get("hardware", "unknown"),
        "backend": cfg.get("backend", "llamacpp"),
        "model_family": cfg.get("model_family", ""),
        "settings": public_settings(cfg.get("settings", {})),
        "results": results,
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def compare_outputs(rows: list, base_rows: list) -> str | None:
    """'k/n' requests whose greedy output matches the baseline's for the same prompt and repeat."""
    base = {(r["prompt_id"], r["rep"]): r.get("text_hash") for r in base_rows or []}
    pairs = [(r.get("text_hash"), base[(r["prompt_id"], r["rep"])]) for r in rows
             if (r["prompt_id"], r["rep"]) in base and r.get("text_hash")]
    if not pairs:
        return None
    return f"{sum(a == b for a, b in pairs)}/{len(pairs)}"


def finish_row(row: dict, baseline: dict | None) -> dict:
    """Add speedup, tok/J ratio and the output-match count against the target's baseline row."""
    if baseline and row.get("draft") is not None:
        b, d = baseline.get("decode_tps"), row.get("decode_tps")
        if b and d:
            row["speedup"] = round(d / b, 3)
        if baseline.get("tok_per_j") and row.get("tok_per_j"):
            row["tok_per_j_ratio"] = round(row["tok_per_j"] / baseline["tok_per_j"], 3)
        match = compare_outputs(row.get("requests", []), baseline.get("requests", []))
        if match:
            row["output_match"] = match
    return row


def run_one(cfg: dict, target: dict, draft: servers.Draft, port: int, sampler=None, out=None,
            log_dir: str | None = None, cool_at: float | None = None, cool_to: float | None = None) -> dict:
    """Start the server for one combination, benchmark it, stop it, and return the result row."""
    out = sys.stdout if out is None else out
    settings = cfg["settings"]
    t_wall = time.monotonic()
    log_file = os.path.join(log_dir or tempfile.gettempdir(), f"draftbench_server_{port}.log")
    srv = servers.make_server(cfg.get("backend", "llamacpp"), target, draft, settings, port, log_file)
    row = {"target": target["label"], "draft": None if draft.kind == "none" else draft.label,
           "draft_kind": draft.kind, "target_file": os.path.basename(str(target.get("path") or target.get("model"))),
           "target_bytes": file_size(target.get("path"))}
    if draft.kind == "model":
        row["draft_file"] = os.path.basename(str(draft.path))
        row["draft_bytes"] = file_size(draft.path)
    if draft.kind == "ngram":
        row["spec_type"] = draft.spec_type or ("ngram-mod" if isinstance(srv, servers.LlamaServer) else "ngram")
    idle = sampler.samples[-1][2] if sampler and sampler.samples else None
    out.write(f"  $ {servers.describe(srv.build_cmd())}\n")
    prompts = prompt_sets.get(settings.get("prompts", "all"))
    runs = int(settings.get("runs", 1))
    # llama.cpp keeps one n-gram table for the life of the server, shared by every request, so a repeated prompt
    # finds its own earlier answer there and looks several times faster. N-gram runs get a fresh server for every
    # scored request unless the config sets "ngram_cold": false.
    cold = draft.kind == "ngram" and settings.get("ngram_cold", True)
    if cold:
        batches = [({pid: text}, 1) for _ in range(runs) for pid, text in prompts.items()]
        row["ngram_cold"] = True
    else:
        batches = [(prompts, runs)]
    label = row["target"] + (f" + {row['draft']}" if row["draft"] else " baseline")
    summary = bench.RunSummary(label=label)
    cooled = []
    cool_hook = None
    if sampler is not None:
        to = cool_to if cool_to is not None else (cool_at or 0) - 8

        def cool_hook():
            if sampler.too_hot:
                raise power.TooHot(sampler.too_hot)
            if cool_at:
                cooled.append(sampler.wait_cool(cool_at, to, out=out))
    spec_d = spec_a = 0
    logs = []
    total = runs * len(prompts)
    t_start = time.time()
    for bp, br in batches:
        if srv is None:
            srv = servers.make_server(cfg.get("backend", "llamacpp"), target, draft, settings, port, log_file)
        srv.start()
        try:
            if not srv.wait_ready(timeout=float(settings.get("load_timeout", 600))):
                tail = srv.log_tail()
                out.write("  ERROR: server did not become ready\n")
                row.update({"error": "server did not become ready", "log_tail": tail[-800:]})
                return row
            model = bench.pick_model(srv.base_url, settings.get("model"))
            before = srv.metrics_text() if isinstance(srv, servers.VLLMServer) else ""
            if settings.get("warmup", 1):
                with open(os.devnull, "w") as sink:
                    bench.run_bench("warmup", srv.base_url, model, {"warmup": prompt_sets.WARMUP}, runs=1,
                                    max_tokens=32, temperature=float(settings.get("temperature", 0.0)), out=sink,
                                    extra_body=settings.get("extra_body"))
            try:
                part = bench.run_bench(label, srv.base_url, model, bp, runs=br,
                                       max_tokens=int(settings.get("max_tokens", 512)),
                                       temperature=float(settings.get("temperature", 0.0)),
                                       timeout=float(settings.get("request_timeout", 600)), out=out,
                                       extra_body=settings.get("extra_body"), before_request=cool_hook,
                                       index_offset=len(summary.metrics) + len(summary.errors), total=total)
            except power.TooHot as e:
                row["error"] = f"stopped: {e}"
                return row
            if sampler is not None and sampler.too_hot:  # crossed during the last request
                row["error"] = f"stopped: {sampler.too_hot}"
                return row
            if isinstance(srv, servers.VLLMServer) and draft.kind != "none":
                d0, a0 = servers.vllm_spec_counts(before)
                d1, a1 = servers.vllm_spec_counts(srv.metrics_text())
                if d1 is not None and a1 is not None:
                    spec_d += d1 - (d0 or 0)
                    spec_a += a1 - (a0 or 0)
        finally:
            srv.stop()
            logs.append(srv.log_tail(200000))
            if cold:
                srv = None
        summary.metrics += part.metrics
        summary.errors += part.errors
        summary.windows += part.windows
    t1 = time.time()
    stats = summary.summary()
    if spec_d > 0:
        stats["draft_n"] = int(spec_d)
        stats["draft_accepted"] = int(spec_a)
        stats["acceptance_rate"] = round(spec_a / spec_d, 4)
    if draft.kind != "none" and stats.get("acceptance_rate") is None:
        rate = servers.acceptance_from_log("\n".join(logs))
        if rate is not None:
            stats["acceptance_rate"] = round(rate, 4)
            stats["acceptance_source"] = "server log"
    row.update(stats)
    reps = {}
    row["requests"] = []
    for m in summary.metrics:
        reps[m.prompt_id] = reps.get(m.prompt_id, 0) + 1
        d = m.as_dict()
        d["rep"] = reps[m.prompt_id]
        d["text_hash"] = text_hash(m.reasoning + m.text)
        for k in ("ttft", "total_time", "client_tps", "server_tps", "predicted_ms"):
            if isinstance(d.get(k), float):
                d[k] = round(d[k], 3)
        row["requests"].append(d)
    if summary.errors:
        row["request_errors"] = summary.errors[:5]
    if sampler is not None and sampler.samples:
        # energy over the requests only, so cool-down pauses and gaps between requests do not count
        life = sampler.window(t_start, t1)
        energy = sum(power.energy_j(sampler.samples, a, b) for a, b in summary.windows)
        busy = sum(b - a for a, b in summary.windows)
        if energy:
            row["energy_j"] = round(energy, 1)
            row["mean_w"] = round(energy / busy, 1)
            if summary.gen_tokens:
                row["tok_per_j"] = round(summary.gen_tokens / energy, 3)
        if life["vram_used_mib_max"] is not None:
            row["vram_peak_mib"] = round(life["vram_used_mib_max"] - (idle or 0))
            row["vram_used_mib_max"] = round(life["vram_used_mib_max"])
        row["core_c_max"] = life["core_c_max"]
        if life["mem_c_max"] is not None:
            row["mem_c_max"] = life["mem_c_max"]
    if not summary.metrics:
        row["error"] = summary.errors[0] if summary.errors else "no successful requests"
    if sum(cooled):
        row["cooldown_s"] = round(sum(cooled), 1)
    row["wall_time"] = round(time.monotonic() - t_wall, 1)
    return row


def run_sweep(cfg: dict, results_path: str, sampler=None, out=None, dry_run: bool = False,
              pause: float = 3.0, log_dir: str | None = None, cool_at: float | None = None,
              cool_to: float | None = None) -> list:
    out = sys.stdout if out is None else out
    steps = plan(cfg)
    settings = cfg["settings"]
    port = int(settings.get("port", 8080 if cfg.get("backend", "llamacpp") != "vllm" else 8000))
    results = [] if dry_run else load_results(results_path)
    done = {(r["target"], r.get("draft")): r for r in results}
    out.write(f"\n{'=' * 64}\n  Sweep {cfg.get('name')}: {len(cfg['targets'])} targets x "
              f"({len(cfg['_drafts'])} drafts + baseline) = {len(steps)} runs\n")
    if done:
        out.write(f"  Resuming: {len(done)} done, {len(steps) - len(done)} to go\n")
    out.write(f"{'=' * 64}\n")
    failed_targets = set()
    for i, (target, draft) in enumerate(steps, 1):
        key = (target["label"], None if draft.kind == "none" else draft.label)
        name = f"{key[0]} + {key[1]}" if key[1] else f"{key[0]} (baseline)"
        if dry_run:
            srv = servers.make_server(cfg.get("backend", "llamacpp"), target, draft, settings, port, None)
            if getattr(srv, "bin", None) == []:  # no llama-server here, so its flags can't be checked
                out.write(f"[{i}/{len(steps)}] {name}\n  ! llama-server not found: put it on PATH or set "
                          f"settings.llama_bin to see the command\n")
                continue
            try:
                out.write(f"[{i}/{len(steps)}] {name}\n  $ {servers.describe(srv.build_cmd())}\n")
            except ValueError as e:
                out.write(f"[{i}/{len(steps)}] {name}\n  ! {e}\n")
            continue
        if key in done:
            out.write(f"[{i}/{len(steps)}] {name} -- done, skipping\n")
            continue
        if target["label"] in failed_targets:
            out.write(f"[{i}/{len(steps)}] {name} -- skipped (baseline failed)\n")
            continue
        if sampler is not None and sampler.too_hot:
            out.write(f"\nSTOP: {sampler.too_hot}. Let the card cool, then re-run to resume.\n")
            break
        out.write(f"\n[{i}/{len(steps)}] {name}\n")
        try:
            row = run_one(cfg, target, draft, port, sampler=sampler, out=out, log_dir=log_dir, cool_at=cool_at,
                          cool_to=cool_to)
        except (FileNotFoundError, ValueError) as e:
            out.write(f"  SKIPPED: {e}\n")
            if draft.kind == "none":
                failed_targets.add(target["label"])
            continue
        if "error" in row:
            out.write(f"  ERROR: {row['error']}\n")
            if sampler is not None and sampler.too_hot:
                out.write(f"\nSTOP: {sampler.too_hot}. Nothing from this run was saved. Let the card cool, "
                          "then re-run to resume.\n")
                break
            if draft.kind == "none":
                failed_targets.add(target["label"])
            continue
        finish_row(row, done.get((target["label"], None)))
        results.append(row)
        done[key] = row
        save_results(results, cfg, results_path)
        out.write("  Result: " + one_line(row) + "\n")
        if pause:
            time.sleep(pause)
    return results


def one_line(row: dict) -> str:
    parts = [f"{row.get('decode_tps')} tok/s"]
    if row.get("speedup"):
        parts.append(f"{row['speedup']:.2f}x")
    if row.get("acceptance_rate") is not None:
        parts.append(f"accept {row['acceptance_rate']:.0%}")
    if row.get("tok_per_j"):
        parts.append(f"{row['tok_per_j']} tok/J")
    if row.get("vram_peak_mib"):
        parts.append(f"{row['vram_peak_mib'] / 1024:.1f} GiB")
    if row.get("output_match"):
        parts.append(f"same output {row['output_match']}")
    return ", ".join(parts)


def configs_in(directory: str) -> list:
    return sorted(p for p in glob.glob(os.path.join(directory, "*.json"))
                  if not os.path.basename(p).startswith("example"))
