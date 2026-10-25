"""amagi-draftbench command line: bench, sweep, report, recommend, find-server, init-config."""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__, bench, power, prompts, report, servers, stream, sweep


def _prompts(args) -> dict:
    if args.prompt:
        return prompts.custom(args.prompt)
    return prompts.get(args.prompts)


def _extra_body(args) -> dict | None:
    body = json.loads(args.extra_body) if args.extra_body else {}
    if not isinstance(body, dict):
        raise ValueError("--extra-body must be a JSON object")
    if args.no_think:
        body.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
    return body or None


def cmd_bench(args) -> int:
    chosen = _prompts(args)
    targets = [("server", args.url)]
    if args.compare_url:
        targets = [("baseline", args.compare_url), ("draft", args.url)]
    results = {}
    for label, url in targets:
        base = stream.normalize_base_url(url)
        model = bench.pick_model(base, args.model, args.api_key)
        print(f"\n{label}: {base}  model={model}")
        summary = bench.run_bench(label, base, model, chosen, runs=args.runs, max_tokens=args.max_tokens,
                                  temperature=args.temperature, api_key=args.api_key, warmup=args.warmup,
                                  timeout=args.timeout, extra_body=_extra_body(args))
        print(summary.table())
        results[label] = summary
    out = {k: v.summary() for k, v in results.items()}
    if args.compare_url and out["baseline"]["decode_tps"] and out["draft"]["decode_tps"]:
        sp = out["draft"]["decode_tps"] / out["baseline"]["decode_tps"]
        out["speedup"] = round(sp, 3)
        print(f"\nSpeedup: {sp:.2f}x ({out['baseline']['decode_tps']:.1f} -> {out['draft']['decode_tps']:.1f} tok/s)")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"tool": f"amagi-draftbench {__version__}", **out,
                       "requests": {k: [m.as_dict() for m in v.metrics] for k, v in results.items()}}, f, indent=2)
        print(f"Saved {args.json}")
    failed = any(not v.metrics for v in results.values())
    return 1 if failed else 0


def _sampler(args):
    if args.no_power:
        return None
    s = power.GpuSampler(args.smi, gpu=args.gpu, temp_cmd=args.temp_cmd, abort_core_c=args.abort_core,
                         abort_mem_c=args.abort_mem)
    if s.snapshot() is None:
        print(f"note: no reading from `{args.smi}`, so no power/VRAM numbers (use --no-power to hide this)")
        return None
    return s.start()


def cmd_sweep(args) -> int:
    paths = list(args.configs)
    if args.config_dir:
        paths += sweep.configs_in(args.config_dir)
    if not paths:
        print("no config given: pass config files or --config-dir (amagi-draftbench init-config writes one)")
        return 2
    if args.out and len(paths) > 1:
        print("-o/--out works with one config; use --out-dir for several")
        return 2
    try:
        cfgs = [(p, sweep.load_config(p)) for p in paths]
    except sweep.ConfigError as e:
        print(f"config error: {e}")
        return 2
    sampler = None if args.dry_run else _sampler(args)
    status = 0
    try:
        for p, cfg in cfgs:
            out = args.out or sweep.default_results_path(cfg, args.out_dir)
            rows = sweep.run_sweep(cfg, out, sampler=sampler, dry_run=args.dry_run, log_dir=args.log_dir,
                                   pause=args.pause, cool_at=args.cool_at, cool_to=args.cool_to)
            if not args.dry_run:
                print(f"\nSaved {len(rows)} results to {out}")
                if rows:
                    print("\n" + report.markdown(report.load([out])))
            if sampler is not None and sampler.too_hot:
                status = 3
                break
    finally:
        if sampler is not None:
            sampler.stop()
    return status


def _result_paths(args) -> list:
    paths = []
    for p in args.results:
        if os.path.isdir(p):
            paths += sorted(os.path.join(p, f) for f in os.listdir(p) if f.endswith(".json"))
        else:
            paths.append(p)
    return paths


def cmd_report(args) -> int:
    paths = _result_paths(args)
    if not paths:
        print("no result files found")
        return 2
    data = report.load(paths)
    md = report.markdown(data)
    if args.by_prompt:
        md += "\n" + report.by_prompt(data)
    print(md)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as f:
            f.write(md)
        print(f"Saved {args.md}")
    if args.html:
        with open(args.html, "w", encoding="utf-8") as f:
            f.write(report.html_report(data))
        print(f"Saved {args.html}")
    return 0


def cmd_recommend(args) -> int:
    paths = _result_paths(args)
    if not paths:
        print("no result files found")
        return 2
    try:
        budgets = [float(b) for b in args.budgets.split(",") if b.strip()]
    except ValueError:
        print(f"--budgets must be numbers like 8,12,16,24, got {args.budgets!r}")
        return 2
    print(report.recommend_text(report.recommend(report.load(paths), budgets, args.min_gain)), end="")
    print("\nVRAM is the measured peak for that run unless marked est. (file sizes + 1 GiB).")
    return 0


def cmd_find_server(args) -> int:
    path = servers.find_llama_server(args.path)
    if not path:
        print("llama-server not found on PATH or in the usual build folders; pass its path in settings.llama_bin")
        return 1
    f = servers.llama_features([path])
    print(path)
    print(f"  --spec-type (n-gram drafting): {'yes' if f.spec_type else 'no'}")
    if f.ngram_types:
        print(f"  n-gram types: {', '.join(f.ngram_types)}")
    print(f"  draft size flag: {f.draft_n_max_flag}")
    print(f"  -np (slots): {'yes' if f.parallel else 'no'}")
    return 0


def cmd_init_config(args) -> int:
    cfg = {
        "name": args.name,
        "hardware": args.hardware,
        "backend": args.backend,
        "targets": [{"label": os.path.basename(t), "path": t} for t in (args.target or ["/path/to/target.gguf"])],
        "drafts": [{"label": os.path.basename(d), "path": d} for d in (args.draft or [])],
        "settings": {"runs": 1, "max_tokens": 512, "temperature": 0.0, "prompts": "all", "port": 8080},
    }
    if args.ngram:
        cfg["drafts"].append({"label": "ngram-mod", "type": "ngram"})
    if not cfg["drafts"]:
        cfg["drafts"] = [{"label": "draft", "path": "/path/to/draft.gguf"}, {"label": "ngram-mod", "type": "ngram"}]
    if args.backend == "llamacpp":
        cfg["settings"]["gpu_layers"] = 99
    text = json.dumps(cfg, indent=2) + "\n"
    if args.out:
        if os.path.exists(args.out) and not args.force:
            print(f"{args.out} exists; pass --force to overwrite")
            return 1
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Wrote {args.out}")
    else:
        sys.stdout.write(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="amagi-draftbench",
                                description="Find the draft model (or n-gram lookup) that speeds up your local LLM.")
    p.add_argument("--version", action="version", version=f"amagi-draftbench {__version__}")
    sub = p.add_subparsers(dest="cmd")

    b = sub.add_parser("bench", help="benchmark a server that is already running")
    b.add_argument("--url", default="http://127.0.0.1:8080", help="server address (default %(default)s)")
    b.add_argument("--compare-url", help="a second server without a draft; prints the speedup")
    b.add_argument("--model", help="model name to send (default: first one the server lists)")
    b.add_argument("--runs", type=int, default=1, help="times to send each prompt (default 1)")
    b.add_argument("--max-tokens", type=int, default=512)
    b.add_argument("--temperature", type=float, default=0.0)
    b.add_argument("--prompts", default="default", choices=sorted(prompts.SETS), help="built-in prompt set")
    b.add_argument("--prompt", action="append", help="your own prompt (repeat for more); replaces --prompts")
    b.add_argument("--warmup", type=int, default=1, help="unscored warm-up requests (default 1)")
    b.add_argument("--timeout", type=float, default=600)
    b.add_argument("--api-key", default=os.environ.get("DRAFTBENCH_API_KEY"), help="bearer token if the server needs one (env DRAFTBENCH_API_KEY)")
    b.add_argument("--no-think", action="store_true", help="ask Qwen3-style models not to think "
                   "(chat_template_kwargs.enable_thinking=false)")
    b.add_argument("--extra-body", help="JSON merged into every request body")
    b.add_argument("--json", help="also save the numbers to this file")
    b.set_defaults(func=cmd_bench)

    s = sub.add_parser("sweep", help="start the server for every target x draft in a config and benchmark each")
    s.add_argument("configs", nargs="*", help="sweep config JSON files")
    s.add_argument("--config-dir", help="run every *.json in this folder (except example*)")
    s.add_argument("-o", "--out", help="results file (one config only)")
    s.add_argument("--out-dir", default="results", help="results folder (default %(default)s)")
    s.add_argument("--dry-run", action="store_true", help="print the server commands and exit")
    s.add_argument("--smi", default="nvidia-smi", help="nvidia-smi command, e.g. 'ssh box nvidia-smi'")
    s.add_argument("--gpu", type=int, default=0, help="GPU index for power/VRAM sampling")
    s.add_argument("--no-power", action="store_true", help="skip power, tok/J and VRAM sampling")
    s.add_argument("--temp-cmd", help="command that prints memory temperature (e.g. a GDDR6X reader)")
    s.add_argument("--abort-core", type=float, default=87.0, help="stop the sweep at this core temp C")
    s.add_argument("--abort-mem", type=float, default=106.0, help="stop the sweep at this memory temp C")
    s.add_argument("--cool-at", type=float,
                   help="before each request, wait if memory or core temp is at or above this C")
    s.add_argument("--cool-to", type=float, help="resume once temps are at or below this C (default: cool-at - 8)")
    s.add_argument("--pause", type=float, default=3.0, help="seconds between runs (default 3)")
    s.add_argument("--log-dir", help="where server logs go (default: temp folder)")
    s.set_defaults(func=cmd_sweep)

    r = sub.add_parser("report", help="Markdown table (and optional HTML chart) from result files")
    r.add_argument("results", nargs="+", help="result JSON files or folders")
    r.add_argument("--md", help="save the Markdown here")
    r.add_argument("--html", help="save an HTML chart here")
    r.add_argument("--by-prompt", action="store_true", help="add a tok/s-per-prompt table")
    r.set_defaults(func=cmd_report)

    rc = sub.add_parser("recommend", help="best draft per VRAM budget, from measured results")
    rc.add_argument("results", nargs="+", help="result JSON files or folders")
    rc.add_argument("--budgets", default="8,12,16,24", help="card sizes in GB (default %(default)s)")
    rc.add_argument("--min-gain", type=float, default=report.MIN_GAIN,
                    help="a draft must be this many times faster than no draft to be picked (default %(default)s)")
    rc.set_defaults(func=cmd_recommend)

    f = sub.add_parser("find-server", help="locate llama-server and show which draft features it has")
    f.add_argument("path", nargs="?", help="check this binary instead of searching")
    f.set_defaults(func=cmd_find_server)

    i = sub.add_parser("init-config", help="write a starter sweep config")
    i.add_argument("--target", action="append", help="target GGUF path (repeat for more)")
    i.add_argument("--draft", action="append", help="draft GGUF path (repeat for more)")
    i.add_argument("--ngram", action="store_true", help="add an n-gram (no draft model) run")
    i.add_argument("--backend", default="llamacpp", choices=["llamacpp", "vllm", "command"])
    i.add_argument("--name", default="my-sweep")
    i.add_argument("--hardware", default="my-gpu")
    i.add_argument("-o", "--out", help="write here instead of stdout")
    i.add_argument("--force", action="store_true")
    i.set_defaults(func=cmd_init_config)
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130
    except ValueError as e:
        print(f"error: {e}")
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
