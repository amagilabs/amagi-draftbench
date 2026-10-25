---
name: amagi-draftbench
description: Measure speculative decoding on a local GPU. Sweeps draft models (and ngram / prompt-lookup drafting) against a target model on llama.cpp, vLLM or any OpenAI-compatible server, and reports decode tok/s, speedup, draft acceptance rate, tokens per joule and peak VRAM, then recommends a draft per VRAM budget. Use when asked which draft model to pair with a target, whether speculative decoding helps on a given card, why llama-server reports 0.0 tok/s or a 400 error during a draft benchmark, or to benchmark a single running server.
---

# amagi-draftbench

A CLI for speculative-decoding benchmarks. `sweep` starts the server itself (once without a
draft, then once per draft), sends the same prompts to each, and writes one JSON results file.
`bench` measures a server that is already running. `report` and `recommend` read the results.

## When to use this skill

- The user wants to know which small draft model speeds up a given target, and by how much.
- The user wants to compare model drafts against ngram drafting (no draft model, no extra VRAM).
- The user has a VRAM budget and wants the fastest target + draft pair that fits.
- The user wants acceptance rate or tokens per joule, not only tok/s.
- The user hit "TPS 0.0" with a thinking model, or "400 Bad Request" from llama-server.

## How to use it

Install once: `pipx install amagi-draftbench` (or `pip install -e .` from this repo).

```bash
amagi-draftbench find-server                       # locate llama-server
amagi-draftbench init-config --target /m/Qwen2.5-32B-Q4_K_M.gguf \
    --draft /m/Qwen2.5-0.5B-Q8_0.gguf --ngram -o configs/mine.json
amagi-draftbench sweep configs/mine.json --dry-run # print the server commands only
amagi-draftbench sweep configs/mine.json           # run it; resumes if interrupted
amagi-draftbench report results/*.json --md out.md --html out.html
amagi-draftbench recommend results/ --budgets 8,12,16,24
amagi-draftbench bench --url http://127.0.0.1:8080 # one running server
amagi-draftbench bench --url http://127.0.0.1:8081 --compare-url http://127.0.0.1:8080
```

Config files are JSON: `targets` (label + path), `drafts` (label + path for a model draft, or
`{"type": "ngram"}` for ngram drafting), and `settings` (llama_bin, runs, max_tokens, prompts,
extra_args, extra_body). Backends: `llamacpp` (default), `vllm`, `command` (any server started by
a shell template, for example `mlx_lm.server`). See `examples/`.

For thinking models (Qwen3.x), either keep thinking on (reasoning tokens are counted) or turn it
off with `"extra_body": {"chat_template_kwargs": {"enable_thinking": false}}` in a config, or
`--no-think` on `bench`.

Power and temperature: `sweep` samples `nvidia-smi` for watts and VRAM (`--smi "ssh box
nvidia-smi"` for a remote GPU, `--no-power` to skip). `--temp-cmd` runs a command that prints a
temperature (for example a GDDR6X junction reader) and the sweep stops at `--abort-mem` /
`--abort-core` degrees. `--cool-at 92 --cool-to 82` waits before a request until a hot card has
cooled; that wait is not counted in tok/J.

Exit codes: 0 ok, 1 a server returned no successful requests, 2 config or usage error, 3 stopped
for temperature, 130 interrupted.

## What the numbers mean

- **tok/s**: decode speed. Taken from llama-server's own `timings.predicted_per_second` when
  every request has it, else measured on the client from the stream.
- **Speedup**: tok/s with the draft divided by tok/s of the same target without one.
- **Accepted**: draft tokens the target accepted / draft tokens proposed (`draft_n_accepted /
  draft_n` on llama.cpp, the spec-decode counters on vLLM).
- **tok/J**: generated tokens divided by GPU energy (trapezoid integral of `power.draw`) over
  the timed requests. Higher is better.
- **VRAM GiB**: peak `memory.used` during the run minus the idle reading before the server
  started. Rows marked `est.` have no measurement and use file sizes + 1 GiB.
- **Same output**: how many responses hash-match the no-draft run. At temperature 0 a draft
  should not change the text; a mismatch usually means batch or numeric differences, not a bug.

## Guardrails

- Only quote numbers that came from a results file on the user's own hardware. Do not carry
  numbers from one GPU, backend or model to another.
- Speculative decoding helps most when the target is memory-bandwidth bound (dense models that
  barely fit). On fast MoE targets a draft can make decode slower; say so when the data shows it.
- llama-server keeps one n-gram table for its whole life, shared by every request. Sending the
  same prompt twice to one server makes n-gram drafting look several times faster than it is.
  `sweep` restarts the server before every scored n-gram request (turn off with
  `"ngram_cold": false`). With `bench --runs 2` against an n-gram server, only the first pass
  counts; restart the server between passes.
- A sweep loads multi-GB models onto the GPU. Check nothing else is using the GPU first.
- Do not put API keys in config files; use `--api-key` or `DRAFTBENCH_API_KEY`.
