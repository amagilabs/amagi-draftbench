"""Benchmark one running OpenAI-compatible endpoint: TTFT, decode tok/s and draft acceptance rate.

Based on bench.py from draftbench by Alex Ziskind (MIT). Rewritten on the standard library, with server-side
timings preferred over client chunk counting when the server reports them (llama.cpp does).
"""
from __future__ import annotations

import statistics
import sys
import time
from dataclasses import dataclass, field

from . import stream


@dataclass
class RunSummary:
    label: str
    metrics: list = field(default_factory=list)  # RequestMetrics
    errors: list = field(default_factory=list)  # str
    windows: list = field(default_factory=list)  # (wall start, wall end) of each successful request

    def values(self, key: str) -> list:
        return [getattr(m, key) for m in self.metrics if getattr(m, key) is not None]

    def stat(self, key: str) -> dict:
        vals = sorted(self.values(key))
        if not vals:
            return {}
        return {
            "min": vals[0],
            "max": vals[-1],
            "mean": statistics.mean(vals),
            "median": statistics.median(vals),
            "p95": vals[min(len(vals) - 1, int(round(0.95 * (len(vals) - 1))))],
        }

    @property
    def gen_tokens(self) -> int:
        return sum(m.completion_tokens for m in self.metrics)

    @property
    def decode_tps(self) -> float | None:
        """Generated tokens / generation time. Uses the server's own timings when every request has them
        (llama.cpp), otherwise the client-side mean. None when nothing succeeded."""
        if not self.metrics:
            return None
        if all(m.predicted_n and m.predicted_ms for m in self.metrics):
            ms = sum(m.predicted_ms for m in self.metrics)
            return sum(m.predicted_n for m in self.metrics) / (ms / 1000.0) if ms > 0 else None
        tps = self.values("client_tps")
        return statistics.mean(tps) if tps else None

    @property
    def decode_source(self) -> str:
        if self.metrics and all(m.predicted_n and m.predicted_ms for m in self.metrics):
            return "server"
        return "client"

    @property
    def acceptance_rate(self) -> float | None:
        drafted = sum(m.draft_n or 0 for m in self.metrics)
        if not drafted:
            return None
        return sum(m.draft_accepted or 0 for m in self.metrics) / drafted

    def summary(self) -> dict:
        ttft = self.stat("ttft")
        total = self.stat("total_time")
        client = self.stat("client_tps")
        return {
            "requests": len(self.metrics) + len(self.errors),
            "errors": len(self.errors),
            "gen_tokens": self.gen_tokens,
            "decode_tps": _r(self.decode_tps, 2),
            "decode_source": self.decode_source,
            "client_tps_mean": _r(client.get("mean"), 2),
            "client_tps_median": _r(client.get("median"), 2),
            "mean_ttft": _r(ttft.get("mean"), 3),
            "mean_total_time": _r(total.get("mean"), 2),
            "acceptance_rate": _r(self.acceptance_rate, 4),
            "draft_n": sum(m.draft_n or 0 for m in self.metrics) or None,
            "draft_accepted": sum(m.draft_accepted or 0 for m in self.metrics) or None,
        }

    def table(self) -> str:
        rows = []
        for key, unit in (("ttft", "s"), ("client_tps", "tok/s"), ("server_tps", "tok/s"), ("total_time", "s"),
                          ("completion_tokens", "tok")):
            s = self.stat(key)
            if not s:
                continue
            rows.append(f"  {key:<18s} min={s['min']:>8.2f}{unit}  median={s['median']:>8.2f}{unit}  "
                        f"mean={s['mean']:>8.2f}{unit}  max={s['max']:>8.2f}{unit}")
        acc = self.acceptance_rate
        if acc is not None:
            rows.append(f"  {'acceptance_rate':<18s} {acc:.1%}")
        if self.errors:
            rows.append(f"  errors             {len(self.errors)}: {self.errors[0]}")
        return "\n".join(rows)


def _r(v, nd):
    return round(v, nd) if isinstance(v, (int, float)) else None


def run_bench(label: str, base_url: str, model: str, prompts: dict, runs: int = 1, max_tokens: int = 512,
              temperature: float = 0.0, api_key: str | None = None, warmup: int = 0, timeout: float = 600,
              out=None, keep_text: bool = True, extra_body: dict | None = None,
              before_request=None, index_offset: int = 0, total: int | None = None) -> RunSummary:
    """Send every prompt `runs` times (after `warmup` unscored requests) and collect metrics.

    `before_request()` runs before each scored request (the sweep uses it to let a hot card cool down).
    `index_offset` and `total` only change the "request i/N" progress text, for callers that split a run up.
    """
    out = sys.stdout if out is None else out
    summary = RunSummary(label=label)
    items = list(prompts.items())
    if warmup and items:
        for _ in range(warmup):
            try:
                stream.stream_chat(base_url, model, items[0][1], max_tokens=min(max_tokens, 32),
                                   temperature=temperature, api_key=api_key, timeout=timeout,
                                   extra_body=extra_body)
            except Exception:  # noqa: BLE001 - a failed warm-up shows up again in the scored requests
                pass
    total = total or runs * len(items)
    idx = index_offset
    for _ in range(runs):
        for pid, text in items:
            idx += 1
            if before_request is not None:
                before_request()
            out.write(f"  [{label}] request {idx}/{total} ({pid}) ... ")
            out.flush()
            w0 = time.time()
            try:
                m = stream.stream_chat(base_url, model, text, max_tokens=max_tokens, temperature=temperature,
                                       api_key=api_key, timeout=timeout, prompt_id=pid, extra_body=extra_body)
            except stream.ServerError as e:
                summary.errors.append(str(e))
                out.write(f"ERROR {e}\n")
                continue
            except OSError as e:
                summary.errors.append(f"connection: {e}")
                out.write(f"ERROR connection: {e}\n")
                continue
            if not keep_text:
                m.text = m.reasoning = ""
            summary.metrics.append(m)
            summary.windows.append((w0, time.time()))
            rate = m.server_tps if m.server_tps else m.client_tps
            extra = ""
            if m.draft_n:
                extra = f"  accept={m.draft_accepted / m.draft_n:.0%}"
            out.write(f"ttft={m.ttft:.3f}s  {rate:.1f} tok/s  tokens={m.completion_tokens}{extra}\n")
    return summary


def pick_model(base_url: str, model: str | None, api_key: str | None = None) -> str:
    """Use the given model name, or ask the server (GET /v1/models) and take the first one."""
    if model:
        return model
    ids = stream.list_models(base_url, api_key)
    return ids[0] if ids else "default"
