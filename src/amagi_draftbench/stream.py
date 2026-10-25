"""Stream one chat completion from an OpenAI-compatible server and time it (stdlib only).

Two upstream bugs are fixed here:
- TPS 0.0 (upstream issue #3): thinking models (Qwen3, DeepSeek-R1, gpt-oss) stream their reasoning in
  `delta.reasoning_content` (or `delta.reasoning`), not `delta.content`. Upstream only counted `content`, so when
  the whole token budget went to thinking it never saw a "first token" and reported 0 tok/s. Both fields count now.
- Bare "400 Bad Request" (upstream issue #5): the server's own error message is read from the response body and
  shown, e.g. "the request exceeds the available context size".
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass

TEXT_FIELDS = ("content", "reasoning_content", "reasoning")


class ServerError(RuntimeError):
    """The server answered with an HTTP error; the message carries the server's own explanation."""

    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message


@dataclass
class RequestMetrics:
    prompt_id: str
    ttft: float  # seconds, request sent -> first generated token (thinking tokens count)
    total_time: float  # seconds
    prompt_tokens: int
    completion_tokens: int
    client_tps: float  # (tokens - 1) / time after the first token, measured by us
    server_tps: float | None = None  # llama.cpp timings.predicted_per_second
    predicted_n: int | None = None  # llama.cpp timings
    predicted_ms: float | None = None
    draft_n: int | None = None  # tokens proposed by the draft (llama.cpp timings)
    draft_accepted: int | None = None  # of those, accepted by the target
    finish_reason: str | None = None
    text: str = ""  # the answer (delta.content)
    reasoning: str = ""  # thinking text (delta.reasoning_content / delta.reasoning)

    def as_dict(self, keep_text: bool = False) -> dict:
        d = asdict(self)
        if not keep_text:
            d.pop("text")
            d.pop("reasoning")
        return d


def normalize_base_url(url: str) -> str:
    """Accept http://host:8080, http://host:8080/ or http://host:8080/v1 and return the /v1 form."""
    url = url.strip().rstrip("/")
    if "://" not in url:
        url = "http://" + url
    for suffix in ("/chat/completions", "/completions"):
        if url.endswith(suffix):
            url = url[: -len(suffix)]
    if not url.endswith("/v1"):
        url += "/v1"
    return url


def error_message(body: bytes) -> str:
    """Pull the human-readable message out of an OpenAI- or llama.cpp-style error body."""
    text = body.decode("utf-8", "replace").strip()
    try:
        data = json.loads(text)
    except ValueError:
        return text[:500] or "(empty body)"
    err = data.get("error", data) if isinstance(data, dict) else data
    if isinstance(err, dict):
        msg = err.get("message") or err.get("msg") or json.dumps(err)[:500]
        return str(msg)
    return str(err)[:500]


def _headers(api_key: str | None) -> dict:
    h = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def open_stream(url: str, payload: dict, api_key: str | None, timeout: float, retries: int = 5, wait: float = 3.0,
                sleep=time.sleep):
    """POST and return the open response. Retries 503 (model still loading); other HTTP errors raise ServerError."""
    data = json.dumps(payload).encode()
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, headers=_headers(api_key), method="POST")
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            body = e.read()
            e.close()
            if e.code == 503 and attempt < retries - 1:
                sleep(wait)
                continue
            raise ServerError(e.code, error_message(body)) from None
    raise AssertionError("unreachable")


def iter_sse(lines):
    """Yield decoded JSON objects from SSE `data:` lines; stops at [DONE], skips keep-alives and junk."""
    for raw in lines:
        line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            yield json.loads(data)
        except ValueError:
            continue


def parse_stream(chunks, t_start: float, clock=time.perf_counter, prompt_id: str = "") -> RequestMetrics:
    """Fold a sequence of streamed chunks into RequestMetrics. `clock` is injectable for tests."""
    first = None
    pieces = 0
    text = []
    thinking = []
    usage_prompt = usage_completion = 0
    timings = {}
    finish = None
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        if chunk.get("error"):
            err = chunk["error"]
            raise ServerError(500, err.get("message", str(err)) if isinstance(err, dict) else str(err))
        usage = chunk.get("usage") or {}
        usage_prompt = usage.get("prompt_tokens", usage_prompt) or usage_prompt
        usage_completion = usage.get("completion_tokens", usage_completion) or usage_completion
        if isinstance(chunk.get("timings"), dict):
            timings = chunk["timings"]
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            got = False
            for field in TEXT_FIELDS:
                piece = delta.get(field)
                if piece:
                    got = True
                    (text if field == "content" else thinking).append(piece)
            if got:
                if first is None:
                    first = clock()
                pieces += 1
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    t_end = clock()
    total = t_end - t_start
    tokens = usage_completion or timings.get("predicted_n") or pieces
    gen_time = (t_end - first) if first is not None else 0.0
    client_tps = (tokens - 1) / gen_time if gen_time > 0 and tokens > 1 else 0.0
    draft_n = timings.get("draft_n")
    return RequestMetrics(
        prompt_id=prompt_id,
        ttft=(first - t_start) if first is not None else total,
        total_time=total,
        prompt_tokens=usage_prompt or timings.get("prompt_n") or 0,
        completion_tokens=tokens,
        client_tps=client_tps,
        server_tps=timings.get("predicted_per_second"),
        predicted_n=timings.get("predicted_n"),
        predicted_ms=timings.get("predicted_ms"),
        draft_n=draft_n,
        draft_accepted=timings.get("draft_n_accepted") if draft_n is not None else None,
        finish_reason=finish,
        text="".join(text),
        reasoning="".join(thinking),
    )


def stream_chat(base_url: str, model: str, prompt: str, max_tokens: int = 512, temperature: float = 0.0,
                api_key: str | None = None, timeout: float = 600, prompt_id: str = "", seed: int | None = 42,
                clock=time.perf_counter, extra_body: dict | None = None) -> RequestMetrics:
    """Send one streamed chat completion and measure it. `extra_body` is merged into the request, e.g.
    {"chat_template_kwargs": {"enable_thinking": false}} to turn thinking off on Qwen3-style models."""
    url = normalize_base_url(base_url) + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if seed is not None:
        payload["seed"] = seed
    if extra_body:
        payload.update(extra_body)
    t_start = clock()
    resp = open_stream(url, payload, api_key, timeout)
    with resp:
        return parse_stream(iter_sse(resp), t_start, clock=clock, prompt_id=prompt_id)


def list_models(base_url: str, api_key: str | None = None, timeout: float = 10) -> list:
    """Model ids from GET /v1/models (empty list if the endpoint is missing)."""
    req = urllib.request.Request(normalize_base_url(base_url) + "/models", headers=_headers(api_key))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, ValueError, OSError):
        return []
    items = (data.get("data") or data.get("models") or []) if isinstance(data, dict) else []
    ids = []
    for m in items:
        if isinstance(m, dict):
            mid = m.get("id") or m.get("model") or m.get("name")
            if mid:
                ids.append(str(mid))
    return ids
