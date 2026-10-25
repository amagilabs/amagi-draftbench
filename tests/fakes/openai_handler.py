"""A small stand-in for llama-server / vLLM's OpenAI-compatible streaming API, for tests.

Behaviour is set per server through `FakeConfig`:
  mode      "content" (normal answer), "reasoning" (all tokens in reasoning_content, like a thinking model
            that runs out of budget), "error400" (HTTP 400 with a llama.cpp-style JSON body)
  timings   include llama.cpp `timings` (predicted_n/ms, draft_n, draft_n_accepted)
  draft     pretend a draft is loaded: faster predicted_ms and draft stats
  fail_503  answer this many requests with 503 (model loading) first
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

WORDS = "def fib ( n ) : return n if n < 2 else fib ( n - 1 ) + fib ( n - 2 )".split()


@dataclass
class FakeConfig:
    mode: str = "content"
    timings: bool = True
    draft: bool = False
    fail_503: int = 0
    model_id: str = "fake-model"
    tokens: int = 12
    requests: list = field(default_factory=list)
    metrics: str = ""


def make_handler(cfg: FakeConfig):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._json(200, {"status": "ok"})
            elif self.path == "/v1/models":
                self._json(200, {"object": "list", "data": [{"id": cfg.model_id}]})
            elif self.path == "/metrics":
                body = cfg.metrics.encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            cfg.requests.append({"path": self.path, "body": req, "auth": self.headers.get("Authorization")})
            if cfg.fail_503 > 0:
                cfg.fail_503 -= 1
                self._json(503, {"error": {"message": "Loading model", "code": 503}})
                return
            if cfg.mode == "error400":
                self._json(400, {"error": {"code": 400, "type": "exceed_context_size_error",
                                           "message": "the request exceeds the available context size, try "
                                                      "increasing it"}})
                return
            ntok = min(cfg.tokens, int(req.get("max_tokens", cfg.tokens)))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            field_name = "reasoning_content" if cfg.mode == "reasoning" else "content"
            for i in range(ntok):
                chunk = {"choices": [{"index": 0, "delta": {field_name: WORDS[i % len(WORDS)] + " "},
                                      "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
            last = {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
            if cfg.timings:
                ms = ntok * (5.0 if cfg.draft else 10.0)
                t = {"prompt_n": 20, "prompt_ms": 4.0, "predicted_n": ntok, "predicted_ms": ms,
                     "predicted_per_second": ntok / (ms / 1000.0)}
                if cfg.draft:
                    t["draft_n"] = 10
                    t["draft_n_accepted"] = 8
                last["timings"] = t
            self.wfile.write(f"data: {json.dumps(last)}\n\n".encode())
            usage = {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": ntok,
                                              "total_tokens": 20 + ntok}}
            self.wfile.write(f"data: {json.dumps(usage)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


class FakeServer:
    def __init__(self, cfg: FakeConfig | None = None, host="127.0.0.1", port=0):
        self.cfg = cfg or FakeConfig()
        self.httpd = ThreadingHTTPServer((host, port), make_handler(self.cfg))
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
