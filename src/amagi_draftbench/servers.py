"""Start, health-check and stop inference servers for a sweep: llama.cpp, vLLM, or any command you give it.

Based on server.py from draftbench by Alex Ziskind (MIT). Changes:
- llama-server autodetection returns the full path from PATH (upstream issue #4 / PR #4 by alxarch) and knows
  Windows `.exe` and MSVC `build/bin/Release` locations.
- llama.cpp runs with one slot (`-np 1`) and a context sized to fit prompt + max_tokens. Recent llama-server
  builds default to several slots, and a request that does not fit returns HTTP 400 (upstream issue #5).
- Newer llama.cpp builds (with `--spec-type`) get the flags they need for draft models and n-gram drafting;
  older builds get the old flags. The help text decides, not a version guess.
- vLLM uses `--speculative-config` (the old `--speculative-model` flag is gone from current vLLM; upstream #6).
- A `command` backend runs any server you can start from a shell line (mlx_lm.server, LM Studio's lms, ...).
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

LLAMA_CANDIDATES = (
    "~/llama.cpp/build/bin/llama-server",
    "~/llama.cpp/build/bin/Release/llama-server.exe",
    "~/llama.cpp/build/bin/llama-server.exe",
    "~/Code/llama.cpp/build/bin/llama-server",
    "~/src/llama.cpp/build/bin/llama-server",
    "/usr/local/bin/llama-server",
    "/opt/homebrew/bin/llama-server",
    "/opt/llama.cpp/build/bin/llama-server",
)


def find_llama_server(explicit=None, which=shutil.which, isfile=os.path.isfile) -> str | None:
    """Return a usable llama-server path: the explicit one, the one on PATH (full path), or a common build dir."""
    if explicit:
        p = os.path.expanduser(str(explicit))
        if isfile(p):
            return p
        found = which(p)
        return found or None
    found = which("llama-server")
    if found:
        return found
    for cand in LLAMA_CANDIDATES:
        p = os.path.expanduser(cand)
        if isfile(p):
            return p
    return None


def as_cmd(value) -> list:
    """A binary given as a list (used as-is) or a string (one path, or a shell-style command line)."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    s = str(value)
    if os.path.isfile(os.path.expanduser(s)):
        return [os.path.expanduser(s)]
    return shlex.split(s)


@dataclass
class LlamaFeatures:
    spec_type: bool = False  # --spec-type exists (2026+ speculative rework)
    draft_n_max_flag: str = "--draft-max"
    parallel: bool = True
    ngram_types: tuple = ()

    @classmethod
    def from_help(cls, text: str) -> "LlamaFeatures":
        f = cls()
        f.spec_type = "--spec-type" in text
        if "--spec-draft-n-max" in text:
            f.draft_n_max_flag = "--spec-draft-n-max"
        elif "--draft-max" not in text and "--draft-n" in text:
            f.draft_n_max_flag = "--draft-n"
        f.parallel = "--parallel" in text or "-np," in text
        m = re.search(r"--spec-type\s+([\w,\-]+)", text)
        if m:
            f.ngram_types = tuple(t for t in m.group(1).split(",") if t.startswith("ngram"))
        return f


def llama_features(cmd: list, timeout: float = 30) -> LlamaFeatures:
    try:
        r = subprocess.run(cmd + ["--help"], capture_output=True, text=True, timeout=timeout)
        return LlamaFeatures.from_help((r.stdout or "") + (r.stderr or ""))
    except (OSError, subprocess.SubprocessError):
        return LlamaFeatures()


@dataclass
class Draft:
    """What to speculate with. kind: none | model | ngram."""

    label: str = "baseline"
    kind: str = "none"
    path: str | None = None  # draft GGUF (llama.cpp) or model id/path (vLLM)
    spec_type: str | None = None  # llama.cpp --spec-type for kind=ngram (default ngram-mod) / vLLM method
    n_max: int | None = None  # tokens drafted per step
    args: list = field(default_factory=list)  # extra server args for this draft only

    @classmethod
    def from_config(cls, d: dict) -> "Draft":
        if not isinstance(d, dict):
            raise ValueError(f"draft entry must be an object, got {d!r}")
        kind = d.get("type") or ("model" if d.get("path") else None)
        if kind in ("draft", "draft-simple"):
            kind = "model"
        if kind and kind.startswith("ngram"):
            spec = d.get("spec_type") or (kind if kind != "ngram" else None)
            kind = "ngram"
        else:
            spec = d.get("spec_type")
        if kind not in ("model", "ngram", "none"):
            raise ValueError(f"draft {d.get('label', d)!r}: give a 'path' (draft model) or 'type': 'ngram'")
        label = d.get("label") or (os.path.basename(d["path"]) if d.get("path") else spec or kind)
        return cls(label=label, kind=kind, path=d.get("path"), spec_type=spec, n_max=d.get("n_max"),
                   args=[str(a) for a in d.get("args", [])])


def auto_ctx(max_tokens: int, prompt_allowance: int = 1024) -> int:
    """Context big enough for the longest built-in prompt plus max_tokens, rounded up to 1024, at least 4096."""
    need = max_tokens + prompt_allowance
    return max(4096, -(-need // 1024) * 1024)


class Server:
    """Base: a subprocess plus readiness polling. Subclasses build the command."""

    name = "server"

    def __init__(self, host: str = "127.0.0.1", port: int = 8080, log_file: str | None = None, env=None):
        self.host, self.port, self.log_file, self.env = host, port, log_file, env
        self.proc: subprocess.Popen | None = None
        self._log = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    @property
    def root_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def build_cmd(self) -> list:
        raise NotImplementedError

    def check_files(self) -> None:
        """Raise FileNotFoundError before launching if a required file is missing."""

    def start(self) -> None:
        self.check_files()
        cmd = self.build_cmd()
        if self.log_file:
            self._log = open(self.log_file, "w", encoding="utf-8", errors="replace")
            out = self._log
        else:
            out = subprocess.DEVNULL
        kwargs = {"start_new_session": True} if os.name != "nt" else {}
        self.proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=self.env, **kwargs)

    def log_tail(self, n: int = 1500) -> str:
        if not self.log_file or not os.path.isfile(self.log_file):
            return ""
        if self._log:
            self._log.flush()
        with open(self.log_file, encoding="utf-8", errors="replace") as f:
            return f.read()[-n:]

    def wait_ready(self, timeout: float = 300, poll: float = 1.0) -> bool:
        """Poll /health (200 = model loaded, 503 = still loading), falling back to /v1/models."""
        deadline = time.monotonic() + timeout
        use_health = True
        while time.monotonic() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                return False
            url = self.root_url + ("/health" if use_health else "/v1/models")
            try:
                with urllib.request.urlopen(url, timeout=3) as r:
                    if r.status == 200:
                        return True
            except urllib.error.HTTPError as e:
                if use_health and e.code != 503:
                    use_health = False
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(poll)
        return False

    def stop(self, timeout: float = 15) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc = None
        if self._log:
            self._log.close()
            self._log = None

    def metrics_text(self) -> str:
        try:
            with urllib.request.urlopen(self.root_url + "/metrics", timeout=5) as r:
                return r.read().decode("utf-8", "replace")
        except (urllib.error.URLError, OSError):
            return ""


class LlamaServer(Server):
    name = "llamacpp"

    def __init__(self, model_path: str, draft: Draft | None = None, llama_bin=None, gpu_layers: int = 99,
                 ctx_size: int = 4096, parallel: int | None = 1, extra_args=None, features: LlamaFeatures | None = None,
                 **kw):
        super().__init__(**kw)
        self.model_path = model_path
        self.draft = draft or Draft()
        if llama_bin:
            self.bin = as_cmd(llama_bin)
        else:
            found = find_llama_server()
            self.bin = [found] if found else []
        self.gpu_layers, self.ctx_size, self.parallel = gpu_layers, ctx_size, parallel
        self.extra_args = [str(a) for a in (extra_args or [])]
        self._features = features

    @property
    def features(self) -> LlamaFeatures:
        if self._features is None:
            self._features = llama_features(self.bin) if self.bin else LlamaFeatures()
        return self._features

    def check_files(self) -> None:
        if not self.bin:
            raise FileNotFoundError("llama-server not found: put it on PATH or set settings.llama_bin")
        if len(self.bin) == 1 and not (os.path.isfile(self.bin[0]) or shutil.which(self.bin[0])):
            raise FileNotFoundError(f"llama-server binary not found at {self.bin[0]}")
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(f"model file not found: {self.model_path}")
        if self.draft.kind == "model" and not os.path.isfile(self.draft.path or ""):
            raise FileNotFoundError(f"draft model file not found: {self.draft.path}")

    def draft_args(self) -> list:
        f = self.features
        d = self.draft
        args = []
        if d.kind == "model":
            if f.spec_type:
                args += ["--spec-type", d.spec_type or "draft-simple"]
            args += ["-md", d.path, "-ngld", str(self.gpu_layers)]
            if d.n_max:
                args += [f.draft_n_max_flag, str(d.n_max)]
        elif d.kind == "ngram":
            if not f.spec_type:
                raise ValueError("this llama-server build has no --spec-type, so it cannot do n-gram drafting; "
                                 "update llama.cpp")
            spec = d.spec_type or "ngram-mod"
            if f.ngram_types and spec not in f.ngram_types:
                raise ValueError(f"llama-server does not know --spec-type {spec}; it offers {', '.join(f.ngram_types)}")
            args += ["--spec-type", spec]
            if d.n_max and spec == "ngram-mod":
                args += ["--spec-ngram-mod-n-max", str(d.n_max)]
        return args + list(d.args)

    def build_cmd(self) -> list:
        cmd = list(self.bin) + ["-m", self.model_path, "--host", self.host, "--port", str(self.port),
                                "-ngl", str(self.gpu_layers), "-c", str(self.ctx_size)]
        if self.parallel and self.features.parallel:
            cmd += ["-np", str(self.parallel)]
        return cmd + self.draft_args() + self.extra_args


def vllm_spec_config(draft: Draft) -> dict | None:
    if draft.kind == "none":
        return None
    n = draft.n_max or (5 if draft.kind == "model" else 4)
    if draft.kind == "ngram":
        return {"method": draft.spec_type if draft.spec_type and draft.spec_type != "ngram-mod" else "ngram",
                "num_speculative_tokens": n, "prompt_lookup_max": 4, "prompt_lookup_min": 2}
    cfg = {"model": draft.path, "num_speculative_tokens": n}
    if draft.spec_type and draft.spec_type != "draft-simple":
        cfg["method"] = draft.spec_type
    return cfg


class VLLMServer(Server):
    name = "vllm"

    def __init__(self, model: str, draft: Draft | None = None, vllm_bin=None, extra_args=None, max_model_len=None,
                 **kw):
        kw.setdefault("port", 8000)
        super().__init__(**kw)
        self.model = model
        self.draft = draft or Draft()
        self.bin = as_cmd(vllm_bin) if vllm_bin else (["vllm"] if shutil.which("vllm") else [])
        self.extra_args = [str(a) for a in (extra_args or [])]
        self.max_model_len = max_model_len

    def check_files(self) -> None:
        if not self.bin:
            raise FileNotFoundError("vllm not found: install vLLM or set settings.vllm_bin")

    def build_cmd(self) -> list:
        cmd = list(self.bin) + ["serve", self.model, "--host", self.host, "--port", str(self.port)]
        if self.max_model_len:
            cmd += ["--max-model-len", str(self.max_model_len)]
        spec = vllm_spec_config(self.draft)
        if spec:
            cmd += ["--speculative-config", json.dumps(spec, separators=(",", ":"))]
        return cmd + list(self.draft.args) + self.extra_args


class CommandServer(Server):
    """Any server started from a command template. Placeholders: {target} {draft} {port} {host}.
    `server_cmd` is used for the baseline, `server_cmd_draft` (if given) for draft runs."""

    name = "command"

    def __init__(self, target: str, draft: Draft | None = None, server_cmd=None, server_cmd_draft=None, **kw):
        super().__init__(**kw)
        self.target = target
        self.draft = draft or Draft()
        self.template = server_cmd
        self.template_draft = server_cmd_draft or server_cmd

    def build_cmd(self) -> list:
        tmpl = self.template_draft if self.draft.kind != "none" else self.template
        if not tmpl:
            raise ValueError("backend 'command' needs settings.server_cmd")
        values = {"target": self.target, "draft": self.draft.path or "", "port": str(self.port), "host": self.host}
        parts = tmpl if isinstance(tmpl, list) else shlex.split(tmpl)
        return [str(p).format(**values) for p in parts] + list(self.draft.args)


def prom_sum(text: str, name: str) -> float | None:
    """Sum every sample of a Prometheus counter (all label sets). None if the metric is absent."""
    total, seen = 0.0, False
    pat = re.compile(r"^" + re.escape(name) + r"(?:\{[^}]*\})?\s+([0-9.eE+\-]+|NaN)\s*$")
    for line in text.splitlines():
        m = pat.match(line.strip())
        if m:
            try:
                total += float(m.group(1))
                seen = True
            except ValueError:
                continue
    return total if seen else None


VLLM_ACCEPTED = ("vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_accepted_tokens")
VLLM_DRAFTED = ("vllm:spec_decode_num_draft_tokens_total", "vllm:spec_decode_num_draft_tokens")


def vllm_spec_counts(text: str) -> tuple:
    """(drafted, accepted) from a vLLM /metrics scrape, or (None, None)."""
    acc = next((v for v in (prom_sum(text, n) for n in VLLM_ACCEPTED) if v is not None), None)
    dra = next((v for v in (prom_sum(text, n) for n in VLLM_DRAFTED) if v is not None), None)
    return dra, acc


def acceptance_from_log(text: str) -> float | None:
    """Last 'draft acceptance rate = X' line in a llama.cpp server log (older builds only print it there)."""
    hits = re.findall(r"draft acceptance rate = ([\d.]+)", text)
    return float(hits[-1]) if hits else None


def make_server(backend: str, target: dict, draft: Draft, settings: dict, port: int, log_file: str | None):
    backend = (backend or "llamacpp").replace("-", "").replace("_", "").lower()
    common = {"host": settings.get("host", "127.0.0.1"), "port": port, "log_file": log_file}
    path = target.get("path") or target.get("model")
    if backend in ("llamacpp", "llama"):
        ctx = settings.get("ctx_size") or auto_ctx(int(settings.get("max_tokens", 512)))
        return LlamaServer(path, draft, llama_bin=settings.get("llama_bin"), gpu_layers=settings.get("gpu_layers", 99),
                           ctx_size=ctx, parallel=settings.get("parallel", 1),
                           extra_args=list(settings.get("extra_args", [])) + list(target.get("args", [])), **common)
    if backend == "vllm":
        return VLLMServer(path, draft, vllm_bin=settings.get("vllm_bin"), max_model_len=settings.get("ctx_size"),
                          extra_args=list(settings.get("extra_args", [])) + list(target.get("args", [])), **common)
    if backend == "command":
        return CommandServer(path, draft, server_cmd=settings.get("server_cmd"),
                             server_cmd_draft=settings.get("server_cmd_draft"), **common)
    raise ValueError(f"unknown backend {backend!r}: use llamacpp, vllm or command")


def describe(cmd: list) -> str:
    return " ".join(shlex.quote(c) for c in cmd) if os.name != "nt" else subprocess.list2cmdline(cmd)


if __name__ == "__main__":  # pragma: no cover
    print(find_llama_server(sys.argv[1] if len(sys.argv) > 1 else None))
