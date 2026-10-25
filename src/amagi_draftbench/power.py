"""GPU power, VRAM and temperature sampling through nvidia-smi, for tokens-per-joule and peak VRAM.

nvidia-smi can be local or remote: pass e.g. `ssh gpu-box nvidia-smi`. An optional temperature command
(for GDDR6X junction temperature on RTX 30/40 cards, which nvidia-smi does not report) can abort a sweep
before the memory gets too hot.
"""
from __future__ import annotations

import re
import shlex
import subprocess
import threading
import time

FIELDS = "power.draw,memory.used,temperature.gpu"


def parse_smi_line(line: str):
    """'123.45, 20480, 61' -> (123.45, 20480.0, 61.0); None for headers, blanks and [N/A]."""
    parts = [p.strip() for p in line.strip().split(",")]
    if len(parts) < 3:
        return None
    try:
        return tuple(float(p) for p in parts[:3])
    except ValueError:
        return None


def parse_temp(text: str):
    """Last temperature in command output: '... 92°C' / '92 C' / a bare '92'. None if there is none."""
    hits = re.findall(r"(\d+(?:\.\d+)?)\s*(?:°\s*C|C\b)", text)
    if hits:
        return float(hits[-1])
    bare = text.strip()
    try:
        return float(bare)
    except ValueError:
        return None


def energy_j(samples, t0: float, t1: float) -> float:
    """Trapezoid integral of watts over [t0, t1]; samples are (t, watts, ...) sorted by t. Endpoints are
    interpolated so a short window between two samples still gets its share."""
    pts = [(s[0], s[1]) for s in samples]
    if len(pts) < 2 or t1 <= t0:
        return 0.0

    def at(t):
        if t <= pts[0][0]:
            return pts[0][1]
        for (ta, wa), (tb, wb) in zip(pts, pts[1:]):
            if ta <= t <= tb:
                return wa + (wb - wa) * (t - ta) / (tb - ta) if tb > ta else wa
        return pts[-1][1]

    xs = [(t0, at(t0))] + [p for p in pts if t0 < p[0] < t1] + [(t1, at(t1))]
    return sum((tb - ta) * (wa + wb) / 2 for (ta, wa), (tb, wb) in zip(xs, xs[1:]))


def window_stats(samples, temps, t0: float, t1: float) -> dict:
    inside = [s for s in samples if t0 <= s[0] <= t1]
    e = energy_j(samples, t0, t1)
    return {
        "energy_j": round(e, 1),
        "mean_w": round(e / (t1 - t0), 1) if t1 > t0 and e else None,
        "peak_w": max((s[1] for s in inside), default=None),
        "vram_used_mib_max": max((s[2] for s in inside), default=None),
        "core_c_max": max((s[3] for s in inside), default=None),
        "mem_c_max": max((c for t, c in temps if t0 - 3 <= t <= t1 + 3), default=None),
        "samples": len(inside),
    }


class TooHot(RuntimeError):
    """Raised between requests once a temperature limit has been crossed."""


class GpuSampler:
    """Background `nvidia-smi --query-gpu=... --loop-ms=N`. `too_hot` is set when a limit is crossed."""

    def __init__(self, smi_cmd="nvidia-smi", gpu: int = 0, interval_ms: int = 200, temp_cmd=None,
                 abort_core_c: float | None = None, abort_mem_c: float | None = None, temp_every: float = 2.0):
        self.smi = shlex.split(smi_cmd) if isinstance(smi_cmd, str) else list(smi_cmd)
        self.gpu, self.interval_ms = gpu, interval_ms
        self.temp_cmd = (shlex.split(temp_cmd) if isinstance(temp_cmd, str) else temp_cmd) if temp_cmd else None
        self.abort_core_c, self.abort_mem_c, self.temp_every = abort_core_c, abort_mem_c, temp_every
        self.samples = []  # (t, watts, mem_mib, core_c)
        self.temps = []  # (t, mem_c)
        self.too_hot = None
        self.error = None
        self._stop = threading.Event()
        self.proc = None

    def command(self) -> list:
        return self.smi + ["-i", str(self.gpu), f"--query-gpu={FIELDS}", "--format=csv,noheader,nounits",
                           f"--loop-ms={self.interval_ms}"]

    def snapshot(self, timeout: float = 30):
        """One reading (watts, mem_mib, core_c) without the loop, or None."""
        cmd = self.smi + ["-i", str(self.gpu), f"--query-gpu={FIELDS}", "--format=csv,noheader,nounits"]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
        except (OSError, subprocess.SubprocessError):
            return None
        for line in out.splitlines():
            v = parse_smi_line(line)
            if v:
                return v
        return None

    def start(self) -> "GpuSampler":
        try:
            self.proc = subprocess.Popen(self.command(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                         text=True, bufsize=1)
        except OSError as e:
            self.error = str(e)
            return self
        threading.Thread(target=self._read, daemon=True).start()
        if self.temp_cmd:
            threading.Thread(target=self._temps, daemon=True).start()
        return self

    def feed(self, line: str, t: float | None = None) -> None:
        v = parse_smi_line(line)
        if not v:
            return
        self.samples.append((time.time() if t is None else t, *v))
        if self.abort_core_c and v[2] >= self.abort_core_c and not self.too_hot:
            self.too_hot = f"GPU core {v[2]:.0f} C >= {self.abort_core_c:.0f} C"

    def feed_temp(self, c: float, t: float | None = None) -> None:
        self.temps.append((time.time() if t is None else t, c))
        if self.abort_mem_c and c >= self.abort_mem_c and not self.too_hot:
            self.too_hot = f"memory {c:.0f} C >= {self.abort_mem_c:.0f} C"

    def latest_temps(self):
        """(core C, memory C) from the newest readings, None where there is no reading."""
        core = self.samples[-1][3] if self.samples else None
        mem = self.temps[-1][1] if self.temps else None
        return core, mem

    def wait_cool(self, cool_at: float, cool_to: float, out=None, max_wait: float = 900, poll: float = 2.0,
                  sleep=time.sleep) -> float:
        """If the memory (or core) temperature is at or above `cool_at`, wait until both are at or below
        `cool_to`. Returns the seconds spent waiting. Gives up after `max_wait`."""
        def hot(limit):
            return any(c is not None and c >= limit for c in self.latest_temps())

        if not hot(cool_at):
            return 0.0
        core, mem = self.latest_temps()
        if out is not None:
            out.write(f"\n  cooling down (core {core} C, memory {mem} C) to {cool_to:g} C ... ")
            out.flush()
        waited = 0.0
        while waited < max_wait and any(c is not None and c > cool_to for c in self.latest_temps()):
            sleep(poll)
            waited += poll
        if out is not None:
            out.write(f"{waited:.0f}s\n")
        return waited

    def _read(self):
        for line in self.proc.stdout:
            if self._stop.is_set():
                break
            self.feed(line)

    def _temps(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(self.temp_cmd, capture_output=True, text=True, timeout=10,
                                     encoding="utf-8", errors="replace").stdout
                c = parse_temp(out.replace("\r", "\n"))
                if c is not None:
                    self.feed_temp(c)
            except (OSError, subprocess.SubprocessError):
                pass
            self._stop.wait(self.temp_every)

    def stop(self) -> None:
        self._stop.set()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def window(self, t0: float, t1: float) -> dict:
        return window_stats(self.samples, self.temps, t0, t1)
