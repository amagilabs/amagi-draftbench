import io
import json
import os
import time

import pytest

from amagi_draftbench import power, prompts, servers, sweep
from conftest import free_port


def make_cfg(tmp_path, fake_llama_bin, drafts=None, **settings):
    t = tmp_path / "target.gguf"
    t.write_bytes(b"x" * 2048)
    d = tmp_path / "draft.gguf"
    d.write_bytes(b"x" * 512)
    cfg = {
        "name": "unit", "hardware": "fake-gpu", "backend": "llamacpp",
        "targets": [{"label": "T", "path": str(t)}],
        "drafts": drafts if drafts is not None else [{"label": "D", "path": str(d)}, {"label": "NG", "type": "ngram"}],
        "settings": {"llama_bin": fake_llama_bin, "port": free_port(), "max_tokens": 12, "prompts": "default",
                     "warmup": 0, "load_timeout": 30, **settings},
    }
    return sweep.validate_config(cfg)


def test_validate_config_errors():
    with pytest.raises(sweep.ConfigError, match="targets"):
        sweep.validate_config({"targets": []})
    with pytest.raises(sweep.ConfigError, match="needs a 'path'"):
        sweep.validate_config({"targets": [{"label": "x"}]})
    with pytest.raises(sweep.ConfigError, match="duplicate target"):
        sweep.validate_config({"targets": [{"label": "a", "path": "x"}, {"label": "a", "path": "y"}]})
    with pytest.raises(sweep.ConfigError, match="drafts\\[0\\]"):
        sweep.validate_config({"targets": [{"path": "x"}], "drafts": [{"label": "bad"}]})
    with pytest.raises(sweep.ConfigError, match="backend"):
        sweep.validate_config({"targets": [{"path": "x"}], "backend": "ollama"})
    with pytest.raises(sweep.ConfigError, match="prompt set"):
        sweep.validate_config({"targets": [{"path": "x"}], "settings": {"prompts": "nope"}})


def test_load_config_bad_json(tmp_path):
    p = tmp_path / "c.json"
    p.write_text("{nope")
    with pytest.raises(sweep.ConfigError, match="invalid JSON"):
        sweep.load_config(str(p))
    with pytest.raises(sweep.ConfigError, match="not found"):
        sweep.load_config(str(tmp_path / "missing.json"))


def test_plan_order_and_label_default():
    cfg = sweep.validate_config({"targets": [{"path": "/m/a.gguf"}, {"path": "/m/b.gguf"}],
                                 "drafts": [{"path": "/m/d.gguf"}, {"type": "ngram"}]})
    steps = [(t["label"], d.label) for t, d in sweep.plan(cfg)]
    assert steps == [("a.gguf", "baseline"), ("a.gguf", "d.gguf"), ("a.gguf", "ngram"),
                     ("b.gguf", "baseline"), ("b.gguf", "d.gguf"), ("b.gguf", "ngram")]


def test_public_settings_drop_paths():
    s = sweep.public_settings({"llama_bin": "/home/me/llama", "server_cmd": "x", "runs": 2})
    assert s == {"runs": 2}


def test_compare_outputs():
    base = [{"prompt_id": "a", "rep": 1, "text_hash": "h1"}, {"prompt_id": "b", "rep": 1, "text_hash": "h2"}]
    rows = [{"prompt_id": "a", "rep": 1, "text_hash": "h1"}, {"prompt_id": "b", "rep": 1, "text_hash": "zz"}]
    assert sweep.compare_outputs(rows, base) == "1/2"
    assert sweep.compare_outputs(rows, []) is None


def test_finish_row():
    base = {"decode_tps": 50.0, "tok_per_j": 0.2, "requests": [{"prompt_id": "a", "rep": 1, "text_hash": "h"}]}
    row = {"draft": "D", "decode_tps": 80.0, "tok_per_j": 0.3, "requests": [{"prompt_id": "a", "rep": 1,
                                                                             "text_hash": "h"}]}
    sweep.finish_row(row, base)
    assert row["speedup"] == 1.6 and row["tok_per_j_ratio"] == 1.5 and row["output_match"] == "1/1"


def test_default_results_path():
    assert sweep.default_results_path({"hardware": "rtx 3090", "backend": "llamacpp", "name": "q3"}, "r") == \
        os.path.join("r", "rtx-3090_llamacpp_q3.json")


def test_dry_run_prints_commands(tmp_path, fake_llama_bin):
    cfg = make_cfg(tmp_path, fake_llama_bin)
    out = io.StringIO()
    sweep.run_sweep(cfg, str(tmp_path / "r.json"), out=out, dry_run=True)
    text = out.getvalue()
    assert "[1/3] T (baseline)" in text and "-md" in text and "ngram-mod" in text
    assert not (tmp_path / "r.json").exists()


def test_dry_run_says_when_llama_server_is_missing(tmp_path, fake_llama_bin, monkeypatch):
    cfg = make_cfg(tmp_path, fake_llama_bin)
    cfg["settings"].pop("llama_bin")
    monkeypatch.setattr(servers, "find_llama_server", lambda: None)
    out = io.StringIO()
    sweep.run_sweep(cfg, str(tmp_path / "r.json"), out=out, dry_run=True)
    assert out.getvalue().count("llama-server not found: put it on PATH") == 3


def test_full_sweep_with_fake_server_and_power(tmp_path, fake_llama_bin, fake_smi):
    cfg = make_cfg(tmp_path, fake_llama_bin)
    res = tmp_path / "results.json"
    sampler = power.GpuSampler(fake_smi, interval_ms=50).start()
    try:
        rows = sweep.run_sweep(cfg, str(res), sampler=sampler, out=io.StringIO(), pause=0, log_dir=str(tmp_path))
    finally:
        sampler.stop()
    assert [r.get("draft") for r in rows] == [None, "D", "NG"]
    base, d, ng = rows
    assert base["decode_tps"] == pytest.approx(100.0) and base.get("acceptance_rate") is None
    assert d["decode_tps"] == pytest.approx(200.0) and d["speedup"] == pytest.approx(2.0)
    assert d["acceptance_rate"] == pytest.approx(0.8)
    assert d["output_match"] == "3/3"
    assert ng["draft_kind"] == "ngram" and ng["spec_type"] == "ngram-mod"
    assert d["target_bytes"] == 2048 and d["draft_bytes"] == 512
    for r in rows:
        assert r["tok_per_j"] > 0 and r["mean_w"] == pytest.approx(200.0, rel=0.05)
        assert r["core_c_max"] == 61.0
    data = json.loads(res.read_text())
    assert data["hardware"] == "fake-gpu" and "llama_bin" not in data["settings"]
    assert len(data["results"]) == 3


def test_sweep_resumes(tmp_path, fake_llama_bin):
    cfg = make_cfg(tmp_path, fake_llama_bin, drafts=[{"label": "NG", "type": "ngram"}])
    res = str(tmp_path / "r.json")
    sweep.run_sweep(cfg, res, out=io.StringIO(), pause=0)
    out = io.StringIO()
    rows = sweep.run_sweep(cfg, res, out=out, pause=0)
    assert len(rows) == 2
    assert out.getvalue().count("done, skipping") == 2


def test_sweep_skips_target_when_baseline_fails(tmp_path, fake_llama_bin):
    cfg = make_cfg(tmp_path, fake_llama_bin)
    os.remove(cfg["targets"][0]["path"])
    out = io.StringIO()
    rows = sweep.run_sweep(cfg, str(tmp_path / "r.json"), out=out, pause=0)
    assert rows == []
    assert "model file not found" in out.getvalue()
    assert out.getvalue().count("skipped (baseline failed)") == 2


def test_sweep_stops_when_too_hot(tmp_path, fake_llama_bin):
    cfg = make_cfg(tmp_path, fake_llama_bin)
    s = power.GpuSampler("unused", abort_mem_c=100)
    s.feed_temp(101, t=0)
    out = io.StringIO()
    rows = sweep.run_sweep(cfg, str(tmp_path / "r.json"), sampler=s, out=out, pause=0)
    assert rows == [] and "STOP: memory 101" in out.getvalue()


def test_server_crash_is_reported(tmp_path, fake_llama_bin, monkeypatch):
    monkeypatch.setenv("FAKE_LLAMA_CRASH", "1")
    cfg = make_cfg(tmp_path, fake_llama_bin, drafts=[])
    out = io.StringIO()
    rows = sweep.run_sweep(cfg, str(tmp_path / "r.json"), out=out, pause=0, log_dir=str(tmp_path))
    assert rows == [] and "did not become ready" in out.getvalue()


def test_configs_in(tmp_path):
    for n in ("a.json", "example_x.json", "b.json", "c.txt"):
        (tmp_path / n).write_text("{}")
    assert [os.path.basename(p) for p in sweep.configs_in(str(tmp_path))] == ["a.json", "b.json"]


def test_example_configs_are_valid():
    ex = os.path.join(os.path.dirname(__file__), "..", "examples")
    files = [f for f in os.listdir(ex) if f.endswith(".json")]
    assert files
    for f in files:
        cfg = sweep.load_config(os.path.join(ex, f))
        assert sweep.plan(cfg)
        for t, d in sweep.plan(cfg):
            assert isinstance(d, servers.Draft)


def test_cooldown_pauses_are_not_counted_as_energy(tmp_path, fake_llama_bin, fake_smi, monkeypatch):
    cfg = make_cfg(tmp_path, fake_llama_bin, drafts=[])
    sampler = power.GpuSampler(fake_smi, interval_ms=50).start()
    calls = []

    def fake_wait(cool_at, cool_to, out=None, **kw):
        calls.append((cool_at, cool_to))
        time.sleep(0.3)  # idle time between requests that tok/J must ignore
        return 0.3

    monkeypatch.setattr(sampler, "wait_cool", fake_wait)
    try:
        rows = sweep.run_sweep(cfg, str(tmp_path / "r.json"), sampler=sampler, out=io.StringIO(), pause=0,
                               cool_at=100)
    finally:
        sampler.stop()
    row = rows[0]
    assert calls == [(100, 92)] * 3
    assert row["cooldown_s"] == pytest.approx(0.9)
    busy = sum(r["total_time"] for r in row["requests"])
    assert row["energy_j"] < 200.0 * (busy + 0.5)  # fake GPU draws 200 W; pauses would add ~180 J
    assert row["mean_w"] == pytest.approx(200.0, rel=0.1)


def test_too_hot_mid_run_stops_and_saves_nothing(tmp_path, fake_llama_bin, monkeypatch):
    cfg = make_cfg(tmp_path, fake_llama_bin)
    s = power.GpuSampler("unused", abort_mem_c=106)
    calls = []

    def fake_wait(cool_at, cool_to, out=None, **kw):
        calls.append(1)
        if len(calls) == 2:
            s.feed_temp(107)  # crosses the limit during request 1
        return 0.0

    monkeypatch.setattr(s, "wait_cool", fake_wait)
    out = io.StringIO()
    res = tmp_path / "r.json"
    rows = sweep.run_sweep(cfg, str(res), sampler=s, out=out, pause=0, cool_at=100)
    assert rows == [] and not res.exists()
    text = out.getvalue()
    assert "stopped: memory 107 C >= 106 C" in text and "Nothing from this run was saved" in text
    assert "request 3/3" not in text and "[2/3]" not in text


def test_ngram_gets_a_fresh_server_per_request(tmp_path, fake_llama_bin, monkeypatch):
    cfg = make_cfg(tmp_path, fake_llama_bin, drafts=[{"label": "NG", "type": "ngram"}])
    cfg["settings"]["runs"] = 2
    starts = []
    real_start = servers.LlamaServer.start

    def counting_start(self):
        starts.append(self.draft.kind)
        return real_start(self)

    monkeypatch.setattr(servers.LlamaServer, "start", counting_start)
    out = io.StringIO()
    rows = sweep.run_sweep(cfg, str(tmp_path / "r.json"), out=out, pause=0)
    n = len(prompts.get(cfg["settings"]["prompts"]))
    assert starts.count("none") == 1  # baseline: one server for every request
    assert starts.count("ngram") == 2 * n  # n-gram: one server per scored request
    ng = next(r for r in rows if r["draft_kind"] == "ngram")
    assert ng["ngram_cold"] is True and len(ng["requests"]) == 2 * n
    assert [q["rep"] for q in ng["requests"]] == [1] * n + [2] * n
    assert f"request {2 * n}/{2 * n}" in out.getvalue()

    cfg["settings"]["ngram_cold"] = False
    starts.clear()
    sweep.run_sweep(cfg, str(tmp_path / "r2.json"), out=io.StringIO(), pause=0)
    assert starts.count("ngram") == 1
