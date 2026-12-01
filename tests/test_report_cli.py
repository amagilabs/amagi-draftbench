import json
import os

import pytest

from amagi_draftbench import __version__, cli, prompts, report

UPSTREAM = os.path.join(os.path.dirname(__file__), "..", "results", "upstream")


def write(tmp_path, rows, name="r.json", **meta):
    p = tmp_path / name
    p.write_text(json.dumps({"name": meta.get("name", "t"), "hardware": "gpu", "results": rows}))
    return str(p)


ROWS = [
    {"target": "32B", "draft": None, "decode_tps": 30.0, "vram_peak_mib": 20000, "tok_per_j": 0.1, "mean_w": 300},
    {"target": "32B", "draft": "0.5B", "decode_tps": 45.0, "vram_peak_mib": 21000, "acceptance_rate": 0.7},
    {"target": "32B", "draft": "3B", "decode_tps": 50.0, "vram_peak_mib": 23500, "acceptance_rate": 0.8},
    {"target": "7B", "draft": None, "decode_tps": 100.0, "vram_peak_mib": 6000},
    {"target": "7B", "draft": "0.5B", "decode_tps": 90.0, "vram_peak_mib": 6800, "acceptance_rate": 0.6},
    {"target": "7B", "draft": "broken", "error": "x"},
]


def test_load_skips_errors_and_reads_upstream_files():
    data = report.load([os.path.join(UPSTREAM, "m4max-128gb_llamacpp_qwen25-72b.json")])
    rows = data[0]["rows"]
    base = next(r for r in rows if r["target"] == "72B Q8_0" and r["draft"] is None)
    assert base["decode_tps"] == 6.45  # from upstream mean_tps
    report.fill_speedup(rows)
    best = max((r for r in rows if r["target"] == "72B Q8_0"), key=lambda r: r["speedup"])
    assert best["speedup"] == pytest.approx(19.33 / 6.45, abs=1e-3)


def test_markdown_table(tmp_path):
    md = report.markdown(report.load([write(tmp_path, ROWS)]))
    assert "| 32B | 3B | 50.0 | 1.67x | 80% |" in md
    assert "none (baseline)" in md and "tok/J" in md
    assert "broken" not in md


def test_vram_estimate_when_not_measured():
    g, measured = report.vram_gib({"target_bytes": 4 * report.GIB, "draft_bytes": report.GIB})
    assert g == pytest.approx(6.0) and not measured
    assert report.vram_gib({}) == (None, False)


def test_recommend_per_budget(tmp_path):
    recs = report.recommend(report.load([write(tmp_path, ROWS)]), budgets=[8, 22, 24])
    pick = {(r["budget"], r["target"]): (r["pick"] or {}).get("draft", "NOFIT") for r in recs}
    assert pick[(8, "32B")] == "NOFIT"
    assert pick[(8, "7B")] is None  # baseline is faster than its draft
    assert pick[(22, "32B")] == "0.5B"  # the 3B run peaked at 23500 MiB (22.9 GiB)
    assert pick[(24, "32B")] == "3B"
    text = report.recommend_text(recs)
    assert "8 GB card:" in text and "32B: does not fit" in text
    assert "7B: skip drafts" in text
    assert "draft 3B -> 50.0 tok/s (1.67x vs 30.0 plain, 80% accepted)" in text


def test_recommend_names_a_draft_model_when_ngram_wins(tmp_path):
    rows = ROWS[:3] + [{"target": "32B", "draft": "ngram-mod", "draft_kind": "ngram", "decode_tps": 60.0,
                        "vram_peak_mib": 20000, "acceptance_rate": 0.5}]
    recs = report.recommend(report.load([write(tmp_path, rows)]), budgets=[22])
    assert recs[0]["pick"]["draft"] == "ngram-mod" and recs[0]["model_pick"]["draft"] == "0.5B"
    text = report.recommend_text(recs)
    assert "draft ngram-mod -> 60.0 tok/s (2.00x" in text
    assert "best draft model: 0.5B -> 45.0 tok/s (1.50x" in text
    assert "--by-prompt" in text
    plain = report.recommend_text(report.recommend(report.load([write(tmp_path, ROWS, "p.json")]), budgets=[24]))
    assert "best draft model" not in plain and "n-gram" not in plain


def test_recommend_ignores_gains_below_min_gain(tmp_path):
    rows = [{"target": "M", "draft": None, "decode_tps": 100.0, "vram_peak_mib": 10000},
            {"target": "M", "draft": "ng", "draft_kind": "ngram", "decode_tps": 101.0, "vram_peak_mib": 10000}]
    data = report.load([write(tmp_path, rows)])
    rec = report.recommend(data, budgets=[24])[0]
    assert rec["pick"]["draft"] is None
    assert "M: skip drafts (100.0 tok/s, 9.8 GiB) -- no draft that fits is at least 5% faster" in report.recommend_text([rec])
    assert report.recommend(data, budgets=[24], min_gain=1.0)[0]["pick"]["draft"] == "ng"


def test_html_report(tmp_path):
    page = report.html_report(report.load([write(tmp_path, ROWS)]))
    assert "Plotly.newPlot" in page and '"0.5B"' in page


def test_prompt_sets():
    assert set(prompts.get("default")) == {"code", "json", "list"}
    assert set(prompts.get("all")) == set(prompts.DEFAULT) | set(prompts.EDIT)
    with pytest.raises(ValueError):
        prompts.get("nope")
    assert prompts.custom(["a", "b"]) == {"custom1": "a", "custom2": "b"}


def test_cli_bench_single_server(fake_server, tmp_path, capsys):
    srv = fake_server(tokens=10, draft=True)
    out = tmp_path / "b.json"
    rc = cli.main(["bench", "--url", srv.url, "--prompt", "hello", "--json", str(out)])
    assert rc == 0
    text = capsys.readouterr().out
    assert "model=fake-model" in text and "acceptance_rate" in text
    data = json.loads(out.read_text())
    assert data["server"]["acceptance_rate"] == 0.8


def test_cli_bench_compare(fake_server, capsys):
    plain = fake_server(tokens=10)
    draft = fake_server(tokens=10, draft=True)
    rc = cli.main(["bench", "--url", draft.url, "--compare-url", plain.url, "--warmup", "0"])
    assert rc == 0
    assert "Speedup: 2.00x (100.0 -> 200.0 tok/s)" in capsys.readouterr().out


def test_cli_bench_reports_400_reason(fake_server, capsys):
    srv = fake_server(mode="error400")
    rc = cli.main(["bench", "--url", srv.url, "--warmup", "0"])
    assert rc == 1
    assert "exceeds the available context size" in capsys.readouterr().out


def test_cli_sweep_report_recommend(tmp_path, fake_llama_bin, fake_smi, capsys):
    from conftest import free_port

    t = tmp_path / "t.gguf"
    t.write_bytes(b"x")
    d = tmp_path / "d.gguf"
    d.write_bytes(b"x")
    cfg = {"name": "e2e", "hardware": "fake", "targets": [{"label": "T", "path": str(t)}],
           "drafts": [{"label": "D", "path": str(d)}],
           "settings": {"llama_bin": fake_llama_bin, "port": free_port(), "max_tokens": 8, "prompts": "default"}}
    cp = tmp_path / "cfg.json"
    cp.write_text(json.dumps(cfg))
    res = tmp_path / "out.json"
    smi = " ".join(f'"{a}"' for a in fake_smi)
    rc = cli.main(["sweep", str(cp), "-o", str(res), "--smi", smi, "--pause", "0", "--log-dir", str(tmp_path)])
    assert rc == 0
    text = capsys.readouterr().out
    assert "| T | D | 200.0 | 2.00x | 80% |" in text
    rc = cli.main(["report", str(res), "--html", str(tmp_path / "c.html"), "--md", str(tmp_path / "c.md")])
    assert rc == 0 and (tmp_path / "c.html").exists() and (tmp_path / "c.md").exists()
    capsys.readouterr()
    rc = cli.main(["recommend", str(tmp_path), "--budgets", "4,8"])
    assert rc == 0
    assert "8 GB card:" in capsys.readouterr().out


def test_cli_sweep_config_error(tmp_path, capsys):
    p = tmp_path / "bad.json"
    p.write_text('{"targets": []}')
    assert cli.main(["sweep", str(p)]) == 2
    assert "config error" in capsys.readouterr().out
    assert cli.main(["sweep"]) == 2


def test_cli_dry_run(tmp_path, fake_llama_bin, capsys):
    cfg = {"targets": [{"path": "/m/t.gguf"}], "drafts": [{"type": "ngram"}],
           "settings": {"llama_bin": fake_llama_bin}}
    p = tmp_path / "c.json"
    p.write_text(json.dumps(cfg))
    assert cli.main(["sweep", str(p), "--dry-run"]) == 0
    assert "--spec-type ngram-mod" in capsys.readouterr().out


def test_cli_init_config(tmp_path, capsys):
    out = tmp_path / "c.json"
    assert cli.main(["init-config", "--target", "/m/t.gguf", "--draft", "/m/d.gguf", "--ngram", "-o", str(out)]) == 0
    cfg = json.loads(out.read_text())
    assert [d["label"] for d in cfg["drafts"]] == ["d.gguf", "ngram-mod"]
    assert cli.main(["init-config", "-o", str(out)]) == 1  # no overwrite without --force
    assert cli.main(["init-config"]) == 0
    assert '"targets"' in capsys.readouterr().out


def test_cli_init_config_creates_the_folder(tmp_path):
    out = tmp_path / "configs" / "c.json"
    assert cli.main(["init-config", "-o", str(out)]) == 0
    assert json.loads(out.read_text())["targets"]


def test_cli_find_server(fake_llama_bin, capsys, tmp_path):
    assert cli.main(["find-server", str(tmp_path / "nope")]) == 1


def test_cli_help_and_version(capsys):
    assert cli.main([]) == 0
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert f"amagi-draftbench {__version__}" in capsys.readouterr().out


def test_cli_recommend_bad_budgets(tmp_path, capsys):
    p = write(tmp_path, ROWS)
    assert cli.main(["recommend", p, "--budgets", "x"]) == 2


def test_cli_bench_no_think_and_extra_body(fake_server, capsys):
    srv = fake_server()
    assert cli.main(["bench", "--url", srv.url, "--warmup", "0", "--no-think", "--extra-body", '{"top_k": 1}']) == 0
    body = srv.cfg.requests[0]["body"]
    assert body["chat_template_kwargs"] == {"enable_thinking": False} and body["top_k"] == 1
    assert cli.main(["bench", "--url", srv.url, "--extra-body", "[1]"]) == 2


def test_by_prompt_table(tmp_path):
    rows = [
        {"target": "7B", "draft": None, "decode_tps": 100.0, "requests": [
            {"prompt_id": "code", "server_tps": 100.0}, {"prompt_id": "edit", "server_tps": 100.0}]},
        {"target": "7B", "draft": "ngram", "decode_tps": 300.0, "requests": [
            {"prompt_id": "code", "server_tps": 98.0}, {"prompt_id": "edit", "server_tps": 500.0},
            {"prompt_id": "edit", "server_tps": 700.0}]},
    ]
    md = report.by_prompt(report.load([write(tmp_path, rows)]))
    assert "| Target | Draft | code | edit |" in md
    assert "| 7B | ngram | 98 (1.0x) | 600 (6.0x) |" in md
    assert "| 7B | none (baseline) | 100 | 100 |" in md
    assert cli.main(["report", write(tmp_path, rows, name="b.json"), "--by-prompt"]) == 0
