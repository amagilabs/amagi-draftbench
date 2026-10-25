import json
import os

import pytest

from amagi_draftbench import servers

NEW_HELP = """--spec-type none,draft-simple,draft-eagle3,ngram-simple,ngram-map-k,ngram-mod,ngram-cache
-md, --spec-draft-model FNAME
--spec-draft-n-max N
-np, --parallel N"""
OLD_HELP = """-md, --model-draft FNAME
--draft-max, --draft-n N
-np, --parallel N"""


def test_find_llama_server_returns_full_path_from_path_issue4():
    """Upstream #4: autodetect returned bare 'llama-server', which then failed the isfile check."""
    which = {"llama-server": "/usr/bin/llama-server"}.get
    assert servers.find_llama_server(which=which, isfile=lambda p: False) == "/usr/bin/llama-server"


def test_find_llama_server_explicit_and_candidates():
    assert servers.find_llama_server("/x/llama-server", which=lambda p: None,
                                     isfile=lambda p: p == "/x/llama-server") == "/x/llama-server"
    assert servers.find_llama_server("/missing", which=lambda p: None, isfile=lambda p: False) is None
    home = os.path.expanduser("~/llama.cpp/build/bin/llama-server")
    assert servers.find_llama_server(which=lambda p: None, isfile=lambda p: p == home) == home
    assert servers.find_llama_server(which=lambda p: None, isfile=lambda p: False) is None


def test_features_from_help():
    new = servers.LlamaFeatures.from_help(NEW_HELP)
    assert new.spec_type and new.draft_n_max_flag == "--spec-draft-n-max"
    assert new.ngram_types == ("ngram-simple", "ngram-map-k", "ngram-mod", "ngram-cache")
    old = servers.LlamaFeatures.from_help(OLD_HELP)
    assert not old.spec_type and old.draft_n_max_flag == "--draft-max" and old.ngram_types == ()


@pytest.mark.parametrize("cfg,kind,spec", [
    ({"path": "/d.gguf"}, "model", None),
    ({"type": "ngram"}, "ngram", None),
    ({"type": "ngram-simple"}, "ngram", "ngram-simple"),
    ({"type": "ngram", "spec_type": "ngram-cache"}, "ngram", "ngram-cache"),
    ({"type": "draft-simple", "path": "/d.gguf"}, "model", None),
])
def test_draft_from_config(cfg, kind, spec):
    d = servers.Draft.from_config(cfg)
    assert d.kind == kind and d.spec_type == spec


def test_draft_from_config_rejects_garbage():
    with pytest.raises(ValueError):
        servers.Draft.from_config({"label": "x"})
    with pytest.raises(ValueError):
        servers.Draft.from_config("nope")


def test_auto_ctx():
    assert servers.auto_ctx(512) == 4096
    assert servers.auto_ctx(4000) == 5120
    assert servers.auto_ctx(1024) == 4096


def llama(draft=None, help_text=NEW_HELP, **kw):
    return servers.LlamaServer("/t.gguf", draft, llama_bin=["llama-server"],
                               features=servers.LlamaFeatures.from_help(help_text), **kw)


def test_llama_cmd_baseline_has_single_slot_issue5():
    cmd = llama().build_cmd()
    assert cmd[:3] == ["llama-server", "-m", "/t.gguf"]
    assert cmd[cmd.index("-np") + 1] == "1"
    assert "--spec-type" not in cmd


def test_llama_cmd_draft_new_build():
    cmd = llama(servers.Draft("d", "model", "/d.gguf", n_max=8)).build_cmd()
    assert cmd[cmd.index("--spec-type") + 1] == "draft-simple"
    assert cmd[cmd.index("-md") + 1] == "/d.gguf"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "8"


def test_llama_cmd_draft_old_build():
    cmd = llama(servers.Draft("d", "model", "/d.gguf", n_max=8), help_text=OLD_HELP).build_cmd()
    assert "--spec-type" not in cmd
    assert cmd[cmd.index("--draft-max") + 1] == "8"


def test_llama_cmd_ngram():
    cmd = llama(servers.Draft("ng", "ngram", n_max=12)).build_cmd()
    assert cmd[cmd.index("--spec-type") + 1] == "ngram-mod"
    assert cmd[cmd.index("--spec-ngram-mod-n-max") + 1] == "12"
    assert "-md" not in cmd


def test_llama_ngram_needs_new_build_and_known_type():
    with pytest.raises(ValueError, match="update llama.cpp"):
        llama(servers.Draft("ng", "ngram"), help_text=OLD_HELP).build_cmd()
    with pytest.raises(ValueError, match="does not know"):
        llama(servers.Draft("ng", "ngram", spec_type="ngram-bogus")).build_cmd()


def test_llama_extra_and_per_draft_args():
    d = servers.Draft("d", "model", "/d.gguf", args=["-ts", "1,0"])
    cmd = llama(d, extra_args=["--flash-attn", "on"]).build_cmd()
    assert cmd[-4:] == ["-ts", "1,0", "--flash-attn", "on"]


def test_llama_check_files(tmp_path):
    t = tmp_path / "t.gguf"
    t.write_bytes(b"x")
    s = servers.LlamaServer(str(t), servers.Draft("d", "model", str(tmp_path / "nope.gguf")),
                            llama_bin=[os.sys.executable, "x"], features=servers.LlamaFeatures())
    with pytest.raises(FileNotFoundError, match="draft model"):
        s.check_files()
    s2 = servers.LlamaServer(str(tmp_path / "missing.gguf"), llama_bin=[os.sys.executable, "x"])
    with pytest.raises(FileNotFoundError, match="model file"):
        s2.check_files()


def test_vllm_cmd_issue6():
    s = servers.VLLMServer("Qwen/Qwen3-8B", servers.Draft("d", "model", "Qwen/Qwen3-0.6B", n_max=4),
                           vllm_bin=["vllm"], max_model_len=4096)
    cmd = s.build_cmd()
    assert cmd[:3] == ["vllm", "serve", "Qwen/Qwen3-8B"]
    assert s.port == 8000
    spec = json.loads(cmd[cmd.index("--speculative-config") + 1])
    assert spec == {"model": "Qwen/Qwen3-0.6B", "num_speculative_tokens": 4}
    assert cmd[cmd.index("--max-model-len") + 1] == "4096"


def test_vllm_ngram_and_baseline():
    assert servers.vllm_spec_config(servers.Draft()) is None
    ng = servers.vllm_spec_config(servers.Draft("ng", "ngram"))
    assert ng["method"] == "ngram" and ng["prompt_lookup_max"] == 4
    base = servers.VLLMServer("m", vllm_bin=["vllm"]).build_cmd()
    assert "--speculative-config" not in base


def test_command_backend_placeholders_issue1():
    s = servers.CommandServer("mlx-community/Qwen3-8B-4bit", servers.Draft("d", "model", "mlx-community/Qwen3-0.6B"),
                              server_cmd="mlx_lm.server --model {target} --port {port}",
                              server_cmd_draft="mlx_lm.server --model {target} --draft-model {draft} --port {port}",
                              port=9100)
    assert s.build_cmd() == ["mlx_lm.server", "--model", "mlx-community/Qwen3-8B-4bit", "--draft-model",
                             "mlx-community/Qwen3-0.6B", "--port", "9100"]
    s.draft = servers.Draft()
    assert "--draft-model" not in s.build_cmd()
    with pytest.raises(ValueError):
        servers.CommandServer("t").build_cmd()


def test_prometheus_and_vllm_counts():
    text = """# HELP x
vllm:spec_decode_num_draft_tokens_total{model_name="a"} 100.0
vllm:spec_decode_num_draft_tokens_total{model_name="b"} 20
vllm:spec_decode_num_accepted_tokens_total{model_name="a"} 60.0
other 5"""
    assert servers.vllm_spec_counts(text) == (120.0, 60.0)
    assert servers.vllm_spec_counts("") == (None, None)
    assert servers.prom_sum(text, "other") == 5.0


def test_acceptance_from_log():
    log = "draft acceptance rate = 0.50000\n...\ndraft acceptance rate = 0.71234 (  57 accepted /   80 generated)"
    assert servers.acceptance_from_log(log) == pytest.approx(0.71234)
    assert servers.acceptance_from_log("nothing") is None


def test_make_server_dispatch():
    d = servers.Draft()
    s = servers.make_server("llama.cpp".replace(".", ""), {"path": "/t.gguf", "args": ["-fa", "on"]}, d,
                            {"llama_bin": ["x"], "max_tokens": 4000, "extra_args": ["--mlock"]}, 8081, None)
    assert isinstance(s, servers.LlamaServer) and s.ctx_size == 5120 and s.extra_args == ["--mlock", "-fa", "on"]
    assert isinstance(servers.make_server("vllm", {"model": "m"}, d, {"vllm_bin": "vllm"}, 8000, None),
                      servers.VLLMServer)
    assert isinstance(servers.make_server("command", {"path": "t"}, d, {"server_cmd": "x"}, 1, None),
                      servers.CommandServer)
    with pytest.raises(ValueError):
        servers.make_server("ollama", {"path": "t"}, d, {}, 1, None)


def test_server_lifecycle_with_fake_binary(tmp_path, fake_llama_bin):
    from conftest import free_port

    t = tmp_path / "t.gguf"
    t.write_bytes(b"x")
    log = tmp_path / "server.log"
    s = servers.LlamaServer(str(t), llama_bin=fake_llama_bin, port=free_port(), log_file=str(log))
    s.start()
    try:
        assert s.wait_ready(timeout=30, poll=0.2)
    finally:
        s.stop()
    assert "listening" in log.read_text()
    assert s.features.spec_type  # read from the fake's --help


def test_wait_ready_detects_crash(tmp_path, fake_llama_bin, monkeypatch):
    from conftest import free_port

    t = tmp_path / "t.gguf"
    t.write_bytes(b"x")
    monkeypatch.setenv("FAKE_LLAMA_CRASH", "1")
    s = servers.LlamaServer(str(t), llama_bin=fake_llama_bin, port=free_port(), log_file=str(tmp_path / "l.log"))
    s.start()
    try:
        assert s.wait_ready(timeout=20, poll=0.2) is False
    finally:
        s.stop()
    assert "failed to load" in s.log_tail()
