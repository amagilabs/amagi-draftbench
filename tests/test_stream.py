import io

import pytest

from amagi_draftbench import bench, stream


def chunks(*deltas, timings=None, usage=None):
    out = [{"choices": [{"delta": d, "finish_reason": None}]} for d in deltas]
    last = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
    if timings:
        last["timings"] = timings
    out.append(last)
    if usage:
        out.append({"choices": [], "usage": usage})
    return out


class Clock:
    def __init__(self, step=0.1):
        self.t, self.step = 0.0, step

    def __call__(self):
        self.t += self.step
        return self.t


@pytest.mark.parametrize("url,want", [
    ("http://h:8080", "http://h:8080/v1"),
    ("http://h:8080/", "http://h:8080/v1"),
    ("h:8080/v1", "http://h:8080/v1"),
    ("http://h:8080/v1/chat/completions", "http://h:8080/v1"),
])
def test_normalize_base_url(url, want):
    assert stream.normalize_base_url(url) == want


def test_reasoning_tokens_count_issue3():
    """Upstream #3: a thinking model that only streams reasoning_content used to report 0.0 tok/s."""
    m = stream.parse_stream(chunks(*[{"reasoning_content": "x"}] * 5), t_start=0.0, clock=Clock())
    assert m.completion_tokens == 5
    assert m.client_tps > 0
    assert m.ttft < m.total_time
    assert m.text == "" and m.reasoning == "xxxxx"  # counted, kept apart from the answer


def test_reasoning_field_variant_and_content_text():
    m = stream.parse_stream(chunks({"reasoning": "a"}, {"content": "b"}, {"content": "c"}), 0.0, clock=Clock())
    assert m.completion_tokens == 3
    assert m.text == "bc"


def test_usage_and_timings_win_over_chunk_count():
    t = {"predicted_n": 40, "predicted_ms": 400.0, "predicted_per_second": 100.0, "draft_n": 30,
         "draft_n_accepted": 21, "prompt_n": 9}
    m = stream.parse_stream(chunks({"content": "a"}, timings=t, usage={"completion_tokens": 40,
                                                                       "prompt_tokens": 9}), 0.0, clock=Clock())
    assert m.completion_tokens == 40
    assert m.server_tps == 100.0
    assert (m.draft_n, m.draft_accepted) == (30, 21)
    assert m.prompt_tokens == 9


def test_no_draft_stats_without_draft():
    m = stream.parse_stream(chunks({"content": "a"}, timings={"predicted_n": 1, "predicted_ms": 1.0}), 0.0,
                            clock=Clock())
    assert m.draft_n is None and m.draft_accepted is None


def test_error_chunk_raises():
    with pytest.raises(stream.ServerError, match="boom"):
        stream.parse_stream([{"error": {"message": "boom"}}], 0.0, clock=Clock())


def test_iter_sse_skips_junk_and_stops_at_done():
    lines = [b": keep-alive", b"data: {\"a\": 1}", b"data: not json", b"", b"data: [DONE]", b"data: {\"b\": 2}"]
    assert list(stream.iter_sse(lines)) == [{"a": 1}]


@pytest.mark.parametrize("body,want", [
    (b'{"error": {"message": "context too small"}}', "context too small"),
    (b'{"detail": "x"}', '{"detail": "x"}'),
    (b"plain text", "plain text"),
    (b"", "(empty body)"),
])
def test_error_message(body, want):
    assert stream.error_message(body) == want


def test_stream_chat_against_fake_server(fake_server):
    srv = fake_server(tokens=8, draft=True)
    m = stream.stream_chat(srv.url, "fake-model", "hi", max_tokens=8, prompt_id="p")
    assert m.completion_tokens == 8
    assert m.draft_n == 10 and m.draft_accepted == 8
    assert m.server_tps == pytest.approx(200.0)
    body = srv.cfg.requests[0]["body"]
    assert body["stream"] is True and body["seed"] == 42 and body["max_tokens"] == 8


def test_400_shows_server_message_issue5(fake_server):
    """Upstream #5: a bare '400 Bad Request' hid the reason. The server's message comes through now."""
    srv = fake_server(mode="error400")
    with pytest.raises(stream.ServerError) as e:
        stream.stream_chat(srv.url, "m", "hi")
    assert e.value.status == 400
    assert "exceeds the available context size" in str(e.value)


def test_503_is_retried(fake_server):
    srv = fake_server(fail_503=2)
    resp = stream.open_stream(srv.url + "/v1/chat/completions", {"stream": True, "max_tokens": 2}, None, 10,
                              sleep=lambda s: None)
    with resp:
        m = stream.parse_stream(stream.iter_sse(resp), 0.0)
    assert m.completion_tokens == 2
    assert len(srv.cfg.requests) == 3


def test_api_key_is_sent(fake_server):
    srv = fake_server()
    stream.stream_chat(srv.url, "m", "hi", api_key="sekrit")
    assert srv.cfg.requests[0]["auth"] == "Bearer sekrit"


def test_list_models_and_pick_model(fake_server):
    srv = fake_server(model_id="qwen3")
    assert stream.list_models(srv.url) == ["qwen3"]
    assert bench.pick_model(srv.url, None) == "qwen3"
    assert bench.pick_model(srv.url, "given") == "given"
    assert stream.list_models("http://127.0.0.1:9") == []


def test_run_bench_collects_and_reports(fake_server):
    srv = fake_server(tokens=10, draft=True)
    out = io.StringIO()
    s = bench.run_bench("t", srv.url, "m", {"a": "x", "b": "y"}, runs=2, max_tokens=10, out=out)
    assert len(s.metrics) == 4 and not s.errors
    assert s.decode_source == "server"
    assert s.decode_tps == pytest.approx(200.0)
    assert s.acceptance_rate == pytest.approx(0.8)
    summ = s.summary()
    assert summ["gen_tokens"] == 40 and summ["draft_n"] == 40 and summ["draft_accepted"] == 32
    assert "acceptance_rate" in s.table()
    assert "request 4/4" in out.getvalue()


def test_run_bench_records_errors(fake_server):
    srv = fake_server(mode="error400")
    s = bench.run_bench("t", srv.url, "m", {"a": "x"}, out=io.StringIO())
    assert not s.metrics and len(s.errors) == 1
    assert s.decode_tps is None
    assert s.summary()["errors"] == 1


def test_client_side_tps_when_no_timings(fake_server):
    srv = fake_server(timings=False, tokens=6)
    s = bench.run_bench("t", srv.url, "m", {"a": "x"}, out=io.StringIO())
    assert s.decode_source == "client"
    assert s.decode_tps and s.decode_tps > 0
    assert s.acceptance_rate is None


def test_extra_body_is_merged(fake_server):
    srv = fake_server()
    stream.stream_chat(srv.url, "m", "hi", extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    assert srv.cfg.requests[0]["body"]["chat_template_kwargs"] == {"enable_thinking": False}


def test_as_dict_drops_text_unless_asked():
    m = stream.parse_stream(chunks({"reasoning": "r"}, {"content": "c"}), 0.0, clock=Clock())
    assert "text" not in m.as_dict() and "reasoning" not in m.as_dict()
    assert m.as_dict(keep_text=True)["reasoning"] == "r"
