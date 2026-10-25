import os
import sys

import pytest

FAKES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fakes")
sys.path.insert(0, FAKES)

from openai_handler import FakeConfig, FakeServer  # noqa: E402


@pytest.fixture
def fake_server():
    """Start a fake OpenAI-compatible server; call with FakeConfig kwargs."""
    started = []

    def start(**kw):
        srv = FakeServer(FakeConfig(**kw)).__enter__()
        started.append(srv)
        return srv

    yield start
    for s in started:
        s.__exit__(None, None, None)


@pytest.fixture
def fake_llama_bin():
    return [sys.executable, os.path.join(FAKES, "fake_llama_server.py")]


@pytest.fixture
def fake_smi():
    return [sys.executable, os.path.join(FAKES, "fake_smi.py")]


def free_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
