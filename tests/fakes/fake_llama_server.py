"""Fake llama-server executable for sweep tests: answers --help like a 2026 build, then serves the fake API.

A draft model (-md) or n-gram spec type makes it report faster decoding and draft stats. Each launch's argv is
appended (one JSON line) to the file named by FAKE_LLAMA_ARGV_LOG, if set.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openai_handler import FakeConfig, FakeServer  # noqa: E402

HELP = """usage: llama-server [options]
-m,    --model FNAME                    model path
-np,   --parallel N                     number of server slots (default: -1, -1 = auto)
--spec-type none,draft-simple,draft-eagle3,ngram-simple,ngram-map-k,ngram-mod,ngram-cache
                                        speculative decoding type (default: none)
-md,   --spec-draft-model FNAME         draft model for speculative decoding
--spec-draft-n-max N                    max tokens to draft (default: 3)
--spec-ngram-mod-n-max N                max tokens for ngram-mod (default: 8)
"""


def main(argv):
    if "--help" in argv:
        print(HELP)
        return 0
    log = os.environ.get("FAKE_LLAMA_ARGV_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(argv) + "\n")
    port = int(argv[argv.index("--port") + 1])
    host = argv[argv.index("--host") + 1] if "--host" in argv else "127.0.0.1"
    draft = "-md" in argv or ("--spec-type" in argv and argv[argv.index("--spec-type") + 1] != "none")
    if os.environ.get("FAKE_LLAMA_CRASH"):
        print("error: failed to load model", flush=True)
        return 1
    print(f"main: server is listening on http://{host}:{port}", flush=True)
    srv = FakeServer(FakeConfig(draft=draft), host=host, port=port)
    try:
        srv.httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
