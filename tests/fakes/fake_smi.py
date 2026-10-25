"""Fake nvidia-smi: prints 'power, memory.used, temperature' CSV lines. Loops every --loop-ms=N ms when given."""
import sys
import time


def main(argv):
    loop = next((a for a in argv if a.startswith("--loop-ms")), None)
    line = "200.00, 6144, 61"
    if not loop:
        print(line, flush=True)
        return 0
    ms = int(loop.split("=", 1)[1]) if "=" in loop else 200
    try:
        while True:
            print(line, flush=True)
            time.sleep(ms / 1000.0)
    except (KeyboardInterrupt, BrokenPipeError):
        return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
