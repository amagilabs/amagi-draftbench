# Changelog

## 0.1.1 (2026-12-01)

Test-only release. No change to the tool.

- `test_sampler_with_fake_smi` no longer sleeps a fixed second and hopes for three samples. It waits (up to 30 s) for the fake `nvidia-smi` to start, then for three samples inside the measured window, so a busy machine no longer fails it.
- `test_cli_help_and_version` checks the version string against `__version__` instead of a hard-coded number.

## 0.1.0 (2026-10-25)

First release.
