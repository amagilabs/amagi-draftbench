import time

import pytest

from amagi_draftbench import power


def test_parse_smi_line():
    assert power.parse_smi_line("123.45, 20480, 61") == (123.45, 20480.0, 61.0)
    assert power.parse_smi_line("[N/A], 1, 2") is None
    assert power.parse_smi_line("power.draw [W]") is None
    assert power.parse_smi_line("") is None


@pytest.mark.parametrize("text,want", [
    ("GPU 0: 92°C", 92.0),
    ("vram 88 C\nvram 90 C", 90.0),
    ("  97\n", 97.0),
    ("no temp here", None),
])
def test_parse_temp(text, want):
    assert power.parse_temp(text) == want


def test_energy_constant_power():
    samples = [(t, 100.0) for t in range(0, 11)]
    assert power.energy_j(samples, 0, 10) == pytest.approx(1000.0)
    assert power.energy_j(samples, 2.5, 4.5) == pytest.approx(200.0)


def test_energy_ramp_and_interpolated_ends():
    samples = [(0.0, 0.0), (10.0, 100.0)]
    assert power.energy_j(samples, 0, 10) == pytest.approx(500.0)
    # 2..4 s on a ramp of 10 W/s: average 30 W over 2 s
    assert power.energy_j(samples, 2, 4) == pytest.approx(60.0)


def test_energy_degenerate():
    assert power.energy_j([(0, 5.0)], 0, 1) == 0.0
    assert power.energy_j([(0, 5.0), (1, 5.0)], 1, 1) == 0.0


def test_window_stats():
    samples = [(0, 100.0, 1000.0, 50.0), (1, 300.0, 9000.0, 70.0), (2, 100.0, 2000.0, 60.0)]
    w = power.window_stats(samples, [(1.0, 90.0), (50.0, 99.0)], 0, 2)
    assert w["energy_j"] == pytest.approx(400.0)
    assert w["mean_w"] == pytest.approx(200.0)
    assert w["peak_w"] == 300.0 and w["vram_used_mib_max"] == 9000.0 and w["core_c_max"] == 70.0
    assert w["mem_c_max"] == 90.0  # the 99 C reading is outside the window


def test_sampler_abort_flags():
    s = power.GpuSampler("nvidia-smi", abort_core_c=87, abort_mem_c=106)
    s.feed("200, 1000, 80", t=1)
    assert s.too_hot is None
    s.feed_temp(105, t=1)
    assert s.too_hot is None
    s.feed_temp(106, t=2)
    assert "memory 106" in s.too_hot
    s2 = power.GpuSampler("nvidia-smi", abort_core_c=87)
    s2.feed("200, 1000, 88", t=1)
    assert "core 88" in s2.too_hot


def test_sampler_command_and_remote_string():
    s = power.GpuSampler("ssh box nvidia-smi", gpu=1, interval_ms=250)
    cmd = s.command()
    assert cmd[:3] == ["ssh", "box", "nvidia-smi"]
    assert "-i" in cmd and cmd[cmd.index("-i") + 1] == "1"
    assert "--loop-ms=250" in cmd


def test_sampler_with_fake_smi(fake_smi):
    s = power.GpuSampler(fake_smi, interval_ms=50)
    assert s.snapshot() == (200.0, 6144.0, 61.0)
    s.start()

    def wait_for(cond, deadline=30.0):
        # Poll instead of sleeping a fixed time: a loaded machine can take over a second to start Python.
        end = time.time() + deadline
        while not cond() and time.time() < end:
            time.sleep(0.02)
        return cond()

    try:
        assert wait_for(lambda: len(s.samples) >= 1), "fake nvidia-smi produced no sample within 30 s"
        t0 = time.time()  # a sample before t0, so the window start is bracketed
        assert wait_for(lambda: sum(1 for x in s.samples if x[0] > t0) >= 3), "fewer than 3 samples within 30 s"
        t1 = time.time()
    finally:
        s.stop()
    w = s.window(t0, t1)
    assert w["samples"] >= 3  # the window t0..t1 covers the samples it is checked on
    assert w["energy_j"] == pytest.approx(200.0 * (t1 - t0), rel=0.15)


def test_sampler_missing_binary():
    s = power.GpuSampler("definitely-not-nvidia-smi-xyz")
    assert s.snapshot() is None
    s.start()
    assert s.error
    s.stop()


def test_wait_cool_waits_until_cool():
    s = power.GpuSampler("nvidia-smi")
    s.feed("200, 1000, 60", t=0)
    assert s.wait_cool(100, 92) == 0.0  # no memory reading, core is cool
    s.feed_temp(101, t=1)
    readings = iter([97, 93, 91])

    def sleep(_):
        s.feed_temp(next(readings))

    assert s.wait_cool(100, 92, sleep=sleep, poll=2) == 6.0
    assert s.latest_temps() == (60.0, 91.0)


def test_wait_cool_gives_up():
    s = power.GpuSampler("nvidia-smi")
    s.feed_temp(104, t=0)
    assert s.wait_cool(100, 92, max_wait=4, poll=2, sleep=lambda _: None) == 4.0
