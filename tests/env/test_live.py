"""Live pacing: sleeps to match N x real time, writes status, stops on the STOP file."""
from __future__ import annotations

import pytest

from src.env.live import STOP, LivePacer, LiveStopped, read_status


class FakeClock:
    def __init__(self):
        self.now = 100.0
        self.slept = []

    def clock(self):
        return self.now

    def sleep(self, s):
        self.slept.append(s)
        self.now += s


def test_pacing_matches_speed(tmp_path):
    c = FakeClock()
    p = LivePacer(tmp_path, speed=10.0, begin_s=0, end_s=100, clock=c.clock, sleep=c.sleep)
    p.on_start(None, 0.0, None, None, None)
    for t in range(1, 21):
        p.on_step(float(t))
    assert c.now == pytest.approx(100.0 + 20 / 10.0)      # 20 sim s at 10x = 2 wall s
    st = read_status(tmp_path)
    assert st["state"] == "running" and st["t"] == 20.0


def test_no_sleep_when_behind(tmp_path):
    c = FakeClock()
    p = LivePacer(tmp_path, speed=1.0, begin_s=0, end_s=100, clock=c.clock, sleep=c.sleep)
    p.on_start(None, 0.0, None, None, None)
    c.now += 50                                           # simulation is slower than real time
    p.on_step(1.0)
    assert c.slept == []


def test_stop_file_ends_run(tmp_path):
    c = FakeClock()
    p = LivePacer(tmp_path, speed=100.0, begin_s=0, end_s=100, clock=c.clock, sleep=c.sleep)
    p.on_start(None, 0.0, None, None, None)
    (tmp_path / STOP).write_text("stop")
    with pytest.raises(LiveStopped):
        for t in range(1, 11):
            p.on_step(float(t))
    assert read_status(tmp_path)["state"] == "stopped"


def test_finish_and_bad_speed(tmp_path):
    p = LivePacer(tmp_path, speed=5.0, begin_s=0, end_s=60)
    p.on_end(tmp_path)
    assert read_status(tmp_path)["state"] == "finished"
    with pytest.raises(ValueError):
        LivePacer(tmp_path, speed=0, begin_s=0, end_s=1)
