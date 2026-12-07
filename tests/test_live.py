"""Live viewer for binpick-run --live: paced to sim time, read-only, and it stops when the window closes."""

import pytest

from binpick.cli import WindowClosed, _LiveViewer, run_main


class FakeHandle:
    def __init__(self, open_for=10**9):
        self.syncs, self.texts, self.left = 0, [], open_for

    def is_running(self):
        return self.left > 0

    def set_texts(self, t):
        self.texts.append(t)

    def sync(self):
        self.syncs += 1
        self.left -= 1

    def close(self):
        self.left = 0


class FakeScene:
    class data:
        time = 0.0

    model = None


class Clock:
    def __init__(self):
        self.t, self.slept = 0.0, 0.0

    def __call__(self):
        return self.t

    def sleep(self, dt):
        self.slept += dt
        self.t += dt


def drive(viewer, scene, seconds, dt=0.002):
    for _ in range(round(seconds / dt)):
        scene.data.time += dt
        viewer(scene, "lift", 60.0, "rules: attempt 1, 0 placed")


def test_draws_at_fps_and_waits_for_real_time():
    scene, clock, h = FakeScene(), Clock(), FakeHandle()
    scene.data.time = 0.0
    v = _LiveViewer(scene, speed=1.0, fps=50, launch=lambda m, d, **k: h, clock=clock, sleep=clock.sleep)
    drive(v, scene, 2.0)
    assert 99 <= h.syncs <= 101                       # 50 frames per sim second
    assert clock.slept == pytest.approx(2.0, abs=0.03)  # 2 s of sim time took 2 s on the wall
    assert "lift" in h.texts[-1][0][2] and "attempt 1" in h.texts[-1][0][2]


def test_speed_two_takes_half_the_time():
    scene, clock, h = FakeScene(), Clock(), FakeHandle()
    scene.data.time = 0.0
    v = _LiveViewer(scene, speed=2.0, fps=50, launch=lambda m, d, **k: h, clock=clock, sleep=clock.sleep)
    drive(v, scene, 2.0)
    assert clock.slept == pytest.approx(1.0, abs=0.03)


def test_closing_the_window_stops_the_run():
    scene, clock, h = FakeScene(), Clock(), FakeHandle(open_for=3)
    scene.data.time = 0.0
    v = _LiveViewer(scene, speed=1.0, fps=50, launch=lambda m, d, **k: h, clock=clock, sleep=clock.sleep)
    with pytest.raises(WindowClosed):
        drive(v, scene, 1.0)


def test_plain_python_on_macos_gets_a_clear_message(monkeypatch, tmp_path, capsys):
    def refuse(*a, **k):
        raise RuntimeError("`launch_passive` requires that the Python script be run under `mjpython` on macOS")

    monkeypatch.setattr("binpick.cli._launch_passive", refuse)
    assert run_main(["--seed", "1000", "--live", "--max-attempts", "1", "--out", str(tmp_path)]) == 2
    assert "uv run mjpython -m binpick.live" in capsys.readouterr().err


def test_live_does_not_change_the_run(monkeypatch, tmp_path):
    """The viewer only reads the sim: same seed, same attempts with and without it."""
    monkeypatch.setattr("binpick.cli._launch_passive", lambda m, d, **k: FakeHandle())
    monkeypatch.setattr("binpick.cli.time.sleep", lambda dt: None)
    monkeypatch.setattr("binpick.cli._LiveViewer.hold", lambda self: None)
    assert run_main(["--seed", "1000", "--max-attempts", "2", "--out", str(tmp_path / "a")]) == 0
    assert run_main(["--seed", "1000", "--max-attempts", "2", "--live", "--out", str(tmp_path / "b")]) == 0
    a = (tmp_path / "a" / "run_seed1000_rules" / "attempts.csv").read_text()
    b = (tmp_path / "b" / "run_seed1000_rules" / "attempts.csv").read_text()
    assert a == b


def test_space_pauses_and_resumes_without_rushing():
    """Space freezes the run (window keeps drawing); after Space again it carries on at the same pace."""
    scene, clock, h = FakeScene(), Clock(), FakeHandle()
    scene.data.time = 0.0
    keys = {}

    def launch(m, d, **k):
        keys["cb"] = k["key_callback"]
        return h

    v = _LiveViewer(scene, speed=1.0, fps=50, launch=launch, clock=clock, sleep=clock.sleep)
    drive(v, scene, 1.0)
    keys["cb"](32)                                   # Space: pause
    real_sleep, paused_at = clock.sleep, clock.t

    def sleep(dt):                                   # the user waits 5 s, then presses Space again
        real_sleep(dt)
        if v.paused and clock.t - paused_at >= 5.0:
            keys["cb"](32)
    v.sleep = sleep
    syncs = h.syncs
    drive(v, scene, 0.02)                            # next frame: held here while paused
    assert clock.t - paused_at >= 5.0                # the sim did not move on while paused
    assert h.syncs - syncs > 50                      # the window kept drawing (camera can still move)
    assert any("PAUSED" in t[0][2] for t in h.texts)
    before = clock.slept
    drive(v, scene, 1.0)
    assert clock.slept - before == pytest.approx(1.0, abs=0.03)  # no rush to catch up after the pause
