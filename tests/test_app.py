"""The whole loop with a fake camera: gestures in, actions out, no hardware."""

import numpy as np

from hasta import app as app_module
from hasta import config

from helpers import make_hand


def run_with(monkeypatch, tmp_path, script):
    """Runs Hasta on `script`: a list of (hand or None) per frame. Returns what it did."""
    monkeypatch.setenv("HASTA_HOME", str(tmp_path))
    frames = iter(script)

    class FakeCamera:
        def __init__(self, *_):
            pass

        def read(self):
            return np.zeros((480, 640, 3), np.uint8)

        def close(self):
            pass

    class FakeTracker:
        def __init__(self, *_):
            pass

        def detect(self, _frame):
            try:
                hand = next(frames)
            except StopIteration:
                hasta.running = False
                return []
            return [hand] if hand is not None else []

        def close(self):
            pass

    clock = iter(np.arange(0, 1000, 1 / 30))
    monkeypatch.setattr(app_module.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(app_module, "Camera", FakeCamera)
    monkeypatch.setattr(app_module, "HandTracker", FakeTracker)
    monkeypatch.setattr(app_module.models, "hand_model", lambda: tmp_path / "model")
    monkeypatch.setattr(app_module, "screen_size", lambda: (1000, 1000))
    cfg = config.load(tmp_path / "config.json")
    cfg["voice"]["enabled"] = False
    log: list[str] = []
    hasta = app_module.Hasta(cfg, dry_run=True, window=False)
    hasta.executor.log = log.append
    hasta.say = lambda text: log.append(f"say:{text}")
    moves = []
    hasta.executor.move_pointer = lambda dx, dy, screen: moves.append((dx, dy))
    hasta.run()
    return log, moves


def test_holding_a_fist_plays_or_pauses(monkeypatch, tmp_path):
    fist = make_hand(())
    log, _ = run_with(monkeypatch, tmp_path, [fist] * 45 + [None] * 15)
    assert "[dry run] media:playpause" in log


def test_pointing_moves_the_mouse_and_pinch_clicks(monkeypatch, tmp_path):
    script = [make_hand(("index",), at=(0.5 + i * 0.01, 0.6)) for i in range(20)]
    script += [make_hand(("index",), at=(0.7, 0.6), thumb_to_index=True)] * 8
    script += [make_hand(("index",), at=(0.7, 0.6))] * 8 + [None] * 15
    log, moves = run_with(monkeypatch, tmp_path, script)
    assert moves and all(dx > 0 for dx, _ in moves)
    assert "[dry run] press" in log and "[dry run] release" in log
    assert "[dry run] media:playpause" not in log  # a pinch isn't mistaken for a fist
