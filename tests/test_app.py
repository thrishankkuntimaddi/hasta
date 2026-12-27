"""The whole loop with a fake camera: gestures in, actions out, no hardware."""

import json
import time

import numpy as np

from hasta import app as app_module
from hasta import config
from hasta.features import features
from hasta.library import Library
from hasta.voice.speak import Speaker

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


def thumbs_up():
    hand = make_hand(())
    hand.points[4, :2] = hand.points[5, :2] + (-0.1, -0.16)
    return hand


def test_a_thumbs_up_is_not_a_fist(monkeypatch, tmp_path):
    log, _ = run_with(monkeypatch, tmp_path, [thumbs_up()] * 45 + [None] * 15)
    assert "[dry run] media:playpause" not in log


def test_an_open_hand_wakes_it_when_paused(monkeypatch, tmp_path):
    bindings = {"peace": "pause", "fist:hold": "media:playpause", "open:hold": "listen"}
    (tmp_path / "config.json").write_text(json.dumps({"bindings": bindings}))
    script = [make_hand(("index", "middle"))] * 10 + [None] * 15
    script += [make_hand(())] * 45 + [None] * 15  # ignored: paused
    script += [make_hand()] * 45 + [None] * 15
    log, _ = run_with(monkeypatch, tmp_path, script)
    said = [x for x in log if x.startswith("say:")]
    assert "[dry run] media:playpause" not in log
    assert said[-1] in ("say:I'm watching again.", "say:Back on.")


def test_a_trained_gesture_shaped_like_a_builtin_is_reported(tmp_path):
    library = Library(tmp_path)
    library.save("victory", np.array([features(make_hand(("index", "middle")))] * 30))
    library.save("thumbs-up", np.array([features(thumbs_up())] * 30))
    assert library.overlaps() == {"victory": "peace"}


def test_goodbye_is_said_before_closing(monkeypatch):
    said = []
    monkeypatch.setattr(Speaker, "_speak_system", lambda self, text: (time.sleep(0.2), said.append(text)))
    speaker = Speaker()
    speaker.say("one")
    speaker.say("two")
    speaker.finish()
    assert said == ["one", "two"]
    speaker.close()
