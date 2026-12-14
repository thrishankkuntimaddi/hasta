import numpy as np
import pytest

from hasta.binder import Binder
from hasta.classifier import NONE, GestureClassifier
from hasta.features import FEATURE_SIZE, features
from hasta.hand import builtin_gesture
from hasta.library import Library, check_name
from hasta.recognizer import Event, Recognizer

from helpers import make_hand

OPEN = ("index", "middle", "ring", "little")


def samples(up, n=40, seed=0, **kw):
    rng = np.random.default_rng(seed)
    return np.array(
        [
            features(make_hand(up, at=tuple(rng.uniform(0.3, 1.0, 2)), scale=rng.uniform(0.6, 1.5),
                               noise=0.004, rng=rng, **kw))
            for _ in range(n)
        ]
    )  # fmt: skip


class TestFeatures:
    def test_same_shape_anywhere_any_size(self):
        a = features(make_hand(OPEN, at=(0.3, 0.4), scale=0.7))
        b = features(make_hand(OPEN, at=(1.1, 0.9), scale=1.6))
        assert a.shape == (FEATURE_SIZE,)
        assert np.allclose(a, b, atol=1e-9)

    def test_left_hand_matches_right(self):
        assert np.allclose(features(make_hand(OPEN, side="Left")), features(make_hand(OPEN)), atol=1e-9)

    def test_different_shapes_differ(self):
        assert np.linalg.norm(features(make_hand(OPEN)) - features(make_hand(()))) > 1.0


class TestClassifier:
    def test_learns_and_recognizes(self):
        clf = GestureClassifier().fit({"open": samples(OPEN), "fist": samples(()), "point": samples(("index",))})
        for up, name in [(OPEN, "open"), ((), "fist"), (("index",), "point")]:
            assert clf.predict(samples(up, n=1, seed=99)[0]).gesture == name

    def test_rejects_what_it_never_saw(self):
        clf = GestureClassifier().fit({"open": samples(OPEN), "fist": samples(())})
        # Index and little finger up: near neither.
        assert clf.predict(samples(("index", "little"), n=1, seed=5)[0]).gesture is None

    def test_none_class_is_never_reported(self):
        clf = GestureClassifier().fit({"fist": samples(()), NONE: samples(("index", "middle"))})
        assert clf.predict(samples(("index", "middle"), n=1, seed=7)[0]).gesture is None
        assert clf.gestures == ["fist"]

    def test_untrained_knows_nothing(self):
        assert GestureClassifier().fit({}).predict(np.zeros(FEATURE_SIZE)).gesture is None

    def test_finds_lookalikes(self):
        same = samples(OPEN)
        clf = GestureClassifier().fit({"a": same, "b": same + 1e-4, "fist": samples(())})
        conf = clf.confusions()
        assert conf["a"][0] == "b" and conf["a"][1] > 0.15
        assert "fist" not in conf


def test_half_bent_fingers_are_nothing():
    hand = make_hand(OPEN)
    # Bend the index halfway: neither straight nor curled.
    hand.points[7, :2] = hand.points[6, :2] + (0.04, 0.0)
    hand.points[8, :2] = hand.points[7, :2] + (0.02, 0.03)
    assert builtin_gesture(hand) is None


def test_builtin_shapes_survive_turning_the_hand():
    for degrees in (-50, -25, 25, 50):
        a = np.radians(degrees)
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        for up, name in [(OPEN, "open"), ((), "fist"), (("index",), "point"), (("index", "middle"), "peace")]:
            hand = make_hand(up)
            centre = hand.points[0, :2].copy()
            hand.points[:, :2] = (hand.points[:, :2] - centre) @ rot.T + centre
            assert builtin_gesture(hand) == name, (degrees, name)


def test_builtin_shapes():
    assert builtin_gesture(make_hand(OPEN)) == "open"
    assert builtin_gesture(make_hand(())) == "fist"
    assert builtin_gesture(make_hand(("index",))) == "point"
    assert builtin_gesture(make_hand(("index", "middle"))) == "peace"
    assert builtin_gesture(make_hand(("index", "little"))) is None


def test_pinch_is_measured_in_palm_lengths():
    near = make_hand(("index",), thumb_to_index=True, scale=1.5)
    far = make_hand(("index",), thumb_to_index=True, scale=0.6)
    assert near.pinch < 0.2 and abs(near.pinch - far.pinch) < 1e-9
    assert make_hand(OPEN).pinch > 0.5


class TestRecognizer:
    def feed(self, r, gesture, frames, t0=0.0, dx=0.0, wrist=(0.5, 0.5), palm=0.2):
        out = []
        for i in range(frames):
            t = t0 + i / 30
            out += r.update(gesture, np.array(wrist) + (dx * i, 0), palm, t)
        return out, t0 + frames / 30

    def test_needs_a_few_frames_before_it_counts(self):
        r = Recognizer(enter_frames=4)
        events, _ = self.feed(r, "fist", 3)
        assert events == []
        events, _ = self.feed(r, "fist", 1, t0=0.1)
        assert events == [Event("start", "fist")]

    def test_one_odd_frame_changes_nothing(self):
        r = Recognizer()
        _, t = self.feed(r, "fist", 6)
        events, t = self.feed(r, "open", 1, t0=t)
        events2, _ = self.feed(r, "fist", 6, t0=t)
        assert [e.kind for e in events + events2] == []
        assert r.current == "fist"

    def test_hold_fires_once_when_still(self):
        r = Recognizer(hold_seconds=0.5)
        events, _ = self.feed(r, "fist", 40)
        assert [e.trigger for e in events] == ["fist", "fist:hold"]

    def test_moving_hand_is_not_a_hold(self):
        r = Recognizer(hold_seconds=0.5, swipe_distance=99)
        events, _ = self.feed(r, "fist", 40, dx=0.01)
        assert "fist:hold" not in [e.trigger for e in events]

    def test_swipe(self):
        r = Recognizer()
        _, t = self.feed(r, "open", 5)
        events, _ = self.feed(r, "open", 8, t0=t, dx=-0.05)  # quick move left
        swipes = [e for e in events if e.kind == "swipe"]
        assert len(swipes) == 1 and swipes[0].trigger == "open:swipe-left"

    def test_hand_gone_ends_the_gesture(self):
        r = Recognizer(lost_grace=0.2)
        _, t = self.feed(r, "fist", 6)
        assert r.update(None, None, 0.2, t + 0.1) == []  # a dropped frame
        events = r.update(None, None, 0.2, t + 0.5)
        assert events and events[0].kind == "end" and r.current is None


class TestBinder:
    def test_plain_gesture_fires_on_start(self):
        b = Binder({"thumbs-up": "key:enter"})
        assert str(b.handle(Event("start", "thumbs-up"))) == "key:enter"

    def test_tap_waits_when_gesture_also_holds(self):
        b = Binder({"fist": "key:space", "fist:hold": "media:playpause"})
        assert b.handle(Event("start", "fist")) is None
        assert str(b.handle(Event("end", "fist", held=0.3))) == "key:space"  # a quick tap

    def test_hold_wins_over_tap(self):
        b = Binder({"fist": "key:space", "fist:hold": "media:playpause"})
        b.handle(Event("start", "fist"))
        assert str(b.handle(Event("hold", "fist"))) == "media:playpause"
        assert b.handle(Event("end", "fist", held=1.5)) is None

    def test_swipe_never_also_taps(self):
        b = Binder({"open": "key:a", "open:swipe-left": "key:right"})
        b.handle(Event("start", "open"))
        assert str(b.handle(Event("swipe", "open", "left"))) == "key:right"
        assert b.handle(Event("end", "open", held=0.4)) is None

    def test_pointer_gestures(self):
        b = Binder({"point": "pointer", "fist": "click"})
        assert b.pointer_gestures() == {"point"}
        assert b.handle(Event("start", "point")) is None


class TestLibrary:
    def test_save_load_forget(self, tmp_path):
        lib = Library(tmp_path)
        lib.save("Thumbs Up", samples(OPEN, n=5))
        assert lib.names() == ["thumbs-up"]
        assert lib.save("thumbs-up", samples(OPEN, n=3), add=True) == 8
        assert lib.load()["thumbs-up"].shape == (8, FEATURE_SIZE)
        assert lib.forget("thumbs-up") and lib.names() == []

    @pytest.mark.parametrize("bad", ["", "a b/c", "x" * 40, "-dash"])
    def test_bad_names(self, bad):
        with pytest.raises(ValueError):
            check_name(bad)

    def test_none_name(self):
        assert check_name("none") == NONE
