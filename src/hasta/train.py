"""Teaching Hasta a gesture: show it a few times, in a few ways, and it's learned.

Each round records a few seconds of your hand. Varying it between rounds (nearer, farther,
tilted, the other hand) is what makes it recognized reliably later.
"""

from __future__ import annotations

import time

import numpy as np

from hasta import models
from hasta.classifier import NONE
from hasta.features import features
from hasta.library import Library, check_name
from hasta.tracker import Camera, HandTracker, pick
from hasta.ui import Window

ROUNDS = [
    "Show the gesture, the way you'd normally do it",
    "Again, moving it around: nearer, farther, a little tilted",
    "Now with your other hand (or the same, from another angle)",
]
NONE_ROUNDS = [
    "Move your hand around naturally: typing, resting, reaching",
    "Some more: relaxed hands, half-open, turning",
]


def record(name: str, seconds: float = 4.0, rounds: int = 3, add: bool = False,
           camera: int = 0) -> int:  # fmt: skip
    name = check_name(name)
    prompts = NONE_ROUNDS if name == NONE else ROUNDS
    rounds = max(1, min(rounds, len(prompts)))
    cam = Camera(camera)
    tracker = HandTracker(str(models.hand_model()), 1)
    window = Window(True)
    shown = "ordinary movement" if name == NONE else name
    samples: list[np.ndarray] = []
    last = None
    try:
        for r in range(rounds):
            # Get ready: a live view with a countdown.
            start = time.monotonic()
            while (left := 3 - (time.monotonic() - start)) > 0:
                frame = cam.read()
                if frame is None:
                    continue
                hands = tracker.detect(frame)
                hud = [f"Teaching: {shown}  (round {r + 1} of {rounds})", prompts[r]]
                if window.frame(frame, hands, hud=hud, big=str(int(left) + 1)) == ord("q"):
                    return 0
            # Record.
            start = time.monotonic()
            got = 0
            while (elapsed := time.monotonic() - start) < seconds:
                frame = cam.read()
                if frame is None:
                    continue
                hands = tracker.detect(frame)
                hand = pick(hands, last)
                if hand is not None:
                    last = hand.wrist
                    samples.append(features(hand))
                    got += 1
                hud = [f"Recording {shown}…", prompts[r], f"{got} samples" if hand else "No hand seen"]
                if window.frame(frame, hands, hud=hud, progress=elapsed / seconds) == ord("q"):
                    return 0
    finally:
        cam.close()
        tracker.close()
        window.close()

    if len(samples) < 20:
        print(f"[hasta] only {len(samples)} samples: keep your hand in view of the camera and try again.")
        return 0
    library = Library()
    total = library.save(name, np.array(samples), add=add)
    print(f"[hasta] learned {shown} from {total} samples.")
    warn_lookalikes(library)
    return total


def warn_lookalikes(library: Library) -> None:
    for gesture, shape in library.overlaps().items():
        print(
            f"[hasta] heads up: {gesture} is the same shape as the built-in {shape}, so {shape} (and its "
            f"swipes and holds) won't work. To get it back: hasta forget {gesture}"
        )
    for gesture, (other, share) in library.classifier().confusions().items():
        if share >= 0.15:
            print(
                f"[hasta] heads up: {gesture} looks like {other} {share:.0%} of the time. "
                f"Make them more different, or add samples: hasta train {gesture} --add"
            )
