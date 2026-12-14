"""Frame-by-frame guesses into steady events: a gesture starts, is held, swipes, ends.

A guess must repeat for a few frames before it counts, so one odd frame never fires anything.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Event:
    kind: str  # "start" | "hold" | "swipe" | "end"
    gesture: str
    direction: str | None = None  # for swipes: left, right, up, down
    held: float = 0.0  # for "end": how long it was held, in seconds

    @property
    def trigger(self) -> str:
        """The name a binding uses: `fist`, `fist:hold`, `open:swipe-left`."""
        if self.kind == "hold":
            return f"{self.gesture}:hold"
        if self.kind == "swipe":
            return f"{self.gesture}:swipe-{self.direction}"
        return self.gesture


class Recognizer:
    def __init__(
        self,
        enter_frames: int = 4,
        exit_frames: int = 4,
        hold_seconds: float = 0.8,
        hold_still: float = 0.6,
        swipe_distance: float = 1.3,
        swipe_window: float = 0.4,
        swipe_cooldown: float = 0.8,
        lost_grace: float = 0.3,
    ) -> None:
        self.enter_frames = enter_frames
        self.exit_frames = exit_frames
        self.hold_seconds = hold_seconds
        self.hold_still = hold_still  # palm lengths the wrist may drift and still be "held"
        self.swipe_distance = swipe_distance  # palm lengths
        self.swipe_window = swipe_window
        self.swipe_cooldown = swipe_cooldown
        self.lost_grace = lost_grace
        self.current: str | None = None
        self._since = 0.0
        self._candidate: str | None = None
        self._count = 0
        self._held = False
        self._trail: deque[tuple[float, np.ndarray]] = deque()
        self._last_swipe = -10.0
        self._last_seen = -10.0

    def update(
        self, gesture: str | None, wrist: np.ndarray | None, palm: float, t: float
    ) -> list[Event]:
        """One frame: what was recognized (None for nothing), where the wrist is, the time."""
        if wrist is None:
            # A dropped frame or two isn't the hand going away.
            if t - self._last_seen < self.lost_grace:
                return []
            gesture = None
        else:
            self._last_seen = t

        if gesture == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = gesture, 1

        out: list[Event] = []
        needed = self.enter_frames if gesture is not None else self.exit_frames
        if gesture != self.current and (self._count >= needed or wrist is None):
            if self.current is not None:
                out.append(Event("end", self.current, held=t - self._since))
            self.current = gesture
            self._since = t
            self._held = False
            self._trail.clear()
            if gesture is not None:
                out.append(Event("start", gesture))

        if self.current is None or wrist is None:
            return out
        w = np.asarray(wrist, dtype=float)
        self._trail.append((t, w))
        while self._trail and t - self._trail[0][0] > max(self.swipe_window, self.hold_seconds):
            self._trail.popleft()

        swipe = self._swipe(w, palm, t)
        if swipe:
            out.append(Event("swipe", self.current, swipe))
            self._held = True  # a swipe is never also a hold
        elif not self._held and t - self._since >= self.hold_seconds and self._still(palm):
            self._held = True
            out.append(Event("hold", self.current))
        return out

    def _still(self, palm: float) -> bool:
        pts = np.array([p for _, p in self._trail])
        return bool(np.ptp(pts, axis=0).max() / palm < self.hold_still) if len(pts) else True

    def _swipe(self, w: np.ndarray, palm: float, t: float) -> str | None:
        if t - self._last_swipe < self.swipe_cooldown:
            return None
        recent = [p for s, p in self._trail if t - s <= self.swipe_window]
        if len(recent) < 3:
            return None
        dx, dy = (w - recent[0]) / palm
        far = self.swipe_distance
        direction = None
        if abs(dx) > far and abs(dx) > 2 * abs(dy):
            direction = "left" if dx < 0 else "right"
        elif abs(dy) > far and abs(dy) > 2 * abs(dx):
            direction = "up" if dy < 0 else "down"
        if direction:
            self._last_swipe = t
            self._trail.clear()
        return direction
