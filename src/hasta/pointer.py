"""Moving the mouse with your hand, like a trackpad, and pinching to click or drag."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


class OneEuro:
    """The One Euro filter (Casiez et al.): heavy smoothing while the hand is nearly still,
    so the pointer holds steady on small targets, and little while it moves fast, so it
    doesn't lag behind."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 4.0, d_cutoff: float = 1.0) -> None:
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self._last: tuple[float, np.ndarray, np.ndarray] | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._last = None

    def __call__(self, p: np.ndarray, t: float) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if self._last is None or t <= self._last[0]:
            self._last = (t, p, np.zeros_like(p))
            return p
        t0, p0, d0 = self._last
        dt = min(t - t0, 0.2)
        d = d0 + ((p - p0) / dt - d0) * self._alpha(self.d_cutoff, dt)
        a = self._alpha(self.min_cutoff + self.beta * float(np.linalg.norm(d)), dt)
        out = p0 + (p - p0) * a
        self._last = (t, out, d)
        return out


@dataclass
class PointerStep:
    move: tuple[float, float] | None = None  # fraction of the screen to move by
    press: bool = False
    release: bool = False


@dataclass
class Pointer:
    """Trackpad-style: the pointer moves by how far your hand moves (in palm lengths, so it
    feels the same near the camera or across the room), faster moves go further, and a
    pinch presses the button until you open it again."""

    speed: float = 1.0
    accel: float = 2.5
    deadzone: float = 0.004
    pinch_on: float = 0.35
    pinch_off: float = 0.55
    settle: float = 0.15  # seconds the pointer holds still just after a click, so it lands
    down: bool = False
    _filter: OneEuro = field(default_factory=OneEuro)
    _last: np.ndarray | None = None
    _pressed_at: float = -10.0

    def reset(self) -> PointerStep:
        step = PointerStep(release=self.down)
        self.down = False
        self._last = None
        self._filter.reset()
        return step

    def update(self, anchor: np.ndarray, palm: float, pinch: float, t: float) -> PointerStep:
        step = PointerStep()
        if not self.down and pinch < self.pinch_on:
            self.down = step.press = True
            self._pressed_at = t
        elif self.down and pinch > self.pinch_off:
            self.down = False
            step.release = True
        at = self._filter(anchor, t)
        last, self._last = self._last, at
        if last is None or (self.down and t - self._pressed_at < self.settle):
            return step
        v = (at - last) / palm
        speed = float(np.linalg.norm(v))
        if speed < self.deadzone:
            return step
        gain = 0.4 * self.speed * (1 + self.accel * speed)
        step.move = (float(v[0] * gain), float(v[1] * gain))
        return step
