"""Hasta, drawn: a small paper lantern with a warm light inside and two bright eyes.

Its glow shows its mood: amber when it's watching, teal when it's listening, violet while
it thinks, brighter and flickering while it talks, dim with closed eyes when paused.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np

# BGR colours (OpenCV).
MOODS = {
    "watching": (60, 170, 255),
    "listening": (200, 215, 60),
    "thinking": (230, 120, 170),
    "speaking": (90, 200, 255),
    "paused": (90, 90, 110),
}
PAPER_EDGE = (40, 60, 110)
CAP = (35, 35, 45)
EYE = (40, 30, 30)


@dataclass
class Lantern:
    mood: str = "watching"
    _look: np.ndarray = field(default_factory=lambda: np.zeros(2))
    _next_blink: float = 0.0
    _blink_until: float = 0.0

    def draw(self, img: np.ndarray, at: tuple[int, int], t: float, look_at: np.ndarray | None,
             talk: float = 0.0, size: int = 46) -> None:  # fmt: skip
        import cv2

        x, y = at
        colour = np.array(MOODS.get(self.mood, MOODS["watching"]), dtype=float)
        bob = math.sin(t * 1.6) * 3  # it floats
        y = int(y + bob)
        w, h = size, int(size * 1.25)

        # Glow around it, breathing slowly, brighter while it talks.
        breathe = 0.55 + 0.15 * math.sin(t * 2.2) + 0.35 * talk
        glow = img.copy()
        cv2.ellipse(glow, (x, y), (int(w * 1.15), int(h * 0.95)), 0, 0, 360, colour.tolist(), -1)
        cv2.addWeighted(glow, 0.22 * breathe, img, 1 - 0.22 * breathe, 0, img)

        # The paper body, lit from inside: a bright core fading to the edge.
        body = img.copy()
        cv2.ellipse(body, (x, y), (w // 2 + 10, h // 2), 0, 0, 360, (colour * 0.55).tolist(), -1)
        flicker = 1.0 + (random.uniform(-0.06, 0.06) if self.mood == "speaking" else 0.0)
        cv2.ellipse(body, (x, y + 4), (int(w * 0.36 * flicker), int(h * 0.36)), 0, 0, 360,
                    np.minimum(colour * 1.25 + 40, 255).tolist(), -1)  # fmt: skip
        cv2.addWeighted(body, 0.92, img, 0.08, 0, img)
        cv2.ellipse(img, (x, y), (w // 2 + 10, h // 2), 0, 0, 360, PAPER_EDGE, 2, cv2.LINE_AA)
        for k in (-1, 1):  # the paper's ribs
            cv2.ellipse(img, (x, y), (int(w * 0.28), h // 2), 0, 90 + k * 90 - 90, 90 + k * 90 + 90,
                        PAPER_EDGE, 1, cv2.LINE_AA)  # fmt: skip

        # Caps and a little handle on top.
        cv2.rectangle(img, (x - w // 3, y - h // 2 - 7), (x + w // 3, y - h // 2 + 3), CAP, -1)
        cv2.rectangle(img, (x - w // 4, y + h // 2 - 3), (x + w // 4, y + h // 2 + 6), CAP, -1)
        cv2.ellipse(img, (x, y - h // 2 - 7), (9, 8), 0, 180, 360, CAP, 2, cv2.LINE_AA)

        # Eyes: they follow your hand, and blink now and then.
        target = np.zeros(2)
        if look_at is not None:
            d = np.asarray(look_at, dtype=float) - np.array([x, y])
            target = d / (np.linalg.norm(d) + 1e-6) * min(1.0, np.linalg.norm(d) / 200)
        if self.mood == "thinking":
            target = np.array([0.6 * math.sin(t * 1.3), -0.8])
        self._look += (target - self._look) * 0.2
        if t > self._next_blink:
            self._blink_until = t + 0.12
            self._next_blink = t + random.uniform(2.5, 5.5)
        closed = t < self._blink_until or self.mood == "paused"
        eye_r = 6 if self.mood == "listening" else 5
        for side in (-1, 1):
            ex = int(x + side * w * 0.2 + self._look[0] * 4)
            ey = int(y - h * 0.05 + self._look[1] * 4)
            if closed:
                cv2.line(img, (ex - eye_r, ey), (ex + eye_r, ey), EYE, 2, cv2.LINE_AA)
            else:
                cv2.circle(img, (ex, ey), eye_r, EYE, -1, cv2.LINE_AA)
                cv2.circle(img, (ex + 2, ey - 2), 2, (255, 255, 255), -1, cv2.LINE_AA)
        # A small mouth that opens as it talks.
        mouth = int(2 + 5 * talk)
        cv2.ellipse(img, (x, int(y + h * 0.16)), (5, mouth), 0, 0, 360 if talk > 0.05 else 180, EYE,
                    -1 if talk > 0.05 else 2, cv2.LINE_AA)  # fmt: skip


LINES = {
    "hello": ["Hi, I'm Hasta. Wave hello any time.", "Hasta here. Hands up when you're ready."],
    "paused": ["Hands off. I'll wait.", "Pausing. Wave to wake me."],
    "resumed": ["I'm watching again.", "Back on."],
    "listening": ["Yes?", "I'm listening.", "Go ahead."],
    "no_chat": [
        "I only know simple commands until you give me a chat model. Run hasta setup.",
    ],
    "unheard": ["I didn't catch that.", "Say that again?"],
}


def line(kind: str) -> str:
    return random.choice(LINES[kind])
