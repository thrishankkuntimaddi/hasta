"""One tracked hand, and the geometry every other part reads from it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# MediaPipe's 21 hand landmarks.
WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
LITTLE_MCP, LITTLE_PIP, LITTLE_TIP = 17, 18, 20
FINGERTIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, LITTLE_TIP)
FINGERS = {  # name: (tip, pip, mcp)
    "index": (INDEX_TIP, INDEX_PIP, INDEX_MCP),
    "middle": (MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP),
    "ring": (RING_TIP, RING_PIP, RING_MCP),
    "little": (LITTLE_TIP, LITTLE_PIP, LITTLE_MCP),
}
# Bones, for drawing the hand.
CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)  # fmt: skip


@dataclass
class Hand:
    """A hand as seen in a mirrored camera frame.

    `points` are (21, 3) in "true proportion" units: x and y are fractions of the frame height,
    so a distance means the same across the frame as up and down. `image` are the same points
    as 0..1 fractions of the frame, for drawing. `side` is the person's own hand.
    """

    points: np.ndarray
    image: np.ndarray
    side: str = "Right"
    score: float = 1.0

    @property
    def wrist(self) -> np.ndarray:
        return self.points[WRIST, :2]

    @property
    def palm(self) -> float:
        """Wrist to middle knuckle: the hand's own ruler, the same near the camera or far."""
        return max(float(np.linalg.norm(self.points[MIDDLE_MCP, :2] - self.wrist)), 1e-4)

    @property
    def anchor(self) -> np.ndarray:
        """Between the index and middle knuckles: barely moves when you pinch, so the
        pointer stays where you aimed."""
        return (self.points[INDEX_MCP, :2] + self.points[MIDDLE_MCP, :2]) / 2

    @property
    def pinch(self) -> float:
        """Thumb tip to index tip, in palm lengths."""
        gap = np.linalg.norm(self.points[THUMB_TIP, :2] - self.points[INDEX_TIP, :2])
        return float(gap) / self.palm

    def bend(self, finger: str) -> float:
        """How bent a finger is, in degrees: about 0 when straight, 150 and up when curled.
        Joint angles don't change when the hand turns or tilts, unlike distances on screen."""
        tip, pip, mcp = FINGERS[finger]
        joints = [self.points[j] for j in (mcp, pip, tip - 1, tip)]
        total = 0.0
        for a, b, c in zip(joints, joints[1:], joints[2:]):
            u, v = b - a, c - b
            cos = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
            total += float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
        return total

    def extended(self, finger: str) -> bool:
        tip, _, mcp = FINGERS[finger]
        reaches = np.linalg.norm(self.points[tip, :2] - self.wrist) > np.linalg.norm(
            self.points[mcp, :2] - self.wrist
        )
        return bool(self.bend(finger) < 55 and reaches)

    def curled(self, finger: str) -> bool:
        return self.bend(finger) > 95

    @property
    def thumb_out(self) -> bool:
        """The thumb sticks out, clear of the fingers: a thumbs up, not a fist."""
        tip = self.points[THUMB_TIP, :2]
        near = min(np.linalg.norm(tip - self.points[j, :2]) for j in (INDEX_MCP, INDEX_PIP, MIDDLE_PIP))
        across = np.linalg.norm(tip - self.points[LITTLE_MCP, :2])
        return bool(near / self.palm > 0.6 and across / self.palm > 1.2)


def builtin_gesture(hand: Hand) -> str | None:
    """Shapes that work before anything is trained: open, fist, point, peace.

    Every finger must be clearly straight or clearly curled; a hand in between is nothing."""
    up = tuple(f for f in FINGERS if hand.extended(f))
    if any(not hand.curled(f) for f in FINGERS if f not in up):
        return None
    if not up and hand.thumb_out:
        return None
    return {
        ("index", "middle", "ring", "little"): "open",
        (): "fist",
        ("index",): "point",
        ("index", "middle"): "peace",
    }.get(up)


BUILTIN_GESTURES = ("open", "fist", "point", "peace")
