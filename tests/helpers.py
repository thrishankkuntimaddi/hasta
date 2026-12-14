"""Synthetic hands for tests: no camera needed."""

from __future__ import annotations

import numpy as np

from hasta.hand import FINGERS, Hand

# A right hand, palm to the camera, fingers up, in "true proportion" units (y grows down).
_BASE = {
    0: (0.0, 0.0),
    1: (-0.06, -0.04), 2: (-0.10, -0.08), 3: (-0.13, -0.12), 4: (-0.15, -0.16),
    5: (-0.05, -0.18), 6: (-0.05, -0.26), 7: (-0.05, -0.31), 8: (-0.05, -0.35),
    9: (0.0, -0.19), 10: (0.0, -0.28), 11: (0.0, -0.33), 12: (0.0, -0.37),
    13: (0.04, -0.18), 14: (0.045, -0.26), 15: (0.05, -0.31), 16: (0.05, -0.34),
    17: (0.08, -0.16), 18: (0.09, -0.22), 19: (0.10, -0.26), 20: (0.10, -0.29),
}  # fmt: skip


def make_hand(
    up: tuple[str, ...] = ("index", "middle", "ring", "little"),
    at: tuple[float, float] = (0.6, 0.7),
    scale: float = 1.0,
    side: str = "Right",
    noise: float = 0.0,
    rng: np.random.Generator | None = None,
    thumb_to_index: bool = False,
) -> Hand:
    pts = np.zeros((21, 3))
    for i, (x, y) in _BASE.items():
        pts[i, :2] = (x, y)
    for finger, (tip, pip, mcp) in FINGERS.items():
        if finger not in up:  # fold: the tip and middle joints come back toward the palm
            knuckle = pts[mcp, :2]
            pts[pip, :2] = knuckle + (pts[pip, :2] - knuckle) * 0.5 + (0, 0.02)
            pts[tip - 1, :2] = knuckle + (0, 0.03)
            pts[tip, :2] = knuckle + (0, 0.05)
    if thumb_to_index:
        pts[4, :2] = pts[8, :2] + (0.005, 0.005)
    if side == "Left":
        pts[:, 0] = -pts[:, 0]
    pts *= scale
    if noise:
        rng = rng or np.random.default_rng(0)
        pts[:, :2] += rng.normal(0, noise, (21, 2))
    pts[:, 0] += at[0]
    pts[:, 1] += at[1]
    image = pts.copy()
    image[:, 0] /= 4 / 3
    return Hand(pts, image, side)
