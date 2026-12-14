"""A hand's shape as numbers: the same wherever the hand is and however near the camera."""

from __future__ import annotations

import numpy as np

from hasta.hand import FINGERTIPS, INDEX_MCP, LITTLE_MCP, MIDDLE_MCP, RING_MCP, WRIST, Hand

# Bumped whenever the features change: samples saved with another version must be re-recorded.
FEATURE_VERSION = 1
# Depth from a single camera is the noisiest coordinate: count it, but for less.
Z_WEIGHT = 0.5


def features(hand: Hand) -> np.ndarray:
    """A vector describing the hand's shape (not where it is or how big it looks).

    Left hands are mirrored, so a gesture trained with one hand works with the other.
    Orientation is kept on purpose: thumbs up and thumbs down are different gestures.
    """
    p = np.asarray(hand.points, dtype=float).reshape(21, 3).copy()
    if hand.side == "Left":
        p[:, 0] = -p[:, 0]
    p -= p[WRIST]
    # Scale by the palm: wrist to each knuckle, averaged, steadier than any single bone.
    knuckles = p[[INDEX_MCP, MIDDLE_MCP, RING_MCP, LITTLE_MCP], :2]
    scale = float(np.mean(np.linalg.norm(knuckles, axis=1))) or 1e-6
    p /= scale
    p[:, 2] *= Z_WEIGHT
    # How far apart the fingertips are: a strong cue for shape that ignores small turns.
    tips = p[list(FINGERTIPS), :2]
    gaps = np.linalg.norm(tips[:, None] - tips[None], axis=-1)[np.triu_indices(5, 1)]
    return np.concatenate([p[1:].ravel(), gaps])


FEATURE_SIZE = 20 * 3 + 10
