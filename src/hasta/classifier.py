"""The gestures you trained, recognized by nearest neighbours.

Training is instant (it keeps the samples), it needs a few dozen samples per gesture, and it
says "nothing I know" when a hand is far from every gesture, so ordinary movement never fires
an action. A gesture named `_none` is ordinary movement on purpose: it is never reported.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NONE = "_none"


@dataclass(frozen=True)
class Prediction:
    gesture: str | None
    confidence: float
    distance: float


class GestureClassifier:
    def __init__(self, k: int = 5, strictness: float = 1.0) -> None:
        self.k = k
        # Above 1 accepts hands further from what you trained; below 1 is pickier.
        self.strictness = strictness
        self._x = np.empty((0, 0))
        self._y: list[str] = []
        self._radius: dict[str, float] = {}

    @property
    def gestures(self) -> list[str]:
        return sorted(set(self._y) - {NONE})

    def fit(self, samples: dict[str, np.ndarray]) -> GestureClassifier:
        rows, labels = [], []
        for name, x in samples.items():
            x = np.asarray(x, dtype=float)
            if x.ndim != 2 or not len(x):
                continue
            rows.append(x)
            labels += [name] * len(x)
        self._x = np.vstack(rows) if rows else np.empty((0, 0))
        self._y = labels
        self._radius = {name: self._reach(np.asarray(x, dtype=float)) for name, x in samples.items() if len(x)}
        return self

    @staticmethod
    def _reach(x: np.ndarray) -> float:
        """How far from its own samples a gesture may still be recognized.

        Each sample's distance to its nearest sibling shows how spread out the gesture is;
        a hand within a few of those spreads of the samples counts as that gesture.
        """
        if len(x) < 2:
            return 1.0
        d = np.linalg.norm(x[:, None] - x[None], axis=-1)
        np.fill_diagonal(d, np.inf)
        nearest = d.min(axis=1)
        return float(max(np.percentile(nearest, 90) * 3.0, 0.35))

    def predict(self, f: np.ndarray) -> Prediction:
        if not len(self._y):
            return Prediction(None, 0.0, float("inf"))
        d = np.linalg.norm(self._x - np.asarray(f, dtype=float), axis=1)
        k = min(self.k, len(d))
        near = np.argpartition(d, k - 1)[:k]
        votes: dict[str, float] = {}
        for i in near:
            votes[self._y[i]] = votes.get(self._y[i], 0.0) + 1.0 / (d[i] + 1e-3)
        best = max(votes, key=votes.__getitem__)
        confidence = votes[best] / sum(votes.values())
        closest = float(min(d[i] for i in near if self._y[i] == best))
        if best == NONE or closest > self._radius[best] * self.strictness or confidence < 0.6:
            return Prediction(None, confidence, closest)
        return Prediction(best, confidence, closest)

    def confusions(self) -> dict[str, tuple[str, float]]:
        """For each gesture, the one it is most often mistaken for (leave-one-out), and how
        often. Used after training to warn about two gestures that look too alike."""
        out: dict[str, tuple[str, float]] = {}
        if len(self._y) < 2:
            return out
        y = np.array(self._y)
        d = np.linalg.norm(self._x[:, None] - self._x[None], axis=-1)
        np.fill_diagonal(d, np.inf)
        guess = y[d.argmin(axis=1)]
        for name in self.gestures:
            mine = y == name
            wrong = guess[mine & (guess != name)]
            wrong = wrong[wrong != NONE]
            if len(wrong):
                other, count = np.unique(wrong, return_counts=True)
                j = int(count.argmax())
                out[name] = (str(other[j]), float(count[j] / mine.sum()))
        return out
