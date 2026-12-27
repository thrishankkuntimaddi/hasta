"""Your trained gestures on disk: one file of samples per gesture."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from hasta import paths
from hasta.classifier import NONE, GestureClassifier
from hasta.features import FEATURE_SIZE, FEATURE_VERSION, Z_WEIGHT
from hasta.hand import BUILTIN_GESTURES, Hand, builtin_gesture

NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")


def check_name(name: str) -> str:
    name = name.strip().lower().replace(" ", "-").replace("_", "-")
    if name == "none" or name == NONE.strip("_"):
        return NONE
    if not NAME.match(name):
        raise ValueError("gesture names are letters, numbers and dashes, up to 32 (like thumbs-up)")
    return name


def same_as_builtin(name: str, samples: np.ndarray) -> str | None:
    """The built-in shape these samples mostly are, if it goes by another name.

    Trained gestures win, so such a gesture silently takes over the built-in one's jobs."""
    if name in BUILTIN_GESTURES or name == NONE or not len(samples):
        return None
    seen: dict[str, int] = {}
    for f in samples:
        points = np.zeros((21, 3))
        points[1:] = np.asarray(f[:60], dtype=float).reshape(20, 3)
        points[:, 2] /= Z_WEIGHT
        if shape := builtin_gesture(Hand(points, points)):
            seen[shape] = seen.get(shape, 0) + 1
    shape = max(seen, key=seen.__getitem__, default=None)
    return shape if shape and seen[shape] >= len(samples) / 2 else None


class Library:
    def __init__(self, folder: Path | None = None) -> None:
        self.folder = folder or paths.gestures_dir()

    def _file(self, name: str) -> Path:
        return self.folder / f"{name}.npy"

    def names(self) -> list[str]:
        return sorted(p.stem for p in self.folder.glob("*.npy")) if self.folder.exists() else []

    def load(self) -> dict[str, np.ndarray]:
        meta = self.folder / "meta.json"
        if meta.exists() and json.loads(meta.read_text()).get("features") != FEATURE_VERSION:
            raise SystemExit(
                "[hasta] Your gestures were recorded by an older version. Train them again "
                f"(or delete {self.folder})."
            )
        out = {}
        for name in self.names():
            x = np.load(self._file(name))
            if x.ndim == 2 and x.shape[1] == FEATURE_SIZE:
                out[name] = x
        return out

    def save(self, name: str, samples: np.ndarray, add: bool = False) -> int:
        name = check_name(name)
        samples = np.asarray(samples, dtype=np.float32)
        if add and self._file(name).exists():
            samples = np.vstack([np.load(self._file(name)), samples])
        self.folder.mkdir(parents=True, exist_ok=True)
        np.save(self._file(name), samples)
        (self.folder / "meta.json").write_text(json.dumps({"features": FEATURE_VERSION}))
        return len(samples)

    def forget(self, name: str) -> bool:
        f = self._file(check_name(name))
        if f.exists():
            f.unlink()
            return True
        return False

    def overlaps(self) -> dict[str, str]:
        """Your gestures that are the same shape as a built-in you haven't trained yourself."""
        mine = self.load()
        found = {name: same_as_builtin(name, x) for name, x in mine.items()}
        return {name: shape for name, shape in found.items() if shape and shape not in mine}

    def classifier(self, strictness: float = 1.0) -> GestureClassifier:
        return GestureClassifier(strictness=strictness).fit(self.load())
