"""Where Hasta keeps its settings, your gestures and downloaded models."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def home() -> Path:
    """HASTA_HOME if set, else the usual place for app data on this system."""
    if env := os.environ.get("HASTA_HOME"):
        return Path(env).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Hasta"
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "Hasta"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "hasta"


def config_file() -> Path:
    return home() / "config.json"


def gestures_dir() -> Path:
    return home() / "gestures"


def models_dir() -> Path:
    return home() / "models"
