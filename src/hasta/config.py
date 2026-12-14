"""Settings, kept in a JSON file you can also edit by hand (`hasta config` shows where)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

from hasta import paths
from hasta.actions import parse


def _desktop_keys() -> tuple[str, str]:
    """Next and previous virtual desktop on this system."""
    if sys.platform == "darwin":
        return "key:ctrl+right", "key:ctrl+left"
    if sys.platform == "win32":
        return "key:ctrl+cmd+right", "key:ctrl+cmd+left"
    return "key:ctrl+alt+right", "key:ctrl+alt+left"


def default_bindings() -> dict[str, str]:
    nxt, prev = _desktop_keys()
    return {
        "point": "pointer",  # point to move the mouse, pinch to click or drag
        "open:hold": "listen",  # hold an open hand still to talk to Hasta
        "open:swipe-left": nxt,
        "open:swipe-right": prev,
        "peace:swipe-left": "key:right",  # next slide, photo or page
        "peace:swipe-right": "key:left",
        "peace:swipe-up": "scroll:-5",
        "peace:swipe-down": "scroll:5",
        "fist:hold": "media:playpause",
    }


DEFAULTS: dict[str, Any] = {
    "camera": 0,
    "hands": 1,  # how many hands to track (2 costs more)
    "window": True,  # show the camera window with Hasta in it
    "builtin_gestures": True,  # open, fist, point, peace work before you train anything
    "strictness": 1.0,  # below 1: trained gestures must match more closely
    "pointer_speed": 1.0,
    "bindings": None,  # filled with default_bindings() when missing
    "allow_shell": False,
    "voice": {
        "enabled": True,
        "wake_word": False,  # listen all the time for the wake phrase (costs a little CPU)
        "wake_phrase": "hey lantern",
        "hearing": "good",  # good: Whisper (~140 MB) · light: Vosk only (~40 MB)
        "speech": "natural",  # natural: Piper neural voice (~63 MB) · system: the computer's voices
        "voice": None,  # a system voice name, when speech is "system"
    },
    "chat": {
        "provider": "none",  # none | anthropic | ollama
        "model": None,
        "ollama_url": "http://127.0.0.1:11434",
    },
}


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load(path: Path | None = None) -> dict[str, Any]:
    path = path or paths.config_file()
    saved: dict[str, Any] = {}
    if path.exists():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise SystemExit(f"[hasta] {path} isn't valid JSON ({e}). Fix it or delete it.") from None
    cfg = _merge(DEFAULTS, saved)
    if cfg["bindings"] is None:
        cfg["bindings"] = default_bindings()
    return cfg


def save(cfg: dict[str, Any], path: Path | None = None) -> Path:
    path = path or paths.config_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def check_bindings(bindings: dict[str, str]) -> list[str]:
    """Problems with the bindings, as readable lines (empty when all is well)."""
    problems = []
    for trigger, spec in bindings.items():
        try:
            parse(spec)
        except ValueError as e:
            problems.append(f"{trigger}: {e}")
        gesture, _, mod = trigger.partition(":")
        if not gesture:
            problems.append(f"{trigger!r}: no gesture name")
        if mod and mod != "hold" and mod not in {f"swipe-{d}" for d in ("left", "right", "up", "down")}:
            problems.append(f"{trigger}: after the colon use hold or swipe-left/right/up/down")
    return problems
