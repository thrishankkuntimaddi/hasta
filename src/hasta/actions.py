"""What a gesture or a voice command does, written as a short line of text.

    key:mod+c           a key or a combination (mod is Cmd on a Mac, Ctrl elsewhere)
    type:hello there    type some text
    click | right-click | double-click
    scroll:up | scroll:down | scroll:-3
    media:playpause | media:next | media:previous
    volume:up | volume:down | volume:mute
    open:https://...    a website, file or folder
    app:Spotify         start an app
    say:Hello!          Hasta says something
    pointer             while this gesture is held, your hand moves the mouse; pinch to click
    pause               stop or start watching your hands
    listen              Hasta listens for a voice command
    shell:...           run a command (only when "allow_shell" is on in the config)
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import webbrowser
from dataclasses import dataclass
from typing import Any, Callable

MAC = sys.platform == "darwin"
WINDOWS = sys.platform == "win32"

KINDS = {
    "key", "type", "click", "right-click", "double-click", "scroll", "media", "volume",
    "open", "app", "say", "pointer", "pause", "listen", "shell",
}  # fmt: skip
NEEDS_VALUE = {"key", "type", "scroll", "media", "volume", "open", "app", "say", "shell"}
MEDIA = {"playpause", "next", "previous"}
VOLUME = {"up", "down", "mute"}

# Friendly key names to pynput's names.
KEY_NAMES = {
    "ctrl": "ctrl", "control": "ctrl", "shift": "shift", "alt": "alt", "option": "alt",
    "cmd": "cmd", "command": "cmd", "super": "cmd", "win": "cmd", "windows": "cmd",
    "enter": "enter", "return": "enter", "tab": "tab", "esc": "esc", "escape": "esc",
    "space": "space", "backspace": "backspace", "delete": "delete", "del": "delete",
    "up": "up", "down": "down", "left": "left", "right": "right",
    "home": "home", "end": "end", "pageup": "page_up", "pagedown": "page_down",
    "capslock": "caps_lock",
    **{f"f{i}": f"f{i}" for i in range(1, 21)},
}  # fmt: skip


@dataclass(frozen=True)
class Action:
    kind: str
    value: str = ""

    def __str__(self) -> str:
        return f"{self.kind}:{self.value}" if self.value else self.kind


def keys(combo: str) -> list[str]:
    """`mod+shift+t` into pynput key names (single characters stay as they are)."""
    out = []
    for part in combo.lower().replace(" ", "").split("+"):
        if not part:
            raise ValueError(f"empty key in {combo!r}")
        if part == "mod":
            part = "cmd" if MAC else "ctrl"
        if part in KEY_NAMES:
            out.append(KEY_NAMES[part])
        elif len(part) == 1:
            out.append(part)
        else:
            raise ValueError(f"unknown key {part!r} (try ctrl, shift, alt, cmd, mod, a, 1, f5, left…)")
    return out


def parse(spec: str) -> Action:
    """Reads an action line; raises ValueError with a helpful message if it's not right."""
    spec = spec.strip()
    kind, _, value = spec.partition(":")
    kind, value = kind.strip().lower(), value.strip()
    if kind not in KINDS:
        raise ValueError(f"unknown action {kind!r}; one of: {', '.join(sorted(KINDS))}")
    if kind in NEEDS_VALUE and not value:
        raise ValueError(f"{kind} needs a value, like {kind}:…")
    if kind == "key":
        keys(value)
    elif kind == "media" and value.lower() not in MEDIA:
        raise ValueError(f"media is one of {', '.join(sorted(MEDIA))}")
    elif kind == "volume" and value.lower() not in VOLUME:
        raise ValueError(f"volume is one of {', '.join(sorted(VOLUME))}")
    elif kind == "scroll":
        if value.lower() not in {"up", "down"}:
            try:
                int(value)
            except ValueError:
                raise ValueError("scroll is up, down, or a number of steps") from None
    if kind in {"media", "volume", "scroll"}:
        value = value.lower()
    return Action(kind, value)


class Executor:
    """Carries actions out with the real mouse and keyboard (or only prints them, dry_run)."""

    def __init__(
        self,
        dry_run: bool = False,
        allow_shell: bool = False,
        say: Callable[[str], None] | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        self.dry_run = dry_run
        self.allow_shell = allow_shell
        self.say = say or (lambda text: log(f"[say] {text}"))
        self.log = log
        self._keyboard: Any = None
        self._mouse: Any = None
        if not dry_run:
            from pynput import keyboard, mouse

            self._kb = keyboard
            self._ms = mouse
            self._keyboard = keyboard.Controller()
            self._mouse = mouse.Controller()

    # The two actions the app handles itself (they change Hasta, not the computer).
    APP_ACTIONS = {"pointer", "pause", "listen"}

    def run(self, action: Action) -> None:
        if action.kind == "say":
            self.say(action.value)
            return
        if action.kind == "shell" and not self.allow_shell:
            self.log('[hasta] shell actions are off; turn on "allow_shell" in the config to use them')
            return
        if self.dry_run:
            self.log(f"[dry run] {action}")
            return
        getattr(self, "_" + action.kind.replace("-", "_"))(action.value)

    def _press(self, names: list[str]) -> None:
        resolved = [getattr(self._kb.Key, n) if len(n) > 1 else n for n in names]
        for k in resolved:
            self._keyboard.press(k)
        for k in reversed(resolved):
            self._keyboard.release(k)

    def _key(self, value: str) -> None:
        self._press(keys(value))

    def _type(self, value: str) -> None:
        self._keyboard.type(value)

    def _click(self, _: str = "", button: str = "left", count: int = 1) -> None:
        self._mouse.click(getattr(self._ms.Button, button), count)

    def _right_click(self, _: str) -> None:
        self._click(button="right")

    def _double_click(self, _: str) -> None:
        self._click(count=2)

    def _scroll(self, value: str) -> None:
        steps = {"up": 3, "down": -3}.get(value) or int(value)
        self._mouse.scroll(0, steps)

    def _media(self, value: str) -> None:
        self._press([{"playpause": "media_play_pause", "next": "media_next", "previous": "media_previous"}[value]])

    def _volume(self, value: str) -> None:
        self._press([{"up": "media_volume_up", "down": "media_volume_down", "mute": "media_volume_mute"}[value]])

    def _open(self, value: str) -> None:
        if "://" in value or value.startswith("www."):
            webbrowser.open(value if "://" in value else f"https://{value}")
        else:
            open_path(value)

    def _app(self, value: str) -> None:
        open_app(value)

    def _shell(self, value: str) -> None:
        subprocess.Popen(value, shell=True)  # noqa: S602 - the user's own command, opted in

    # Moving the mouse is continuous, not a one-off action.
    def move_pointer(self, dx: float, dy: float, screen: tuple[int, int]) -> None:
        if self.dry_run:
            return
        scale = (screen[0] + screen[1]) / 2
        x, y = self._mouse.position
        self._mouse.position = (int(x + dx * scale), int(y + dy * scale))

    def button(self, down: bool) -> None:
        if self.dry_run:
            self.log("[dry run] press" if down else "[dry run] release")
            return
        (self._mouse.press if down else self._mouse.release)(self._ms.Button.left)


def open_path(target: str) -> None:
    if WINDOWS:
        import os

        os.startfile(target)  # noqa: S606
    else:
        subprocess.Popen(["open" if MAC else "xdg-open", target])


def open_app(name: str) -> None:
    if MAC:
        subprocess.Popen(["open", "-a", name])
    elif WINDOWS:
        # `start` finds apps registered with Windows (spotify, chrome, notepad…).
        subprocess.Popen(["cmd", "/c", "start", "", name])
    else:
        exe = shutil.which(name) or shutil.which(name.lower())
        if exe:
            subprocess.Popen([exe])
        else:
            subprocess.Popen(["gtk-launch", name.lower()])
