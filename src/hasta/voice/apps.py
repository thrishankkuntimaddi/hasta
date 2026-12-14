"""The apps installed on this computer, so "open …" can be heard and matched by name."""

from __future__ import annotations

import difflib
import os
import re
import sys
from functools import lru_cache
from pathlib import Path


def _clean(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", name.lower())).strip()


@lru_cache(maxsize=1)
def installed_apps() -> dict[str, str]:
    """Spoken name (lowercase words) → the name to launch it by."""
    found: dict[str, str] = {}
    if sys.platform == "darwin":
        for folder in ("/Applications", "/System/Applications", str(Path.home() / "Applications")):
            for p in Path(folder).glob("*.app"):
                found[_clean(p.stem)] = p.stem
    elif sys.platform == "win32":
        menus = [
            Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs",
            Path(os.environ.get("PROGRAMDATA", "C:/ProgramData")) / "Microsoft/Windows/Start Menu/Programs",
        ]
        for menu in menus:
            for p in menu.rglob("*.lnk"):
                if "uninstall" not in p.stem.lower():
                    found[_clean(p.stem)] = str(p)
    else:
        dirs = [Path("/usr/share/applications"), Path.home() / ".local/share/applications"]
        for d in dirs:
            for p in d.glob("*.desktop"):
                try:
                    text = p.read_text(errors="ignore")
                except OSError:
                    continue
                if m := re.search(r"^Name=(.+)$", text, re.M):
                    found[_clean(m.group(1))] = p.stem
    return {k: v for k, v in found.items() if k}


def match_app(heard: str, apps: dict[str, str] | None = None) -> str | None:
    """The installed app that sounds most like what was heard, if one is close enough."""
    apps = installed_apps() if apps is None else apps
    heard = _clean(heard)
    if heard in apps:
        return apps[heard]
    # Compare letters without spaces: "spot a fy" should still find Spotify.
    squash = {k.replace(" ", ""): v for k, v in apps.items()}
    best = difflib.get_close_matches(heard.replace(" ", ""), list(squash), n=1, cutoff=0.72)
    return squash[best[0]] if best else None
