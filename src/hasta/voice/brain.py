"""What Hasta does with what you say.

Everyday commands ("open Spotify", "next slide", "volume up", "scroll down") are understood
right here, offline and instantly. Anything else goes to a chat model if you set one up
(Claude, or a local model through Ollama); Hasta answers out loud and may do one safe action.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime
from typing import Any

from hasta.actions import Action, parse
from hasta.voice.apps import match_app

PERSONA = (
    "You are Hasta, a small lantern spirit who lives in the corner of the user's screen and "
    "helps them run their computer with their hands and voice. You're warm, quick and a little "
    "playful. Everything you say is spoken aloud, so answer in one or two short sentences, with "
    "no lists, markdown or emoji. If the user asks you to do something on the computer, you may "
    "do one action: put it in `action` using one of these forms, or null: "
    "key:<combo> (e.g. key:mod+c, mod is Cmd on Mac and Ctrl elsewhere), type:<text>, click, "
    "scroll:up, scroll:down, media:playpause, media:next, media:previous, volume:up, "
    "volume:down, volume:mute, open:<https URL>, app:<app name>. Never invent other actions."
)
# Actions a chat model may ask for: never shell, never changing Hasta itself.
CHAT_ACTIONS = {"key", "type", "click", "scroll", "media", "volume", "open", "app"}

REPLY_SCHEMA = {
    "type": "object",
    "properties": {
        "say": {"type": "string"},
        "action": {"type": ["string", "null"]},
    },
    "required": ["say", "action"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Reply:
    say: str = ""
    action: Action | None = None
    # Handled by the app: "pause", "resume", "quit"
    control: str | None = None


def _url(target: str) -> str | None:
    t = target.strip().lower().replace(" dot ", ".")
    if re.fullmatch(r"[a-z0-9-]+(\.[a-z0-9-]+)+(/\S*)?", t):
        return f"https://{t}"
    return None


SIMPLE: list[tuple[str, str, str]] = [  # pattern, action, what Hasta says
    (r"(next|forward)( slide| page| photo)?", "key:right", ""),
    (r"(previous|back|go back)( slide| page| photo)?", "key:left", ""),
    (r"(next|skip)( this| the)?( song| track)", "media:next", "Next one."),
    (r"(previous|last)( song| track)", "media:previous", ""),
    (r"(play|pause|stop)( the)?( music| song| video)?|resume the (music|song|video)", "media:playpause", ""),
    (r"(turn it |volume )up|louder", "volume:up", ""),
    (r"(turn it |volume )down|quieter|softer", "volume:down", ""),
    (r"mute|unmute", "volume:mute", ""),
    (r"scroll up", "scroll:up", ""),
    (r"scroll down", "scroll:down", ""),
    (r"click", "click", ""),
    (r"double click", "double-click", ""),
    (r"right click", "right-click", ""),
    (r"copy( that| this| it)?", "key:mod+c", "Copied."),
    (r"paste( it| that)?", "key:mod+v", ""),
    (r"undo( that)?", "key:mod+z", ""),
    (r"(new|open a new) tab", "key:mod+t", ""),
    (r"close (the |this )?tab", "key:mod+w", ""),
    (r"switch (app|window)s?", "key:mod+tab", ""),
]

# Exactly what the speech recognizer listens for first. Matching one of these whole is far more
# reliable than open dictation; anything else falls back to open dictation (and the chat model).
COMMAND_PHRASES = [
    "next", "next slide", "next page", "next photo", "previous", "previous slide", "back", "go back",
    "skip this song", "next song", "next track", "previous song", "previous track",
    "play", "pause", "stop", "play the music", "pause the music", "resume the music",
    "volume up", "volume down", "turn it up", "turn it down", "louder", "quieter", "mute", "unmute",
    "scroll up", "scroll down", "click", "double click", "right click",
    "copy", "copy that", "paste", "undo", "new tab", "close tab", "close this tab", "switch apps",
    "what time is it", "help", "what can you do",
    "stop watching", "pause gestures", "hands off", "resume", "resume watching", "hands on",
    "goodbye", "quit",
]  # fmt: skip


def phrasebook(apps: dict[str, str] | None = None, gestures: list[str] | None = None) -> list[str]:
    """Every whole command to listen for: the built-ins, "open <each app>", your gestures."""
    phrases = list(COMMAND_PHRASES)
    phrases += [f"open {name}" for name in (apps or {}) if len(name) < 40]
    phrases += [g.replace("-", " ") for g in gestures or []]
    return phrases


HELP = (
    "Point to move the mouse and pinch to click. Swipe an open hand to change desktops, hold a "
    "fist to play or pause, or teach me your own gestures with hasta train. You can also tell "
    "me to open an app, go to a website, or skip a song."
)


def understand(
    text: str, gestures: dict[str, str] | None = None, apps: dict[str, str] | None = None
) -> Reply | None:
    """Commands that need no chat model. None means: ask the chat model, if there is one.

    `apps` (spoken name → launch name) lets "open …" find installed apps even when misheard."""
    t = re.sub(r"[^a-z0-9 .'-]", "", text.lower()).strip()
    t = re.sub(r"^(please |can you |could you |hasta )+", "", t)
    t = re.sub(r" (please|for me|now)$", "", t).strip()
    if not t:
        return Reply()
    # Hasta itself first: "resume" means watching again, not the music.
    if re.fullmatch(r"(stop|pause) (watching|gestures|hands)|hands off", t):
        return Reply("Okay, hands off. Say resume when you want me back.", control="pause")
    if re.fullmatch(r"(resume|start)( watching| gestures| hands)?|hands on", t):
        return Reply("I'm watching again.", control="resume")
    if re.fullmatch(r"(quit|goodbye|bye|go to sleep)( hasta)?", t):
        return Reply("Bye for now.", control="quit")
    for pattern, action, say in SIMPLE:
        if re.fullmatch(pattern, t):
            return Reply(say, parse(action))
    if m := re.fullmatch(r"(open|launch|start|go to|show me) (.+)", t):
        target = m.group(2).removeprefix("the ").strip()
        url = _url(target)
        if url:
            return Reply(f"Opening {target}.", parse(f"open:{url}"))
        if m.group(1) != "go to":
            app = match_app(target, apps)
            if app is not None:
                return Reply(f"Opening {Path(app).stem}.", parse(f"app:{app}"))
            if apps is not None:  # we know what's installed, and it isn't
                return Reply(f"I can't find {target} on this computer.")
            return Reply(f"Opening {target}.", parse(f"app:{target.title()}"))
    if m := re.fullmatch(r"(search|google|look up)( for)? (.+)", t):
        q = urllib.request.quote(m.group(3))
        return Reply(f"Searching for {m.group(3)}.", parse(f"open:https://www.google.com/search?q={q}"))
    if m := re.fullmatch(r"type (.+)", t):
        return Reply("", parse(f"type:{m.group(1)}"))
    if re.fullmatch(r"(what time is it|what's the time|time)", t):
        now = datetime.now()
        return Reply(f"It's {now.hour % 12 or 12}:{now.minute:02d}.")
    if re.fullmatch(r"(help|what can you do)", t):
        return Reply(HELP)
    for name, action in (gestures or {}).items():
        if t == name.replace("-", " "):
            return Reply("", parse(action))
    return None


def to_reply(raw: str) -> Reply:
    """A chat model's JSON answer into a Reply, keeping only actions it may take."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return Reply(raw.strip()[:400])
    action = None
    spec = data.get("action")
    if isinstance(spec, str) and spec.strip():
        try:
            parsed = parse(spec)
            if parsed.kind in CHAT_ACTIONS and not (parsed.kind == "open" and "://" not in parsed.value):
                action = parsed
        except ValueError:
            pass
    return Reply(str(data.get("say", "")).strip(), action)


class Chat:
    """A short conversation with a chat model. Keeps the last few turns for context."""

    def __init__(self, provider: str, model: str | None = None, ollama_url: str = "") -> None:
        self.provider = provider
        self.ollama_url = ollama_url.rstrip("/")
        self.history: list[dict[str, str]] = []
        if provider == "anthropic":
            import anthropic

            self._anthropic = anthropic
            self._client = anthropic.Anthropic()
            self.model = model or "claude-opus-5-5"
        elif provider == "ollama":
            self.model = model or "qwen2.5:3b"
        else:
            raise ValueError(f"unknown chat provider {provider!r}")

    def ask(self, text: str) -> Reply:
        self.history.append({"role": "user", "content": text})
        self.history = self.history[-12:]
        try:
            raw = self._claude() if self.provider == "anthropic" else self._ollama()
        except Exception as e:  # noqa: BLE001 - any failure becomes a spoken apology
            self.history.pop()
            return Reply(self._sorry(e))
        reply = to_reply(raw)
        self.history.append({"role": "assistant", "content": raw})
        return reply

    def _claude(self) -> str:
        response = self._client.beta.messages.create(
            model=self.model,
            max_tokens=1024,
            system=PERSONA,
            messages=self.history,  # type: ignore[arg-type]
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": REPLY_SCHEMA}},
            # If Claude declines, the API retries on a fallback model within the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            return json.dumps({"say": "I can't help with that one.", "action": None})
        return "".join(b.text for b in response.content if b.type == "text")

    def _ollama(self) -> str:
        body = json.dumps({
            "model": self.model,
            "stream": False,
            "format": REPLY_SCHEMA,
            "messages": [{"role": "system", "content": PERSONA}, *self.history],
        }).encode()  # fmt: skip
        req = urllib.request.Request(
            f"{self.ollama_url}/api/chat", body, {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - the user's local Ollama
            data: dict[str, Any] = json.loads(r.read())
        return str(data.get("message", {}).get("content", ""))

    def _sorry(self, e: Exception) -> str:
        if self.provider == "anthropic":
            a = self._anthropic
            if isinstance(e, a.AuthenticationError):
                return "I can't sign in to Claude. Run ant auth login, or set an API key."
            if isinstance(e, a.RateLimitError):
                return "Claude is busy right now. Try me again in a moment."
            if isinstance(e, a.APIConnectionError):
                return "I can't reach Claude. Are we online?"
            if isinstance(e, a.APIStatusError):
                return f"Claude had a problem, error {e.status_code}."
        if isinstance(e, OSError):
            return "I can't reach Ollama. Is it running?"
        return "Something went wrong with my thinking just then."
