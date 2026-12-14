"""Hearing, offline, with Vosk's small English model (~40 MB, downloaded once).

Two ways to be heard: `listen_once()` after a gesture or key (push to talk), or
`start_wake()`, which listens all the time for the wake phrase and then for what follows.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path
from typing import Callable

RATE = 16000

# How a recognizer may hear the first word of "hey lantern".
LEADS = ("hey", "hi", "the", "a", "okay", "ok", "")


def heard_wake(text: str, phrase: str) -> str | None:
    """If `text` starts with the wake phrase, what came after it (may be empty); else None."""
    text = text.lower().strip()
    words = phrase.lower().split()
    name = " ".join(words[1:]) if len(words) > 1 and words[0] in LEADS else phrase.lower()
    for lead in LEADS:
        start = f"{lead} {name}".strip()
        if text == start or text.startswith(start + " "):
            return text[len(start) :].strip()
    return None


def _text(result: str) -> str:
    return json.loads(result).get("text", "")


def choose(phrase_text: str, free_text: str, phrases: set[str]) -> str:
    """The phrasebook's reading when it heard one whole phrase, otherwise open dictation."""
    return phrase_text if phrase_text in phrases else free_text


class Ears:
    def __init__(self, model_dir: Path) -> None:
        import sounddevice as sd
        import vosk

        vosk.SetLogLevel(-1)
        self._sd = sd
        self._vosk = vosk
        self._model = vosk.Model(str(model_dir))
        self._audio: queue.Queue[bytes] = queue.Queue()
        self._stream = None
        self._wake_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.listening = False
        self.muted = threading.Event()  # set while Hasta speaks, so it doesn't hear itself

    def _open(self) -> None:
        if self._stream is None:
            def callback(data, frames, when, status):  # noqa: ANN001 - sounddevice's signature
                if not self.muted.is_set():
                    self._audio.put(bytes(data))

            self._stream = self._sd.RawInputStream(
                samplerate=RATE, blocksize=4000, dtype="int16", channels=1, callback=callback
            )
            self._stream.start()

    def listen_once(self, timeout: float = 7.0, phrases: list[str] | None = None,
                    on_partial: Callable[[str], None] | None = None) -> str:  # fmt: skip
        """Everything said until a pause, or until `timeout`. Empty if nothing was said.

        With `phrases`, a second recognizer listens for exactly those, and wins when it heard
        one whole: commands and app names come through even where dictation mishears them."""
        self._open()
        while not self._audio.empty():
            self._audio.get_nowait()
        free = self._vosk.KaldiRecognizer(self._model, RATE)
        known = set(phrases or [])
        book = (
            self._vosk.KaldiRecognizer(self._model, RATE, json.dumps(sorted(known) + ["[unk]"]))
            if known
            else None
        )
        self.listening = True
        end = time.monotonic() + timeout
        try:
            while time.monotonic() < end:
                try:
                    data = self._audio.get(timeout=0.3)
                except queue.Empty:
                    continue
                if book is not None:
                    book.AcceptWaveform(data)
                if free.AcceptWaveform(data):
                    text = _text(free.Result())
                    if text:
                        return choose(_text(book.FinalResult()) if book else "", text, known)
                elif on_partial:
                    partial = json.loads(free.PartialResult()).get("partial", "")
                    if partial:
                        on_partial(partial)
                        end = max(end, time.monotonic() + 1.5)  # still talking: keep going
            return choose(_text(book.FinalResult()) if book else "", _text(free.FinalResult()), known)
        finally:
            self.listening = False

    def start_wake(self, phrase: str, phrases: list[str], on_command: Callable[[str], None]) -> None:
        """Listen in the background for the wake phrase (alone or followed by a command),
        then for the command after it. Only whole known phrases wake it, so chatter doesn't."""
        self._open()
        wake = phrase.lower()
        known = {wake} | {f"{wake} {p}" for p in phrases}

        def run() -> None:
            rec = self._vosk.KaldiRecognizer(self._model, RATE, json.dumps(sorted(known) + ["[unk]"]))
            rec.SetWords(True)
            while not self._stop.is_set():
                if self.listening:  # push to talk has the microphone
                    time.sleep(0.1)
                    continue
                try:
                    data = self._audio.get(timeout=0.3)
                except queue.Empty:
                    continue
                if not rec.AcceptWaveform(data):
                    continue
                result = json.loads(rec.Result())
                words = result.get("result", [])
                text = result.get("text", "")
                if text not in known or min((w["conf"] for w in words), default=0) < 0.85:
                    continue
                rest = heard_wake(text, wake) or ""
                on_command(rest or self.listen_once(phrases=phrases))

        self._wake_thread = threading.Thread(target=run, daemon=True)
        self._wake_thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
