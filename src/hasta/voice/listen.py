"""Hearing, offline.

Commands and questions: recorded until you stop talking, then written down by Whisper (good
with accents and noisy rooms), or by Vosk's small model when Whisper isn't installed. The
result snaps to a known command or app when it's close to one.

The wake phrase: Vosk listening for exactly "hey lantern" (cheap enough to run all the time).
"""

from __future__ import annotations

import difflib
import json
import re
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


def snap(text: str, phrases: list[str] | set[str]) -> str:
    """Whisper writes "Open Spotify." or "Next slide, please": make it plain lowercase words,
    and when it's very close to a known command, use the command exactly."""
    t = re.sub(r"[^a-z0-9' ]", " ", text.lower().replace("-", " "))
    t = re.sub(r"\s+", " ", t).strip()
    if not phrases or t in phrases:
        return t
    near = difflib.get_close_matches(t, list(phrases), n=1, cutoff=0.86)
    return near[0] if near else t


BLOCK = 1600  # a tenth of a second


class Ears:
    """The microphone, opened once, read by one thread with plain blocking reads.

    No PortAudio callback: macOS calls a callback on its own audio thread, and a callback
    whose Python side is gone (a stream dropped, or two opened at once) crashes the process.
    """

    def __init__(self, vosk_dir: Path | None = None, whisper=None,  # noqa: ANN001
                 muted: threading.Event | None = None) -> None:  # fmt: skip
        import sounddevice as sd

        self._vosk = None
        self._model = None
        if vosk_dir is not None:
            import vosk

            vosk.SetLogLevel(-1)
            self._vosk = vosk
            self._model = vosk.Model(str(vosk_dir))
        if whisper is None and self._model is None:
            raise RuntimeError("no speech recognition model: run hasta setup")
        self._whisper = whisper
        self.engine = "whisper" if whisper is not None else "vosk"
        self._audio: queue.Queue[bytes] = queue.Queue(maxsize=300)
        self._stop = threading.Event()
        self._one_at_a_time = threading.Lock()
        self._wake_thread: threading.Thread | None = None
        self.listening = False
        self.level = 0.0  # loudness of the last tenth of a second, 0..1
        self.noise = 0.0  # the room's usual loudness when nobody talks
        self.muted = muted or threading.Event()  # set while Hasta speaks: don't hear itself
        self._stream = sd.RawInputStream(samplerate=RATE, blocksize=BLOCK, dtype="int16", channels=1)
        self._stream.start()
        self._reader = threading.Thread(target=self._read, daemon=True, name="hasta-mic")
        self._reader.start()

    @property
    def can_wake(self) -> bool:
        return self._model is not None

    def _read(self) -> None:
        import numpy as np

        while not self._stop.is_set():
            try:
                data, _overflowed = self._stream.read(BLOCK)
            except Exception:  # noqa: BLE001 - the stream closed under us: we're shutting down
                return
            block = bytes(data)
            samples = np.frombuffer(block, dtype=np.int16).astype(np.float32)
            self.level = float(np.sqrt(np.mean(samples**2)) / 32768) if len(samples) else 0.0
            if not self.listening and (self.noise == 0 or self.level < self.noise * 2):
                self.noise = self.level if self.noise == 0 else self.noise * 0.97 + self.level * 0.03
            if self.muted.is_set():
                continue
            if self._audio.full():  # nobody is listening: keep only recent audio
                try:
                    self._audio.get_nowait()
                except queue.Empty:
                    pass
            self._audio.put_nowait(block)

    def _drain(self) -> None:
        while not self._audio.empty():
            try:
                self._audio.get_nowait()
            except queue.Empty:
                break

    def record(self, timeout: float = 6.0, longest: float = 12.0, quiet_after: float = 0.8) -> bytes:
        """What you say, from when you start until you pause; empty if you said nothing."""
        self._drain()
        threshold = max(self.noise * 3.0, 0.004)
        before: list[bytes] = []  # a moment from just before you started, so no word is cut
        said: list[bytes] = []
        quiet = 0.0
        start = time.monotonic()
        while True:
            try:
                block = self._audio.get(timeout=0.3)
            except queue.Empty:
                block = b""
            now = time.monotonic()
            loud = bool(block) and self.level > threshold
            if not said:
                if loud:
                    said = [*before, block]
                elif now - start > timeout:
                    return b""
                elif block:
                    before = (before + [block])[-4:]
                continue
            said.append(block)
            quiet = 0.0 if loud else quiet + 0.1
            if quiet >= quiet_after or now - start > timeout + longest:
                return b"".join(said)

    def transcribe(self, audio: bytes, phrases: list[str] | None = None) -> str:
        if not audio:
            return ""
        known = set(phrases or [])
        if self._whisper is not None:
            import numpy as np

            samples = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768
            segments, _ = self._whisper.transcribe(
                samples, language="en", beam_size=1, condition_on_previous_text=False
            )
            return snap(" ".join(s.text for s in segments), known)
        free = self._vosk.KaldiRecognizer(self._model, RATE)
        free.AcceptWaveform(audio)
        heard = _text(free.FinalResult())
        if known:
            book = self._vosk.KaldiRecognizer(self._model, RATE, json.dumps(sorted(known) + ["[unk]"]))
            book.AcceptWaveform(audio)
            heard = choose(_text(book.FinalResult()), heard, known)
        return snap(heard, known)

    def listen_once(self, timeout: float = 6.0, phrases: list[str] | None = None,
                    on_partial: Callable[[str], None] | None = None) -> str:  # fmt: skip
        """One command or question, written down. Empty if nothing was said, or if a listen
        is already running."""
        if not self._one_at_a_time.acquire(blocking=False):
            return ""
        self.listening = True
        try:
            audio = self.record(timeout)
            if audio and on_partial:
                on_partial("…")
            return self.transcribe(audio, phrases)
        finally:
            self.listening = False
            self._one_at_a_time.release()

    def start_wake(self, phrase: str, phrases: list[str], on_command: Callable[[str], None]) -> None:
        """Listen in the background for the wake phrase (alone or followed by a command),
        then for the command after it. Only whole known phrases wake it, so chatter doesn't."""
        if self._model is None:
            print("[hasta] the wake phrase needs the small speech model: run hasta setup")
            return
        wake = phrase.lower()
        known = {wake} | {f"{wake} {p}" for p in phrases}

        def run() -> None:
            rec = self._vosk.KaldiRecognizer(self._model, RATE, json.dumps(sorted(known) + ["[unk]"]))
            rec.SetWords(True)
            while not self._stop.is_set():
                if self.listening:  # push to talk has the microphone
                    time.sleep(0.1)
                    rec.Reset()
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

        self._wake_thread = threading.Thread(target=run, daemon=True, name="hasta-wake")
        self._wake_thread.start()

    def close(self) -> None:
        self._stop.set()
        # Let the reader finish its read before the stream goes away.
        self._reader.join(timeout=1.0)
        if self._wake_thread is not None:
            self._wake_thread.join(timeout=1.0)
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:  # noqa: BLE001
            pass
