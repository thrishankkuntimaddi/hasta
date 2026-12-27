"""Hasta's voice.

"natural": Piper, a small neural voice that runs on this computer (a 63 MB voice, once).
"system": the voices the computer already has (macOS `say`, Windows' built-in synthesizer,
espeak-ng on Linux). Used when Piper isn't installed or its voice isn't downloaded.

Audio plays with plain blocking writes on the speaker's own thread: no audio callbacks.
"""

from __future__ import annotations

import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

WIN_SPEAK = (
    "Add-Type -AssemblyName System.Speech;"
    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
    "if ($env:HASTA_VOICE) { $s.SelectVoice($env:HASTA_VOICE) };"
    "$s.Speak([Console]::In.ReadToEnd())"
)


def system_command(voice: str | None = None) -> list[str] | None:
    """How to speak with a system voice (the text goes in on stdin), or None if nothing can."""
    if sys.platform == "darwin":
        return ["say", *(["-v", voice] if voice else []), "-f", "-"]
    if sys.platform == "win32":
        return ["powershell", "-NoProfile", "-NonInteractive", "-Command", WIN_SPEAK]
    for exe in ("espeak-ng", "espeak"):
        if shutil.which(exe):
            return [exe, *(["-v", voice] if voice else []), "--stdin"]
    return None


class Speaker:
    """Says things one after another in the background; `stop()` cuts it short.

    `mute` is set while speaking (and a moment after), so the microphone ignores Hasta's own
    voice coming out of the speakers."""

    def __init__(self, piper_model: Path | None = None, voice: str | None = None,
                 mute: threading.Event | None = None) -> None:  # fmt: skip
        self.voice = voice
        self.mute = mute or threading.Event()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._proc: subprocess.Popen[bytes] | None = None
        self._busy = threading.Event()
        self._cut = threading.Event()
        self._piper = None
        self.engine = "system"
        if piper_model is not None and piper_model.exists():
            try:
                import sounddevice  # noqa: F401
                from piper_tts import PiperVoice

                self._piper = PiperVoice.load(str(piper_model))
                self.engine = "natural"
            except Exception as e:  # noqa: BLE001 - fall back to the system voice
                print(f"[hasta] natural voice unavailable ({e}); using the system voice")
        self.available = self._piper is not None or system_command(voice) is not None or bool(
            shutil.which("spd-say")
        )
        self._thread = threading.Thread(target=self._run, daemon=True, name="hasta-voice")
        self._thread.start()

    @property
    def busy(self) -> bool:
        return self._busy.is_set() or not self._queue.empty()

    def say(self, text: str) -> None:
        text = text.strip()
        if text:
            self._queue.put(text)

    def stop(self) -> None:
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._cut.set()
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()

    def finish(self, timeout: float = 5.0) -> None:
        """Waits for what's already being said, up to `timeout` seconds."""
        end = time.monotonic() + timeout
        while self.busy and time.monotonic() < end:
            time.sleep(0.05)

    def close(self) -> None:
        self.stop()
        self._queue.put(None)
        self._thread.join(timeout=2)

    def _run(self) -> None:
        while (text := self._queue.get()) is not None:
            self._busy.set()
            self._cut.clear()
            self.mute.set()
            try:
                if self._piper is not None:
                    self._speak_piper(text)
                else:
                    self._speak_system(text)
            except Exception as e:  # noqa: BLE001 - never let speech take Hasta down
                print(f"[hasta] can't speak ({e}): {text}")
            finally:
                self._proc = None
                self._busy.clear()
                if self._queue.empty():
                    # The room still echoes for a moment after the last word.
                    threading.Timer(0.35, self._unmute).start()

    def _unmute(self) -> None:
        if not self._busy.is_set() and self._queue.empty():
            self.mute.clear()

    def _speak_piper(self, text: str) -> None:
        import sounddevice as sd

        stream = None
        try:
            for chunk in self._piper.synthesize(text):
                if self._cut.is_set():
                    break
                if stream is None:
                    stream = sd.RawOutputStream(samplerate=chunk.sample_rate, channels=1, dtype="int16")
                    stream.start()
                data = chunk.audio_int16_bytes
                step = chunk.sample_rate // 10 * 2  # a tenth of a second, so stop() is quick
                for i in range(0, len(data), step):
                    if self._cut.is_set():
                        break
                    stream.write(data[i : i + step])
        finally:
            if stream is not None:
                stream.stop()
                stream.close()

    def _speak_system(self, text: str) -> None:
        env = {**os.environ, **({"HASTA_VOICE": self.voice} if self.voice else {})}
        cmd = system_command(self.voice)
        if cmd:
            self._proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env
            )
            self._proc.communicate(text.encode("utf-8"))
        elif shutil.which("spd-say"):
            self._proc = subprocess.Popen(["spd-say", "-w", "--", text])
            self._proc.wait()
        else:
            print(f"[hasta] {text}")
