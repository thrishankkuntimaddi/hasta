"""Speaking with the voices the computer already has: nothing to download.

macOS: `say`. Windows: the built-in speech synthesizer through PowerShell.
Linux: espeak-ng, espeak or spd-say (install one: `sudo apt install espeak-ng`).
"""

from __future__ import annotations

import queue
import shutil
import subprocess
import sys
import threading

WIN_SPEAK = (
    "Add-Type -AssemblyName System.Speech;"
    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
    "if ($env:HASTA_VOICE) { $s.SelectVoice($env:HASTA_VOICE) };"
    "$s.Speak([Console]::In.ReadToEnd())"
)


def command(voice: str | None = None) -> list[str] | None:
    """How to speak on this system (the text goes in on stdin), or None if nothing can."""
    if sys.platform == "darwin":
        return ["say", *(["-v", voice] if voice else []), "-f", "-"]
    if sys.platform == "win32":
        return ["powershell", "-NoProfile", "-NonInteractive", "-Command", WIN_SPEAK]
    for exe in ("espeak-ng", "espeak"):
        if shutil.which(exe):
            return [exe, *(["-v", voice] if voice else []), "--stdin"]
    if shutil.which("spd-say"):
        return None  # spd-say has no stdin; handled in Speaker
    return None


class Speaker:
    """Says things one after another in the background; `stop()` cuts it short."""

    def __init__(self, voice: str | None = None) -> None:
        self.voice = voice
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._proc: subprocess.Popen[bytes] | None = None
        self._busy = threading.Event()
        self.available = command(voice) is not None or bool(shutil.which("spd-say"))
        self._thread = threading.Thread(target=self._run, daemon=True)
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
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()

    def close(self) -> None:
        self.stop()
        self._queue.put(None)

    def _run(self) -> None:
        import os

        env = {**os.environ, **({"HASTA_VOICE": self.voice} if self.voice else {})}
        while (text := self._queue.get()) is not None:
            self._busy.set()
            try:
                cmd = command(self.voice)
                if cmd:
                    self._proc = subprocess.Popen(
                        cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, env=env,
                    )  # fmt: skip
                    self._proc.communicate(text.encode("utf-8"))
                elif shutil.which("spd-say"):
                    self._proc = subprocess.Popen(["spd-say", "-w", "--", text])
                    self._proc.wait()
                else:
                    print(f"[hasta] {text}")
            except OSError as e:
                print(f"[hasta] can't speak ({e}): {text}")
            finally:
                self._proc = None
                self._busy.clear()
