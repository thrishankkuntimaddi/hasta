"""Hasta running: watching your hands, doing what your gestures mean, talking with you."""

from __future__ import annotations

import queue
import sys
import threading
import time
from typing import Any

import numpy as np

from hasta import companion, models
from hasta.actions import Action, Executor
from hasta.binder import Binder
from hasta.classifier import GestureClassifier
from hasta.features import features
from hasta.hand import BUILTIN_GESTURES, Hand, builtin_gesture
from hasta.library import Library
from hasta.pointer import Pointer
from hasta.recognizer import Recognizer
from hasta.tracker import Camera, HandTracker, pick
from hasta.ui import Window
from hasta.voice.apps import installed_apps
from hasta.voice.brain import Chat, Reply, phrasebook, understand
from hasta.voice.speak import Speaker


def screen_size() -> tuple[int, int]:
    if sys.platform == "darwin":
        # Not Tk on a Mac: it clashes with the OpenCV window and can crash Tcl from another thread.
        try:
            import Quartz  # comes with pynput

            bounds = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
            return int(bounds.size.width), int(bounds.size.height)
        except Exception:  # noqa: BLE001
            return 1920, 1080
    try:
        import tkinter

        root = tkinter.Tk()
        root.withdraw()
        size = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return size
    except Exception:  # noqa: BLE001 - no display info: a common size is close enough
        return 1920, 1080


def recognize(hand: Hand, trained: GestureClassifier, builtins: bool) -> str | None:
    """Your trained gestures first; the built-in shapes only for names you haven't trained."""
    guess = trained.predict(features(hand)).gesture
    if guess is not None:
        return guess
    if builtins:
        b = builtin_gesture(hand)
        if b is not None and b not in trained.gestures:
            return b
    return None


class Hasta:
    def __init__(self, cfg: dict[str, Any], dry_run: bool = False, window: bool | None = None) -> None:
        self.cfg = cfg
        self.dry_run = dry_run
        self.window = Window(cfg["window"] if window is None else window)
        voice = cfg["voice"]
        # Set while Hasta talks, so its own voice from the speakers isn't heard as a command.
        self.mute = threading.Event()
        self.speaker = None
        if voice["enabled"]:
            piper = models.piper_voice(download=False) if voice.get("speech") == "natural" else None
            self.speaker = Speaker(piper, voice.get("voice"), self.mute)
        self.executor = Executor(dry_run, cfg["allow_shell"], say=self.say)
        self.trained = Library().classifier(cfg["strictness"])
        self.binder = Binder(cfg["bindings"])
        self.recognizer = Recognizer()
        self.pointer = Pointer(speed=cfg["pointer_speed"])
        self.screen = screen_size()
        self.paused = False
        self.running = True
        self._goodbye = False
        self.replies: queue.Queue[Reply] = queue.Queue()
        self._thinking = False
        self._asking = False
        self._seeing = ""
        self.ears = None
        self.chat = None
        self.apps: dict[str, str] = {}
        self.phrases: list[str] = []
        if voice["enabled"]:
            self._start_voice()
        provider = cfg["chat"]["provider"]
        if provider != "none":
            try:
                self.chat = Chat(provider, cfg["chat"]["model"], cfg["chat"]["ollama_url"])
            except Exception as e:  # noqa: BLE001
                print(f"[hasta] chat is off: {e}")

    # ---------- voice ----------

    def _start_voice(self) -> None:
        voice = self.cfg["voice"]
        whisper = None
        if voice.get("hearing") == "good":
            try:
                whisper = models.whisper(download=False)
            except Exception as e:  # noqa: BLE001
                print(f"[hasta] Whisper unavailable ({e}); using the light speech model")
        vosk_dir = models.speech_model(download=False)
        # The small model is only needed for the wake phrase, or when there's no Whisper.
        if whisper is not None and not voice["wake_word"]:
            vosk_dir = None
        if whisper is None and vosk_dir is None:
            print("[hasta] voice commands are off until you run `hasta setup`.")
            return
        try:
            from hasta.voice.listen import Ears

            self.ears = Ears(vosk_dir, whisper, self.mute)
        except Exception as e:  # noqa: BLE001 - no microphone, no PortAudio…
            print(f"[hasta] can't hear: {e}")
            return
        print(f"[hasta] hearing with {self.ears.engine}, speaking with the "
              f"{self.speaker.engine if self.speaker else 'no'} voice")  # fmt: skip
        self.apps = installed_apps()
        gestures = sorted({t.split(":")[0] for t in self.cfg["bindings"]} | set(self.trained.gestures))
        self.phrases = phrasebook(self.apps, gestures)
        if voice["wake_word"]:
            self.ears.start_wake(voice["wake_phrase"], self.phrases, self._heard)

    def say(self, text: str) -> None:
        self.window.say(text)
        print(f"[hasta] {text}")
        if self.speaker:
            self.speaker.say(text)

    def listen(self) -> None:
        """Push to talk: Hasta says it's listening, then hears one command."""
        if self.ears is None:
            self.say("I can't hear yet. Run hasta setup to turn on voice.")
            return
        # One listen at a time: a second request while one runs (holding a hand, then v) is
        # ignored, not answered with "I didn't catch that".
        if self._asking or self._thinking:
            return
        self._asking = True

        def run() -> None:
            try:
                self.window.lantern.mood = "listening"
                if self.speaker:
                    self.speaker.say(companion.line("listening"))
                    while self.speaker.busy:
                        time.sleep(0.05)
                loudest = 0.0

                def partial(p: str) -> None:
                    self.window.say(p + "…", 2)

                started = time.monotonic()
                text = self.ears.listen_once(phrases=self.phrases, on_partial=partial)
                loudest = self.ears.level
                if not text and time.monotonic() - started > 2 and loudest < 1e-4:
                    # Pure silence: the microphone isn't reaching us at all.
                    self.replies.put(Reply(
                        "I can't hear the microphone. Allow Microphone for your terminal in "
                        "System Settings, Privacy and Security."
                        if sys.platform == "darwin" else "I can't hear the microphone."
                    ))  # fmt: skip
                    return
                self._heard(text)
            finally:
                self._asking = False

        threading.Thread(target=run, daemon=True).start()

    def _heard(self, text: str) -> None:
        text = text.strip()
        if not text:
            self.replies.put(Reply(companion.line("unheard")))
            return
        self.window.say(f"“{text}”")
        gestures = {t: str(a) for t, a in self.binder.actions.items() if ":" not in t}
        reply = understand(text, gestures, self.apps or None)
        if reply is None:
            if self.chat is None:
                reply = Reply(companion.line("no_chat"))
            else:
                self._thinking = True
                self.window.lantern.mood = "thinking"
                try:
                    reply = self.chat.ask(text)
                finally:
                    self._thinking = False
        self.replies.put(reply)

    def _answer(self, reply: Reply) -> None:
        if reply.say:
            self.say(reply.say)
        if reply.control == "pause":
            self._set_paused(True, quiet=True)
        elif reply.control == "resume":
            self._set_paused(False, quiet=True)
        elif reply.control == "quit":
            self.running = False
            self._goodbye = True
        if reply.action:
            self.do(reply.action)

    # ---------- gestures ----------

    def _set_paused(self, paused: bool, quiet: bool = False) -> None:
        self.paused = paused
        self._release_pointer()
        if not quiet:
            self.say(companion.line("paused" if paused else "resumed"))

    def do(self, action: Action, label: str = "") -> None:
        if action.kind == "pause":
            self._set_paused(not self.paused)
            return
        if self.paused:
            return
        if action.kind == "listen":
            self.listen()
            return
        if action.kind == "pointer":
            return
        self.window.flash(label or str(action))
        try:
            self.executor.run(action)
        except Exception as e:  # noqa: BLE001 - one failed action mustn't stop Hasta
            print(f"[hasta] couldn't {action}: {e}")

    def _release_pointer(self) -> None:
        if self.pointer.reset().release:
            self.executor.button(False)

    def _step_pointer(self, hand: Hand, t: float) -> None:
        step = self.pointer.update(hand.anchor, hand.palm, hand.pinch, t)
        if step.press:
            self.executor.button(True)
        if step.release:
            self.executor.button(False)
        if step.move:
            self.executor.move_pointer(*step.move, self.screen)

    # ---------- the loop ----------

    def run(self) -> None:
        cam = Camera(self.cfg["camera"])
        tracker = HandTracker(str(models.hand_model()), self.cfg["hands"])
        pointer_gestures = self.binder.pointer_gestures()
        builtins = bool(self.cfg["builtin_gestures"])
        known = sorted(set(self.trained.gestures) | (set(BUILTIN_GESTURES) if builtins else set()))
        print(f"[hasta] watching for: {', '.join(known) or 'nothing yet (train one: hasta train NAME)'}")
        for name, shape in Library().overlaps().items() if builtins else ():
            print(f"[hasta] {name} is the same shape as the built-in {shape}, so {shape} won't work. "
                  f"To get it back: hasta forget {name}")  # fmt: skip
        if self.dry_run:
            print("[hasta] DRY RUN: only showing gestures, nothing is pressed or opened. "
                  "Run without --dry-run to control the computer.")  # fmt: skip
        print("[hasta] in the window: p pauses, v talks to Hasta, q quits.")
        self.say(companion.line("hello"))
        last_wrist: np.ndarray | None = None
        last_hand_at = 0.0
        frame_no = 0
        hands: list[Hand] = []
        pointing = False
        try:
            while self.running:
                frame = cam.read()
                if frame is None:
                    time.sleep(0.05)
                    continue
                frame_no += 1
                t = time.monotonic()
                # No hand for a while: look at one frame in three, to stay light.
                if t - last_hand_at < 1.0 or frame_no % 3 == 0:
                    hands = tracker.detect(frame)
                hand = pick(hands, last_wrist)
                if hand is not None:
                    last_hand_at = t
                    last_wrist = hand.wrist

                gesture = None
                if hand is not None:
                    gesture = recognize(hand, self.trained, builtins)
                    self._seeing = f"seeing: {gesture or '?'}"
                    # While pointing, a pinch changes the hand's shape: it's still the pointer.
                    if pointing and (gesture is None or hand.pinch < self.pointer.pinch_off):
                        gesture = self.recognizer.current
                else:
                    self._seeing = "no hand"
                for event in self.recognizer.update(
                    gesture, hand.wrist if hand else None, hand.palm if hand else 1.0, t
                ):
                    action = self.binder.handle(event)
                    if self.paused and event.trigger == "open:hold":
                        self._set_paused(False)
                    elif action:
                        self.do(action, event.trigger)

                now_pointing = (
                    not self.paused and hand is not None and self.recognizer.current in pointer_gestures
                )
                if now_pointing:
                    self._step_pointer(hand, t)
                elif pointing:
                    self._release_pointer()
                pointing = now_pointing

                while not self.replies.empty():
                    self._answer(self.replies.get_nowait())
                self._update_window(frame, hands)
        except KeyboardInterrupt:
            pass
        finally:
            self._release_pointer()
            cam.close()
            tracker.close()
            if self.ears:
                self.ears.close()
            if self.speaker:
                if self._goodbye:
                    self.speaker.finish()
                self.speaker.close()
            self.window.close()

    def _update_window(self, frame: np.ndarray, hands: list[Hand]) -> None:
        w = self.window
        talking = bool(self.speaker and self.speaker.busy)
        if self.paused:
            w.lantern.mood = "paused"
        elif self.ears and self.ears.listening:
            w.lantern.mood = "listening"
        elif self._thinking:
            w.lantern.mood = "thinking"
        elif talking:
            w.lantern.mood = "speaking"
        else:
            w.lantern.mood = "watching"
        talk = (0.5 + 0.5 * np.sin(time.monotonic() * 18)) if talking else 0.0
        w.gesture = self.recognizer.current or ""
        w.status = (
            "Paused · hold an open hand or press p to resume" if self.paused
            else f"{'DRY RUN · ' if self.dry_run else ''}{self._seeing} · p pause · v talk · q quit"
        )  # fmt: skip
        key = w.frame(frame, hands, talk)
        if key == ord("q"):
            self.running = False
        elif key == ord("p"):
            self._set_paused(not self.paused)
        elif key == ord("v"):
            self.listen()
