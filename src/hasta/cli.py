"""The `hasta` command."""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
import sys

from hasta import __version__, config, models, paths
from hasta.actions import __doc__ as ACTIONS_HELP
from hasta.actions import parse
from hasta.library import Library, check_name

MAC = sys.platform == "darwin"


def _ask(question: str, default: bool = True) -> bool:
    hint = "Y/n" if default else "y/N"
    try:
        answer = input(f"{question} [{hint}] ").strip().lower()
    except EOFError:
        return default
    return default if not answer else answer.startswith("y")


def _choose(question: str, options: list[str], default: str) -> str:
    try:
        answer = input(f"{question} ({'/'.join(options)}) [{default}] ").strip().lower()
    except EOFError:
        return default
    return answer if answer in options else default


# ---------- commands ----------


def cmd_run(args: argparse.Namespace) -> int:
    from hasta.app import Hasta

    cfg = config.load()
    if problems := config.check_bindings(cfg["bindings"]):
        print("[hasta] fix these bindings first (hasta bindings):\n  " + "\n  ".join(problems))
        return 1
    if args.camera is not None:
        cfg["camera"] = args.camera
    Hasta(cfg, dry_run=args.dry_run, window=False if args.no_window else None).run()
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from hasta.train import record

    name = "_none" if args.background else args.name
    if not name:
        print("Give the gesture a name: hasta train thumbs-up")
        return 1
    try:
        name = check_name(name)
    except ValueError as e:
        print(f"[hasta] {e}")
        return 1
    n = record(name, args.seconds, args.rounds, args.add, config.load()["camera"])
    if n and name != "_none":
        bound = [t for t in config.load()["bindings"] if t.split(":")[0] == name]
        if not bound:
            print(f"Now give it a job, for example:\n  hasta bind {name} key:mod+c\n  hasta bind {name}:hold media:playpause")
    return 0 if n else 1


def cmd_gestures(_: argparse.Namespace) -> int:
    cfg = config.load()
    lib = Library()
    names = lib.names()
    samples = lib.load()
    print("Your gestures:" if names else "No trained gestures yet. Try: hasta train thumbs-up")
    for name in names:
        label = "ordinary movement (never fires)" if name == "_none" else name
        print(f"  {label:<24} {len(samples.get(name, [])):>4} samples")
    if cfg["builtin_gestures"]:
        print("Built in: open, fist, point, peace (yours win if you train the same name)")
    return 0


def cmd_forget(args: argparse.Namespace) -> int:
    if Library().forget(args.name):
        print(f"Forgot {args.name}.")
        return 0
    print(f"No gesture called {args.name}.")
    return 1


def cmd_bind(args: argparse.Namespace) -> int:
    cfg = config.load()
    spec = " ".join(args.action)
    try:
        parse(spec)
    except ValueError as e:
        print(f"[hasta] {e}\n{ACTIONS_HELP}")
        return 1
    cfg["bindings"][args.trigger] = spec
    if problems := config.check_bindings({args.trigger: spec}):
        print("[hasta] " + "; ".join(problems))
        return 1
    config.save(cfg)
    print(f"{args.trigger} → {spec}")
    return 0


def cmd_unbind(args: argparse.Namespace) -> int:
    cfg = config.load()
    if cfg["bindings"].pop(args.trigger, None) is None:
        print(f"Nothing is bound to {args.trigger}.")
        return 1
    config.save(cfg)
    print(f"Unbound {args.trigger}.")
    return 0


def cmd_bindings(_: argparse.Namespace) -> int:
    cfg = config.load()
    for trigger, spec in sorted(cfg["bindings"].items()):
        print(f"  {trigger:<22} → {spec}")
    print("\nTriggers: NAME, NAME:hold, NAME:swipe-left|right|up|down.  Actions: hasta bind --help")
    return 0


def cmd_say(args: argparse.Namespace) -> int:
    from hasta.voice.speak import Speaker

    cfg = config.load()
    piper = models.piper_voice(download=False) if cfg["voice"]["speech"] == "natural" else None
    s = Speaker(piper, cfg["voice"].get("voice"))
    if not s.available:
        print("No voice found. On Linux: sudo apt install espeak-ng")
        return 1
    s.say(" ".join(args.text) or "Hi, I'm Hasta.")
    import time

    time.sleep(0.2)
    while s.busy:
        time.sleep(0.1)
    return 0


def cmd_config(_: argparse.Namespace) -> int:
    path = paths.config_file()
    if not path.exists():
        config.save(config.load())
    print(path)
    return 0


def _permissions_help() -> None:
    if MAC:
        print(
            "\nmacOS asks once for each of these, for the app you run Hasta from (Terminal, iTerm…):\n"
            "  • Camera, to see your hands\n"
            "  • Accessibility, to move the mouse and press keys\n"
            "  • Microphone, for voice\n"
            "System Settings → Privacy & Security → each of the above → turn on your terminal."
        )
        if _ask("Open Accessibility settings now?", False):
            subprocess.run(
                ["open", "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"],
                check=False,
            )
    elif sys.platform.startswith("linux"):
        print(
            "\nOn Linux Hasta controls the mouse and keyboard through X11. On Wayland, log in to an\n"
            "X11 (\"Xorg\") session for gestures to move things. Voice needs:\n"
            "  sudo apt install espeak-ng libportaudio2"
        )


def _camera_ok(index: int, wait: float = 12.0) -> str | None:
    """None if the camera sends a picture; otherwise what's wrong. Never hangs: macOS may be
    showing its permission prompt, which can take a while to answer."""
    import threading

    result: list[str | None] = []

    def check() -> None:
        try:
            from hasta.tracker import Camera

            cam = Camera(index)
            ok = cam.read() is not None
            cam.close()
            result.append(None if ok else "it opened but sent no picture (permission?)")
        except RuntimeError as e:
            result.append(str(e))

    t = threading.Thread(target=check, daemon=True)
    t.start()
    t.join(wait)
    return result[0] if result else "no answer from the camera (a permission prompt may be waiting)"


def _try_voice(cfg: dict) -> None:
    """Hasta says hello, then listens once, so you know both directions work."""
    import threading
    import time

    from hasta.voice.speak import Speaker

    mute = threading.Event()
    piper = models.piper_voice(download=False) if cfg["voice"]["speech"] == "natural" else None
    speaker = Speaker(piper, cfg["voice"].get("voice"), mute)
    speaker.say("Hi, I'm Hasta. Say next slide, so I can check I hear you.")
    time.sleep(0.2)
    while speaker.busy:
        time.sleep(0.05)
    speaker.close()
    try:
        from hasta.voice.listen import Ears

        whisper = models.whisper(download=False) if cfg["voice"]["hearing"] == "good" else None
        ears = Ears(None if whisper else models.speech_model(download=False), whisper, mute)
    except Exception as e:  # noqa: BLE001
        print(f"  Microphone ✗ {e}")
        return
    print("  Listening… say: next slide")
    time.sleep(0.6)  # learn the room's background noise
    text = ears.listen_once(timeout=6, phrases=["next slide"])
    level = ears.level
    ears.close()
    if text:
        print(f"  Heard: “{text}” {'✓' if text == 'next slide' else '(not quite, but it hears you)'}")
    elif level < 1e-4:
        print("  Microphone ✗ total silence: allow Microphone for your terminal app, then run setup again.")
    else:
        print("  Heard nothing clear. Try again closer to the microphone: hasta setup")


def cmd_setup(_: argparse.Namespace) -> int:
    """Each step is saved as soon as it's done: stop any time with Ctrl+C and run it again."""
    print(f"Hasta {__version__} setup. Everything stays on this computer. Ctrl+C stops; what's done is kept.\n")
    cfg = config.load()
    try:
        models.hand_model()
        print("Hand model ✓")
        print("Checking the camera (macOS may ask for permission)…")
        problem = _camera_ok(cfg["camera"])
        print("Camera ✓" if problem is None else f"Camera ✗ {problem}")
        _permissions_help()

        cfg["voice"]["enabled"] = _ask("\nTalk to Hasta by voice?", True)
        config.save(cfg)
        if cfg["voice"]["enabled"]:
            if importlib.util.find_spec("sounddevice") is None:
                print("Voice needs the voice extras: reinstall with hasta[voice] (the installer does this).")
                cfg["voice"]["enabled"] = False
            else:
                good = importlib.util.find_spec("faster_whisper") is not None and _ask(
                    "Better hearing with Whisper? Handles accents and noisy rooms (~140 MB; no: ~40 MB)", True
                )
                cfg["voice"]["hearing"] = "good" if good else "light"
                natural = importlib.util.find_spec("piper_tts") is not None and _ask(
                    "A natural-sounding voice for Hasta? (~63 MB; no: the computer's own voice)", True
                )
                cfg["voice"]["speech"] = "natural" if natural else "system"
                config.save(cfg)
                if good:
                    models.whisper()
                    print("Hearing ✓")
                if natural:
                    models.piper_voice()
                    print("Voice ✓")
                cfg["voice"]["wake_word"] = _ask(
                    f'Listen all the time for "{cfg["voice"]["wake_phrase"]}"? (otherwise hold an open hand still, or press v)',
                    False,
                )
                if cfg["voice"]["wake_word"] or not good:
                    models.speech_model()
                config.save(cfg)
                if _ask("Try the voice and microphone now?", True):
                    _try_voice(cfg)

        provider = _choose(
            "\nChat with Hasta beyond simple commands, using", ["none", "anthropic", "ollama"],
            cfg["chat"]["provider"] if cfg["chat"]["provider"] != "none" else "none",
        )  # fmt: skip
        cfg["chat"]["provider"] = provider
        config.save(cfg)
        if provider == "anthropic":
            if importlib.util.find_spec("anthropic") is None:
                print("Claude needs the chat extra: reinstall with hasta[chat] (the installer does this).")
            print(
                "Hasta uses Claude through your Anthropic account. Sign in once with\n"
                "  ant auth login        # or set ANTHROPIC_API_KEY"
            )
        elif provider == "ollama":
            print("Hasta will use your local Ollama (https://ollama.com). Pull a model first, e.g.\n  ollama pull qwen2.5:3b")

        if _ask(
            "\nTeach Hasta your own hand's basic shapes now? (point, open, fist, peace: about a minute;"
            " this makes recognition much more reliable)",
            True,
        ):
            from hasta.train import record

            for name in ("point", "open", "fist", "peace"):
                print(f"\n{name}: a window opens; show the {name} shape when the countdown ends.")
                record(name, seconds=3.0, rounds=2, camera=cfg["camera"])
    except KeyboardInterrupt:
        config.save(cfg)
        print("\n\nStopped. What's done is saved; run hasta setup again to finish.")
        return 1
    path = config.save(cfg)
    print(f"\nSaved {path}\nStart Hasta with: hasta      Teach it more gestures with: hasta train NAME")
    return 0


def cmd_doctor(_: argparse.Namespace) -> int:
    cfg = config.load()
    ok = True

    def line(good: bool, text: str) -> None:
        nonlocal ok
        ok &= good
        print(("  ✓ " if good else "  ✗ ") + text)

    print(f"Hasta {__version__} · Python {sys.version.split()[0]} · {sys.platform}")
    line((paths.models_dir() / "hand_landmarker.task").exists(), "hand model (hasta setup downloads it)")
    line(importlib.util.find_spec("mediapipe") is not None, "mediapipe installed")
    line(importlib.util.find_spec("pynput") is not None, "pynput installed (mouse and keyboard)")
    if cfg["voice"]["enabled"]:
        if cfg["voice"]["hearing"] == "good":
            line(any(models.whisper_dir().glob("**/model.bin")), "Whisper downloaded (hearing)")
        if cfg["voice"]["wake_word"] or cfg["voice"]["hearing"] != "good":
            line(models.speech_model(download=False) is not None, "small speech model downloaded")
        if cfg["voice"]["speech"] == "natural":
            line(models.piper_voice(download=False) is not None, "natural voice downloaded")
        else:
            from hasta.voice.speak import system_command

            line(system_command() is not None, "a system voice to speak with")
    if cfg["chat"]["provider"] == "anthropic":
        line(importlib.util.find_spec("anthropic") is not None, "anthropic installed (chat)")
        if shutil.which("ant"):
            print("  · check your sign-in with: ant auth status")
    problems = config.check_bindings(cfg["bindings"])
    line(not problems, "bindings are valid" + ("" if not problems else ": " + "; ".join(problems)))
    if MAC:
        print("  · if gestures don't move anything: allow Accessibility for your terminal")
    return 0 if ok else 1


class _Tee:
    def __init__(self, stream, log) -> None:  # noqa: ANN001
        self._stream, self._log = stream, log

    def write(self, text: str) -> int:
        self._log.write(text)
        self._log.flush()
        return self._stream.write(text)

    def flush(self) -> None:
        self._stream.flush()

    def __getattr__(self, name: str):  # noqa: ANN204
        return getattr(self._stream, name)


def _log_to_file() -> None:
    """Everything Hasta prints also goes to hasta.log, so a problem can be looked at after."""
    import datetime

    path = paths.home() / "hasta.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    log = open(path, "w", encoding="utf-8")  # noqa: SIM115 - open for the whole run
    log.write(f"Hasta {__version__} · {datetime.datetime.now():%Y-%m-%d %H:%M} · {sys.platform} · "
              f"Python {sys.version.split()[0]} · {' '.join(sys.argv)}\n")  # fmt: skip
    sys.stdout = _Tee(sys.stdout, log)
    sys.stderr = _Tee(sys.stderr, log)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="hasta",
        description="Teach your computer your own hand gestures, and talk to it.",
    )
    p.add_argument("--version", action="version", version=f"hasta {__version__}")
    sub = p.add_subparsers(dest="command")

    run = sub.add_parser("run", help="watch your hands (the default)")
    for parser in (p, run):
        parser.add_argument("--dry-run", action="store_true", help="show gestures, don't press anything")
        parser.add_argument("--no-window", action="store_true", help="run without the camera window")
        parser.add_argument("--camera", type=int, help="which camera (0, 1, …)")

    t = sub.add_parser("train", help="teach Hasta a gesture")
    t.add_argument("name", nargs="?", help="a name like thumbs-up")
    t.add_argument("--seconds", type=float, default=4.0, help="seconds per round (default 4)")
    t.add_argument("--rounds", type=int, default=3, help="rounds, 1-3 (default 3)")
    t.add_argument("--add", action="store_true", help="add to the samples instead of replacing them")
    t.add_argument("--background", action="store_true",
                   help="record ordinary hand movement, so it's never mistaken for a gesture")  # fmt: skip

    sub.add_parser("gestures", help="list the gestures Hasta knows")
    f = sub.add_parser("forget", help="delete a trained gesture")
    f.add_argument("name")
    b = sub.add_parser("bind", help="give a gesture a job", description=ACTIONS_HELP,
                       formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    b.add_argument("trigger", help="NAME, NAME:hold or NAME:swipe-left|right|up|down")
    b.add_argument("action", nargs="+", help="what it does, e.g. key:mod+c")
    u = sub.add_parser("unbind", help="remove a gesture's job")
    u.add_argument("trigger")
    sub.add_parser("bindings", help="list what each gesture does")
    sub.add_parser("setup", help="download models, check the camera, set up voice and chat")
    sub.add_parser("doctor", help="check that everything is in place")
    s = sub.add_parser("say", help="hear Hasta's voice")
    s.add_argument("text", nargs="*")
    sub.add_parser("config", help="show where the settings file is")

    args = p.parse_args(argv)
    if args.command in (None, "run", "train", "setup"):
        _log_to_file()
    commands = {
        None: cmd_run, "run": cmd_run, "train": cmd_train, "gestures": cmd_gestures,
        "forget": cmd_forget, "bind": cmd_bind, "unbind": cmd_unbind, "bindings": cmd_bindings,
        "setup": cmd_setup, "doctor": cmd_doctor, "say": cmd_say, "config": cmd_config,
    }  # fmt: skip
    return commands[args.command](args)
