"""The two things downloaded once: the hand model (~8 MB) and, for voice, a small speech
recognizer (~40 MB). Both stay on this computer."""

from __future__ import annotations

import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from hasta import paths

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
    "float16/1/hand_landmarker.task"
)
SPEECH_MODEL = "vosk-model-small-en-us-0.15"
SPEECH_MODEL_URL = f"https://alphacephei.com/vosk/models/{SPEECH_MODEL}.zip"


def _download(url: str, dest: Path, what: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[hasta] downloading {what} (once)…", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    def progress(blocks: int, size: int, total: int) -> None:
        if total > 0 and sys.stdout.isatty():
            done = min(blocks * size, total)
            print(f"\r  {done / 1e6:5.1f} / {total / 1e6:.1f} MB", end="", flush=True)

    urllib.request.urlretrieve(url, tmp, progress)  # noqa: S310 - fixed https URLs
    if sys.stdout.isatty():
        print()
    tmp.replace(dest)


def hand_model() -> Path:
    path = paths.models_dir() / "hand_landmarker.task"
    if not path.exists():
        _download(HAND_MODEL_URL, path, "the hand model, ~8 MB")
    return path


def speech_model(download: bool = True) -> Path | None:
    folder = paths.models_dir() / SPEECH_MODEL
    if folder.exists():
        return folder
    if not download:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "model.zip"
        _download(SPEECH_MODEL_URL, archive, "speech recognition, ~40 MB")
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
        shutil.move(str(Path(tmp) / SPEECH_MODEL), folder)
    return folder


PIPER_VOICE = "en_US-lessac-medium"
PIPER_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/"
WHISPER_MODEL = "base.en"


def piper_voice(download: bool = True) -> Path | None:
    """The natural voice (~63 MB). None if it isn't downloaded and `download` is off."""
    folder = paths.models_dir() / "piper"
    model = folder / f"{PIPER_VOICE}.onnx"
    if model.exists() and model.with_suffix(".onnx.json").exists():
        return model
    if not download:
        return None
    _download(PIPER_URL + model.name + ".json", model.with_suffix(".onnx.json"), "the voice's settings")
    _download(PIPER_URL + model.name, model, "Hasta's natural voice, ~63 MB")
    return model


def whisper_dir() -> Path:
    return paths.models_dir() / "whisper"


def whisper(download: bool = True):  # noqa: ANN201 - faster_whisper.WhisperModel
    """Whisper speech recognition (~140 MB), or None if unavailable."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return None
    root = whisper_dir()
    if not download and not any(root.glob("**/model.bin")):
        return None
    if download and not any(root.glob("**/model.bin")):
        print("[hasta] downloading better hearing (Whisper, ~140 MB, once)…", flush=True)
    return WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8", download_root=str(root))
