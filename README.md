# Hasta

**Teach your computer your own hand gestures, and talk to it.**

Hasta (Sanskrit for *hand*) is a small lantern spirit that lives in the corner of your screen. It
watches your hands through the webcam and does what your gestures mean: move the mouse, click,
switch desktops, skip a song, press any shortcut you like. Teach it new gestures in a few
seconds, and talk to it when your hands are busy.

- **Your own gestures.** Show a gesture for a few seconds, give it a name and a job. Training
  happens on your computer in under a second, no GPU or data science needed.
- **Control everything.** Any key combination, typing, clicking, dragging, scrolling, media and
  volume keys, opening apps and websites.
- **Voice.** Hold an open hand (or press `v`) and say "open Spotify", "next slide",
  "volume down". With a chat model (Claude, or a free local model through Ollama) you can
  ask it anything, and it answers out loud.
- **Light and private.** Camera frames and the sound of your voice never leave your computer. The
  only required download is a hand model (~8 MB). Voice adds Whisper for hearing (~140 MB) and a
  natural voice to speak with (~63 MB), or pick the light options in setup: a small recognizer
  (~40 MB, also used for the wake phrase) and your computer's own voices.
- **Mac, Windows and Linux.**

## Install

**macOS and Linux**

```sh
curl -LsSf https://raw.githubusercontent.com/thrishankkuntimaddi/hasta/main/install.sh | sh
```

**Windows** (PowerShell)

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/thrishankkuntimaddi/hasta/main/install.ps1 | iex"
```

The installer gets [uv](https://docs.astral.sh/uv/) (a small Python installer) if you don't have
it, installs Hasta with its own Python, and runs `hasta setup`, which downloads the hand model,
checks your camera and asks about voice and chat.

Already have Python 3.11–3.14? `pipx install "hasta[all] @ git+https://github.com/thrishankkuntimaddi/hasta"`
works too.

### Permissions

- **macOS:** allow your terminal app under System Settings → Privacy & Security → **Camera**,
  **Accessibility** (to move the mouse and press keys) and **Microphone** (for voice).
- **Linux:** gestures control the mouse and keyboard through X11; on Wayland, log in to an
  Xorg session. For voice: `sudo apt install espeak-ng libportaudio2`.
- **Windows:** nothing extra.

## Use it

```sh
hasta                 # start watching your hands (q quits, p pauses, v talks)
hasta --dry-run       # see what it recognizes without pressing anything
```

Out of the box:

| Gesture                       | Does                                  |
| ----------------------------- | ------------------------------------- |
| ☝️ point                      | moves the mouse; pinch to click, pinch and move to drag |
| ✋ open hand, swipe left/right | next / previous desktop               |
| ✌️ peace, swipe left/right     | next / previous slide, photo or page  |
| ✌️ peace, swipe up/down        | scroll                                |
| ✊ hold a fist                 | play / pause                          |
| ✋ hold an open hand still     | talk to Hasta                         |

## Teach it your own gestures

```sh
hasta train thumbs-up                 # three short rounds in front of the camera
hasta bind thumbs-up key:mod+s        # thumbs up saves (mod is Cmd on a Mac, Ctrl elsewhere)
hasta bind thumbs-up:hold app:Spotify # hold it to open Spotify
hasta bind rock:swipe-left media:next # gestures can swipe too
```

Each gesture can do something different when you **show** it (`NAME`), **hold** it still
(`NAME:hold`) or **swipe** it (`NAME:swipe-left`, `-right`, `-up`, `-down`).

Tips for gestures that are recognized every time:

- Vary it while you train: nearer and farther, tilted a little, with both hands.
- Make gestures clearly different from each other. Hasta warns you after training if two look
  alike.
- If ordinary hand movement sets something off, record some with `hasta train --background`:
  Hasta learns what *isn't* a gesture.
- Too eager or not eager enough? Set `"strictness"` in the config (below 1 is pickier).

**Actions** a gesture can do:

```
key:mod+c           a key or a combination
type:hello there    type some text
click | right-click | double-click
scroll:up | scroll:down | scroll:-3
media:playpause | media:next | media:previous
volume:up | volume:down | volume:mute
open:https://...    a website, file or folder
app:Spotify         start an app
say:Hello!          Hasta says something
pointer             while held, your hand moves the mouse; pinch to click
pause               stop or start watching your hands
listen              Hasta listens for a voice command
shell:...           run a command (only with "allow_shell": true in the config)
```

Other commands: `hasta gestures`, `hasta bindings`, `hasta forget NAME`, `hasta unbind TRIGGER`,
`hasta say "hello"`, `hasta doctor`, `hasta config` (where the settings file is).

## Talking to Hasta

Without any account, Hasta understands everyday commands on its own: *open (app or website)*,
*search for …*, *next/previous slide*, *skip this song*, *play*, *pause*, *volume up/down*,
*mute*, *scroll up/down*, *copy*, *paste*, *undo*, *new tab*, *type …*, *what time is it*,
*stop watching*, *resume*, and the names of your gestures.

To chat about anything else, pick a model in `hasta setup`:

- **Claude:** sign in once with `ant auth login` (or set `ANTHROPIC_API_KEY`).
- **Ollama:** free and fully local. Install [Ollama](https://ollama.com), then `ollama pull qwen2.5:3b`.

Turn on the wake phrase in setup to say *"hey lantern, …"* without lifting a hand (change it with
`"wake_phrase"` in the config; plain English words are heard most reliably).

Hasta records until you stop talking, then writes down what you said with Whisper (or the small
Vosk recognizer, if you chose the light option). When that comes close to something it knows (a
built-in command, "open" plus an app installed on your computer, or one of your gestures' names),
it uses the known command; anything else is taken as you said it.

## How it works

MediaPipe finds 21 points on your hand in each camera frame. Hasta turns them into a description
of the hand's *shape* that doesn't change with where your hand is or how near the camera it is
(mirrored, so left and right hands share gestures). Your trained gestures are recognized by
nearest neighbours with a distance limit: anything that isn't close to a gesture you taught is
ignored. A gesture must hold for a few frames before it counts, and the pointer is smoothed with
a One Euro filter, steady when you aim and quick when you move. When no hand is in view, Hasta
only looks at every third frame.

## Develop

```sh
git clone https://github.com/thrishankkuntimaddi/hasta && cd hasta
uv venv --python 3.12 && uv pip install -e ".[all,dev]"
.venv/bin/pytest
```

MIT licensed.
