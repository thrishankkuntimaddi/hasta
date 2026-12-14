#!/bin/sh
# Installs Hasta on macOS or Linux: curl -LsSf https://raw.githubusercontent.com/thrishankkuntimaddi/hasta/main/install.sh | sh
set -eu

REPO="${HASTA_REPO:-https://github.com/thrishankkuntimaddi/hasta}"

say() { printf '\033[1;33m%s\033[0m\n' "$*"; }

if ! command -v uv >/dev/null 2>&1; then
  say "Getting uv (a small Python installer)…"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # uv installs to ~/.local/bin; use it right away.
  PATH="$HOME/.local/bin:$PATH"
  export PATH
fi

if [ "$(uname)" = "Linux" ]; then
  missing=""
  command -v espeak-ng >/dev/null 2>&1 || command -v espeak >/dev/null 2>&1 || missing="espeak-ng"
  ldconfig -p 2>/dev/null | grep -q libportaudio || missing="$missing libportaudio2"
  if [ -n "$missing" ]; then
    say "For Hasta's voice, also install:  sudo apt install$missing   (or your distro's equivalent)"
  fi
fi

say "Installing Hasta…"
uv tool install --force --python 3.12 "hasta[all] @ git+$REPO"
uv tool update-shell >/dev/null 2>&1 || true

HASTA="$(uv tool dir --bin 2>/dev/null)/hasta"
[ -x "$HASTA" ] || HASTA=hasta

say "Setting up…"
if [ -t 1 ] && [ -r /dev/tty ]; then
  "$HASTA" setup </dev/tty
else
  echo "Run 'hasta setup' to finish."
fi
say "Done. Start Hasta with: hasta   (open a new terminal if the command isn't found)"
