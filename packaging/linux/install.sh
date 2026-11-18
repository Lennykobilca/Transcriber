#!/usr/bin/env bash
# Installs Transcriber for the current user on Linux (Ubuntu / Debian, x86-64 or ARM64 such as the NVIDIA Jetson Orin Nano):
# the system packages it needs, a private Python environment, the program, a menu entry + Desktop icon, the speech model,
# and - if you say yes - Ollama with a notes model that suits this machine.
#
#   ./install.sh              asks before installing Ollama
#   ./install.sh --yes        installs everything without asking
#   ./install.sh --no-ollama  skips Ollama and the notes model
#   ./install.sh --no-models  skips the speech-model download (it then downloads on the first start)
set -euo pipefail

YES=0; NO_OLLAMA=0; NO_MODELS=0
for arg in "$@"; do
    case "$arg" in
        --yes|-y) YES=1 ;;
        --no-ollama) NO_OLLAMA=1 ;;
        --no-models) NO_MODELS=1 ;;
        *) echo "Unknown option: $arg"; exit 2 ;;
    esac
done

HERE="$(cd "$(dirname "$0")" && pwd)"
PREFIX="${XDG_DATA_HOME:-$HOME/.local/share}/transcriber-app"
BIN="$HOME/.local/bin"
LAUNCHER="$BIN/transcriber"
green() { printf '\033[32m%s\033[0m\n' "$*"; }
yellow() { printf '\033[33m%s\033[0m\n' "$*"; }
ask() {
    [ "$YES" = 1 ] && return 0
    local a; read -r -p "$1 (Y/n) " a || true
    [[ ! "$a" =~ ^[nN] ]]
}
if [ "$(id -u)" = 0 ]; then SUDO=""; else SUDO="sudo"; fi

if [ ! -d "$HERE/app/transcriber" ]; then echo "The app folder is missing next to install.sh - extract the whole archive first."; exit 1; fi

# ---- 1. system packages ---------------------------------------------------------------------------------------------
echo "Installing the system packages Transcriber needs (this asks for your password)..."
if command -v apt-get >/dev/null 2>&1; then
    export DEBIAN_FRONTEND=noninteractive
    $SUDO apt-get update -q
    # Python, the microphone library, and what Qt (the window) needs on X11 / Wayland desktops
    PKGS="python3 python3-venv python3-pip libportaudio2 pulseaudio-utils curl ca-certificates zstd
          libxcb-cursor0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 libxcb-render-util0
          libxcb-shape0 libxcb-xinerama0 libxcb-xkb1 libegl1 libgl1 libfontconfig1 libdbus-1-3 libxkbcommon0 libwayland-client0 libwayland-cursor0"
    $SUDO apt-get install -y -q $PKGS
    # (Ubuntu 24.04 renamed GLib's package; install whichever this release has)
    $SUDO apt-get install -y -q libglib2.0-0t64 2>/dev/null || $SUDO apt-get install -y -q libglib2.0-0
else
    yellow "This isn't a Debian / Ubuntu system (no apt-get). Install these yourself, then run this again with the same options:"
    yellow "  Python 3.10+ with venv, PortAudio, curl, and the Qt 6 xcb / Wayland libraries."
    command -v python3 >/dev/null 2>&1 || exit 1
fi
PYV="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || { echo "Transcriber needs Python 3.10 or newer (this system has $PYV)."; exit 1; }

# ---- 2. the program -------------------------------------------------------------------------------------------------
pkill -f "python.* -m transcriber" 2>/dev/null || true
echo "Installing Transcriber to $PREFIX ..."
mkdir -p "$PREFIX"
rm -rf "$PREFIX/app"
cp -r "$HERE/app" "$PREFIX/app"
if [ ! -x "$PREFIX/venv/bin/python" ]; then python3 -m venv "$PREFIX/venv"; fi
echo "Installing the Python libraries (a few minutes the first time)..."
"$PREFIX/venv/bin/python" -m pip install -q --upgrade pip
"$PREFIX/venv/bin/python" -m pip install -q -r "$HERE/requirements-linux.txt"

mkdir -p "$BIN"
cat > "$LAUNCHER" <<EOF
#!/bin/sh
# Starts Transcriber (installed by install.sh). Options: --background (start in the tray), --diagnostics FILE, --selftest FILE
export PYTHONPATH="$PREFIX/app"
exec "$PREFIX/venv/bin/python" -m transcriber "\$@"
EOF
chmod +x "$LAUNCHER"
cp "$HERE/uninstall.sh" "$PREFIX/uninstall.sh"; chmod +x "$PREFIX/uninstall.sh"

ICONS="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/256x256/apps"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$ICONS" "$APPS"
cp "$HERE/app/assets/transcriber.png" "$ICONS/transcriber.png"
DESKTOP_ENTRY="[Desktop Entry]
Type=Application
Name=Transcriber
Comment=Record conversations to transcripts with speaker labels and notes
Exec=$LAUNCHER
Icon=transcriber
Terminal=false
Categories=AudioVideo;Audio;Office;
StartupWMClass=Transcriber"
printf '%s\n' "$DESKTOP_ENTRY" > "$APPS/transcriber.desktop"
DESK="$(command -v xdg-user-dir >/dev/null 2>&1 && xdg-user-dir DESKTOP || echo "$HOME/Desktop")"
if [ -d "$DESK" ]; then
    printf '%s\n' "$DESKTOP_ENTRY" > "$DESK/transcriber.desktop"
    chmod +x "$DESK/transcriber.desktop"
    command -v gio >/dev/null 2>&1 && gio set "$DESK/transcriber.desktop" metadata::trusted true 2>/dev/null || true   # (GNOME: allow launching)
fi
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS" 2>/dev/null || true
green "Program installed: Transcriber is in your applications menu (and on the Desktop). From a terminal: transcriber"
case ":$PATH:" in *":$BIN:"*) ;; *) yellow "($BIN isn't on your PATH yet - log out and in again, or start it from the menu.)" ;; esac

# ---- 3. the speech model (about 650 MB, once) -------------------------------------------------------------------------
if [ "$NO_MODELS" = 0 ]; then
    echo
    echo "Downloading the speech model (about 650 MB, one time)..."
    if "$LAUNCHER" --download-models; then green "Speech model ready."
    else yellow "The speech model couldn't be downloaded now. Transcriber will try again when it starts."; fi
fi

# ---- 4. Ollama + a notes model (optional) -----------------------------------------------------------------------------
if [ "$NO_OLLAMA" = 0 ]; then
    echo
    echo "Meeting notes (bullet points and a summary) are written by a local AI model that runs through Ollama."
    echo "Everything else works without it."
    if command -v ollama >/dev/null 2>&1; then Q="Ollama is installed. Download the notes model for it now (1-3 GB, depending on this machine)?"
    else Q="Install Ollama (from ollama.com) and a notes model (1-3 GB, depending on this machine)?"; fi
    if ask "$Q"; then
        set +e
        ok=1
        if ! command -v ollama >/dev/null 2>&1; then
            echo "Installing Ollama (its official installer; on a Jetson it also sets up the GPU version)..."
            curl -fsSL https://ollama.com/install.sh | sh || ok=0
        fi
        if [ "$ok" = 1 ] && ! curl -fs http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then       # (no systemd, e.g. in a container: start it ourselves)
            (nohup ollama serve >/dev/null 2>&1 &)
            for _ in $(seq 1 40); do curl -fs http://127.0.0.1:11434/api/tags >/dev/null 2>&1 && break; sleep 0.5; done
        fi
        if [ "$ok" = 1 ]; then
            REC="$("$LAUNCHER" --recommend-llm | tail -n 1)"
            MODEL="${REC%%$'\t'*}"
            echo "Notes model for this machine: $MODEL (${REC#*$'\t'})"
            ollama pull "$MODEL" || ok=0
        fi
        if [ "$ok" = 1 ]; then green "Notes are ready."
        else yellow "Notes couldn't be set up now. Transcriber is installed anyway; set them up later in Settings -> Notes LLM."; fi
        set -e
    fi
fi

echo
green "Transcriber is installed. Start it from your applications menu, or type: transcriber"
