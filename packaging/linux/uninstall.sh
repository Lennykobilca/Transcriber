#!/usr/bin/env bash
# Removes Transcriber (the program, its Python environment, menu entry and icons). Your recordings, settings and the downloaded
# speech model are kept (~/.local/share/Transcriber). Ollama is a separate program: see https://github.com/ollama/ollama to remove it.
set -u
DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
pkill -f "python.* -m transcriber" 2>/dev/null || true
rm -f "$HOME/.local/bin/transcriber" "$DATA/applications/transcriber.desktop" "$DATA/icons/hicolor/256x256/apps/transcriber.png"
rm -f "${XDG_CONFIG_HOME:-$HOME/.config}/autostart/transcriber.desktop"
DESK="$(command -v xdg-user-dir >/dev/null 2>&1 && xdg-user-dir DESKTOP || echo "$HOME/Desktop")"
rm -f "$DESK/transcriber.desktop"
rm -rf "$DATA/transcriber-app"
echo "Transcriber has been removed. Your recordings and settings were kept ($DATA/Transcriber)."
echo "Ollama, if you installed it, is a separate program and was left in place."
