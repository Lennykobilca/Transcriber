"""Global hotkeys (works while other apps have focus).  Windows only: on Linux the keyboard library needs root and does not work under
Wayland, so there the hotkeys are simply not set up (the buttons and the tray menu do the same things)."""
from __future__ import annotations

import sys
from typing import Callable

AVAILABLE = sys.platform == "win32"
if AVAILABLE:
    import keyboard

_NORMALISE = {"control": "ctrl", "return": "enter", "escape": "esc", "windows": "win"}


def _norm(name: str) -> str:
    n = name.lower().strip()
    return _NORMALISE.get(n, n)


class HotkeyManager:
    """Tracks pressed keys and fires press/release callbacks for a combo such as 'f9' or 'ctrl+alt+space'.

    Single-key hotkeys are suppressed (swallowed) so e.g. F10/F11 don't also trigger the foreground app's menu or
    full-screen.  Multi-key combos pass through to the foreground app.
    """

    def __init__(self):
        self._bindings: list[tuple[frozenset[str], Callable[[bool], None], bool]] = []
        self._down: set[str] = set()
        self._active: set[int] = set()
        self._hook = None

    def clear(self) -> None:
        if AVAILABLE and self._hook is not None:
            keyboard.unhook(self._hook)
            self._hook = None
        self._bindings.clear()
        self._down.clear()
        self._active.clear()

    def bind(self, combo: str, callback: Callable[[bool], None]) -> None:
        keys = frozenset(_norm(k) for k in combo.split("+") if k.strip())
        if keys:
            self._bindings.append((keys, callback, len(keys) == 1))

    def start(self) -> None:
        if not AVAILABLE:
            return
        if self._hook is None:
            self._hook = keyboard.hook(self._on_event, suppress=False)
        # single-key bindings: swallow the key itself
        for keys, _, single in self._bindings:
            if single:
                k = next(iter(keys))
                try:
                    keyboard.hook_key(k, lambda e: None, suppress=True)
                except Exception:
                    pass

    def _on_event(self, e) -> None:
        if e.name is None:
            return
        name = _norm(e.name)
        if e.event_type == "down":
            if name in self._down:
                return                      # auto-repeat
            self._down.add(name)
            for i, (keys, cb, _) in enumerate(self._bindings):
                if i not in self._active and keys <= self._down and name in keys:
                    self._active.add(i)
                    cb(True)
        else:
            self._down.discard(name)
            for i, (keys, cb, _) in enumerate(self._bindings):
                if i in self._active and name in keys:
                    self._active.discard(i)
                    cb(False)

    def shutdown(self) -> None:
        self.clear()
        if not AVAILABLE:
            return
        try:
            keyboard.unhook_all()
        except Exception:
            pass


def capture_combo(timeout: float = 8.0) -> str:
    """Block until the user presses a key combo; returns e.g. 'ctrl+alt+d'."""
    return keyboard.read_hotkey(suppress=False)
