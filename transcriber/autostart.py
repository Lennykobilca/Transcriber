"""Start Transcriber when you log in.

Windows: the normal per-user "Run" list (Settings -> Apps -> Startup shows it, and the user can switch it off there too).
Linux: ~/.config/autostart/transcriber.desktop, which every desktop (GNOME, KDE, Xfce ...) reads at login.

Only the installed program registers itself (Transcriber.exe on Windows; the `transcriber` launcher that install.sh puts in
~/.local/bin on Linux).  It starts with --background, so it begins in the system tray instead of throwing its window up."""
from __future__ import annotations

import os
import sys
from pathlib import Path

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
VALUE = "Transcriber"
IS_WINDOWS = sys.platform == "win32"
LINUX_LAUNCHER = Path.home() / ".local" / "bin" / "transcriber"
LINUX_ENTRY = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "autostart" / "transcriber.desktop"


def available() -> bool:
    """Only the installed program can register itself (a development run would point the system at a script)."""
    if IS_WINDOWS:
        return bool(getattr(sys, "frozen", False))
    return LINUX_LAUNCHER.exists()


def command() -> str:
    return f'"{sys.executable}" --background' if IS_WINDOWS else f'"{LINUX_LAUNCHER}" --background'


def is_enabled(key: str = RUN_KEY) -> bool:
    if not IS_WINDOWS:
        return LINUX_ENTRY.exists()
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
            value, _ = winreg.QueryValueEx(k, VALUE)
        return bool(str(value).strip())
    except OSError:
        return False


def set_enabled(on: bool, key: str = RUN_KEY, cmd: str | None = None) -> bool:
    """Add / remove the startup entry.  Returns True when the state now matches what was asked."""
    if not IS_WINDOWS:
        try:
            if on:
                LINUX_ENTRY.parent.mkdir(parents=True, exist_ok=True)
                LINUX_ENTRY.write_text("[Desktop Entry]\nType=Application\nName=Transcriber\nComment=Record conversations to transcripts\n"
                                       f"Exec={cmd or command()}\nIcon=transcriber\nX-GNOME-Autostart-enabled=true\n", "utf-8")
            else:
                LINUX_ENTRY.unlink(missing_ok=True)
            return True
        except OSError as e:
            print(f"[startup] couldn't change the login startup entry: {e!r}", flush=True)
            return False
    try:
        import winreg
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, key, 0, winreg.KEY_SET_VALUE) as k:
            if on:
                winreg.SetValueEx(k, VALUE, 0, winreg.REG_SZ, cmd or command())
            else:
                try:
                    winreg.DeleteValue(k, VALUE)
                except FileNotFoundError:
                    pass
        return True
    except OSError as e:
        print(f"[startup] couldn't change the Windows startup entry: {e!r}", flush=True)
        return False
