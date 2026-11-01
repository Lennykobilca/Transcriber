"""Support diagnostics: everything needed to work out why a microphone / speech setup isn't responding, as plain text.

Used by the 'Copy diagnostics' button, by `Transcriber.exe --diagnostics result.txt`, and by the silent-microphone banner.
"""
from __future__ import annotations

import os
import platform
import sys
import time

from .config import APP_DIR


def mic_privacy() -> dict:
    """Windows' microphone privacy switches.  'Deny' for desktop apps means Windows hands Transcriber pure silence."""
    out = {}
    try:
        import winreg
        base = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone"
        for label, root, sub in (("this user (all apps)", winreg.HKEY_CURRENT_USER, base),
                                 ("this user (desktop apps)", winreg.HKEY_CURRENT_USER, base + r"\NonPackaged"),
                                 ("this PC (all users)", winreg.HKEY_LOCAL_MACHINE, base)):
            try:
                with winreg.OpenKey(root, sub) as k:
                    out[label] = str(winreg.QueryValueEx(k, "Value")[0])
            except OSError:
                out[label] = "(not set)"
    except Exception as e:                                                         # noqa: BLE001
        out["error"] = repr(e)
    return out


def privacy_blocks_desktop_apps() -> bool:
    p = mic_privacy()
    return any(str(v).lower() == "deny" for k, v in p.items() if k != "error")


def probe_microphones(seconds: float = 1.0) -> dict:
    """Open every microphone Windows lists for a moment and report what actually arrives."""
    import numpy as np
    from .audio import Mic, list_input_devices
    res = {}
    for name in list_input_devices():
        got = []
        m = Mic(lambda b, got=got: got.append(b.copy()))
        try:
            m.start(name)
            time.sleep(seconds)
            m.stop()
            a = np.concatenate(got) if got else np.zeros(1)
            res[name] = {"opened": m.how, "audio_seconds": round(len(a) / 16000, 2), "rms": round(float(np.sqrt(np.mean(a ** 2))), 5),
                         "peak": round(m.peak, 5), "silent": bool(m.peak < 1e-6)}
        except Exception as e:                                                     # noqa: BLE001
            res[name] = {"error": str(e)}
    return res


def collect(engine=None, probe: bool = True) -> str:
    import json

    from . import __version__
    lines = [f"Transcriber {__version__} diagnostics - {time.strftime('%Y-%m-%d %H:%M:%S')}",
             f"Windows: {platform.platform()} | Python {sys.version.split()[0]} | packaged: {bool(getattr(sys, 'frozen', False))}"]
    try:
        import onnxruntime
        lines.append(f"onnxruntime {onnxruntime.__version__} providers {onnxruntime.get_available_providers()}")
    except Exception as e:                                                         # noqa: BLE001
        lines.append(f"onnxruntime: FAILED {e!r}")
    lines.append("microphone privacy switches: " + json.dumps(mic_privacy()))
    try:
        from .audio import default_input_name, list_input_devices
        lines.append(f"Windows default microphone: {default_input_name()!r}")
        lines.append(f"microphones listed: {list_input_devices()}")
        import sounddevice as sd
        lines.append("host APIs: " + ", ".join(f"{a['name']}(default in {a['default_input_device']})" for a in sd.query_hostapis()))
    except Exception as e:                                                         # noqa: BLE001
        lines.append(f"audio devices: FAILED {e!r}")
    if engine is not None:
        try:
            s = engine.s
            t = engine.transcriber
            lines += [f"engine: models ready={bool(engine.asr and engine.asr.ready)} running={engine._running} mic_muted={engine.mic_muted} "
                      f"recording={bool(t and t.running)}",
                      f"selected microphone setting: {s.mic_device!r}; opened: {engine.mic.how or '(not open)'}; "
                      f"audio blocks received={engine.blocks_seen}; mic frames={engine.mic.frames}; mic peak={engine.mic.peak:.5f}",
                      f"speakers: labels={s.transcribe_label_speakers} method={s.transcribe_speaker_method} count={s.transcribe_num_speakers or 'auto'}"]
        except Exception as e:                                                     # noqa: BLE001
            lines.append(f"engine state: FAILED {e!r}")
    if probe:
        try:
            lines.append("microphone probe (1 s each): " + json.dumps(probe_microphones(), indent=1))
        except Exception as e:                                                     # noqa: BLE001
            lines.append(f"microphone probe: FAILED {e!r}")
    try:
        log = (APP_DIR / "transcriber.log").read_text("utf-8", "replace").splitlines()[-40:]
        lines.append("--- last lines of transcriber.log ---")
        lines += log
    except OSError:
        lines.append("(no log file yet)")
    return "\n".join(lines)


def main_cli(path: str) -> int:
    """Transcriber.exe --diagnostics out.txt"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(collect(None, probe=True))
    return 0
