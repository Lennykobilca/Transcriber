"""python -m transcriber   (or the Transcriber.exe built from it)"""
import ctypes
import json
import os
import sys
import threading
import traceback

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from .config import APP_DIR, APP_NAME


def _setup_logging() -> None:
    """The packaged app has no console: keep a log file for support, and make sure print()/warnings can't crash on a missing stream."""
    try:
        APP_DIR.mkdir(parents=True, exist_ok=True)
        log = open(APP_DIR / "transcriber.log", "a", encoding="utf-8", buffering=1)
        if os.path.getsize(APP_DIR / "transcriber.log") > 2_000_000:          # keep it small
            log.close()
            log = open(APP_DIR / "transcriber.log", "w", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log
        if sys.stderr is None:
            sys.stderr = log

        def hook(et, ev, tb):
            log.write("UNHANDLED " + "".join(traceback.format_exception(et, ev, tb)))
        sys.excepthook = hook
    except OSError:
        pass


APP_ID = f"{APP_NAME}.App"
_MUTEX: list = []


def _set_app_id() -> None:
    """Give the process its own Windows AppUserModelID *before any window exists*, so the taskbar shows the window's own
    (state-coloured) icon."""
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        except Exception:                                                          # noqa: BLE001
            pass


def _single_instance() -> bool:
    """False if Transcriber is already running (two copies would fight over the microphone and the hotkeys)."""
    if sys.platform != "win32":                                                    # Linux: an exclusive lock on a file, released when the process ends
        import fcntl
        try:
            APP_DIR.mkdir(parents=True, exist_ok=True)
            f = open(APP_DIR / "transcriber.lock", "w")
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        except OSError:
            return True
        _MUTEX.clear()
        _MUTEX.append(f)                                                          # (keep it open for the life of the process)
        return True
    handle = ctypes.windll.kernel32.CreateMutexW(None, False, f"Local\\{APP_NAME}-single-instance")
    already = ctypes.windll.kernel32.GetLastError() == 183                        # ERROR_ALREADY_EXISTS
    _MUTEX.clear()
    _MUTEX.append(handle)                                                         # (keep it open for the life of the process)
    return not already


def _selftest(out_path: str) -> int:
    """`Transcriber.exe --selftest result.json`: checks that every native piece works in this build / on this machine."""
    res: dict = {}

    def check(name, fn):
        try:
            res[name] = fn()
        except Exception as e:                                                     # noqa: BLE001
            res[name] = f"FAIL: {e!r}"
    from . import __version__
    res["version"] = __version__
    res["frozen"] = bool(getattr(sys, "frozen", False))
    check("onnxruntime", lambda: __import__("onnxruntime").get_available_providers())
    check("onnx_asr", lambda: bool(__import__("onnx_asr")))
    check("sounddevice inputs", lambda: len([d for d in __import__("sounddevice").query_devices() if d["max_input_channels"] > 0]))
    check("scipy", lambda: bool(__import__("scipy.signal").signal.butter(2, 0.3)))
    if sys.platform == "win32":                                                    # (global hotkeys are Windows-only)
        check("keyboard", lambda: bool(__import__("keyboard")))
    check("one-click AI setup (what it would download)", lambda: "takes " + (__import__("transcriber.ollama_local", fromlist=["x"]).nvidia_runner() or "processor / Vulkan")
          + " parts: " + ("ok" if __import__("transcriber.ollama_local", fromlist=["x"]).wanted("lib/ollama/vulkan/a.dll", "") else (_ for _ in ()).throw(RuntimeError("file filter broken"))))
    check("speaker segmentation (10 s of silence: nobody speaks)", lambda: __import__("transcriber.sherpa_diar", fromlist=["x"]).segments(__import__("numpy").zeros(160000, "float32"), threads=2) == [])
    check("computer's sound for video calls (capture library)", lambda: (__import__("pyaudiowpatch").PyAudio and "WASAPI loopback") if sys.platform == "win32" else (__import__("shutil").which("parec") or "parec missing - install pulseaudio-utils (microphone only)"))
    check("speaker clustering (scipy)", lambda: len(set(__import__("transcriber.diarize", fromlist=["x"]).cluster(__import__("numpy").array([[1, 0, 0], [.99, .1, 0], [0, 1, 0], [0, .99, .1]], dtype="float32"), __import__("numpy").ones(4), 2))) == 2)
    check("voice features", lambda: list(__import__("transcriber.voicematch", fromlist=["x"]).fbank(__import__("numpy").zeros(16000, "float32") + 0.01).shape))

    def qt():
        from PySide6.QtWidgets import QApplication
        from .config import Settings
        from .engine import Engine
        from .ui import Bridge, MainWindow
        app = QApplication.instance() or QApplication(sys.argv)
        s = Settings(); b = Bridge()
        eng = Engine(s, lambda k, v: None)
        w = MainWindow(s, eng, b, lambda: None, lambda: None)
        return bool(w.windowTitle())
    check("main window", qt)
    ok = all(not (isinstance(v, str) and v.startswith("FAIL")) for v in res.values())
    res["ok"] = ok
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, default=str)
    return 0 if ok else 1


def _arg_after(flag: str) -> str:
    i = sys.argv.index(flag)
    return sys.argv[i + 1] if len(sys.argv) > i + 1 and not sys.argv[i + 1].startswith("--") else ""


def _download_models(progress_file: str) -> int:
    """`--download-models [file]`: fetch the speech model now (the installers call this so the first start doesn't wait).  Progress goes to
    the console and, when given, to `file` (Transcriber.exe has no console: the Windows installer shows that file's last line)."""
    from .asr import ASR
    from .config import Settings

    shown = [""]

    def say(text: str) -> None:
        if text == shown[0]:                                                       # (the download watcher repeats itself every second)
            return
        shown[0] = text
        print(text, flush=True)
        if progress_file:
            try:
                with open(progress_file, "w", encoding="utf-8") as f:
                    f.write(text)
            except OSError:
                pass
    s = Settings.load()
    try:
        ASR(s.asr_model, s.asr_precision).load(progress=say)
    except Exception as e:                                                        # noqa: BLE001
        say(f"FAILED: {e}")
        return 1
    say("DONE: the speech model is ready")
    return 0


def _recommend_llm(out_file: str) -> int:
    """`--recommend-llm [file]`: the notes model that suits this machine (the installers pull it through Ollama)."""
    from .llm import recommend_llm
    model, why = recommend_llm()
    print(f"{model}\t{why}", flush=True)
    if out_file:
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(f"{model}\n{why}\n")
    return 0


def main() -> int:
    _setup_logging()
    if "--download-models" in sys.argv:
        return _download_models(_arg_after("--download-models"))
    if "--recommend-llm" in sys.argv:
        return _recommend_llm(_arg_after("--recommend-llm"))
    if "--diagnostics" in sys.argv:
        from .diagnostics import main_cli
        i = sys.argv.index("--diagnostics")
        return main_cli(sys.argv[i + 1] if len(sys.argv) > i + 1 else "transcriber-diagnostics.txt")
    if "--selftest" in sys.argv:
        i = sys.argv.index("--selftest")
        return _selftest(sys.argv[i + 1] if len(sys.argv) > i + 1 else "transcriber-selftest.json")
    if not _single_instance():
        return 0

    _set_app_id()
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from .config import Settings
    from .engine import Engine
    from .hotkeys import HotkeyManager
    from .ui import Bridge, MainWindow, _icon

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setWindowIcon(_icon())
    app.setQuitOnLastWindowClosed(False)

    settings = Settings.load()
    bridge = Bridge()
    engine = Engine(settings, lambda k, v: bridge.event.emit(k, v))
    hk = HotkeyManager()

    def apply_hotkeys():
        hk.clear()
        hk.bind(settings.mic_hotkey, lambda down: engine.toggle_mic_muted() if down else None)
        hk.bind(settings.transcribe_hotkey, lambda down: threading.Thread(target=engine.toggle_transcribing, daemon=True).start() if down else None)
        hk.start()

    def load_models():
        def run():
            try:
                engine.load_models()
                engine.start()
                if settings.llm_enabled:
                    engine.llm.warmup()
            except Exception as e:
                bridge.event.emit("error", f"Failed to load models (the first start needs an internet connection to download them): {e}")
        threading.Thread(target=run, daemon=True, name="model-load").start()

    win = MainWindow(settings, engine, bridge, apply_hotkeys, load_models)
    apply_hotkeys()
    load_models()
    if "--background" not in sys.argv:                                                 # (started by Windows at log-in: stay in the tray)
        win.showMaximized() if win.compact else win.show()                            # (a small touch screen: use all of it)
        QTimer.singleShot(2500, win.offer_ai_setup)                                   # (once: "Set up the AI?" when the PC has no Ollama)
    code = app.exec()
    hk.shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
