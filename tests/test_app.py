"""Transcriber's own window and engine (no microphone or models needed; the window is drawn off-screen)."""
import os
import pathlib
import queue
import threading
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture()
def settings_dir(tmp_path, monkeypatch):
    from transcriber import config
    monkeypatch.setattr(config, "APP_DIR", tmp_path)
    monkeypatch.setattr(config, "SETTINGS_FILE", tmp_path / "settings.json")
    return tmp_path


@pytest.fixture()
def window(settings_dir):
    from PySide6.QtWidgets import QApplication
    from transcriber.config import Settings
    from transcriber.engine import Engine
    from transcriber.ui import Bridge, MainWindow
    app = QApplication.instance() or QApplication([])
    s = Settings()
    eng = Engine(s, lambda k, v: None)
    w = MainWindow(s, eng, Bridge(), lambda: None, lambda: None)
    yield w
    w.tray.hide()
    w.deleteLater()
    app.processEvents()


def test_window_has_only_the_transcribe_and_settings_tabs(window):
    assert [window.tabs.tabText(i) for i in range(window.tabs.count())] == ["Transcribe", "Settings"]
    assert window.windowTitle().startswith("Transcriber ")
    assert [a.text() for a in window.tray.contextMenu().actions()] == [
        "Show Transcriber", "Microphone on / off (hard switch)", "Start / stop recording", "About Transcriber (credits and licenses)", "Quit"]


def test_speaker_count_is_auto_detect_or_a_fixed_number_and_is_saved(window, settings_dir):
    import json
    combo = window.transSpeakers
    assert [combo.itemText(i) for i in range(combo.count())] == ["Auto-detect", "1 speaker"] + [f"{k} speakers" for k in range(2, 11)]
    assert combo.currentText() == "Auto-detect"
    combo.setCurrentIndex(combo.findData(3)); window._speakers_picked()
    assert window.s.transcribe_num_speakers == 3
    assert json.loads((settings_dir / "settings.json").read_text())["transcribe_num_speakers"] == 3
    combo.setCurrentIndex(0); window._speakers_picked()
    assert window.s.transcribe_num_speakers == 0


def test_save_settings_keeps_the_speaker_count_from_the_transcribe_tab(window, settings_dir):
    window.transSpeakers.setCurrentIndex(window.transSpeakers.findData(4)); window._speakers_picked()
    window.stTransMax.setValue(90)
    window._apply_settings()
    assert window.s.transcribe_num_speakers == 4 and window.s.transcribe_max_min == 90
    assert "saved" in window.statusLabel.text().lower()


def test_microphone_audio_only_goes_into_a_recording():
    """Not recording: the microphone only drives the level meter.  Recording: every block goes to the transcriber."""
    from transcriber.config import Settings
    from transcriber.engine import Engine
    events = []
    eng = Engine(Settings(), lambda k, v: events.append(k))

    class FakeTranscriber:
        running = False
        fed = 0

        def feed(self, block):
            self.fed += 1
    eng.transcriber = FakeTranscriber()
    eng._running = True
    threading.Thread(target=eng._loop, daemon=True).start()
    block = np.full(512, 0.01, dtype=np.float32)
    for _ in range(10):
        eng._on_block(block)
    time.sleep(0.5)
    assert eng.transcriber.fed == 0 and "level" in events
    eng.transcriber.running = True
    for _ in range(10):
        eng._on_block(block)
    time.sleep(0.5)
    eng._running = False
    assert eng.transcriber.fed == 10


def test_no_dictation_or_voice_control_code_is_included():
    pkg = pathlib.Path(__file__).resolve().parent.parent / "transcriber"
    names = {p.stem for p in pkg.glob("*.py")}
    for vc in ("inject", "commands", "control", "textops", "textedit", "winctl", "winuia", "cad", "sheets", "mathbox", "spacing", "textproc"):
        assert vc not in names
    src = "".join(p.read_text("utf-8") for p in pkg.glob("*.py"))
    assert "import voicedeck" not in src and "from voicedeck" not in src          # a program of its own: nothing comes from VoiceDeck


def test_settings_has_the_one_click_ai_setup(window):
    from transcriber import ollama_local
    assert window.btnLlmSetup.text() == "Set up the AI (one click)..."
    assert window.btnAiRemove.isHidden() == (not ollama_local.is_installed())       # (only shown when Transcriber's own copy is there)
