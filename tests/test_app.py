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


def test_settings_has_the_one_click_ai_setup(window):
    from transcriber import ollama_local
    assert window.btnLlmSetup.text() == "Set up the AI (one click)..."
    assert window.btnAiRemove.isHidden() == (not ollama_local.is_installed())       # (only shown when Transcriber's own copy is there)


def test_transcribe_button_is_purple_while_recording_and_blue_again_after(window):
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    window.resize(900, 680); window.show(); window.tabs.setCurrentIndex(0)

    def colour():
        app.processEvents()
        b = window.btnTrans
        return b.grab().toImage().pixelColor(8, b.height() // 2).name()
    blue = colour()
    window._transcribe_event("transcribe_state", {"running": True, "folder": ""})
    assert window.btnTrans.text().endswith("Stop transcribing") and colour() == "#7c3aed"
    window._transcribe_event("transcribe_state", {"running": False, "folder": ""})
    assert window.btnTrans.text().endswith("Start transcribing") and colour() == blue == "#4a63d6"
    window._transcribe_event("transcribe_state", {"running": True, "folder": "", "file": True})   # an audio file: not a recording
    assert colour() == blue
    window._transcribe_event("transcribe_state", {"running": False, "folder": ""})


def test_microphone_channel_setting_is_kept_per_microphone(window, monkeypatch):
    from transcriber import ui
    from transcriber.config import Settings
    monkeypatch.setattr(ui, "channel_count", lambda name: 2)
    monkeypatch.setattr(window.engine, "start_mic", lambda: None)
    window.s.mic_device = "reSpeaker XVF3800 4-Mic Array: USB Audio (hw:0,0)"
    window._fill_mic_channels()
    cb = window.stMicChan
    assert [cb.itemData(i) for i in range(cb.count())] == [-1, 0, 1] and "channel 2" in cb.itemText(0) and cb.isEnabled()
    cb.setCurrentIndex(cb.findData(0)); window._apply_settings()
    assert Settings.load().mic_channel == {window.s.mic_device: 0}
    cb.setCurrentIndex(cb.findData(-1)); window._apply_settings()
    assert Settings.load().mic_channel == {}
    monkeypatch.setattr(ui, "channel_count", lambda name: 1)
    window._fill_mic_channels()
    assert cb.count() == 1 and not cb.isEnabled()                                   # a plain one-channel microphone: nothing to choose


def test_scrolling_settings_does_not_change_a_drop_down_it_passes_over(window):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    window.resize(900, 400); window.show(); window.tabs.setCurrentIndex(1); app.processEvents()
    cb = window.stTransMethod
    before = cb.currentIndex()

    def wheel(w):
        ev = QWheelEvent(QPointF(5, 5), QPointF(w.mapToGlobal(QPoint(5, 5))), QPoint(0, 0), QPoint(0, -120), Qt.NoButton, Qt.NoModifier,
                         Qt.NoScrollPhase, False)
        QApplication.sendEvent(w, ev); app.processEvents()
    wheel(cb)
    assert cb.currentIndex() == before                                              # passing over it: unchanged
    cb.setFocus(); app.processEvents()
    if cb.hasFocus():                                                               # (offscreen windows can't always take focus)
        wheel(cb)
        assert cb.currentIndex() != before                                          # tapped first: the wheel changes it
        cb.setCurrentIndex(before)


def _compact_window(settings_dir):
    from PySide6.QtWidgets import QApplication
    from transcriber.config import Settings
    from transcriber.engine import Engine
    from transcriber.ui import Bridge, MainWindow
    app = QApplication.instance() or QApplication([])
    s = Settings(); s.layout = "compact"
    return app, s, MainWindow(s, Engine(s, lambda k, v: None), Bridge(), lambda: None, lambda: None)


def test_compact_layout_fits_a_1280_by_400_touch_screen_both_ways_up(settings_dir):
    """A 7.9-inch 1280 x 400 strip (minus the desktop's top bar): every button is on screen without scrolling, sideways and upright."""
    from PySide6.QtWidgets import QPushButton
    app, s, w = _compact_window(settings_dir)
    try:
        assert w.compact
        page = w.tabs.widget(0)
        for size, header_on_tab_row in (((1280, 372), True), ((400, 1252), False), ((1280, 372), True)):
            w.resize(*size); w.show()
            for _ in range(5):
                app.processEvents()
            assert not page.verticalScrollBar().isVisible(), size                       # nothing pushed off the bottom
            assert (w.tabs.cornerWidget() is not None) == header_on_tab_row, size
            for b in (w.btnTrans, w.btnLabel, w.btnNotes, w.btnTransFile, w.btnTransOpen, w.btnMic):
                assert b.isVisible() and b.height() >= 40, (size, b.text())             # finger-sized
        assert w.btnTransFile.text() == "Audio file..." and "existing WAV" in w.btnTransFile.toolTip()
    finally:
        w.tray.hide(); w.deleteLater(); app.processEvents()


def test_compact_window_asks_to_fill_the_screen_again_once_it_is_showing(settings_dir, monkeypatch):
    """GNOME on a Jetson ignores "maximized" asked for before the window is on screen: show_window asks again once it is showing."""
    import time
    from transcriber.ui import MainWindow
    asked = []
    monkeypatch.setattr(MainWindow, "showMaximized", lambda self: asked.append(time.monotonic()))
    app, s, w = _compact_window(settings_dir)
    try:
        start = time.monotonic()
        w.show_window()
        assert w.isVisible() and not asked                                          # shown first ...
        while time.monotonic() - start < 1.5:
            app.processEvents(); time.sleep(0.02)
        assert len(asked) == 2 and asked[0] - start >= 0.15                         # ... then asked to fill the screen (twice: it isn't, here)
    finally:
        w.tray.hide(); w.deleteLater(); app.processEvents()


def test_compact_status_line_with_the_timer_sits_right_above_the_transcript(settings_dir):
    app, s, w = _compact_window(settings_dir)

    class Recording:
        running, elapsed = True, 83.0
        def progress_text(self): return "2 piece(s) transcribed - 51 words so far"
    try:
        w.resize(1280, 372); w.show()
        for _ in range(5):
            app.processEvents()
        st, tabs = w.transStatus, w.transTabs
        assert st.parentWidget() is tabs.parentWidget() and st.isVisible()           # in the output column, not the button panel
        assert st.mapTo(w, st.rect().bottomLeft()).y() <= tabs.mapTo(w, tabs.rect().topLeft()).y()
        w.engine.transcriber = Recording(); w._tick_transcribe()
        assert st.text().startswith("⏺ Recording 0:01:23")
        w.engine.transcriber = None
        w._transcribe_event("transcribe_progress", "Writing notes: part 1 of 1...")
        assert st.text() == "Writing notes: part 1 of 1..."
    finally:
        w.tray.hide(); w.deleteLater(); app.processEvents()


def test_layout_choice_is_saved(settings_dir):
    from transcriber.config import Settings
    app, s, w = _compact_window(settings_dir)
    try:
        w.stLayout.setCurrentIndex(w.stLayout.findData("normal"))
        w._apply_settings()
        assert Settings.load().layout == "normal" and "next starts" in w.statusLabel.text()
    finally:
        w.tray.hide(); w.deleteLater(); app.processEvents()


def test_save_recordings_to_and_what_to_keep_are_saved(window, tmp_path, monkeypatch):
    from transcriber import ui
    from transcriber.config import Settings
    from transcriber.transcribe import TRANSCRIPTS_DIR
    assert "(default)" in window.stSaveTo.text() and str(TRANSCRIPTS_DIR) in window.stSaveTo.text()
    monkeypatch.setattr(ui.QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(tmp_path)))
    window._choose_save_to(); window._apply_settings()
    assert Settings.load().recordings_dir == str(tmp_path) and window.stSaveTo.text() == str(tmp_path)
    window._show_save_to(""); window._apply_settings()
    assert Settings.load().recordings_dir == ""
    cb = window.stTransKeep
    assert [cb.itemData(i) for i in range(cb.count())] == ["all", "text", "notes"] and cb.currentData() == "all"
    from PySide6.QtWidgets import QApplication
    window.resize(1280, 372); window.show(); window.tabs.setCurrentIndex(1); QApplication.processEvents()
    for c in (cb, window.stMicChan):                                                                # the choices aren't cut off
        assert c.width() >= max(c.fontMetrics().horizontalAdvance(c.itemText(i)) for i in range(c.count())), c.currentText()
    for keep, audio, transcript in (("notes", False, False), ("text", False, True), ("all", True, True)):
        cb.setCurrentIndex(cb.findData(keep)); window._apply_settings()
        s = Settings.load()
        assert (s.transcribe_keep_audio, s.transcribe_keep_transcript) == (audio, transcript)


def test_level_bar_shows_a_noisy_room_as_silence_but_still_shows_speech(window):
    """The green bar follows the room's background level: a steady noise is learnt and shows as an empty bar; speech still shows."""
    import math
    import numpy as np
    from transcriber.ui import Meter
    m = Meter()
    rng = np.random.default_rng(0)
    t = 0.0

    def feed(db, seconds, jitter=3.0):
        nonlocal t
        top = 0.0
        for _ in range(int(seconds * 15)):                                         # (the bar gets ~15 levels a second)
            t += 1 / 15
            m.set_rms(10 ** ((db + rng.uniform(-jitter, jitter)) / 20), now=t)
            top = max(top, m.value)
        return top
    feed(-38, 3)                                                                     # a loud room: fans, air conditioning ...
    assert feed(-38, 30) == 0.0                                                      # ... learnt: the bar stays still
    assert abs(m.floor_db + 38) < 4
    assert feed(-12, 1.5, jitter=6) > 0.35                                           # someone speaks: clearly shown
    assert m.floor_db < -30                                                          # (and a sentence doesn't count as background)
    m.set_rms(0.0, now=t + 0.1)                                                      # microphone switched off: empty ...
    assert m.value == 0.0 and m.floor_db < -30                                       # ... but the room is remembered
    q = Meter()
    for i in range(60):
        q.set_rms(10 ** (-75 / 20), now=i / 15)                                      # a very quiet room ...
    q.set_rms(10 ** (-35 / 20), now=4.1)
    assert q.floor_db < Meter.FLOOR_MIN_DB + 1 and q.value > 0.3                     # ... quiet speech still shows, as before
    q.set_rms(10 ** (-80 / 20), now=4.2)
    assert q.value == 0.0 and not math.isnan(q.floor_db)


def test_folder_chooser_lists_are_readable_in_the_dark_theme(window):
    """Linux uses Qt's own file chooser, which takes the window's dark style: its folder list must be dark with light text (it was white
    with pale text)."""
    from PySide6.QtWidgets import QApplication, QFileDialog, QTreeView, QListView
    app = QApplication.instance()
    dlg = QFileDialog(window, "Save recordings to"); dlg.setOption(QFileDialog.DontUseNativeDialog); dlg.setFileMode(QFileDialog.Directory)
    dlg.resize(800, 400); dlg.show()
    for _ in range(5):
        app.processEvents()
    try:
        views = [v for v in dlg.findChildren(QTreeView) + dlg.findChildren(QListView) if v.isVisible()]
        assert views
        for v in views:
            img = v.viewport().grab().toImage()
            bg = img.pixelColor(img.width() - 3, img.height() - 3)
            assert bg.lightness() < 80, (type(v).__name__, bg.name())                     # dark background (the text is light)
    finally:
        dlg.close(); app.processEvents()


def test_on_a_jetson_labels_and_notes_wait_until_the_next_recording_ends(settings_dir):
    from transcriber.config import Settings
    from transcriber.engine import Engine
    said = []
    eng = Engine(Settings(), lambda k, v: said.append((k, v)))
    recording = [True]
    eng.recording_now = lambda: recording[0]
    eng.defer_while_recording = True
    ran = threading.Event()
    states = []

    def job():
        states.append(eng._thermal_state()[0])
        ran.set()
        return True
    t = threading.Thread(target=lambda: eng._heavy_job(job), daemon=True)
    t.start()
    time.sleep(0.3)
    assert not ran.is_set() and any("when this recording ends" in str(v) for _, v in said)
    recording[0] = False
    t.join(5)
    assert ran.is_set() and states == ["labels/notes"]
    eng.defer_while_recording = False                               # elsewhere (a desktop PC) they run straight away
    recording[0] = True
    ran.clear()
    eng._heavy_job(job)
    assert ran.is_set() and states[-1] == "recording + labels/notes"


def test_transcribing_the_two_sides_separately_is_a_setting_that_needs_the_computers_sound(window):
    assert window.stTransSep.isChecked() and window.stTransSep.isEnabled()
    window.stTransPc.setChecked(False)
    assert not window.stTransSep.isEnabled()
    window.stTransPc.setChecked(True); window.stTransSep.setChecked(False)
    window._apply_settings()
    assert window.s.transcribe_separate is False and window.s.transcribe_pc_audio is True
