"""PySide6 user interface: the Transcribe tab and the Settings tab."""
from __future__ import annotations

import html
import math
import os
import sys
import threading

import numpy as np

from PySide6.QtCore import QObject, QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QCursor, QDesktopServices, QFont, QFontMetrics, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QBoxLayout, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                               QLayout, QLineEdit, QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy,
                               QSpinBox, QSystemTrayIcon, QTabWidget, QTextBrowser, QVBoxLayout, QWidget)

from . import __version__, hotkeys
from . import notes as notes_prompts
from .asr import MODELS
from .audio import channel_count, default_input_name, device_signature, known_channel, list_input_devices
from .config import APP_NAME, Settings
from .engine import Engine

IS_WINDOWS = sys.platform == "win32"


def _open_path(target: str) -> None:
    """Open a folder, a file or a web address with whatever the system uses for it (Explorer / the file manager, the PDF viewer, the browser)."""
    if "://" in target or target.startswith("ms-settings:"):
        QDesktopServices.openUrl(QUrl(target))
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(target))


def _start_hint(s) -> str:
    """How to start a recording (the hotkey only exists on Windows)."""
    return ("Not recording. Start it with the button, " + s.transcribe_hotkey.upper() + " or the tray menu." if IS_WINDOWS
            else "Not recording. Start it with the button or the tray menu.")

STYLE = """
* { font-family: 'Segoe UI'; font-size: 10pt; }
QMainWindow, QWidget#root, QTabWidget::pane { background: #14161b; color: #e6e8ee; }
QWidget { color: #e6e8ee; }
QScrollArea, QScrollArea > QWidget > QWidget { background: #14161b; }
QScrollArea { border: none; }
QScrollBar:vertical { background: #14161b; width: 12px; margin: 0; }
QScrollBar:horizontal { background: #14161b; height: 12px; margin: 0; }
QScrollBar::handle { background: #3a3f4d; border-radius: 5px; min-height: 30px; min-width: 30px; }
QScrollBar::handle:hover { background: #4a5163; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QTabWidget::pane { border: 1px solid #262a33; border-radius: 8px; top: -1px; }
QTabBar::tab { background: transparent; padding: 8px 12px; color: #8d93a3; border: none; }
QTabBar::tab:selected { color: #fff; border-bottom: 2px solid #6c8cff; }
QGroupBox { border: 1px solid #262a33; border-radius: 8px; margin-top: 12px; padding: 12px 10px 8px 10px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #8d93a3; }
QListWidget::item { padding: 8px 6px; border-radius: 4px; }
QListWidget::item:selected { background: #3a4f9a; color: white; }
QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextBrowser, QTableWidget, QListWidget {
    background: #1b1e26; border: 1px solid #2c313c; border-radius: 6px; padding: 5px; color: #e6e8ee;
    selection-background-color: #3a4f9a; }
QComboBox QAbstractItemView { background: #1b1e26; selection-background-color: #3a4f9a; }
QAbstractItemView { background: #1b1e26; color: #e6e8ee; alternate-background-color: #20232c;
    selection-background-color: #3a4f9a; selection-color: white; }
QAbstractItemView:disabled { color: #5b6070; }
QPushButton { background: #232733; border: 1px solid #323847; border-radius: 6px; padding: 6px 14px; }
QPushButton:hover { background: #2b3040; }
QPushButton:checked { background: #4a63d6; border-color: #6c8cff; color: white; }
QPushButton#primary { background: #4a63d6; border-color: #6c8cff; color: white; }
QPushButton#primary[recording="true"] { background: #7c3aed; border-color: #a78bfa; color: white; }
QPushButton#danger { color: #ff7b7b; }
QHeaderView::section { background: #1b1e26; color: #8d93a3; border: none; padding: 6px; }
QTableWidget { gridline-color: #262a33; }
QMessageBox, QDialog { background: #14161b; }
QMessageBox QLabel { color: #e6e8ee; background: transparent; }
QCheckBox::indicator, QRadioButton::indicator { width: 16px; height: 16px; border: 2px solid #f1f3f8; border-radius: 4px; background: #14161b; }
QRadioButton::indicator { border-radius: 10px; }
QCheckBox::indicator:hover, QRadioButton::indicator:hover { border-color: #ffffff; background: #262a33; }
QCheckBox::indicator:checked { background: #4a63d6; border-color: #4a63d6; image: url(%CHECK%); }
QRadioButton::indicator:checked { background: #4a63d6; border-color: #4a63d6; }
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled { border-color: #5b6070; }
QLabel#hint { color: #8d93a3; }
QLabel#liveStatus { color: #e6e8ee; font-size: 11pt; }
"""


def _check_mark_url() -> str:
    """A white tick (PNG in the temp folder) for checked boxes: once a check box is styled Qt no longer draws its own tick."""
    import tempfile
    from PySide6.QtGui import QImage
    path = os.path.join(tempfile.gettempdir(), "transcriber_check.png")
    try:
        img = QImage(32, 32, QImage.Format_ARGB32); img.fill(0)
        pt = QPainter(img); pt.setRenderHint(QPainter.Antialiasing)
        pen = QPen(QColor('white')); pen.setWidth(5); pen.setCapStyle(Qt.RoundCap); pen.setJoinStyle(Qt.RoundJoin); pt.setPen(pen)
        pt.drawPolyline([QPointF(7, 17), QPointF(13.5, 23.5), QPointF(25, 9)]); pt.end()
        img.save(path)
        return path.replace("\\", "/")
    except Exception:                                  # noqa: BLE001 - a missing tick must never stop the app starting
        return ""


STYLE = STYLE.replace("%CHECK%", _check_mark_url())

# small touch screens (e.g. a 1280 x 400 strip on a Jetson): bigger text and finger-sized controls, wide scroll bars
COMPACT_STYLE = """
* { font-size: 11pt; }
QPushButton { min-height: 40px; padding: 4px 10px; }
QComboBox, QLineEdit, QSpinBox { min-height: 36px; }
QComboBox { combobox-popup: 0; }
QComboBox QAbstractItemView::item { min-height: 40px; }
QSpinBox::up-button, QSpinBox::down-button { width: 34px; }
QTabBar::tab { padding: 10px 22px; }
QScrollBar:vertical { width: 24px; }
QScrollBar:horizontal { height: 24px; }
QScrollBar::handle { border-radius: 8px; min-height: 48px; min-width: 48px; }
QCheckBox { spacing: 12px; min-height: 36px; }
QCheckBox::indicator, QRadioButton::indicator { width: 24px; height: 24px; }
"""

COMPACT = False                        # set by the main window: dialogs follow it


def use_compact(s) -> bool:
    """The compact layout: chosen in Settings, or automatically on a screen too small for the normal window (shorter than 600 or narrower
    than 700 pixels - a 7.9-inch 1280 x 400 touch strip, a small Raspberry Pi / Jetson display)."""
    mode = getattr(s, "layout", "auto")
    if mode in ("compact", "normal"):
        return mode == "compact"
    scr = QApplication.primaryScreen()
    if scr is None:
        return False
    g = scr.availableGeometry()
    return g.height() < 600 or g.width() < 700


def _cap_to_screen(w) -> None:
    """A dialog never bigger than the screen it opens on."""
    scr = QApplication.primaryScreen()
    if scr is not None:
        g = scr.availableGeometry()
        w.resize(min(w.width(), g.width() - 16), min(w.height(), g.height() - 16))


def _style() -> str:
    return STYLE + COMPACT_STYLE if COMPACT else STYLE


def _hms(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def _icon(color: str = "#6c8cff", badge: str = "") -> QIcon:
    """The microphone icon in the given colour (`badge` is reserved for optional overlay shapes; none are used now)."""
    pm = QPixmap(64, 64)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor(color)); p.setPen(Qt.NoPen)
    p.drawEllipse(4, 4, 56, 56)
    p.setBrush(QColor("white"))
    p.drawRoundedRect(25, 14, 14, 26, 7, 7)
    p.setPen(QColor("white")); p.setBrush(Qt.NoBrush)
    p.drawArc(19, 24, 26, 24, 180 * 16, 180 * 16)
    p.drawLine(32, 48, 32, 53)
    p.end()
    return QIcon(pm)


class FlowLayout(QLayout):
    """Lays widgets out left to right and wraps onto further lines when the width runs out (so a row never needs a sideways scrollbar)."""

    def __init__(self, spacing: int = 10):
        super().__init__()
        self._items: list = []
        self._sp = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item): self._items.append(item)
    def count(self): return len(getattr(self, "_items", ()))
    def itemAt(self, i):
        items = getattr(self, "_items", ())
        return items[i] if 0 <= i < len(items) else None
    def takeAt(self, i):
        items = getattr(self, "_items", [])
        return items.pop(i) if 0 <= i < len(items) else None
    def expandingDirections(self): return Qt.Orientation(0)
    def hasHeightForWidth(self): return True
    def heightForWidth(self, w): return self._do(QRect(0, 0, w, 0), True)
    def setGeometry(self, rect): super().setGeometry(rect); self._do(rect, False)

    def sizeHint(self): return self.minimumSize()

    def minimumSize(self):
        size = QSize()
        for it in self._items:
            size = size.expandedTo(it.minimumSize())
        m = self.contentsMargins()
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _do(self, rect, test_only: bool) -> int:
        m = self.contentsMargins()
        x0, y = rect.x() + m.left(), rect.y() + m.top()
        right = rect.right() - m.right()
        x, line_h = x0, 0
        for it in self._items:
            sh = it.sizeHint()
            avail = max(1, right - x0 + 1)
            if sh.width() > avail:                                   # wider than the whole row: shrink it (wrapping its text) rather than overflow
                w = max(it.minimumSize().width(), avail)
                sh = QSize(w, it.heightForWidth(w) if it.hasHeightForWidth() else sh.height())
            if x > x0 and x + sh.width() > right:
                x, y, line_h = x0, y + line_h + self._sp, 0
            if not test_only:
                it.setGeometry(QRect(QPoint(x, y), sh))
            x += sh.width() + self._sp
            line_h = max(line_h, sh.height())
        return y + line_h - rect.y() + m.bottom()


def _wrap_text(text: str, fm, width: int) -> str:
    """`text` with line breaks added so that no line is wider than `width` pixels (words are never split)."""
    out = []
    for para in text.split("\n"):
        cur = ""
        for word in para.split(" "):
            t = (cur + " " + word) if cur else word
            if cur and fm.horizontalAdvance(t) > width:
                out.append(cur); cur = word
            else:
                cur = t
        out.append(cur)
    return "\n".join(out)


class _WrapMixin:
    """For check boxes and buttons: the text wraps onto more lines when the control is narrower than the text, so a row of controls never
    forces a page wider than the window (and nothing ever needs a sideways scrollbar)."""
    EXTRA = 28                                                       # indicator / padding around the text

    def _wrap_init(self, text: str) -> None:
        self._full, self._shown = text, None
        sp = self.sizePolicy()
        sp.setHorizontalPolicy(QSizePolicy.Preferred)                 # (the default, Minimum, would never let it get narrower than its text)
        sp.setHeightForWidth(True)
        self.setSizePolicy(sp)

    def _wrap_apply(self, width: int | None) -> None:
        shown = _wrap_text(self._full, self.fontMetrics(), max(40, width - self.EXTRA)) if width and width > 60 else self._full
        if shown != self._shown:
            self._shown = shown
            self._base_set_text(shown)
            self.updateGeometry()

    def text(self) -> str:
        return self._full

    def setText(self, t: str) -> None:
        self._full = t
        self._wrap_apply(self.width())

    def resizeEvent(self, e) -> None:
        self._wrap_apply(self.width())
        super().resizeEvent(e)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, w: int) -> int:
        lines = _wrap_text(self._full, self.fontMetrics(), max(40, w - self.EXTRA)).count("\n") + 1
        return max(self.sizeHint().height() if lines == 1 else 0, lines * self.fontMetrics().lineSpacing() + 12)

    def minimumSizeHint(self) -> QSize:
        longest = max((self.fontMetrics().horizontalAdvance(w) for w in self._full.replace("\n", " ").split(" ")), default=40)
        sh = super().minimumSizeHint()
        return QSize(min(sh.width(), max(60, longest + self.EXTRA)), sh.height())


_QCheckBox, _QPushButton = QCheckBox, QPushButton                    # (the real Qt classes; the names are re-pointed below)


class WrapCheckBox(_WrapMixin, _QCheckBox):
    def __init__(self, text: str = "", parent=None):
        _QCheckBox.__init__(self, parent)
        self._base_set_text = lambda t: _QCheckBox.setText(self, t)
        self._wrap_init(text)
        self._base_set_text(text)


class WrapButton(_WrapMixin, _QPushButton):
    EXTRA = 26

    def __init__(self, text: str = "", parent=None):
        _QPushButton.__init__(self, parent)
        self._base_set_text = lambda t: _QPushButton.setText(self, t)
        self._wrap_init(text)
        self._base_set_text(text)


_QComboBox = QComboBox


class FitCombo(_QComboBox):
    """A drop-down that can be as narrow as 8 characters (it elides its text); the open list is as wide as its longest entry."""

    def __init__(self, parent=None):
        _QComboBox.__init__(self, parent)
        self.setSizeAdjustPolicy(_QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(8)

    def showPopup(self) -> None:
        fm = self.fontMetrics()
        widest = max((fm.horizontalAdvance(self.itemText(i)) for i in range(self.count())), default=0)
        self.view().setMinimumWidth(widest + 48)
        _QComboBox.showPopup(self)

    def hidePopup(self) -> None:
        _QComboBox.hidePopup(self)
        self.view().setMinimumWidth(0)


QCheckBox, QPushButton, QComboBox = WrapCheckBox, WrapButton, FitCombo    # every check box, button and drop-down in this module shrinks / wraps


class _ScrollPastChoices(QObject):
    """Scrolling the Settings page (mouse wheel, touchpad, or a touch screen that sends wheel events) must not change a drop-down list or a
    number box it happens to pass over - on a touch screen that silently changed settings.  Such a control only takes the wheel once it
    has been tapped; until then the wheel scrolls the page."""

    def __init__(self, area: QScrollArea):
        super().__init__(area)
        self._area = area
        from PySide6.QtWidgets import QAbstractSpinBox
        for w in area.widget().findChildren(QWidget):
            if isinstance(w, (QComboBox, QAbstractSpinBox)):
                w.setFocusPolicy(Qt.StrongFocus)                                         # (not focused just by the wheel passing over)
                w.installEventFilter(self)

    def eventFilter(self, obj, ev):
        from PySide6.QtCore import QEvent
        if ev.type() == QEvent.Wheel and not obj.hasFocus():
            QApplication.sendEvent(self._area.verticalScrollBar(), ev)
            return True
        return False


class StableLabel(QLabel):
    """A label whose height never changes, however long its text gets: it wraps onto at most `lines` lines and shows the end ("tail", for a live
    preview) or the start ("head", for a status message) of anything longer, with an ellipsis.  Text that changes while you speak therefore can
    never push the rest of the page down and up again."""

    def __init__(self, text: str = "", lines: int = 2, extra: int = 0, keep: str = "tail", parent=None):
        QLabel.__init__(self, parent)
        self._full, self._shown, self._lines, self._extra, self._keep = "", None, lines, extra, keep
        self.setProperty("nowrap", True)                           # (make_fit must not turn on ordinary word wrap)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.setText(text)

    def text(self) -> str:
        return self._full

    def setText(self, t: str) -> None:
        self._full = t
        self._fit()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._fit()

    def _fit(self) -> None:
        fm = self.fontMetrics()
        self.setFixedHeight(self._lines * fm.lineSpacing() + self._extra + 2)
        m = self.contentsMargins()
        pad = 2 * 8 if "padding" in self.styleSheet() else 0                           # (the preview box has 8 px of padding on each side)
        width = max(80, (self.width() or 400) - m.left() - m.right() - pad)
        lines = _wrap_text(self._full, fm, width).split("\n")
        if len(lines) > self._lines:
            lines = (["\u2026 " + lines[-self._lines].lstrip()] + lines[-self._lines + 1:]) if self._keep == "tail" else (lines[:self._lines - 1] + [lines[self._lines - 1].rstrip() + " \u2026"])
        shown = "\n".join(lines)
        if shown != self._shown:
            self._shown = shown
            QLabel.setText(self, shown)
            self.setToolTip(self._full if len(shown.replace("\n", " ")) < len(self._full) else "")

    def minimumSizeHint(self) -> QSize:
        return QSize(0, self.height())


def make_fit(root) -> None:
    """Make everything inside `root` able to shrink: labels wrap, drop-down lists narrow (their pop-up stays full width), form rows put the
    label above the field when there is no room beside it."""
    from PySide6.QtWidgets import QFormLayout as _FL
    for lab in root.findChildren(QLabel):
        if lab.property("nowrap") is None and lab.pixmap().isNull():
            lab.setWordWrap(True)
    for fl in root.findChildren(_FL):
        fl.setRowWrapPolicy(_FL.WrapLongRows)
        fl.setFieldGrowthPolicy(_FL.ExpandingFieldsGrow)
        for r in reversed(range(fl.rowCount())):                         # a row whose label is empty (a lone check box / button): let it use the full width
            li, fi = fl.itemAt(r, _FL.LabelRole), fl.itemAt(r, _FL.FieldRole)
            lw = li.widget() if li is not None else None
            no_label = li is None or (isinstance(lw, QLabel) and not lw.text().strip())
            if no_label and fi is not None and (fi.widget() is not None or fi.layout() is not None):
                taken = fl.takeRow(r)
                target = taken.fieldItem.widget() or taken.fieldItem.layout()
                fl.insertRow(r, target)
                if lw is not None:
                    lw.deleteLater()
    for lay in reversed(root.findChildren(QLayout)):                   # (sizes were cached before the labels started wrapping: recompute them, innermost first)
        lay.invalidate()
    for w in root.findChildren(QWidget):
        w.updateGeometry()


class Bridge(QObject):
    event = Signal(str, object)           # engine thread -> UI thread
    combo = Signal(str, str)              # captured hotkey (which field, combo)


class Meter(QWidget):
    """Microphone level bar.  It shows sound ABOVE the room's own steady noise (fans, air conditioning, a busy room): that background
    is followed by a running average of the level - it drops at once to anything quieter and creeps up only slowly (FLOOR_RISE_SEC),
    so speech hardly moves it, while a steady noise is learnt in a few seconds and then shows as silence."""
    FLOOR_MIN_DB, FLOOR_MAX_DB = -60.0, -20.0   # the background noise it can learn (a very quiet room shows as before; never hides loud speech)
    FLOOR_RISE_SEC = 8.0                         # how quickly a louder background is learnt (time constant; long against a sentence)
    FLOOR_FALL_SEC = 0.25                        # ... and a quieter one
    MARGIN_DB = 6.0                              # sound this close to the background still counts as background
    RANGE_DB = 44.0                              # background + margin = empty bar, this much louder = full

    def __init__(self):
        super().__init__()
        self.setFixedHeight(10)
        self.value = 0.0
        self._shown = 0.0
        self.floor_db: float | None = None       # the room's background level as learnt so far (dB below full scale)
        self._t_last = 0.0
        t = QTimer(self); t.timeout.connect(self._tick); t.start(33)

    def set_rms(self, rms: float, now: float | None = None) -> None:
        if rms <= 0.0:                           # microphone off / nothing at all: empty, and the background learnt so far is kept
            self.value = 0.0
            return
        import time as _time
        now = _time.monotonic() if now is None else now
        db = 20 * math.log10(max(rms, 1e-5))
        if self.floor_db is None:
            self.floor_db = db
        else:
            dt = min(1.0, max(0.0, now - self._t_last))
            tau = self.FLOOR_FALL_SEC if db < self.floor_db else self.FLOOR_RISE_SEC
            self.floor_db += (db - self.floor_db) * (1.0 - math.exp(-dt / tau))
        self._t_last = now
        self.floor_db = max(self.FLOOR_MIN_DB, min(self.FLOOR_MAX_DB, self.floor_db))
        self.value = max(0.0, min(1.0, (db - self.floor_db - self.MARGIN_DB) / self.RANGE_DB))

    def _tick(self) -> None:
        self._shown = max(self.value, self._shown * 0.82)
        self.value *= 0.6
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect())
        p.setPen(Qt.NoPen); p.setBrush(QColor("#1b1e26")); p.drawRoundedRect(r, 5, 5)
        w = r.width() * self._shown
        col = QColor("#4ade80") if self._shown < 0.75 else QColor("#fbbf24") if self._shown < 0.92 else QColor("#f87171")
        p.setBrush(col); p.drawRoundedRect(QRectF(0, 0, w, r.height()), 5, 5)


ABOUT_HTML = """
<h2>Transcriber {version}</h2>
<p>Records conversations and turns them into transcripts with speaker labels and notes. Your speech is recognised on your own computer.</p>
<h3>Built with the work of others - thank you</h3>
<p>
<b>NVIDIA Parakeet TDT / Canary</b> - speech recognition models, &copy; NVIDIA, licensed <a href="https://creativecommons.org/licenses/by/4.0/">CC-BY-4.0</a>
(ONNX conversions by the onnx-asr project; NVIDIA does not endorse Transcriber).<br>
<b>onnx-asr</b> (MIT) and <b>ONNX Runtime</b> (MIT) run the models. <b>Silero VAD</b> (MIT) detects speech.<br>
<b>WeSpeaker</b> voice model (CC-BY-4.0) and <b>pyannote segmentation 3.0</b> (MIT), in the ONNX versions published by the <b>sherpa-onnx</b> project (Apache-2.0), tell speakers apart.<br>
<b>Qt for Python / PySide6</b> (LGPL-3.0) draws this window. <b>Ollama</b> (MIT, &copy; Ollama) runs the optional notes, and <b>Qwen3</b> / <b>Qwen2.5</b>
(Apache-2.0, &copy; Alibaba Cloud) are its models: both are downloaded from their official sources only when you set up the notes AI.<br>
NumPy, SciPy (BSD), sounddevice and PortAudio (MIT), keyboard (MIT) and Hugging Face Hub (Apache-2.0).
</p>
<p>The licenses are listed in <b>THIRD_PARTY_NOTICES.md</b>.</p>
<p style="color:#9aa4b2">All product and company names mentioned - for example Windows, NVIDIA Parakeet, Qwen and Ollama - are trademarks or registered trademarks of their respective owners. Transcriber is not affiliated with, sponsored by or endorsed by any of them.</p>
"""


class AboutDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("About Transcriber")
        self.setStyleSheet(_style())
        self.setObjectName("root")
        self.resize(600, 460)
        _cap_to_screen(self)
        v = QVBoxLayout(self)
        view = QTextBrowser(); view.setOpenExternalLinks(True); view.document().setDefaultStyleSheet("a { color: #8fb0ff; }")
        view.setHtml(ABOUT_HTML.format(version=__version__))
        row = FlowLayout(8)
        b2 = QPushButton("Close"); b2.clicked.connect(self.accept)
        row.addWidget(b2)
        v.addWidget(view, 1); v.addLayout(row)
        make_fit(self)


class VoiceTrainDialog(QDialog):
    """Record yourself reading a few sentences; the voiceprints are stored for the current microphone."""

    SENTENCES = [
        "The quick brown fox jumps over the lazy dog while the sun sets behind the hills.",
        "Please move our meeting to Thursday afternoon and send everyone the new agenda.",
        "I would like a large coffee, two blueberry muffins, and a glass of cold water.",
        "Open the file called quarterly report, select the second paragraph, and make it bold.",
        "Seventeen thousand people watched the final game, and nobody wanted to leave early.",
        "Could you scroll down a little, click the blue button, and then press enter?",
        "My phone number is five five five, zero one two three, and my email ends with dot com.",
        "After lunch we walked along the river, talking quietly about music, travel, and old friends.",
    ]
    enrolled = Signal(bool, str)

    def __init__(self, engine):
        super().__init__(None)
        self.engine = engine
        self.setWindowTitle("Train my voice")
        self.setStyleSheet(_style())
        self.setObjectName("root")
        self.resize(640, 520)
        _cap_to_screen(self)
        v = QVBoxLayout(self)
        self.title = QLabel(); self.title.setStyleSheet("font-size:13pt; font-weight:600;"); self.title.setWordWrap(True)
        self.info = QLabel("Use the microphone you record with. Click Start recording, read the sentences below aloud in your normal voice "
                           "(about 20-30 seconds), then click Save. Speaker labels then call the speaker who sounds like you \u201cYou\u201d.")
        self.info.setObjectName("hint"); self.info.setWordWrap(True)
        self.text = QLabel("<br><br>".join(self.SENTENCES)); self.text.setWordWrap(True)
        self.text.setStyleSheet("font-size:12pt; background:#1b1e26; border-radius:8px; padding:12px;")
        self.meter = Meter(); self.status = QLabel("Ready"); self.status.setObjectName("hint"); self.status.setWordWrap(True)
        row = FlowLayout()
        self.btnRec = QPushButton("Start recording"); self.btnRec.setCheckable(True)
        self.btnSave = QPushButton("Save voice profile"); self.btnSave.setObjectName("primary"); self.btnSave.setEnabled(False)
        self.btnCancel = QPushButton("Cancel")
        row.addWidget(self.btnRec); row.addWidget(self.btnCancel); row.addWidget(self.btnSave)
        if COMPACT:                                                    # (a short screen: the sentences scroll, the buttons stay in view)
            self.info.hide()
            box = QScrollArea(); box.setWidgetResizable(True); box.setFrameShape(QFrame.NoFrame); box.setWidget(self.text)
            for w in (self.title, box, self.meter, self.status):
                v.addWidget(w, 1 if w is box else 0)
        else:
            for w in (self.title, self.info, self.text, self.meter, self.status):
                v.addWidget(w)
            v.addStretch(1)
        v.addLayout(row)
        self._audio = None
        self._replace = True
        self._timer = QTimer(self); self._timer.timeout.connect(self._tick)
        self.btnRec.toggled.connect(self._rec_toggled)
        self.btnSave.clicked.connect(self._save)
        self.btnCancel.clicked.connect(self.reject)
        self.enrolled.connect(self._saved)
        make_fit(self)

    def open_for(self, replace: bool) -> None:
        self._replace = replace
        self._audio = None
        mic = self.engine.voice.key(self.engine.s.mic_device)
        self.title.setText(("Train my voice" if replace else "Add voice samples") + f" - microphone: {mic}")
        self.btnRec.setChecked(False); self.btnRec.setText("Start recording"); self.btnSave.setEnabled(False)
        self.status.setText("Ready. (The first time, a ~26 MB voice model downloads.)")
        self.show(); self.raise_(); self.activateWindow()

    def _tick(self):
        blocks = self.engine.capture or []
        secs = len(blocks) * 512 / 16000
        self.status.setText(f"Recording... {secs:.0f} s  (aim for 20-30 s)" + (" - when you have read them all, click Stop recording" if secs >= 15 else ""))
        if blocks:
            self.meter.set_rms(float(np.sqrt(np.mean(blocks[-1] ** 2))))

    def _rec_toggled(self, on: bool):
        if on:
            if self.engine.mic_muted:
                self.status.setText("The microphone is switched off - turn it on first")
                self.btnRec.blockSignals(True); self.btnRec.setChecked(False); self.btnRec.blockSignals(False)
                return
            self.engine.start_capture(); self._timer.start(200)
            self.btnRec.setText("Stop recording"); self.btnSave.setEnabled(False)
        else:
            self._timer.stop(); self._audio = self.engine.stop_capture()
            self.btnRec.setText("Record again")
            self.status.setText(f"Recorded {len(self._audio) / 16000:.0f} s. Click Save (or record again).")
            self.btnSave.setEnabled(len(self._audio) > 16000 * 8)

    def _save(self):
        if self.btnRec.isChecked():
            self.btnRec.setChecked(False)
        audio = self._audio
        if audio is None or not len(audio):
            return
        self.btnSave.setEnabled(False); self.status.setText("Analysing your voice...")
        threading.Thread(target=lambda: self.enrolled.emit(*self.engine.enroll_from_audio(audio, self._replace)), daemon=True).start()

    def _saved(self, ok: bool, msg: str):
        self.status.setText(msg)
        if ok:
            self.accept()
        else:
            self.btnSave.setEnabled(True)

    def done(self, r):
        self._timer.stop()
        if self.engine.capture is not None:
            self.engine.stop_capture()
        super().done(r)


class HotkeyEdit(QWidget):
    def __init__(self, bridge: Bridge, field: str, value: str):
        super().__init__()
        self.field, self.bridge = field, bridge
        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit(value); self.edit.setReadOnly(True)
        self.btn = QPushButton("Change...")
        lay.addWidget(self.edit, 1); lay.addWidget(self.btn)
        self.btn.clicked.connect(self._capture)
        bridge.combo.connect(self._got)

    def _capture(self):
        self.btn.setText("Press keys...")
        self.btn.setEnabled(False)
        threading.Thread(target=lambda: self.bridge.combo.emit(self.field, hotkeys.capture_combo()), daemon=True).start()

    def _got(self, field, combo):
        if field == self.field:
            self.edit.setText(combo)
            self.btn.setText("Change..."); self.btn.setEnabled(True)

    def value(self) -> str:
        return self.edit.text()


class MainWindow(QMainWindow):
    def __init__(self, settings: Settings, engine: Engine, bridge: Bridge, apply_hotkeys, reload_models):
        super().__init__()
        self.s, self.engine, self.bridge = settings, engine, bridge
        self.apply_hotkeys, self.reload_models = apply_hotkeys, reload_models
        self.setWindowTitle(f"{APP_NAME} {__version__}")
        self.setWindowIcon(_icon())
        global COMPACT
        COMPACT = self.compact = use_compact(settings)
        avail = (QApplication.primaryScreen().availableGeometry() if QApplication.primaryScreen() else None)
        w0, h0 = (self.s.window_w or 900), (self.s.window_h or 680)
        if avail:
            w0, h0 = min(w0, int(avail.width() * 0.92)), min(h0, int(avail.height() * 0.9))   # never bigger than the screen
        self.resize(w0, h0)
        self._place_window(avail)
        self.setMinimumSize(*((360, 260) if self.compact else (470, 320)))
        self.voiceDlg = VoiceTrainDialog(engine)
        self.voiceDlg.enrolled.connect(lambda ok, msg: self._refresh_voice())
        self._ready = False

        root = QWidget(); root.setObjectName("root"); self.setCentralWidget(root)
        v = QVBoxLayout(root); v.setSpacing(6 if self.compact else 10)
        v.setContentsMargins(*((8, 4, 8, 4) if self.compact else (16, 14, 16, 14)))
        head = self._header()
        self.tabs = tabs = QTabWidget()
        if self.compact:
            self._root_layout, self._headBox = v, None                 # (the header goes beside the tabs, or above them when upright)
        else:
            v.addLayout(head)
        v.addWidget(tabs, 1)
        tabs.addTab(self._scrolled(self._transcribe_tab()), "Transcribe")
        box = QWidget(); bl = QVBoxLayout(box); bl.setContentsMargins(0, 0, 0, 0); bl.setSpacing(6)        # Save stays pinned bottom-right
        settings_area = self._scrolled(self._settings_tab())
        self._wheelGuard = _ScrollPastChoices(settings_area)
        for fl in settings_area.widget().findChildren(QFormLayout):                    # drop-downs use the width there is (they only shorten
            fl.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)                    #  their text when the screen is narrow, e.g. upright)
        for cb in settings_area.widget().findChildren(QComboBox):
            cb.setSizePolicy(QSizePolicy.Expanding, cb.sizePolicy().verticalPolicy())
        if self.compact:                                               # touch: drag the page with a finger to scroll it
            from PySide6.QtWidgets import QScroller
            QScroller.grabGesture(settings_area.viewport(), QScroller.LeftMouseButtonGesture)
        bl.addWidget(settings_area, 1)
        bar = QHBoxLayout(); bar.setContentsMargins(0, 0, 8, 4); bar.addStretch(1); bar.addWidget(self.btnDiag); bar.addWidget(self.btnApply); bl.addLayout(bar)
        tabs.addTab(box, "Settings")
        self.statusLabel = StableLabel("Loading...", lines=1 if self.compact else 2, extra=0, keep="head"); self.statusLabel.setObjectName("hint")
        v.addWidget(self.statusLabel)

        self._tray_icons: dict = {}
        self.tray = QSystemTrayIcon(_icon("#fbbf24"), self)
        self.tray.setToolTip(f"{APP_NAME} - loading...")
        menu = QMenu()
        for text, fn in (("Show Transcriber", self.show_window), ("Microphone on / off (hard switch)", engine.toggle_mic_muted),
                         ("Start / stop recording", lambda: threading.Thread(target=engine.toggle_transcribing, daemon=True).start()),
                         ("About Transcriber (credits and licenses)", self.show_about),
                         ("Quit", self.quit)):
            a = QAction(text, self); a.triggered.connect(fn); menu.addAction(a)
        self.tray.setContextMenu(menu); self.tray.activated.connect(
            lambda r: self.show_window() if r == QSystemTrayIcon.Trigger else None)
        self.tray.show()
        self._refresh_tray()
        self.setStyleSheet(_style())
        make_fit(self)                                                 # nothing in any tab may force a sideways scrollbar
        bridge.event.connect(self.on_event)
        self._banner_timer = QTimer(self); self._banner_timer.timeout.connect(self._update_mic_banner); self._banner_timer.start(2000)

    # ------------------------------------------------------------------ header ------------
    def _header(self):
        h = FlowLayout(12)
        self.dot = QLabel("\u25cf"); self.dot.setStyleSheet("color:#fbbf24; font-size:16pt;")
        self.stateLabel = QLabel("Loading model...")
        self._stateFont = QFont(self.stateLabel.font()); self._stateFont.setPointSize(12 if self.compact else 13); self._stateFont.setWeight(QFont.DemiBold)
        self.stateLabel.setFont(self._stateFont)
        self.stateLabel.setProperty("nowrap", True)
        fm = QFontMetrics(self._stateFont)                             # (room for the longest state, so the buttons beside it never jump)
        self.stateLabel.setMinimumWidth(max(fm.horizontalAdvance(t) for t in ("Microphone OFF (hard switch)", "Downloading model 100%", "Loading model...")) + 24)
        self._headerWidgets = hw = [self.dot, self.stateLabel]
        self.btnMic = QPushButton("\U0001F3A4 Mic ON"); self.btnMic.setCheckable(True); self.btnMic.setMinimumWidth(130)
        self.btnMic.setToolTip("Hard on/off switch for the microphone.")
        self.btnMic.clicked.connect(lambda checked: self.engine.set_mic_muted(checked))
        self._style_mic_button(False)
        hw.append(self.btnMic)
        if not self.compact:
            hw.append(QLabel("Microphone"))
        self.micCombo = QComboBox(); self.micCombo.setMinimumWidth(180 if self.compact else 240)
        self.micCombo.activated.connect(self.change_mic)
        hw.append(self.micCombo)
        r = QPushButton("Refresh"); r.setToolTip("Re-scan microphones (this also happens by itself when you plug one in or out)")
        r.clicked.connect(lambda: threading.Thread(target=self.engine.rescan_devices, daemon=True, name="mic-rescan").start())
        ab = QPushButton("About"); ab.setToolTip("Version, credits and licenses"); ab.clicked.connect(self.show_about)
        hw += [r, ab]
        if not self.compact:
            for x in hw:
                h.addWidget(x)
        self.refresh_mics()
        self._mic_sig, self._mic_sig_seen = device_signature(), 0
        self._micWatch = QTimer(self); self._micWatch.setInterval(1500); self._micWatch.timeout.connect(self._watch_mics); self._micWatch.start()
        return h

    def _style_mic_button(self, muted: bool):
        self.btnMic.blockSignals(True); self.btnMic.setChecked(muted); self.btnMic.blockSignals(False)
        self.btnMic.setText("\U0001F507 Mic OFF" if muted else "\U0001F3A4 Mic ON")
        self.btnMic.setStyleSheet("QPushButton { background:#7f1d1d; border-color:#ef4444; color:white; font-weight:700; }" if muted else
                                  "QPushButton { background:#14532d; border-color:#22c55e; color:white; font-weight:700; }")

    def _watch_mics(self):
        """Every 1.5 s: has a microphone been plugged in / removed?  Acts once the list has been steady for a moment (devices appear in bursts)."""
        sig = device_signature()
        if sig == self._mic_sig:
            self._mic_sig_seen = 0
            return
        if getattr(self, "_mic_sig_new", None) != sig:
            self._mic_sig_new, self._mic_sig_seen = sig, 0
            return
        self._mic_sig = sig
        self.statusLabel.setText("Microphones changed - re-scanning...")
        threading.Thread(target=self.engine.rescan_devices, daemon=True, name="mic-rescan").start()

    def refresh_mics(self):
        self.micCombo.blockSignals(True)
        self.micCombo.clear()
        dn = default_input_name()
        self.micCombo.addItem(f"System default ({dn})" if dn else "System default", "")
        for n in list_input_devices():
            self.micCombo.addItem(n, n)
        i = self.micCombo.findData(self.s.mic_device)
        self.micCombo.setCurrentIndex(max(0, i))
        self.micCombo.blockSignals(False)
        self._fill_mic_channels()

    def change_mic(self, _):
        self.engine.set_device(self.micCombo.currentData())
        self.s.save()
        self._fill_mic_channels()

    def _fill_mic_channels(self) -> None:
        """Settings > Recording > Microphone channel, for the microphone chosen at the top: Automatic, or one of its channels."""
        cb = getattr(self, "stMicChan", None)
        if cb is None:
            return
        name = self.s.mic_device or ""
        n, best = channel_count(name), known_channel(name or default_input_name())
        cb.blockSignals(True); cb.clear()
        cb.addItem("Automatic (recommended)" + (f" - channel {best + 1}, the best one for this microphone" if best is not None and n > best else ""), -1)
        for c in range(n if n > 1 else 0):
            cb.addItem(f"Channel {c + 1}" + (" (the best one for this microphone)" if c == best else ""), c)
        cb.setCurrentIndex(max(0, cb.findData(int(self.s.mic_channel.get(name, -1)))))
        cb.setEnabled(n > 1)
        cb.setToolTip("Microphones with several channels (microphone arrays) can send a different version of the sound on each. Automatic "
                      "picks the clearest one that isn't cut off on loud speech. Choose a channel only if speakers are not being told apart.")
        cb.blockSignals(False)

    @staticmethod
    def _scrolled(page: QWidget) -> QScrollArea:
        """Each tab scrolls when the window is smaller than its contents."""
        sa = QScrollArea(); sa.setWidgetResizable(True); sa.setFrameShape(QFrame.NoFrame)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded); sa.setWidget(page)
        sa.viewport().setAutoFillBackground(False); page.setObjectName("root")      # same dark background as the rest of the app
        return sa

    def _copy_diagnostics(self):
        self.btnDiag.setEnabled(False); self.statusLabel.setText("Collecting diagnostics (a few seconds)...")

        def run():
            from .diagnostics import collect
            self.bridge.event.emit("diag_ready", collect(self.engine, probe=True))
        threading.Thread(target=run, daemon=True, name="diagnostics").start()

    def _update_mic_banner(self):
        """Red banner whenever the microphone is blocked / silent - the status line alone is easy to miss."""
        from .diagnostics import privacy_blocks_desktop_apps
        st, msg = self.engine.mic_state()
        text = ""
        if privacy_blocks_desktop_apps():
            text = "Windows is blocking microphone access for desktop apps, so Transcriber only receives silence. Turn on Settings > Privacy & security > Microphone > \"Let desktop apps access your microphone\"."
        elif st in ("none", "silent"):
            text = (f"{msg} Windows may be blocking microphone access, it may be muted or unplugged, or it's a virtual device. Choose another microphone at the top." if IS_WINDOWS
                    else f"{msg} It may be muted or unplugged (check the sound settings), or it's not a real microphone. Choose another microphone at the top.")
        elif st == "quiet":
            text = msg
        self.micBanner.setVisible(bool(text))
        self.micBannerText.setText(text)

    def _voice_delete(self):
        if QMessageBox.question(self, "Delete voice profile", "Delete the voice profile for this microphone?") == QMessageBox.Yes:
            self.engine.voice.delete(self.s.mic_device); self._refresh_voice()

    def _ai_download_question(self) -> str:
        """What "Set up the AI" will download on this PC, in words (asked before anything is downloaded)."""
        from . import ollama_local
        from .llm import MODEL_GB
        model = self.engine.llm.model
        eng = ollama_local.approx_download_mb() / 1000
        if not ollama_local.is_installed() and self.engine.llm.find_ollama() and self.engine.llm.external_on_cpu():
            shared = ollama_local.user_models_dir() is not None
            return ("The Ollama installed on this PC runs the AI on the <b>processor</b>: it didn't find your NVIDIA graphics card when it "
                    "started (a laptop's NVIDIA chip is often asleep then), and the graphics card is many times faster.<br><br>"
                    f"Transcriber can use its own copy of Ollama instead, set up for your graphics card (about {eng:.1f} GB, from Ollama's "
                    "official GitHub page, one time only). It wakes the card before it starts"
                    + (", and it uses the models you already have, so nothing else is downloaded" if shared else "")
                    + ". Your installed Ollama is left as it is.<br><br>Download it now?")
        if ollama_local.is_installed():                                    # only the graphics-card part is missing
            return (f"Transcriber's AI engine is running on the processor, but this PC has an NVIDIA graphics card that runs it many times "
                    f"faster. Transcriber will download the graphics-card part of the engine (about {eng:.1f} GB, from Ollama's official "
                    "GitHub page), one time only. Your model and settings stay as they are.<br><br>Download it now?")
        gb = MODEL_GB.get(model)
        total = f"about {eng + gb:.1f} GB in all" if gb else "plus the model"
        return (f"Transcriber will download the AI engine (Ollama, about {eng:.1f} GB - only the parts this PC needs, from Ollama's official "
                f"GitHub page) and the model <b>{model}</b>" + (f" (about {gb:.1f} GB)" if gb else "") + f": {total}, one time only.<br><br>"
                "Everything goes into Transcriber's own folder and runs only on this PC - nothing you record is sent anywhere, and nothing else on "
                "your PC is changed. You can remove it again in Settings.<br><br>Download it now?")

    def _setup_llm(self, asked: bool = False):
        if self._ai_cancel is not None:                                    # (the button says "Cancel" while it works)
            self._ai_cancel.set()
            self.llmStatus.setText("Cancelling...")
            return
        self.s.llm_url, self.s.llm_model = self.stLlmUrl.text().strip(), self.stLlmModel.text().strip()
        if not asked and self.engine.llm.needs_download():
            box = QMessageBox(QMessageBox.Question, "Set up the AI", self._ai_download_question(), QMessageBox.Yes | QMessageBox.No, self)
            box.setTextFormat(Qt.RichText)
            if box.exec() != QMessageBox.Yes:
                return
        self._ai_cancel = threading.Event()
        self.btnLlmSetup.setText("Cancel the AI setup")
        self.llmStatus.setText("Working...")
        cancel = self._ai_cancel

        def run():
            ok, msg = self.engine.llm.setup(lambda t: self.bridge.event.emit("llm_progress", t), cancel)
            self.bridge.event.emit("llm_done", (ok, msg))
        threading.Thread(target=run, daemon=True, name="llm-setup").start()

    def _show_ai_engine(self):
        from . import ollama_local
        own = ollama_local.is_installed()
        if own:
            info = ollama_local.installed_info()
            gpu = {"cuda_v13": "NVIDIA graphics", "cuda_v12": "NVIDIA graphics", "cpu": "the processor / Vulkan graphics"}.get(info.get("runner"), "")
            devs = self.engine.llm.local.devices() if self.engine.llm.local.running() else []
            self.aiEngine.setText(f"AI engine: Transcriber's own copy of Ollama {info.get('version', '')}" + (f" (for {gpu})" if gpu else "")
                                  + f", {ollama_local.size_on_disk() / 2**30:.1f} GB with its models. It runs privately on port {ollama_local.PORT} "
                                  "while Transcriber is open." + (f" Using: {', '.join(devs)}." if devs else ""))
        else:
            self.aiEngine.setText("")
        self.aiEngine.setVisible(own); self.btnAiRemove.setVisible(own)

    def _remove_ai(self):
        from . import ollama_local
        if QMessageBox.question(self, "Remove the AI engine", "Delete Transcriber's own copy of Ollama and the models it downloaded? "
                                f"({ollama_local.size_on_disk() / 2**30:.1f} GB)\n\nNotes stop working until you click "
                                "'Set up the AI' again.") != QMessageBox.Yes:
            return
        self.engine.llm._url = ""
        ollama_local.remove(self.engine.llm.local)
        self._show_ai_engine()
        self.llmStatus.setText("Transcriber's AI engine was removed.")

    def offer_ai_setup(self):
        """Once, on the first start: if this PC has no Ollama at all, offer the one-click AI setup (it's what makes the notes work).
        And once if the AI runs on the processor although this PC has an NVIDIA card: Transcriber's own copy lacks its graphics-card part, or
        the Ollama installed on this PC didn't find the card."""
        from . import ollama_local
        if not ollama_local.SUPPORTED or (not self.s.llm_enabled and not ollama_local.is_installed()):
            return

        def check():
            if ollama_local.is_installed():
                if not self.s.ai_gpu_offered and ollama_local.missing_gpu_runner():
                    self.bridge.event.emit("ai_offer", "gpu")
            elif self.engine.llm.find_ollama() and self.engine.llm.external_on_cpu():
                if not self.s.ai_gpu_offered:
                    self.bridge.event.emit("ai_offer", "gpu")
            elif not self.s.ai_setup_offered and self.engine.llm.needs_download():
                self.bridge.event.emit("ai_offer", None)
        threading.Thread(target=check, daemon=True, name="ai-offer").start()

    def _test_llm(self):
        self.s.llm_url, self.s.llm_model = self.stLlmUrl.text().strip(), self.stLlmModel.text().strip()

        def run():
            ok = self.engine.llm.available()
            self.bridge.event.emit("llm_test", "LLM ready ✓" if ok else self.engine.llm.last_error)
        threading.Thread(target=run, daemon=True).start()

    def _flash_apply(self, text: str, color: str, ms: int = 1800):
        """The Save button briefly turns green and says 'Saved' (or red when saving failed), so you can see that it worked."""
        self.btnApply.setText(text)
        self.btnApply.setStyleSheet(f"QPushButton {{ background:{color}; border-color:{color}; color:white; font-weight:700; }}")
        self._applyFlashId = getattr(self, "_applyFlashId", 0) + 1
        mine = self._applyFlashId
        QTimer.singleShot(ms, lambda: self._reset_apply(mine))

    def _reset_apply(self, flash_id: int):
        if flash_id == getattr(self, "_applyFlashId", 0):                          # (a newer flash keeps its own timer)
            self.btnApply.setText("Save settings")
            self.btnApply.setStyleSheet("")

    # ------------------------------------------------------------------ transcribe tab ----
    def _transcribe_tab(self):
        w = QWidget(); v = QVBoxLayout(w)
        info = QLabel("Record a long conversation - a meeting, an interview, a lecture - to an audio file and a time-stamped text transcript, "
                      "with who said what. Everything runs on this PC, so it works offline.")
        info.setObjectName("hint"); info.setWordWrap(True)
        if not self.compact:
            v.addWidget(info)
        self.micBanner = QFrame(); self.micBanner.setStyleSheet("QFrame { background:#4a1d1d; border:1px solid #ef4444; border-radius:8px; } QLabel { background:transparent; }")
        mb = QHBoxLayout(self.micBanner); mb.setContentsMargins(10, 8, 10, 8)
        self.micBannerText = QLabel(""); self.micBannerText.setWordWrap(True); self.micBannerText.setStyleSheet("color:#fecaca;")
        self.btnMicSettings = QPushButton("Windows microphone settings"); self.btnMicSettings.clicked.connect(lambda: _open_path("ms-settings:privacy-microphone"))
        self.btnMicSettings.setVisible(IS_WINDOWS)
        mb.addWidget(self.micBannerText, 1); mb.addWidget(self.btnMicSettings)
        self.micBanner.hide()
        if not self.compact:
            v.addWidget(self.micBanner)
        row = FlowLayout(8)
        self.btnTrans = QPushButton("\u23fa Start transcribing"); self.btnTrans.setObjectName("primary")
        self.btnTrans.clicked.connect(lambda: threading.Thread(target=self.engine.toggle_transcribing, daemon=True).start())
        self.btnTransFile = QPushButton("Transcribe an audio file...")
        self.btnTransFile.setToolTip("Works through an existing WAV recording (any length) and writes a transcript to the transcripts folder")
        self.btnTransFile.clicked.connect(self._pick_audio_file)
        self.btnTransOpen = QPushButton("Open transcripts folder"); self.btnTransOpen.clicked.connect(self._open_transcripts)
        self.btnTransCopy = QPushButton("Copy transcript"); self.btnTransCopy.clicked.connect(lambda: QApplication.clipboard().setText(self.transView.toPlainText()))
        self.transSpeakers = QComboBox(); self.transSpeakers.setAccessibleName("Number of speakers")
        self.transSpeakers.addItem("Auto-detect", 0)
        for k in range(1, 11):
            self.transSpeakers.addItem(f"{k} speaker" + ("s" if k > 1 else ""), k)
        self.transSpeakers.setCurrentIndex(max(0, self.transSpeakers.findData(self.s.transcribe_num_speakers)))
        self.transSpeakers.setToolTip("How many people speak in the recording. If you know, pick the number: it makes the speaker labels more reliable. "
                                      "Auto-detect works it out from the voices. Changing it later? Click Label speakers to redo the labels.")
        self.transSpeakers.activated.connect(self._speakers_picked)
        if not self.compact:
            for b in (self.btnTrans, self.btnTransFile, self.btnTransOpen, self.btnTransCopy):
                row.addWidget(b)
            row.addWidget(QLabel("Speakers")); row.addWidget(self.transSpeakers)
            v.addLayout(row)
        row2 = FlowLayout(8)
        self.btnOpenRec = QPushButton("Open an earlier recording..."); self.btnOpenRec.clicked.connect(self._open_recording)
        self.btnLabel = QPushButton("Label speakers"); self.btnLabel.clicked.connect(self._label_speakers)
        self.btnLabel.setToolTip("Works out who said what (Speaker 1, Speaker 2, ... and You) from the recording")
        self.btnRename = QPushButton("Rename speakers..."); self.btnRename.clicked.connect(self._rename_speakers)
        self.btnNotes = QPushButton("Make notes"); self.btnNotes.clicked.connect(self._make_notes)
        self.btnNotes.setToolTip("Bullet-point notes and a summary of the transcript, written by the LLM (Ollama)")
        self.btnNotesCopy = QPushButton("Copy notes"); self.btnNotesCopy.clicked.connect(lambda: QApplication.clipboard().setText(self._notesMd))
        self.btnNotesPdf = QPushButton("Open notes PDF"); self.btnNotesPdf.clicked.connect(self._open_notes_pdf)
        self.btnNotesPdf.setToolTip("The notes as a PDF (saved next to the transcript every time notes are made)")
        if not self.compact:
            for b in (self.btnOpenRec, self.btnLabel, self.btnRename, self.btnNotes, self.btnNotesCopy, self.btnNotesPdf):
                row2.addWidget(b)
            v.addLayout(row2)
        self.meter = Meter(); self.meter.setAccessibleName("Microphone level")
        if self.compact:                                               # (small screen: above the transcript, always 2 lines - see _compact_transcribe)
            self.transStatus = StableLabel(_start_hint(self.s), lines=2, keep="head"); self.transStatus.setObjectName("liveStatus")
        else:
            self.transStatus = QLabel(_start_hint(self.s))
            self.transStatus.setWordWrap(True); self.transStatus.setObjectName("hint")
        self.transStatus.setAccessibleName("Recording and notes status")
        if not self.compact:
            v.addWidget(self.meter); v.addWidget(self.transStatus)
        self.transView = QPlainTextEdit(); self.transView.setReadOnly(True); self.transView.setMinimumHeight(100 if self.compact else 320)
        self.transView.setAccessibleName("Live transcript"); self.transView.setStyleSheet("font-size:11pt;")
        self.transView.setPlaceholderText("The transcript appears here, a piece at a time (about every 30 seconds of conversation).")
        self.notesView = QTextBrowser(); self.notesView.setAccessibleName("Meeting notes"); self.notesView.setStyleSheet("font-size:11pt;")
        self.notesView.setPlaceholderText("Notes appear here after you click Make notes (or automatically when a recording stops, if that is switched on in Settings).")
        self.transTabs = QTabWidget(); self.transTabs.addTab(self.transView, "Transcript"); self.transTabs.addTab(self.notesView, "Notes")
        if self.compact:
            self._compact_transcribe(v)
        else:
            v.addWidget(self.transTabs, 1)
        self._transFolder = ""
        self._notesMd = ""
        self._speakers: dict = {}
        self._shares: dict = {}
        self._transcribing = False
        self._transTimer = QTimer(self); self._transTimer.setInterval(1000); self._transTimer.timeout.connect(self._tick_transcribe)
        return w

    # short labels for the compact layout (the full wording stays in the tooltips)
    _SHORT = {"btnTransFile": "Audio file...", "btnTransOpen": "Folder", "btnTransCopy": "Copy text", "btnOpenRec": "Earlier...",
              "btnLabel": "Label speakers", "btnRename": "Rename...", "btnNotes": "Make notes", "btnNotesCopy": "Copy notes",
              "btnNotesPdf": "Notes PDF"}

    def _compact_transcribe(self, v: QVBoxLayout) -> None:
        """Small touch screen: big buttons in a panel, the transcript beside them (landscape) or below them (portrait)."""
        v.setContentsMargins(0, 4, 0, 0)
        for name, text in self._SHORT.items():
            b = getattr(self, name)
            if not b.toolTip():
                b.setToolTip(b.text())
            b.setText(text)
        self.btnTrans.setMinimumHeight(52)
        self.btnTrans.setStyleSheet("font-size:13pt; font-weight:700;")
        self._panel = QWidget()
        pv = QVBoxLayout(self._panel); pv.setContentsMargins(0, 0, 0, 0); pv.setSpacing(6)
        self._grid = QGridLayout(); self._grid.setSpacing(6)
        pv.addWidget(self.micBanner); pv.addLayout(self._grid); pv.addWidget(self.meter); pv.addStretch(1)
        out = QWidget(); ov = QVBoxLayout(out); ov.setContentsMargins(0, 0, 0, 0); ov.setSpacing(2)
        ov.addWidget(self.transStatus); ov.addWidget(self.transTabs, 1)                # the timer / "Writing notes..." right above the output
        self._split = QBoxLayout(QBoxLayout.LeftToRight); self._split.setSpacing(10)
        self._split.addWidget(self._panel, 0); self._split.addWidget(out, 1)
        v.addLayout(self._split, 1)
        self._wide = None
        self._arrange_compact(True)
        self._place_header(True)

    def _arrange_compact(self, wide: bool) -> None:
        """Lay the compact panel out for a wide (landscape) or tall (portrait) window."""
        if wide == self._wide:
            return
        self._wide = wide
        g = self._grid
        while g.count():
            g.takeAt(0)
        cols = 3 if wide else 2
        spk = QWidget(); sl = QHBoxLayout(spk); sl.setContentsMargins(0, 0, 0, 0)
        if getattr(self, "_spkBox", None) is not None:
            self._spkBox.deleteLater()
        self._spkBox = spk
        lab = QLabel("Speakers"); lab.setProperty("nowrap", True); sl.addWidget(lab); sl.addWidget(self.transSpeakers, 1)
        g.addWidget(self.btnTrans, 0, 0, 1, cols - 1 if wide else cols)
        g.addWidget(spk, 0, cols - 1) if wide else g.addWidget(spk, 1, 0, 1, cols)
        first = 1 if wide else 2
        for i, b in enumerate((self.btnLabel, self.btnNotes, self.btnRename, self.btnTransCopy, self.btnNotesCopy, self.btnNotesPdf,
                               self.btnOpenRec, self.btnTransFile, self.btnTransOpen)):
            g.addWidget(b, first + i // cols, i % cols)
        for c in range(3):
            g.setColumnStretch(c, 1 if c < cols else 0)
        self._split.setDirection(QBoxLayout.LeftToRight if wide else QBoxLayout.TopToBottom)
        self._panel.setFixedWidth(480) if wide else (self._panel.setMinimumWidth(0), self._panel.setMaximumWidth(16777215))

    def _place_header(self, wide: bool) -> None:
        """Compact layout: the status, Mic button and microphone list sit on the same row as the tabs when the screen is wide (saves a row
        on a 400-pixel-high strip), and wrap above the tabs when it is upright."""
        if getattr(self, "_root_layout", None) is None or wide == getattr(self, "_headWide", None):
            return
        self._headWide = wide
        old = self._headBox
        box = QWidget(); box.setObjectName("root")
        lay = QHBoxLayout(box) if wide else FlowLayout(8)
        if not wide:
            box.setLayout(lay)
        lay.setContentsMargins(0, 0, 4, 0)
        for x in self._headerWidgets:
            lay.addWidget(x)
        if wide:
            self.tabs.setCornerWidget(box, Qt.TopRightCorner)
        else:
            self.tabs.setCornerWidget(None, Qt.TopRightCorner)
            self._root_layout.insertWidget(0, box)
        box.show()
        self._headBox = box
        if old is not None:
            old.hide(); old.deleteLater()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        if getattr(self, "compact", False) and getattr(self, "_grid", None) is not None:
            w, h = self.width(), self.height()                         # the screen was turned (or the window resized): follow it
            self._arrange_compact(w >= 760 and w >= h)                 # buttons beside the transcript
            self._place_header(w >= 900 and w >= h)                    # status / Mic / microphone list on the tabs' row

    def _speakers_picked(self, _=None):
        """The speaker count on the Transcribe tab (0 = auto-detect).  Used when the current recording stops, and by Label speakers."""
        self.s.transcribe_num_speakers = int(self.transSpeakers.currentData())
        try:
            self.s.save()
        except OSError:
            pass
        if not getattr(self, "_transcribing", False) and getattr(self, "_speakers", None):
            self.transStatus.setText("Click Label speakers to redo the speaker labels of this recording with the new setting.")

    def _folder_for_task(self):
        """The recording the buttons act on: the current / last one, or ask."""
        from .transcribe import recordings_dir
        if self._transFolder and os.path.isdir(self._transFolder):
            return self._transFolder
        f = QFileDialog.getExistingDirectory(self, "Choose a recording folder", str(recordings_dir(self.s.recordings_dir)))
        if f:
            self._load_recording(f)
        return f or ""

    def _load_recording(self, folder: str):
        """Show an earlier recording's transcript (with speaker labels if they exist) and notes."""
        from pathlib import Path
        p = Path(folder)
        self._transFolder = str(p)
        for name in ("transcript_speakers.txt", "transcript.txt"):
            if (p / name).exists():
                self.transView.setPlainText((p / name).read_text("utf-8"))
                break
        else:
            self.transView.clear()
        try:
            self._notesMd = (p / "notes.md").read_text("utf-8")
        except OSError:
            self._notesMd = ""
        self.notesView.setMarkdown(self._notesMd) if self._notesMd else self.notesView.clear()
        try:
            import json as _json
            from . import diarize as _dz
            _res = _json.loads((p / "turns.json").read_text("utf-8"))
            self._speakers, self._shares = _res.get("speakers", {}), _dz.speaker_shares(_res)
        except (OSError, ValueError, KeyError):
            self._speakers, self._shares = {}, {}
        self.transStatus.setText(f"Showing {p.name}")

    def _open_recording(self):
        from .transcribe import recordings_dir
        f = QFileDialog.getExistingDirectory(self, "Choose a recording folder", str(recordings_dir(self.s.recordings_dir)))
        if f:
            self._load_recording(f)

    def _label_speakers(self):
        f = self._folder_for_task()
        if f:
            self.transStatus.setText("Working out who is speaking...")
            threading.Thread(target=self.engine.label_speakers, args=(f,), daemon=True, name="label-speakers").start()

    def _make_notes(self):
        f = self._folder_for_task()
        if f:
            self.transStatus.setText("Writing notes...")
            threading.Thread(target=self.engine.make_notes, args=(f,), daemon=True, name="make-notes").start()

    def _rename_speakers(self):
        f = self._folder_for_task()
        if not f:
            return
        if not self._speakers:
            self.transStatus.setText("Click Label speakers first - there are no speakers to rename yet.")
            return
        dlg = QDialog(self); dlg.setWindowTitle("Rename or merge speakers"); dlg.setStyleSheet(_style()); dlg.setMinimumWidth(300)
        fl = QFormLayout(dlg); edits, merges = {}, {}
        info = QLabel("Give each speaker a name. If Transcriber split one person into two speakers, choose who they really are under \u201cSame person as\u201d.")
        info.setWordWrap(True); info.setObjectName("hint"); fl.addRow(info)
        ordered = sorted(self._speakers.items(), key=lambda kv: -self._shares.get(kv[0], 0))
        for k, name in ordered:
            row = QHBoxLayout(); edits[k] = QLineEdit(name); row.addWidget(edits[k], 1)
            row.addWidget(QLabel("Same person as"))
            cb = QComboBox(); cb.addItem("(a different person)", "")
            for k2, n2 in ordered:
                if k2 != k:
                    cb.addItem(n2, k2)
            row.addWidget(cb); merges[k] = cb
            pct = self._shares.get(k)
            fl.addRow(f"Speaker {k}" + (f" - {pct * 100:.0f}% of the words" if pct is not None else ""), row)
        ok = QPushButton("Apply"); ok.setObjectName("primary"); ok.clicked.connect(dlg.accept); fl.addRow("", ok)
        if dlg.exec():
            names = {k: e.text() for k, e in edits.items()}
            mg = {k: cb.currentData() for k, cb in merges.items() if cb.currentData()}
            threading.Thread(target=self.engine.rename_speakers, args=(f, names, mg), daemon=True).start()

    def _tick_transcribe(self):
        t = self.engine.transcriber
        if t is None or not t.running:
            return
        if self.compact:                                                                # (2 short lines: the timer first)
            self.transStatus.setText(f"\u23fa Recording {_hms(t.elapsed)}\n{t.progress_text()}")
        else:
            self.transStatus.setText(f"\u23fa Recording {_hms(t.elapsed)} - {t.progress_text()}\nSaving to: {self._transFolder}")

    def _pick_audio_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a WAV recording", "", "WAV audio (*.wav)")
        if path:
            threading.Thread(target=self.engine.transcribe_file, args=(path,), daemon=True).start()

    def _open_transcripts(self):
        from .transcribe import recordings_dir
        folder = self._transFolder
        _open_path(folder if folder and os.path.isdir(folder) else str(recordings_dir(self.s.recordings_dir)))

    def _transcribe_event(self, kind, payload):
        if kind == "transcribe_state":
            running = bool(payload.get("running"))
            self._transcribing = running
            self._transFolder = payload.get("folder", self._transFolder)
            if not payload.get("file"):                                                 # purple while recording, blue again when stopped
                self.btnTrans.setProperty("recording", running)
                self.btnTrans.style().unpolish(self.btnTrans); self.btnTrans.style().polish(self.btnTrans)
            if running:
                self.transView.clear()
                self.btnTrans.setText("\u23f9 Stop transcribing"); self.btnTransFile.setEnabled(False)
                self._transTimer.start(); self._tick_transcribe()
            else:
                self._transTimer.stop()
                self.btnTrans.setText("\u23fa Start transcribing"); self.btnTransFile.setEnabled(True)
                self.transStatus.setText("Finishing the last pieces..." if payload.get("finishing") else "Not recording.")
            self._refresh_state()
        elif kind == "transcribe_text":
            if payload["folder"] == self._transFolder:                                  # (lines of an older recording that is still finishing are not shown)
                self.transView.appendPlainText(payload["line"])
        elif kind == "transcribe_progress" and not self._transcribing:
            self.transStatus.setText(str(payload))
        elif kind in ("transcribe_speakers", "transcribe_notes", "transcribe_done") and self._transcribing and payload["folder"] != self._transFolder:
            # an earlier recording finished its labels / notes while a new one is being recorded: leave the live view alone
            what = {"transcribe_speakers": "Speaker labels", "transcribe_notes": "Notes", "transcribe_done": "Transcript"}[kind]
            self.statusLabel.setText(f"{what} for {os.path.basename(payload['folder'])} are ready - open it with \u201cOpen an earlier recording...\u201d")
        elif kind == "transcribe_speakers":
            self._transFolder = payload["folder"]; self._speakers = payload["speakers"]; self._shares = payload.get("shares", {})
            self.transView.setPlainText(payload["text"]); self.transTabs.setCurrentIndex(0)
        elif kind == "transcribe_notes":
            self._transFolder = payload["folder"]; self._notesMd = payload["text"]
            self.notesView.setMarkdown(payload["text"]); self.transTabs.setCurrentIndex(1)
            from pathlib import Path as _P
            pdf = _P(payload["folder"]) / "notes.pdf"
            if notes_prompts.save_pdf(payload["text"], pdf):                 # a printable copy next to notes.md
                self.transStatus.setText(f"Notes saved: notes.md and notes.pdf in {payload['folder']}")
        elif kind == "transcribe_done":
            self.transStatus.setText(f"Done: {payload['words']} words, {payload['minutes']:.0f} minute(s). Saved in {payload['folder']}")
            self._transFolder = payload["folder"]

    def _place_window(self, avail) -> None:
        """First start (or a remembered spot that is no longer on any screen, e.g. a monitor was unplugged): centre on the screen.  Otherwise: where it was."""
        from PySide6.QtCore import QRect
        x, y = self.s.window_x, self.s.window_y
        if x != -32768 and y != -32768:
            frame = QRect(x, y, self.width(), self.height())
            for scr in QApplication.screens():
                inter = scr.availableGeometry().intersected(frame)
                if inter.width() >= 160 and inter.height() >= 100 and scr.availableGeometry().contains(QPoint(x + 60, y + 15)):
                    self.move(x, y)
                    return
        scr = QApplication.screenAt(QCursor.pos()) or QApplication.primaryScreen()
        g = scr.availableGeometry() if scr else avail
        if g:
            self.move(g.x() + max(0, (g.width() - self.width()) // 2), g.y() + max(0, (g.height() - self.height()) // 2))

    def _open_notes_pdf(self):
        from pathlib import Path as _P
        folder = getattr(self, "_transFolder", "")
        if not folder or not getattr(self, "_notesMd", ""):
            self.transStatus.setText("There are no notes yet - record or open a recording, then \u201cMake notes\u201d.")
            return
        pdf = _P(folder) / "notes.pdf"
        if not pdf.exists() and not notes_prompts.save_pdf(self._notesMd, pdf):     # (notes made before PDFs existed: make it now)
            self.transStatus.setText("Couldn't write the notes PDF.")
            return
        try:
            _open_path(str(pdf))
        except OSError as e:
            self.transStatus.setText(f"Couldn't open the PDF: {e}")

    def show_window(self) -> None:
        """Bring the window up: filling the screen in the compact layout (a small touch screen), as it was left otherwise.  Some window
        managers (GNOME on a Jetson) ignore "maximized" when it is asked for before the window is on screen, so it is asked again once
        the window is showing."""
        if not self.compact:
            self.showNormal()
            return
        self.show(); self.raise_(); self.activateWindow()
        for ms in (200, 1000):
            QTimer.singleShot(ms, lambda: None if self.isMaximized() or not self.isVisible() else self.showMaximized())

    def _remember_size(self):
        if not self.isMaximized() and not self.isMinimized():
            self.s.window_w, self.s.window_h = self.width(), self.height()
            self.s.window_x, self.s.window_y = self.x(), self.y()
            try:
                self.s.save()
            except OSError:
                pass

    # ------------------------------------------------------------------ settings tab --------
    def _settings_tab(self):
        w = QWidget(); v = QVBoxLayout(w)
        asr = QGroupBox("Speech recognition"); f = QFormLayout(asr)
        self.stModel = QComboBox()
        for k, d in MODELS.items():
            self.stModel.addItem(d, k)
        self.stModel.setCurrentIndex(max(0, self.stModel.findData(self.s.asr_model)))
        self.stPrec = QComboBox(); self.stPrec.addItem("int8 - fastest, ~same accuracy", "int8")
        self.stPrec.addItem("fp32 - max accuracy (larger download, slower)", "fp32")
        self.stPrec.setCurrentIndex(max(0, self.stPrec.findData(self.s.asr_precision)))
        f.addRow("Model", self.stModel); f.addRow("Precision", self.stPrec)
        v.addWidget(asr)

        rec = QGroupBox("Recording"); f2 = QFormLayout(rec)
        self.hkTrans = HotkeyEdit(self.bridge, "transcribe", self.s.transcribe_hotkey)
        self.hkMic = HotkeyEdit(self.bridge, "mic", self.s.mic_hotkey)
        self.stTransMax = QSpinBox(); self.stTransMax.setRange(0, 720); self.stTransMax.setSuffix(" min"); self.stTransMax.setSpecialValueText("no limit")
        self.stTransMax.setValue(self.s.transcribe_max_min)
        self.stTransKeep = QComboBox()
        self.stTransKeep.addItem("Audio, transcript and notes", "all")
        self.stTransKeep.addItem("Transcript and notes (no audio)", "text")
        self.stTransKeep.addItem("Notes only", "notes")
        self.stTransKeep.setCurrentIndex(self.stTransKeep.findData(
            "all" if self.s.transcribe_keep_audio else "text" if self.s.transcribe_keep_transcript else "notes"))
        self.stTransKeep.setToolTip("Notes only: the transcript is deleted once the notes are written - never before, so if the notes can't be "
                                    "written (the LLM is off, say) the transcript is kept.")
        self.stTransPc = QCheckBox("Also record the computer's sound (the other people on a video or phone call - speakers or headset)")
        self.stTransPc.setChecked(self.s.transcribe_pc_audio)
        self.stTransSep = QCheckBox("Transcribe my voice and the computer's sound separately (so talking over a video or caller isn't lost)")
        self.stTransSep.setChecked(self.s.transcribe_separate)
        self.stTransSep.setToolTip("When you and the computer's sound talk at the same time, each is recognised on its own and the two are "
                                   "merged in time order. Costs a second recognition pass only while both have sound; if the computer falls "
                                   "behind it goes back to one pass by itself.")
        self.stTransPc.toggled.connect(self.stTransSep.setEnabled); self.stTransSep.setEnabled(self.s.transcribe_pc_audio)
        self.stTransLabel = QCheckBox("Work out who is speaking (analysed while you record, so it is ready almost as soon as you stop)"); self.stTransLabel.setChecked(self.s.transcribe_label_speakers)
        self.stTransMethod = QComboBox()
        self.stTransMethod.addItem("Speaker detection: better (neural networks; more accurate)", "better")
        self.stTransMethod.addItem("Speaker detection: basic (built in, faster, less accurate)", "basic")
        self.stTransMethod.setCurrentIndex(max(0, self.stTransMethod.findData(self.s.transcribe_speaker_method)))
        self.stTransNotes = QCheckBox("Write notes (bullet points and a summary) when a recording stops - needs the LLM switched on"); self.stTransNotes.setChecked(self.s.transcribe_auto_notes)
        self.stMicChan = QComboBox(); self._fill_mic_channels()
        self.stSaveTo = QLineEdit(); self.stSaveTo.setReadOnly(True); self._show_save_to(self.s.recordings_dir)
        self.stSaveTo.setToolTip("New recordings are saved here, one folder each (audio, transcript, notes). Choose a OneDrive or Box folder "
                                 "to reach them from other computers. Recordings you already have stay where they are.")
        btnSaveTo = QPushButton("Choose..."); btnSaveTo.clicked.connect(self._choose_save_to)
        btnSaveDef = QPushButton("Default"); btnSaveDef.setToolTip("Save recordings in Transcriber's own folder again")
        btnSaveDef.clicked.connect(lambda: self._show_save_to(""))
        saveRow = QHBoxLayout(); saveRow.addWidget(self.stSaveTo, 1); saveRow.addWidget(btnSaveTo); saveRow.addWidget(btnSaveDef)
        if IS_WINDOWS:
            f2.addRow("Start / stop recording", self.hkTrans); f2.addRow("Microphone ON / OFF (hard switch)", self.hkMic)
        else:                                                          # (global hotkeys need root on Linux and don't work under Wayland)
            self.hkTrans.hide(); self.hkMic.hide()
            nohk = QLabel("Keyboard shortcuts aren't available on Linux - use the buttons or the tray icon. (You can also add a shortcut in "
                          "your desktop's keyboard settings that runs: transcriber)")
            nohk.setObjectName("hint"); nohk.setWordWrap(True); f2.addRow(nohk)
        f2.addRow("Microphone channel", self.stMicChan)
        f2.addRow("Save recordings to", saveRow)
        f2.addRow("Recording stops by itself after", self.stTransMax); f2.addRow("Keep after each recording", self.stTransKeep); f2.addRow("", self.stTransPc); f2.addRow("", self.stTransSep)
        f2.addRow("", self.stTransLabel); f2.addRow("", self.stTransMethod); f2.addRow("", self.stTransNotes)     # (the number of speakers is on the Transcribe tab)
        v.addWidget(rec)

        ll = QGroupBox("Notes LLM (Ollama)"); f3 = QFormLayout(ll)
        self.stLlmOn = QCheckBox("Use the LLM to write notes (bullet points and a summary) from a transcript"); self.stLlmOn.setChecked(self.s.llm_enabled)
        from .llm import MODEL_CHOICES, recommend_llm
        _rec, _why = recommend_llm()
        self.stLlmUrl = QLineEdit(self.s.llm_url); self.stLlmModel = QLineEdit(self.s.llm_model)
        self.stLlmModel.setPlaceholderText(f"automatic ({_rec})")
        self.stLlmModel.setToolTip("Leave empty to use the model recommended for this PC, or type any model name that Ollama has.")
        self.stLlmPick = QComboBox(); self.stLlmPick.addItem("Suggested models...", "")
        for _m, _d in MODEL_CHOICES:
            self.stLlmPick.addItem(f"{_m} - {_d}" + ("   (recommended for this PC)" if _m == _rec else ""), _m)
        self.stLlmPick.activated.connect(lambda _i: self.stLlmModel.setText(self.stLlmPick.currentData() or self.stLlmModel.text()))
        self.llmRecommend = QLabel(f"Recommended for this PC: <b>{_rec}</b> - {_why}."); self.llmRecommend.setObjectName("hint"); self.llmRecommend.setTextFormat(Qt.RichText)
        bt = QPushButton("Test connection"); bt.clicked.connect(self._test_llm)
        self.btnLlmSetup = QPushButton("Set up the AI (one click)..."); self.btnLlmSetup.setObjectName("primary"); self.btnLlmSetup.clicked.connect(self._setup_llm)
        self.btnLlmSetup.setToolTip("Gets everything working in one go: uses the Ollama on this PC - or, if there is none, downloads Transcriber's own copy "
                                    "(only the parts this PC needs) - then downloads the model if it's missing and runs a test." if IS_WINDOWS else
                                    "Starts Ollama if needed, downloads the model if it's missing (a couple of GB) and runs a test.")
        self.llmStatus = QLabel(""); self.llmStatus.setObjectName("hint"); self.llmStatus.setWordWrap(True)
        self.aiEngine = QLabel(""); self.aiEngine.setObjectName("hint"); self.aiEngine.setWordWrap(True)
        self.btnAiRemove = QPushButton("Remove Transcriber's AI engine..."); self.btnAiRemove.clicked.connect(self._remove_ai)
        self.btnAiRemove.setToolTip("Deletes Transcriber's own copy of Ollama and the models it downloaded, to free the disk space. Set up the AI brings it back.")
        f3.addRow("", self.stLlmOn); f3.addRow("", self.btnLlmSetup); f3.addRow("", self.llmStatus)
        f3.addRow("Server URL", self.stLlmUrl); f3.addRow("Model", self.stLlmModel); f3.addRow("", self.stLlmPick); f3.addRow("", self.llmRecommend)
        f3.addRow("", bt); f3.addRow("", self.aiEngine); f3.addRow("", self.btnAiRemove)
        self._ai_cancel = None
        self._show_ai_engine()
        v.addWidget(ll)

        npg = QGroupBox("Notes prompts"); nf = QVBoxLayout(npg)
        hint = QLabel("These are the instructions the LLM gets when it writes meeting notes. Edit them to change the style, language or detail "
                      "(for example: shorter bullets, notes in another language, a different layout, or a focus on action items). "
                      "Reset puts the original back. The transcript text itself is added after your prompt automatically.")
        hint.setObjectName("hint"); hint.setWordWrap(True); nf.addWidget(hint)
        self._notePromptEdits = {}
        defaults = {"bullets": notes_prompts.SYS_SECTION, "merge": notes_prompts.SYS_MERGE, "summary": notes_prompts.SYS_FINAL}
        for key, title, tip in (
                ("bullets", "Bullet points - applied to each part of the conversation",
                 "Turns each ~3000-character section of the transcript into bullet points. Keep the instruction to output only bullet points."),
                ("summary", "Summary - the final write-up (summary, key points, decisions, action items, open questions)",
                 "Writes the final notes from all the bullet points. If you change the layout, say exactly which headings you want."),
                ("merge", "Combining - joins the bullet points of long recordings (advanced)",
                 "Only used when the bullet points of a long recording don't fit in one request.")):
            row = QHBoxLayout(); lab = QLabel(title); lab.setToolTip(tip); row.addWidget(lab, 1)
            rb = QPushButton("Reset"); rb.setToolTip("Put the original prompt back"); row.addWidget(rb); nf.addLayout(row)
            ed = QPlainTextEdit(); ed.setFixedHeight(120); ed.setToolTip(tip); ed.setAccessibleName(title)
            cur = getattr(self.s, "notes_prompt_" + key).strip()
            ed.setPlainText(cur or defaults[key])
            rb.clicked.connect(lambda _=False, e=ed, d=defaults[key]: e.setPlainText(d))
            nf.addWidget(ed)
            self._notePromptEdits[key] = (ed, defaults[key])
        v.addWidget(npg)

        vm = QGroupBox("Your voice (so the speaker labels can call you \u201cYou\u201d)"); vf = QVBoxLayout(vm)
        self.vmStatus = QLabel(""); self.vmStatus.setObjectName("hint"); self.vmStatus.setWordWrap(True)
        vb = FlowLayout(8)
        self.btnVoiceTrain = QPushButton("Train my voice..."); self.btnVoiceAdd = QPushButton("Add more samples..."); self.btnVoiceDel = QPushButton("Delete this profile")
        self.btnVoiceTrain.setToolTip("Record a fresh profile for the current microphone (use when you change microphone, room or voice).")
        self.btnVoiceAdd.setToolTip("Add samples to the existing profile (use in a new place, or if you are often not recognised).")
        self.btnVoiceTrain.clicked.connect(lambda: self.voiceDlg.open_for(True))
        self.btnVoiceAdd.clicked.connect(lambda: self.voiceDlg.open_for(False))
        self.btnVoiceDel.clicked.connect(self._voice_delete)
        for vbtn in (self.btnVoiceTrain, self.btnVoiceAdd, self.btnVoiceDel):
            vb.addWidget(vbtn)
        vf.addWidget(self.vmStatus); vf.addLayout(vb)
        v.addWidget(vm)
        self._refresh_voice()

        from . import autostart
        self.stAutostart = QCheckBox("Start Transcriber when Windows starts (it opens quietly in the system tray)")
        self.stAutostart.setChecked(autostart.is_enabled())
        if not autostart.available():
            self.stAutostart.setEnabled(False)
            self.stAutostart.setToolTip("Only available in the installed program (not when Transcriber is run from the source folder).")
        v.addWidget(self.stAutostart)
        lay = QHBoxLayout(); lay.addWidget(QLabel("Layout"))
        self.stLayout = QComboBox()
        self.stLayout.addItem("Automatic (compact on small screens)", "auto")
        self.stLayout.addItem("Compact - small touch screens (big buttons, transcript beside them)", "compact")
        self.stLayout.addItem("Normal", "normal")
        self.stLayout.setCurrentIndex(max(0, self.stLayout.findData(getattr(self.s, "layout", "auto"))))
        self.stLayout.setToolTip("Takes effect the next time Transcriber starts.")
        lay.addWidget(self.stLayout, 1); v.addLayout(lay)
        self.btnDiag = QPushButton("Copy diagnostics"); self.btnDiag.setToolTip("Collects what Transcriber can see about your microphone and setup (no audio, no text) and copies it - paste it into a message when asking for help.")
        self.btnDiag.clicked.connect(self._copy_diagnostics)
        self.btnApply = QPushButton("Save settings"); self.btnApply.setObjectName("primary"); self.btnApply.clicked.connect(self._apply_settings)
        v.addStretch(1)
        return w

    def _refresh_voice(self):
        have = self.engine.voice.profile(self.s.mic_device) is not None
        self.vmStatus.setText(self.engine.voice.describe(self.s.mic_device))
        self.btnVoiceAdd.setEnabled(have)
        self.btnVoiceDel.setEnabled(have)

    def _show_save_to(self, folder: str):
        """Show the "Save recordings to" folder ("" = the default one, shown by its real path)."""
        from .transcribe import TRANSCRIPTS_DIR
        self._saveTo = folder
        self.stSaveTo.setText(folder or f"{TRANSCRIPTS_DIR}  (default)")
        self.stSaveTo.setCursorPosition(0)

    def _choose_save_to(self):
        from .transcribe import recordings_dir
        f = QFileDialog.getExistingDirectory(self, "Save recordings to", self._saveTo or str(recordings_dir()))
        if f:
            from pathlib import Path
            from .transcribe import TRANSCRIPTS_DIR
            self._show_save_to("" if Path(f) == TRANSCRIPTS_DIR else os.path.normpath(f))

    def _apply_settings(self):
        s = self.s
        reload = (s.asr_model, s.asr_precision) != (self.stModel.currentData(), self.stPrec.currentData())
        s.asr_model, s.asr_precision = self.stModel.currentData(), self.stPrec.currentData()
        s.transcribe_hotkey, s.mic_hotkey = self.hkTrans.value(), self.hkMic.value()
        s.transcribe_max_min = self.stTransMax.value()
        keep = self.stTransKeep.currentData()
        s.transcribe_keep_audio, s.transcribe_keep_transcript = keep == "all", keep != "notes"
        s.transcribe_pc_audio = self.stTransPc.isChecked()
        s.transcribe_separate = self.stTransSep.isChecked()
        s.recordings_dir = self._saveTo
        mic, ch = s.mic_device or "", self.stMicChan.currentData()
        mic_changed = ch is not None and int(s.mic_channel.get(mic, -1)) != ch
        if mic_changed:
            if ch < 0:
                s.mic_channel.pop(mic, None)
            else:
                s.mic_channel[mic] = int(ch)
            s.mic_plan.pop(mic, None)                                                   # (its ways of opening it are counted afresh)
        layout_changed = s.layout != self.stLayout.currentData()
        s.layout = self.stLayout.currentData()
        s.transcribe_label_speakers, s.transcribe_auto_notes = self.stTransLabel.isChecked(), self.stTransNotes.isChecked()
        s.transcribe_speaker_method = self.stTransMethod.currentData()
        for key, (ed, default) in self._notePromptEdits.items():                       # an unchanged prompt is stored as "" so future improvements to the built-in one apply
            txt = ed.toPlainText().strip()
            setattr(s, "notes_prompt_" + key, "" if (not txt or txt == default.strip()) else txt)
        s.llm_enabled, s.llm_url, s.llm_model = self.stLlmOn.isChecked(), self.stLlmUrl.text().strip(), self.stLlmModel.text().strip()
        from . import autostart
        if autostart.available() and self.stAutostart.isChecked() != autostart.is_enabled():
            autostart.set_enabled(self.stAutostart.isChecked())
        try:
            s.save()
            saved, err = True, ""
        except OSError as e:
            saved, err = False, str(e)
        self.apply_hotkeys()
        if not self._transcribing:
            self.transStatus.setText(_start_hint(s))
        if reload:
            self.reload_models()
        if mic_changed and not self._transcribing:
            self.engine.start_mic()                                                     # (while recording: from the next time the microphone opens)
        if saved:
            self._flash_apply("\u2713 Saved", "#22c55e")
            self.statusLabel.setText("Settings saved and applied" + (" - the new layout appears when Transcriber next starts" if layout_changed else ""))
        else:
            self._flash_apply("Couldn't save", "#ef4444", 3500)
            self.statusLabel.setText(f"Settings applied, but they could not be saved to disk: {err}")

    # ------------------------------------------------------------------ events -----------
    def set_state(self, text: str, color: str):
        self.stateLabel.setText(text)
        self.dot.setStyleSheet(f"color:{color}; font-size:16pt;")

    def on_event(self, kind: str, payload):
        if kind == "level":
            self.meter.set_rms(payload)
        elif kind == "status":
            self.statusLabel.setText(str(payload))
            if not self._ready and str(payload).startswith(("Downloading the speech model", "Starting the speech-model", "Loading the speech model")):
                import re as _re
                m = _re.search(r"\((\d+)%\)", str(payload))
                self.set_state(f"Downloading model {m.group(1)}%" if m else ("Loading model..." if str(payload).startswith("Loading") else "Starting download..."), "#fbbf24")
            if payload == "Ready":
                self._refresh_state()
        elif kind == "models_ready":
            self._ready = True
            self._refresh_state()
        elif kind == "mic_muted":
            self._style_mic_button(bool(payload))
            if payload:
                self.meter.set_rms(0.0)
            self._refresh_state()
        elif kind.startswith("transcribe_"):
            self._transcribe_event(kind, payload)
        elif kind == "mics_changed":
            self.refresh_mics()
        elif kind == "mic":
            self.statusLabel.setText(f"Microphone: {payload}")
            self._refresh_voice()
        elif kind == "error":
            self.statusLabel.setText(f"\u26a0 {payload}")
        elif kind == "diag_ready":
            QApplication.clipboard().setText(str(payload))
            self.btnDiag.setEnabled(True)
            self.statusLabel.setText("Diagnostics copied to the clipboard - paste them into your message.")
        elif kind == "llm_progress":
            self.llmStatus.setText(str(payload))
            if self.isVisible() and self.tabs.currentIndex() != self.tabs.count() - 1:
                self.statusLabel.setText(str(payload))
        elif kind == "llm_done":
            ok, msg = payload
            self._ai_cancel = None
            self.btnLlmSetup.setText("Set up the AI (one click)...")
            self.llmStatus.setText(("\u2705 " if ok else "\u26a0 ") + msg)
            self.statusLabel.setText(("\u2705 " if ok else "\u26a0 ") + msg)
            self._show_ai_engine()
            if ok and not self.s.llm_enabled:
                self.stLlmOn.setChecked(True)
                self.s.llm_enabled = True
                self.s.save()
        elif kind == "ai_offer" and payload == "gpu":
            if self.s.ai_gpu_offered:
                return
            self.s.ai_gpu_offered = True
            self.s.save()
            box = QMessageBox(QMessageBox.Question, "Use your graphics card for the AI?", self._ai_download_question()
                              + "<br><br>(You can also do this later with 'Set up the AI' in Settings.)", QMessageBox.Yes | QMessageBox.No, self)
            box.setTextFormat(Qt.RichText)
            if box.exec() == QMessageBox.Yes:
                self._setup_llm(asked=True)
        elif kind == "ai_offer":
            if self.s.ai_setup_offered:
                return
            self.s.ai_setup_offered = True
            self.s.save()
            box = QMessageBox(QMessageBox.Question, "Set up the AI?", "Transcriber can write meeting notes (bullet points and a summary) "
                              "with a local AI. This PC doesn't have it yet.<br><br>" + self._ai_download_question()
                              + "<br><br>(Without it, Transcriber still records and transcribes. You can set the AI up any time in Settings.)",
                              QMessageBox.Yes | QMessageBox.No, self)
            box.setTextFormat(Qt.RichText)
            if box.exec() == QMessageBox.Yes:
                self._setup_llm(asked=True)
        elif kind == "llm_test":
            QMessageBox.information(self, "LLM", str(payload))

    def _refresh_state(self):
        self._refresh_tray()
        if self.engine.mic_muted:
            self.set_state("Microphone OFF (hard switch)", "#ef4444")
        elif not self._ready:
            self.set_state("Loading model...", "#fbbf24")
        elif self._transcribing:
            self.set_state("Recording", "#a855f7")
        else:
            self.set_state("Ready", "#4ade80")

    def _refresh_tray(self):
        """Tray icon colour = state: red microphone off, purple recording, amber loading, green ready."""
        if self.engine.mic_muted:
            color, tip, word = "#ef4444", f"{APP_NAME} - microphone OFF", "microphone off"
        elif getattr(self, "_transcribing", False):
            color, tip, word = "#a855f7", f"{APP_NAME} - recording", "recording"
        elif not self._ready:
            color, tip, word = "#fbbf24", f"{APP_NAME} - loading...", "loading"
        else:
            color, tip, word = "#22c55e", f"{APP_NAME} - ready to record", "ready"
        if color not in self._tray_icons:
            self._tray_icons[color] = _icon(color)
        self.tray.setIcon(self._tray_icons[color]); self.tray.setToolTip(tip)
        self.setWindowIcon(self._tray_icons[color])
        QApplication.setWindowIcon(self._tray_icons[color])
        self.setWindowTitle(f"{APP_NAME} {__version__} - {word}")                # also visible on the taskbar button

    def closeEvent(self, ev):
        self._remember_size()
        if self.tray.isVisible() and QSystemTrayIcon.isSystemTrayAvailable():      # (some Linux desktops have no tray: then closing quits)
            ev.ignore(); self.hide()
            self.tray.showMessage(APP_NAME, "Still running in the tray.", QSystemTrayIcon.Information, 1500)
        else:
            self.quit()

    def show_about(self):
        if not hasattr(self, "_about"):
            self._about = AboutDialog(self)
        self._about.show(); self._about.raise_(); self._about.activateWindow()

    def quit(self):
        self.engine.stop()
        QApplication.quit()
