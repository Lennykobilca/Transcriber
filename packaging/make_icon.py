"""Regenerates assets/transcriber.ico and assets/transcriber.png from the same microphone drawing the app uses for its window / tray icon."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtGui import QGuiApplication

from transcriber.ui import _icon

app = QGuiApplication([])
pm = _icon("#4f7cff").pixmap(256, 256)
png = os.path.join(ROOT, "assets", "transcriber.png")
pm.save(png)
Image.open(png).save(os.path.join(ROOT, "assets", "transcriber.ico"), sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
print("icon written")
