# PyInstaller spec - build with:  packaging\build.bat   (or: pyinstaller packaging\Transcriber.spec --noconfirm)
import os

from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = os.path.dirname(SPECPATH)


def here(*parts):
    return os.path.join(ROOT, *parts)


datas, binaries, hiddenimports = [], [], []
for pkg in ("onnx_asr", "onnxruntime", "huggingface_hub", "sounddevice", "_sounddevice_data", "sherpa_onnx", "sherpa_onnx_core"):
    try:
        d, b, h = collect_all(pkg)
        datas += d; binaries += b; hiddenimports += h
    except Exception:
        pass
hiddenimports += collect_submodules("transcriber") + ["keyboard", "scipy.signal", "scipy.special._ufuncs_cxx", "scipy.cluster.hierarchy", "scipy.cluster.vq"]
datas += [(here("assets", "transcriber.ico"), "assets"), (here("README.md"), "."), (here("THIRD_PARTY_NOTICES.md"), ".")]
# models that ship inside the program (built by packaging/fetch_bundled.py; see transcriber/bundled.py)
if os.path.isdir(here("packaging", "bundled")):
    datas += [(here("packaging", "bundled"), "bundled")]

a = Analysis(
    [here("transcriber_app.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "matplotlib", "IPython", "pytest", "PIL", "comtypes", "pyperclip", "pyaudiowpatch",
              "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick", "PySide6.QtWebChannel", "PySide6.QtPdf", "PySide6.QtPdfWidgets",
              "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuickWidgets", "PySide6.QtQuick3D", "PySide6.Qt3DCore", "PySide6.QtCharts",
              "PySide6.QtDataVisualization", "PySide6.QtMultimedia", "PySide6.QtBluetooth", "PySide6.QtSql", "PySide6.QtTest",
              "PySide6.QtDesigner", "PySide6.QtHelp", "PySide6.QtLocation", "PySide6.QtPositioning", "PySide6.QtSensors", "PySide6.QtSerialPort"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="Transcriber",
    console=False,                      # no black console window
    icon=here("assets", "transcriber.ico"),
    disable_windowed_traceback=False,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="Transcriber")
