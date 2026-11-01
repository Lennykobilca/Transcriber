"""Files that ship inside Transcriber's own folder (so they need no download and cannot disappear from the internet).

Built into packaging/bundled/ and copied into the program folder as "bundled/" by PyInstaller:
    models/silero_vad.onnx                     voice-activity detection (used to train your voice profile)
    models/voxceleb_resnet34_LM.onnx           your voice profile (so the speaker labels can call you "You")
    models/wespeaker_en_voxceleb_resnet34_LM.onnx and models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx     speaker detection
Everything falls back to a download when a file is not there (for example when running from the source folder)."""
from __future__ import annotations

import sys
from pathlib import Path


def root() -> Path | None:
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "bundled"
    else:
        base = Path(__file__).resolve().parent.parent / "packaging" / "bundled"
    return base if base.is_dir() else None


def path(*parts: str) -> Path | None:
    """The bundled file / folder, or None when this build does not include it."""
    r = root()
    if r is None:
        return None
    p = r.joinpath(*parts)
    return p if p.exists() else None
