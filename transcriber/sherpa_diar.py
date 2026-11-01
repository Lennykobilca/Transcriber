"""Better speaker detection with sherpa-onnx (https://github.com/k2-fsa/sherpa-onnx).

A pyannote neural network marks, frame by frame, who is speaking - so speaker changes without a pause, quick interjections and
overlapping speech are found - then a speaker-embedding network (WeSpeaker ResNet34) and clustering group the stretches into
speakers.  Two small models (about 7 MB + 27 MB) are downloaded once on first use; everything runs locally on the CPU.
If anything is missing (package, models, no internet) the caller falls back to the built-in method in diarize.py."""
from __future__ import annotations

import os
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np

from .config import APP_DIR

MODELS_DIR = APP_DIR / "models"
BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
SEG_URL = BASE + "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
EMB_URL = BASE + "speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx"     # ("recongition" is how the project spells its release tag)
SEG_FILE = "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"
EMB_FILE = "wespeaker_en_voxceleb_resnet34_LM.onnx"
THRESHOLD = 0.5                    # clustering: how different two voices must be to count as different speakers (higher = fewer speakers)


def available() -> bool:
    try:
        import sherpa_onnx  # noqa: F401
        return True
    except Exception:                                                              # noqa: BLE001
        return False


def _download(url: str, dest: Path, say: Callable[[str], None], what: str) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total, done = int(r.headers.get("Content-Length") or 0), 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b); done += len(b)
            if total:
                say(f"Downloading {what}: {done * 100 // total}% (one time only)")
    os.replace(tmp, dest)


def ensure_models(say: Callable[[str], None] = lambda _t: None, models_dir: Path | None = None) -> tuple[str, str]:
    """Paths of the two model files, downloading them first when they aren't there yet.  Raises RuntimeError on failure."""
    if models_dir is None:
        from . import bundled
        seg0, emb0 = bundled.path("models", *SEG_FILE.split("/")), bundled.path("models", EMB_FILE)
        if seg0 is not None and emb0 is not None:                                   # shipped with Transcriber: no download
            return str(seg0), str(emb0)
    d = models_dir or MODELS_DIR
    d.mkdir(parents=True, exist_ok=True)
    seg, emb = d / SEG_FILE, d / EMB_FILE
    try:
        if not seg.exists():
            arc = d / "segmentation.tar.bz2"
            _download(SEG_URL, arc, say, "the speaker-segmentation model")
            with tarfile.open(arc) as t:
                t.extractall(d, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(d)
            arc.unlink(missing_ok=True)
        if not emb.exists():
            _download(EMB_URL, emb, say, "the speaker-voice model")
    except Exception as e:                                                          # noqa: BLE001
        raise RuntimeError(f"couldn't download the speaker models ({e})") from e
    if not (seg.exists() and emb.exists()):
        raise RuntimeError("the speaker models are incomplete")
    return str(seg), str(emb)


def segments(audio: np.ndarray, n_speakers: int = 0, progress: Callable[[str], None] | None = None,
             models_dir: Path | None = None, threads: int = 4) -> list[tuple[float, float, int]]:
    """[(start s, end s, speaker number from 0)] for 16 kHz mono float32 audio, sorted by start time.  Raises RuntimeError if unavailable."""
    if not available():
        raise RuntimeError("the sherpa-onnx package isn't installed")
    import sherpa_onnx as so
    say = progress or (lambda _t: None)
    seg, emb = ensure_models(say, models_dir)
    cfg = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=seg), num_threads=threads),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=emb, num_threads=threads),
        clustering=so.FastClusteringConfig(num_clusters=n_speakers if n_speakers > 0 else -1, threshold=THRESHOLD),
        min_duration_on=0.3, min_duration_off=0.5)
    if not cfg.validate():
        raise RuntimeError("the speaker models couldn't be set up")
    sd = so.OfflineSpeakerDiarization(cfg)

    def cb(done: int, total: int) -> int:
        say(f"Working out who is speaking: {done * 100 // max(1, total)}%")
        return 0
    result = sd.process(np.ascontiguousarray(audio, dtype=np.float32), callback=cb).sort_by_start_time()
    return [(float(s.start), float(s.end), int(s.speaker)) for s in result]
