"""Collects the models Transcriber ships inside its own folder (see transcriber/bundled.py) into packaging/bundled/models.  Safe to run
repeatedly: it only fetches what is missing.  Needs an internet connection the first time."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "packaging" / "bundled" / "models"
sys.path.insert(0, str(ROOT))


def say(t: str) -> None:
    print("[bundle]", t, flush=True)


def silero() -> None:
    dest = MODELS / "silero_vad.onnx"
    if dest.exists():
        return
    import onnx_asr
    src = Path(str(onnx_asr.load_vad("silero")._model._model_path))        # (onnx-asr downloads and caches it)
    shutil.copy2(src, dest)
    say(f"voice-activity model: {dest.stat().st_size / 1e6:.1f} MB")


def voice_model() -> None:
    from transcriber.voicematch import MODEL_FILE, MODEL_REPO
    dest = MODELS / MODEL_FILE
    if dest.exists():
        return
    from huggingface_hub import hf_hub_download
    shutil.copy2(hf_hub_download(MODEL_REPO, MODEL_FILE), dest)
    say(f"voice model: {dest.stat().st_size / 1e6:.1f} MB")


def speakers() -> None:
    from transcriber import sherpa_diar
    seg, emb = sherpa_diar.ensure_models(say, models_dir=MODELS)
    folder = Path(seg).parent
    for f in list(folder.iterdir()):                                      # only the model and its licence are needed
        if f.name not in ("model.onnx", "LICENSE"):
            f.unlink()
    say(f"speaker models: {Path(seg).stat().st_size / 1e6:.1f} + {Path(emb).stat().st_size / 1e6:.1f} MB")


def main() -> int:
    MODELS.mkdir(parents=True, exist_ok=True)
    for step in (silero, voice_model, speakers):
        try:
            step()
        except Exception as e:                                             # noqa: BLE001
            say(f"FAILED {step.__name__}: {e!r}")
            return 1
    total = sum(f.stat().st_size for f in MODELS.rglob("*") if f.is_file())
    say(f"ready: {total / 1e6:.0f} MB in {MODELS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
