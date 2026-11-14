"""Better speaker detection: WHERE the speaker changes, from the pyannote segmentation 3.0 network.

The network marks, frame by frame (every 17 ms), which of up to three voices is speaking in a 10-second window - so speaker changes without
a pause, quick interjections and overlapping speech are found.  Our own voice model (voicematch) then measures each stretch and
diarize.group_windows groups them into speakers.

It runs through ONNX Runtime like the other models.  (It used to run through sherpa-onnx's all-in-one diarization, which also measured
every voice with its own copy of the voice model - work that was thrown away - and held Python's interpreter lock for up to 8 s at a time:
the microphone and the window froze, and audio was lost while a recording was being analysed.  This is about 5x faster and never blocks.)

The model file (about 7 MB, an ONNX export of pyannote segmentation 3.0 published by the sherpa-onnx project) ships with Transcriber or
is downloaded once.  If anything is missing the caller falls back to the built-in method in diarize.py."""
from __future__ import annotations

import os
import tarfile
import threading
import urllib.request
from itertools import permutations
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

RATE = 16000
WINDOW = 160000                    # the network reads 10 s at a time (model metadata: window_size)
STEP = RATE                        # a new window every second: every moment is judged by ~10 windows and their verdicts are averaged
FRAME_SHIFT, FIELD = 270, 991      # one output frame per 270 samples, each looking at 991 samples (model metadata)
MIN_ON, MIN_OFF = 0.3, 0.5         # drop a voice heard for less than 0.3 s; join pauses of one voice shorter than 0.5 s
BATCH = 16
# the network's 7 outputs ("powerset"): nobody, one of the three voices, or two of them at once
POWERSET = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=bool)

_sessions: dict = {}
_lock = threading.Lock()


def available() -> bool:
    try:
        import onnxruntime  # noqa: F401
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


def _session(path: str, threads: int):
    with _lock:
        sess = _sessions.get((path, threads))
        if sess is None:
            import onnxruntime as ort
            from .asr import session_options
            sess = _sessions[(path, threads)] = ort.InferenceSession(path, session_options(threads), providers=["CPUExecutionProvider"])
        return sess


def activity(audio: np.ndarray, sess, progress: Callable[[str], None] | None = None) -> tuple[list[int], np.ndarray]:
    """(window starts in samples, [windows x frames x 3] who is speaking) for 16 kHz mono float32 audio."""
    n = len(audio)
    starts = list(range(0, max(0, n - WINDOW) + STEP, STEP))
    name = sess.get_inputs()[0].name
    out = []
    for i in range(0, len(starts), BATCH):
        batch = np.zeros((len(starts[i:i + BATCH]), 1, WINDOW), dtype=np.float32)
        for k, s in enumerate(starts[i:i + BATCH]):
            piece = audio[s:s + WINDOW]
            batch[k, 0, :len(piece)] = piece
        logits = sess.run(None, {name: batch})[0]                                   # (ONNX Runtime lets the microphone and the window run meanwhile)
        out.append(POWERSET[logits.argmax(axis=-1)])
        if progress:
            progress(f"Working out who is speaking: {min(99, (i + BATCH) * 100 // len(starts))}%")
    return starts, np.concatenate(out) if out else np.zeros((0, 0, 3), dtype=bool)


def _match(score: np.ndarray) -> list[int | None]:
    """score[j, k] = how much this window's voice j agrees with candidate voice k (where both heard speech).  Each of the window's voices
    gets the candidate it agrees with most (each used once), or None when it agrees with none (a voice not heard before)."""
    n, k = score.shape
    if k == 0:
        return [None] * n
    best, best_total = None, -1.0
    for p in permutations(range(k + n), n):                                         # (indexes >= k: "a new voice")
        total = sum(score[j, c] for j, c in enumerate(p) if c < k)
        if total > best_total:
            best, best_total = p, total
    return [c if c < k and score[j, c] > 0 else None for j, c in enumerate(best)]


class _Voice:
    """One voice's summed, weighted verdicts, kept only from the frame it was first heard (so a long recording doesn't need a full-length
    array for every voice)."""

    def __init__(self, g0: int):
        self.g0, self.end, self.sum = g0, g0, np.zeros(4096)

    def add(self, g: int, values: np.ndarray) -> None:
        need = g + len(values) - self.g0
        if need > len(self.sum):
            self.sum = np.concatenate((self.sum, np.zeros(max(need, 2 * len(self.sum)) - len(self.sum))))
        self.sum[g - self.g0:need] += values
        self.end = max(self.end, g + len(values))

    def get(self, g: int, n: int) -> np.ndarray:
        out = np.zeros(n)
        a, b = max(g, self.g0), min(g + n, self.end)
        if b > a:
            out[a - g:b - g] = self.sum[a - self.g0:b - self.g0]
        return out


def to_segments(starts: list[int], act: np.ndarray, length: int) -> list[tuple[float, float, int]]:
    """[(start s, end s, voice number)] from the network's frames.  The windows overlap (one every second, 10 s long): each window's three
    voices are matched to the voices heard in the frames it shares with earlier windows, then every frame's verdicts are averaged over the
    windows that saw it (the middle of a window counts most - the network is surest there), and a voice speaks where at least half the
    verdicts say so."""
    if not starts:
        return []
    frames = act.shape[1]
    total = int(np.ceil(length / FRAME_SHIFT)) + frames
    weight = np.hamming(frames)
    count = np.zeros(total)                                                         # sum of the window weights covering each frame
    voices: list[_Voice] = []
    for w, s in enumerate(starts):
        g = int(round(s / FRAME_SHIFT))                                             # this window's first frame on the whole recording
        cnt = count[g:g + frames]
        seen = cnt > 0
        cands = [k for k, v in enumerate(voices) if v.end > g]                      # (only voices still heard where this window starts)
        score = np.zeros((3, len(cands)))
        for c, k in enumerate(cands):
            prob = np.where(seen, voices[k].get(g, frames) / np.maximum(cnt, 1e-9), 0.0)
            score[:, c] = (act[w].T * prob).sum(axis=1)
        m = [cands[c] if c is not None else None for c in _match(score)]
        for j in range(3):
            if not act[w, :, j].any() and m[j] is None:
                continue
            if m[j] is None:
                voices.append(_Voice(g)); m[j] = len(voices) - 1
            voices[m[j]].add(g, weight * act[w, :, j])
        count[g:g + frames] += weight
    half = FRAME_SHIFT / RATE / 2
    segs = []
    for tr, v in enumerate(voices):
        n = v.end - v.g0
        p = v.sum[:n] / np.maximum(count[v.g0:v.end], 1e-9)
        t = ((v.g0 + np.arange(n)) * FRAME_SHIFT + FIELD // 2) / RATE              # each frame's time on the whole recording
        on = (p >= 0.5) & (t < length / RATE)
        if not on.any():
            continue
        edges = np.flatnonzero(np.diff(np.concatenate(([0], on.view(np.int8), [0]))))
        runs = [[max(0.0, t[a] - half), min(length / RATE, t[b - 1] + half)] for a, b in zip(edges[::2], edges[1::2])]
        merged = [runs[0]]
        for a, b in runs[1:]:
            if a - merged[-1][1] < MIN_OFF:
                merged[-1][1] = b
            else:
                merged.append([a, b])
        segs += [(a, b, tr) for a, b in merged if b - a >= MIN_ON]
    segs.sort()
    ids: dict[int, int] = {}
    return [(float(a), float(b), ids.setdefault(tr, len(ids))) for a, b, tr in segs]


def segments(audio: np.ndarray, n_speakers: int = 0, progress: Callable[[str], None] | None = None,
             models_dir: Path | None = None, threads: int = 4) -> list[tuple[float, float, int]]:
    """[(start s, end s, voice number)] for 16 kHz mono float32 audio, sorted by start time.  The voice numbers only keep a turn together
    across the network's windows - the same person can get several numbers; diarize.group_windows decides who is who (and uses
    n_speakers, which isn't needed here).  Raises RuntimeError if unavailable."""
    if not available():
        raise RuntimeError("ONNX Runtime isn't installed")
    seg, _emb = ensure_models(progress or (lambda _t: None), models_dir)
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    starts, act = activity(audio, _session(seg, threads), progress)
    return to_segments(starts, act, len(audio))
