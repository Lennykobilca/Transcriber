"""Voice matching: only accept speech that sounds like YOU.

A small speaker-embedding network (WeSpeaker ResNet34, ~26 MB, ONNX, downloaded once on first use) turns a stretch of speech into a
256-number "voiceprint".  Enrolment stores a handful of your voiceprints per microphone; at run time every phrase is compared with
them (cosine similarity) and dropped when it doesn't match well enough - so a video, a podcast or someone else in the room can't
type text or run commands.
"""
from __future__ import annotations

import json
import threading
import time

import numpy as np

from .config import APP_DIR

RATE = 16000
PRINTS_FILE = APP_DIR / "voiceprints.json"
MODEL_REPO, MODEL_FILE = "Wespeaker/wespeaker-voxceleb-resnet34-LM", "voxceleb_resnet34_LM.onnx"
MAX_PRINTS = 80


# ------------------------------------------------------------------------------------------------ features
def _mel_bank(n_fft: int = 512, n_mels: int = 80, low: float = 20.0, high: float = RATE / 2) -> np.ndarray:
    """Kaldi-style triangular mel filters (weights over the n_fft/2 positive-frequency bins)."""
    mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
    m_lo, m_hi = mel(low), mel(high)
    delta = (m_hi - m_lo) / (n_mels + 1)
    bins = mel(np.arange(n_fft // 2) * RATE / n_fft)
    out = np.zeros((n_mels, n_fft // 2), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = m_lo + i * delta, m_lo + (i + 1) * delta, m_lo + (i + 2) * delta
        up, down = (bins - left) / (center - left), (right - bins) / (right - center)
        out[i] = np.maximum(0.0, np.minimum(up, down))
    return out


_MEL = _mel_bank()
_WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 399)) ** 0.85       # Povey window


def fbank(wave: np.ndarray) -> np.ndarray:
    """80-dim log-mel features like torchaudio.compliance.kaldi.fbank (25 ms / 10 ms, no dither), mean-normalised over time."""
    x = np.asarray(wave, dtype=np.float32) * 32768.0
    n = 1 + (len(x) - 400) // 160
    if n < 10:
        return np.zeros((0, 80), dtype=np.float32)
    idx = np.arange(400)[None, :] + 160 * np.arange(n)[:, None]
    fr = x[idx]
    fr = fr - fr.mean(axis=1, keepdims=True)                                   # remove DC
    fr = np.concatenate([fr[:, :1], fr[:, 1:] - 0.97 * fr[:, :-1]], axis=1)   # pre-emphasis
    fr = fr * _WINDOW
    spec = np.abs(np.fft.rfft(fr, 512, axis=1)[:, :256]) ** 2
    feats = np.log(np.maximum(spec @ _MEL.T, np.finfo(np.float32).eps))
    return (feats - feats.mean(axis=0, keepdims=True)).astype(np.float32)


# ------------------------------------------------------------------------------------------------ matcher
class VoiceMatcher:
    def __init__(self, settings):
        self.s = settings
        self._sess = None
        self._lock = threading.Lock()
        self.error = ""
        self._path = ""
        self._extra: dict[int, object] = {}                        # sessions with other thread counts (see embedder)
        self.profiles: dict[str, dict] = {}
        self.last_score: float | None = None
        self.load_prints()

    # -- model ---------------------------------------------------------------------------------
    @property
    def ready(self) -> bool:
        return self._sess is not None

    def load(self) -> bool:
        """Download (once) and open the embedding model.  Safe to call repeatedly; returns False if it can't be loaded."""
        with self._lock:
            if self._sess is not None:
                return True
            try:
                import onnxruntime as ort
                from . import bundled
                mine = bundled.path("models", MODEL_FILE)
                if mine is not None:                         # shipped with Transcriber: no download
                    path = str(mine)
                else:
                    from huggingface_hub import hf_hub_download
                    path = hf_hub_download(MODEL_REPO, MODEL_FILE)
                self._path = path
                from .asr import session_options
                opts = session_options(2)
                self._sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
                self.error = ""
                return True
            except Exception as e:                                             # offline / blocked: voice matching just stays off
                self.error = f"Couldn't load the voice model ({e})"
                return False

    def embedder(self, threads: int):
        """A voiceprint function that runs on its own session with `threads` threads (the speaker analysis after / during a recording uses
        more than the live phrase matcher).  None if the voice model can't be loaded."""
        if not self.ready and not self.load():
            return None
        with self._lock:
            sess = self._extra.get(threads)
            if sess is None:
                import onnxruntime as ort
                from .asr import session_options
                sess = self._extra[threads] = ort.InferenceSession(self._path, session_options(threads), providers=["CPUExecutionProvider"])
        return lambda audio: self.embed(audio, sess)

    def embed(self, audio: np.ndarray, sess=None) -> np.ndarray | None:
        """Unit-length 256-d voiceprint of `audio` (16 kHz mono float), or None if there's too little speech."""
        sess = sess if sess is not None else self._sess
        if sess is None or len(audio) < int(0.5 * RATE):
            return None
        a = np.asarray(audio, dtype=np.float32)
        step, win = 6 * RATE, 8 * RATE                                         # long clips: average a few 8 s windows
        chunks = [a[i:i + win] for i in range(0, max(1, len(a) - RATE), step)] if len(a) > win else [a]
        embs = []
        for c in chunks:
            f = fbank(c)
            if len(f) < 40:
                continue
            e = sess.run(None, {"feats": f[None]})[0][0]
            embs.append(e / (np.linalg.norm(e) + 1e-9))
        if not embs:
            return None
        m = np.mean(embs, axis=0)
        return (m / (np.linalg.norm(m) + 1e-9)).astype(np.float32)

    # -- profiles ------------------------------------------------------------------------------
    @staticmethod
    def key(mic: str) -> str:
        return (mic or "System default").strip()

    def load_prints(self) -> None:
        try:
            self.profiles = json.loads(PRINTS_FILE.read_text("utf-8"))
        except (OSError, ValueError):
            self.profiles = {}

    def save_prints(self) -> None:
        APP_DIR.mkdir(parents=True, exist_ok=True)
        PRINTS_FILE.write_text(json.dumps(self.profiles), "utf-8")

    def profile(self, mic: str) -> dict | None:
        p = self.profiles.get(self.key(mic))
        return p if p and p.get("embeds") else None

    def describe(self, mic: str) -> str:
        p = self.profile(mic)
        if not p:
            return f"No voice profile for '{self.key(mic)}' yet - train it below."
        return f"Profile for '{self.key(mic)}': {len(p['embeds'])} voiceprints, last updated {time.strftime('%d %b %Y %H:%M', time.localtime(p['updated']))}"

    def enroll(self, mic: str, embeds: list[np.ndarray], replace: bool) -> int:
        """Store voiceprints for this microphone: replace the profile (new voice / new environment) or add to it."""
        k = self.key(mic)
        old = [] if replace or k not in self.profiles else self.profiles[k]["embeds"]
        now = time.time()
        mix = (old + [e.tolist() for e in embeds])[-MAX_PRINTS:]
        self.profiles[k] = {"embeds": mix, "created": self.profiles.get(k, {}).get("created", now) if not replace else now, "updated": now}
        self.save_prints()
        return len(mix)

    def delete(self, mic: str) -> None:
        self.profiles.pop(self.key(mic), None)
        self.save_prints()

    # -- matching ------------------------------------------------------------------------------
    def score(self, audio: np.ndarray, mic: str) -> float | None:
        p = self.profile(mic)
        e = self.embed(audio)
        if p is None or e is None:
            return None
        bank = np.asarray(p["embeds"], dtype=np.float32)
        centroid = bank.mean(axis=0)
        centroid /= np.linalg.norm(centroid) + 1e-9
        sims = bank @ e
        # mostly the centroid, a little of the best single print (you sound different when whispering / leaning in)
        sc = float(0.75 * (centroid @ e) + 0.25 * np.sort(sims)[-min(3, len(sims)):].mean())
        self.last_score = sc
        return sc

    SLOT = RATE // 2                                                           # isolation works in half-second slots
    WIN_SLOTS = 4                                                              # ...scored in 2 s windows (1.5 s windows were noticeably noisier)
    MARGIN = 0.10                                                              # a window counts as you when within this of the phrase's best window, and above the threshold less 0.10

    def isolate(self, audio: np.ndarray, mic: str, embed_fn=None) -> tuple[np.ndarray | None, float]:
        """Keep only the parts of a long phrase that are YOUR voice (someone else talking right before / after / between your words is cut out).
        Returns (the audio to transcribe - `audio` itself when it is all you, None when none of it is you, fraction of the phrase that was you).
        Fails open (returns the audio unchanged) when it cannot judge."""
        p = self.profile(mic)
        n = len(audio)
        if p is None or n < 3 * RATE:
            return audio, 1.0
        bank = np.asarray(p["embeds"], dtype=np.float32)
        centroid = bank.mean(axis=0)
        centroid /= np.linalg.norm(centroid) + 1e-9
        embed_fn = embed_fn or self.embed
        slots = int(np.ceil(n / self.SLOT))
        votes, counts = np.zeros(slots), np.zeros(slots)
        win = self.WIN_SLOTS
        scores = np.full(slots, np.nan)
        for s0 in range(0, max(1, slots - win + 1)):
            seg = audio[s0 * self.SLOT:(s0 + win) * self.SLOT]
            if len(seg) < int(0.8 * RATE):
                continue
            e = embed_fn(seg)
            if e is None:
                continue
            sc = float(0.75 * (centroid @ e) + 0.25 * np.sort(bank @ e)[-min(3, len(bank)):].mean())
            votes[s0:s0 + win] += sc
            counts[s0:s0 + win] += 1.0
        if counts.sum() == 0:
            return audio, 1.0
        avg = votes / np.maximum(counts, 1)                                    # each half-second's score: the mean of the windows covering it
        best = float(avg[counts > 0].max())
        thr = float(self.s.voice_match_threshold) - 0.10
        mine = np.where(counts > 0, (avg >= thr) & (avg >= best - self.MARGIN), True)
        self.last_scores = avg
        for i in range(1, slots - 1):                                          # a single half-second hole between two of your slots is you too
            if not mine[i] and mine[i - 1] and mine[i + 1]:
                mine[i] = True
        if mine.all():
            return audio, 1.0
        if not mine.any():
            return None, 0.0
        pad = int(0.15 * RATE)
        runs, i = [], 0
        while i < slots:
            if mine[i]:
                j = i
                while j < slots and mine[j]:
                    j += 1
                runs.append((max(0, i * self.SLOT - pad), min(n, j * self.SLOT + pad)))
                i = j
            else:
                i += 1
        if len(runs) == 1 and (runs[0][1] - runs[0][0]) < int(0.4 * RATE):
            return None, float(mine.mean())
        gap = (np.random.default_rng(0).standard_normal(int(0.2 * RATE)) * 0.002).astype(np.float32)
        out = []
        for k, (a, b) in enumerate(runs):
            if k:
                out.append(gap)
            out.append(audio[a:b])
        return np.concatenate(out).astype(np.float32), float(mine.mean())

    def verify(self, audio: np.ndarray, mic: str) -> tuple[bool, float | None]:
        """(accept?, score).  Fails open: no model / no profile / too short to judge -> accepted."""
        try:
            sc = self.score(audio, mic)
        except Exception:
            return True, None
        if sc is None:
            return True, None
        thr = float(self.s.voice_match_threshold)
        if len(audio) < int(1.0 * RATE):                                       # short commands give noisier voiceprints: be lenient
            thr -= 0.08
        return sc >= thr, sc

    def adapt(self, audio: np.ndarray, mic: str, score: float) -> None:
        """Confident matches slowly refresh the profile (your voice drifts through the day, mics get moved)."""
        p = self.profile(mic)
        if not p or len(audio) < 2 * RATE or score < float(self.s.voice_match_threshold) + 0.2:
            return
        e = self.embed(audio)
        if e is not None:
            p["embeds"] = (p["embeds"] + [e.tolist()])[-MAX_PRINTS:]
            p["updated"] = time.time()
            self.save_prints()
