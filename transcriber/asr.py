"""Speech recognition: NVIDIA Parakeet (NeMo) exported to ONNX, via the onnx-asr package."""
from __future__ import annotations

import os
import threading

import numpy as np

SAMPLE_RATE = 16000
MODELS = {
    "nemo-parakeet-tdt-0.6b-v2": "Parakeet TDT 0.6B v2 - English, best accuracy (recommended)",
    "nemo-parakeet-tdt-0.6b-v3": "Parakeet TDT 0.6B v3 - 25 European languages",
    "nemo-canary-1b-v2": "Canary 1B v2 - larger multilingual (slower)",
}
MAX_CHUNK_SEC = 55


EXPECTED_MB = {"nemo-parakeet-tdt-0.6b-v2": 640, "nemo-parakeet-tdt-0.6b-v3": 680, "nemo-canary-1b-v2": 1300}


def _cache_mb(model: str) -> float:
    """Megabytes of this model already in the Hugging Face cache (partial downloads included; on Windows without symlinks the files
    live in 'snapshots' once complete, in 'blobs' while downloading)."""
    try:
        from huggingface_hub import constants
        from onnx_asr.resolver import model_repos
        repo = model_repos.get(model, model)
        root = os.path.join(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"))
        total = 0
        for base, _dirs, files in os.walk(root):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(base, f))
                except OSError:
                    pass
        return total / 1e6
    except Exception:
        return 0.0


def session_options(threads: int | None = None):
    """ONNX Runtime options that don't burn the CPU while idle: its worker threads normally busy-wait ("spin") between calls, which kept
    ~14 threads at 10-20% each even when nobody was speaking.  Spinning off + a sensible thread count costs no measurable speed."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    from .cpuinfo import auto_threads
    so.intra_op_num_threads = threads or auto_threads()
    so.inter_op_num_threads = 1
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return so


def _find_vad_path() -> str:
    from . import bundled
    mine = bundled.path("models", "silero_vad.onnx")
    if mine is not None:                                    # shipped with Transcriber: no download
        return str(mine)
    import onnx_asr
    vad = onnx_asr.load_vad("silero")
    return str(vad._model._model_path)  # onnx-asr downloads + caches the Silero file for us


class ASR:
    def __init__(self, model: str, precision: str = "int8"):
        self.model_name = model
        self.precision = precision
        self._model = None
        self._lock = threading.Lock()
        self.vad_path = ""

    def load(self, progress=None) -> None:
        """Load (downloading first on the very first start).  `progress(text)` reports the download so the window can show it."""
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        import onnx_asr
        expected = EXPECTED_MB.get(self.model_name, 700) * (1.0 if self.precision == "int8" else 3.0)
        done = threading.Event()
        if progress and _cache_mb(self.model_name) < 0.95 * expected:
            def watch():
                while not done.wait(1.0):
                    mb = _cache_mb(self.model_name)
                    if mb < 1:
                        progress("Starting the speech-model download (about %d MB, one time) - it can take a minute to begin; keep Transcriber open" % expected)
                    elif mb < 0.97 * expected:
                        progress(f"Downloading the speech model: {mb:.0f} of about {expected:.0f} MB ({min(99, int(mb * 100 / expected))}%) - first start only, keep Transcriber open")
                    else:
                        progress("Loading the speech model (a few seconds)...")
            threading.Thread(target=watch, daemon=True, name="download-progress").start()
        try:
            self._load(onnx_asr)
        finally:
            done.set()

    def _load(self, onnx_asr) -> None:
        self._model = onnx_asr.load_model(
            self.model_name,
            quantization="int8" if self.precision == "int8" else None,
            providers=["CPUExecutionProvider"],
            sess_options=session_options(),
        )
        self.vad_path = _find_vad_path()

    @property
    def ready(self) -> bool:
        return self._model is not None

    def transcribe(self, audio: np.ndarray) -> str:
        """audio: float32 mono @16 kHz. Long clips are split at the quietest point near the limit."""
        audio = np.asarray(audio, dtype=np.float32)
        if len(audio) < SAMPLE_RATE * 0.12:
            return ""
        parts = []
        start = 0
        limit = MAX_CHUNK_SEC * SAMPLE_RATE
        while start < len(audio):
            end = min(len(audio), start + limit)
            if end < len(audio):
                lo, win = end - 10 * SAMPLE_RATE, SAMPLE_RATE // 10
                seg = audio[lo:end]
                n = len(seg) // win
                energy = np.square(seg[: n * win]).reshape(n, win).mean(axis=1)
                end = lo + int(np.argmin(energy)) * win + win // 2
            parts.append(self._run(audio[start:end]))
            start = end
        return " ".join(p for p in parts if p).strip()

    # ---------------------------------------------------------------- the decoder, with a guard against its occasional early stop ----
    # The speech model sometimes gives up partway through a piece of audio - silently, and depending on exactly where the piece starts (found with a
    # real recording: a 21-second piece came back as 7 words).  Padding the piece with digital silence makes it more likely, so room-tone noise is used
    # as padding instead; and when the last recognised word ends long before the speech does, the piece is decoded again in other ways and the most
    # complete result is kept.
    PAD = int(SAMPLE_RATE * 0.25)

    def _decode_once(self, x: np.ndarray, pad: str, timed: bool):
        """(text, [[start second, word]]) for audio `x` (already cut to at most MAX_CHUNK_SEC).  pad = 'noise' | 'none'."""
        if pad == "noise":
            p = np.random.default_rng().normal(0, 0.002, self.PAD).astype(np.float32)
            y, off = np.concatenate([p, x, p]), self.PAD / SAMPLE_RATE
        else:
            y, off = x, 0.0
        with self._lock:
            if timed:
                r = self._model.with_timestamps().recognize(y, sample_rate=SAMPLE_RATE)
            else:
                r = self._model.recognize(y, sample_rate=SAMPLE_RATE)
        if not timed:
            return (r if isinstance(r, str) else str(r)).strip(), []
        words: list = []
        for tok, ts in zip(r.tokens, r.timestamps):
            t = float(ts) - off
            if tok[:1] == " " or not words:
                words.append([t, tok.strip()])
            else:
                words[-1][1] += tok
        return str(r.text).strip(), [[max(0.0, t), w] for t, w in words if w]

    @staticmethod
    def _speech_end(x: np.ndarray) -> tuple[float, float]:
        """(seconds from the start where the last real speech ends, seconds of speech energy)."""
        hop = SAMPLE_RATE // 100
        n = len(x) // hop
        if n < 10:
            return 0.0, 0.0
        rms = np.sqrt(np.square(x[: n * hop]).reshape(n, hop).mean(axis=1))
        voiced = np.convolve(rms > max(0.008, 0.15 * float(np.percentile(rms, 95))), np.ones(10) / 10, "same") > 0.6          # (sustained, not a click)
        idx = np.flatnonzero(voiced)
        return (float(idx[-1]) / 100 if len(idx) else 0.0), float(voiced.sum()) / 100

    def _unexplained_speech(self, x: np.ndarray, words: list) -> float:
        """Seconds of clear speech (judged by loudness alone) that sit in a stretch with no recognised word: the end of a piece the model stopped
        early on, or a hole in the middle of it.  Near 0 for a complete result."""
        if len(x) < 6 * SAMPLE_RATE:
            return 0.0
        hop = SAMPLE_RATE // 100
        n = len(x) // hop
        rms = np.sqrt(np.square(x[: n * hop]).reshape(n, hop).mean(axis=1))
        voiced = np.convolve(rms > max(0.008, 0.15 * float(np.percentile(rms, 95))), np.ones(10) / 10, "same") > 0.6
        starts = [0.0] + [w[0] for w in words] + [n / 100.0]
        total = 0.0
        for g0, g1 in zip(starts[:-1], starts[1:]):
            lo, hi = int((g0 + 0.6) * 100), int((g1 - 0.3) * 100)               # (a word takes time after its start: skip its own length)
            if hi - lo > 200:
                total += float(voiced[lo:hi].sum()) / 100 if voiced[lo:hi].sum() > 150 else 0.0
        return total

    def _looks_cut_short(self, x: np.ndarray, words: list) -> bool:
        if self._unexplained_speech(x, words) >= 1.8:
            return True
        # quiet (far-away) speech is not judged "clear" by loudness alone: also distrust a long piece that yielded very few words
        secs = len(x) / SAMPLE_RATE
        return secs >= 10 and len(words) < 1.1 * secs and float(np.sqrt(np.mean(np.square(x)))) > 0.006

    @staticmethod
    def _split_at_pauses(x: np.ndarray, min_pause: float = 0.35) -> list:
        hop = SAMPLE_RATE // 100
        env = np.sqrt(np.convolve(x ** 2, np.ones(SAMPLE_RATE // 20) / (SAMPLE_RATE // 20), "same"))
        q = env < 0.004
        cuts, i, n = [], 0, len(q)
        while i < n:
            if q[i]:
                j = i
                while j < n and q[j]:
                    j += 1
                if (j - i) >= min_pause * SAMPLE_RATE and i > SAMPLE_RATE * 0.5 and j < n - SAMPLE_RATE * 0.3:
                    cuts.append((i + j) // 2)
                i = j
            else:
                i += 1
        parts, last = [], 0
        for c in cuts:
            parts.append((last, x[last:c])); last = c
        parts.append((last, x[last:]))
        return parts

    def _decode(self, x: np.ndarray, timed: bool = False):
        """The robust decoder for one piece: (text, words)."""
        need_words = timed or len(x) >= 6 * SAMPLE_RATE                     # (word times are needed to notice a cut-short result)
        text, words = self._decode_once(x, "noise", need_words)
        if not self._looks_cut_short(x, words):
            return text, words
        best_t, best_w = text, words
        best_u = self._unexplained_speech(x, words)
        candidates = [lambda: self._decode_once(x, "none", True)]
        def split():
            tt, ww = [], []
            for off, part in self._split_at_pauses(x):
                if len(part) < SAMPLE_RATE * 0.3:
                    continue
                t2, w2 = self._decode_once(part, "noise", True)
                tt.append(t2); ww += [[t + off / SAMPLE_RATE, w] for t, w in w2]
            return " ".join(t for t in tt if t).strip(), ww
        candidates.append(split)
        for cand in candidates:
            try:
                t, w = cand()
            except Exception:                                                  # noqa: BLE001 - keep what we have
                continue
            u = self._unexplained_speech(x, w)
            if u < best_u - 0.3 or (abs(u - best_u) <= 0.3 and len(w) > len(best_w)):
                best_t, best_w, best_u = t, w, u
            if best_u < 1.8:
                break
        return best_t, best_w

    def transcribe_words(self, audio: np.ndarray) -> tuple[str, list[tuple[float, str]]]:
        """Like transcribe(), plus [(start second, word)] for every word (the timings speaker labels are built on)."""
        audio = np.asarray(audio, dtype=np.float32)
        if len(audio) < SAMPLE_RATE * 0.12:
            return "", []
        texts, words = [], []
        for start in range(0, len(audio), MAX_CHUNK_SEC * SAMPLE_RATE):
            t, w = self._decode(audio[start:start + MAX_CHUNK_SEC * SAMPLE_RATE], timed=True)
            texts.append(t)
            words += [[tt + start / SAMPLE_RATE, ww] for tt, ww in w]
        return " ".join(x for x in texts if x).strip(), [(max(0.0, t), w) for t, w in words if w]

    def _run(self, chunk: np.ndarray) -> str:
        return self._decode(chunk)[0]

