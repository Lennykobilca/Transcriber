"""Speaker analysis WHILE a recording is still going.

The slow part of labelling speakers (the neural speaker-segmentation and the voiceprints) is done in blocks of about 4-5 minutes, as soon as
each block of the recording is complete, on a background thread.  When you stop the recording only the last partial block (and the cheap final
grouping) is left, so the wait after a long meeting drops from minutes to seconds.

Per block: sherpa-onnx finds who-speaks-when (its own grouping of the voices is thrown away), then every stretch gets a voiceprint with the
voice model.  The voiceprints of all blocks are grouped into speakers once, at the end (diarize.group_windows)."""
from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np

from . import diarize, sherpa_diar
from .transcribe import quietest_cut

SAMPLE_RATE = 16000
BLOCK_MIN = 240                    # a block ends at the quietest moment between 4 and 5 minutes of audio, so a block rarely cuts a sentence
BLOCK_MAX = 300
_ONE_AT_A_TIME = threading.Lock()  # blocks of several recordings queue up politely instead of fighting over the CPU


class LiveDiarizer:
    def __init__(self, embedder: Callable[[int], Callable | None], threads_live: int, threads_final: int):
        """embedder(threads) -> function that turns audio into a voiceprint (or None if the voice model is unavailable)."""
        self._embedder = embedder
        self.threads_live, self.threads_final = threads_live, threads_final
        self._parts: list[np.ndarray] = []                 # int16 audio not yet analysed
        self._pending = 0
        self._offset = 0                                   # samples before the first pending one
        self._cv = threading.Condition()
        self._closed = False
        self.windows: list = []                            # [(start s, end s, voiceprint or None)] for the whole recording
        self.blocks_done = 0
        self.error: Exception | None = None
        self.seconds_done = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True, name="live-speakers")
        self._thread.start()

    # ---------------------------------------------------------------- audio in (audio thread: keep it cheap) ----
    def feed(self, samples: np.ndarray) -> None:
        if self.error is not None:
            return                                         # a block failed: stop collecting audio (the caller falls back to the full analysis)
        pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
        with self._cv:
            self._parts.append(pcm)
            self._pending += len(pcm)
            if self._pending >= BLOCK_MAX * SAMPLE_RATE:
                self._cv.notify()

    def cancel(self) -> None:
        """Speaker labels were switched off: stop analysing and throw the audio away."""
        self.error = RuntimeError("cancelled")
        with self._cv:
            self._closed = True
            self._parts, self._pending = [], 0
            self._cv.notify()

    def finish(self) -> list:
        """No more audio: analyse what is left, wait for the worker, return all the voiceprint windows.  Raises if a block failed."""
        with self._cv:
            self._closed = True
            self._cv.notify()
        self._thread.join()
        if self.error is not None:
            raise RuntimeError(f"speaker analysis failed ({self.error})")
        return self.windows

    # ---------------------------------------------------------------- worker ----
    def _take(self, final: bool) -> tuple[np.ndarray, float]:
        """The next block as float32 audio and its start time (seconds)."""
        with self._cv:
            pcm = np.concatenate(self._parts) if len(self._parts) > 1 else (self._parts[0] if self._parts else np.zeros(0, dtype="<i2"))
        a = pcm.astype(np.float32) / 32767
        cut = len(a) if final else quietest_cut(a, BLOCK_MIN * SAMPLE_RATE, BLOCK_MAX * SAMPLE_RATE)
        start = self._offset / SAMPLE_RATE
        with self._cv:                                     # keep what is after the cut (audio may have arrived meanwhile)
            rest = np.concatenate(self._parts)[cut:] if self._parts else np.zeros(0, dtype="<i2")
            self._parts = [rest] if len(rest) else []
            self._pending = len(rest)
            self._offset += cut
        return a[:cut], start

    def _run(self) -> None:
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadPriority(ctypes.windll.kernel32.GetCurrentThread(), -1)       # below normal: live transcription comes first
        except Exception:                                                                                 # noqa: BLE001
            pass
        while True:
            with self._cv:
                while self._pending < BLOCK_MAX * SAMPLE_RATE and not self._closed:
                    self._cv.wait()
                final = self._closed and self._pending < BLOCK_MAX * SAMPLE_RATE
                if final and self._pending < SAMPLE_RATE * 2:                  # nothing (or hardly anything) left
                    return
            if self.error is not None:
                return
            audio, start = self._take(final)
            try:
                with _ONE_AT_A_TIME:
                    threads = self.threads_final if self._closed else self.threads_live
                    embed = self._embedder(threads)
                    if embed is None:
                        raise RuntimeError("the voice model isn't available")
                    segs = sherpa_diar.segments(audio, 0, None, threads=threads)
                    wins = diarize.embed_windows(segs, audio, embed)
                self.windows += [(a + start, b + start, v) for a, b, v in wins]
                self.blocks_done += 1
                self.seconds_done += len(audio) / SAMPLE_RATE
            except Exception as e:                                                                        # noqa: BLE001
                self.error = e
                with self._cv:
                    self._parts, self._pending = [], 0
                return
            if final:
                return
