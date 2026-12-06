"""Transcribe mode: record a long conversation (an hour or more) to an audio file and a time-stamped transcript, nothing typed anywhere.

Audio arrives 512 samples at a time (16 kHz mono float32).  It is written to disk straight away (recording.wav), and cut into pieces of
roughly 30-40 seconds at the quietest moment, so no sentence is split mid-word; each piece is recognised in the background while the
recording carries on.  A line `[hh:mm:ss] text` is appended to transcript.txt per piece, so a crash never loses more than the last piece.
The same chunker can also work through an existing audio file.

Video calls (the computer's sound recorded too): the speech model writes down only the LOUDER of two voices that talk at the same time, so
you talking over a video or a caller would be lost in the mix.  Each piece of the microphone and of the computer's sound is therefore
recognised on its own (only the sides that have sound - a silent side costs nothing) and the two are merged sentence by sentence in time
order.  If the recogniser falls behind (a small board), pieces go back to being recognised as the one mix until it has caught up."""
from __future__ import annotations

import collections
import datetime
import json
import os
import queue
import threading
import time
import wave
from pathlib import Path
from typing import Callable

import numpy as np

from .config import APP_DIR

SAMPLE_RATE = 16000
TRANSCRIPTS_DIR = APP_DIR / "transcripts"   # the default place (Settings > Recording > "Save recordings to" can choose another)
MIN_CHUNK_SEC = 15            # cut somewhere between 15 and 30 s of audio, at the quietest 0.2 s in that range (shorter pieces: the speech model skips
                              # sentences now and then when it is given a minute of fast back-and-forth in one go)
MAX_CHUNK_SEC = 30
QUIET_RMS = 0.0015            # a piece quieter than this (the room, nobody speaking) isn't sent to the recogniser
BEHIND = 1                    # more pieces than this waiting: recognise the mix only (one pass instead of two) until caught up
MIC, PC, MIXED = 0, 1, 2      # where a word was heard (words.json "src")
_GAP = 0.6                    # a pause this long (seconds) ends a phrase when the two sides are merged
_ECHO = 1.5                   # a microphone word that repeats a computer word within this many seconds is the speakers' echo


def _phrases(words: list[tuple[float, str]]) -> list[list[tuple[float, str]]]:
    """Words cut into phrases at sentence ends and at pauses."""
    out: list[list[tuple[float, str]]] = []
    for t, w in words:
        if out and not out[-1][-1][1].endswith((".", "?", "!")) and t - out[-1][-1][0] < _GAP + 0.4:
            out[-1].append((t, w))
        else:
            out.append([(t, w)])
    return out


def _norm(w: str) -> str:
    return "".join(c for c in w.lower() if c.isalnum())


def merge_tracks(mic: list[tuple[float, str]], pc: list[tuple[float, str]]) -> tuple[str, list[tuple[float, str]], list[int]]:
    """The words of the microphone and of the computer's sound (each [(start second, word)]) as one text, phrase by phrase in the order
    they were said.  A microphone phrase that mostly repeats what the computer said a moment earlier is the speakers' echo, and dropped.
    Returns (text, words in that order, where each word was heard: MIC / PC)."""
    pc_words = [(t, _norm(w)) for t, w in pc if len(_norm(w)) > 1]
    phrases = []
    for ph in _phrases(mic):
        keys = [(t, _norm(w)) for t, w in ph if len(_norm(w)) > 1]
        echo = sum(1 for t, k in keys if any(k == pk and 0 <= t - pt <= _ECHO for pt, pk in pc_words))
        if keys and echo >= 0.6 * len(keys):
            continue
        phrases.append((ph[0][0], MIC, ph))
    phrases += [(ph[0][0], PC, ph) for ph in _phrases(pc)]
    phrases.sort(key=lambda x: (x[0], x[1]))
    words = [tw for _t, _src, ph in phrases for tw in ph]
    src = [k for _t, k, ph in phrases for _ in ph]
    return " ".join(w for _t, w in words), words, src


def recordings_dir(chosen: str = "") -> Path:
    """Where new recordings go: the folder chosen in Settings (a OneDrive or Box folder, say), else the default one.  A chosen folder
    that can't be used right now (a USB stick or network drive that isn't there, no permission to write) falls back to the default,
    so a recording is never lost."""
    if chosen:
        p = Path(chosen).expanduser()
        try:
            p.mkdir(exist_ok=True)                  # (only the last part: a missing drive is not created somewhere else)
            if os.access(p, os.W_OK):
                return p
        except OSError:
            pass
    TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    return TRANSCRIPTS_DIR


def stamp(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def quietest_cut(buf: np.ndarray, lo: int, hi: int, win: int = SAMPLE_RATE // 5) -> int:
    """Sample index in [lo, hi] at the middle of the quietest `win`-sample window."""
    seg = buf[lo:hi]
    n = len(seg) // win
    if n < 1:
        return hi
    energy = np.square(seg[: n * win]).reshape(n, win).mean(axis=1)
    return lo + int(np.argmin(energy)) * win + win // 2


class _Session:
    """Everything that belongs to ONE recording (or one file): its folder, files, audio buffer, queue and worker.  Sessions never share
    state, so a new recording can start while the previous one is still being transcribed, labelled and summarised."""

    def __init__(self, folder: Path, txt, wav):
        self.folder = folder
        self.txt = txt
        self.wav = wav
        self.active = True                              # still receiving audio
        self.started_at = time.time()
        self.samples = 0                                # audio received so far
        self.queued = 0
        self.done = 0
        self.words = 0
        self.buf = np.zeros(0, dtype=np.float32)
        self.buf_start = 0                              # sample offset of buf[0] within the whole recording
        self.mbuf: np.ndarray | None = None             # the same stretch of the microphone and of the computer's sound on their own
        self.pbuf: np.ndarray | None = None             # (video calls, recognised separately); None = only the mix is kept
        self.word_src: list[int] = []                   # where each word of word_list was heard (MIC / PC / MIXED)
        self.split_pieces = 0                           # pieces recognised as two sides / as the mix because the recogniser was behind
        self.mixed_pieces = 0
        self.q: queue.Queue = queue.Queue()
        self.word_list: list[tuple[float, str]] = []    # every word with its start time (seconds from the start of the recording)
        self.file_audio: np.ndarray | None = None       # when working through a file: its audio, for speaker labels
        self.diar = None                                # the live speaker analyser of this recording (incremental.LiveDiarizer), if any
        self.worker: threading.Thread | None = None
        # microphone audio waits here for this recording's own recorder thread: the microphone only appends (instant, never blocks, never
        # full), so nothing is lost while the rest of Transcriber is busy - the recording used to depend on the main audio loop keeping up
        self.inbox: collections.deque = collections.deque()
        self.mixer = None                               # the computer's sound mixed in (pcmix.PcMixer), when recording a call
        self.inbox_ready = threading.Event()
        self.recorder: threading.Thread | None = None

    @property
    def elapsed(self) -> float:
        return self.samples / SAMPLE_RATE

    def progress_text(self) -> str:
        extra = f" - speakers: {self.diar.blocks_done} block(s) analysed" if self.diar is not None and self.diar.blocks_done else ""
        return f"{self.done} piece(s) transcribed, {self.queued - self.done} waiting - {self.words} words so far{extra}"


class Transcriber:
    def __init__(self, asr, emit: Callable[[str, object], None], keep_audio: bool = True, max_minutes: int = 180):
        self.asr = asr
        self.emit = emit
        self.keep_audio = keep_audio
        self.temp_audio = False                         # write recording.wav anyway (deleted afterwards): the speaker labels are worked out from it
        self.max_minutes = max_minutes
        self.save_to = ""                               # Settings "Save recordings to" ("" = the default folder)
        self._cur: _Session | None = None               # the session that is receiving audio right now
        self._last: _Session | None = None              # the most recent one (for the status line after it has stopped)
        self._lock = threading.Lock()
        self.on_finished: Callable[[Path, np.ndarray | None, object], None] | None = None   # (folder, file audio, live speaker analyser) - background, once everything is transcribed
        self.diarizer_factory: Callable[[], object] | None = None    # makes the live speaker analyser of a new recording (None = no speaker analysis)
        self.mixer_factory: Callable[[], object] | None = None       # records the computer's sound too (pcmix.PcMixer; None = microphone only)
        self.separate = True                                         # ...and recognises it and the microphone separately (see the top)

    # ---------------------------------------------------------------- state ----
    @property
    def running(self) -> bool:
        return self._cur is not None and self._cur.active

    @property
    def folder(self) -> Path | None:
        s = self._cur or self._last
        return s.folder if s else None

    @property
    def elapsed(self) -> float:
        s = self._cur or self._last
        return s.elapsed if s else 0.0

    def progress_text(self) -> str:
        s = self._cur or self._last
        return s.progress_text() if s else ""

    @property
    def words(self) -> int:
        s = self._cur or self._last
        return s.words if s else 0

    # ---------------------------------------------------------------- session ----
    def _new_folder(self, label: str) -> Path:
        root = recordings_dir(self.save_to)
        if self.save_to and root != Path(self.save_to).expanduser():
            self.emit("status", f"Couldn't save to {self.save_to} (not there, or no permission) - this recording goes in {root}")
        base = datetime.datetime.now().strftime("%Y-%m-%d %H.%M") + (f" {label}" if label else "")
        p, k = root / base, 2
        while p.exists():
            p = root / f"{base} ({k})"
            k += 1
        p.mkdir()
        return p

    def _open_session(self, label: str, wav_too: bool) -> _Session:
        folder = self._new_folder(label)
        txt = open(folder / "transcript.txt", "w", encoding="utf-8", newline="\r\n")
        txt.write(f"Transcript - {datetime.datetime.now():%A %d %B %Y, %H:%M}\n\n")
        txt.flush()
        wav = None
        if wav_too and (self.keep_audio or self.temp_audio):
            wav = wave.open(str(folder / "recording.wav"), "wb")
            wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(SAMPLE_RATE)
        s = _Session(folder, txt, wav)
        if self.diarizer_factory is not None:
            try:
                s.diar = self.diarizer_factory()
            except Exception as e:                                                  # noqa: BLE001 - never let speaker analysis stop a recording
                self.emit("status", f"Live speaker analysis is off ({e}); speakers are worked out after the recording instead")
        s.worker = threading.Thread(target=self._work, args=(s,), daemon=True, name="transcribe-worker")
        s.worker.start()
        self._cur = self._last = s
        return s

    def start(self, label: str = "") -> Path:
        with self._lock:
            if self.running:
                return self._cur.folder
            s = self._open_session(label, wav_too=True)
            if self.mixer_factory is not None:
                try:
                    s.mixer = self.mixer_factory()
                    s.mixer.start()
                except Exception as e:                                              # noqa: BLE001 - the microphone alone still works
                    s.mixer = None
                    print(f"[transcribe] the computer's sound can't be recorded: {e!r}", flush=True)
            s.recorder = threading.Thread(target=self._record, args=(s,), daemon=True, name="transcribe-recorder")
            s.recorder.start()
        self.emit("transcribe_state", {"running": True, "folder": str(s.folder)})
        return s.folder

    def stop(self) -> None:
        """Stop recording; the last piece and anything still queued are recognised in the background, then 'transcribe_done' is sent."""
        with self._lock:
            s = self._cur
            if s is None or not s.active:
                return
            s.active = False
            self._cur = None
        s.inbox_ready.set()
        if s.recorder is not None and s.recorder is not threading.current_thread():
            s.recorder.join(timeout=30)                                             # everything already heard is written first
        self.emit("transcribe_state", {"running": False, "folder": str(s.folder), "finishing": True})

    def _finish_recording(self, s: _Session) -> None:
        if s.wav is not None:
            try:
                s.wav.close()
            except Exception:                                                      # noqa: BLE001
                pass
            s.wav = None
        self._flush_rest(s)
        s.q.put(None)                                                               # tells the worker to finish

    # ---------------------------------------------------------------- audio in ----
    def feed(self, block: np.ndarray) -> None:
        """Called straight from the microphone for every block while recording: only hands it over (the recorder thread does the rest)."""
        s = self._cur
        if s is None or not s.active:
            return
        if s.mixer is not None and s.mixer._origin is None:
            s.mixer.mark()                                                          # (lines the computer's sound up with the microphone)
        s.inbox.append((np.array(block, dtype=np.float32, copy=True), time.monotonic()))
        s.inbox_ready.set()

    def _record(self, s: _Session) -> None:
        """This recording's recorder: writes the audio to disk and cuts it into pieces for the recogniser, as fast as it arrives."""
        limit_hit = False
        while True:
            s.inbox_ready.wait(0.5)
            s.inbox_ready.clear()
            split = s.mixer is not None and self.separate
            while s.inbox:
                block, arrived = s.inbox.popleft()
                for b in (s.mixer.push(block, arrived, parts=split) if s.mixer is not None else [block]):
                    self._take(s, b)
                if self.max_minutes and not limit_hit and s.elapsed >= self.max_minutes * 60:
                    limit_hit = True
                    self.emit("status", f"Transcribe mode stopped after {self.max_minutes} minutes (the limit in Settings)")
                    threading.Thread(target=self.stop, daemon=True).start()
            if s.mixer is not None:
                for b in s.mixer.ready(parts=split):                                # (blocks that were waiting for the computer's sound)
                    self._take(s, b)
            if not s.active and not s.inbox:
                break
        if s.mixer is not None:
            for b in s.mixer.flush(parts=s.mixer is not None and self.separate):
                self._take(s, b)
            try:
                s.mixer.save(s.folder)
            except Exception:                                                       # noqa: BLE001
                pass
        self._finish_recording(s)

    def _take(self, s: _Session, block) -> None:
        parts = None
        if isinstance(block, tuple):                                                # (mixed, microphone, computer)
            block, parts = block[0], block[1:]
        if s.wav is not None:
            try:
                s.wav.writeframes((np.clip(block, -1, 1) * 32767).astype("<i2").tobytes())
            except Exception as e:                                                  # noqa: BLE001 - e.g. disk full: keep transcribing
                s.wav = None
                self.emit("error", f"Couldn't write the recording to disk ({e}); the transcript carries on.")
        self._ingest(s, block, parts)

    def _ingest(self, s: _Session, samples: np.ndarray, parts: tuple | None = None) -> None:
        s.samples += len(samples)
        if s.diar is not None:
            s.diar.feed(samples)
        s.buf = np.concatenate([s.buf, samples]) if len(s.buf) else np.asarray(samples, dtype=np.float32).copy()
        if parts is not None or s.mbuf is not None:
            m, p = parts if parts is not None else (samples, np.zeros(len(samples), np.float32))
            s.mbuf = m.copy() if s.mbuf is None else np.concatenate([s.mbuf, m])
            s.pbuf = p.copy() if s.pbuf is None else np.concatenate([s.pbuf, p])
        if len(s.buf) >= MAX_CHUNK_SEC * SAMPLE_RATE:
            cut = quietest_cut(s.buf, MIN_CHUNK_SEC * SAMPLE_RATE, MAX_CHUNK_SEC * SAMPLE_RATE)
            self._queue_chunk(s, s.buf[:cut], s.buf_start, self._cut_parts(s, cut))
            s.buf = s.buf[cut:]
            s.buf_start += cut

    @staticmethod
    def _cut_parts(s: _Session, cut: int | None) -> tuple | None:
        """The microphone and computer pieces of the stretch being queued (and keep the rest)."""
        if s.mbuf is None:
            return None
        if cut is None:
            parts, s.mbuf, s.pbuf = (s.mbuf, s.pbuf), np.zeros(0, np.float32), np.zeros(0, np.float32)
        else:
            parts, s.mbuf, s.pbuf = (s.mbuf[:cut], s.pbuf[:cut]), s.mbuf[cut:], s.pbuf[cut:]
        return parts

    def _flush_rest(self, s: _Session) -> None:
        if len(s.buf) > SAMPLE_RATE * 0.3:
            self._queue_chunk(s, s.buf, s.buf_start, self._cut_parts(s, None))
        s.buf = np.zeros(0, dtype=np.float32)

    def _queue_chunk(self, s: _Session, audio: np.ndarray, start: int, parts: tuple | None = None) -> None:
        s.queued += 1
        s.q.put((audio.copy(), start, None if parts is None else (parts[0].copy(), parts[1].copy())))
        self.emit("transcribe_progress", s.progress_text())

    def _recognise(self, s: _Session, audio: np.ndarray, start: int, parts: tuple | None) -> str:
        """One piece: its text, and its words (with where they were heard) added to the session's word list."""
        loud = lambda a: len(a) and float(np.sqrt(np.mean(np.square(a)))) >= QUIET_RMS   # noqa: E731
        fn = getattr(self.asr, "transcribe_words", None)
        off = start / SAMPLE_RATE
        if parts is not None and fn is not None and s.q.qsize() <= BEHIND:
            m, p = parts
            mic_on, pc_on = loud(m), loud(p)
            if mic_on and pc_on:                                                    # both sides have sound: recognise each on its own
                s.split_pieces += 1
                _t, mw = fn(m)
                _t, pw = fn(p)
                text, ws, src = merge_tracks(mw, pw)
                s.word_list += [(off + t, w) for t, w in ws]
                s.word_src += src
                return text
            if not (mic_on or pc_on):
                return ""
            one, k = (m, MIC) if mic_on else (p, PC)                                # only one side has sound: that side alone
            text, ws = fn(one)
            s.word_list += [(off + t, w) for t, w in ws]
            s.word_src += [k] * len(ws)
            return text
        if parts is not None:
            s.mixed_pieces += 1
        if not loud(audio):
            return ""
        if fn is not None:
            text, ws = fn(audio)
            s.word_list += [(off + t, w) for t, w in ws]
            s.word_src += [MIXED] * len(ws)
            return text
        return self.asr.transcribe(audio)

    # ---------------------------------------------------------------- recognition ----
    def _work(self, s: _Session) -> None:
        while True:
            item = s.q.get()
            if item is None:
                break
            audio, start, parts = item
            try:
                text = self._recognise(s, audio, start, parts).strip()
                if text:
                    line = f"[{stamp(start / SAMPLE_RATE)}] {text}"
                    s.txt.write(line + "\n\n"); s.txt.flush()
                    s.words += len(text.split())
                    self.emit("transcribe_text", {"folder": str(s.folder), "line": line})
            except Exception as e:                                                  # noqa: BLE001
                self.emit("error", f"Transcribe: a piece failed ({e})")
            s.done += 1
            self.emit("transcribe_progress", s.progress_text())
        try:
            s.txt.close()
        except Exception:                                                           # noqa: BLE001
            pass
        try:
            data = {"words": [[round(t, 2), w] for t, w in s.word_list]}
            if any(k != MIXED for k in s.word_src) and len(s.word_src) == len(s.word_list):
                data["src"] = s.word_src                                            # 0 = microphone, 1 = computer, 2 = the mix
            (s.folder / "words.json").write_text(json.dumps(data, ensure_ascii=False), "utf-8")
        except OSError:
            pass
        if s.mixed_pieces:
            print(f"[transcribe] {s.split_pieces} piece(s) recognised as microphone + computer separately, {s.mixed_pieces} as the mix "
                  f"(the recogniser was behind)", flush=True)
        self.emit("transcribe_done", {"folder": str(s.folder), "words": s.words, "minutes": s.elapsed / 60})
        if self.on_finished is not None:
            try:
                self.on_finished(s.folder, s.file_audio, s.diar)
            except Exception as e:                                                  # noqa: BLE001
                self.emit("error", f"After transcribing: {e}")
        s.file_audio = None

    # ---------------------------------------------------------------- existing files ----
    def transcribe_file(self, path: str) -> None:
        """Recognise an existing WAV file in the background (any sample rate / channel count, 8-32 bit PCM)."""
        with self._lock:
            if self.running:
                self.emit("error", "Stop the current transcription first.")
                return
        try:
            audio = read_wav_16k(path)
        except Exception as e:                                                      # noqa: BLE001
            self.emit("error", f"Couldn't read '{path}' ({e}). Only WAV files are supported for now.")
            return
        with self._lock:
            if self.running:
                self.emit("error", "Stop the current transcription first.")
                return
            s = self._open_session(Path(path).stem[:40], wav_too=False)
        s.file_audio = audio
        self.emit("transcribe_state", {"running": True, "folder": str(s.folder), "file": True})

        def feed_all():
            step = SAMPLE_RATE * 5
            for i in range(0, len(audio), step):
                if not s.active:
                    break
                self._ingest(s, audio[i:i + step])
                while s.q.qsize() > 4 and s.active:                                 # don't run far ahead of the recogniser
                    time.sleep(0.2)
            with self._lock:
                if s.active:
                    s.active = False
                    if self._cur is s:
                        self._cur = None
                    self._flush_rest(s)
                    s.q.put(None)
                    self.emit("transcribe_state", {"running": False, "folder": str(s.folder), "finishing": True})
        threading.Thread(target=feed_all, daemon=True, name="transcribe-file").start()


def read_wav_16k(path: str) -> np.ndarray:
    """A WAV file as mono float32 at 16 kHz."""
    with wave.open(path, "rb") as w:
        ch, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if width == 1:
        a = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128
    elif width == 2:
        a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    elif width == 4:
        a = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        a = ((b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)) << 8 >> 8).astype(np.float32) / 8388608
    else:
        raise ValueError(f"{width * 8}-bit audio")
    if ch > 1:
        a = a[: len(a) // ch * ch].reshape(-1, ch).mean(axis=1)
    if rate != SAMPLE_RATE:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(SAMPLE_RATE, rate)
        a = resample_poly(a, SAMPLE_RATE // g, rate // g).astype(np.float32)
    return np.ascontiguousarray(a, dtype=np.float32)
