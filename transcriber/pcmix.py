"""Transcribe mode: record the computer's own sound (the other people on a video call) together with your microphone.

The computer's sound is captured straight from the output device (Windows: WASAPI loopback; Linux: the PulseAudio / PipeWire
"monitor" of the speakers), so the other people are recorded clearly whether you listen on speakers or a headset.  The two are mixed into the one recording that is transcribed:

  microphone  -> echo removed (with speakers, the microphone also hears the call: aec.AEC subtracts it, so words aren't doubled)
              -> brought to a normal speaking level
  computer    -> brought to the same level
  mixed       -> recording.wav, the transcript, the speaker labels

The loopback arrives a few hundred ms after the microphone, so each microphone block waits (up to ~2 s) until the computer's sound for the same
moment is there.  How loud each side was is kept per quarter second (sources.npz), so the speaker labels can tell YOU (the microphone) from
the people on the call (the computer).  If the computer's sound can't be captured, the microphone is recorded as before."""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

RATE = 16000
WAIT = 2.0                       # longest a microphone block waits for the computer's sound of the same moment
FRAME = RATE // 4                # sources.npz: one loudness value per side per quarter second


class _Level:
    """Slowly brings a track to a normal speaking level (only speech-loud blocks steer it, so silence isn't pumped up)."""
    TARGET = 0.06

    def __init__(self, floor: float, max_gain: float):
        self.floor, self.max_gain, self.avg, self.gain = floor, max_gain, None, 1.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        r = float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
        if r > self.floor:
            self.avg = r if self.avg is None else 0.97 * self.avg + 0.03 * r
            want = min(self.max_gain, max(0.3, self.TARGET / self.avg))
            self.gain += 0.05 * (want - self.gain)
        return x * self.gain


class PcMixer:
    def __init__(self, settings, loop=None, aec=None, clock=time.monotonic):
        from .aec import AEC
        self._clock = clock
        cfg = SimpleNamespace(echo_cancel=True, echo_strength=float(getattr(settings, "echo_strength", 0.5)))
        self.aec = aec or AEC(cfg)
        if loop is not None:
            self.aec.loop = loop
        self.loop = self.aec.loop
        self._origin: int | None = None
        self._mic = 0                                   # microphone samples taken in
        self._pending: list[tuple[np.ndarray, int, int, float]] = []
        self._mic_level, self._pc_level = _Level(0.004, 25.0), _Level(0.004, 8.0)
        self.mic_rms: list[float] = []
        self.pc_rms: list[float] = []
        self._acc = [np.zeros(0, np.float32), np.zeros(0, np.float32)]
        self.heard_pc = False

    def start(self) -> None:
        self.loop.start()

    def stop(self) -> None:
        self.loop.stop()

    @property
    def capturing(self) -> bool:
        return self.loop.running

    def mark(self) -> None:
        """The first microphone block has just arrived: line the two clocks up."""
        if self._origin is None:
            self._origin = self.loop.now_index()
            self.aec._origin = self._origin

    def push(self, mic: np.ndarray, arrived: float | None = None, parts: bool = False) -> list:
        """Take one microphone block; returns the mixed blocks that are ready (in order).  parts=True: (mixed, microphone, computer)
        for every block instead, each side already at speaking level - for transcribing the two sides separately."""
        self.mark()
        a = self._origin + self._mic
        self._mic += len(mic)
        clean = self.aec.process(np.asarray(mic, dtype=np.float32)) if self.capturing else np.asarray(mic, dtype=np.float32)
        self._pending.append((clean, a, a + len(mic), self._clock() if arrived is None else arrived))
        return self.ready(parts=parts)

    def ready(self, final: bool = False, parts: bool = False) -> list:
        out = []
        now = self._clock()
        while self._pending:
            clean, a, b, t = self._pending[0]
            if not final and self.capturing and self.loop.written < b and now - t < WAIT:
                break
            self._pending.pop(0)
            pc = self.loop.range(a, b) if self.capturing or self.loop.written >= b else np.zeros(b - a, np.float32)
            if float(np.max(np.abs(pc))) > 1e-4:
                self.heard_pc = True
            m, p = self._mic_level(clean), self._pc_level(pc)
            self._keep(m, p)
            mixed = np.clip(m + p, -1.0, 1.0).astype(np.float32)
            out.append((mixed, m.astype(np.float32), p.astype(np.float32)) if parts else mixed)
        return out

    def flush(self, parts: bool = False) -> list:
        """Recording stopped: give the computer's sound a moment to catch up, then everything that is left."""
        t0 = time.monotonic()
        while self._pending and self.capturing and self.loop.written < self._pending[-1][2] and time.monotonic() - t0 < 1.5:
            time.sleep(0.05)
        out = self.ready(final=True, parts=parts)
        self.stop()
        return out

    def _keep(self, m: np.ndarray, p: np.ndarray) -> None:
        self._acc[0] = np.concatenate([self._acc[0], m])
        self._acc[1] = np.concatenate([self._acc[1], p])
        while len(self._acc[0]) >= FRAME:
            for k, dst in ((0, self.mic_rms), (1, self.pc_rms)):
                x = self._acc[k][:FRAME]
                dst.append(float(np.sqrt(np.mean(x * x))))
                self._acc[k] = self._acc[k][FRAME:]

    def save(self, folder) -> None:
        """How loud each side was, per quarter second (lets the speaker labels tell you from the people on the call)."""
        if self.heard_pc and self.mic_rms:
            np.savez_compressed(folder / "sources.npz", mic=np.asarray(self.mic_rms, np.float32), pc=np.asarray(self.pc_rms, np.float32),
                                frame=FRAME / RATE)
