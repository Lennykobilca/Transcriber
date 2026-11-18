"""Echo cancellation: removes what the computer itself is playing (a video, music, a call) from the microphone signal.

  Loopback        records the default output device (WASAPI loopback) as one contiguous 16 kHz mono *reference* stream
  DelayTracker    measures, continuously, how long the reference takes to come back through the room and the microphone
                  (GCC-PHAT cross-correlation).  On a real PC this delay is 200+ ms and it drifts by tens of ms
  EchoCanceller   partitioned-block frequency-domain adaptive filter: learns the room (reverb, speakers) and subtracts its estimate
  AEC             glue used by the engine: block in -> block out; passes audio through untouched while nothing is playing

Pure numpy + scipy.  The loopback capture uses PyAudioWPatch on Windows and PulseAudio's "parec" (also on PipeWire systems) on Linux.
Any failure (no loopback device, library missing, delay not yet known) just means the microphone is used as-is.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import threading
import time

import numpy as np

RATE = 16000
BLOCK = 512
PARTS = 12                       # 12 x 512 samples = 384 ms of room response after the bulk delay has been removed
LEAD = int(0.064 * RATE)         # the reference is aligned this much EARLY so small tracking errors stay causal for the filter
MAX_LAG = int(1.0 * RATE)        # search range for the bulk delay


# ------------------------------------------------------------------------------------------------ loopback
class Loopback:
    """Contiguous record of the PC's output, addressed by absolute sample index (0 = first sample received).  If the device stops
    delivering data while nothing plays, the wall clock is used to fill the gap with silence so indices stay in step with time."""

    def __init__(self, clock=time.monotonic, seconds: int = 20):
        self._clock = clock
        self._lock = threading.Lock()
        self._size = RATE * seconds
        self._ring = np.zeros(self._size, dtype=np.float32)
        self._written = 0
        self._t_first: float | None = None      # wall-clock instant of sample index 0 (= when capture was started)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.device = ""
        self.error = ""
        self.level = 0.0                        # recent RMS of the PC's audio (0..1)
        self._reset_resampler(48000)

    # -- public ------------------------------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        if self._t_first is None:
            self._t_first = self._clock()
        self._thread = threading.Thread(target=self._run, daemon=True, name="loopback")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive() and not self._stop.is_set() and self.device)

    @property
    def written(self) -> int:
        return self._written

    def now_index(self) -> int:
        """The absolute sample index corresponding to this instant (the loopback and the microphone share the wall clock)."""
        return int((self._clock() - self._t_first) * RATE) if self._t_first is not None else 0

    def load_array(self, x: np.ndarray) -> None:                # tests / offline analysis
        with self._lock:
            self._size = max(self._size, len(x) + RATE)
            self._ring = np.zeros(self._size, dtype=np.float32)
            self._ring[:len(x)] = x
            self._written = len(x)

    def range(self, a: int, b: int) -> np.ndarray:
        """Reference samples [a, b) by absolute index; zeros where nothing is (or is no longer) stored."""
        out = np.zeros(max(0, b - a), dtype=np.float32)
        with self._lock:
            lo, hi = max(a, self._written - self._size, 0), min(b, self._written)
            if hi > lo:
                out[lo - a:hi - a] = self._ring[np.arange(lo, hi) % self._size]
        return out

    # -- internals ---------------------------------------------------------------------------
    def _push(self, x: np.ndarray) -> None:
        if not len(x):
            return
        with self._lock:
            now = self._clock()
            if self._t_first is None:
                self._t_first = now - len(x) / RATE
            expected = int((now - self._t_first) * RATE)
            if expected - self._written > len(x) + int(0.15 * RATE):          # the device went quiet: keep time with silence
                gap = expected - len(x) - self._written
                if gap >= self._size:
                    self._ring[:] = 0.0
                else:
                    self._ring[np.arange(self._written, self._written + gap) % self._size] = 0.0
                self._written += gap
            self._ring[np.arange(self._written, self._written + len(x)) % self._size] = x
            self._written += len(x)
            self.level = 0.8 * self.level + 0.2 * float(np.sqrt(np.mean(x * x)))

    def _reset_resampler(self, rate: int) -> None:
        from scipy.signal import butter
        self._rate = rate
        self._b, self._a = butter(4, min(0.99, 7000.0 / (rate / 2.0)))
        self._zi = np.zeros(max(len(self._a), len(self._b)) - 1)
        self._last = 0.0
        self._phase = 0.0

    def _to_16k(self, mono: np.ndarray) -> np.ndarray:
        from scipy.signal import lfilter
        if self._rate == RATE:
            return mono.astype(np.float32)
        y, self._zi = lfilter(self._b, self._a, mono.astype(np.float64), zi=self._zi)
        step = self._rate / RATE
        pos = np.arange(self._phase, len(y), step)
        ext = np.concatenate([[self._last], y])
        out = np.interp(pos + 1.0, np.arange(len(ext)), ext).astype(np.float32)
        self._phase = (pos[-1] + step - len(y)) if len(pos) else self._phase - len(y)
        self._last = float(y[-1])
        return out

    def _run(self) -> None:
        if sys.platform != "win32":
            return self._run_pulse()
        try:
            import pyaudiowpatch as pa
        except Exception as e:                                  # library not installed: no echo cancellation, nothing else breaks
            self.error = f"PyAudioWPatch missing ({e})"
            return
        try:
            p = pa.PyAudio()
        except Exception as e:
            self.error = f"Audio system unavailable ({e})"
            return
        stream = None
        current = None
        try:
            while not self._stop.is_set():
                try:
                    dev = p.get_default_wasapi_loopback()
                except Exception as e:
                    dev = None
                    self.error = f"No loopback device ({e})"
                if dev is not None and (stream is None or dev["index"] != current):
                    if stream is not None:
                        try:
                            stream.stop_stream(); stream.close()
                        except Exception:
                            pass
                        stream = None
                    try:
                        rate, ch = int(dev["defaultSampleRate"]), int(dev["maxInputChannels"])
                        self._reset_resampler(rate)

                        def cb(data, frames, tinfo, status, ch=ch):
                            try:
                                x = np.frombuffer(data, dtype=np.float32)
                                if ch > 1:
                                    x = x[: len(x) // ch * ch].reshape(-1, ch).mean(axis=1)
                                self._push(self._to_16k(x))
                            except Exception:
                                pass
                            return (None, pa.paContinue)
                        stream = p.open(format=pa.paFloat32, channels=ch, rate=rate, input=True, input_device_index=dev["index"],
                                        frames_per_buffer=int(rate * 0.01), stream_callback=cb)
                        current, self.device, self.error = dev["index"], dev["name"], ""
                    except Exception as e:
                        self.error = f"Couldn't open the loopback device ({e})"
                        self.device = ""
                        current = None
                self._stop.wait(2.0)                            # re-check the default output every 2 s (headphones plugged in ...)
        finally:
            try:
                if stream is not None:
                    stream.stop_stream(); stream.close()
                p.terminate()
            except Exception:
                pass
            self.device = ""


    def _run_pulse(self) -> None:
        """Linux: record the "monitor" of the default output (what the speakers / headset play) with parec, already as 16 kHz mono.
        Works with PulseAudio and with PipeWire (its pulse server).  Restarted if it ends, e.g. when the output device changes."""
        if not shutil.which("parec"):
            self.error = "parec missing (install pulseaudio-utils)"
            return
        while not self._stop.is_set():
            try:
                proc = subprocess.Popen(["parec", "--device=@DEFAULT_MONITOR@", "--format=float32le", f"--rate={RATE}", "--channels=1",
                                         "--raw", "--latency-msec=20"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            except Exception as e:                                                   # noqa: BLE001
                self.error, self.device = f"Couldn't start parec ({e})", ""
                return
            self._rate = RATE
            self.device, self.error = "default output (monitor)", ""
            got = 0
            try:
                while not self._stop.is_set():
                    data = proc.stdout.read1(4 * 320) if hasattr(proc.stdout, "read1") else proc.stdout.read(4 * 320)
                    if not data:
                        break
                    got += len(data)
                    data = data[: len(data) // 4 * 4]
                    if data:
                        self._push(np.frombuffer(data, dtype="<f4").astype(np.float32))
            finally:
                try:
                    proc.kill(); proc.wait(2)
                except Exception:                                                    # noqa: BLE001
                    pass
            if self._stop.is_set():
                break
            if not got:                                                              # no sound server / no monitor: give up quietly
                self.error, self.device = "No monitor of the speakers (is PulseAudio or PipeWire running?)", ""
                return
            self._stop.wait(1.0)
        self.device = ""


# ------------------------------------------------------------------------------------------------ delay tracking
def gcc_phat(mic: np.ndarray, ref: np.ndarray, max_lag: int, f_lo: float = 250.0, f_hi: float = 3800.0):
    """Delay d (samples, 0..max_lag) such that mic[t] ~ ref[t - d].  `ref` must hold len(mic) + max_lag samples, ending at the same
    instant as `mic`.  Returns (d, quality) - quality is peak height over the typical level of the correlation (>~8 is trustworthy)."""
    n = len(mic)
    nfft = 1 << int(np.ceil(np.log2(len(ref) + n)))
    M = np.fft.rfft(mic * np.hanning(n), nfft)
    R = np.fft.rfft(ref * np.hanning(len(ref)), nfft)
    f = np.fft.rfftfreq(nfft, 1.0 / RATE)
    band = ((f >= f_lo) & (f <= f_hi)).astype(np.float64)
    cross = R * np.conj(M)
    cross = cross / (np.abs(cross) + 1e-9) * band             # phase transform: only timing, not loudness / reverb colouring
    cc = np.fft.irfft(cross, nfft)
    seg = np.abs(cc[:max_lag + 1])                            # seg[j]: ref[t + j] ~ mic[t]  ->  d = max_lag - j
    j = int(np.argmax(seg))
    quality = float(seg[j] / (np.median(seg) + 1e-12))
    return int(max_lag - j), quality


class DelayTracker:
    """Keeps the bulk delay between the reference and the microphone up to date while something is playing."""

    WINDOW = 3 * RATE            # analysis window
    EVERY = 20                   # blocks between estimates (~0.65 s)
    MIN_QUALITY = 6.0

    def __init__(self):
        self.delay: int | None = None
        self.quality = 0.0
        self._cand: int | None = None
        self._cand_n = 0

    def update(self, mic_hist: np.ndarray, loop: Loopback, mi_end: int) -> None:
        mic = mic_hist[-self.WINDOW:]
        if len(mic) < self.WINDOW:
            return
        ref = loop.range(mi_end - self.WINDOW - MAX_LAG, mi_end)
        if np.sqrt(np.mean(ref * ref)) < 3e-4:
            return
        d, q = gcc_phat(mic, ref, MAX_LAG)
        self.quality = q
        if q < self.MIN_QUALITY:
            return
        if self.delay is None:
            self.delay = d
        elif abs(d - self.delay) > int(0.006 * RATE):             # moved by more than 6 ms: believe it after two agreeing estimates
            if self._cand is not None and abs(d - self._cand) <= int(0.004 * RATE):
                self._cand_n += 1
            else:
                self._cand, self._cand_n = d, 1
            if self._cand_n >= 2:
                self.delay, self._cand, self._cand_n = d, None, 0
        else:
            self.delay = int(round(0.7 * self.delay + 0.3 * d))      # follow slow drift smoothly
            self._cand, self._cand_n = None, 0


# ------------------------------------------------------------------------------------------------ the filter
class EchoCanceller:
    """PBFDAF adaptive echo canceller (overlap-save).  `process(mic, ref)` takes aligned 512-sample blocks."""

    def __init__(self, strength: float = 0.5, parts: int = PARTS, block: int = BLOCK):
        self.B, self.P = block, parts
        self.mu = float(strength)
        self.reset()

    def reset(self) -> None:
        B, P = self.B, self.P
        self.W = np.zeros((P, B + 1), dtype=np.complex64)
        self.X = np.zeros((P, B + 1), dtype=np.complex64)
        self.ref_prev = np.zeros(B, dtype=np.float32)
        self.power = np.full(B + 1, 1e-3, dtype=np.float32)
        self.ratio_avg = 0.0
        self.ref_en: list[float] = []
        self.freeze = 0
        self.n = 0
        self.trips: list[int] = []

    def process(self, mic: np.ndarray, ref: np.ndarray) -> np.ndarray:
        B = self.B
        frame = np.concatenate([self.ref_prev, ref]).astype(np.float32)
        self.ref_prev = ref.astype(np.float32)
        self.X = np.roll(self.X, 1, axis=0)
        self.X[0] = np.fft.rfft(frame)
        y = np.fft.irfft((self.W * self.X).sum(axis=0), n=2 * B)[B:].astype(np.float32)
        e = mic - y
        inst = (np.abs(self.X) ** 2).sum(axis=0).astype(np.float32)
        self.power = 0.9 * self.power + 0.1 * inst
        e_en = float(np.mean(e * e)) + 1e-12
        m_en = float(np.mean(mic * mic)) + 1e-12
        self.ref_en.append(float(np.mean(ref * ref)))
        if len(self.ref_en) > 10:
            self.ref_en.pop(0)
        self.n += 1
        ref_m = max(self.ref_en)                                   # loudest recent block: a syllable onset must not look like new speech
        if ref_m <= 1e-7:
            self.ratio_avg, self.trips = 0.0, []                    # playback stopped: forget the old residual level
        # double-talk guard: the residual is judged RELATIVE to the reference energy; a sudden jump of that ratio means something the
        # reference can't explain - you started speaking - so adaptation freezes for ~0.25 s and the filter never learns your voice
        if ref_m > 1e-7:
            ratio = e_en / ref_m
            if self.ratio_avg == 0:
                self.ratio_avg = ratio
            elif self.freeze == 0 and ratio > 8.0 * self.ratio_avg and e_en > 0.5 * m_en:
                self.trips = [t for t in self.trips if self.n - t < 80] + [self.n]
                if len(self.trips) >= 4:                          # keeps "detecting speech": really the echo path changed - relearn
                    self.trips, self.ratio_avg = [], 0.0
                else:
                    self.freeze = 8
            self.ratio_avg = (0.9 if self.freeze == 0 else 0.995) * self.ratio_avg + (0.1 if self.freeze == 0 else 0.005) * ratio
        if self.freeze > 0:
            self.freeze -= 1
        elif ref_m > 1e-7:
            E = np.fft.rfft(np.concatenate([np.zeros(B, dtype=np.float32), e]))
            G = self.mu * np.conj(self.X) * E[None, :] / (np.maximum(self.power, inst)[None, :] + 1e-6)   # never a step bigger than mu
            self.W = self.W + G.astype(np.complex64)
            w = np.fft.irfft(self.W, n=2 * B, axis=1)         # gradient constraint: keep the filters causal (first B taps of each)
            w[:, B:] = 0.0
            self.W = np.fft.rfft(w, axis=1).astype(np.complex64)
        if e_en > 1.2 * m_en:                                      # the filter would make this block worse (still learning): keep the mic
            return mic
        return np.clip(e, -1.0, 1.0)


# ------------------------------------------------------------------------------------------------ engine facade
class AEC:
    """Used by the engine: `process(block)` returns the block with the computer's own audio removed (or unchanged)."""

    ACTIVE_RMS = 3e-4

    def __init__(self, settings):
        self.s = settings
        self.loop = Loopback()
        self.canc = EchoCanceller(settings.echo_strength)
        self.tracker = DelayTracker()
        self._hist = np.zeros(0, dtype=np.float32)
        self._origin: int | None = None          # loopback sample count when the first mic block arrived (both clocks start together)
        self._mi = 0                             # microphone samples seen
        self._blocks = 0
        self._hold = 0
        self.active = False                      # True while the PC is playing audio and cancellation is applied

    def start(self) -> None:
        if self.s.echo_cancel:
            self.loop.start()

    def stop(self) -> None:
        self.loop.stop()

    def sync(self) -> None:
        """Apply a changed setting."""
        self.canc.mu = float(self.s.echo_strength)
        if self.s.echo_cancel:
            self.loop.start()
        else:
            self.loop.stop()

    @property
    def delay_ms(self) -> float | None:
        return None if self.tracker.delay is None else self.tracker.delay * 1000.0 / RATE

    def process(self, mic: np.ndarray) -> np.ndarray:
        if not self.s.echo_cancel or not self.loop.running:
            self.active = False
            return mic
        try:
            if self._origin is None:
                self._origin = self.loop.now_index()
            self._mi += len(mic)
            self._blocks += 1
            self._hist = np.concatenate([self._hist, mic])[-(DelayTracker.WINDOW + BLOCK):]
            mi_end = self._origin + self._mi                  # absolute index (in the loopback's counting) of the end of this block
            if self._blocks % DelayTracker.EVERY == 0 and self.loop.level > 1e-4:
                self.tracker.update(self._hist, self.loop, mi_end)
            d = self.tracker.delay
            if d is None:
                self.active = False
                return mic
            end = mi_end - d + LEAD
            ref = self.loop.range(end - len(mic), end)
            if float(np.sqrt(np.mean(ref * ref))) > self.ACTIVE_RMS:
                self._hold = PARTS + 6                      # keep processing while the echo tail rings out
            if self._hold <= 0:
                self.active = False
                return mic
            self._hold -= 1
            self.active = True
            return self.canc.process(mic, ref)
        except Exception:
            self.active = False
            return mic
