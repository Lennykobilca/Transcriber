"""Microphone capture (device switching) and streaming voice-activity detection."""
from __future__ import annotations

import queue
import sys
from typing import Callable

import numpy as np
import sounddevice as sd

IS_WINDOWS = sys.platform == "win32"
SAMPLE_RATE = 16000
BLOCK = 512                      # 32 ms @ 16 kHz - exactly what Silero VAD wants
BLOCK_SEC = BLOCK / SAMPLE_RATE

# Microphones whose best channel is known: (part of the device name, lower case) -> index of the channel to record.
# reSpeaker XVF3800 (2-channel USB firmware): the left channel is processed with a lot of gain and clips on loud speech; the right one
# carries the same voices about 7 dB lower with headroom.  Measured on a two-person test recording: the right channel transcribed more
# words correctly, and its speakers were told apart correctly also with the automatic speaker count (the left one gave 3 for 2 people).
KNOWN_CHANNEL = {"xvf3800": 1}
CLIP = 0.99                      # a sample this loud has (nearly) hit the top: the sound was cut off
SWITCH_DB = 6.0                  # automatic channel choice: another channel must be this much better, steadily, before we move to it


def known_channel(name: str) -> int | None:
    n = (name or "").lower()
    return next((ch for key, ch in KNOWN_CHANNEL.items() if key in n), None)


def channel_count(device_name: str) -> int:
    """How many channels this microphone delivers (0 when it can't be found)."""
    try:
        dev = _resolve_device(device_name)
        info = sd.query_devices(dev if dev is not None else sd.default.device[0])
        return max(0, int(info["max_input_channels"]))
    except Exception:                                                              # noqa: BLE001
        return 0


def _wasapi() -> tuple[int, dict] | None:
    """(index, info) of the Windows WASAPI host API - its devices are exactly the *active* microphones Windows lists in Settings."""
    try:
        for i, api in enumerate(sd.query_hostapis()):
            if "wasapi" in api["name"].lower():
                return i, api
    except Exception:
        pass
    return None


def _input_devices() -> list[tuple[int, dict, str]]:
    """[(device index, info, host api name)] for every input device, best host API first."""
    out = []
    try:
        apis = {i: a["name"] for i, a in enumerate(sd.query_hostapis())}
        for idx, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] >= 1:
                out.append((idx, d, apis.get(d["hostapi"], "")))
    except Exception:
        pass
    return out


def device_signature() -> tuple:
    """The microphones Windows has right now, read LIVE (PortAudio's own list is a snapshot taken at start-up).  Cheap enough to poll:
    a change of this value means a microphone was plugged in or removed.  Linux: the sound cards the kernel knows (/proc/asound/cards)."""
    if not IS_WINDOWS:
        try:
            with open("/proc/asound/cards", encoding="utf-8", errors="replace") as f:
                return tuple(ln.strip() for ln in f if ln.strip())
        except OSError:
            return ()
    try:
        import ctypes
        from ctypes import wintypes

        class WAVEINCAPSW(ctypes.Structure):
            _fields_ = [("wMid", wintypes.WORD), ("wPid", wintypes.WORD), ("vDriverVersion", wintypes.UINT), ("szPname", ctypes.c_wchar * 32),
                        ("dwFormats", wintypes.DWORD), ("wChannels", wintypes.WORD), ("wReserved1", wintypes.WORD)]
        winmm = ctypes.WinDLL("winmm")
        names = []
        for i in range(winmm.waveInGetNumDevs()):
            caps = WAVEINCAPSW()
            if winmm.waveInGetDevCapsW(i, ctypes.byref(caps), ctypes.sizeof(caps)) == 0:
                names.append(caps.szPname)
        return tuple(names)
    except Exception:                                                              # noqa: BLE001
        return ()


def reinit_portaudio() -> None:
    """Make PortAudio look at the devices again (it only enumerates them once).  The caller must have stopped every stream first."""
    try:
        sd._terminate()
        sd._initialize()
    except Exception:                                                              # noqa: BLE001
        pass


def list_input_devices() -> list[str]:
    """Microphones as Windows Settings shows them: the active capture endpoints (WASAPI).  The other Windows audio APIs list every
    device several times, plus raw driver inputs ("Stereo Mix", "Line In" ...) that Settings doesn't offer.  Falls back to MME names.
    Linux: every input PortAudio offers (through ALSA: the sound cards, plus "pulse" / "pipewire" / "default", which follow the desktop's choice)."""
    if not IS_WINDOWS:
        return sorted({d["name"].strip() for _i, d, _api in _input_devices()}, key=str.lower)
    w = _wasapi()
    if w is not None:
        names = sorted({d["name"].strip() for _i, d, api in _input_devices() if api == w[1]["name"]}, key=str.lower)
        if names:
            return names
    names = {d["name"].strip() for _i, d, api in _input_devices() if api == "MME"}
    return sorted((n for n in names if "sound mapper" not in n.lower() and "primary sound" not in n.lower()), key=str.lower)


def default_input_name() -> str:
    """Name of the microphone Windows currently uses as its default."""
    w = _wasapi()
    try:
        if w is not None and w[1]["default_input_device"] >= 0:
            return sd.query_devices(w[1]["default_input_device"])["name"].strip()
        return sd.query_devices(sd.default.device[0])["name"].strip()
    except Exception:
        return ""


def _resolve_device(name: str) -> int | None:
    """Device index for a saved microphone name (WASAPI first; older saved names were cut to 31 characters by the MME API)."""
    w = _wasapi()
    if not name:
        if w is not None and w[1]["default_input_device"] >= 0:
            return w[1]["default_input_device"]
        return None
    cands = []
    for idx, d, api in _input_devices():
        dn = d["name"].strip()
        rank = 0 if (w is not None and api == w[1]["name"]) else {"MME": 1, "Windows DirectSound": 2}.get(api, 3)
        if dn == name:
            cands.append((rank, 0, idx))
        elif dn.startswith(name) or name.startswith(dn):
            cands.append((rank, 1, idx))
    return min(cands)[2] if cands else None


class Mic:
    """Pushes fixed 512-sample float32 mono blocks (16 kHz) to `on_block` from the PortAudio thread.
    Opens the microphone the most compatible way that works: WASAPI with Windows doing the rate conversion, else the device's own rate
    (resampled here), else its own channel layout.  `peak` / `frames` / `how` describe what is actually arriving (used to spot a silent mic)."""

    def __init__(self, on_block: Callable[[np.ndarray], None]):
        self._on_block = on_block
        self._stream: sd.InputStream | None = None
        self._rate = SAMPLE_RATE
        self._channels = 1
        self._use_channel: int | None = None
        self.channel: int = -1                     # the channel chosen in Settings for this microphone (-1 = automatic)
        self._cur_ch: int | None = None            # automatic choice: the channel being recorded now
        self._ch_clip = np.zeros(8)
        self._carry = np.zeros(0, dtype=np.float32)
        self.device_name = ""
        self.device_label = ""
        self.how = ""
        self.peak = 0.0
        self.frames = 0
        self.plan_idx = 0
        self.plan_len = 1
        self._ch_energy = np.zeros(8)

    # -- public -----------------------------------------------------------------------------
    def plan(self, device_name: str) -> list[tuple[str, int | None, dict]]:
        """Every way of opening this microphone, most compatible first: [(label, device index, open arguments)].  If one opens fine but
        delivers only silence (some laptop microphone arrays do that), the engine moves on to the next."""
        dev = _resolve_device(device_name)
        if dev is None and device_name:
            raise RuntimeError(f"Microphone '{device_name}' not found")
        info = sd.query_devices(dev if dev is not None else sd.default.device[0])
        native, chans = int(info["default_samplerate"]), max(1, int(info["max_input_channels"]))
        api = sd.query_hostapis(info["hostapi"])["name"]
        out: list[tuple[str, int | None, dict]] = []
        chosen = self.channel if self.channel >= 0 else None
        ch = chosen if chosen is not None else known_channel(info["name"])
        if ch is not None and chans > ch:                                                # a channel chosen in Settings, or known to be best: that one first
            why = "chosen in Settings" if chosen is not None else "the best one for this microphone"
            out.append((f"{api}, {native} Hz, channel {ch + 1} of {chans} ({why})", dev,
                        dict(rate=native, channels=min(chans, 8), use_channel=ch)))
        if "wasapi" in api.lower():
            out.append(("WASAPI, Windows converts to 16 kHz", dev, dict(rate=SAMPLE_RATE, channels=1, wasapi=True)))
            out.append((f"WASAPI, {native} Hz, all {min(chans, 8)} channels", dev, dict(rate=native, channels=min(chans, 8))))
        else:
            out.append((f"{api}, 16 kHz", dev, dict(rate=SAMPLE_RATE, channels=1)))
            out.append((f"{api}, {native} Hz", dev, dict(rate=native, channels=min(chans, 2))))
        base = info["name"].strip()
        for idx, d, other in _input_devices():                                           # the same microphone through the other Windows audio APIs
            if idx != dev and other != api and d["name"].strip()[:28] == base[:28] and "wdm" not in other.lower():
                out.append((f"{other}, 16 kHz", idx, dict(rate=SAMPLE_RATE, channels=1)))
                out.append((f"{other}, {int(d['default_samplerate'])} Hz", idx, dict(rate=int(d["default_samplerate"]), channels=min(2, int(d["max_input_channels"])))))
        return out

    def start(self, device_name: str = "", first: int = 0) -> None:
        """Open the microphone using the first plan entry (from index `first`) that opens without an error."""
        self.stop()
        self.device_name = device_name
        plan = self.plan(device_name)
        self.plan_len = len(plan)
        info = sd.query_devices(plan[0][1] if plan[0][1] is not None else sd.default.device[0])
        self.device_label = info["name"].strip()
        last = None
        for i in range(min(first, len(plan) - 1), len(plan)):
            label, dev, kw = plan[i]
            try:
                self._open(dev, **kw)
                self.plan_idx = i
                self.how = f"{label} ({self.device_label})"
                return
            except Exception as e:                                           # noqa: BLE001 - try the next way of opening it
                last = e
                self.stop()
        raise RuntimeError(f"Couldn't open '{self.device_label}': {last}")

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        self._carry = np.zeros(0, dtype=np.float32)

    # -- internals --------------------------------------------------------------------------
    def _open(self, dev: int | None, rate: int, channels: int, wasapi: bool = False, use_channel: int | None = None) -> None:
        self._rate, self._channels, self._use_channel = rate, channels, use_channel
        self._cur_ch, self._ch_energy, self._ch_clip = None, np.zeros(8), np.zeros(8)
        self.peak, self.frames = 0.0, 0
        blocksize = BLOCK if rate == SAMPLE_RATE else int(BLOCK * rate / SAMPLE_RATE)
        extra = sd.WasapiSettings(auto_convert=True) if wasapi else None
        self._stream = sd.InputStream(device=dev, samplerate=rate, channels=channels, dtype="float32", blocksize=blocksize,
                                      callback=self._callback, extra_settings=extra)
        self._stream.start()

    def _callback(self, indata, frames, time_info, status) -> None:
        if status and getattr(status, "input_overflow", False):
            self.overflows = getattr(self, "overflows", 0) + 1                        # the system's buffer filled up before we read it: audio was lost
        if self._use_channel is not None and indata.shape[1] > self._use_channel:
            x = indata[:, self._use_channel]                                       # the channel known to be best for this microphone
        elif indata.shape[1] == 1:
            x = indata[:, 0]
        else:
            x = indata[:, self._auto_channel(indata)]
        x = x.astype(np.float32, copy=True)
        self.frames += len(x)
        if len(x):
            self.peak = max(self.peak, float(np.max(np.abs(x))))
        if self._rate != SAMPLE_RATE:
            n_out = int(round(len(x) * SAMPLE_RATE / self._rate))
            x = np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)
        x = np.concatenate([self._carry, x])
        while len(x) >= BLOCK:
            self._on_block(x[:BLOCK])
            x = x[BLOCK:]
        self._carry = x

    def _auto_channel(self, indata) -> int:
        """A microphone array with no known best channel: record the channel that carries the sound best - loud, but not cut off at the
        top (clipped sound distorts voices, which makes speakers harder to tell apart) - and stay on it.  Changing channels mid-recording
        changes how every voice sounds, so another channel must be clearly better (SWITCH_DB), for a couple of seconds, before we move."""
        n = min(indata.shape[1], len(self._ch_energy))
        x = indata[:, :n].astype(np.float64)
        self._ch_energy[:n] = 0.98 * self._ch_energy[:n] + 0.02 * np.sqrt(np.mean(x ** 2, axis=0))
        self._ch_clip[:n] = 0.98 * self._ch_clip[:n] + 0.02 * np.mean(np.abs(x) >= CLIP, axis=0)
        score = 20 * np.log10(self._ch_energy[:n] + 1e-9) - 1500 * self._ch_clip[:n]    # (0.5 % of the samples clipped costs 7.5 dB)
        best = int(np.argmax(score))
        if self._cur_ch is None or self._cur_ch >= n or score[best] > score[self._cur_ch] + SWITCH_DB:
            self._cur_ch = best
        return self._cur_ch


class SileroVAD:
    """Stateful frame-by-frame Silero VAD (ONNX)."""

    def __init__(self, model_path: str):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = 1
        self._sess = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._ctx = np.zeros(64, dtype=np.float32)

    def prob(self, block: np.ndarray) -> float:
        x = np.concatenate([self._ctx, block])[None, :].astype(np.float32)
        out, self._state = self._sess.run(["output", "stateN"], {"input": x, "state": self._state,
                                                                  "sr": np.array(SAMPLE_RATE, dtype=np.int64)})
        self._ctx = block[-64:]
        return float(out[0, 0])


def make_queue() -> "queue.Queue[np.ndarray]":
    return queue.Queue(maxsize=1000)
