"""The engine: microphone -> Transcribe mode (recording, transcript, speaker labels, notes).  Nothing is ever typed into other programs and
there are no voice commands; the microphone only feeds a recording (and the level meter)."""
from __future__ import annotations

import json
import queue
import threading
import time
from typing import Callable

import numpy as np

from . import audio, cpuinfo, diarize, notes as notes_mod, sherpa_diar, thermal
from .asr import ASR
from .audio import BLOCK, SAMPLE_RATE, Mic, SileroVAD
from . import config
from .config import APP_NAME, Settings
from .cpuinfo import auto_threads
from .incremental import LiveDiarizer
from .pcmix import PcMixer
from .llm import LLM
from .transcribe import Transcriber
from .voicematch import VoiceMatcher

Emit = Callable[[str, object], None]



def keep_only_notes(folder) -> None:
    """Settings "Keep after each recording: notes only": delete everything in a recording's folder except notes.md.  Only called once
    notes.md has been written, so a recording is never lost because the notes failed."""
    from pathlib import Path
    for f in Path(folder).iterdir():
        if f.is_file() and f.name != "notes.md":
            try:
                f.unlink()
            except OSError as e:
                print(f"[keep] couldn't delete {f.name}: {e!r}", flush=True)

class Engine:
    def __init__(self, settings: Settings, emit: Emit):
        self.s = settings
        self.emit = emit
        self.asr: ASR | None = None
        self.llm = LLM(settings)
        self.voice = VoiceMatcher(settings)       # your voice profile: the speaker who sounds like you is labelled "You"
        self.mic = Mic(self._on_block)
        self.capture: list | None = None          # while not None, mic blocks are collected (training your voice profile)
        self._q: queue.Queue = queue.Queue(maxsize=1000)
        self._running = False
        self.mic_muted = False                    # hard switch: the microphone stream is closed
        self._mic_check_at = 0.0
        self._mic_started_at = 0.0
        self._mic_fallback_running = False
        self._rescan_lock = threading.Lock()
        self.transcriber: Transcriber | None = None
        self._heavy = threading.Lock()
        self._heavy_busy = 0                      # speaker-label / notes jobs running right now (for the temperature log)
        self.blocks_seen = 0
        self.defer_while_recording = cpuinfo.is_jetson()   # labels / notes of a finished recording wait while the next one records
        self.thermal = thermal.ThermalLog(config.APP_DIR / "thermal.csv", self._thermal_state)

    # ---------------------------------------------------------------- lifecycle ------------
    def load_models(self) -> None:
        self.emit("status", f"Loading speech model... (the very first start downloads about 650 MB - please keep {APP_NAME} open)")
        self.asr = ASR(self.s.asr_model, self.s.asr_precision)
        self.asr.load(progress=lambda t: self.emit("status", t))
        self.emit("status", "Ready")
        self.emit("models_ready", True)
        if self.voice.profiles:
            threading.Thread(target=self.voice.load, daemon=True, name="voice-model").start()

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        threading.Thread(target=self._loop, daemon=True, name="audio-loop").start()
        self.thermal.start()
        self.start_mic()
        if self.s.llm_enabled:
            self.llm.start_async()                                                         # (Transcriber's own Ollama, when it has one)

    def stop(self) -> None:
        self._running = False
        self.thermal.stop()
        self.mic.stop()
        self.llm.shutdown()

    # ---------------------------------------------------------------- microphone -----------
    def set_mic_muted(self, muted: bool) -> None:
        """The physical on/off switch (button / hotkey / tray): muted = the microphone is closed completely."""
        self.mic_muted = muted
        if muted:
            self.mic.stop()
        else:
            self.start_mic()
        self.emit("mic_muted", muted)

    def toggle_mic_muted(self) -> None:
        self.set_mic_muted(not self.mic_muted)

    def start_mic(self) -> None:
        if self.mic_muted:
            return
        try:
            dev = self.s.mic_device
            if dev and audio._resolve_device(dev) is None:               # unplugged: carry on with the default until it comes back
                self.emit("status", f"'{dev}' isn't connected - using the system default microphone until it is")
                dev = ""
            self.mic.channel = int(self.s.mic_channel.get(dev, -1))                 # (Settings > Recording > Microphone channel)
            self.mic.start(dev, first=int(self.s.mic_plan.get(self.s.mic_device or '', 0)) if dev else 0)
            self._mic_started_at = time.time()
            self._mic_check_at = time.time() + 3.5                   # a few seconds from now: is anything actually arriving?
            print(f"[mic] {self.mic.how}", flush=True)                    # (ends up in transcriber.log in the packaged app)
            self.emit("mic", f"{self.mic.device_label or self.s.mic_device or 'System default'}  [{self.mic.how}]")
        except Exception as e:
            self.emit("error", f"Microphone error: {e}")

    def _mic_fallback(self) -> None:
        """The microphone opened but delivers pure silence: try each remaining way of opening it for ~1.5 s and keep the first that
        produces sound.  If none does, go back to the default way and let the red banner explain (Windows privacy, muted, virtual)."""
        dev = self.s.mic_device
        try:
            first = self.mic.plan_idx
            total = self.mic.plan_len
            for i in range(first + 1, total):
                if self.mic_muted or dev != self.s.mic_device:
                    return
                self.mic.start(dev, first=i)
                time.sleep(1.6)
                if self.mic.peak >= 1e-6 and self.mic.frames:
                    self.s.mic_plan[dev or ""] = self.mic.plan_idx
                    try:
                        self.s.save()
                    except OSError:
                        pass
                    self.emit("mic", f"{self.mic.device_label}  [{self.mic.how}]")
                    self.emit("status", "Microphone is working now (using a different way of opening it)")
                    print(f"[mic] fallback worked: {self.mic.how}", flush=True)
                    return
            self.mic.start(dev, first=0)
            self._mic_check_at = 0.0
            self.emit("error", f"No sound is arriving from '{self.mic.device_label}' however it is opened. Windows may be blocking microphone access "
                               "(Settings > Privacy & security > Microphone > let desktop apps use it), or it is muted, unplugged or a virtual device. "
                               "Pick another microphone at the top of the window.")
        except Exception as e:                                                          # noqa: BLE001
            self.emit("error", f"Microphone fallback failed: {e}")
        finally:
            self._mic_fallback_running = False

    def mic_state(self) -> tuple[str, str]:
        """('ok' | 'starting' | 'muted' | 'none' | 'silent', explanation) - what is really arriving from the microphone."""
        if self.mic_muted:
            return "muted", ""
        if not self._running or not self._mic_started_at:
            return "starting", ""
        if time.time() - self._mic_started_at < 4.0:
            return "starting", ""
        name = self.mic.device_label or self.s.mic_device or "the microphone"
        if self.mic.frames == 0:
            return "none", f"'{name}' opened but is not delivering any audio."
        if self.mic.peak < 1e-6:
            return "silent", f"'{name}' delivers only silence."
        return "ok", ""

    def rescan_devices(self) -> None:
        """A microphone was plugged in or removed: have PortAudio list the devices again and re-open the microphone (your chosen one
        if it is connected, otherwise the system default).  Runs off the UI thread."""
        with self._rescan_lock:
            self.mic.stop()
            audio.reinit_portaudio()
            self.start_mic()
        self.emit("mics_changed", True)

    def set_device(self, name: str) -> None:
        self.s.mic_device = name
        self.start_mic()

    # ---------------------------------------------------------------- transcribe mode ----
    def _transcriber(self) -> Transcriber:
        if self.transcriber is None:
            self.transcriber = Transcriber(self.asr, self.emit)
            self.transcriber.on_finished = self._after_transcription
            self.transcriber.diarizer_factory = self._make_live_diarizer
        self.transcriber.keep_audio = self.s.transcribe_keep_audio
        self.transcriber.temp_audio = self.s.transcribe_label_speakers     # (not keeping the audio: it is still written, for the speaker labels, then deleted)
        self.transcriber.save_to = self.s.recordings_dir
        self.transcriber.mixer_factory = (lambda: PcMixer(self.s)) if self.s.transcribe_pc_audio else None
        self.transcriber.separate = bool(getattr(self.s, "transcribe_separate", True))
        self.transcriber.max_minutes = self.s.transcribe_max_min
        return self.transcriber

    def start_transcribing(self) -> None:
        """Record a long conversation to a transcript."""
        if not (self.asr and self.asr.ready):
            self.emit("error", "The speech model is still loading - try again in a moment")
            return
        if self.mic_muted:
            self.emit("error", "The microphone is switched off (hard switch) - turn it on first")
            return
        t = self._transcriber()
        if t.running:
            return
        t.start()
        self.emit("status", "Transcribe mode: recording... (stop it with the Stop button, the tray menu or the hotkey)")

    def stop_transcribing(self) -> None:
        if self.transcriber is not None and self.transcriber.running:
            self.transcriber.stop()

    def toggle_transcribing(self) -> None:
        if self.transcriber is not None and self.transcriber.running:
            self.stop_transcribing()
        else:
            self.start_transcribing()

    def transcribe_file(self, path: str) -> None:
        if not (self.asr and self.asr.ready):
            self.emit("error", "The speech model is still loading - try again in a moment")
            return
        self._transcriber().transcribe_file(path)

    # ---- after a recording: who said what, and notes
    def _make_live_diarizer(self):
        """The speaker analyser that works through a recording while it is still going (None when speaker labels are off or unavailable)."""
        if (not self.s.transcribe_label_speakers or self.s.transcribe_speaker_method == "basic" or not sherpa_diar.available()):
            return None
        final = auto_threads(self.s.postproc_threads)
        return LiveDiarizer(self.voice.embedder, auto_threads(self.s.postproc_threads, background=True), final)

    def _after_transcription(self, folder, audio=None, diar=None) -> None:
        """Runs in the background once every piece is transcribed."""
        if self.s.transcribe_label_speakers:
            self.label_speakers(folder, audio, diar=diar)
        elif diar is not None:
            diar.cancel()
        from pathlib import Path
        folder = Path(folder)
        if not self.s.transcribe_keep_audio:
            (folder / "recording.wav").unlink(missing_ok=True)                       # (only written for the speaker labels)
        notes_ok = False
        if self.s.transcribe_auto_notes:
            if self.s.llm_enabled:
                notes_ok = self.make_notes(folder)
            else:
                self.emit("status", "Transcript saved. (Notes need the LLM: switch it on in Settings, then click Make notes)")
        if not self.s.transcribe_keep_transcript:
            if notes_ok and (folder / "notes.md").exists():
                keep_only_notes(folder)
                self.emit("transcribe_progress", "Notes saved (notes.md) - the transcript was deleted (Settings: keep notes only)")
            else:
                self.emit("status", "The transcript was kept: there are no notes yet (Settings says keep notes only, but they weren't written)")

    def _me_vector(self):
        """The centre of your trained voice profile (so your speaker can be called 'You'), or None."""
        p = self.voice.profile(self.s.mic_device)
        if not p:
            return None
        c = np.asarray(p["embeds"], dtype=np.float32).mean(axis=0)
        return c / (np.linalg.norm(c) + 1e-9)

    def recording_now(self) -> bool:
        return self.transcriber is not None and self.transcriber.running

    def _thermal_state(self) -> tuple[str, str]:
        rec, heavy = self.recording_now(), self._heavy_busy > 0
        what = "recording + labels/notes" if rec and heavy else "recording" if rec else "labels/notes" if heavy else ""
        folder = self.transcriber.folder if self.transcriber is not None else None
        return what, folder.name if folder else ""

    def _wait_for_recording_to_end(self, poll: float = 1.0) -> None:
        """On a Jetson the speaker labels and notes of a finished recording wait while a new recording runs: both at once keep every core
        busy and the board overheats and slows down.  They start as soon as that recording is stopped."""
        if not self.defer_while_recording or not self.recording_now():
            return
        self.emit("status", "Speaker labels and notes of the previous recording will be made when this recording ends (keeps the board cool)")
        while self.recording_now():
            time.sleep(poll)

    def _heavy_job(self, fn, *args):
        """Speaker labelling and note writing are heavy: they run one at a time, in the order they were asked for (e.g. when a new
        recording is stopped while the previous one is still being processed)."""
        if not self._heavy.acquire(blocking=False):
            self.emit("transcribe_progress", "Waiting for the previous speaker-label / notes job to finish...")
            self._heavy.acquire()
        try:
            self._wait_for_recording_to_end()
            self._heavy_busy += 1
            try:
                return fn(*args)
            finally:
                self._heavy_busy -= 1
        finally:
            self._heavy.release()

    def label_speakers(self, folder, audio=None, n_speakers: int | None = None, diar=None) -> bool:
        return self._heavy_job(self._label_speakers, folder, audio, n_speakers, diar)

    def make_notes(self, folder) -> bool:
        return self._heavy_job(self._make_notes, folder)

    def _label_speakers(self, folder, audio=None, n_speakers: int | None = None, diar=None) -> bool:
        from pathlib import Path
        from .transcribe import read_wav_16k
        folder = Path(folder)
        src = None
        try:
            data = json.loads((folder / "words.json").read_text("utf-8"))
            words = [(float(t), w) for t, w in data["words"]]
            src = data.get("src") if len(data.get("src") or []) == len(words) else None   # where each word was heard (video calls)
        except (OSError, ValueError, KeyError):
            words = []
        if not words:
            self.emit("error", "Speaker labels need the word timings of a recording made with Transcribe mode (this folder has none).")
            return False
        voice_ok = self.voice.ready or self.voice.load()                              # (also used to recognise YOU in the better method)
        self.emit("transcribe_progress", "Working out who is speaking...")
        n = self.s.transcribe_num_speakers if n_speakers is None else n_speakers
        say = lambda t: self.emit("transcribe_progress", t)                          # noqa: E731
        result = None
        # 1. voiceprints measured while recording (live analyser), or kept from an earlier run: grouping them takes a moment, no audio needed
        wins = None
        if diar is not None:
            try:
                say("Finishing the speaker analysis...")
                wins = diar.finish()
                diarize.save_windows(folder, wins)
            except Exception as e:                                                   # noqa: BLE001
                print(f"[speakers] live analysis unusable, doing it again from the recording: {e}", flush=True)
        if wins is None and self.s.transcribe_speaker_method != "basic":
            wins = diarize.load_windows(folder)
        if wins is not None:
            segs = diarize.group_windows(wins, n, diarize.NEURAL_DISTANCE)
            result = diarize.diarize_segments(words, segs, wins=wins, me=self._me_vector() if voice_ok else None, src=src)
        # 2. otherwise analyse the whole recording now
        if result is None and audio is None:
            try:
                audio = read_wav_16k(str(folder / "recording.wav"))
            except Exception:                                                        # noqa: BLE001
                self.emit("error", "Speaker labels need the recording: switch on 'keep the audio recording' in Settings before recording.")
                return False
        if result is None and self.s.transcribe_speaker_method != "basic":
            try:
                threads = auto_threads(self.s.postproc_threads)
                if voice_ok:
                    # the segmentation network finds WHERE the speaker changes; who is who is decided by our own voice model
                    segs = sherpa_diar.segments(audio, 0, say, threads=threads)
                    wins = diarize.embed_windows(segs, audio, self.voice.embedder(threads) or self.voice.embed, say)
                    try:
                        diarize.save_windows(folder, wins)
                    except OSError:
                        pass
                    segs = diarize.group_windows(wins, n, diarize.NEURAL_DISTANCE)
                    result = diarize.diarize_segments(words, segs, wins=wins, me=self._me_vector(), src=src)
                else:
                    raise RuntimeError(self.voice.error or "the voice model couldn't be loaded")
            except Exception as e:                                                   # noqa: BLE001 - not installed / no internet for the first download / ...
                print(f"[speakers] better method unavailable: {e}", flush=True)
                self.emit("status", f"The better speaker detection isn't available ({e}) - using the basic method")
        if result is None:
            if not voice_ok:
                self.emit("error", self.voice.error or "The voice model couldn't be loaded")
                return False
            try:
                result = diarize.diarize(words, audio, self.voice.embed, n, progress=say, me=self._me_vector(), src=src)
            except Exception as e:                                                   # noqa: BLE001
                self.emit("error", f"Speaker labels failed: {e}")
                return False
        try:                                                                           # a video call recorded with the computer's sound:
            src = np.load(folder / "sources.npz")                                      # the speaker heard through your microphone is You
            result = diarize.you_by_source(result, src["mic"], src["pc"], float(src["frame"]))
        except (OSError, KeyError, ValueError):
            pass
        text = diarize.save(folder, result)
        self.emit("transcribe_speakers", {"folder": str(folder), "text": text, "speakers": result["speakers"], "shares": diarize.speaker_shares(result)})
        shares = ", ".join(f"{result['speakers'][k]} {v * 100:.0f}%" for k, v in sorted(diarize.speaker_shares(result).items(), key=lambda kv: -kv[1]))
        self.emit("transcribe_progress", f"Speaker labels done: {len(result['speakers'])} speaker(s) found ({shares}). Too many? Use Rename speakers... to merge two into one.")
        return True

    def rename_speakers(self, folder, names: dict, merges: dict | None = None) -> None:
        """names = {speaker id: new name}; merges = {speaker id: id of the speaker it really is}."""
        from pathlib import Path
        folder = Path(folder)
        result = diarize.load(folder)
        if not result:
            return
        if merges:
            result = diarize.merge_speakers(result, merges)
        for k, v in names.items():
            if str(k) in result["speakers"] and v.strip():
                result["speakers"][str(k)] = v.strip()
        text = diarize.save(folder, result)
        self.emit("transcribe_speakers", {"folder": str(folder), "text": text, "speakers": result["speakers"], "shares": diarize.speaker_shares(result)})

    def _make_notes(self, folder) -> bool:
        from pathlib import Path
        folder = Path(folder)
        src = folder / "transcript_speakers.txt"
        if not src.exists():
            src = folder / "transcript.txt"
        try:
            text = src.read_text("utf-8")
        except OSError:
            self.emit("error", "There is no transcript in that folder to write notes from.")
            return False
        text = "\n".join(ln for ln in text.splitlines() if not ln.startswith("Transcript - "))
        try:
            md = notes_mod.make_notes(self.llm, text, progress=lambda t: self.emit("transcribe_progress", t), title=folder.name)
        except RuntimeError as e:
            self.emit("error", f"Notes: {e}")
            return False
        finally:
            if self.llm.low_memory:
                self.llm.unload()                                                      # (low-memory computer: give the memory back for recording)
        (folder / "notes.md").write_text(md, "utf-8")
        self.emit("transcribe_notes", {"folder": str(folder), "text": md})
        self.emit("transcribe_progress", "Notes saved (notes.md)")
        return True


    # ---------------------------------------------------------------- audio loop -----------
    def _on_block(self, block: np.ndarray) -> None:        # PortAudio thread
        t = self.transcriber
        if t is not None and t.running:                     # recording: straight to the recording, never behind the loop below
            t.feed(block)
        try:
            self._q.put_nowait(block)
        except queue.Full:
            self.dropped_blocks = getattr(self, "dropped_blocks", 0) + 1     # the loop below fell more than 30 s behind

    def _report_lost_audio(self) -> None:
        """Note in the log when microphone audio was lost (the system's buffer overflowed, or the audio loop fell far behind)."""
        seen = (getattr(self.mic, "overflows", 0), getattr(self, "dropped_blocks", 0))
        if seen != getattr(self, "_lost_seen", (0, 0)):
            print(f"[mic] audio lost: {seen[0]} buffer overflow(s) in the system, {seen[1]} block(s) the audio loop couldn't keep up with "
                  f"({time.strftime('%H:%M:%S')})", flush=True)
            self._lost_seen = seen

    def _loop(self) -> None:
        n = 0
        while self._running:
            try:
                block = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            self.blocks_seen += 1
            n += 1
            if n % 2 == 0:
                self.emit("level", float(np.sqrt(np.mean(block * block))))
            if n % 150 == 0:
                self._report_lost_audio()
            if self._mic_check_at and time.time() >= self._mic_check_at:
                self._mic_check_at = 0.0
                if self.mic.frames and self.mic.peak < 1e-6 and not self._mic_fallback_running:
                    self._mic_fallback_running = True               # some microphones open fine but only deliver silence this way: try the others
                    threading.Thread(target=self._mic_fallback, daemon=True, name="mic-fallback").start()
                elif self.mic.frames and self.mic.peak < 1e-6:        # digital silence: not "quiet", but nothing at all
                    self.emit("error", f"No sound is arriving from '{self.mic.device_label}'. Windows may be blocking microphone access "
                                       "(Settings > Privacy & security > Microphone > let desktop apps use it), the microphone may be muted or "
                                       "unplugged, or it's a virtual device with no input. Pick another microphone at the top of the window.")
                elif not self.mic.frames:
                    self.emit("error", f"The microphone '{self.mic.device_label}' opened but delivered no audio. Try another microphone.")
            if self.transcriber is not None and self.transcriber.running:       # recording: everything goes into the transcript (fed by _on_block)
                continue
            if self.capture is not None:                  # training your voice profile: keep the audio
                self.capture.append(block.copy())

    # ---------------------------------------------------------------- your voice profile ---
    def enroll_from_audio(self, audio: np.ndarray, replace: bool) -> tuple[bool, str]:
        """Turn a recording of you talking into voiceprints for the current microphone.  Windows of ~3.5 s that are mostly speech
        (Silero VAD) each give one voiceprint."""
        if not self.voice.load():
            return False, self.voice.error or "The voice model isn't available"
        if not (self.asr and self.asr.ready):
            return False, "The speech model is still loading - try again in a moment"
        vad = SileroVAD(self.asr.vad_path)
        n = len(audio) // BLOCK * BLOCK
        speech = np.array([vad.prob(audio[i:i + BLOCK]) >= 0.5 for i in range(0, n, BLOCK)])
        win, hop = int(3.5 * SAMPLE_RATE) // BLOCK, int(1.75 * SAMPLE_RATE) // BLOCK
        embeds = []
        for a in range(0, max(1, len(speech) - win + 1), hop):
            if speech[a:a + win].mean() >= 0.7:
                e = self.voice.embed(audio[a * BLOCK:(a + win) * BLOCK])
                if e is not None:
                    embeds.append(e)
        if len(embeds) < 4:
            return False, f"Not enough clear speech ({speech.sum() * BLOCK / SAMPLE_RATE:.0f} s heard) - read the sentences aloud for about 20-30 seconds"
        total = self.voice.enroll(self.s.mic_device, embeds, replace)
        return True, f"Saved {len(embeds)} voiceprints ({total} in the profile) for '{self.voice.key(self.s.mic_device)}'"

    def start_capture(self) -> None:
        self.capture = []

    def stop_capture(self) -> np.ndarray:
        blocks, self.capture = self.capture or [], None
        return np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.float32)
