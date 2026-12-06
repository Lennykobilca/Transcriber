"""Settings persistence (JSON under %APPDATA%/Transcriber on Windows, ~/.local/share/Transcriber on Linux)."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

APP_NAME = "Transcriber"
if sys.platform == "win32":
    APP_DIR = Path(os.environ.get("APPDATA", Path.home())) / APP_NAME
else:
    APP_DIR = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / APP_NAME
SETTINGS_FILE = APP_DIR / "settings.json"


@dataclass
class Settings:
    mic_device: str = ""              # "" = system default, else device name
    asr_model: str = "nemo-parakeet-tdt-0.6b-v2"
    asr_precision: str = "int8"       # "int8" | "fp32"
    mic_hotkey: str = "ctrl+alt+m"    # hard microphone on/off
    transcribe_hotkey: str = "ctrl+alt+r"    # start / stop recording
    transcribe_max_min: int = 180            # a recording stops by itself after this many minutes (0 = never)
    transcribe_label_speakers: bool = True   # after a recording: work out who said what ("Speaker 1", "Speaker 2", "You")
    transcribe_speaker_method: str = "better"  # "better" = sherpa-onnx neural speaker detection (small one-time model download), "basic" = built in
    transcribe_num_speakers: int = 0         # 0 = find the number of speakers automatically (set on the Transcribe tab)
    transcribe_auto_notes: bool = True       # after a recording: write notes with the LLM (needs it to be switched on in Settings)
    transcribe_keep_audio: bool = True       # keep recording.wav next to the transcript
    transcribe_keep_transcript: bool = True  # False = keep only the notes: the transcript etc. are deleted once notes.md is written (never before)
    transcribe_pc_audio: bool = True         # also record the computer's own sound (the other people on a video call), mixed with the microphone
    transcribe_separate: bool = True         # ...and recognise your microphone and the computer's sound separately, so you talking over the
                                             # video / the caller isn't lost (only while both have sound; back to one pass if it falls behind)
    recordings_dir: str = ""                 # where new recordings are saved ("" = the "transcripts" folder next to settings.json); e.g. a OneDrive or Box folder
    postproc_threads: int = 0                # CPU threads for the speaker analysis: 0 = automatic. Not in the Settings screen - only for overriding it here
    notes_prompt_bullets: str = ""           # "" = the built-in prompt (see notes.py); otherwise your own: how each part of the conversation becomes bullet points
    notes_prompt_merge: str = ""             # "" = built-in; how bullet points of consecutive parts are combined (long recordings only)
    notes_prompt_summary: str = ""           # "" = built-in; how the final summary / key points / decisions / action items are written
    llm_enabled: bool = True
    ai_setup_offered: bool = False     # the one-time "Set up the AI now?" question has been asked
    ai_gpu_offered: bool = False       # the one-time "use the graphics card for the AI?" question has been asked
    llm_url: str = "http://localhost:11434"
    llm_model: str = ""                  # "" = automatic: the model recommended for this PC's graphics card (llm.recommend_llm)
    mic_plan: dict = field(default_factory=dict)   # microphone name -> index of the way of opening it that actually delivers sound
    mic_channel: dict = field(default_factory=dict)  # microphone name -> channel to record (0 = first); not there = automatic
    layout: str = "auto"               # auto / compact (small touch screens: big buttons, transcript beside them) / normal
    window_w: int = 0                 # remembered main-window size (0 = default, fitted to the screen)
    window_h: int = 0
    window_x: int = -32768            # remembered main-window position (-32768 = never moved: open centred on the screen)
    window_y: int = -32768

    @classmethod
    def load(cls) -> "Settings":
        s = cls()
        try:
            data = json.loads(SETTINGS_FILE.read_text("utf-8"))
            for k, v in data.items():
                if hasattr(s, k):
                    setattr(s, k, v)
        except (OSError, ValueError):
            pass
        return s

    def save(self) -> None:
        APP_DIR.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(json.dumps(asdict(self), indent=2), "utf-8")
