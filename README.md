# Transcriber

Records conversations - meetings, interviews, lectures - on Windows and Linux and turns them into a time-stamped transcript with
**who said what**, plus bullet-point notes and a summary. Speech recognition (NVIDIA Parakeet TDT 0.6B) runs **on your own PC**: no audio
leaves the machine.

![Transcriber running on a Jetson Orin Nano with a 7.9-inch screen and a reSpeaker microphone array](hardware/photo.jpg)

- **Download:** get the latest `Transcriber-<version>-win64.zip` or `Transcriber-<version>-linux.tar.gz` from the
  [Releases page](https://github.com/Lennykobilca/Transcriber/releases), then follow [Install](#install) below.
- **Build the meeting recorder:** the 3D-print files, parts list and assembly steps for the Jetson Orin Nano version are in
  [hardware/](hardware/README.md).
- **License:** the code is [MIT](LICENSE) and the 3D-print files are [CC BY 4.0](hardware/LICENSE); the models and libraries it uses
  keep their own licenses ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

Nothing is ever typed into other programs and there are no voice commands: Transcriber only records and transcribes.
Its settings, transcripts and voice profile are kept in `%APPDATA%\Transcriber` on Windows and `~/.local/share/Transcriber` on Linux.

## Install

You don't need anything installed first. The installer sets up the program, downloads the speech model (about 650 MB, once) and asks
whether to also install [Ollama](https://ollama.com) with a notes model that suits the machine (several GB; only needed for meeting notes -
everything else works without it, and it can be set up later from Settings).

**Windows 10 / 11 (64-bit)**: extract `Transcriber-<version>-win64.zip`, double-click **Install Transcriber.bat**. It installs for your
user only (no administrator rights), with Desktop and Start-menu icons. Remove it with Start menu -> *Uninstall Transcriber*.
Unattended: `powershell -ExecutionPolicy Bypass -File install.ps1 -Yes` (add `-NoOllama` to skip notes).

**Linux (Ubuntu / Debian, x86-64 or ARM64 - including the NVIDIA Jetson Orin Nano)**:

```
tar xzf Transcriber-<version>-linux.tar.gz
cd Transcriber-<version>-linux
./install.sh                # --yes: don't ask; --no-ollama: skip notes
```

It asks for your password once (system packages: Python, PortAudio, the libraries Qt needs), installs into
`~/.local/share/transcriber-app` with its own Python environment, and adds a menu entry, a Desktop icon and the `transcriber` command.
On a Jetson, Ollama's own installer sets up its GPU version. Remove it with `~/.local/share/transcriber-app/uninstall.sh`.
On Linux there are no global keyboard shortcuts (they need root there and don't work under Wayland): use the buttons or the tray icon.

Recordings, settings and your voice profile are kept when you uninstall: `%APPDATA%\Transcriber` on Windows, `~/.local/share/Transcriber` on Linux.

## Using it

- **Transcribe tab**
  - **Start transcribing** (or `Ctrl+Alt+R`, or the tray menu) records from the microphone chosen at the top; the button turns purple while it records. The transcript appears about every 30 seconds; stop it with the same button.
  - **Video and phone calls** (Zoom, Teams, Meet, Discord, ...): the computer's own sound is recorded too and mixed with your microphone, so the other people are in the transcript whether you use speakers or a headset. With speakers, the call's echo is taken out of your microphone so words aren't doubled, and the voice that came through your microphone is labelled *You*. When you talk over the video or the caller, your microphone and the computer's sound are recognised separately and merged sentence by sentence, so neither side is lost (Settings: *Transcribe my voice and the computer's sound separately*; it costs a second pass only while both have sound, and goes back to one pass by itself if the computer falls behind). On by default; switch it off in Settings (*Also record the computer's sound*). Linux needs PulseAudio or PipeWire (installed by `install.sh`); if the computer's sound can't be captured, the microphone alone is recorded.
  - **Speakers**: *Auto-detect*, or the number of people in the recording if you know it (1-10) - a fixed number makes the speaker labels more reliable. Changed your mind after a recording? Pick the new number and click **Label speakers**: the labels are redone in seconds.
  - **Transcribe an audio file...** works through an existing WAV recording.
  - **Open an earlier recording...**, **Label speakers**, **Rename speakers...** (also merges two "speakers" who are really one person), **Make notes**, **Copy notes**, **Open notes PDF**.
- **Small touch screens** (a 7.9-inch 1280 x 400 strip, an 800 x 480 display, ...): Transcriber switches to a compact layout by itself on a screen shorter than 600 or narrower than 700 pixels - big buttons in a panel with the transcript beside them (below them when the screen stands upright) and the recording timer / "Writing notes..." line right above the transcript, the window filling the screen, settings scrolled with a finger (scrolling never changes a drop-down list or number it passes over - tap it first). Settings > *Layout* forces compact or normal.
- **Level bar** (the green bar): shows sound above the room's own steady background (fans, air conditioning, a busy room). It learns that background from a running average of the level, which drops at once to anything quieter and rises only slowly (about 8 seconds), so in a noisy room the bar stays still until someone speaks, and a sentence doesn't count as background. This only affects the bar: what is recorded and transcribed is unchanged.
- **Microphone arrays** (several channels, e.g. a reSpeaker): Transcriber records the clearest channel that isn't cut off on loud speech and stays on it, so voices keep sounding the same and speakers are told apart reliably. For the reSpeaker XVF3800 that is channel 2: its channel 1 is boosted so much that loud speech clips (on a two-person test, channel 2 transcribed more words correctly and told the speakers apart also with *Auto-detect*). Settings > *Microphone channel* picks a channel by hand, remembered for each microphone.
- **Jetson boards** (Orin Nano, ...): long or back-to-back meetings keep the board's processor busy for hours, and when it gets too hot it slows itself down. So on a Jetson the speech and speaker models use at most 4 of its cores (2 for the speaker analysis while recording), and the speaker labels and notes of a recording that has ended wait while the next recording runs, then start as soon as it stops. A cooler fan setting helps too: in `/etc/nvfancontrol.conf` set `FAN_DEFAULT_PROFILE cool`, then `sudo rm /var/lib/nvfancontrol/status` and `sudo systemctl restart nvfancontrol`.
- **Temperature log** (Linux): while a recording, or its speaker labels and notes, are running, one line a minute goes into `~/.local/share/Transcriber/thermal.csv` - the temperatures, the processor and graphics clock speeds and the load - so you can see whether the board got hot and slowed down.
- **Settings tab**: speech model, the hotkeys, the recording time limit, where recordings are saved and what is kept of them, speaker detection, the notes LLM (Ollama) and its prompts, training your voice (so the labels can call you "You"), starting with Windows.

Every recording gets its own folder in `%APPDATA%\Transcriber\transcripts`: `recording.wav`, `sources.npz` (calls: how loud each side was), `transcript.txt`, `transcript_speakers.txt`, `notes.md` and `notes.pdf`.

- **Save recordings to** (Settings > Recording): new recordings go to the folder you choose instead, e.g. a OneDrive or Box folder, so
  they can be opened on other computers (on Linux, where neither has a sync app, a folder that rclone copies to the cloud). If that
  folder isn't there when a recording starts (a USB stick or network drive that isn't plugged in, no permission), the recording goes
  in the default folder and Transcriber says so. *Default* switches back. Recordings you already have stay where they are.
- **Keep after each recording**: *audio, transcript and notes* (everything), *transcript and notes* (no `recording.wav`; it is still
  written while recording for the speaker labels, then deleted) or *notes only* (just `notes.md`). The transcript is deleted only once
  the notes have been written, so if they can't be (the LLM is off, say) the transcript is kept and Transcriber says so.

**Notes** need [Ollama](https://ollama.com): *Settings -> Notes LLM -> Set up the AI (one click)* starts it and downloads the model for you. On a computer with 8 GB of memory or less, or any Jetson (where the graphics chip shares that memory), the model is loaded only while notes are written and unloaded straight afterwards and when Transcriber quits, so it never takes memory away from a recording; the first notes then take a few seconds longer to start. Elsewhere it is loaded at start and kept for 30 minutes.
The model it picks by itself follows the memory: on a Jetson, where the desktop, Transcriber and the notes model share one memory, an 8 GB board gets the light `qwen2.5:1.5b-instruct` (about 1.3 GB while writing; the 4B model left the board too little and it froze), 16 GB `qwen3:4b-instruct`, 32 GB and up `qwen3:8b`. Any model typed in Settings is used instead.
On Windows, when the PC has no Ollama, it downloads Transcriber's own copy instead (only the parts this PC's graphics card needs, from
Ollama's official GitHub release, into `%APPDATA%\Transcriber\ollama`; it runs privately on port 11440 while Transcriber is open and
*Remove Transcriber's AI engine* deletes it). It is also offered when an installed Ollama runs on the processor because it missed a
laptop's sleeping NVIDIA chip: the own copy wakes the card first and shares the installed Ollama's models. Without Ollama, everything else still works.

## Privacy

Audio is processed locally. The only network use is the one-time model downloads from Hugging Face (speech model, speaker-detection models,
voice model) and, if you use notes, calls to your own local Ollama server.

## For developers

```
python -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\python -m transcriber          # run from source  (run.bat does the same)
.venv\Scripts\python -m pytest tests          # tests that need no microphone, models or speakers
```

`run.bat` / `run_console.bat` start it from the `.venv` made above (`run_console.bat` keeps a console window open so you can see errors).

**Building the downloads** (on Windows): `packaging\build.bat` makes both `release\Transcriber-<version>-win64.zip` (PyInstaller build +
`packaging\install_files`) and `release\Transcriber-<version>-linux.tar.gz` (the source + bundled models + `packaging/linux/install.sh`).
`python packaging\make_release.py --linux-only` makes just the Linux archive. The installers call `Transcriber --download-models` and
`Transcriber --recommend-llm` (which notes model suits the machine).

Layout (`transcriber/`):

| File | What it does |
|---|---|
| `__main__.py` | start-up, hotkeys, `--diagnostics`, `--selftest` |
| `ui.py` | the window: Transcribe and Settings tabs, tray icon, voice-training dialog |
| `engine.py` | microphone -> recording; speaker labels and notes after a recording |
| `transcribe.py` | cuts the recording into pieces and transcribes them as it goes |
| `diarize.py`, `sherpa_diar.py`, `incremental.py` | who said what (speaker labels, analysed while recording) |
| `asr.py`, `audio.py`, `voicematch.py` | speech model, microphone, voiceprints |
| `pcmix.py`, `aec.py` | the computer's sound on calls: capture (WASAPI loopback / PulseAudio monitor), echo removal, mixing with the microphone |
| `llm.py`, `notes.py` | meeting notes via Ollama |
| `ollama_local.py` | Transcriber's own copy of Ollama (Windows): download, private server, graphics-card checks |
| `cpuinfo.py`, `thermal.py` | how many threads the models use; the temperature log |
| `config.py` | settings (`%APPDATA%\Transcriber\settings.json`) |

Third-party components: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
