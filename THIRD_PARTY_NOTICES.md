# Third-party components

Transcriber is built on the open-source software and openly licensed models below.

| Component | Used for | License |
|---|---|---|
| NVIDIA Parakeet TDT 0.6B v2 / v3 | speech recognition (downloaded on first start) | CC-BY-4.0 - credit NVIDIA, link the license, say it was converted to ONNX / quantised |
| NVIDIA Canary 1B v2 (optional) | larger multilingual speech model | CC-BY-4.0 (the older Canary 1B is non-commercial and is NOT used) |
| onnx-asr | running the speech models | MIT |
| ONNX Runtime | model inference | MIT |
| Silero VAD | voice activity detection (training your voice profile) | MIT |
| WeSpeaker ResNet34 (VoxCeleb) | voiceprints (speaker labels, recognising you) | CC-BY-4.0 (model), Apache-2.0 (code) |
| pyannote segmentation 3.0 | who is speaking when | MIT |
| sherpa-onnx project | publishes the ONNX versions of the two speaker models (downloaded from its GitHub releases) | Apache-2.0 |
| PySide6 / Qt for Python | user interface | LGPL-3.0 (dynamically linked: keep the Qt files separate and replaceable) |
| NumPy, SciPy | signal processing, speaker clustering | BSD-3-Clause |
| sounddevice / PortAudio | microphone capture | MIT |
| PyAudioWPatch (Windows) | records the computer's sound (WASAPI loopback) for video calls | MIT |
| parec / pulseaudio-utils (Linux, system package) | records the computer's sound for video calls | LGPL-2.1 (not shipped; installed by install.sh) |
| keyboard | global hotkeys | MIT |
| huggingface_hub | model downloads | Apache-2.0 |
| Ollama (optional: installed by the user, by the installer, or downloaded from its official GitHub release by "Set up the AI") | meeting notes | MIT |
| Qwen3 (default notes model, installed by the user) | meeting notes | Apache-2.0 |

Before selling Transcriber, re-check the license of any model you add or change the default to (the model page on Hugging Face shows it).
