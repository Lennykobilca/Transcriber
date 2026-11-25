"""The local LLM (via Ollama) that writes meeting notes from a transcript."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from . import ollama_local

CHUNK = 450
# One reading-window size for every request: Ollama keeps the model loaded as it is instead of reloading it, and 6,144 tokens fits the
# notes' biggest request while leaving room on an 8 GB graphics card.
NUM_CTX = 6144


def split_chunks(text: str, size: int = CHUNK) -> list[str]:
    """Split at sentence ends (else spaces) into pieces of at most ~size characters."""
    if len(text) <= size:
        return [text]
    out, cur = [], ""
    for sent in re.split(r"(?<=[.!?])\s+", text):
        while len(sent) > size:                       # unpunctuated run-on speech: cut at a space
            cut = sent.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            if cur:
                out.append(cur); cur = ""
            out.append(sent[:cut].strip()); sent = sent[cut:].strip()
        if cur and len(cur) + 1 + len(sent) > size:
            out.append(cur); cur = ""
        cur = f"{cur} {sent}".strip()
    if cur:
        out.append(cur)
    return [c for c in out if c]


# ---- which model suits this PC (all Apache-2.0 licensed, so fine for commercial use)
MODEL_CHOICES = [
    ("qwen3:8b", "Best quality - 5.2 GB download, wants a graphics card with 8 GB"),
    ("qwen3:4b-instruct", "Good quality - 2.5 GB, fits a 4-6 GB graphics card"),
    ("qwen2.5:1.5b-instruct", "Light and quick - 1 GB, any PC (also fine on the processor)"),
]
MODEL_GB = {"qwen3:8b": 5.2, "qwen3:4b-instruct": 2.5, "qwen2.5:1.5b-instruct": 1.0}
_gpu_cache: tuple[str, int] | None = None


def gpu_info() -> tuple[str, int]:
    """(name, memory in MB) of the NVIDIA graphics card with the most memory, or ("", 0) when there is none / it can't be read."""
    global _gpu_cache
    if _gpu_cache is not None:
        return _gpu_cache
    name, mb = "", 0
    try:
        out = ollama_local.nvidia_smi("name,memory.total")                         # (waits for a laptop's sleeping NVIDIA chip to wake up)
        for line in out.strip().splitlines():
            n, _, m = line.rpartition(",")
            if m.strip().isdigit() and int(m) > mb:
                name, mb = n.strip(), int(m)
    except Exception:                                                              # noqa: BLE001 - no NVIDIA driver, or nvidia-smi not found
        pass
    _gpu_cache = (name, mb)
    return _gpu_cache


def jetson_info() -> tuple[str, int]:
    """(board name, memory in MB) on an NVIDIA Jetson (Orin Nano, ...), or ("", 0) elsewhere.  A Jetson has no nvidia-smi: its GPU
    shares the board's memory with the processor."""
    try:
        with open("/proc/device-tree/model", encoding="utf-8", errors="replace") as f:
            model = f.read().replace("\x00", "").strip()
        if "jetson" not in model.lower() and "orin" not in model.lower():
            return "", 0
        with open("/proc/meminfo", encoding="utf-8") as f:
            kb = next(int(ln.split()[1]) for ln in f if ln.startswith("MemTotal:"))
        return model, kb // 1024
    except (OSError, StopIteration, ValueError):
        return "", 0


def total_memory_mb() -> int:
    """The computer's memory (RAM) in MB, or 0 when it can't be read."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = _MS(); ms.dwLength = ctypes.sizeof(_MS)
            return ms.ullTotalPhys // (1024 * 1024) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)) else 0
        with open("/proc/meminfo", encoding="utf-8") as f:
            return next(int(ln.split()[1]) for ln in f if ln.startswith("MemTotal:")) // 1024
    except Exception:                                                              # noqa: BLE001
        return 0


LOW_MEMORY_MB = 8704                     # 8 GB computers (they report a little under 8192) and anything smaller


def low_memory() -> bool:
    """A computer where the notes model must not sit in memory while you record: a Jetson (its graphics chip shares the board's memory
    with everything else) or any computer with 8 GB of memory or less.  There the model is loaded only while notes are written and
    unloaded straight afterwards; elsewhere it is loaded at start and kept for 30 minutes, so notes start at once."""
    if jetson_info()[0]:
        return True
    mb = total_memory_mb()
    return 0 < mb <= LOW_MEMORY_MB


def recommend_llm() -> tuple[str, str]:
    """(model, one-line reason) for this PC, from the graphics card memory."""
    board, shared = jetson_info()
    if board:
        # Shared ("unified") memory: the desktop, the screen, Transcriber with its speech model and the notes model all live in it.  Measured
        # on an 8 GB Orin Nano with its touch screen: about 4.2 GB is left with Transcriber running.  qwen3:4b-instruct needs 3.5-3.8 GB
        # while it writes (that left a few hundred MB and the board started swapping and froze); qwen2.5:1.5b-instruct needs 1.3 GB.
        gb = round(shared / 1024)
        if shared <= LOW_MEMORY_MB:
            return "qwen2.5:1.5b-instruct", f"{board}, {gb} GB shared memory: a light model leaves room for the desktop and the speech model"
        if shared < 24 * 1024:
            return "qwen3:4b-instruct", f"{board}, {gb} GB shared memory: a mid-size model fits next to the speech model"
        return "qwen3:8b", f"{board}, {gb} GB shared memory: room for the best model"
    name, mb = gpu_info()
    if mb >= 7500:
        return "qwen3:8b", f"{name}, {mb // 1024} GB: room for the best model"
    if mb >= 3500:
        return "qwen3:4b-instruct", f"{name}, {max(1, round(mb / 1024))} GB: a mid-size model fits well"
    if mb > 0:
        return "qwen2.5:1.5b-instruct", f"{name}, {max(1, round(mb / 1024))} GB: a light model keeps it quick"
    return "qwen2.5:1.5b-instruct", "no NVIDIA graphics card found: a light model keeps it quick on the processor"


class LLM:
    def __init__(self, settings):
        self.s = settings
        self.last_error = ""
        self.local = ollama_local.Server()          # Transcriber's own Ollama (only when it was set up with "Set up the AI")
        self._url = ""                              # its address while it is the one in use
        self._kicked = 0.0
        self._ext_cpu = False                       # the Ollama installed on this PC was seen running a model on the processor (NVIDIA card unused)

    @property
    def url(self) -> str:
        """The Ollama in use: Transcriber's own copy while that is running, else the address in Settings."""
        return (self._url or self.s.llm_url).rstrip("/")

    @property
    def model(self) -> str:
        """The model in use: the one chosen in Settings, or (when that is empty) the recommendation for this PC."""
        return (self.s.llm_model or "").strip() or recommend_llm()[0]

    def _post(self, path: str, body: dict, timeout: float) -> dict:
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/api/tags", timeout=1.5) as r:
                names = [m["name"] for m in json.loads(r.read()).get("models", [])]
            model = self.model
            ok = any(n == model or n.split(":")[0] == model for n in names)
            self.last_error = "" if ok else f"Model '{model}' not installed (run: ollama pull {model})"
            return ok
        except Exception as e:
            self.last_error = f"Ollama not reachable at {self.url} ({e})"
            self._kick()
            return False

    # ---------------------------------------------------------------- one-click setup ---------
    @staticmethod
    def find_ollama() -> str | None:
        """Path of ollama(.exe) if Ollama is installed (PATH, or its usual install folders)."""
        p = shutil.which("ollama")
        if p:
            return p
        for cand in (os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama", "ollama.exe"),
                     os.path.join(os.environ.get("ProgramFiles", ""), "Ollama", "ollama.exe"),
                     os.path.join(os.environ.get("ProgramFiles(x86)", ""), "Ollama", "ollama.exe"),
                     "/usr/local/bin/ollama", "/usr/bin/ollama"):
            if os.path.exists(cand):
                return cand
        return None

    def server_up(self) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/api/tags", timeout=1.5):
                return True
        except Exception:
            return False

    def _kick(self) -> None:
        """Transcriber's own Ollama isn't answering (not started yet, or it stopped): start it in the background (at most every 20 s)."""
        if ollama_local.is_installed() and time.time() - self._kicked > 20:
            self._kicked = time.time()
            threading.Thread(target=self.ensure_server, daemon=True, name="ai-start").start()

    def external_on_cpu(self) -> bool:
        """The Ollama installed on this PC runs on the processor although the PC has an NVIDIA card (a laptop's NVIDIA chip that was asleep
        when that Ollama started with Windows is missed until it restarts).  Transcriber's own copy, which wakes the card first, is used then."""
        return ollama_local.SUPPORTED and (self._ext_cpu or ollama_local.external_on_cpu(self.s.llm_url))

    def start_async(self) -> None:
        """At Transcriber's start: get Transcriber's own Ollama going if that is the one this PC uses (it takes a few seconds)."""
        if ollama_local.is_installed():
            self._kicked = time.time()
            threading.Thread(target=self.ensure_server, daemon=True, name="ai-start").start()

    def shutdown(self) -> None:
        if self.low_memory and self.s.llm_enabled:
            self.unload()                                                               # (the system's Ollama would keep it loaded after we quit)
        self.local.stop()

    def ensure_server(self) -> bool:
        """Make sure an Ollama answers: the one at the Settings address if it is running, else Transcriber's own copy (started privately on
        its own port), else an installed Ollama (started).  True when one answers."""
        if self._url and ollama_local.server_up(self._url):
            return True
        self._url = ""
        up = self.server_up()
        if up and not (ollama_local.is_installed() and self.external_on_cpu()):
            return True
        if ollama_local.is_installed():
            if self.local.start():
                self._url = ollama_local.URL
                if up:
                    print("[ai] the Ollama installed on this PC runs on the processor - using Transcriber's own copy on the graphics card instead", flush=True)
                return True
            return up                                                      # (it didn't start: the installed one, on the processor, still works)
        exe = self.find_ollama()
        if not exe:
            return False
        try:
            detach = (dict(creationflags=0x08000000 | 0x00000008) if sys.platform == "win32"      # no console window, detached
                      else dict(start_new_session=True))
            subprocess.Popen([exe, "serve"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **detach)
        except OSError:
            return False
        for _ in range(40):
            if self.server_up():
                return True
            time.sleep(0.5)
        return False

    def installed_models(self) -> list[str]:
        with urllib.request.urlopen(self.url + "/api/tags", timeout=3) as r:
            return [m["name"] for m in json.loads(r.read()).get("models", [])]

    def needs_download(self) -> bool:
        """True when "Set up the AI" will download something: Transcriber's own copy (this PC has no Ollama at all, or the installed one runs on
        the processor), or the graphics-card part Transcriber's copy lacks (it was set up while the NVIDIA chip wasn't found).  Never on Linux,
        where the installer sets up Ollama itself."""
        if not ollama_local.SUPPORTED:
            return False
        if ollama_local.is_installed():
            return bool(ollama_local.missing_gpu_runner())
        return not (self.server_up() or self.find_ollama()) or self.external_on_cpu()

    def setup(self, progress=lambda text: None, cancel: threading.Event | None = None) -> tuple[bool, str]:
        """Make the notes LLM work in one go: use the Ollama that is running or installed - or, when the PC has none (Windows), download
        Transcriber's own copy - then download the model if it isn't there and do a test request.  `progress(text)` gets human-readable status.
        Returns (ok, message)."""
        if ollama_local.missing_gpu_runner():                                      # add the graphics-card part, so it stops running on the processor
            self.local.stop()
            self._url = ""
            try:
                ollama_local.install(progress, cancel)                             # (files already there are kept: only the new part downloads)
            except RuntimeError as e:
                return False, ("Setup cancelled - nothing is used until you run it again." if str(e) == "cancelled"
                               else f"Couldn't download the graphics-card part of the AI engine: {e}")
        if not ollama_local.is_installed() and self.external_on_cpu():           # the installed Ollama ignores the NVIDIA card: Transcriber's own copy
            try:
                ollama_local.install(progress, cancel)
            except RuntimeError as e:
                return False, ("Setup cancelled - nothing is used until you run it again." if str(e) == "cancelled"
                               else f"Couldn't download the AI engine: {e}")
        progress("Starting the AI engine...")
        if not self.ensure_server():
            if self.find_ollama() is None and not ollama_local.is_installed():
                if not ollama_local.SUPPORTED:
                    return False, ("Ollama isn't installed. Install it with: curl -fsSL https://ollama.com/install.sh | sh  (or run install.sh "
                                   "again without --no-ollama), then click 'Set up the AI' again. Without it Transcriber still records and "
                                   "transcribes; only the notes need it.")
                try:
                    ollama_local.install(progress, cancel)
                except RuntimeError as e:
                    return False, ("Setup cancelled - nothing is used until you run it again." if str(e) == "cancelled"
                                   else f"Couldn't download the AI engine: {e}")
                progress("Starting the AI engine...")
                if not self.ensure_server():
                    return False, f"The AI engine was downloaded but didn't start (details: {ollama_local.LOG})"
            elif ollama_local.is_installed():
                return False, f"Transcriber's AI engine didn't start (details: {ollama_local.LOG}). Try Remove, then Set up again."
            else:
                return False, "Ollama was started but isn't answering at " + self.url + " - is another address configured?"
        model = self.model
        try:
            have = self.installed_models()
        except Exception as e:                                                        # noqa: BLE001
            return False, f"Couldn't ask Ollama which models are installed ({e})"
        if not any(n == model or n.split(":")[0] == model for n in have):
            progress(f"Downloading the model '{model}' (a couple of GB, one time)...")
            try:
                req = urllib.request.Request(self.url + "/api/pull", data=json.dumps({"model": model, "name": model, "stream": True}).encode(),
                                             headers={"Content-Type": "application/json"})
                last = ""
                with urllib.request.urlopen(req, timeout=3600) as r:
                    for line in r:
                        if cancel is not None and cancel.is_set():
                            return False, "Setup cancelled - the model download continues next time you click Set up."
                        d = json.loads(line)
                        if d.get("error"):
                            return False, f"Ollama couldn't download '{model}': {d['error']}"
                        total, done = d.get("total"), d.get("completed")
                        text = f"Downloading '{model}': {done * 100 // total}%" if total and done is not None else f"{model}: {d.get('status', '')}"
                        if text != last:
                            progress(text)
                            last = text
            except Exception as e:                                                    # noqa: BLE001
                return False, f"Downloading '{model}' failed ({e}). Check your internet connection and try again."
        progress("Testing...")
        self.warmup()
        try:
            out = self.generate("Answer in at most five words.", "Say that you are ready.", 20, timeout=120).strip()
        except RuntimeError:
            return False, f"Ollama and the model are there, but the test request failed: {self.last_error or 'no reply'}"
        finally:
            if self.low_memory:
                self.unload()
        return True, f"LLM ready. Test: “{out}”" + (" (this computer has little memory: the model is loaded only while notes are written)"
                                                     if self.low_memory else "")

    def generate(self, system: str, user: str, max_tokens: int = 500, temperature: float = 0.2, timeout: float = 240) -> str:
        """One general chat request (used by the meeting-notes writer).  Raises RuntimeError when the model can't answer."""
        return self.generate_full(system, user, max_tokens, temperature, timeout)[0]

    def generate_full(self, system: str, user: str, max_tokens: int = 500, temperature: float = 0.2, timeout: float = 300,
                      num_ctx: int = NUM_CTX) -> tuple[str, bool]:
        """(answer, cut_off): cut_off is True when the answer stopped because it reached max_tokens (so it is incomplete)."""
        try:
            resp = self._post("/api/chat", {
                "model": self.model, "stream": False, "keep_alive": self.keep_alive, "think": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": temperature, "num_ctx": num_ctx, "repeat_penalty": 1.1, "num_predict": max_tokens},
            }, timeout)
            return resp["message"]["content"], resp.get("done_reason") == "length"
        except Exception as e:                                                        # noqa: BLE001
            self.last_error = f"LLM request failed: {e}"
            raise RuntimeError(self.last_error) from e

    @property
    def keep_alive(self) -> str:
        """How long Ollama keeps the model loaded after a request: 30 minutes normally; 5 minutes on a low-memory computer, where
        Transcriber also unloads it itself as soon as the notes are written (the 5 minutes only cover the gaps between a notes job's requests)."""
        return "5m" if self.low_memory else "30m"

    @property
    def low_memory(self) -> bool:
        if getattr(self, "_low", None) is None:
            self._low = low_memory()
        return self._low

    def unload(self) -> None:
        """Take the model out of memory now (low-memory computers: after notes, after the setup test, when Transcriber quits)."""
        try:
            self._post("/api/generate", {"model": self.model, "keep_alive": 0}, 15)
            print(f"[ai] '{self.model}' unloaded (frees its memory for recording)", flush=True)
        except Exception:                                                              # noqa: BLE001 - not running / not loaded: nothing to free
            pass

    def warmup(self) -> None:
        if self.low_memory:                                                             # (it would sit in memory while you record: loaded for notes only)
            print("[ai] low-memory computer: the notes model is loaded only while notes are written", flush=True)
            return
        if ollama_local.is_installed():
            self.ensure_server()                                                        # (Transcriber's own Ollama may not be running yet)
        try:
            self._post("/api/generate", {"model": self.model, "prompt": "", "keep_alive": self.keep_alive, "options": {"num_ctx": NUM_CTX}}, 60)
        except Exception:
            return
        share = self.gpu_share()
        if share == 0 and not self._url and ollama_local.SUPPORTED and ollama_local.has_nvidia():   # the installed Ollama ignores the NVIDIA card
            self._ext_cpu = True
            if ollama_local.is_installed():
                self._kicked = time.time()
                threading.Thread(target=self.ensure_server, daemon=True, name="ai-start").start()
        if share is not None:
            print(f"[ai] '{self.model}' is loaded {round(share * 100)}% on the graphics card"
                  + (" - the rest runs on the processor (slower): a smaller model would fit completely" if 0 < share < 0.95 else
                     " - it runs on the processor (no graphics card in use)" if share == 0 else ""), flush=True)

    def gpu_share(self) -> float | None:
        """How much of the loaded model sits on the graphics card (0..1, from Ollama's /api/ps), or None when it isn't loaded / can't be asked."""
        try:
            with urllib.request.urlopen(self.url + "/api/ps", timeout=2) as r:
                models = json.loads(r.read()).get("models", [])
        except Exception:                                                              # noqa: BLE001
            return None
        for m in models:
            if m.get("name") == self.model or m.get("model") == self.model or m.get("name", "").split(":")[0] == self.model:
                size = m.get("size") or 0
                return (m.get("size_vram") or 0) / size if size else None
        return None
