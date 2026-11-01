"""The local LLM (via Ollama) that writes meeting notes from a transcript."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

CHUNK = 450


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
_gpu_cache: tuple[str, int] | None = None


def gpu_info() -> tuple[str, int]:
    """(name, memory in MB) of the NVIDIA graphics card with the most memory, or ("", 0) when there is none / it can't be read."""
    global _gpu_cache
    if _gpu_cache is not None:
        return _gpu_cache
    name, mb = "", 0
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=4,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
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


def recommend_llm() -> tuple[str, str]:
    """(model, one-line reason) for this PC, from the graphics card memory."""
    board, shared = jetson_info()
    if board:                                                        # the speech model needs about 1 GB of the same memory
        if shared >= 7000:
            return "qwen3:4b-instruct", f"{board}, {round(shared / 1024)} GB shared memory: a mid-size model fits next to the speech model"
        return "qwen2.5:1.5b-instruct", f"{board}, {round(shared / 1024)} GB shared memory: a light model leaves room for the speech model"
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

    @property
    def model(self) -> str:
        """The model in use: the one chosen in Settings, or (when that is empty) the recommendation for this PC."""
        return (self.s.llm_model or "").strip() or recommend_llm()[0]

    def _post(self, path: str, body: dict, timeout: float) -> dict:
        req = urllib.request.Request(self.s.llm_url.rstrip("/") + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(self.s.llm_url.rstrip("/") + "/api/tags", timeout=1.5) as r:
                names = [m["name"] for m in json.loads(r.read()).get("models", [])]
            model = self.model
            ok = any(n == model or n.split(":")[0] == model for n in names)
            self.last_error = "" if ok else f"Model '{model}' not installed (run: ollama pull {model})"
            return ok
        except Exception as e:
            self.last_error = f"Ollama not reachable at {self.s.llm_url} ({e})"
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
            with urllib.request.urlopen(self.s.llm_url.rstrip("/") + "/api/tags", timeout=1.5):
                return True
        except Exception:
            return False

    def installed_models(self) -> list[str]:
        with urllib.request.urlopen(self.s.llm_url.rstrip("/") + "/api/tags", timeout=3) as r:
            return [m["name"] for m in json.loads(r.read()).get("models", [])]

    def setup(self, progress=lambda text: None) -> tuple[bool, str]:
        """Make the notes LLM work: find Ollama, start its server if it isn't running, download the model if it isn't there,
        then do a test request.  `progress(text)` is called with human-readable status.  Returns (ok, message)."""
        exe = self.find_ollama()
        if not self.server_up():
            if not exe:
                return False, ("Ollama isn't installed (or can't be found). Install it from https://ollama.com/download, start it once, "
                               "then click 'Set up the LLM' again. Without it Transcriber still records and transcribes; only the notes need it.")
            progress("Starting Ollama...")
            try:
                detach = (dict(creationflags=0x08000000 | 0x00000008) if sys.platform == "win32"      # no console window, detached
                          else dict(start_new_session=True))
                subprocess.Popen([exe, "serve"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **detach)
            except OSError as e:
                return False, f"Couldn't start Ollama ({e})"
            for _ in range(40):
                if self.server_up():
                    break
                time.sleep(0.5)
            else:
                return False, "Ollama was started but isn't answering at " + self.s.llm_url + " - is another address configured?"
        model = self.model
        try:
            have = self.installed_models()
        except Exception as e:                                                        # noqa: BLE001
            return False, f"Couldn't ask Ollama which models are installed ({e})"
        if not any(n == model or n.split(":")[0] == model for n in have):
            progress(f"Downloading the model '{model}' (a couple of GB, one time)...")
            try:
                req = urllib.request.Request(self.s.llm_url.rstrip("/") + "/api/pull", data=json.dumps({"name": model, "stream": True}).encode(),
                                             headers={"Content-Type": "application/json"})
                last = ""
                with urllib.request.urlopen(req, timeout=3600) as r:
                    for line in r:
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
        return True, f"LLM ready. Test: \u201c{out}\u201d"

    def generate(self, system: str, user: str, max_tokens: int = 500, temperature: float = 0.2, timeout: float = 240) -> str:
        """One general chat request (used by the meeting-notes writer).  Raises RuntimeError when the model can't answer."""
        return self.generate_full(system, user, max_tokens, temperature, timeout)[0]

    def generate_full(self, system: str, user: str, max_tokens: int = 500, temperature: float = 0.2, timeout: float = 300,
                      num_ctx: int = 8192) -> tuple[str, bool]:
        """(answer, cut_off): cut_off is True when the answer stopped because it reached max_tokens (so it is incomplete)."""
        try:
            resp = self._post("/api/chat", {
                "model": self.model, "stream": False, "keep_alive": "30m", "think": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": temperature, "num_ctx": num_ctx, "repeat_penalty": 1.1, "num_predict": max_tokens},
            }, timeout)
            return resp["message"]["content"], resp.get("done_reason") == "length"
        except Exception as e:                                                        # noqa: BLE001
            self.last_error = f"LLM request failed: {e}"
            raise RuntimeError(self.last_error) from e

    def warmup(self) -> None:
        try:
            self._post("/api/generate", {"model": self.model, "prompt": "", "keep_alive": "30m"}, 60)
        except Exception:
            pass
