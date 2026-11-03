"""Transcriber's own copy of Ollama (Windows), set up with one click (Settings -> "Set up the AI") when the PC doesn't have Ollama already,
or when the Ollama installed on it runs on the processor although the PC has an NVIDIA graphics card.

Only what this PC needs is downloaded, straight from Ollama's official release on GitHub: the remote zip is read with HTTP range requests,
so the core files (about 35 MB) are taken plus the ONE graphics-card set this PC can use - NVIDIA CUDA 13 (about 630 MB) or CUDA 12 for
older drivers / cards (about 930 MB), and the small Vulkan set (12 MB) for AMD / Intel graphics - instead of the whole 1.6 GB.  It goes into
%APPDATA%\\Transcriber\\ollama, runs privately on its own port (so it never clashes with an Ollama the user installs later, or with
VoiceDeck's own copy), keeps its models in its own folder (or shares the installed Ollama's), and is stopped when Transcriber closes (a
Windows job object makes sure of that even if Transcriber crashes).

On Linux the installer sets up Ollama itself (its official install script), so none of this is used there (SUPPORTED is False)."""
from __future__ import annotations

import ctypes
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

from .config import APP_DIR

SUPPORTED = sys.platform == "win32"
DIR = Path(os.environ.get("TRANSCRIBER_OLLAMA_DIR") or APP_DIR / "ollama")     # (the environment variable is for testing)
EXE = DIR / "ollama.exe"
MODELS = DIR / "models"
MARKER = DIR / "installed.json"
LOG = DIR / "server.log"
PORT = 11440                                                                       # (Ollama's own default is 11434, VoiceDeck's own copy uses 11439)
URL = f"http://127.0.0.1:{PORT}"
RELEASE_API = "https://api.github.com/repos/ollama/ollama/releases/latest"
RUNNERS = ("cuda_v12", "cuda_v13", "vulkan", "rocm", "mlx")                         # the graphics-card sets inside lib/ollama/
APPROX_MB = {"": 35, "cuda_v13": 35 + 12 + 634, "cuda_v12": 35 + 12 + 926}          # download size, for the "this downloads about ..." question
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)                                 # (0 elsewhere: Linux refuses any other value)


def asset_name() -> str:
    return "ollama-windows-arm64.zip" if platform.machine().upper() in ("ARM64", "AARCH64") else "ollama-windows-amd64.zip"


def nvidia_smi(query: str) -> str:
    """nvidia-smi's answer to a --query-gpu question ("" when there is no NVIDIA driver).  On a laptop the NVIDIA chip sleeps while it isn't
    needed and waking it can take several seconds, so this waits up to 20 s (and also looks where the driver puts it when it isn't on PATH)."""
    for exe in ("nvidia-smi", os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe"),
                os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe")):
        try:
            out = subprocess.run([exe, f"--query-gpu={query}", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                 timeout=20, creationflags=NO_WINDOW).stdout.strip()
        except Exception:                                                          # noqa: BLE001 - not there / timed out
            continue
        if out:
            return out
    return ""


def video_cards() -> list[tuple[str, str]]:
    """[(name, driver version)] of the graphics adapters Windows knows (also NVIDIA chips that nvidia-smi didn't answer for)."""
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "Get-CimInstance Win32_VideoController | % { $_.Name + '|' + $_.DriverVersion }"],
                             capture_output=True, text=True, timeout=20, creationflags=NO_WINDOW).stdout
    except Exception:                                                              # noqa: BLE001
        return []
    return [tuple(p.strip() for p in line.partition("|")[::2]) for line in out.splitlines() if "|" in line]


def nvidia_driver(windows_version: str) -> float:
    """NVIDIA's own driver number from Windows' driver version: "32.0.15.8097" -> 580.97 (the last five digits)."""
    digits = "".join(windows_version.split(".")[-2:])
    try:
        return int(digits[-5:]) / 100 if len(digits) >= 5 else 0.0
    except ValueError:
        return 0.0


def nvidia_runner() -> str:
    """Which NVIDIA set this PC can use: "cuda_v13" (driver 580 or newer and a card from 2018 on), "cuda_v12" (older), or "" (no NVIDIA card)."""
    out = nvidia_smi("driver_version,compute_cap")
    best = ""
    for line in out.splitlines():
        drv, _, cap = (p.strip() for p in line.partition(","))
        try:
            v13 = float(drv.split(".")[0]) >= 580 and float(cap) >= 7.5
        except ValueError:
            v13 = False
        best = "cuda_v13" if v13 else (best or "cuda_v12")
    if not best and any("nvidia" in name.lower() for name, _drv in video_cards()):
        best = "cuda_v12"                              # an NVIDIA chip nvidia-smi didn't answer for: CUDA 12 works with every card and driver it could be
    return best


_nv_cache: tuple[float, str] = (0.0, "")


def has_nvidia() -> str:
    """nvidia_runner(), remembered for 10 minutes (asking can take seconds while a laptop's NVIDIA chip wakes up)."""
    global _nv_cache
    if time.time() - _nv_cache[0] > 600:
        _nv_cache = (time.time(), nvidia_runner())
    return _nv_cache[1]


def wake_gpu() -> None:
    """Wake a laptop's sleeping NVIDIA chip (asking nvidia-smi anything does that), so Ollama finds it when it looks for graphics cards -
    Ollama looks only once, when it starts, and a chip still asleep then is missed until Ollama is restarted."""
    nvidia_smi("name")


def user_models_dir() -> Path | None:
    """The models folder of an Ollama installed on this PC (so Transcriber's copy can use those models instead of downloading them again)."""
    d = Path(os.environ["OLLAMA_MODELS"]) if os.environ.get("OLLAMA_MODELS") else Path.home() / ".ollama" / "models"
    return d if (d / "manifests").is_dir() else None


def models_dir() -> Path:
    """Where Transcriber's copy keeps its models: its own folder - unless that has none yet and the PC's own Ollama has some (shared then)."""
    if (MODELS / "manifests").is_dir():
        return MODELS
    return user_models_dir() or MODELS


def external_log() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", "")) / "Ollama" / "server.log"


def external_on_cpu(url: str) -> bool:
    """Is the Ollama installed on this PC (at `url`) running on the processor although this PC has an NVIDIA card?  From that Ollama's own
    log: the graphics cards it found when it last started (a laptop's NVIDIA chip that was asleep then is missed until it restarts)."""
    if not any(h in url for h in ("localhost:11434", "127.0.0.1:11434")) or not has_nvidia():
        return False
    try:
        text = external_log().read_bytes()[-400_000:].decode("utf-8", "replace")
    except OSError:
        return False
    i = text.rfind('msg="server config"')
    if i < 0 or "inference compute" not in text[i:]:
        return False                                   # (can't tell yet)
    return not compute_devices(text[i:])


def gpu_runner_installed() -> str:
    """The NVIDIA set in Transcriber's copy ("" = none: the processor, or Vulkan for AMD / Intel graphics)."""
    for sub in ("cuda_v13", "cuda_v12"):
        if (DIR / "lib" / "ollama" / sub).is_dir():
            return sub
    return ""


def missing_gpu_runner() -> str:
    """The NVIDIA set this PC needs but Transcriber's installed copy lacks (it was set up when the card wasn't found): "" when nothing is missing."""
    if not is_installed() or gpu_runner_installed():
        return ""
    return nvidia_runner()


def wanted(name: str, runner: str) -> bool:
    """Files of the release zip to extract: everything except the graphics-card sets this PC can't use (Vulkan is always taken - it is small)."""
    parts = name.split("/")
    if name.endswith("/"):
        return False
    if len(parts) >= 4 and parts[0] == "lib" and parts[1] == "ollama" and parts[2] in RUNNERS:
        return parts[2] in ("vulkan", runner)
    return True


def is_installed() -> bool:
    return SUPPORTED and MARKER.exists() and EXE.exists()


def installed_info() -> dict:
    try:
        return json.loads(MARKER.read_text("utf-8"))
    except Exception:                                                              # noqa: BLE001
        return {}


def approx_download_mb() -> int:
    if is_installed():                                 # only the missing graphics-card set
        return max(0, APPROX_MB.get(missing_gpu_runner(), 0) - APPROX_MB[""])
    return APPROX_MB.get(nvidia_runner(), APPROX_MB[""])


def latest_release() -> tuple[str, str, int]:
    """(version tag, download address, size) of the newest official Windows build."""
    req = urllib.request.Request(RELEASE_API, headers={"Accept": "application/vnd.github+json", "User-Agent": "Transcriber"})
    with urllib.request.urlopen(req, timeout=30) as r:
        rel = json.loads(r.read())
    for a in rel.get("assets", []):
        if a.get("name") == asset_name():
            return rel.get("tag_name", ""), a["browser_download_url"], int(a["size"])
    raise RuntimeError(f"Ollama's latest release has no {asset_name()}")


def install(progress: Callable[[str], None] = lambda _t: None, cancel: threading.Event | None = None) -> None:
    """Download + extract the parts of Ollama this PC needs.  Raises RuntimeError on failure (nothing half-installed is marked installed).
    Each file is checked against the zip's own checksum (CRC) as it is unpacked."""
    if not SUPPORTED:
        raise RuntimeError("Transcriber's own copy of Ollama is for Windows; on Linux, install Ollama with its install script (install.sh does this)")
    progress("Looking up the newest Ollama...")
    try:
        tag, url, size = latest_release()
        runner = nvidia_runner()
        zf = zipfile.ZipFile(RangeFile(url, size, block=8 << 20))
    except RuntimeError:
        raise
    except Exception as e:                                                         # noqa: BLE001
        raise RuntimeError(f"couldn't reach Ollama's download page ({e}). Check your internet connection and try again.") from e
    infos = [i for i in zf.infolist() if wanted(i.filename, runner)]
    total = sum(i.compress_size for i in infos)
    need = sum(i.file_size for i in infos) + 200 * 2**20
    DIR.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(DIR).free < need:
        raise RuntimeError(f"not enough free disk space (needs about {need / 2**30:.1f} GB on {DIR.anchor})")
    stop_strays()
    if MARKER.exists():
        MARKER.unlink()
    for sub in RUNNERS:                                                            # a set from an earlier install that this PC no longer uses
        old = DIR / "lib" / "ollama" / sub
        if old.is_dir() and sub not in ("vulkan", runner):
            shutil.rmtree(old, ignore_errors=True)
    done, t0 = 0, time.time()
    for info in infos:
        if cancel is not None and cancel.is_set():
            raise RuntimeError("cancelled")
        target = DIR / info.filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if not (target.exists() and target.stat().st_size == info.file_size):
            tmp = target.with_suffix(target.suffix + ".part")
            try:
                with zf.open(info) as src, open(tmp, "wb") as dst:
                    written = 0
                    while True:
                        if cancel is not None and cancel.is_set():
                            raise RuntimeError("cancelled")
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        dst.write(chunk)
                        written += len(chunk)
                        mb = (done + info.compress_size * written / max(1, info.file_size)) / 1e6
                        rate = mb / max(1.0, time.time() - t0)
                        progress(f"Downloading the AI engine (Ollama {tag}): {min(99, int(mb * 1e6 * 100 / max(1, total)))}% "
                                 f"({mb:.0f} of about {total / 1e6:.0f} MB, {rate:.1f} MB/s) - one time only")
            except zipfile.BadZipFile as e:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"a downloaded file was damaged ({info.filename}) - please try again") from e
            except Exception as e:                                                 # noqa: BLE001
                tmp.unlink(missing_ok=True)
                raise RuntimeError(str(e) if str(e) == "cancelled" else f"the download stopped ({e}) - please try again") from e
            os.replace(tmp, target)
        done += info.compress_size
    MODELS.mkdir(parents=True, exist_ok=True)
    MARKER.write_text(json.dumps({"version": tag, "runner": runner or "cpu", "files": len(infos), "mb": round(total / 1e6)}), "utf-8")
    progress(f"The AI engine (Ollama {tag}) is installed.")


def size_on_disk() -> int:
    return sum(p.stat().st_size for p in DIR.rglob("*") if p.is_file()) if DIR.exists() else 0


# ---------------------------------------------------------------------------------------------- download -----
class RangeFile(io.RawIOBase):
    """A read-only, seekable file that reads a remote URL with HTTP range requests (so zipfile can open a huge remote zip cheaply)."""

    def __init__(self, url: str, size: int | None = None, block: int = 1 << 20):
        self.url, self.pos, self.block = url, 0, block
        self.size = size if size is not None else self._head_size()
        self._cache: dict[int, bytes] = {}
        self.bytes_read = 0

    def _head_size(self) -> int:
        req = urllib.request.Request(self.url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            return int(r.headers["Content-Length"])

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _fetch(self, start: int, end: int) -> bytes:
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=90) as r:
                    data = r.read()
                self.bytes_read += len(data)
                return data
            except Exception:                                                        # noqa: BLE001 - retry a flaky connection
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return b""

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        done = 0
        while done < n:
            blk = (self.pos + done) // self.block
            if blk not in self._cache:
                if len(self._cache) > 8:
                    self._cache.pop(next(iter(self._cache)))
                s = blk * self.block
                self._cache[blk] = self._fetch(s, min(self.size - 1, s + self.block - 1))
            data = self._cache[blk]
            off = (self.pos + done) - blk * self.block
            take = min(n - done, len(data) - off)
            b[done:done + take] = data[off:off + take]
            done += take
        self.pos += n
        return n


# ---------------------------------------------------------------------------------------------- the private server -----
class _JobLimits(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64), ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", ctypes.c_uint32), ("SchedulingClass", ctypes.c_uint32)]


class _ExtLimits(ctypes.Structure):
    _fields_ = [("Basic", _JobLimits), ("IoInfo", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


def _kill_on_close_job():
    """A Windows job object that ends every process in it when Transcriber ends (normally or not).  None if it can't be made."""
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = ctypes.c_void_p
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _ExtLimits()
        info.Basic.LimitFlags = 0x2000                                             # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(ctypes.c_void_p(job), 9, ctypes.byref(info), ctypes.sizeof(info)):   # 9 = extended limits
            return None
        return job
    except Exception:                                                              # noqa: BLE001
        return None


def server_up(url: str = URL, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(url + "/api/version", timeout=timeout):
            return True
    except Exception:                                                              # noqa: BLE001
        return False


def stop_strays() -> None:
    """End a private server left over from an earlier Transcriber run (only ours: matched by its program path)."""
    if os.name != "nt":
        return
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command",
                        "Get-CimInstance Win32_Process | ? { $_.ExecutablePath -and $_.ExecutablePath.StartsWith('" + str(DIR).replace("'", "''")
                        + "', 'OrdinalIgnoreCase') } | % { Stop-Process -Id $_.ProcessId -Force }"],
                       capture_output=True, timeout=20, creationflags=NO_WINDOW)
    except Exception:                                                              # noqa: BLE001
        pass


class Server:
    """Starts / stops Transcriber's private Ollama."""

    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self._job = None
        self._log_start = 0
        self._lock = threading.Lock()

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, wait: float = 30.0) -> bool:
        """Start it (if it isn't already) and wait until it answers.  True when it is answering.  When this PC has an NVIDIA card, the card
        is woken first, and if Ollama still didn't find it the server is started once more."""
        with self._lock:
            if server_up():
                return True
            if not is_installed():
                return False
            if not self._start(wait):
                return False
            if has_nvidia() and gpu_runner_installed() and not self._found_gpu():
                print("[ai] the private Ollama didn't find the NVIDIA card - waking it and starting again", flush=True)
                self._stop()
                if not self._start(wait):
                    return False
                self._found_gpu()
            return True

    def _found_gpu(self, wait: float = 15.0) -> bool:
        """Wait for Ollama's own look for graphics cards to finish (in its log) and report what it found."""
        t_end = time.time() + wait
        while True:
            text = self._log_text()
            if "inference compute" in text or time.time() > t_end or not self.running():
                break
            time.sleep(0.3)
        devs = compute_devices(text)
        print(f"[ai] the private Ollama found: {', '.join(devs) if devs else 'no graphics card (it runs on the processor)'}", flush=True)
        return bool(devs)

    def _start(self, wait: float) -> bool:
        """Start the server process (waking the NVIDIA card first) and wait until it answers."""
        if not self.running():
            if has_nvidia():
                wake_gpu()
            env = dict(os.environ, OLLAMA_HOST=f"127.0.0.1:{PORT}", OLLAMA_MODELS=str(models_dir()))
            env.pop("OLLAMA_ORIGINS", None)
            for k in ("CUDA_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES", "OLLAMA_LLM_LIBRARY", "OLLAMA_NUM_GPU"):
                env.pop(k, None)                                       # (left over from other AI tools, these can hide the graphics card)
            if not gpu_runner_installed():
                env["OLLAMA_VULKAN"] = "1"                             # AMD / Intel graphics (older Ollama versions only use Vulkan when asked)
            self._log_start = LOG.stat().st_size if LOG.exists() else 0
            MODELS.mkdir(parents=True, exist_ok=True)
            log = open(LOG, "ab")                                              # noqa: SIM115 - handed to the child process
            try:
                self.proc = subprocess.Popen([str(EXE), "serve"], cwd=str(DIR), env=env, stdin=subprocess.DEVNULL, stdout=log,
                                             stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
            finally:
                log.close()
            self._job = self._job or _kill_on_close_job()
            if self._job:
                try:
                    k32 = ctypes.WinDLL("kernel32")
                    k32.AssignProcessToJobObject(ctypes.c_void_p(self._job), ctypes.c_void_p(int(self.proc._handle)))
                except Exception:                                              # noqa: BLE001
                    pass
            print(f"[ai] started Transcriber's own Ollama ({installed_info().get('version', '?')}) on port {PORT}", flush=True)
        t_end = time.time() + wait
        while time.time() < t_end:
            if server_up(timeout=1.0):
                return True
            if not self.running():
                print(f"[ai] the private Ollama stopped right away - see {LOG}", flush=True)
                return False
            time.sleep(0.3)
        return False

    def _log_text(self) -> str:
        try:
            with open(LOG, "rb") as f:
                f.seek(self._log_start)
                return f.read().decode("utf-8", "replace")
        except OSError:
            return ""

    def devices(self) -> list[str]:
        """The graphics cards the running private Ollama found ("NVIDIA GeForce RTX 4060 Laptop GPU (CUDA, 8.0 GiB)"), from its log."""
        return compute_devices(self._log_text())

    def stop(self) -> None:
        with self._lock:
            self._stop()

    def _stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(5)
            except Exception:                                                  # noqa: BLE001
                pass
        self.proc = None
        if self._job:                                                          # (ends the model runners it started, too)
            try:
                ctypes.WinDLL("kernel32").CloseHandle(ctypes.c_void_p(self._job))
            except Exception:                                                  # noqa: BLE001
                pass
            self._job = None


def compute_devices(log_text: str) -> list[str]:
    """Graphics cards in Ollama's start-up log lines ('msg="inference compute" ... library=CUDA ... name="..." total="8.0 GiB"');
    the processor-only line (library=cpu) isn't one."""
    import re
    out = []
    for line in log_text.splitlines():
        if "inference compute" not in line:
            continue
        f = dict(re.findall(r'(\w+)=("[^"]*"|\S+)', line))
        lib = f.get("library", "").strip('"')
        if not lib or lib.lower() == "cpu":
            continue
        name = (f.get("description") or f.get("name") or "graphics card").strip('"')
        total = f.get("total", "").strip('"')
        out.append(f"{name} ({lib}{', ' + total if total else ''})")
    return out


def remove(server: Server | None = None) -> None:
    """Delete Transcriber's own Ollama and the models it downloaded (Settings -> "Remove")."""
    if server is not None:
        server.stop()
    stop_strays()
    shutil.rmtree(DIR, ignore_errors=True)
