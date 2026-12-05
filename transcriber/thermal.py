"""Temperature log (Linux, e.g. the Jetson): while a recording runs or its speaker labels / notes are being worked out, one line a minute
goes into thermal.csv in Transcriber's own folder (~/.local/share/Transcriber), with the temperatures, the processor and graphics clock
speeds and the load.  If the board gets too hot it slows its clocks down by itself, so the file shows whether a slowdown was the heat.

Nothing is written on Windows or when the system reports no temperatures."""
from __future__ import annotations

import glob
import os
import threading
import time
from pathlib import Path
from typing import Callable

INTERVAL = 60.0
MAX_BYTES = 1_000_000                       # then thermal.csv becomes thermal.old.csv and a new one is started
HEADER = "time,state,recording,hottest_c,cpu_c,gpu_c,cpu_mhz,cpu_max_mhz,gpu_mhz,load_1min\n"


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def zones(root: str = "/sys/class/thermal") -> dict[str, float]:
    """{zone name: degrees C} for every thermal zone that reports a sensible value."""
    out: dict[str, float] = {}
    for z in sorted(glob.glob(os.path.join(root, "thermal_zone*"))):
        name, raw = _read(os.path.join(z, "type")), _read(os.path.join(z, "temp"))
        try:
            c = int(raw) / 1000.0
        except ValueError:
            continue
        if name and -40.0 < c < 150.0:
            out[name] = c
    return out


def available(root: str = "/sys/class/thermal") -> bool:
    return os.name != "nt" and bool(zones(root))


def _mhz(paths: list[str], divisor: float) -> float | None:
    vals = []
    for p in paths:
        try:
            vals.append(int(_read(p)) / divisor)
        except ValueError:
            pass
    return round(sum(vals) / len(vals)) if vals else None


def sample(root: str = "/sys") -> dict:
    """One reading: temperatures (hottest, CPU, GPU), clocks in MHz and the 1-minute load average."""
    zs = zones(os.path.join(root, "class", "thermal"))

    def pick(prefix: str):
        hits = [v for k, v in zs.items() if k.lower().startswith(prefix)]
        return max(hits) if hits else None
    cpu = os.path.join(root, "devices", "system", "cpu", "cpu[0-9]*", "cpufreq")
    gpu_paths = [p for p in glob.glob(os.path.join(root, "class", "devfreq", "*", "cur_freq"))
                 if any(k in p.lower() for k in ("gpu", "ga10b", "gv11b"))]
    try:
        load = round(os.getloadavg()[0], 2)
    except (OSError, AttributeError):
        load = None
    return {"hottest_c": max(zs.values()) if zs else None, "cpu_c": pick("cpu"), "gpu_c": pick("gpu"),
            "cpu_mhz": _mhz(glob.glob(os.path.join(cpu, "scaling_cur_freq")), 1000.0),
            "cpu_max_mhz": _mhz(glob.glob(os.path.join(cpu, "scaling_max_freq")), 1000.0),
            "gpu_mhz": _mhz(gpu_paths, 1_000_000.0), "load_1min": load}


def write_row(path: Path, state: str, recording: str, s: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if path.exists() and path.stat().st_size > MAX_BYTES:
            os.replace(path, path.with_name(path.stem + ".old.csv"))
    except OSError:
        pass
    new = not path.exists()
    cells = [time.strftime("%Y-%m-%d %H:%M:%S"), state, recording.replace(",", " ")]
    cells += ["" if s.get(k) is None else (f"{s[k]:.1f}" if isinstance(s[k], float) else str(s[k]))
              for k in ("hottest_c", "cpu_c", "gpu_c", "cpu_mhz", "cpu_max_mhz", "gpu_mhz", "load_1min")]
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write(HEADER)
        f.write(",".join(cells) + "\n")


class ThermalLog:
    def __init__(self, path: Path, state: Callable[[], tuple[str, str]], interval: float = INTERVAL):
        """state() -> (what is running: "recording", "labels/notes", "recording + labels/notes" or "" for nothing, the recording's folder name)."""
        self.path, self.state, self.interval = path, state, interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is None and available():
            self._thread = threading.Thread(target=self._run, daemon=True, name="thermal-log")
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def tick(self) -> bool:
        """Write a line if something is running.  Returns True when one was written."""
        what, rec = self.state()
        if not what:
            return False
        try:
            write_row(self.path, what, rec, sample())
            return True
        except OSError as e:
            print(f"[thermal] couldn't write {self.path}: {e!r}", flush=True)
            return False

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self.tick()
