"""How many real CPU cores this PC has (not the doubled "logical processor" count that hyper-threading reports).

More threads than real cores slow the neural networks down (measured: the speaker-analysis step took 24 s with 8 threads and 39 s with 16 on an
8-core / 16-thread CPU), so thread counts are derived from the real core count and capped."""
from __future__ import annotations

import glob
import os
import sys

_cache: int | None = None


def _linux_cores() -> int:
    """Real cores on Linux: one per distinct (physical package, core id).  ARM boards such as the Jetson Orin have no hyper-threading,
    so this is simply the number of CPUs there."""
    seen = set()
    for cpu in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology"):
        try:
            with open(os.path.join(cpu, "physical_package_id")) as f:
                pkg = f.read().strip()
            with open(os.path.join(cpu, "core_id")) as f:
                core = f.read().strip()
        except OSError:
            continue
        seen.add((pkg, core))
    return len(seen)


def physical_cores() -> int:
    """Real cores (Windows: GetLogicalProcessorInformationEx; Linux: the distinct (package, core) pairs in /sys).  Falls back to half the
    logical processors."""
    global _cache
    if _cache is not None:
        return _cache
    n = 0
    if not sys.platform.startswith("win"):
        n = _linux_cores()
        _cache = n if n > 0 else max(1, (os.cpu_count() or 2) // 2)
        return _cache
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetLogicalProcessorInformationEx.argtypes = (wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD))
        k32.GetLogicalProcessorInformationEx.restype = wintypes.BOOL
        size = wintypes.DWORD(0)
        k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))              # 0 = RelationProcessorCore; the first call reports the size
        if size.value:
            buf = ctypes.create_string_buffer(size.value)
            if k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(size)):
                raw, off = buf.raw, 0
                while off + 8 <= size.value:
                    relationship = int.from_bytes(raw[off:off + 4], "little")
                    length = int.from_bytes(raw[off + 4:off + 8], "little")
                    if relationship == 0:
                        n += 1
                    if length <= 0:
                        break
                    off += length
    except Exception:                                                                  # noqa: BLE001
        n = 0
    if n <= 0:
        n = max(1, (os.cpu_count() or 2) // 2)
    _cache = n
    return n


JETSON_THREADS = 4     # a Jetson's 6 small cores all busy for an hour overheat it (it then slows itself down): leave it headroom
_jetson: bool | None = None


def is_jetson() -> bool:
    """True on an NVIDIA Jetson board (Orin Nano, ...)."""
    global _jetson
    if _jetson is None:
        try:
            with open("/proc/device-tree/model", encoding="utf-8", errors="replace") as f:
                model = f.read().lower()
            _jetson = "jetson" in model or "orin" in model
        except OSError:
            _jetson = False
    return _jetson


def auto_threads(setting: int = 0, background: bool = False) -> int:
    """Threads for a neural network.  `setting` > 0 is the user's own choice (Settings).  Otherwise the real core count, between 2 and 8
    (at most 4 on a Jetson, where heat, not speed, is the limit); `background` (work done while you are still
    recording) uses half of that so the live transcription keeps its speed."""
    if setting and setting > 0:
        n = int(setting)
    else:
        n = min(8, max(2, physical_cores()))
        if is_jetson():
            n = min(n, JETSON_THREADS)
    return max(2, n // 2) if background else n
