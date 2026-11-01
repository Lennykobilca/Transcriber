"""Launcher used by the packaged app (PyInstaller) - identical to `python -m transcriber`."""
import sys

from transcriber.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
