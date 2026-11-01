"""Assembles the two downloads in release/:
    Transcriber-<version>-win64.zip     dist\Transcriber (from PyInstaller) + the Windows installer scripts
    Transcriber-<version>-linux.tar.gz  the source + bundled models + install.sh (sets up its own Python environment on the machine)
Run by packaging\build.bat; `make_release.py --linux-only` makes just the Linux archive (no PyInstaller build needed)."""
import os
import shutil
import sys
import tarfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from transcriber import __version__

REL = os.path.join(ROOT, "release")
CRLF = b"\r\n"


def windows() -> str:
    dist = os.path.join(ROOT, "dist", "Transcriber")
    stage = os.path.join(REL, f"Transcriber-{__version__}-win64")
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    shutil.copytree(dist, os.path.join(stage, "Transcriber"))
    for f in os.listdir(os.path.join(ROOT, "packaging", "install_files")):
        shutil.copy(os.path.join(ROOT, "packaging", "install_files", f), stage)
    for f in ("README.md", "THIRD_PARTY_NOTICES.md"):
        shutil.copy(os.path.join(ROOT, f), os.path.join(stage, f))
    with open(os.path.join(stage, "READ ME FIRST.txt"), "w", encoding="utf-8") as fh:
        fh.write("Transcriber - quick install (Windows 10 / 11, 64-bit)\n\n"
                 "1. Make sure you extracted this whole zip (right-click -> Extract All).\n"
                 "2. Double-click 'Install Transcriber.bat'. It installs the program, downloads the speech model (about 650 MB)\n"
                 "   and asks whether to install Ollama and a notes model too (for meeting notes; several GB, optional).\n"
                 "3. Open Transcriber from the Desktop or the Start menu.\n\n"
                 "If Windows shows 'Windows protected your PC', click More info -> Run anyway (the app isn't code-signed yet).\n")
    for name in os.listdir(stage):                                  # batch / PowerShell / text files get Windows line endings
        if name.lower().endswith((".bat", ".ps1", ".txt")):
            path = os.path.join(stage, name)
            with open(path, "rb") as fh:
                data = fh.read().replace(CRLF, b"\n").replace(b"\n", CRLF)
            with open(path, "wb") as fh:
                fh.write(data)
    out = os.path.join(REL, f"Transcriber-{__version__}-win64.zip")
    if os.path.exists(out):
        os.remove(out)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for base, _, files in os.walk(stage):
            for name in files:
                p = os.path.join(base, name)
                z.write(p, os.path.join(os.path.basename(stage), os.path.relpath(p, stage)))
    return out


def linux() -> str:
    name = f"Transcriber-{__version__}-linux"
    out = os.path.join(REL, name + ".tar.gz")
    models = os.path.join(ROOT, "packaging", "bundled", "models")
    if not os.path.isdir(models):
        raise SystemExit("packaging/bundled/models is missing - run packaging/fetch_bundled.py first")

    def add_text(tar, src, arc, mode=0o644):
        with open(src, "rb") as fh:
            data = fh.read().replace(CRLF, b"\n")                       # Linux line endings, whatever the checkout has
        info = tarfile.TarInfo(f"{name}/{arc}"); info.size = len(data); info.mode = mode
        import io
        tar.addfile(info, io.BytesIO(data))

    with tarfile.open(out, "w:gz") as tar:
        add_text(tar, os.path.join(ROOT, "packaging", "linux", "install.sh"), "install.sh", 0o755)
        add_text(tar, os.path.join(ROOT, "packaging", "linux", "uninstall.sh"), "uninstall.sh", 0o755)
        for f in ("README.md", "THIRD_PARTY_NOTICES.md", "requirements-linux.txt"):
            add_text(tar, os.path.join(ROOT, f), f)
        pkg = os.path.join(ROOT, "transcriber")
        for f in sorted(os.listdir(pkg)):
            if f.endswith(".py"):
                add_text(tar, os.path.join(pkg, f), f"app/transcriber/{f}")
        add_text_bin = lambda src, arc: tar.add(src, arcname=f"{name}/{arc}")      # noqa: E731
        add_text_bin(os.path.join(ROOT, "assets", "transcriber.png"), "app/assets/transcriber.png")
        add_text_bin(models, "app/packaging/bundled/models")
        readme = (b"Transcriber - quick install (Linux: Ubuntu / Debian, x86-64 or ARM64 such as the NVIDIA Jetson Orin Nano)\n\n"
                  b"  tar xzf " + name.encode() + b".tar.gz\n  cd " + name.encode() + b"\n  ./install.sh\n\n"
                  b"It asks for your password once (for the system packages), installs the program for your user, downloads the speech\n"
                  b"model (about 650 MB) and asks whether to install Ollama and a notes model too (for meeting notes; optional).\n"
                  b"Remove it again with ~/.local/share/transcriber-app/uninstall.sh\n")
        import io
        info = tarfile.TarInfo(f"{name}/READ ME FIRST.txt"); info.size = len(readme); info.mode = 0o644
        tar.addfile(info, io.BytesIO(readme))
    return out


if __name__ == "__main__":
    os.makedirs(REL, exist_ok=True)
    outs = [] if "--linux-only" in sys.argv else [windows()]
    outs.append(linux())
    for o in outs:
        print(f"{o}  ({os.path.getsize(o) / 1e6:.0f} MB)")
