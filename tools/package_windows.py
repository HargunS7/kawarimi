"""Puts the Windows app into one folder, target/windows/app, for the installer.

On Windows, after `cargo build --release -p kawarimi-app`, with Visual Studio's
msbuild on the path:

    python tools/package_windows.py

It builds Kawarimi's camera from Softcam (https://github.com/tshino/softcam,
MIT), at a fixed commit, under Kawarimi's own name and identity.

    python tools/package_windows.py --camera-source-only

only fetches and renames the source, which works on any system.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOFTCAM = ROOT / "target" / "softcam"
APP = ROOT / "target" / "windows" / "app"

REPOSITORY = "https://github.com/tshino/softcam.git"
COMMIT = "35349254167528884873e41c0b7e6b1939c74d26"

# (file, what Softcam has, what Kawarimi's has, times it is there). The class
# id is the one crates/kawarimi-virtualcam/src/windows.rs looks for.
RENAMES = [
    ("src/softcam/softcam.cpp",
     "0xaef3b972, 0x5fa5, 0x4647, 0x95, 0x71, 0x35, 0x8e, 0xb4, 0x72, 0xbc, 0x9e",
     "0x3cbc0904, 0xd12c, 0x4d5c, 0x94, 0x0d, 0x75, 0x17, 0x8e, 0x8f, 0x1a, 0x1b", 1),
    ("src/softcam/softcam.cpp", 'L"DirectShow Softcam"', 'L"Kawarimi Camera"', 1),
    ("src/softcamcore/FrameBuffer.cpp", '"DirectShow Softcam/', '"Kawarimi Camera/', 2),
    ("src/softcamcore/DShowSoftcam.cpp", "DirectShow Softcam", "Kawarimi Camera", 3),
]


def run(*command: str, cwd: Path = ROOT) -> None:
    print("+", *command, flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def remove(folder: Path) -> None:
    """Deletes a folder, if it is there, with the files Git made read-only,
    which Windows otherwise keeps."""
    def writable(delete, path, _error) -> None:
        os.chmod(path, stat.S_IWRITE)
        delete(path)

    if folder.exists():
        shutil.rmtree(folder, onerror=writable)


def camera_source() -> None:
    remove(SOFTCAM)
    SOFTCAM.mkdir(parents=True)
    run("git", "init", "--quiet", cwd=SOFTCAM)
    run("git", "fetch", "--quiet", "--depth", "1", REPOSITORY, COMMIT, cwd=SOFTCAM)
    run("git", "checkout", "--quiet", "FETCH_HEAD", cwd=SOFTCAM)
    for name, old, new, times in RENAMES:
        path = SOFTCAM / name
        text = path.read_bytes()
        found = text.count(old.encode())
        if found != times:
            sys.exit(f"{name}: expected {old!r} {times} time(s), found {found}")
        path.write_bytes(text.replace(old.encode(), new.encode()))


def camera() -> None:
    camera_source()
    out = APP / "camera"
    out.mkdir(parents=True)
    # Both kinds: a 32-bit call app can only load a 32-bit camera.
    for platform, bits in (("x64", "64"), ("Win32", "32")):
        run("msbuild", "softcam.sln", "/m", "/t:softcam", "/p:Configuration=Release", f"/p:Platform={platform}", "/v:minimal", cwd=SOFTCAM)
        shutil.copy2(SOFTCAM / "dist" / "bin" / platform / "softcam.dll", out / f"KawarimiCamera{bits}.dll")


def main() -> None:
    if "--camera-source-only" in sys.argv:
        camera_source()
        print("renamed in", SOFTCAM)
        return
    shutil.rmtree(APP, ignore_errors=True)
    APP.mkdir(parents=True)
    release = ROOT / "target" / "release"
    shutil.copy2(release / "kawarimi.exe", APP)
    for library in release.glob("*.dll"):
        shutil.copy2(library, APP)
    (APP / "models").mkdir()
    models = sorted((ROOT / "models").glob("*.onnx"))
    if "inpainting.onnx" not in [m.name for m in models]:
        sys.exit("models/inpainting.onnx is missing: run tools/convert_inpainting.py")
    for model in models:
        shutil.copy2(model, APP / "models")
    for name in ("LICENSE", "NOTICE"):
        shutil.copy2(ROOT / name, APP)
    shutil.copytree(ROOT / "licenses", APP / "licenses")
    camera()
    print("packaged", APP)


if __name__ == "__main__":
    main()
