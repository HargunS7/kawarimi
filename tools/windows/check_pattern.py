"""Checks a picture read from the camera against what the `pattern` example
sends: red, green, blue and white squares in the corners."""

import subprocess
import sys

raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", sys.argv[1], "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                     check=True, capture_output=True).stdout
W, H = 1280, 720
S = H // 5
want = {(S // 2, S // 2): (255, 0, 0), (W - S // 2, S // 2): (0, 255, 0),
        (S // 2, H - S // 2): (0, 0, 255), (W - S // 2, H - S // 2): (255, 255, 255)}
bad = 0
for (x, y), colour in want.items():
    got = tuple(raw[(y * W + x) * 3:][:3])
    ok = all(abs(g - c) < 60 for g, c in zip(got, colour))
    print(f"at {x},{y}: want {colour}, got {got}{'' if ok else '  WRONG'}")
    bad += not ok
sys.exit(1 if bad else 0)
