"""Train the fist classifier in kawarimi-vision.

    cargo build --release -p kawarimi-vision --example hands_dump
    <python with numpy and opencv> -I tools/train_hands.py

Fetches a few hundred labelled photos of HaGRID (hand gestures, by Kapitanov
et al., https://github.com/hukenovs/hagrid) into tools/downloads/hagrid, makes
harder copies of some (turned, far off, dim, blurred), reads them all with
Kawarimi's own hand models, and trains a small network on the 3D points they
give to tell fists from open hands and others. A hand is a fist if every
finger is folded or the network is sure of it. Prints how that and the finger
rule alone do on photos not learned from, then writes
crates/kawarimi-vision/src/shape_weights.rs. An open hand is left to the finger
rule, which already reads 98 of 100: the network was no better at it.
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "tools" / "downloads" / "hagrid"
PHOTOS = WORK / "photos"
DUMP = ROOT / "target" / "release" / "examples" / "hands_dump"
WEIGHTS = ROOT / "crates" / "kawarimi-vision" / "src" / "shape_weights.rs"

SITE = "https://huggingface.co"
REPO = "datasets/schwein69/hagrid-subset"
OPEN = ("palm", "stop", "stop_inverted")
WANT = {"fist": 150, "palm": 150, "stop": 150, "stop_inverted": 150,
        "one": 30, "peace": 30, "like": 30, "ok": 30, "two_up": 30, "rock": 30}
CLASSES = ("fist", "open", "other")
FIST_FLOOR = 0.85


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dataset-fetch"}), timeout=60) as r:
        return r.read()


def write(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def fetch() -> None:
    jobs = []
    for cls, n in WANT.items():
        if len(list((PHOTOS / cls).glob("*.jpg"))) >= n:
            continue
        listing = json.loads(get(f"{SITE}/api/{REPO}/tree/main/train/{cls}?limit={n}"))
        jobs += [(cls, e["path"]) for e in listing if e["path"].endswith(".jpg")][:n]

    def one(job: tuple[str, str]) -> None:
        cls, path = job
        dest = PHOTOS / cls / Path(path).name
        if dest.exists():
            return
        img = cv2.imdecode(np.frombuffer(get(f"{SITE}/{REPO}/resolve/main/{path}"), np.uint8), cv2.IMREAD_COLOR)
        k = min(1.0, 1280 / max(img.shape[:2]))
        write(dest, cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))

    with cf.ThreadPoolExecutor(4) as pool:
        list(pool.map(one, jobs))


def variants() -> None:
    """Harder copies of the first fifty photos of each gesture."""
    rng = np.random.default_rng(3)
    for cls in WANT:
        for p in sorted((PHOTOS / cls).glob("*.jpg"))[:50]:
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            small = cv2.resize(img, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
            y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
            far = np.full_like(img, 90)
            far[y:y + small.shape[0], x:x + small.shape[1]] = small
            # Farther off, in a camera's 16:9 frame.
            k = 620 / h
            body = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)[:, :1280]
            wide = np.full((720, 1280, 3), 90, np.uint8)
            x = int(rng.integers(0, 1280 - body.shape[1] + 1))
            wide[100:100 + body.shape[0], x:x + body.shape[1]] = body
            line = np.zeros((15, 15), np.float32)
            line[7, :] = 1 / 15
            for name, v in {
                "turn90": cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
                "turn180": cv2.rotate(img, cv2.ROTATE_180),
                "far": far,
                "wide": wide,
                "dim": np.clip(img * 0.25 + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8),
                "blur": cv2.filter2D(img, -1, line),
            }.items():
                dest = WORK / "variants" / name / cls / p.name
                if not dest.exists():
                    write(dest, v)


def features(w: np.ndarray) -> list[float]:
    """The same nineteen numbers as `features` in shape.rs."""
    palm = max(np.linalg.norm(w[9] - w[0]), 1e-6)
    out = []
    for k in (1, 5, 9, 13, 17):
        bones = sum(np.linalg.norm(w[i + 1] - w[i]) for i in range(k, k + 3))
        out.append(np.linalg.norm(w[k + 3] - w[k]) / max(bones, 1e-6))
    out += [np.linalg.norm(w[t] - w[0]) / palm for t in (4, 8, 12, 16, 20)]
    out += [np.linalg.norm(w[a] - w[b]) / palm for a, b in ((4, 8), (8, 12), (12, 16), (16, 20))]
    centre = w[[0, 5, 9, 13, 17]].mean(0)
    out += [np.linalg.norm(w[t] - centre) / palm for t in (4, 8, 12, 16, 20)]
    return out


def read() -> tuple[np.ndarray, ...]:
    """Features, labels, fold and set of every hand found, and one hand of each kind."""
    sets = {"upright": PHOTOS, **{d.name: d for d in sorted((WORK / "variants").iterdir())}}
    x, y, fold, group, points, plain = [], [], [], [], [], []
    for name, folder in sets.items():
        files = sorted(str(p) for p in folder.glob("*/*.jpg"))
        lines = subprocess.run([str(DUMP), *files], check=True, capture_output=True, text=True).stdout
        for line in lines.splitlines():
            r = json.loads(line)
            if not r["hands"]:
                continue
            gesture = Path(r["file"]).parent.name
            # The hand making the gesture is the one raised highest, as the
            # photo was before any copy of it was turned.
            def below(h, name=name, r=r):
                px, py = h["landmarks"][9][:2]
                return {"turn90": r["width"] - px, "turn180": r["height"] - py}.get(name, py)

            hand = min(r["hands"], key=below)
            w = np.array(hand["world"])
            x.append(features(w))
            y.append(0 if gesture == "fist" else 1 if gesture in OPEN else 2)
            # Every copy of a photo falls in the same fold.
            fold.append(int(hashlib.md5(Path(r["file"]).name.encode()).hexdigest(), 16) % 5)
            group.append(name)
            points.append(w)
            s = x[-1][1:5]
            plain.append(0 if all(v < 0.6 for v in s) else 1 if all(v > 0.85 for v in s) else 2)
    return np.array(x), np.array(y), np.array(fold), np.array(group), np.array(points), np.array(plain)


def forward(model, x: np.ndarray) -> np.ndarray:
    mean, spread, (w1, b1, w2, b2) = model
    out = np.tanh((x - mean) / spread @ w1 + b1) @ w2 + b2
    q = np.exp(out - out.max(1, keepdims=True))
    return q / q.sum(1, keepdims=True)


def train(x: np.ndarray, y: np.ndarray, hidden: int = 16, steps: int = 600):
    rng = np.random.default_rng(0)
    mean, spread = x.mean(0), x.std(0) + 1e-6
    z = (x - mean) / spread
    p = [rng.normal(0, 0.3, (x.shape[1], hidden)), np.zeros(hidden), rng.normal(0, 0.3, (hidden, 3)), np.zeros(3)]
    m, s = [0 * v for v in p], [0 * v for v in p]
    want = np.eye(3)[y]
    weight = (len(y) / (3 * np.bincount(y)))[y][:, None]
    for t in range(1, steps + 1):
        a = np.tanh(z @ p[0] + p[1])
        o = a @ p[2] + p[3]
        q = np.exp(o - o.max(1, keepdims=True))
        q /= q.sum(1, keepdims=True)
        d = (q - want) * weight / len(y)
        da = d @ p[2].T * (1 - a * a)
        grad = [z.T @ da + 2e-3 * p[0], da.sum(0), a.T @ d + 2e-3 * p[2], d.sum(0)]
        for i in range(4):
            m[i] = 0.9 * m[i] + 0.1 * grad[i]
            s[i] = 0.99 * s[i] + 0.01 * grad[i] ** 2
            p[i] = p[i] - 0.02 * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(s[i] / (1 - 0.99 ** t)) + 1e-8)
    return mean, spread, p


def rust(values: np.ndarray) -> str:
    if values.ndim == 1:
        return "[" + ", ".join(np.format_float_positional(np.float32(v), precision=6, unique=True, trim="0") for v in values) + "]"
    return "[\n" + "".join(f"    {rust(row)},\n" for row in values) + "]"


def main() -> int:
    if not DUMP.exists():
        print(f"build {DUMP.name} first (see the top of this file)", file=sys.stderr)
        return 1
    fetch()
    variants()
    x, y, fold, group, points, plain = read()

    prob = np.zeros((len(y), 3))
    for k in range(5):
        prob[fold == k] = forward(train(x[fold != k], y[fold != k]), x[fold == k])
    rule = plain == 0
    both = rule | (prob[:, 0] > FIST_FLOOR)
    print(f"{len(y)} hands: " + ", ".join(f"{n} {c}" for c, n in zip(CLASSES, np.bincount(y))))
    print("fists read, on photos not learned from (finger rule -> with the network):")
    for name in [*dict.fromkeys(group), "all"]:
        m = ((group == name) | (name == "all")) & (y == 0)
        print(f"  {name:8s} {100 * rule[m].mean():5.1f} -> {100 * both[m].mean():5.1f}%")
    print(f"  open or other taken for a fist: {100 * rule[y != 0].mean():.2f} -> {100 * both[y != 0].mean():.2f}%")

    model = train(x, y)
    mean, spread, (w1, b1, w2, b2) = model
    # One hand of each kind, to check that shape.rs works out the same numbers.
    checks = [int(np.argmax(np.where(y == c, forward(model, x)[:, c], -1))) for c in range(3)]
    WEIGHTS.write_text(
        "//! Made by tools/train_hands.py; do not edit.\n\n"
        f"pub const FIST_FLOOR: f32 = {FIST_FLOOR};\n"
        f"pub const MEAN: [f32; 19] = {rust(mean)};\n"
        f"pub const SPREAD: [f32; 19] = {rust(spread)};\n"
        f"pub const HIDDEN: [[f32; 16]; 19] = {rust(w1)};\n"
        f"pub const HIDDEN_BIAS: [f32; 16] = {rust(b1)};\n"
        f"pub const OUT: [[f32; 3]; 16] = {rust(w2)};\n"
        f"pub const OUT_BIAS: [f32; 3] = {rust(b2)};\n\n"
        "/// World points of a fist, an open hand and another, with their scores.\n"
        "#[cfg(test)]\n"
        "pub const CHECKS: [([[f32; 3]; 21], [f32; 3]); 3] = [\n"
        + "".join(f"(\n{rust(points[i])},\n{rust(forward(model, x[i:i + 1])[0])},\n),\n" for i in checks)
        + "];\n"
    )
    print(f"wrote {WEIGHTS.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
