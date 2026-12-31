"""Train the reader of hand signs in kawarimi-vision: OK signs, horns, finger guns.

    cargo build --release -p kawarimi-vision --example hands_dump
    <python with numpy, opencv, pyarrow, fsspec and aiohttp> -I tools/train_signs.py [PHOTOS]

Fetches about five thousand labelled photos of HaGRIDv2 (hand gestures, by the
authors of HaGRID, https://github.com/hukenovs/hagrid) into
tools/downloads/hagrid2, or takes a folder that already has them, one folder to
a gesture. Makes harder copies of a third (turned, far off, dim, blurred), reads
them all with Kawarimi's own hand models, and trains a small network on the 3D
points they give. Prints how it does on photos not learned from, next to the
finger rules it took over from, then writes
crates/kawarimi-vision/src/sign_weights.rs.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DUMP = ROOT / "target" / "release" / "examples" / "hands_dump"
WEIGHTS = ROOT / "crates" / "kawarimi-vision" / "src" / "sign_weights.rs"

SITE = "https://huggingface.co"
REPO = "datasets/testdummyvt/hagRIDv2_512px"
GESTURES = (
    "call dislike fist four grabbing grip hand_heart hand_heart2 holy like little_finger middle_finger mute no_gesture ok one palm peace "
    "peace_inverted point rock stop stop_inverted take_picture three three2 three3 three_gun thumb_index thumb_index2 timeout two_up "
    "two_up_inverted xsign"
).split()
# Hundreds of photos to take; one of every other gesture.
HUNDREDS = {"ok": 5, "rock": 5, "thumb_index": 5, "thumb_index2": 2, "hand_heart": 3, "hand_heart2": 3, "no_gesture": 6, "one": 2, "point": 2}

CLASSES = ("ok", "horns", "gun", "other")
SIGN = {"ok": 0, "rock": 1, "thumb_index": 2, "thumb_index2": 2}
# Too near a sign to be called another: a thumb over a bent index finger, a
# ring with every finger in it, two fingers for a barrel, two guns as a frame.
UNSURE = ("three3", "grip", "three_gun", "take_picture")
# Both hands make these.
BOTH = ("thumb_index2", "hand_heart", "hand_heart2", "holy", "timeout", "xsign", "no_gesture")
START, KEEP = 0.8, 0.3
HIDDEN = 24


def fetch(photos: Path) -> None:
    """Takes only the parts of the dataset's files that are wanted."""
    import fsspec
    import pyarrow.parquet as pq

    web = fsspec.filesystem("https", block_size=2**20)
    listing = json.load(urllib.request.urlopen(urllib.request.Request(f"{SITE}/api/{REPO}/tree/main/data/val?limit=1000", headers={"User-Agent": "dataset-fetch"})))
    files = [e["path"] for e in listing if e["path"].endswith(".parquet")]

    def groups(path: str) -> list[tuple[int, str, int]]:
        with web.open(f"{SITE}/{REPO}/resolve/main/{path}") as f:
            meta = pq.ParquetFile(f).metadata
        label = [meta.schema.column(i).path for i in range(meta.num_columns)].index("label")
        stats = [meta.row_group(g).column(label).statistics for g in range(meta.num_row_groups)]
        return [(s.min, path, g) for g, s in enumerate(stats) if s and s.min == s.max and meta.row_group(g).num_rows >= 90]

    with cf.ThreadPoolExecutor(8) as pool:
        found = [g for gs in pool.map(groups, files) for g in gs]
    jobs = []
    for label, name in enumerate(GESTURES):
        have = [(p, g) for at, p, g in found if at == label]
        n = min(HUNDREDS.get(name, 1), len(have))
        jobs += [(name, *have[(2 * k + 1) * len(have) // (2 * n)]) for k in range(n)]

    def take(job: tuple[str, str, int]) -> None:
        name, path, group = job
        for wait in (4, 8, 12, None):
            try:
                with web.open(f"{SITE}/{REPO}/resolve/main/{path}") as f:
                    images = pq.ParquetFile(f).read_row_group(group, columns=["image"]).column(0)
                break
            except OSError:
                if wait is None:
                    raise
                time.sleep(wait)
        (photos / name).mkdir(parents=True, exist_ok=True)
        for i, v in enumerate(images):
            (photos / name / f"{path[-20:-17]}{group}_{i:03}.jpg").write_bytes(v.as_py()["bytes"])

    with cf.ThreadPoolExecutor(6) as pool:
        list(pool.map(take, jobs))


def variants(photos: Path, to: Path) -> None:
    """Harder copies of every third photo."""

    def one(p: Path) -> None:
        if (to / "blur" / p.parent.name / p.name).exists():
            return
        img = cv2.imread(str(p))
        if img is None:
            return
        h, w = img.shape[:2]
        rng = np.random.default_rng(len(p.name) * h + w)
        small = cv2.resize(img, None, fx=0.55, fy=0.55, interpolation=cv2.INTER_AREA)
        y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
        far = np.full_like(img, 90)
        far[y : y + small.shape[0], x : x + small.shape[1]] = small
        line = np.zeros((7, 7), np.float32)
        line[3, :] = 1 / 7
        for name, v in {
            "turn90": cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
            "turn270": cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),
            "far": far,
            "dim": np.clip(img * 0.3 + rng.normal(0, 5, img.shape), 0, 255).astype(np.uint8),
            "blur": cv2.filter2D(img, -1, line),
        }.items():
            dest = to / name / p.parent.name / p.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dest), v, [cv2.IMWRITE_JPEG_QUALITY, 90])

    with cf.ThreadPoolExecutor(6) as pool:
        list(pool.map(one, [p for d in sorted(photos.iterdir()) for p in sorted(d.glob("*.jpg"))[::3]]))


def far(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def features(w: np.ndarray) -> list[float]:
    """The same numbers as `sign_features` in sign.rs."""
    palm = max(far(w[9], w[0]), 1e-6)
    out = [far(w[k + 3], w[k]) / max(sum(far(w[i + 1], w[i]) for i in range(k, k + 3)), 1e-6) for k in (1, 5, 9, 13, 17)]
    out += [far(w[t], w[0]) / palm for t in (4, 8, 12, 16, 20)]
    out += [far(w[a], w[b]) / palm for a, b in ((4, 8), (8, 12), (12, 16), (16, 20))]
    centre = w[[0, 5, 9, 13, 17]].mean(0)
    out += [far(w[t], centre) / palm for t in (4, 8, 12, 16, 20)]
    out += [far(w[a], w[b]) / palm for a, b in ((4, 5), (4, 6), (4, 7), (4, 10), (4, 12), (4, 16), (8, 20))]
    return out


def rule(w: np.ndarray, lm: np.ndarray) -> int:
    """What the finger rules alone called a hand."""
    index, *rest = features(w)[1:5]
    palm = max(far(w[9], w[0]), 1e-6)
    side = w[5] - w[17]
    thumb = float((w[4] - w[5]) @ side) / max(float(np.linalg.norm(side)), 1e-6) / palm
    fall = (lm[12][1] - lm[0][1]) / max(far(lm[12][:2], lm[0][:2]), 1.0)
    if far(w[4], w[8]) / palm < 0.32 and sum(s > 0.8 for s in rest) >= 2:
        return 0
    if index > 0.86 and rest[2] > 0.82 and max(rest[:2]) < 0.66 and fall < 0.3:
        return 1
    if index > 0.88 and max(rest) < 0.68 and thumb > 0.42:
        return 2
    return 3


def read(photos: Path, harder: Path) -> dict[str, np.ndarray]:
    sets = {"upright": photos, **{d.name: d for d in sorted(harder.iterdir())}}
    # Neighbours in the dataset may be of one person: each fold is one stretch
    # of a gesture's photos, and a photo's copies go with it.
    fold = {}
    for d in photos.iterdir():
        names = sorted(p.name for p in d.glob("*.jpg"))
        fold.update({(d.name, n): 5 * i // len(names) for i, n in enumerate(names)})
    files = [str(p) for d in sets.values() for p in sorted(d.glob("*/*.jpg"))]
    parts = [files[k::24] for k in range(24)]
    with cf.ThreadPoolExecutor(5) as pool:
        lines = [x for out in pool.map(lambda part: subprocess.run([str(DUMP), *part], check=True, capture_output=True, text=True).stdout, parts) for x in out.splitlines()]
    rows = []
    for line in lines:
        r = json.loads(line)
        path = Path(r["file"])
        gesture, name = path.parent.name, path.parent.parent.name if path.parent.parent != photos else "upright"
        if not r["hands"] or gesture in UNSURE:
            continue

        # The hand making the gesture is the one raised highest, as the photo
        # was before any copy of it was turned.
        def below(h, name=name, r=r):
            x, y = h["landmarks"][9][:2]
            return {"turn90": r["width"] - x, "turn270": x}.get(name, y)

        for h in r["hands"] if gesture in BOTH else [min(r["hands"], key=below)]:
            w = np.array(h["world"])
            rows.append((features(w), SIGN.get(gesture, 3), fold[gesture, path.name], name, gesture, w, rule(w, np.array(h["landmarks"]))))
    return dict(zip(("x", "y", "fold", "group", "gesture", "points", "rule"), map(np.array, zip(*rows))))


def forward(model, x: np.ndarray) -> np.ndarray:
    mean, spread, (w1, b1, w2, b2) = model
    out = np.tanh((x - mean) / spread @ w1 + b1) @ w2 + b2
    q = np.exp(out - out.max(1, keepdims=True))
    return q / q.sum(1, keepdims=True)


def train(x: np.ndarray, y: np.ndarray, steps: int = 900):
    rng = np.random.default_rng(0)
    n = len(CLASSES)
    mean, spread = x.mean(0), x.std(0) + 1e-6
    z = (x - mean) / spread
    p = [rng.normal(0, 0.3, (x.shape[1], HIDDEN)), np.zeros(HIDDEN), rng.normal(0, 0.3, (HIDDEN, n)), np.zeros(n)]
    m, s = [0 * v for v in p], [0 * v for v in p]
    want = np.eye(n)[y]
    # A sign that starts by itself is worse than one held a moment longer.
    weight = (len(y) / (n * np.bincount(y)) * np.array([1, 1, 1, 2]))[y][:, None]
    for t in range(1, steps + 1):
        a = np.tanh(z @ p[0] + p[1])
        o = a @ p[2] + p[3]
        q = np.exp(o - o.max(1, keepdims=True))
        q /= q.sum(1, keepdims=True)
        d = (q - want) * weight / len(y)
        da = d @ p[2].T * (1 - a * a)
        grad = [z.T @ da + 5e-4 * p[0], da.sum(0), a.T @ d + 5e-4 * p[2], d.sum(0)]
        for i in range(4):
            m[i] = 0.9 * m[i] + 0.1 * grad[i]
            s[i] = 0.99 * s[i] + 0.01 * grad[i] ** 2
            p[i] = p[i] - 0.02 * (m[i] / (1 - 0.9**t)) / (np.sqrt(s[i] / (1 - 0.99**t)) + 1e-8)
    return mean, spread, p


def rust(values: np.ndarray) -> str:
    if values.ndim == 1:
        return "[" + ", ".join(np.format_float_positional(np.float32(v), precision=6, unique=True, trim="0") for v in values) + "]"
    return "[\n" + "".join(f"    {rust(row)},\n" for row in values) + "]"


def main() -> int:
    if not DUMP.exists():
        print(f"build {DUMP.name} first (see the top of this file)", file=sys.stderr)
        return 1
    photos = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "tools" / "downloads" / "hagrid2" / "photos"
    if not photos.exists():
        fetch(photos)
    harder = photos.parent / f"{photos.name}-harder"
    variants(photos, harder)
    d = read(photos, harder)
    x, y, fold, group, gesture, points = (d[k] for k in ("x", "y", "fold", "group", "gesture", "points"))

    folds = [k for k in range(5)]
    with cf.ThreadPoolExecutor(5) as pool:
        models = list(pool.map(lambda k: train(x[fold != k], y[fold != k]), folds))
    prob = np.zeros((len(y), len(CLASSES)))
    for k, model in zip(folds, models):
        prob[fold == k] = forward(model, x[fold == k])
    got = np.where(prob[:, :3].max(1) > START, prob[:, :3].argmax(1), 3)
    kept = np.where(prob[:, :3].max(1) > KEEP, prob[:, :3].argmax(1), 3)
    print(f"{len(y)} hands: " + ", ".join(f"{n} {c}" for c, n in zip(CLASSES, np.bincount(y))))
    print("signs read, on photos not learned from (finger rules -> network, and once started):")
    for name in [*dict.fromkeys(group), "all"]:
        m = (group == name) | (name == "all")
        print(f"  {name:8s}" + "".join(f"  {CLASSES[c]} {100 * (d['rule'] == c)[m & (y == c)].mean():5.1f} -> {100 * (got == c)[m & (y == c)].mean():5.1f}, {100 * (kept == c)[m & (y == c)].mean():5.1f}%" for c in range(3)))
    wrong = lambda g, m: 100 * ((g != 3) & (g != y))[m].mean()
    print(f"  taken for a sign they are not: {wrong(d['rule'], y >= 0):.2f} -> {wrong(got, y >= 0):.2f}%")
    odd = sorted(((wrong(got, gesture == g), g) for g in np.unique(gesture)), reverse=True)[:6]
    print("  most often: " + ", ".join(f"{g} {v:.1f}%" for v, g in odd))

    model = train(x, y)
    mean, spread, (w1, b1, w2, b2) = model
    # One hand of each kind, to check that sign.rs works out the same numbers.
    checks = [int(np.argmax(np.where(y == c, forward(model, x)[:, c], -1))) for c in range(len(CLASSES))]
    n = x.shape[1]
    WEIGHTS.write_text(
        "//! Made by tools/train_signs.py; do not edit.\n\n"
        f"pub const START: f32 = {START};\n"
        f"pub const KEEP: f32 = {KEEP};\n"
        f"pub const MEAN: [f32; {n}] = {rust(mean)};\n"
        f"pub const SPREAD: [f32; {n}] = {rust(spread)};\n"
        f"pub const HIDDEN: [[f32; {HIDDEN}]; {n}] = {rust(w1)};\n"
        f"pub const HIDDEN_BIAS: [f32; {HIDDEN}] = {rust(b1)};\n"
        f"pub const OUT: [[f32; 4]; {HIDDEN}] = {rust(w2)};\n"
        f"pub const OUT_BIAS: [f32; 4] = {rust(b2)};\n\n"
        "/// World points of an OK sign, horns, a finger gun and another, with their scores.\n"
        "#[cfg(test)]\n"
        "pub const CHECKS: [([[f32; 3]; 21], [f32; 4]); 4] = [\n"
        + "".join(f"(\n{rust(points[i])},\n{rust(forward(model, x[i : i + 1])[0])},\n),\n" for i in checks)
        + "];\n"
    )
    print(f"wrote {WEIGHTS.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
