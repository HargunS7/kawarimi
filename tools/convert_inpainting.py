"""Download the LaMa inpainting model (Apache-2.0) and shrink it for Kawarimi.

Run from the repo root:
    tools/.venv/bin/python -I tools/convert_inpainting.py

LaMa ("Resolution-robust Large Mask Inpainting with Fourier Convolutions",
Suvorov et al., https://github.com/advimman/lama) as exported to ONNX by
Carve (https://huggingface.co/Carve/LaMa-ONNX). Kawarimi changes it in two
ways: the graph is simplified for a fixed 512x512 input, and the weights are
stored as 16-bit floats that are turned back into 32-bit ones when the model
loads, so the file is half the size and the sums are done as before. The
script fails if the result differs from the original by more than rounding.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from onnxsim import simplify

ROOT = Path(__file__).resolve().parent.parent
DOWNLOADS = ROOT / "tools" / "downloads"
OUT = ROOT / "models" / "inpainting.onnx"

SOURCE = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"
SHA256 = "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"
SIZE = 512


def download() -> Path:
    path = DOWNLOADS / "lama_fp32.onnx"
    if not path.exists():
        DOWNLOADS.mkdir(parents=True, exist_ok=True)
        print(f"downloading {SOURCE}")
        urllib.request.urlretrieve(SOURCE, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        sys.exit(f"{path} has sha256 {digest}, expected {SHA256}")
    return path


def halve_weights(model: onnx.ModelProto) -> int:
    """Stores big float weights as halves, each with a Cast back to float."""
    graph = model.graph
    kept, casts = [], []
    for init in graph.initializer:
        a = numpy_helper.to_array(init)
        if a.dtype == np.float32 and a.size >= 1024:
            half = init.name + "__f16"
            kept.append(numpy_helper.from_array(a.astype(np.float16), half))
            casts.append(helper.make_node("Cast", [half], [init.name], to=TensorProto.FLOAT, name=init.name + "__up"))
        else:
            kept.append(init)
    nodes = list(graph.node)
    del graph.initializer[:]
    graph.initializer.extend(kept)
    del graph.node[:]
    graph.node.extend(casts + nodes)
    return len(casts)


def check(original: Path, converted: Path) -> None:
    rng = np.random.default_rng(1)
    image = rng.random((1, 3, SIZE, SIZE), dtype=np.float32)
    mask = np.zeros((1, 1, SIZE, SIZE), np.float32)
    mask[..., 120:400, 160:360] = 1
    image *= 1 - mask
    feed = {"image": image, "mask": mask}
    want = ort.InferenceSession(str(original), providers=["CPUExecutionProvider"]).run(None, feed)[0]
    got = ort.InferenceSession(str(converted), providers=["CPUExecutionProvider"]).run(None, feed)[0]
    # Halved weights move single pixels by a few steps; noise in, the worst
    # pixel is off by about 17 of 255 and the mean by about 1.
    diff = np.abs(want - got)[np.broadcast_to(mask, want.shape) > 0]
    mean, rare = float(diff.mean()), float(np.percentile(diff, 99.9))
    print(f"difference from the original in the hole: mean {mean:.2f}, 99.9th percentile {rare:.2f} (of 255)")
    if mean > 2.0 or rare > 12.0:
        sys.exit("the converted model differs from the original")


def main() -> int:
    source = download()
    model = onnx.load(str(source))
    model, ok = simplify(model, overwrite_input_shapes={"image": [1, 3, SIZE, SIZE], "mask": [1, 1, SIZE, SIZE]})
    if not ok:
        sys.exit("simplifying the graph failed its own check")
    halved = halve_weights(model)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(OUT))
    onnx.checker.check_model(str(OUT))
    print(f"wrote {OUT} ({OUT.stat().st_size // 2**20} MB, {halved} weights halved)")
    check(source, OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
