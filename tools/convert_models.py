"""Download Google's MediaPipe models (Apache-2.0) and convert them to ONNX.

Run from the repo root:
    tools/.venv/bin/python -I tools/convert_models.py

Each converted model is checked against the original TFLite model on random
input; the script fails if the outputs differ by more than a small tolerance.
"""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DOWNLOADS = ROOT / "tools" / "downloads"
OUT = ROOT / "models"

BASE = "https://storage.googleapis.com/mediapipe-models"
SOURCES = {
    "hand_landmarker.task": f"{BASE}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "selfie_segmenter_landscape.tflite":
        f"{BASE}/image_segmenter/selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite",
    "blaze_face_short_range.tflite":
        f"{BASE}/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite",
}

# tflite file inside DOWNLOADS -> output ONNX name
MODELS = {
    "hand_detector.tflite": "palm_detection.onnx",
    "hand_landmarks_detector.tflite": "hand_landmarks.onnx",
    "selfie_segmenter_landscape.tflite": "person_segmentation.onnx",
    "blaze_face_short_range.tflite": "face_detection.onnx",
}


def download() -> None:
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        target = DOWNLOADS / name
        if not target.exists():
            print(f"download {url}")
            urllib.request.urlretrieve(url, target)
    with zipfile.ZipFile(DOWNLOADS / "hand_landmarker.task") as bundle:
        for member in ("hand_detector.tflite", "hand_landmarks_detector.tflite"):
            (DOWNLOADS / member).write_bytes(bundle.read(member))


def convert(tflite: Path, onnx_path: Path) -> None:
    subprocess.run([sys.executable, "-m", "tf2onnx.convert", "--tflite", str(tflite),
                    "--output", str(onnx_path), "--opset", "17"],
                   check=True, capture_output=True, text=True)
    # tf2onnx notes where the file was converted from: a path on this computer.
    import onnx

    model = onnx.load(str(onnx_path))
    model.graph.doc_string = ""
    onnx.save(model, str(onnx_path))


def replace_transpose_conv_bias(onnx_path: Path) -> None:
    """Rewrite MediaPipe's custom Convolution2DTransposeBias as standard ONNX ops.

    tf2onnx keeps the custom op as an opaque TFL_ node fed by an NCHW->NHWC
    Transpose, with TFLite OHWI weights. The op is a transposed convolution
    whose stride equals its kernel size (output = input * kernel), so it maps
    to ConvTranspose on the NCHW tensor followed by an NCHW->NHWC Transpose.
    verify() checks the result numerically against the TFLite model.
    """
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(onnx_path))
    graph = model.graph
    initializers = {i.name: i for i in graph.initializer}
    producers = {output: node for node in graph.node for output in node.output}
    for index, node in enumerate(list(graph.node)):
        if node.op_type != "TFL_Convolution2DTransposeBias":
            continue
        data, weights_name, bias_name = node.input
        transpose = producers[data]
        assert transpose.op_type == "Transpose" and list(transpose.attribute[0].ints) == [0, 2, 3, 1]
        nchw_input = transpose.input[0]
        weights = numpy_helper.to_array(initializers[weights_name])  # O, H, W, I
        kernel = list(weights.shape[1:3])
        weights_iohw = np.ascontiguousarray(weights.transpose(3, 0, 1, 2))
        new_weights = f"{node.name}_weights_iohw"
        graph.initializer.append(numpy_helper.from_array(weights_iohw, new_weights))
        deconv_out = f"{node.name}_nchw"
        new_nodes = [
            helper.make_node("ConvTranspose", [nchw_input, new_weights, bias_name], [deconv_out],
                             name=f"{node.name}_deconv", kernel_shape=kernel, strides=kernel),
            helper.make_node("Transpose", [deconv_out], list(node.output),
                             name=f"{node.name}_to_nhwc", perm=[0, 2, 3, 1]),
        ]
        graph.node.remove(node)
        for offset, new_node in enumerate(new_nodes):
            graph.node.insert(index + offset, new_node)
        still_used = any(data in n.input for n in graph.node) or any(o.name == data for o in graph.output)
        if not still_used:
            graph.node.remove(transpose)
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))


def make_conv_defaults_explicit(onnx_path: Path) -> None:
    """Write out default pads, strides and dilations on Conv-like nodes.

    ONNX lets them default to 0 and 1, but ONNX Runtime's Core ML backend
    builds ML Programs that need them spelled out ("Required param 'pad' is
    missing"). The values are the defaults, so the model computes the same.
    """
    import onnx
    from onnx import helper

    model = onnx.load(str(onnx_path))
    shapes = {i.name: list(i.dims) for i in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type not in ("Conv", "ConvTranspose", "MaxPool", "AveragePool"):
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if "kernel_shape" in attrs:
            spatial = len(attrs["kernel_shape"])
        else:
            spatial = len(shapes[node.input[1]]) - 2
        if attrs.get("auto_pad", b"NOTSET") not in (b"NOTSET", "NOTSET"):
            continue
        defaults = {"pads": [0] * (2 * spatial), "strides": [1] * spatial}
        if node.op_type != "AveragePool":
            defaults["dilations"] = [1] * spatial
        for name, value in defaults.items():
            if name not in attrs:
                node.attribute.append(helper.make_attribute(name, value))
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))


def verify(tflite: Path, onnx_path: Path) -> dict:
    import onnxruntime as ort
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(tflite))
    interpreter.allocate_tensors()
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    rng = np.random.default_rng(0)
    feeds = {}
    for detail in inputs:
        shape = detail["shape"]
        # Image-like input (smooth noise). Per-pixel white noise amplifies float
        # rounding in the segmenter far beyond anything a camera frame produces.
        coarse = rng.uniform(0, 1, (shape[0], 8, 8, shape[3])).astype(np.float32)
        data = tf.image.resize(coarse, (shape[1], shape[2])).numpy().astype(detail["dtype"])
        interpreter.set_tensor(detail["index"], data)
        feeds[detail["name"]] = data
    interpreter.invoke()
    expected = {d["name"]: interpreter.get_tensor(d["index"]) for d in outputs}

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_inputs = session.get_inputs()
    # tf2onnx keeps tensor names; fall back to order if a name changed.
    feed = {}
    for i, item in enumerate(onnx_inputs):
        feed[item.name] = feeds.get(item.name, list(feeds.values())[i])
    actual = dict(zip([o.name for o in session.get_outputs()], session.run(None, feed)))

    report = {"inputs": [(i.name, i.shape) for i in onnx_inputs], "outputs": []}
    for (name, want), (onnx_name, got) in zip(expected.items(), actual.items()):
        diff = float(np.max(np.abs(want.astype(np.float32) - got.astype(np.float32))))
        scale = max(float(np.max(np.abs(want))), 1.0)  # absolute for outputs in [0, 1]
        report["outputs"].append({"tflite": name, "onnx": onnx_name, "shape": list(got.shape),
                                  "max_abs_diff": diff, "rel": diff / scale})
    return report


def main() -> int:
    download()
    OUT.mkdir(exist_ok=True)
    ok = True
    for source, target in MODELS.items():
        tflite, onnx_path = DOWNLOADS / source, OUT / target
        try:
            convert(tflite, onnx_path)
            replace_transpose_conv_bias(onnx_path)
            make_conv_defaults_explicit(onnx_path)
        except subprocess.CalledProcessError as error:
            print(f"FAIL convert {source}:\n{error.stderr[-3000:]}")
            ok = False
            continue
        report = verify(tflite, onnx_path)
        worst = max(o["rel"] for o in report["outputs"])
        status = "ok" if worst < 1e-3 else "MISMATCH"
        ok &= status == "ok"
        print(f"{status:8} {target:26} {onnx_path.stat().st_size / 1e6:5.2f} MB  worst rel diff {worst:.2e}")
        print("         " + json.dumps(report))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
