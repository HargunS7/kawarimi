"""Record MediaPipe's own results on the test images, as ground truth for Kawarimi's Rust pipeline.

Needs a Python environment with mediapipe installed:
    <python-with-mediapipe> -I tools/mediapipe_reference.py
Writes tools/downloads/reference/<image>.json and <image>_mask.png.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent.parent
DOWNLOADS = ROOT / "tools" / "downloads"
TESTDATA = DOWNLOADS / "testdata"
OUT = DOWNLOADS / "reference"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(DOWNLOADS / "hand_landmarker.task")),
        running_mode=vision.RunningMode.IMAGE, num_hands=2))
    faces = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
        base_options=python.BaseOptions(model_asset_path=str(DOWNLOADS / "blaze_face_short_range.tflite")),
        running_mode=vision.RunningMode.IMAGE))
    segmenter = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=python.BaseOptions(model_asset_path=str(DOWNLOADS / "selfie_segmenter_landscape.tflite")),
        running_mode=vision.RunningMode.IMAGE, output_confidence_masks=True))
    for path in sorted(TESTDATA.glob("*.jpg")):
        if "expected" in path.name:
            continue
        image = mp.Image.create_from_file(str(path))
        hand_result = hands.detect(image)
        face_result = faces.detect(image)
        seg = segmenter.segment(image).confidence_masks[0].numpy_view()
        record = {
            "width": image.width, "height": image.height,
            "hands": [{
                "handedness": h[0].category_name, "handedness_score": h[0].score,
                "landmarks": [[p.x, p.y, p.z] for p in lm],
            } for h, lm in zip(hand_result.handedness, hand_result.hand_landmarks)],
            "faces": [{
                "score": d.categories[0].score,
                "box": [d.bounding_box.origin_x, d.bounding_box.origin_y,
                        d.bounding_box.width, d.bounding_box.height],
                "keypoints": [[k.x, k.y] for k in d.keypoints],
            } for d in face_result.detections],
            "mask_mean": float(np.mean(seg)),
        }
        (OUT / f"{path.stem}.json").write_text(json.dumps(record, indent=1))
        mask = (np.clip(np.squeeze(seg), 0, 1) * 255).astype(np.uint8)
        mp.Image(image_format=mp.ImageFormat.GRAY8, data=mask)  # validates shape
        import cv2
        cv2.imwrite(str(OUT / f"{path.stem}_mask.png"), mask)
        print(f"{path.name:16} {image.width}x{image.height} hands={len(record['hands'])} "
              f"faces={len(record['faces'])} mask_mean={record['mask_mean']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
