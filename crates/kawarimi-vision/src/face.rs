//! Face detection with six keypoints (eyes, nose, mouth, ears), for faces
//! within about two metres of the camera.

use ort::session::Session;
use ort::value::TensorRef;

use crate::anchors::{Anchor, ssd_anchors};
use crate::detection::{DecodeOptions, Detection, decode, weighted_nms};
use crate::filter::{OneEuro, OneEuroParams};
use crate::image::ImageView;
use crate::model::{ModelOptions, ModelPaths, expect_io, load, AutoPlacement};
use crate::warp::{Border, TensorSpec, crop_to_tensor, letterbox_roi};
use crate::{Point, Result};

const SPEC: TensorSpec = TensorSpec { width: 128, height: 128, range: (-1.0, 1.0), border: Border::Zero };

/// A face in image pixels. Keypoint "left" and "right" are the person's own,
/// in a mirrored (selfie) image.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceDetection {
    pub score: f32,
    pub xmin: f32,
    pub ymin: f32,
    pub width: f32,
    pub height: f32,
    pub right_eye: Point,
    pub left_eye: Point,
    pub nose: Point,
    pub mouth: Point,
    pub right_ear: Point,
    pub left_ear: Point,
}

impl From<Detection> for FaceDetection {
    fn from(d: Detection) -> Self {
        let k = &d.keypoints;
        FaceDetection {
            score: d.score,
            xmin: d.xmin,
            ymin: d.ymin,
            width: d.width(),
            height: d.height(),
            right_eye: k[0],
            left_eye: k[1],
            nose: k[2],
            mouth: k[3],
            right_ear: k[4],
            left_ear: k[5],
        }
    }
}

pub struct FaceDetector {
    session: Session,
    anchors: Vec<Anchor>,
    input: Vec<f32>,
    /// Minimum detection score.
    pub min_score: f32,
}

impl FaceDetector {
    pub fn new(paths: &ModelPaths, model: &ModelOptions) -> Result<Self> {
        let session = load("face detection", &paths.face_detection, model, AutoPlacement::Accelerator)?;
        expect_io("face detection", &session, &["input"], &["regressors", "classificators"])?;
        Ok(Self { session, anchors: ssd_anchors(128, &[8, 16, 16, 16]), input: Vec::new(), min_score: 0.5 })
    }

    /// Faces in the image, best first.
    pub fn detect(&mut self, img: &ImageView<'_>) -> Result<Vec<FaceDetection>> {
        let roi = letterbox_roi(img.width(), img.height());
        crop_to_tensor(img, &roi, &SPEC, &mut self.input);
        let outputs = self.session.run(ort::inputs!["input" => TensorRef::from_array_view(([1usize, 128, 128, 3], self.input.as_slice()))?])?;
        let (_, boxes) = outputs["regressors"].try_extract_tensor::<f32>()?;
        let (_, scores) = outputs["classificators"].try_extract_tensor::<f32>()?;
        let opts = DecodeOptions { input_size: 128.0, num_keypoints: 6, num_coords: 16, min_score: self.min_score };
        let dets = decode(boxes, scores, &self.anchors, &opts, &roi);
        Ok(weighted_nms(dets, 0.3, usize::MAX).into_iter().map(FaceDetection::from).collect())
    }
}

/// Steadies faces from frame to frame: the detector's eyes and box jitter by
/// some pixels on a head held still.
#[derive(Default)]
pub struct FaceSmoother {
    /// The faces last seen, smoothed, with a filter for each of their numbers.
    last: Vec<(FaceDetection, [OneEuro; 16])>,
}

impl FaceSmoother {
    /// Smooths the faces found on the frame taken at `time`, in seconds.
    pub fn smooth(&mut self, faces: &mut [FaceDetection], time: f64) {
        let params = OneEuroParams::default();
        let mut last = std::mem::take(&mut self.last);
        for face in faces {
            let near = |(was, _): &(FaceDetection, [OneEuro; 16])| (was.xmin - face.xmin).hypot(was.ymin - face.ymin) < was.width / 2.0;
            let mut filters = match last.iter().position(near) {
                Some(i) => last.swap_remove(i).1,
                None => [OneEuro::default(); 16],
            };
            let width = face.width;
            let FaceDetection { xmin, ymin, width: w, height, right_eye, left_eye, nose, mouth, right_ear, left_ear, .. } = face;
            let mut numbers = vec![xmin, ymin, w, height];
            for p in [right_eye, left_eye, nose, mouth, right_ear, left_ear] {
                numbers.extend([&mut p.x, &mut p.y]);
            }
            for (v, filter) in numbers.into_iter().zip(&mut filters) {
                *v = filter.filter(*v, time, width, &params);
            }
            self.last.push((face.clone(), filters));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(x: f32, eye: f32) -> FaceDetection {
        let p = |x: f32| Point { x, y: 250.0 };
        FaceDetection { score: 1.0, xmin: x, ymin: 200.0, width: 180.0, height: 180.0, right_eye: p(eye), left_eye: p(x + 125.0), nose: p(x), mouth: p(x), right_ear: p(x), left_ear: p(x) }
    }

    #[test]
    fn a_still_eye_stops_shaking_and_a_new_face_starts_where_it_is() {
        let mut s = FaceSmoother::default();
        let mut seen = Vec::new();
        for i in 0..90 {
            let mut f = [face(500.0, 555.0 + if i % 2 == 0 { 4.0 } else { -4.0 })];
            s.smooth(&mut f, f64::from(i) / 30.0);
            seen.push(f[0].right_eye.x);
        }
        let shake = seen[60..].windows(2).map(|w| (w[0] - w[1]).abs()).fold(0.0, f32::max);
        assert!(shake < 3.0, "{shake}");
        let mut other = [face(100.0, 155.0)];
        s.smooth(&mut other, 3.0);
        assert_eq!(other[0], face(100.0, 155.0));
    }
}
