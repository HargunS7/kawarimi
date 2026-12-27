//! Decoding single-shot detector outputs into boxes and keypoints, and merging
//! overlapping boxes by weighted non-maximum suppression.

use crate::anchors::Anchor;
use crate::rect::{RotatedRect, iou};
use crate::Point;

/// A detected object in image pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct Detection {
    pub score: f32,
    pub xmin: f32,
    pub ymin: f32,
    pub xmax: f32,
    pub ymax: f32,
    pub keypoints: Vec<Point>,
}

impl Detection {
    pub fn width(&self) -> f32 {
        self.xmax - self.xmin
    }

    pub fn height(&self) -> f32 {
        self.ymax - self.ymin
    }

    pub fn center(&self) -> Point {
        Point::new((self.xmin + self.xmax) / 2.0, (self.ymin + self.ymax) / 2.0)
    }

    fn bounds(&self) -> (f32, f32, f32, f32) {
        (self.xmin, self.ymin, self.xmax, self.ymax)
    }
}

/// How a detector lays out its raw outputs.
#[derive(Clone, Copy, Debug)]
pub struct DecodeOptions {
    /// Model input side in pixels; raw offsets are in these units.
    pub input_size: f32,
    pub num_keypoints: usize,
    /// Values per anchor in the box tensor: 4 box values then 2 per keypoint.
    pub num_coords: usize,
    pub min_score: f32,
}

/// Decodes every anchor scoring at least `min_score`. `roi` is the image region
/// the model input covered, used to map results back to image pixels.
pub fn decode(boxes: &[f32], scores: &[f32], anchors: &[Anchor], opts: &DecodeOptions, roi: &RotatedRect) -> Vec<Detection> {
    debug_assert_eq!(boxes.len(), anchors.len() * opts.num_coords);
    debug_assert_eq!(scores.len(), anchors.len());
    // Model output space is the unrotated ROI, so a point maps with one scale and offset.
    let to_px = |u: f32, v: f32| roi.to_image(u, v);
    let s = opts.input_size;

    let mut out = Vec::new();
    for (i, (anchor, &raw_score)) in anchors.iter().zip(scores).enumerate() {
        let score = sigmoid(raw_score.clamp(-100.0, 100.0));
        if score < opts.min_score {
            continue;
        }
        let r = &boxes[i * opts.num_coords..(i + 1) * opts.num_coords];
        let cx = r[0] / s + anchor.x;
        let cy = r[1] / s + anchor.y;
        let w = r[2] / s;
        let h = r[3] / s;
        let tl = to_px(cx - w / 2.0, cy - h / 2.0);
        let br = to_px(cx + w / 2.0, cy + h / 2.0);
        let keypoints = (0..opts.num_keypoints)
            .map(|k| to_px(r[4 + 2 * k] / s + anchor.x, r[5 + 2 * k] / s + anchor.y))
            .collect();
        out.push(Detection { score, xmin: tl.x, ymin: tl.y, xmax: br.x, ymax: br.y, keypoints });
    }
    out
}

/// Groups detections that overlap the best remaining one by more than
/// `iou_threshold`, and replaces each group with its score-weighted average
/// box and keypoints (keeping the best score). Returns at most `max` results,
/// best first.
pub fn weighted_nms(mut dets: Vec<Detection>, iou_threshold: f32, max: usize) -> Vec<Detection> {
    dets.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut out = Vec::new();
    while !dets.is_empty() && out.len() < max {
        let best = dets[0].bounds();
        let (group, rest): (Vec<_>, Vec<_>) = dets.into_iter().partition(|d| iou(best, d.bounds()) > iou_threshold);
        dets = rest;

        let total: f32 = group.iter().map(|d| d.score).sum();
        let mut merged = group[0].clone();
        merged.xmin = group.iter().map(|d| d.xmin * d.score).sum::<f32>() / total;
        merged.ymin = group.iter().map(|d| d.ymin * d.score).sum::<f32>() / total;
        merged.xmax = group.iter().map(|d| d.xmax * d.score).sum::<f32>() / total;
        merged.ymax = group.iter().map(|d| d.ymax * d.score).sum::<f32>() / total;
        for (k, kp) in merged.keypoints.iter_mut().enumerate() {
            kp.x = group.iter().map(|d| d.keypoints[k].x * d.score).sum::<f32>() / total;
            kp.y = group.iter().map(|d| d.keypoints[k].y * d.score).sum::<f32>() / total;
        }
        out.push(merged);
    }
    out
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(score: f32, x: f32) -> Detection {
        Detection { score, xmin: x, ymin: 0.0, xmax: x + 10.0, ymax: 10.0, keypoints: vec![Point::new(x, 0.0)] }
    }

    #[test]
    fn nms_merges_overlaps_and_keeps_separate() {
        let out = weighted_nms(vec![det(0.6, 1.0), det(0.9, 0.0), det(0.8, 50.0)], 0.3, 10);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].score, 0.9);
        // Weighted toward the better box: (0*0.9 + 1*0.6) / 1.5.
        assert!((out[0].xmin - 0.4).abs() < 1e-5);
        assert!((out[0].keypoints[0].x - 0.4).abs() < 1e-5);
        assert_eq!(out[1].xmin, 50.0);
    }
}
