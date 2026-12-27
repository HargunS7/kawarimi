//! Anchor centres for single-shot detectors (palm and face).
//!
//! Both MediaPipe detectors use fixed-size anchors, so only the centres matter:
//! for each feature-map cell, one anchor per (aspect ratio, interpolated scale)
//! pair of every layer that shares the cell's stride.

/// An anchor centre as a fraction of the model input size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Anchor {
    pub x: f32,
    pub y: f32,
}

/// Generates anchors for `input` x `input` models with the given layer strides,
/// one aspect ratio, an interpolated scale per layer, and a 0.5 cell offset.
pub fn ssd_anchors(input: usize, strides: &[usize]) -> Vec<Anchor> {
    let mut anchors = Vec::new();
    let mut layer = 0;
    while layer < strides.len() {
        let stride = strides[layer];
        let mut same = layer;
        while same < strides.len() && strides[same] == stride {
            same += 1;
        }
        // Each layer contributes its aspect ratio plus one interpolated scale.
        let per_cell = (same - layer) * 2;
        let cells = input.div_ceil(stride);
        for y in 0..cells {
            for x in 0..cells {
                let anchor = Anchor { x: (x as f32 + 0.5) / cells as f32, y: (y as f32 + 0.5) / cells as f32 };
                anchors.extend(std::iter::repeat_n(anchor, per_cell));
            }
        }
        layer = same;
    }
    anchors
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_match_models() {
        assert_eq!(ssd_anchors(192, &[8, 16, 16, 16]).len(), 2016);
        assert_eq!(ssd_anchors(128, &[8, 16, 16, 16]).len(), 896);
    }
}
