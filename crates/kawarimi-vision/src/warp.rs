//! Crops a (possibly rotated) region of an image into a model's input tensor.

use crate::image::ImageView;
use crate::rect::RotatedRect;

/// What to sample outside the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Border {
    /// Black, as in letterbox padding.
    Zero,
    /// The nearest edge pixel.
    Replicate,
}

/// Size and value range of a model's RGB input.
#[derive(Clone, Copy, Debug)]
pub struct TensorSpec {
    pub width: usize,
    pub height: usize,
    /// Values that pixel levels 0 and 255 map to.
    pub range: (f32, f32),
    pub border: Border,
}

/// Fills `out` with an NHWC float tensor of `roi` sampled from `img`.
///
/// Output pixel (i, j) samples the point at fraction (i / width, j / height) of
/// `roi`, with source pixel centres on integer coordinates. This matches the
/// sampling MediaPipe's CPU preprocessing uses, so landmarks decode back onto the
/// image the same way.
pub fn crop_to_tensor(img: &ImageView<'_>, roi: &RotatedRect, spec: &TensorSpec, out: &mut Vec<f32>) {
    let (w, h) = (spec.width, spec.height);
    out.clear();
    out.reserve(w * h * 3);

    let origin = roi.to_image(0.0, 0.0);
    let right = roi.to_image(1.0, 0.0);
    let down = roi.to_image(0.0, 1.0);
    let step_x = ((right.x - origin.x) / w as f32, (right.y - origin.y) / w as f32);
    let step_y = ((down.x - origin.x) / h as f32, (down.y - origin.y) / h as f32);

    let scale = (spec.range.1 - spec.range.0) / 255.0;
    let offset = spec.range.0;
    let max_x = img.width() as i64 - 1;
    let max_y = img.height() as i64 - 1;

    for j in 0..h {
        let row_x = origin.x + step_y.0 * j as f32;
        let row_y = origin.y + step_y.1 * j as f32;
        for i in 0..w {
            let sx = row_x + step_x.0 * i as f32;
            let sy = row_y + step_x.1 * i as f32;
            let x0 = sx.floor();
            let y0 = sy.floor();
            let fx = sx - x0;
            let fy = sy - y0;
            let (x0, y0) = (x0 as i64, y0 as i64);

            let rgb = if x0 >= 0 && y0 >= 0 && x0 < max_x && y0 < max_y {
                let (x, y) = (x0 as usize, y0 as usize);
                lerp4(img.rgb(x, y), img.rgb(x + 1, y), img.rgb(x, y + 1), img.rgb(x + 1, y + 1), fx, fy)
            } else {
                let fetch = |x: i64, y: i64| -> [f32; 3] {
                    match spec.border {
                        Border::Replicate => img.rgb(x.clamp(0, max_x) as usize, y.clamp(0, max_y) as usize),
                        Border::Zero if x < 0 || y < 0 || x > max_x || y > max_y => [0.0; 3],
                        Border::Zero => img.rgb(x as usize, y as usize),
                    }
                };
                lerp4(fetch(x0, y0), fetch(x0 + 1, y0), fetch(x0, y0 + 1), fetch(x0 + 1, y0 + 1), fx, fy)
            };
            out.extend_from_slice(&[rgb[0] * scale + offset, rgb[1] * scale + offset, rgb[2] * scale + offset]);
        }
    }
}

#[inline(always)]
fn lerp4(a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3], fx: f32, fy: f32) -> [f32; 3] {
    let mut o = [0.0; 3];
    for k in 0..3 {
        let top = a[k] + (b[k] - a[k]) * fx;
        let bottom = c[k] + (d[k] - c[k]) * fx;
        o[k] = top + (bottom - top) * fy;
    }
    o
}

/// The square region, centred on the image, that letterboxes it into a square
/// model input (padding the shorter side).
pub fn letterbox_roi(width: u32, height: u32) -> RotatedRect {
    let side = width.max(height) as f32;
    RotatedRect { cx: width as f32 / 2.0, cy: height as f32 / 2.0, width: side, height: side, angle: 0.0 }
}

/// The whole image, stretched to the model input.
pub fn full_roi(width: u32, height: u32) -> RotatedRect {
    RotatedRect { cx: width as f32 / 2.0, cy: height as f32 / 2.0, width: width as f32, height: height as f32, angle: 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::PixelFormat;

    #[test]
    fn identity_crop_copies_pixels() {
        // 4x2 RGB gradient, cropped at its own size, should come back unchanged.
        let data: Vec<u8> = (0..24).map(|v| v as u8 * 10).collect();
        let img = ImageView::packed(&data, 4, 2, PixelFormat::Rgb8).unwrap();
        let spec = TensorSpec { width: 4, height: 2, range: (0.0, 255.0), border: Border::Replicate };
        let mut out = Vec::new();
        crop_to_tensor(&img, &full_roi(4, 2), &spec, &mut out);
        let want: Vec<f32> = data.iter().map(|&v| v as f32).collect();
        assert_eq!(out, want);
    }

    #[test]
    fn letterbox_pads_with_zero() {
        let data = vec![255u8; 4 * 2 * 3];
        let img = ImageView::packed(&data, 4, 2, PixelFormat::Rgb8).unwrap();
        let spec = TensorSpec { width: 4, height: 4, range: (-1.0, 1.0), border: Border::Zero };
        let mut out = Vec::new();
        crop_to_tensor(&img, &letterbox_roi(4, 2), &spec, &mut out);
        // Row 0 is padding (-1), row 2 is image (1).
        assert_eq!(out[0], -1.0);
        assert_eq!(out[2 * 4 * 3], 1.0);
    }
}
