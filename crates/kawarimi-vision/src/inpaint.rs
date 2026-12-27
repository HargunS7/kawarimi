//! Filling in the parts of a picture that were never seen.
//!
//! The model is LaMa, "Resolution-robust Large Mask Inpainting with Fourier
//! Convolutions" by Suvorov et al. (Apache-2.0), as exported to ONNX by Carve
//! and shrunk by `tools/convert_inpainting.py`. It works on 512x512 pictures:
//! the picture is scaled down to that, filled, and the fill scaled back up.

use ort::session::Session;
use ort::value::TensorRef;

use crate::model::{Accelerator, AutoPlacement, ModelOptions, ModelPaths, expect_io, load};
use crate::{Error, Result};

/// Width and height the model works at.
pub const SIZE: usize = 512;

pub struct Inpainter {
    session: Session,
    image: Vec<f32>,
    mask: Vec<f32>,
}

impl Inpainter {
    /// Loads the model on the CPU with `threads` threads. Core ML can run
    /// only half of it and is then many times slower.
    pub fn new(paths: &ModelPaths, threads: usize) -> Result<Self> {
        let opts = ModelOptions { accelerator: Accelerator::Cpu, threads, cache_dir: None };
        let session = load("inpainting", &paths.inpainting, &opts, AutoPlacement::Efficient)?;
        expect_io("inpainting", &session, &["image", "mask"], &["output"])?;
        Ok(Self { session, image: vec![0.0; 3 * SIZE * SIZE], mask: vec![0.0; SIZE * SIZE] })
    }

    /// Paints over the holes in a `width` x `height` picture. `rgb` holds
    /// sRGB bytes, three per pixel; `hole` is nonzero where to paint. Returns
    /// the picture in the same layout, painted in the holes and as it was
    /// elsewhere. Small holes come out soft: the model sees the picture at
    /// 512x512.
    pub fn fill(&mut self, rgb: &[u8], hole: &[u8], width: usize, height: usize) -> Result<Vec<u8>> {
        let n = width * height;
        if rgb.len() != n * 3 || hole.len() != n || n == 0 {
            return Err(Error::Image(format!("inpainting wants {} RGB bytes and {n} mask bytes, got {} and {}", n * 3, rgb.len(), hole.len())));
        }
        if hole.iter().all(|&h| h == 0) {
            return Ok(rgb.to_vec());
        }
        if hole.iter().all(|&h| h != 0) {
            return Err(Error::Image("nothing of the picture is known".into()));
        }
        self.shrink(rgb, hole, width, height);
        let outputs = self.session.run(ort::inputs![
            "image" => TensorRef::from_array_view(([1usize, 3, SIZE, SIZE], self.image.as_slice()))?,
            "mask" => TensorRef::from_array_view(([1usize, 1, SIZE, SIZE], self.mask.as_slice()))?,
        ])?;
        let (shape, out) = outputs["output"].try_extract_tensor::<f32>()?;
        if shape[..] != [1, 3, SIZE as i64, SIZE as i64] {
            return Err(Error::Model { model: "inpainting", message: format!("output has shape {shape:?}") });
        }
        Ok(grow_back(rgb, hole, out, width, height))
    }

    /// Scales the picture and holes down to the model's size: planes of red,
    /// green and blue from 0 to 1, zero in the holes, and 1 in the mask where
    /// any pixel underneath is a hole.
    fn shrink(&mut self, rgb: &[u8], hole: &[u8], width: usize, height: usize) {
        let plane = SIZE * SIZE;
        for v in 0..SIZE {
            let (y0, y1) = span(v, height);
            for u in 0..SIZE {
                let (x0, x1) = span(u, width);
                let mut sum = [0u32; 3];
                let mut any_hole = false;
                for y in y0..y1 {
                    for x in x0..x1 {
                        let i = y * width + x;
                        any_hole |= hole[i] != 0;
                        for (c, s) in sum.iter_mut().enumerate() {
                            *s += u32::from(rgb[i * 3 + c]);
                        }
                    }
                }
                let at = v * SIZE + u;
                let count = ((x1 - x0) * (y1 - y0)) as f32;
                self.mask[at] = if any_hole { 1.0 } else { 0.0 };
                for (c, s) in sum.iter().enumerate() {
                    self.image[c * plane + at] = if any_hole { 0.0 } else { *s as f32 / count / 255.0 };
                }
            }
        }
    }
}

/// The source pixels a model pixel covers along a side `len` long: those
/// whose centres fall in it, or the nearest one when the picture is smaller.
fn span(i: usize, len: usize) -> (usize, usize) {
    let scale = len as f32 / SIZE as f32;
    let from = ((i as f32 * scale - 0.5).ceil().max(0.0) as usize).min(len - 1);
    let to = (((i + 1) as f32 * scale - 0.5).ceil().max(0.0) as usize).min(len);
    if to > from { (from, to) } else { (from, from + 1) }
}

/// The picture with its holes painted from the model's output, scaled up.
fn grow_back(rgb: &[u8], hole: &[u8], out: &[f32], width: usize, height: usize) -> Vec<u8> {
    let plane = SIZE * SIZE;
    let mut filled = rgb.to_vec();
    let (sx, sy) = (SIZE as f32 / width as f32, SIZE as f32 / height as f32);
    for y in 0..height {
        let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (SIZE - 1) as f32);
        let (v0, ty) = (fy as usize, fy.fract());
        let v1 = (v0 + 1).min(SIZE - 1);
        for x in 0..width {
            let i = y * width + x;
            if hole[i] == 0 {
                continue;
            }
            let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (SIZE - 1) as f32);
            let (u0, tx) = (fx as usize, fx.fract());
            let u1 = (u0 + 1).min(SIZE - 1);
            for c in 0..3 {
                let at = |u: usize, v: usize| out[c * plane + v * SIZE + u];
                let top = at(u0, v0) + (at(u1, v0) - at(u0, v0)) * tx;
                let bottom = at(u0, v1) + (at(u1, v1) - at(u0, v1)) * tx;
                filled[i * 3 + c] = (top + (bottom - top) * ty).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    filled
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_cover_every_pixel_once() {
        for len in [300, 512, 720, 1280] {
            let mut next = 0;
            for i in 0..SIZE {
                let (from, to) = span(i, len);
                assert!(to > from && to <= len, "{len}: {i} -> {from}..{to}");
                if len >= SIZE {
                    assert_eq!(from, next, "{len}: gap or overlap at {i}");
                    next = to;
                }
            }
            if len >= SIZE {
                assert_eq!(next, len);
            }
        }
    }

    #[test]
    fn only_holes_change_when_growing_back() {
        let (w, h) = (40, 20);
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i % 251) as u8).collect();
        let hole: Vec<u8> = (0..w * h).map(|i| u8::from(i % w > 30)).collect();
        let out = vec![100.0; 3 * SIZE * SIZE];
        let filled = grow_back(&rgb, &hole, &out, w, h);
        for i in 0..w * h {
            let px = &filled[i * 3..][..3];
            if hole[i] != 0 {
                assert_eq!(px, [100; 3]);
            } else {
                assert_eq!(px, &rgb[i * 3..][..3]);
            }
        }
    }
}
