//! Person segmentation: how likely each pixel is to belong to a person.

use std::time::Instant;

use ort::session::Session;
use ort::value::TensorRef;

use crate::image::{ImageView, PixelFormat};
use crate::model::{ModelOptions, ModelPaths, expect_io, load, AutoPlacement};
use crate::warp::{Border, TensorSpec, crop_to_tensor, full_roi};
use crate::Result;

const SPEC: TensorSpec = TensorSpec { width: 256, height: 144, range: (0.0, 1.0), border: Border::Replicate };

/// A low-resolution person mask covering the whole image (stretched to it).
/// Upload it as a texture and sample with bilinear filtering.
#[derive(Clone, Debug, Default)]
pub struct PersonMask {
    pub width: usize,
    pub height: usize,
    /// Row-major, 0 (background) to 1 (person).
    pub data: Vec<f32>,
}

impl PersonMask {
    /// Bilinear sample at a fraction (u, v) of the image, each 0..1.
    pub fn sample(&self, u: f32, v: f32) -> f32 {
        let x = (u * self.width as f32 - 0.5).clamp(0.0, (self.width - 1) as f32);
        let y = (v * self.height as f32 - 0.5).clamp(0.0, (self.height - 1) as f32);
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(self.width - 1), (y0 + 1).min(self.height - 1));
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let at = |x: usize, y: usize| self.data[y * self.width + x];
        let top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * fx;
        let bottom = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * fx;
        top + (bottom - top) * fy
    }

    /// The mask at a whole fraction of its size, `width` across or a little
    /// more, each pixel the most of those it stands for.
    pub fn coarser(&self, width: usize) -> Self {
        let n = (self.width / width.max(1)).max(1);
        let (w, h) = (self.width.div_ceil(n), self.height.div_ceil(n));
        let mut data = vec![0.0f32; w * h];
        for (y, line) in self.data.chunks_exact(self.width.max(1)).enumerate() {
            for (part, out) in line.chunks(n).zip(&mut data[y / n * w..]) {
                *out = part.iter().fold(*out, |m, &v| m.max(v));
            }
        }
        Self { width: w, height: h, data }
    }

    /// The mask as 8-bit levels, for upload or saving.
    pub fn to_u8(&self) -> Vec<u8> {
        self.data.iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect()
    }
}

/// The models that can find the person, best first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskModel {
    /// Longpipe's medium matting model: clean edges, fingers told apart.
    Fine,
    /// Longpipe's small one, for slower computers.
    Small,
    /// MediaPipe's selfie segmenter: rough, but quick anywhere.
    Light,
}

impl MaskModel {
    pub const ALL: [Self; 3] = [Self::Fine, Self::Small, Self::Light];

    /// The longest a mask may take, in ms, for the model to be chosen. Masks
    /// are made beside the hand tracking, which has 28 ms for a frame.
    fn budget(self) -> f32 {
        match self {
            Self::Fine => 12.0,
            Self::Small => 16.0,
            Self::Light => f32::MAX,
        }
    }

    fn size(self) -> (usize, usize) {
        match self {
            Self::Fine => (512, 320),
            Self::Small => (384, 224),
            Self::Light => (SPEC.width, SPEC.height),
        }
    }
}

/// Runs timed when choosing a model, after `UNTIMED` to set it up. The
/// quickest counts, as other models are loading at the same time.
const TIMED: usize = 6;
const UNTIMED: usize = 3;

pub struct PersonSegmenter {
    session: Session,
    model: MaskModel,
    input: Vec<f32>,
}

impl PersonSegmenter {
    /// The best model that is there and quick enough on this computer.
    pub fn new(paths: &ModelPaths, opts: &ModelOptions) -> Result<Self> {
        for model in [MaskModel::Fine, MaskModel::Small] {
            match Self::with(paths, opts, model).and_then(|mut s| s.quickest().map(|ms| (s, ms))) {
                Ok((s, ms)) if ms <= model.budget() => return Ok(s),
                Ok((_, ms)) => println!("person mask: {model:?} takes {ms:.0} ms here, too long"),
                Err(e) => eprintln!("person mask: {e}"),
            }
        }
        Self::with(paths, opts, MaskModel::Light)
    }

    pub fn with(paths: &ModelPaths, opts: &ModelOptions, model: MaskModel) -> Result<Self> {
        let (name, path, input, output) = match model {
            MaskModel::Fine => ("person matting", &paths.person_matting, "rgb", "alpha"),
            MaskModel::Small => ("small person matting", &paths.person_matting_small, "rgb", "alpha"),
            MaskModel::Light => ("person segmentation", &paths.person_segmentation, "input_1", "segment_back"),
        };
        let session = load(name, path, opts, AutoPlacement::Accelerator)?;
        expect_io(name, &session, &[input], &[output])?;
        Ok(Self { session, model, input: Vec::new() })
    }

    pub fn model(&self) -> MaskModel {
        self.model
    }

    /// The quickest of a few runs on a grey picture, in ms.
    fn quickest(&mut self) -> Result<f32> {
        let (w, h) = (1280, 720);
        let grey = vec![128u8; w * h * 4];
        let img = ImageView::packed(&grey, w as u32, h as u32, PixelFormat::Bgra8)?;
        let mut mask = PersonMask::default();
        let mut best = f32::MAX;
        for i in 0..UNTIMED + TIMED {
            let t = Instant::now();
            self.segment_into(&img, &mut mask)?;
            if i >= UNTIMED {
                best = best.min(t.elapsed().as_secs_f32() * 1000.0);
            }
        }
        Ok(best)
    }

    /// Writes the mask for `img` into `mask`, reusing its buffer.
    pub fn segment_into(&mut self, img: &ImageView<'_>, mask: &mut PersonMask) -> Result<()> {
        let (w, h) = self.model.size();
        let outputs = if self.model == MaskModel::Light {
            crop_to_tensor(img, &full_roi(img.width(), img.height()), &SPEC, &mut self.input);
            self.session.run(ort::inputs!["input_1" => TensorRef::from_array_view(([1usize, h, w, 3], self.input.as_slice()))?])?
        } else {
            planes(img, w, h, &mut self.input);
            self.session.run(ort::inputs!["rgb" => TensorRef::from_array_view(([1usize, 3, h, w], self.input.as_slice()))?])?
        };
        let (_, out) = outputs[0].try_extract_tensor::<f32>()?;
        mask.width = w;
        mask.height = h;
        mask.data.clear();
        mask.data.extend_from_slice(out);
        Ok(())
    }

    pub fn segment(&mut self, img: &ImageView<'_>) -> Result<PersonMask> {
        let mut mask = PersonMask::default();
        self.segment_into(img, &mut mask)?;
        Ok(mask)
    }
}

/// Fills `out` with the image shrunk to `w` by `h`, as a plane each of red,
/// green and blue, 0 to 1. Each value is the mean of four pixels spread over
/// the part of the image it stands for, so that thin things do not flicker.
fn planes(img: &ImageView<'_>, w: usize, h: usize, out: &mut Vec<f32>) {
    let spots = |n: usize, size: u32| -> Vec<[usize; 2]> {
        let step = size as f32 / n as f32;
        (0..n).map(|i| [0.25, 0.75].map(|k| (((i as f32 + k) * step) as usize).min(size as usize - 1))).collect()
    };
    let (xs, ys) = (spots(w, img.width()), spots(h, img.height()));
    out.clear();
    out.resize(3 * w * h, 0.0);
    let (red, rest) = out.split_at_mut(w * h);
    let (green, blue) = rest.split_at_mut(w * h);
    for (j, y) in ys.iter().enumerate() {
        for (i, x) in xs.iter().enumerate() {
            let [a, b, c, d] = [img.rgb(x[0], y[0]), img.rgb(x[1], y[0]), img.rgb(x[0], y[1]), img.rgb(x[1], y[1])];
            let mean = |k: usize| (a[k] + b[k] + c[k] + d[k]) / (4.0 * 255.0);
            let at = j * w + i;
            (red[at], green[at], blue[at]) = (mean(0), mean(1), mean(2));
        }
    }
}

/// Steadies masks from frame to frame. Small changes, which are the model
/// wavering, come in over a few frames; large ones, which are the person
/// moving, at once, so that nothing trails behind them.
#[derive(Default)]
pub struct MaskSmoother {
    last: PersonMask,
}

/// How much of the smallest change is taken each frame, and the change from
/// which all of it is.
const TAKEN: f32 = 0.35;
const MOVED: f32 = 0.25;

impl MaskSmoother {
    pub fn smooth(&mut self, mask: &mut PersonMask) {
        if (self.last.width, self.last.height) == (mask.width, mask.height) {
            for (new, old) in mask.data.iter_mut().zip(&self.last.data) {
                let change = *new - old;
                *new = old + change * (TAKEN + (1.0 - TAKEN) * (change.abs() / MOVED).min(1.0));
            }
        }
        self.last.clone_from(mask);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planes_hold_each_colour_apart() {
        // Red on the left, blue on the right, in BGRA.
        let data: Vec<u8> = (0..8 * 4).flat_map(|i| if i % 8 < 4 { [0, 0, 255, 255] } else { [255, 0, 0, 255] }).collect();
        let img = ImageView::packed(&data, 8, 4, PixelFormat::Bgra8).unwrap();
        let mut out = Vec::new();
        planes(&img, 4, 2, &mut out);
        assert_eq!(out[..8], [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]);
        assert_eq!(out[8..16], [0.0; 8]);
        assert_eq!(out[16..], [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn wavering_is_steadied_but_moving_is_not_held_back() {
        let of = |v: f32| PersonMask { width: 1, height: 1, data: vec![v] };
        let mut s = MaskSmoother::default();
        let mut see = |v: f32| {
            let mut m = of(v);
            s.smooth(&mut m);
            m.data[0]
        };
        assert_eq!(see(0.5), 0.5);
        assert!((see(0.55) - 0.5).abs() < 0.03);
        assert_eq!(see(1.0), 1.0);
        assert_eq!(see(0.0), 0.0);
    }

    #[test]
    fn a_coarser_mask_keeps_thin_things() {
        let mut data = vec![0.0; 8 * 4];
        data[8 + 5] = 1.0;
        let coarse = PersonMask { width: 8, height: 4, data }.coarser(4);
        assert_eq!((coarse.width, coarse.height), (4, 2));
        assert_eq!(coarse.data, [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }
}
