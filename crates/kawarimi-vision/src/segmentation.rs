//! Person segmentation: how likely each pixel is to belong to a person.

use ort::session::Session;
use ort::value::TensorRef;

use crate::image::ImageView;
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

    /// The mask as 8-bit levels, for upload or saving.
    pub fn to_u8(&self) -> Vec<u8> {
        self.data.iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect()
    }
}

pub struct PersonSegmenter {
    session: Session,
    input: Vec<f32>,
}

impl PersonSegmenter {
    pub fn new(paths: &ModelPaths, model: &ModelOptions) -> Result<Self> {
        let session = load("person segmentation", &paths.person_segmentation, model, AutoPlacement::Accelerator)?;
        expect_io("person segmentation", &session, &["input_1"], &["segment_back"])?;
        Ok(Self { session, input: Vec::new() })
    }

    /// Writes the mask for `img` into `mask`, reusing its buffer.
    pub fn segment_into(&mut self, img: &ImageView<'_>, mask: &mut PersonMask) -> Result<()> {
        crop_to_tensor(img, &full_roi(img.width(), img.height()), &SPEC, &mut self.input);
        let outputs = self.session.run(ort::inputs!["input_1" => TensorRef::from_array_view(([1usize, 144, 256, 3], self.input.as_slice()))?])?;
        let (_, out) = outputs["segment_back"].try_extract_tensor::<f32>()?;
        mask.width = SPEC.width;
        mask.height = SPEC.height;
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
