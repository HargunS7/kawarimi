//! Hand, face and person tracking for Kawarimi.
//!
//! Runs Google's MediaPipe models (Apache-2.0, converted from TFLite to ONNX by
//! `tools/convert_models.py`) through ONNX Runtime. The pre- and post-processing
//! here is our own implementation of what MediaPipe's graphs do, written in plain
//! Rust so it runs the same on every platform.
//!
//! All geometry is in image pixel coordinates: x to the right, y down, rotations
//! in radians, clockwise on screen.

pub mod anchors;
pub mod detection;
pub mod face;
pub mod filter;
pub mod hands;
pub mod head;
pub mod image;
pub mod inpaint;
pub mod model;
pub mod rect;
pub mod segmentation;
mod shape;
mod shape_weights;
pub mod sides;
mod sign;
mod sign_weights;
pub mod taught;
pub mod warp;

pub use face::{FaceDetection, FaceDetector, FaceSmoother};
pub use detection::Detection;
pub use hands::{Finger, Hand, HandOptions, HandTracker, Handedness, PalmDetector, PalmOutcomes, search_part};
pub use head::{HeadBox, HeadFinder, Region};
pub use image::{ImageView, PixelFormat};
pub use inpaint::Inpainter;
pub use model::{Accelerator, ModelPaths};
pub use rect::RotatedRect;
pub use segmentation::{MaskModel, MaskSmoother, PersonMask, PersonSegmenter};
pub use sides::Sides;
pub use sign::Sign;
pub use taught::{Look, Shape, Taught};

/// Errors from loading or running a model.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("ONNX Runtime: {0}")]
    Ort(#[from] ort::Error),
    #[error("model {model}: {message}")]
    Model { model: &'static str, message: String },
    #[error("image: {0}")]
    Image(String),
}

impl From<ort::Error<ort::session::builder::SessionBuilder>> for Error {
    fn from(e: ort::Error<ort::session::builder::SessionBuilder>) -> Self {
        Error::Ort(e.into())
    }
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// A 2D point in image pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point {
    pub x: f32,
    pub y: f32,
}

impl Point {
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

/// A landmark: image pixels for x and y; z is depth relative to the wrist,
/// in the same pixel scale (smaller is closer to the camera).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Landmark {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

/// Wraps an angle into [-pi, pi).
pub fn normalize_radians(angle: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    angle - TAU * ((angle + PI) / TAU).floor()
}
