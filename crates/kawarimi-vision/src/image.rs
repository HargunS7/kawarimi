//! Borrowed views of camera frames in the pixel layouts cameras deliver.

use crate::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    Rgb8,
    Rgba8,
    Bgra8,
}

impl PixelFormat {
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            PixelFormat::Rgb8 => 3,
            PixelFormat::Rgba8 | PixelFormat::Bgra8 => 4,
        }
    }

    /// Byte offsets of red, green and blue within one pixel.
    const fn rgb_offsets(self) -> [usize; 3] {
        match self {
            PixelFormat::Rgb8 | PixelFormat::Rgba8 => [0, 1, 2],
            PixelFormat::Bgra8 => [2, 1, 0],
        }
    }
}

/// An 8-bit image borrowed from a camera buffer or decoded file.
#[derive(Clone, Copy, Debug)]
pub struct ImageView<'a> {
    data: &'a [u8],
    width: u32,
    height: u32,
    stride: usize,
    format: PixelFormat,
}

impl<'a> ImageView<'a> {
    /// `stride` is the number of bytes from one row to the next.
    pub fn new(data: &'a [u8], width: u32, height: u32, stride: usize, format: PixelFormat) -> Result<Self> {
        let row = width as usize * format.bytes_per_pixel();
        if width == 0 || height == 0 {
            return Err(Error::Image("image is empty".into()));
        }
        if stride < row {
            return Err(Error::Image(format!("stride {stride} is shorter than a row ({row} bytes)")));
        }
        let needed = stride * (height as usize - 1) + row;
        if data.len() < needed {
            return Err(Error::Image(format!("buffer has {} bytes, needs {needed}", data.len())));
        }
        Ok(Self { data, width, height, stride, format })
    }

    /// A tightly packed image (no row padding).
    pub fn packed(data: &'a [u8], width: u32, height: u32, format: PixelFormat) -> Result<Self> {
        Self::new(data, width, height, width as usize * format.bytes_per_pixel(), format)
    }

    /// Part of the image, sharing its pixels. It must lie inside.
    pub fn crop(&self, part: crate::Region) -> Result<Self> {
        if part.x + part.width > self.width || part.y + part.height > self.height {
            return Err(Error::Image(format!("{part:?} is not inside {}x{}", self.width, self.height)));
        }
        let start = part.y as usize * self.stride + part.x as usize * self.format.bytes_per_pixel();
        Self::new(&self.data[start.min(self.data.len())..], part.width, part.height, self.stride, self.format)
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn format(&self) -> PixelFormat {
        self.format
    }

    pub fn stride(&self) -> usize {
        self.stride
    }

    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Red, green and blue (0-255) at an in-bounds pixel.
    #[inline(always)]
    pub(crate) fn rgb(&self, x: usize, y: usize) -> [f32; 3] {
        let i = y * self.stride + x * self.format.bytes_per_pixel();
        let [r, g, b] = self.format.rgb_offsets();
        [self.data[i + r] as f32, self.data[i + g] as f32, self.data[i + b] as f32]
    }
}
