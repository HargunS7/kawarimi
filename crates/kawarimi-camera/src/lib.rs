//! Webcam capture. Frames arrive on a capture thread as tightly packed BGRA.
//!
//! macOS uses AVFoundation and Windows uses Media Foundation.

use std::sync::{Arc, Mutex, Weak};

#[cfg(target_os = "macos")]
mod macos;
#[cfg(windows)]
mod windows;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[cfg_attr(not(windows), error("camera access was denied; allow it in System Settings > Privacy & Security > Camera"))]
    #[cfg_attr(windows, error("camera access was denied; allow desktop apps in Settings > Privacy & security > Camera"))]
    Denied,
    #[error("no camera found")]
    NoCamera,
    #[error("could not open the camera: {0}")]
    Open(String),
    #[error("camera capture is not supported on this platform yet")]
    Unsupported,
}

pub type Result<T> = std::result::Result<T, Error>;

/// Whether the app may use the camera.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Permission {
    Granted,
    Denied,
    /// The user has not been asked yet.
    NotAsked,
}

/// Returns the current camera permission without asking.
pub fn permission() -> Permission {
    #[cfg(target_os = "macos")]
    return macos::permission();
    #[cfg(not(target_os = "macos"))]
    Permission::Granted
}

/// Asks the user for camera access if they have not answered yet, blocking
/// until they do. Returns whether access is granted.
pub fn request_permission() -> bool {
    #[cfg(target_os = "macos")]
    return macos::request_permission();
    #[cfg(not(target_os = "macos"))]
    true
}

/// One captured frame: BGRA, `width * 4` bytes per row.
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
    /// Capture time in seconds on the camera's clock, which only goes forward.
    pub time: f64,
    /// Counts frames from 0 since the camera opened.
    pub seq: u64,
    pool: Weak<Pool>,
}

impl Frame {
    /// A frame from somewhere other than a camera, such as a test picture.
    pub fn new(width: u32, height: u32, data: Vec<u8>, time: f64, seq: u64) -> Self {
        assert_eq!(data.len(), width as usize * height as usize * 4, "frame data must be width * height * 4 bytes");
        Self { width, height, data, time, seq, pool: Weak::new() }
    }

    pub fn stride(&self) -> usize {
        self.width as usize * 4
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        if let Some(pool) = self.pool.upgrade() {
            pool.give_back(std::mem::take(&mut self.data));
        }
    }
}

/// Recycles frame buffers so steady capture does not allocate.
#[derive(Default)]
struct Pool {
    free: Mutex<Vec<Vec<u8>>>,
}

impl Pool {
    const KEEP: usize = 6;

    fn take(&self, len: usize) -> Vec<u8> {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        match free.iter().position(|b| b.capacity() >= len) {
            Some(i) => {
                let mut buf = free.swap_remove(i);
                buf.clear();
                buf
            }
            None => Vec::with_capacity(len),
        }
    }

    fn give_back(&self, buf: Vec<u8>) {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        if free.len() < Self::KEEP && buf.capacity() > 0 {
            free.push(buf);
        }
    }
}

/// Draws a BGRA picture of `from` size into one of `to` size, filling it:
/// what does not fit the shape is cut off evenly. Both are packed.
#[cfg_attr(not(windows), allow(dead_code))]
fn fill(source: &[u8], from: (usize, usize), out: &mut [u8], to: (usize, usize)) {
    let ((sw, sh), (w, h)) = (from, to);
    if from == to {
        out.copy_from_slice(source);
        return;
    }
    // Source pixels per output pixel, in 1/65536ths.
    let step = ((sw as u64) << 16).div_euclid(w as u64).min(((sh as u64) << 16).div_euclid(h as u64));
    let left = (((sw as u64) << 16) - step * w as u64) / 2;
    let top = (((sh as u64) << 16) - step * h as u64) / 2;
    // The two source pixels either side of an output one, and how far
    // between them, out of 256.
    let at = |start: u64, i: usize, size: usize| {
        let p = (start + step * i as u64 + step / 2).saturating_sub(1 << 15);
        let low = (p >> 16) as usize;
        (low.min(size - 1), (low + 1).min(size - 1), (p >> 8) as u32 & 0xff)
    };
    let columns: Vec<_> = (0..w).map(|x| at(left, x, sw)).collect();
    for (y, line) in out.chunks_exact_mut(w * 4).take(h).enumerate() {
        let (y0, y1, down) = at(top, y, sh);
        let (upper, lower) = (&source[y0 * sw * 4..][..sw * 4], &source[y1 * sw * 4..][..sw * 4]);
        for (pixel, &(x0, x1, across)) in line.as_chunks_mut::<4>().0.iter_mut().zip(&columns) {
            for (c, value) in pixel.iter_mut().enumerate() {
                let mix = |row: &[u8]| u32::from(row[x0 * 4 + c]) * (256 - across) + u32::from(row[x1 * 4 + c]) * across;
                *value = ((mix(upper) * (256 - down) + mix(lower) * down + (1 << 15)) >> 16) as u8;
            }
        }
    }
}

/// What to ask the camera for. It may deliver another size if this one is
/// not supported; check each frame's size.
#[derive(Clone, Debug)]
pub struct Config {
    /// Frame size. Zero for either keeps the camera's own size.
    pub width: u32,
    pub height: u32,
    /// The camera's id or name, from [`devices`]. `None` picks the system's
    /// default camera, skipping virtual ones (which may be showing our own
    /// output back to us).
    pub device: Option<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self { width: 1280, height: 720, device: None }
    }
}

/// A camera the system knows about.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    pub id: String,
    pub name: String,
    /// Made by software (such as OBS's virtual camera), not a real camera.
    pub is_virtual: bool,
}

/// The cameras the system knows about.
pub fn devices() -> Vec<Device> {
    #[cfg(target_os = "macos")]
    {
        macos::devices()
    }
    #[cfg(windows)]
    {
        windows::devices()
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        Vec::new()
    }
}

/// A running camera. Capture stops when it is dropped.
pub struct Camera {
    #[cfg(target_os = "macos")]
    _inner: macos::Capture,
    #[cfg(windows)]
    _inner: windows::Capture,
    name: String,
}

impl Camera {
    /// Opens the default camera and calls `on_frame` on the capture thread for
    /// every frame. Late frames are dropped, so a slow `on_frame` lowers the
    /// frame rate instead of adding delay.
    pub fn open(config: Config, on_frame: impl Fn(Arc<Frame>) + Send + Sync + 'static) -> Result<Camera> {
        #[cfg(target_os = "macos")]
        {
            let (inner, name) = macos::Capture::open(config, Box::new(on_frame))?;
            Ok(Camera { _inner: inner, name })
        }
        #[cfg(windows)]
        {
            let (inner, name) = windows::Capture::open(config, Box::new(on_frame))?;
            Ok(Camera { _inner: inner, name })
        }
        #[cfg(not(any(target_os = "macos", windows)))]
        {
            let _ = (config, on_frame);
            Err(Error::Unsupported)
        }
    }

    /// The camera's name as the system shows it.
    pub fn name(&self) -> &str {
        &self.name
    }
}

/// Now, in seconds on the clock that stamps frames (`Frame::time`), so
/// `now() - frame.time` is how old a frame is.
pub fn now() -> f64 {
    #[cfg(target_os = "macos")]
    {
        #[repr(C)]
        struct Timebase {
            numer: u32,
            denom: u32,
        }
        unsafe extern "C" {
            fn mach_absolute_time() -> u64;
            fn mach_timebase_info(info: *mut Timebase) -> i32;
        }
        let mut tb = Timebase { numer: 0, denom: 0 };
        // SAFETY: plain libSystem calls; the timebase struct matches C's layout.
        let ticks = unsafe {
            mach_timebase_info(&mut tb);
            mach_absolute_time()
        };
        ticks as f64 * tb.numer as f64 / tb.denom.max(1) as f64 / 1e9
    }
    #[cfg(not(target_os = "macos"))]
    {
        use std::sync::OnceLock;
        static START: OnceLock<std::time::Instant> = OnceLock::new();
        START.get_or_init(std::time::Instant::now).elapsed().as_secs_f64()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture whose pixels say where they are: blue for across, green for
    /// down.
    fn ramp(w: usize, h: usize) -> Vec<u8> {
        (0..h).flat_map(|y| (0..w).flat_map(move |x| [x as u8, y as u8, 7, 255])).collect()
    }

    #[test]
    fn filling_keeps_the_middle_and_the_shape() {
        // 4:3 into 16:9: the top and bottom are cut, the sides are kept.
        let source = ramp(160, 120);
        let mut out = vec![0; 160 * 90 * 4];
        fill(&source, (160, 120), &mut out, (160, 90));
        assert_eq!(&out[..4], &[0, 15, 7, 255]);
        assert_eq!(&out[out.len() - 4..], &[159, 104, 7, 255]);
        // Twice the size: the same picture, filled out.
        let mut big = vec![0; 320 * 240 * 4];
        fill(&source, (160, 120), &mut big, (320, 240));
        assert_eq!(&big[..4], &[0, 0, 7, 255]);
        assert_eq!(&big[big.len() - 4..], &[159, 119, 7, 255]);
    }
}
