//! Webcam capture. Frames arrive on a capture thread as tightly packed BGRA.
//!
//! Only macOS (AVFoundation) is implemented so far; Windows (Media
//! Foundation) comes next.

use std::sync::{Arc, Mutex, Weak};

#[cfg(target_os = "macos")]
mod macos;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("camera access was denied; allow it in System Settings > Privacy & Security > Camera")]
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
    #[cfg(not(target_os = "macos"))]
    {
        Vec::new()
    }
}

/// A running camera. Capture stops when it is dropped.
pub struct Camera {
    #[cfg(target_os = "macos")]
    _inner: macos::Capture,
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
        #[cfg(not(target_os = "macos"))]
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
