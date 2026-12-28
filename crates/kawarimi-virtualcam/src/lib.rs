//! Sends frames to a virtual camera that video-call apps (Zoom, Meet, Discord,
//! FaceTime) can pick as their camera.
//!
//! On macOS an app signed with an Apple developer certificate has Kawarimi's
//! own camera inside. One without it feeds the OBS Studio virtual camera, which
//! must be installed and turned on once from OBS. On Windows the installer adds
//! Kawarimi's own.

use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(target_os = "macos")]
mod macos;
#[cfg(windows)]
mod windows;

/// What video-call apps list Kawarimi's own camera as.
pub const CAMERA_NAME: &str = "Kawarimi Camera";

/// The camera extension's identifier on macOS.
pub const EXTENSION_ID: &str = "io.github.hargunS7.kawarimi.camera";

/// Whether macOS has installed the camera inside this app since it started.
static INSTALLED: AtomicBool = AtomicBool::new(false);

/// Notes that macOS has installed the camera inside this app.
pub fn camera_installed() {
    INSTALLED.store(true, Ordering::Relaxed);
}

/// Whether this program is a macOS app with Kawarimi's own camera inside.
pub fn carries_camera() -> bool {
    cfg!(target_os = "macos")
        && std::env::current_exe().ok().and_then(|exe| Some(exe.parent()?.parent()?.join(format!("Library/SystemExtensions/{EXTENSION_ID}.systemextension")))).is_some_and(|p| p.is_dir())
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[cfg_attr(not(windows), error("no virtual camera found: install OBS Studio, then click Start Virtual Camera in OBS once to turn it on"))]
    #[cfg_attr(windows, error("the Kawarimi Camera is not installed: run the Kawarimi installer again"))]
    NotInstalled,
    #[error("the Kawarimi Camera is not allowed yet, in System Settings")]
    NotAllowed,
    /// macOS never shows a camera to programs that were already running when it
    /// was installed or replaced.
    #[error("the Kawarimi Camera was just installed: close Kawarimi and open it again to use it")]
    Reopen,
    #[error("another program, or another copy of Kawarimi, is already sending to the camera")]
    InUse,
    #[error("the virtual camera would not start (status {0})")]
    Start(i32),
    #[error("OBS's virtual camera would not start (status {0}); if OBS is sending to it, press Stop Virtual Camera there")]
    ObsStart(i32),
    /// Kawarimi's camera takes pictures only from the app it came with, so
    /// that no other program can put its own into the user's calls.
    #[error("the Kawarimi Camera takes pictures only from the installed Kawarimi app: use that one, or install OBS Studio and click Start Virtual Camera in it once, for this copy to use OBS's")]
    OtherCopy,
    #[error("{call} failed with status {status}")]
    Os { call: &'static str, status: i32 },
    #[error("frame has {got} bytes, needs at least {want}")]
    BadFrame { got: usize, want: usize },
    #[error("virtual cameras are not supported on this system yet")]
    Unsupported,
}

pub type Result<T> = std::result::Result<T, Error>;

/// Frames handed over, and frames dropped because the camera had not taken the
/// previous one yet.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub sent: u64,
    pub dropped: u64,
}

/// A running virtual camera. It stops showing our frames when dropped.
pub struct VirtualCamera {
    #[cfg(target_os = "macos")]
    inner: macos::Sink,
    #[cfg(windows)]
    inner: windows::Sink,
    width: u32,
    height: u32,
    name: String,
    counts: Counts,
}

impl VirtualCamera {
    /// Connects to the virtual camera. Frames sent must be `width` by `height`.
    pub fn open(width: u32, height: u32) -> Result<Self> {
        #[cfg(target_os = "macos")]
        {
            let (inner, name) = macos::Sink::open(width, height)?;
            Ok(Self { inner, width, height, name, counts: Counts::default() })
        }
        #[cfg(windows)]
        {
            let (inner, name) = windows::Sink::open(width, height)?;
            Ok(Self { inner, width, height, name, counts: Counts::default() })
        }
        #[cfg(not(any(target_os = "macos", windows)))]
        {
            let _ = (width, height);
            Err(Error::Unsupported)
        }
    }

    /// The camera's name, as video-call apps list it.
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Sends one frame of BGRA pixels, top row first, `stride` bytes apart.
    /// Returns false when the camera had not taken the last frame yet, so this
    /// one was dropped rather than queued (queuing would add delay).
    pub fn send(&mut self, bgra: &[u8], stride: usize) -> Result<bool> {
        let row = self.width as usize * 4;
        let want = stride.max(row) * (self.height as usize - 1) + row;
        if stride < row || bgra.len() < want {
            return Err(Error::BadFrame { got: bgra.len(), want });
        }
        #[cfg(any(target_os = "macos", windows))]
        let sent = self.inner.send(bgra, stride)?;
        #[cfg(not(any(target_os = "macos", windows)))]
        let sent = false;
        if sent {
            self.counts.sent += 1;
        } else {
            self.counts.dropped += 1;
        }
        Ok(sent)
    }

    pub fn counts(&self) -> Counts {
        self.counts
    }
}
