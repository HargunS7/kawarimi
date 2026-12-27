//! Feeds the program picture to the virtual camera, so video-call apps can
//! use it as their camera.

use std::time::{Duration, Instant};

use kawarimi_virtualcam::{Counts, VirtualCamera};

use crate::stats::spread;

/// How often to look for the virtual camera again while it is missing.
const RETRY_EVERY: Duration = Duration::from_secs(3);

pub struct VirtualOut {
    size: (u32, u32),
    camera: Option<VirtualCamera>,
    next_try: Instant,
    /// What to tell the user about the virtual camera.
    status: String,
    status_changed: bool,
    /// Counts from cameras that were closed, so totals survive reopening.
    closed: Counts,
    /// Time to read each frame back from the GPU and send it, ms.
    send_ms: Vec<f32>,
    counts_at_report: Counts,
}

impl VirtualOut {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            size: (width, height),
            camera: None,
            next_try: Instant::now(),
            status: "Virtual camera: starting…".into(),
            status_changed: true,
            closed: Counts::default(),
            send_ms: Vec::new(),
            counts_at_report: Counts::default(),
        }
    }

    /// Whether the next frame should be captured for sending. Tries to open
    /// the virtual camera when it is time to.
    pub fn wants_frame(&mut self) -> bool {
        if self.camera.is_none() && Instant::now() >= self.next_try {
            match VirtualCamera::open(self.size.0, self.size.1) {
                Ok(camera) => {
                    println!("virtual camera: sending to {:?}", camera.name());
                    self.set_status(format!("Virtual camera: on, as \"{}\"", camera.name()));
                    self.camera = Some(camera);
                }
                Err(e) => {
                    let message = format!("Virtual camera: off — {e}");
                    if message != self.status {
                        eprintln!("virtual camera: {e}");
                    }
                    self.set_status(message);
                    self.next_try = Instant::now() + RETRY_EVERY;
                }
            }
        }
        self.camera.is_some()
    }

    /// Sends one captured frame of BGRA pixels, rows `stride` bytes apart.
    pub fn send(&mut self, bgra: &[u8], stride: usize) {
        let Some(camera) = &mut self.camera else { return };
        if let Err(e) = camera.send(bgra, stride) {
            eprintln!("virtual camera: {e}");
            self.set_status(format!("Virtual camera: off — {e}"));
            self.close();
            self.next_try = Instant::now() + RETRY_EVERY;
        }
    }

    /// Records how long capturing and sending a frame took.
    pub fn sent_in(&mut self, ms: f32) {
        self.send_ms.push(ms);
    }

    /// Notes that a captured frame never came back from the GPU.
    pub fn lost_frame(&mut self) {
        self.closed.dropped += 1;
    }

    fn close(&mut self) {
        if let Some(camera) = self.camera.take() {
            let c = camera.counts();
            self.closed.sent += c.sent;
            self.closed.dropped += c.dropped;
        }
    }

    fn set_status(&mut self, status: String) {
        if status != self.status {
            self.status = status;
            self.status_changed = true;
        }
    }

    /// The status line, if it changed since the last call.
    pub fn take_status(&mut self) -> Option<String> {
        std::mem::take(&mut self.status_changed).then(|| self.status.clone())
    }

    pub fn counts(&self) -> Counts {
        let c = self.camera.as_ref().map(VirtualCamera::counts).unwrap_or_default();
        Counts { sent: self.closed.sent + c.sent, dropped: self.closed.dropped + c.dropped }
    }

    /// A summary of the frames sent since the last report, for the stats line.
    pub fn report(&mut self) -> String {
        let now = self.counts();
        let before = std::mem::replace(&mut self.counts_at_report, now);
        let line = format!(
            " | vcam sent {} dropped {} readback+send ms {}",
            now.sent - before.sent,
            now.dropped - before.dropped,
            spread(&self.send_ms)
        );
        self.send_ms.clear();
        line
    }
}

impl Drop for VirtualOut {
    fn drop(&mut self) {
        self.close();
    }
}
