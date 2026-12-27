//! Frame timing, summarised every few seconds and over the whole run.

use std::time::{Duration, Instant};

const REPORT_EVERY: Duration = Duration::from_secs(5);
/// The first seconds include model loading and camera warm-up.
const WARM_UP: Duration = Duration::from_secs(3);

#[derive(Default)]
struct Samples {
    /// Time between drawn frames, ms.
    interval: Vec<f32>,
    /// Frame age when the camera handed it to us, ms.
    arrival: Vec<f32>,
    /// Capture to GPU submit, ms.
    latency: Vec<f32>,
    /// Vision time for frames drawn with their own results, ms.
    vision: Vec<f32>,
    frames: u32,
    fresh: u32,
}

impl Samples {
    fn summary(&self, seconds: f64, skipped_by_vision: u64, dropped: u64) -> String {
        format!(
            "{:5.1} fps | gap ms {} | age at arrival ms {} | capture→submit ms {} | vision ms {} | own results {:3.0}% | vision skipped {} | dropped {}",
            self.frames as f64 / seconds.max(1e-6),
            spread(&self.interval),
            spread(&self.arrival),
            spread(&self.latency),
            spread(&self.vision),
            100.0 * self.fresh as f32 / self.frames.max(1) as f32,
            skipped_by_vision,
            dropped,
        )
    }

    fn add(&mut self, interval: Option<f32>, arrival: f32, latency: f32, vision: Option<f32>, fresh: bool) {
        self.interval.extend(interval);
        self.arrival.push(arrival);
        self.latency.push(latency);
        self.vision.extend(vision);
        self.frames += 1;
        self.fresh += u32::from(fresh);
    }
}

/// Median, 95th percentile and maximum.
pub fn spread(values: &[f32]) -> String {
    if values.is_empty() {
        return "-".into();
    }
    let mut v = values.to_vec();
    v.sort_by(f32::total_cmp);
    let at = |q: f32| v[((v.len() - 1) as f32 * q).round() as usize];
    format!("{:.1}/{:.1}/{:.1}", at(0.5), at(0.95), at(1.0))
}

pub struct Stats {
    started: Instant,
    window_start: Instant,
    last_frame: Option<Instant>,
    window: Samples,
    run: Samples,
    run_start: Option<Instant>,
    counters_at_window: (u64, u64),
    counters_at_run: Option<(u64, u64)>,
}

impl Stats {
    pub fn new() -> Self {
        let now = Instant::now();
        Self {
            started: now,
            window_start: now,
            last_frame: None,
            window: Samples::default(),
            run: Samples::default(),
            run_start: None,
            counters_at_window: (0, 0),
            counters_at_run: None,
        }
    }

    /// Records one drawn frame. `counters` are the running counts of frames
    /// vision skipped and of frames the output thread never drew.
    pub fn frame(&mut self, now: Instant, arrival_ms: f32, latency_ms: f32, vision_ms: Option<f32>, fresh: bool, counters: (u64, u64)) {
        let interval = self.last_frame.map(|t| (now - t).as_secs_f32() * 1000.0);
        self.last_frame = Some(now);
        self.window.add(interval, arrival_ms, latency_ms, vision_ms, fresh);
        if now - self.started >= WARM_UP {
            if self.run_start.is_none() {
                self.run_start = Some(now);
                self.counters_at_run = Some(counters);
            }
            self.run.add(interval, arrival_ms, latency_ms, vision_ms, fresh);
        }
    }

    /// Every few seconds, a summary of the frames since the last one.
    pub fn report(&mut self, (skipped_by_vision, dropped): (u64, u64)) -> Option<String> {
        let now = Instant::now();
        let seconds = (now - self.window_start).as_secs_f64();
        if seconds < REPORT_EVERY.as_secs_f64() {
            return None;
        }
        let (s0, d0) = self.counters_at_window;
        let line = self.window.summary(seconds, skipped_by_vision - s0, dropped - d0);
        self.window = Samples::default();
        self.window_start = now;
        self.counters_at_window = (skipped_by_vision, dropped);
        Some(line)
    }

    /// A summary of the whole run after warm-up.
    pub fn total(&self, (skipped_by_vision, dropped): (u64, u64)) -> String {
        let Some(start) = self.run_start else { return "run too short for a summary".into() };
        let (s0, d0) = self.counters_at_run.unwrap_or((skipped_by_vision, dropped));
        let seconds = (self.last_frame.unwrap_or(start) - start).as_secs_f64();
        format!("whole run ({seconds:.0} s): {}", self.run.summary(seconds, skipped_by_vision - s0, dropped - d0))
    }
}
