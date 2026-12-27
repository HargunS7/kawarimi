//! Opens the default camera for a few seconds and reports frame size, rate
//! and timing. On macOS, run it from Terminal: apps started by other tools
//! may not be allowed to ask for camera access.
//!
//!     cargo run --release -p kawarimi-camera --example capture -- [seconds]

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// When a frame arrived, its capture time, width, height and sequence number.
type Arrival = (Instant, f64, u32, u32, u64);

fn main() {
    let seconds: f64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(5.0);
    println!("permission before: {:?}", kawarimi_camera::permission());
    let arrivals: Arc<Mutex<Vec<Arrival>>> = Arc::default();
    let sink = arrivals.clone();
    let opened = Instant::now();
    let camera = match kawarimi_camera::Camera::open(Default::default(), move |frame| {
        let age = kawarimi_camera::now() - frame.time;
        if frame.seq % 30 == 0 {
            println!("frame {} is {:.1} ms old on arrival", frame.seq, age * 1000.0);
        }
        sink.lock().unwrap().push((Instant::now(), frame.time, frame.width, frame.height, frame.seq));
    }) {
        Ok(c) => c,
        Err(e) => {
            println!("error: {e}");
            std::process::exit(1);
        }
    };
    println!("opened {:?} in {} ms", camera.name(), opened.elapsed().as_millis());
    std::thread::sleep(Duration::from_secs_f64(seconds));
    drop(camera);

    let frames = arrivals.lock().unwrap();
    let Some(first) = frames.first() else {
        println!("no frames");
        return;
    };
    println!("first frame after {} ms, size {}x{}", (first.0 - opened).as_millis(), first.2, first.3);
    let span = frames.last().unwrap().1 - first.1;
    println!("{} frames over {span:.2} s of camera time: {:.1} fps", frames.len(), (frames.len() - 1) as f64 / span);
    let mut gaps: Vec<f64> = frames.windows(2).map(|w| (w[1].1 - w[0].1) * 1000.0).collect();
    gaps.sort_by(f64::total_cmp);
    if !gaps.is_empty() {
        let at = |q: f64| gaps[((gaps.len() - 1) as f64 * q) as usize];
        println!("frame gap ms: min {:.1} median {:.1} p95 {:.1} max {:.1}", gaps[0], at(0.5), at(0.95), gaps[gaps.len() - 1]);
    }
    let skipped = frames.last().unwrap().4 + 1 - frames.len() as u64;
    println!("sequence gaps: {skipped}");
}
