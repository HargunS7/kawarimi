//! Opens the virtual camera the way a video-call app would and checks the test
//! pattern the `pattern` example sends: colour order, flips, size, lost
//! frames and delay. For any video, it also reports the frame rate and the
//! gaps between frames, second by second.
//!
//! cargo run --release -p kawarimi-virtualcam --example readback -- [SECONDS] [DEVICE NAME] [WxH]
//!
//! WxH asks the camera for that size, as an app picking a format would; by
//! default the camera's own size is used.

mod common;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use kawarimi_camera::{Camera, Config, devices};

struct Seen {
    size: (u32, u32),
    corners: [&'static str; 4],
    seq: u32,
    /// Microseconds from send to arrival here, and from send to the frame's
    /// own timestamp.
    arrival_us: u32,
    stamp_us: i64,
}

fn main() {
    let mut args = std::env::args().skip(1);
    let seconds: f64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(8.0);
    let device = args.next().unwrap_or_else(|| "OBS Virtual Camera".into());
    let (width, height) = args
        .next()
        .and_then(|s| s.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?))))
        .unwrap_or((0, 0));

    for d in devices() {
        println!("camera: {:?} ({}){}", d.name, d.id, if d.is_virtual { " [virtual]" } else { "" });
    }

    let seen = Arc::new(Mutex::new((Vec::<Seen>::new(), 0usize)));
    let sink = seen.clone();
    // Every frame's arrival time and size.
    let arrivals = Arc::new(Mutex::new(Vec::<(Instant, (u32, u32))>::new()));
    let arrivals_sink = arrivals.clone();
    let started = Instant::now();
    let config = Config { width, height, device: Some(device) };
    let cam = Camera::open(config, move |frame| {
        arrivals_sink.lock().unwrap().push((Instant::now(), (frame.width, frame.height)));
        let now = common::now_us();
        let (w, h) = (frame.width as usize, frame.height as usize);
        let d = common::decode(&frame.data, w, h, w * 4);
        let mut s = sink.lock().unwrap();
        if !d.is_pattern() {
            s.1 += 1;
            return;
        }
        let sent = d.words[1];
        let stamp_us = (frame.time * 1e6) as u64 as u32;
        s.0.push(Seen {
            size: (frame.width, frame.height),
            corners: d.corners,
            seq: d.words[0],
            arrival_us: now.wrapping_sub(sent),
            stamp_us: stamp_us.wrapping_sub(sent) as i32 as i64,
        });
    });
    let cam = match cam {
        Ok(cam) => cam,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };
    println!("reading \"{}\" for {seconds} s", cam.name());
    std::thread::sleep(Duration::from_secs_f64(seconds));
    drop(cam);

    report_rate(started, &arrivals.lock().unwrap());
    let (seen, other) = &*seen.lock().unwrap();
    println!("frames without the pattern: {other}");
    let Some(first) = seen.first() else {
        println!("no pattern frames received");
        return;
    };
    println!("pattern frames: {}, size {}x{}", seen.len(), first.size.0, first.size.1);
    let sizes: std::collections::BTreeSet<_> = seen.iter().map(|s| s.size).collect();
    if sizes.len() > 1 {
        println!("sizes changed: {sizes:?}");
    }
    let layouts: std::collections::BTreeSet<_> = seen.iter().map(|s| s.corners).collect();
    for l in &layouts {
        let verdict = match l {
            ["red", "green", "blue", "white"] => "correct",
            ["blue", "green", "red", "white"] => "red and blue swapped",
            ["blue", "white", "red", "green"] => "upside down",
            ["green", "red", "white", "blue"] => "mirrored",
            _ => "other",
        };
        println!("corners TL/TR/BL/BR: {l:?} -> {verdict}");
    }

    let (lo, hi) = (seen.iter().map(|s| s.seq).min().unwrap(), seen.iter().map(|s| s.seq).max().unwrap());
    let unique: std::collections::BTreeSet<_> = seen.iter().map(|s| s.seq).collect();
    let span = (hi - lo + 1) as usize;
    let repeats = seen.len() - unique.len();
    let backwards = seen.windows(2).filter(|p| p[1].seq < p[0].seq).count();
    println!(
        "frame numbers {lo}..={hi}: {} of {span} arrived, {} missing, {repeats} repeated, {backwards} out of order",
        unique.len(),
        span - unique.len()
    );

    // Delay counts the first arrival of each frame only.
    let mut first_arrival = std::collections::BTreeMap::new();
    for s in seen {
        first_arrival.entry(s.seq).or_insert((s.arrival_us, s.stamp_us));
    }
    let mut arrival: Vec<f64> = first_arrival.values().map(|v| v.0 as f64 / 1e3).collect();
    let mut stamp: Vec<f64> = first_arrival.values().map(|v| v.1 as f64 / 1e3).collect();
    for (label, v) in [("send to arrival", &mut arrival), ("send to frame timestamp", &mut stamp)] {
        v.sort_by(f64::total_cmp);
        let q = |q: f64| v[((v.len() - 1) as f64 * q) as usize];
        println!("{label}: {:.1}/{:.1}/{:.1}/{:.1} ms (min/median/p95/max)", q(0.0), q(0.5), q(0.95), q(1.0));
    }
}

/// Prints frames per second for each second of the run, then the gaps
/// between frames over the whole run.
fn report_rate(started: Instant, arrivals: &[(Instant, (u32, u32))]) {
    let Some(&(_, size)) = arrivals.first() else {
        println!("no frames received");
        return;
    };
    println!("frames received: {}, first size {}x{}", arrivals.len(), size.0, size.1);
    let sizes: std::collections::BTreeSet<_> = arrivals.iter().map(|a| a.1).collect();
    if sizes.len() > 1 {
        println!("sizes seen: {sizes:?}");
    }
    let mut per_second = std::collections::BTreeMap::<u64, u32>::new();
    for (t, _) in arrivals {
        *per_second.entry((*t - started).as_secs()).or_default() += 1;
    }
    let line: Vec<String> = per_second.iter().map(|(s, n)| format!("{s}s:{n}")).collect();
    println!("frames per second: {}", line.join(" "));
    let mut gaps: Vec<f64> = arrivals.windows(2).map(|p| (p[1].0 - p[0].0).as_secs_f64() * 1e3).collect();
    if gaps.is_empty() {
        return;
    }
    gaps.sort_by(f64::total_cmp);
    let q = |q: f64| gaps[((gaps.len() - 1) as f64 * q) as usize];
    let long = gaps.iter().filter(|&&g| g > 50.0).count();
    println!("gaps between frames: {:.1}/{:.1}/{:.1} ms (median/p95/max), {long} over 50 ms", q(0.5), q(0.95), q(1.0));
}
