//! Sends a test pattern to the virtual camera at 30 fps. Read it back with the
//! `readback` example from another process.
//!
//! cargo run --release -p kawarimi-virtualcam --example pattern -- [SECONDS] [WIDTHxHEIGHT]

mod common;

use std::time::{Duration, Instant};

use kawarimi_virtualcam::VirtualCamera;

fn main() {
    let mut args = std::env::args().skip(1);
    let seconds: f64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(10.0);
    let (w, h) = args
        .next()
        .and_then(|s| s.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?))))
        .unwrap_or((1280usize, 720usize));

    let mut cam = match VirtualCamera::open(w as u32, h as u32) {
        Ok(cam) => cam,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };
    println!("sending {w}x{h} to \"{}\" for {seconds} s", cam.name());

    let mut buf = vec![0u8; w * h * 4];
    let start = Instant::now();
    let period = Duration::from_secs_f64(1.0 / 30.0);
    let mut send_ms = Vec::new();
    let mut seq = 0u32;
    while start.elapsed().as_secs_f64() < seconds {
        let due = start + period * seq;
        if let Some(wait) = due.checked_duration_since(Instant::now()) {
            std::thread::sleep(wait);
        }
        common::draw(&mut buf, w, h, [seq, common::now_us()]);
        let t = Instant::now();
        if let Err(e) = cam.send(&buf, w * 4) {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        send_ms.push(t.elapsed().as_secs_f64() * 1e3);
        seq += 1;
    }
    send_ms.sort_by(f64::total_cmp);
    let pick = |q: f64| send_ms[((send_ms.len() - 1) as f64 * q) as usize];
    let c = cam.counts();
    println!(
        "sent {} frames, dropped {} (camera not ready); send took {:.2}/{:.2}/{:.2} ms (median/p95/max)",
        c.sent,
        c.dropped,
        pick(0.5),
        pick(0.95),
        pick(1.0)
    );
}
