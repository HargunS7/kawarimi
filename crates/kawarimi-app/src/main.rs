//! Kawarimi: anime-style camera effects for video calls.
//!
//!     kawarimi [--quit-after SECONDS]
//!
//! For testing: `--still FILE` (a 24-bit BMP file 1280x720, used in place
//! of the camera), `--minimize-at SECONDS`, `--trigger-at SECONDS[,SECONDS…]`
//! (start or reverse an effect then), `--teach-at SECONDS` (start teaching
//! it the hands then) and `--dump DIR` (write program
//! frames there while an effect runs). `--offline DIR` renders an effect on
//! a made-up scene into DIR, with no camera or window; add `--room FILE` to
//! put the made-up person in front of a photo of an empty room, a 24-bit
//! BMP file 1280x720, and `--scenes NAME[,NAME…]` to render only those
//! scenes. `--effect WORD` picks the effect for both, one of
//! crows, smoke, sweep, petals, burn, lightning and rift; Instant Transmission (sweep)
//! if not given. The scene `ui` draws the window itself. `--record FILE` keeps what every
//! frame was drawn from, with the camera (about 80 MB a second) or with one
//! offline scene, and `--replay FILE DIR [EFFECT]` draws it again: see record.rs.
//! `--replay-hands FILE DIR [FROM TO]` tracks the hands in a recording again and says how
//! well powers keep up with them: see hands_replay.rs.

// No console window behind the app on Windows.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod compositor;
mod backdrop;
mod photo;
mod effects;
mod fill;
mod guide;
mod hands_replay;
mod install;
mod light;
mod offline;
mod pipeline;
mod record;
mod replay;
mod platform;
mod poses;
mod powers;
mod signs;
mod sound;
mod stats;
mod teach;
mod tone;
mod ui;
mod virtual_out;

use std::path::PathBuf;

use effects::Kind;

/// Output frame size.
pub const WIDTH: u32 = 1280;
pub const HEIGHT: u32 = 720;

fn main() -> eframe::Result {
    let mut quit_after = None;
    let mut minimize_at = None;
    let mut trigger_at = Vec::new();
    let mut photo_at = None;
    let mut teach_at = None;
    let mut dump = None;
    let mut record = None;
    let mut still = None;
    let mut offline = None;
    let mut room = None;
    let mut scenes = Vec::new();
    let mut effect = Kind::Sweep;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--quit-after" => quit_after = args.next().and_then(|s| s.parse::<f64>().ok()),
            // For testing that other apps still get video while the window is hidden.
            "--minimize-at" => minimize_at = args.next().and_then(|s| s.parse::<f64>().ok()),
            "--trigger-at" => trigger_at = args.next().map(|s| s.split(',').filter_map(|t| t.trim().parse::<f64>().ok()).collect()).unwrap_or_default(),
            "--photo-at" => photo_at = args.next().and_then(|s| s.parse::<f64>().ok()),
            "--teach-at" => teach_at = args.next().and_then(|s| s.parse::<f64>().ok()),
            "--dump" => dump = args.next().map(PathBuf::from),
            "--record" => record = args.next().map(PathBuf::from),
            "--still" => still = args.next().map(PathBuf::from),
            "--offline" => offline = Some(PathBuf::from(args.next().unwrap_or_else(|| "offline".into()))),
            "--scenes" => scenes = args.next().map(|s| s.split(',').map(|t| t.trim().to_owned()).collect()).unwrap_or_default(),
            "--room" => room = args.next().map(PathBuf::from),
            "--replay" => {
                let mut path = || args.next().map(PathBuf::from).unwrap_or_default();
                let (recording, out) = (path(), path());
                if let Err(e) = record::run(&recording, &out, &models_dir(), args.next().and_then(|w| Kind::from_word(&w))) {
                    eprintln!("replay: {e}");
                    std::process::exit(1);
                }
                return Ok(());
            }
            "--replay-hands" => {
                let mut path = || args.next().map(PathBuf::from).unwrap_or_default();
                let (recording, out) = (path(), path());
                let mut second = || args.next().and_then(|s| s.parse::<f64>().ok());
                let part = second().zip(second());
                if let Err(e) = hands_replay::run(&recording, &out, &models_dir(), part) {
                    eprintln!("replay: {e}");
                    std::process::exit(1);
                }
                return Ok(());
            }
            "--replay-light" => {
                let mut path = || args.next().map(PathBuf::from).unwrap_or_default();
                let (photo, frame, out) = (path(), path(), path());
                if let Err(e) = replay::run(&photo, &frame, &out, &models_dir()) {
                    eprintln!("replay: {e}");
                    std::process::exit(1);
                }
                return Ok(());
            }
            "--effect" => {
                let word = args.next().unwrap_or_default();
                match Kind::from_word(&word) {
                    Some(kind) => effect = kind,
                    None => {
                        let words: Vec<&str> = Kind::ALL.iter().map(|k| k.word()).collect();
                        eprintln!("unknown effect {word:?}: try {}", words.join(", "));
                        std::process::exit(2);
                    }
                }
            }
            "-h" | "--help" => {
                println!("usage: kawarimi [--quit-after SECONDS]");
                return Ok(());
            }
            other => eprintln!("ignoring unknown argument {other:?}"),
        }
    }
    if let Some(dir) = offline {
        if let Err(e) = offline::run(&dir, &models_dir(), room.as_deref(), effect, &scenes, record.as_deref()) {
            eprintln!("offline: {e}");
            std::process::exit(1);
        }
        return Ok(());
    }

    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: eframe::egui::ViewportBuilder::default().with_title("Kawarimi").with_inner_size([1280.0, 800.0]).with_icon(ui::icon()).with_min_inner_size(ui::SMALLEST),
        ..Default::default()
    };
    eframe::run_native("Kawarimi", options, Box::new(move |cc| Ok(Box::new(app::App::new(cc, models_dir(), app::Timers { quit_after, minimize_at, trigger_at, photo_at, teach_at, effect, dump, record, still })?))))
}

/// Where the model files are: `$KAWARIMI_MODELS`, then next to the program
/// (or in the macOS app bundle's Resources), then the source tree it was
/// built in.
fn models_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("KAWARIMI_MODELS") {
        return dir.into();
    }
    if let Some(exe_dir) = std::env::current_exe().ok().and_then(|exe| exe.parent().map(PathBuf::from)) {
        // The last is from target/release in the source tree.
        for dir in [exe_dir.join("../Resources/models"), exe_dir.join("models"), exe_dir.join("../../models")] {
            if dir.join("palm_detection.onnx").is_file() {
                return dir;
            }
        }
    }
    PathBuf::from("models")
}
