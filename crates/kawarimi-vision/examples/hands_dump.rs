//! Prints the hands found in each image as one line of JSON, to measure hand
//! reading on labelled photos (`tools/train_hands.py`).
//!
//! `cargo run --release -p kawarimi-vision --example hands_dump -- IMAGE...`

use std::path::Path;

use kawarimi_vision::model::ModelOptions;
use kawarimi_vision::hands::{palm_roi, search_part};
use kawarimi_vision::rect::hand_roi_from_landmarks;
use kawarimi_vision::{HandOptions, HandTracker, Handedness, ImageView, Landmark, ModelPaths, PalmDetector, PixelFormat};
use serde_json::json;

fn points(p: &[Landmark; 21]) -> Vec<[f32; 3]> {
    p.iter().map(|l| [l.x, l.y, l.z]).collect()
}

fn main() {
    let paths = ModelPaths::in_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    let mut palms = PalmDetector::new(&paths, &ModelOptions::default()).expect("models");
    palms.min_score = HandOptions::default().min_detection;
    palms.max_palms = 4;
    let mut tracker = HandTracker::without_palms(&paths, &ModelOptions::default(), HandOptions { max_hands: 4, ..Default::default() }).expect("models");
    for file in std::env::args().skip(1) {
        let img = match image::open(&file) {
            Ok(i) => i.to_rgb8(),
            Err(e) => {
                eprintln!("{file}: {e}");
                continue;
            }
        };
        let view = ImageView::packed(img.as_raw(), img.width(), img.height(), PixelFormat::Rgb8).expect("view");
        // The searches the app takes turns at, all on the one picture.
        let mut found = Vec::new();
        for turn in [0, 1, 3, 5] {
            found.extend(match search_part(turn, (img.width(), img.height()), None) {
                Some(part) => palms.detect_in(&view, part),
                None => palms.detect(&view),
            }
            .expect("detection"));
        }
        let mut kept: Vec<kawarimi_vision::Hand> = Vec::new();
        for palm in &found {
            let mut hand = tracker.landmarks_in(&view, &palm_roi(palm)).expect("landmarks");
            // As in video, where each frame's crop comes from the hand's own
            // points in the one before.
            if hand.presence >= 0.5 {
                let again = tracker.landmarks_in(&view, &hand_roi_from_landmarks(&hand.landmarks)).expect("landmarks");
                if again.presence >= 0.5 {
                    hand = again;
                }
            }
            let near = |a: &kawarimi_vision::Hand| (a.palm().0 - hand.palm().0).hypot(a.palm().1 - hand.palm().1) < 0.2 * a.size();
            if hand.presence >= 0.5 && !kept.iter().any(near) {
                kept.push(hand);
            }
        }
        let hands: Vec<_> = kept
            .iter()
            .map(|h| {
                json!({
                    "right": h.handedness == Handedness::Right,
                    "score": h.handedness_score,
                    "presence": h.presence,
                    "size": h.roi.width,
                    "landmarks": points(&h.landmarks),
                    "world": points(&h.world),
                })
            })
            .collect();
        println!("{}", json!({ "file": file, "width": img.width(), "height": img.height(), "hands": hands }));
    }
}
