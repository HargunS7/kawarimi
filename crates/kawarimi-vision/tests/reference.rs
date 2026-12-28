//! Compares our pipelines with results Google's MediaPipe produced on the same
//! images (`tools/mediapipe_reference.py`, saved in tests/data).
//!
//! Set KAWARIMI_ACCEL=coreml to run the models through Core ML instead of the CPU.

use std::path::{Path, PathBuf};

use kawarimi_vision::model::ModelOptions;
use kawarimi_vision::{Accelerator, Detection, FaceDetector, Hand, HandOptions, HandTracker, Handedness, ImageView, Inpainter, MaskModel, ModelPaths, PalmDetector, PersonSegmenter, PixelFormat};
use serde_json::Value;

const IMAGES: [&str; 7] = ["fist", "left_hands", "pointing_up", "portrait", "right_hands", "thumb_up", "victory"];

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}

fn options() -> ModelOptions {
    let accelerator = match std::env::var("KAWARIMI_ACCEL").as_deref() {
        Ok("coreml") => Accelerator::CoreMl,
        Ok("auto") => Accelerator::Auto,
        _ => Accelerator::Cpu,
    };
    ModelOptions { accelerator, ..Default::default() }
}

fn paths() -> ModelPaths {
    ModelPaths::in_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"))
}

fn load(name: &str) -> (image::RgbImage, Value) {
    let img = image::open(data(&format!("{name}.jpg"))).unwrap().to_rgb8();
    let json: Value = serde_json::from_str(&std::fs::read_to_string(data(&format!("{name}.json"))).unwrap()).unwrap();
    assert_eq!(img.width() as u64, json["width"].as_u64().unwrap());
    (img, json)
}

fn pearson(a: impl Iterator<Item = f32>, b: impl Iterator<Item = f32>) -> f32 {
    let pairs: Vec<(f32, f32)> = a.zip(b).collect();
    let n = pairs.len() as f32;
    let (ma, mb) = (pairs.iter().map(|p| p.0).sum::<f32>() / n, pairs.iter().map(|p| p.1).sum::<f32>() / n);
    let cov: f32 = pairs.iter().map(|p| (p.0 - ma) * (p.1 - mb)).sum();
    let va: f32 = pairs.iter().map(|p| (p.0 - ma).powi(2)).sum();
    let vb: f32 = pairs.iter().map(|p| (p.1 - mb).powi(2)).sum();
    cov / (va * vb).sqrt()
}

fn f(v: &Value) -> f32 {
    v.as_f64().unwrap() as f32
}

/// Checks hands found in one test image against MediaPipe's. Returns the worst
/// mean landmark error as a fraction of the crop, and the hands MediaPipe did
/// not find.
fn compare_hands<'a>(name: &str, img: &image::RgbImage, json: &Value, hands: &'a [kawarimi_vision::Hand]) -> (f32, Vec<&'a kawarimi_vision::Hand>) {
    let mut worst = 0.0f32;
    let want = json["hands"].as_array().unwrap();
    let (w, h) = (img.width() as f32, img.height() as f32);
    println!("{name}: {} hands (MediaPipe {})", hands.len(), want.len());
    assert!(hands.len() >= want.len(), "{name}: missed a hand MediaPipe found");

    let mut matched = Vec::new();
    for (i, ref_hand) in want.iter().enumerate() {
        let ref_lm: Vec<(f32, f32)> =
            ref_hand["landmarks"].as_array().unwrap().iter().map(|p| (f(&p[0]) * w, f(&p[1]) * h)).collect();
        let ref_z: Vec<f32> = ref_hand["landmarks"].as_array().unwrap().iter().map(|p| f(&p[2]) * w).collect();
        // Pair by nearest wrist; order is not guaranteed to match.
        let wrist_distance = |k: usize| (hands[k].landmarks[0].x - ref_lm[0].0).hypot(hands[k].landmarks[0].y - ref_lm[0].1);
        let k = (0..hands.len()).min_by(|&a, &b| wrist_distance(a).total_cmp(&wrist_distance(b))).unwrap();
        matched.push(k);
        let ours = &hands[k];
        let size = ours.roi.width;
        let err: f32 = ours.landmarks.iter().zip(&ref_lm).map(|(a, b)| (a.x - b.0).hypot(a.y - b.1)).sum::<f32>() / 21.0;
        let rel = err / size;
        worst = worst.max(rel);
        let ref_label = ref_hand["handedness"].as_str().unwrap();
        let label = match ours.handedness {
            Handedness::Left => "Left",
            Handedness::Right => "Right",
        };
        println!(
            "  hand {i}: mean landmark error {err:.2} px ({:.2}% of crop), presence {:.3}, {label} {:.3} (MediaPipe {ref_label} {:.3})",
            rel * 100.0,
            ours.presence,
            ours.handedness_score,
            f(&ref_hand["handedness_score"]),
        );
        // z does not match MediaPipe's by a constant factor (ratios of 1 to 2.7
        // within one hand), so only check that the depth ordering agrees.
        let corr = pearson(ours.landmarks.iter().map(|l| l.z), ref_z.iter().copied());
        println!("  z correlation with MediaPipe {corr:.3}");
        assert!(corr > 0.8, "{name}: relative depth disagrees");
        assert_eq!(label, ref_label, "{name}: handedness");
        assert!(rel < 0.02, "{name}: landmarks off by {:.2}% of the crop", rel * 100.0);
    }
    let extra = hands.iter().enumerate().filter(|(k, _)| !matched.contains(k)).map(|(_, h)| h).collect();
    (worst, extra)
}

#[test]
fn hands_match_mediapipe() {
    let mut tracker = HandTracker::new(&paths(), &options(), HandOptions { smoothing: None, ..Default::default() }).unwrap();
    let mut worst = 0.0f32;
    for name in IMAGES {
        let (img, json) = load(name);
        let view = ImageView::packed(img.as_raw(), img.width(), img.height(), PixelFormat::Rgb8).unwrap();
        let hands = tracker.detect(&view).unwrap();
        let (err, extra) = compare_hands(name, &img, &json, &hands);
        worst = worst.max(err);
        // Hands right at the presence threshold can go either way. The portrait
        // has one (0.65): a half-hidden hand. Running on MediaPipe's own decoded
        // pixels does not change that, so the cause is not the JPEG decoder.
        // Extra finds must be borderline.
        for hand in extra {
            println!("  extra hand, presence {:.3}", hand.presence);
            assert!(hand.presence < 0.75, "{name}: confident hand MediaPipe did not find");
        }
    }
    println!("worst mean landmark error: {:.2}% of the crop", worst * 100.0);
}

/// The video path: palm detection, then landmarks from the previous frame's
/// hand. A still image should settle on the same hands with the same ids.
#[test]
fn tracking_holds_hands_on_a_still_image() {
    let mut tracker = HandTracker::new(&paths(), &options(), HandOptions { smoothing: None, ..Default::default() }).unwrap();
    let mut worst = 0.0f32;
    for name in IMAGES {
        let (img, json) = load(name);
        let view = ImageView::packed(img.as_raw(), img.width(), img.height(), PixelFormat::Rgb8).unwrap();
        tracker.reset();
        let first = tracker.track(&view, 0.0).unwrap();
        let mut last = first.clone();
        for frame in 1..10 {
            last = tracker.track(&view, frame as f64 / 30.0).unwrap();
        }
        println!("{name} after 10 frames, ids {:?} (first frame {:?})", ids(&last), ids(&first));
        let (err, extra) = compare_hands(name, &img, &json, &last);
        worst = worst.max(err);
        // Tracking re-centres the crop on the hand, so a borderline first find
        // can grow confident (the portrait's half-hidden hand goes 0.65 to 0.97).
        // It must still be a hand found on the first frame, not one drift made up.
        for hand in extra {
            println!("  extra hand {}, presence {:.3}", hand.id, hand.presence);
        }
        for hand in &last {
            assert!(ids(&first).contains(&hand.id), "{name}: hand {} was not there on the first frame", hand.id);
        }
    }
    println!("worst mean landmark error while tracking: {:.2}% of the crop", worst * 100.0);
}

/// `img` moved `dx` pixels right, with black filling the gap.
fn shifted(img: &image::RgbImage, dx: i64) -> image::RgbImage {
    let mut out = image::RgbImage::new(img.width(), img.height());
    for (x, y, p) in out.enumerate_pixels_mut() {
        let sx = x as i64 - dx;
        if (0..img.width() as i64).contains(&sx) {
            *p = *img.get_pixel(sx as u32, y);
        }
    }
    out
}

/// Mean landmark distance between two finds of the same hand, as a fraction
/// of the hand's crop.
fn hand_distance(a: &Hand, b: &Hand) -> f32 {
    let sum: f32 = a.landmarks.iter().zip(&b.landmarks).map(|(p, q)| ((p.x - q.x).powi(2) + (p.y - q.y).powi(2)).sqrt()).sum();
    sum / 21.0 / a.roi.width.max(1.0)
}

/// The app's path: palm detection runs on another thread, so its palms reach
/// the tracker `delay` frames after the frame they were found in, while the
/// hand moves. Tracking should still pick up the same hands as the
/// synchronous path, keep their ids and never count one hand twice.
#[test]
fn tracking_with_late_palms_matches_sync_tracking() {
    const FRAMES: usize = 15;
    // Pixels the image moves each frame: about 120 px/s at 30 fps.
    const STEP: i64 = 4;
    let no_smoothing = HandOptions { smoothing: None, ..Default::default() };
    let mut sync = HandTracker::new(&paths(), &options(), no_smoothing.clone()).unwrap();
    let mut tracker = HandTracker::without_palms(&paths(), &options(), no_smoothing).unwrap();
    let mut detector = PalmDetector::new(&paths(), &options()).unwrap();
    let mut worst = 0.0f32;
    for delay in [1usize, 2] {
        for name in IMAGES {
            let (img, _) = load(name);
            let frames: Vec<image::RgbImage> = (0..FRAMES).map(|f| shifted(&img, f as i64 * STEP)).collect();
            sync.reset();
            tracker.reset();
            let mut pending: Option<(usize, Vec<Detection>)> = None;
            let mut seen_ids = Vec::new();
            let mut latched_at = None;
            let mut expected = Vec::new();
            let mut got = Vec::new();
            for (f, frame) in frames.iter().enumerate() {
                let view = ImageView::packed(frame.as_raw(), frame.width(), frame.height(), PixelFormat::Rgb8).unwrap();
                let time = f as f64 / 30.0;
                expected = sync.track(&view, time).unwrap();

                // The same order of steps as the app's vision thread.
                let mut found = Vec::new();
                if let Some((ready_at, _)) = &pending
                    && *ready_at <= f
                {
                    found = pending.take().unwrap().1;
                }
                if pending.is_none() && tracker.take_palm_turn() {
                    pending = Some((f + delay, detector.detect(&view).unwrap()));
                }
                got = tracker.track_with(&view, time, &found).unwrap();

                for (i, a) in got.iter().enumerate() {
                    for b in &got[i + 1..] {
                        assert!(hand_distance(a, b) > 0.2, "{name}, delay {delay}, frame {f}: one hand counted twice");
                    }
                }
                if latched_at.is_none() && !got.is_empty() && got.len() == expected.len() {
                    latched_at = Some(f);
                    seen_ids = ids(&got);
                }
            }
            println!("{name}, palms {delay} frame(s) late: {} hand(s), sync {}, latched at frame {latched_at:?}", got.len(), expected.len());
            assert_eq!(got.len(), expected.len(), "{name}, delay {delay}: hand count differs from sync tracking");
            if expected.is_empty() {
                continue;
            }
            assert!(latched_at.unwrap() <= delay + 3, "{name}, delay {delay}: hands took until frame {latched_at:?} to appear");
            for hand in &got {
                assert!(seen_ids.contains(&hand.id), "{name}, delay {delay}: hand {} changed id after latching", hand.id);
                let nearest = expected.iter().map(|e| hand_distance(hand, e)).fold(f32::MAX, f32::min);
                worst = worst.max(nearest);
                assert!(nearest < 0.03, "{name}, delay {delay}: hand {} is {:.1}% of its crop from sync tracking", hand.id, nearest * 100.0);
            }
        }
    }
    println!("worst difference from sync tracking: {:.2}% of the crop", worst * 100.0);
}

fn ids(hands: &[Hand]) -> Vec<u32> {
    hands.iter().map(|h| h.id).collect()
}

#[test]
fn faces_match_mediapipe() {
    let mut detector = FaceDetector::new(&paths(), &options()).unwrap();
    for name in IMAGES {
        let (img, json) = load(name);
        let view = ImageView::packed(img.as_raw(), img.width(), img.height(), PixelFormat::Rgb8).unwrap();
        let faces = detector.detect(&view).unwrap();
        let want = json["faces"].as_array().unwrap();
        let scores: Vec<String> = faces.iter().map(|f| format!("{:.3}", f.score)).collect();
        let ref_scores: Vec<String> = want.iter().map(|f| format!("{:.3}", f["score"].as_f64().unwrap())).collect();
        println!("{name}: faces {scores:?} (MediaPipe {ref_scores:?})");
        assert_eq!(faces.len(), want.len(), "{name}: face count");
        for (ours, theirs) in faces.iter().zip(want) {
            let b = &theirs["box"];
            let (x, y, w, h) = (f(&b[0]), f(&b[1]), f(&b[2]), f(&b[3]));
            let iw = ((ours.xmin + ours.width).min(x + w) - ours.xmin.max(x)).max(0.0);
            let ih = ((ours.ymin + ours.height).min(y + h) - ours.ymin.max(y)).max(0.0);
            let iou = iw * ih / (ours.width * ours.height + w * h - iw * ih);
            println!("  box IoU {iou:.3}, score {:.3} vs {:.3}", ours.score, f(&theirs["score"]));
            assert!(iou > 0.85, "{name}: face box IoU {iou}");
            assert!((ours.score - f(&theirs["score"])).abs() < 0.05, "{name}: face score");
        }
    }
}

#[test]
fn person_mask_matches_mediapipe() {
    let mut segmenter = PersonSegmenter::with(&paths(), &options(), MaskModel::Light).unwrap();
    for name in IMAGES {
        let (img, _) = load(name);
        let view = ImageView::packed(img.as_raw(), img.width(), img.height(), PixelFormat::Rgb8).unwrap();
        let mask = segmenter.segment(&view).unwrap();
        let reference = image::open(data(&format!("{name}_mask.png"))).unwrap().to_luma8();
        assert_eq!(reference.dimensions(), img.dimensions());
        let (w, h) = reference.dimensions();
        let mut total = 0.0f64;
        let mut disagree = 0usize;
        for (x, y, p) in reference.enumerate_pixels() {
            let ours = mask.sample((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
            let theirs = p.0[0] as f32 / 255.0;
            total += (ours - theirs).abs() as f64;
            disagree += ((ours > 0.5) != (theirs > 0.5)) as usize;
        }
        let mean = total / (w * h) as f64;
        let pct = disagree as f64 * 100.0 / (w * h) as f64;
        println!("{name}: mean |diff| {mean:.4}, {pct:.2}% of pixels on the other side of 0.5");
        assert!(mean < 0.02, "{name}: mask mean diff {mean}");
        assert!(pct < 1.0, "{name}: {pct}% of pixels disagree");
    }
}

/// The matting models find the same people as MediaPipe's, if not the same
/// edges, and the hands on their own that MediaPipe's misses.
#[test]
fn matting_finds_the_same_people() {
    for model in [MaskModel::Fine, MaskModel::Small] {
        let mut segmenter = PersonSegmenter::with(&paths(), &options(), model).unwrap();
        for name in IMAGES {
            let (img, _) = load(name);
            let view = ImageView::packed(img.as_raw(), img.width(), img.height(), PixelFormat::Rgb8).unwrap();
            let mask = segmenter.segment(&view).unwrap();
            let reference = image::open(data(&format!("{name}_mask.png"))).unwrap().to_luma8();
            let (w, h) = reference.dimensions();
            let (mut both, mut either) = (0, 0);
            for (x, y, p) in reference.enumerate_pixels() {
                let ours = mask.sample((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32) > 0.5;
                let theirs = p.0[0] > 127;
                both += usize::from(ours && theirs);
                either += usize::from(ours || theirs);
            }
            let iou = both as f64 / either.max(1) as f64;
            let share = mask.data.iter().filter(|&&v| v > 0.5).count() as f64 / mask.data.len() as f64;
            println!("{name}, {model:?}: IoU {iou:.3} with MediaPipe, covering {:.0}% of the picture", share * 100.0);
            if name.ends_with("_hands") {
                assert!((0.35..0.47).contains(&share), "{name}, {model:?}: covers {share}");
            } else {
                // The small model loses part of the fist in this one.
                let least = if (name, model) == ("thumb_up", MaskModel::Small) { 0.75 } else { 0.93 };
                assert!(iou > least, "{name}, {model:?}: IoU {iou}");
            }
        }
    }
}

/// A hole in a plain wall comes back the wall's colour: nothing in the way
/// from bytes to model and back makes it darker or lighter.
#[test]
fn inpainting_keeps_a_plain_colour() {
    let mut inpainter = Inpainter::new(&paths(), 2).unwrap();
    let (w, h) = (640usize, 360usize);
    let hole: Vec<u8> = (0..w * h).map(|i| u8::from((i % w).abs_diff(w / 2) < 90 && i / w > 80)).collect();
    for level in [60u8, 200, 245] {
        let filled = inpainter.fill(&vec![level; w * h * 3], &hole, w, h).unwrap();
        let (sum, n) = hole.iter().enumerate().filter(|(_, h)| **h != 0).fold((0u64, 0u64), |(s, n), (i, _)| (s + filled[i * 3..][..3].iter().map(|&v| u64::from(v)).sum::<u64>(), n + 3));
        let mean = sum as f32 / n as f32;
        println!("plain {level}: hole filled at {mean:.1}");
        assert!((mean - f32::from(level)).abs() < 4.0, "plain {level}: hole filled at {mean}");
    }
}

/// Finger shapes told on real photos of hands.
#[test]
fn finger_shapes_on_real_hands() {
    use kawarimi_vision::Finger;
    let mut tracker = HandTracker::new(&paths(), &options(), HandOptions { smoothing: None, ..Default::default() }).unwrap();
    for name in IMAGES {
        let (img, _) = load(name);
        let view = ImageView::packed(img.as_raw(), img.width(), img.height(), PixelFormat::Rgb8).unwrap();
        for h in tracker.detect(&view).unwrap() {
            let [i, m, r, p] = [Finger::Index, Finger::Middle, Finger::Ring, Finger::Pinky].map(|f| h.straightness(f));
            println!("{name}: straightness {i:.2} {m:.2} {r:.2} {p:.2}, tips apart {:.2}", h.tips_apart());
            assert!(!h.two_fingers_together(), "{name}: taken for two fingers together");
            match name {
                "victory" => assert!(h.two_straight() && r.min(p) < 0.8 && h.tips_apart() > 0.36, "{name}"),
                "fist" | "thumb_up" => assert!(!h.two_straight(), "{name}"),
                "pointing_up" => assert!(i > 0.86 && m < 0.86, "{name}"),
                _ => {}
            }
        }
    }
}
