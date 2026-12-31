//! Tracking the hands in a recording again (testing only):
//! `--replay-hands FILE DIR`, with a FILE made by `--record`.
//!
//! The camera pictures go through the models, the tracker, the signs and the
//! powers as they are now, so two versions can be compared on one sitting.
//! It says how far behind the hands what is drawn on them is, how steady it
//! is on a still hand, how often a hand is lost, and what the hands started.
//! It writes that as `hands.txt`, every hand's places as `hands.csv`, and
//! pictures of the powers as `hands.bmp`; with `FROM TO` after DIR, in
//! seconds, of that part instead.
//!
//! Hands are measured against the same model without smoothing, so what the
//! camera and the model themselves add does not show. Every frame gets its
//! own tracking here; live, a late one adds to the delay. What the user has
//! taught the hands is not used.

use std::error::Error;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use kawarimi_vision::model::ModelOptions;
use kawarimi_vision::{FaceDetector, Finger, Handedness, FaceSmoother, Hand, HandOptions, HandTracker, HeadFinder, ImageView, ModelPaths, PalmDetector, PersonMask, PixelFormat, Sides, search_part};

use crate::compositor::{Compositor, Look};
use crate::effects::Scene;
use crate::offline::{contact, half};
use crate::powers::{Power, Powers};
use crate::record::Reader;
use crate::replay::Gpu;
use crate::signs::Signs;
use crate::stats::spread;
use crate::{HEIGHT, WIDTH};

/// Speeds, in crop widths per second, over which a hand is moving and under
/// which it is held still.
const MOVING: f32 = 0.5;
const STILL: f32 = 0.1;
/// Frames either side that a still hand's place is averaged over.
const ROUND: usize = 3;
/// A hand gone for less than this, in seconds, was lost rather than lowered.
const LOST: f64 = 0.5;
/// Pictures on the sheet, and frames drawn before each for the light to settle.
const PICTURES: usize = 8;
const LEAD: usize = 6;

/// The middle of one hand's palm in one frame, in pixels.
#[derive(Clone, Copy, Debug)]
struct Seen {
    id: u32,
    /// As the model sees it.
    raw: [f32; 2],
    /// Smoothed, as the signs use it.
    smooth: [f32; 2],
    /// Where powers are drawn.
    shown: [f32; 2],
    size: f32,
}

/// How well places follow the hand.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Follows {
    /// How long ago the hand was there, in ms, while it moves.
    late: f32,
    /// The usual distance from a moving hand, in % of its crop's width.
    off: f32,
    /// The usual wobble on a still hand, in the same.
    wobble: f32,
    moving: usize,
    still: usize,
}

fn follows(frames: &[(f64, Vec<Seen>)], place: impl Fn(&Seen) -> [f32; 2]) -> Follows {
    let find = |i: usize, id: u32| frames[i].1.iter().find(|s| s.id == id);
    let (mut along, mut speeds, mut off, mut wobble) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut out = Follows::default();
    for i in ROUND..frames.len().saturating_sub(ROUND) {
        for s in &frames[i].1 {
            // The hand in the frames around, if it is in all of them.
            let around: Vec<&Seen> = (i - ROUND..=i + ROUND).filter_map(|j| find(j, s.id)).collect();
            if around.len() < 2 * ROUND + 1 {
                continue;
            }
            // Its speed between two of those frames.
            let speed = |from: usize, to: usize| {
                let (a, b) = (around[from].raw, around[to].raw);
                let dt = (frames[i + to - ROUND].0 - frames[i + from - ROUND].0).max(1e-3) as f32;
                [(b[0] - a[0]) / dt, (b[1] - a[1]) / dt]
            };
            let v = speed(ROUND - 1, ROUND + 1);
            let at = place(s);
            let d = [s.raw[0] - at[0], s.raw[1] - at[1]];
            if v[0].hypot(v[1]) > MOVING * s.size {
                along += f64::from(d[0] * v[0] + d[1] * v[1]) / f64::from(s.size * s.size);
                speeds += f64::from(v[0] * v[0] + v[1] * v[1]) / f64::from(s.size * s.size);
                off += f64::from((d[0].hypot(d[1]) / s.size).powi(2));
                out.moving += 1;
            }
            // Before and after, as a waving hand is slow where it turns.
            if [speed(0, ROUND), speed(ROUND, 2 * ROUND)].iter().all(|v| v[0].hypot(v[1]) < STILL * s.size) {
                let mean = [0, 1].map(|k| around.iter().map(|a| place(a)[k]).sum::<f32>() / around.len() as f32);
                wobble += f64::from(((at[0] - mean[0]).hypot(at[1] - mean[1]) / s.size).powi(2));
                out.still += 1;
            }
        }
    }
    if out.moving > 0 {
        out.late = (along / speeds * 1000.0) as f32;
        out.off = ((off / out.moving as f64).sqrt() * 100.0) as f32;
    }
    if out.still > 0 {
        out.wobble = ((wobble / out.still as f64).sqrt() * 100.0) as f32;
    }
    out
}

/// How often there were fewer hands for a moment, and then as many again.
fn losses(frames: &[(f64, Vec<Seen>)]) -> usize {
    let mut lost = 0;
    let mut fell: Option<(f64, usize)> = None;
    for pair in frames.windows(2) {
        let (was, now, time) = (pair[0].1.len(), pair[1].1.len(), pair[1].0);
        if let Some((since, had)) = fell {
            if time - since > LOST {
                fell = None;
            } else if now >= had {
                lost += 1;
                fell = None;
            }
        }
        if now < was && fell.is_none() {
            fell = Some((time, was));
        }
    }
    lost
}

/// The hands in this frame with where the unsmoothed tracker has them.
fn seen(hands: &[Hand], raw: &[Hand]) -> Vec<Seen> {
    let at = |h: &Hand| {
        let (x, y) = h.palm();
        [x, y]
    };
    let drawn: Vec<[f32; 2]> = hands.iter().map(|h| at(&h.caught_up(0.0))).collect();
    let away = |h: &Hand, p: [f32; 2]| (at(h)[0] - p[0]).hypot(at(h)[1] - p[1]);
    let mut out = Vec::new();
    for (hand, &shown) in hands.iter().zip(&drawn) {
        let smooth = at(hand);
        let Some(near) = raw.iter().min_by(|a, b| away(a, shown).total_cmp(&away(b, shown))) else { continue };
        // The other tracker may have only one of two hands close together.
        let nearest = drawn.iter().all(|&p| away(near, p) >= away(near, shown));
        if nearest && away(near, shown) < hand.size() / 2.0 {
            out.push(Seen { id: hand.id, raw: at(near), smooth, shown, size: hand.size() });
        }
    }
    out
}

pub fn run(path: &Path, dir: &Path, models: &Path, part: Option<(f64, f64)>) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(dir)?;
    let mut reader = Reader::open(path)?;
    let (paths, model) = (ModelPaths::in_dir(models), ModelOptions::default());
    let (mut masks, mut steady_mask) = crate::pipeline::mask_maker(&paths, &model)?;
    let mut face = FaceDetector::new(&paths, &model)?;
    let mut palms = PalmDetector::new(&paths, &model)?;
    let mut tracker = HandTracker::without_palms(&paths, &model, HandOptions::default())?;
    let mut bare = HandTracker::without_palms(&paths, &model, HandOptions { smoothing: None, ..HandOptions::default() })?;
    let (mut steady, mut sides, mut finder) = (FaceSmoother::default(), Sides::default(), HeadFinder::default());
    let (mut signs, mut powers) = (Signs::default(), Powers::default());
    let hold = crate::signs::Settings::default().hold;
    let aspect = WIDTH as f32 / HEIGHT as f32;

    let mut frames: Vec<(f64, Vec<Seen>)> = Vec::new();
    let mut drawn: Vec<(Scene, PersonMask, bool)> = Vec::new();
    let mut csv = String::from("frame,time,hand,raw_x,raw_y,smooth_x,smooth_y,shown_x,shown_y,crop,presence,side,model,sure,face_x,face_y,face_z,index,middle,ring,pinky,going,reads,palm,faces,ball_x\n");
    let mut started = String::new();
    let (mut going, mut found, mut head, mut search) = ([false; Power::ALL.len()], Vec::new(), None, 0u32);
    let (mut ms, mut first, mut last_seq, mut skipped) = (Vec::new(), None, None, 0);
    while let Some(entry) = reader.next(true)? {
        let frame = &entry.frame;
        let size = (frame.width, frame.height);
        let time = frame.time - *first.get_or_insert(frame.time);
        skipped += last_seq.map_or(0, |s: u64| frame.seq.saturating_sub(s + 1));
        last_seq = Some(frame.seq);
        let img = ImageView::packed(&frame.data, frame.width, frame.height, PixelFormat::Bgra8)?;

        // As the app does it: palms found in one frame are used in the next.
        let new = std::mem::take(&mut found);
        if tracker.take_palm_turn() {
            let part = search_part(search, size, head.and_then(|h: kawarimi_vision::HeadBox| h.around(size)));
            search = search.wrapping_add(1);
            found = match part {
                Some(part) => palms.detect_in(&img, part)?,
                None => palms.detect(&img)?,
            };
        }
        let t = Instant::now();
        let mut hands = tracker.track_with(&img, frame.time, &new)?;
        ms.push(t.elapsed().as_secs_f32() * 1000.0);
        let raw = bare.track_with(&img, frame.time, &new)?;
        let mut mask = masks.segment(&img)?;
        steady_mask.smooth(&mut mask);
        let mut faces = face.detect(&img)?;
        steady.smooth(&mut faces, frame.time);
        // Which hand the model alone takes each for.
        let model: Vec<(u32, Handedness)> = hands.iter().map(|h| (h.id, h.handedness)).collect();
        sides.settle(&mut hands, &faces);
        head = finder.find(&faces, Some(&mask), size, frame.time);

        let here = seen(&hands, &raw);

        if let Some(kind) = signs.see(&hands, &faces, Some((&mask, size)), frame.time, hold) {
            writeln!(started, "  {time:6.2} s  sign for {}", kind.name())?;
        }
        let shown: Vec<Hand> = hands.iter().map(|h| h.caught_up(0.0)).collect();
        let blocked = signs.held(frame.time, hold).is_some();
        if !faces.is_empty() {
            powers.face(frame.time);
        }
        let d = powers.update(&shown, Some(&mask), frame.time, Default::default(), size, aspect, blocked);
        let now = powers.status().going;
        for (power, (was, is)) in Power::ALL.into_iter().zip(going.into_iter().zip(now)) {
            if was != is {
                writeln!(started, "  {time:6.2} s  {} {}", power.name(), if is { "starts" } else { "stops" })?;
            }
        }
        going = now;
        if powers.went_off() == Some(frame.time) {
            writeln!(started, "  {time:6.2} s  goes off")?;
        }
        let ball = d.sprites.first().map_or(0.0, |s| s.pos[0] * frame.height as f32);
        for s in &here {
            write!(csv, "{},{time:.4},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.1}", frames.len(), s.id, s.raw[0], s.raw[1], s.smooth[0], s.smooth[1], s.shown[0], s.shown[1], s.size)?;
            let Some(h) = hands.iter().find(|h| h.id == s.id) else { continue };
            let [x, y, z] = h.facing();
            let [i, m, r, p] = [Finger::Index, Finger::Middle, Finger::Ring, Finger::Pinky].map(|f| h.straightness(f));
            let on: String = now.iter().map(|&on| if on { '1' } else { '0' }).collect();
            writeln!(csv, ",{:.2},{:?},{:?},{:.2},{x:.2},{y:.2},{z:.2},{i:.2},{m:.2},{r:.2},{p:.2},{on},{},{:.0},{},{ball:.0}", h.presence, h.handedness, model.iter().find(|m| m.0 == h.id).map_or(h.handedness, |m| m.1), h.handedness_score, crate::powers::reading(h), h.landmarks[0].x.mul_add(-1.0, h.landmarks[9].x).hypot(h.landmarks[9].y - h.landmarks[0].y), faces.len())?;
        }
        frames.push((time, here));
        let scene = Scene { sprites: d.sprites, fingers: d.fingers, aura: d.aura, flash: d.flash, view: d.view, ..Scene::default() };
        drawn.push((scene, mask, now.contains(&true)));
    }
    if frames.is_empty() {
        return Err("the recording is empty".into());
    }

    let (smooth, shown) = (follows(&frames, |s| s.smooth), follows(&frames, |s| s.shown));
    let raw = follows(&frames, |s| s.raw);
    let with = frames.iter().filter(|f| !f.1.is_empty()).count();
    let mut ids: Vec<u32> = frames.iter().flat_map(|f| f.1.iter().map(|s| s.id)).collect();
    ids.sort_unstable();
    ids.dedup();
    let mut report = format!(
        "{} frames over {:.1} s, {skipped} missing from the recording\n\
         hands in {with} frames, {} different, lost for a moment {} times\n\
         tracking {} ms (median/95%/most)\n\
         moving hands ({} times seen): powers are {:.0} ms behind, {:.1}% of the crop off; smoothing alone {:.0} ms, {:.1}%\n\
         still hands ({} times seen): powers wobble {:.2}% of the crop; smoothing alone {:.2}%, the model {:.2}%\n",
        frames.len(),
        frames[frames.len() - 1].0,
        ids.len(),
        losses(&frames),
        spread(&ms),
        shown.moving,
        shown.late,
        shown.off,
        smooth.late,
        smooth.off,
        shown.still,
        shown.wobble,
        smooth.wobble,
        raw.wobble,
    );
    report += if started.is_empty() { "nothing started\n" } else { "started:\n" };
    report += &started;
    print!("{report}");
    std::fs::write(dir.join("hands.txt"), report)?;
    std::fs::write(dir.join("hands.csv"), csv)?;
    let from = match part {
        Some((a, b)) => (0..frames.len()).filter(|&i| (a..=b).contains(&frames[i].0)).collect(),
        None => (0..drawn.len()).filter(|&i| drawn[i].2).collect(),
    };
    pictures(path, dir, &drawn, from)
}

/// Draws frames from across the ones in `from`, or from all if it is empty.
fn pictures(path: &Path, dir: &Path, drawn: &[(Scene, PersonMask, bool)], from: Vec<usize>) -> Result<(), Box<dyn Error>> {
    let from = if from.is_empty() { (0..drawn.len()).collect() } else { from };
    let mut picks: Vec<usize> = (0..PICTURES).map(|k| from[(2 * k + 1) * from.len() / (2 * PICTURES)]).collect();
    picks.dedup();
    let gpu = Gpu::new()?;
    let mut compositor = Compositor::new(&gpu.device, &gpu.queue, WIDTH, HEIGHT);
    let mut reader = Reader::open(path)?;
    let mut sheet = Vec::new();
    for (i, (scene, mask, _)) in drawn.iter().enumerate() {
        let wanted = picks.iter().any(|&p| (i..=i + LEAD).contains(&p));
        let Some(entry) = reader.next(wanted)? else { break };
        if !wanted {
            continue;
        }
        let look = Look { time: Look::clock(entry.frame.time), ..Default::default() };
        compositor.render(&entry.frame, Some(mask), true, look, scene, true);
        compositor.read_program(|bgra, stride| {
            if picks.contains(&i) {
                sheet.push(half(bgra, stride));
            }
        });
    }
    std::fs::write(dir.join("hands.bmp"), contact(&sheet))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hand going back and forth, then held, with places `late` seconds old.
    fn waving(late: f64) -> Vec<(f64, Vec<Seen>)> {
        let x = |t: f64| 600.0 + 200.0 * (4.0 * t.min(2.0)).sin() as f32;
        (0..120)
            .map(|i| {
                let t = f64::from(i) / 30.0;
                let wobble = if i % 2 == 0 { 1.0 } else { -1.0 };
                (t, vec![Seen { id: 1, raw: [x(t), 300.0], smooth: [x(t - late), 300.0], shown: [x(t), 300.0 + wobble], size: 200.0 }])
            })
            .collect()
    }

    #[test]
    fn tells_how_late_and_how_steady() {
        let frames = waving(0.03);
        let late = follows(&frames, |s| s.smooth);
        assert!((late.late - 30.0).abs() < 3.0, "{late:?}");
        assert!(late.wobble < 0.1 && late.moving > 30 && late.still > 30, "{late:?}");
        let shown = follows(&frames, |s| s.shown);
        assert!(shown.late.abs() < 1.0, "{shown:?}");
        assert!((shown.wobble - 0.5).abs() < 0.1, "{shown:?}");
    }

    #[test]
    fn a_hand_that_comes_back_was_lost_and_a_lowered_one_was_not() {
        let mut frames = waving(0.0);
        for f in &mut frames[40..43] {
            f.1.clear();
        }
        for f in &mut frames[80..110] {
            f.1.clear();
        }
        assert_eq!(losses(&frames), 1);
    }
}
