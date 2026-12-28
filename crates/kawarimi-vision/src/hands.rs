//! Hand tracking: palm detection finds hands, the landmark model places 21
//! points on each, and in video each hand's next crop comes from its own
//! landmarks so detection only runs while hands are missing.

use ort::session::Session;
use ort::value::TensorRef;

use crate::anchors::{Anchor, ssd_anchors};
use crate::detection::{DecodeOptions, Detection, decode, weighted_nms};
use crate::filter::{OneEuro, OneEuroParams, Trail};
use crate::image::ImageView;
use crate::model::{AutoPlacement, ModelOptions, ModelPaths, expect_io, load};
use crate::taught::Shape;
use crate::rect::{RotatedRect, hand_roi_from_landmarks, iou, upright_rotation};
use crate::warp::{Border, TensorSpec, crop_to_tensor, letterbox_roi};
use crate::{Error, Landmark, Region, Result};

const PALM_SPEC: TensorSpec = TensorSpec { width: 192, height: 192, range: (0.0, 1.0), border: Border::Zero };
const LANDMARK_SPEC: TensorSpec = TensorSpec { width: 224, height: 224, range: (0.0, 1.0), border: Border::Replicate };

/// Landmark indices, in MediaPipe's order.
pub mod joint {
    pub const WRIST: usize = 0;
    pub const THUMB_TIP: usize = 4;
    pub const INDEX_MCP: usize = 5;
    pub const INDEX_TIP: usize = 8;
    pub const MIDDLE_MCP: usize = 9;
    pub const MIDDLE_TIP: usize = 12;
    pub const RING_MCP: usize = 13;
    pub const RING_TIP: usize = 16;
    pub const PINKY_MCP: usize = 17;
    pub const PINKY_TIP: usize = 20;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Handedness {
    Left,
    Right,
}

/// One tracked hand.
#[derive(Clone, Debug)]
pub struct Hand {
    /// Stays the same while the hand is tracked from frame to frame.
    pub id: u32,
    /// Image pixels; smoothed when tracking video.
    pub landmarks: [Landmark; 21],
    /// Metres, origin near the centre of the hand.
    pub world: [Landmark; 21],
    /// Model's confidence that a hand is in the crop.
    pub presence: f32,
    /// Which hand it is. In pictures that are not mirrored, as a camera gives
    /// them, `Right` is the person's right hand (checked on labelled photos).
    pub handedness: Handedness,
    /// Confidence in `handedness`, 0.5 to 1.
    pub handedness_score: f32,
    /// The crop the landmarks were found in.
    pub roi: RotatedRect,
    /// The pose it is, going by what this person's hands were taught to
    /// look like, when that says.
    pub taught: Option<Shape>,
    /// How far smoothing has left the landmarks behind the hand, in pixels.
    pub behind: [f32; 2],
    /// How the hand moves across the picture, in pixels per second.
    pub speed: [f32; 2],
}

/// A finger other than the thumb, by the index of its knuckle; its other
/// joints are the three after.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finger {
    Index = joint::INDEX_MCP as isize,
    Middle = joint::MIDDLE_MCP as isize,
    Ring = joint::RING_MCP as isize,
    Pinky = joint::PINKY_MCP as isize,
}

fn apart(a: &Landmark, b: &Landmark) -> f32 {
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.z - b.z).powi(2)).sqrt()
}

impl Hand {
    /// How straight a finger is: from its knuckle to its tip, over the
    /// length of its bones. 1 is straight; a finger folded into the palm is
    /// under about 0.6. Told in 3D, so a finger pointing at the camera
    /// does not look folded, nor a folded one straight.
    pub fn straightness(&self, finger: Finger) -> f32 {
        let p = &self.world[finger as usize..][..4];
        let bones: f32 = p.windows(2).map(|w| apart(&w[0], &w[1])).sum();
        apart(&p[0], &p[3]) / bones.max(1e-6)
    }

    /// How far the index and middle fingertips are apart, as a share of the
    /// palm's length: about 0.2 side by side, and 0.4 or more in a V.
    pub fn tips_apart(&self) -> f32 {
        let w = &self.world;
        apart(&w[joint::INDEX_TIP], &w[joint::MIDDLE_TIP]) / apart(&w[joint::WRIST], &w[joint::MIDDLE_MCP]).max(1e-6)
    }

    /// Whether the index and middle fingers are straight.
    pub fn two_straight(&self) -> bool {
        self.straightness(Finger::Index) > STRAIGHT && self.straightness(Finger::Middle) > STRAIGHT
    }

    /// Whether the ring or little finger is folded: one is enough, as the
    /// other is often hidden behind the hand.
    pub fn outer_folded(&self) -> bool {
        self.straightness(Finger::Ring).min(self.straightness(Finger::Pinky)) < FOLDED
    }

    /// Whether the index and middle fingers are out straight, side by side,
    /// with the others folded.
    pub fn two_fingers_together(&self) -> bool {
        self.two_straight() && self.tips_apart() < SIDE_BY_SIDE && self.outer_folded()
    }

    /// The hand where it is now rather than where its smoothed landmarks
    /// are, for what is drawn on it. `late` is how many seconds older the
    /// tracking is than the picture.
    pub fn caught_up(&self, late: f32) -> Hand {
        let [dx, dy] = [0, 1].map(|i| self.behind[i] + self.speed[i] * late.clamp(0.0, FURTHEST));
        let mut hand = self.clone();
        for p in &mut hand.landmarks {
            p.x += dx;
            p.y += dy;
        }
        hand.roi.cx += dx;
        hand.roi.cy += dy;
        hand.behind = [0.0; 2];
        hand
    }

    /// The middle of the palm, in image pixels.
    pub fn palm(&self) -> (f32, f32) {
        let (a, b) = (&self.landmarks[joint::WRIST], &self.landmarks[joint::MIDDLE_MCP]);
        ((a.x + b.x) / 2.0, (a.y + b.y) / 2.0)
    }

    /// The size of the hand's crop, in image pixels: about twice the hand's
    /// length, however it is turned.
    pub fn size(&self) -> f32 {
        self.roi.width.max(self.roi.height)
    }
}

/// The furthest ahead a hand's movement is trusted to go on, in seconds:
/// longer guesses run past hands that stop.
const FURTHEST: f32 = 0.05;
const STRAIGHT: f32 = 0.86;
const FOLDED: f32 = 0.8;
/// A V in one of the test photos is 0.40.
const SIDE_BY_SIDE: f32 = 0.32;

#[derive(Clone, Debug)]
pub struct HandOptions {
    pub max_hands: usize,
    /// Minimum palm detection score.
    pub min_detection: f32,
    /// Minimum hand presence to accept or keep tracking a hand.
    pub min_presence: f32,
    /// Landmark smoothing in video; `None` turns it off.
    pub smoothing: Option<OneEuroParams>,
    /// While fewer than `max_hands` are tracked, look for new hands only every
    /// this many frames. Palm detection costs about ten times as much as
    /// following a hand, and a hand found 100 ms late is not noticeable.
    pub palm_interval: u32,
}

impl Default for HandOptions {
    fn default() -> Self {
        Self { max_hands: 2, min_detection: 0.4, min_presence: 0.5, smoothing: Some(OneEuroParams::default()), palm_interval: 3 }
    }
}

#[derive(Clone)]
struct Tracked {
    id: u32,
    next_roi: RotatedRect,
    /// For the landmarks, then the world landmarks.
    filters: Box<[OneEuro; 126]>,
    trail: Trail,
    /// How likely it is a right hand, over the frames it has been followed.
    right: f32,
    /// Where its knuckles were last seen, when, and their speed per second.
    at: [f32; 2],
    time: f64,
    speed: [f32; 2],
    /// The way its palm faced, as [`Hand::normal`] has it.
    normal: [f32; 3],
}

/// How long a lost hand may take to be found again and still be the same one,
/// in seconds.
const MISSING: f64 = 0.4;

impl Tracked {
    /// Whether a hand found at `at` at `time`, its crop `width` across, is
    /// likely this one, lost while it went on moving.
    fn may_be(&self, at: [f32; 2], time: f64, width: f32) -> bool {
        let gone = time - self.time;
        let size = self.next_roi.width.max(1.0);
        if !(0.0..=MISSING).contains(&gone) || !(0.5..2.0).contains(&(width / size)) {
            return false;
        }
        // Anywhere from where it was to somewhat past where it was going.
        let way = self.speed.map(|v| v * gone as f32 * 2.0);
        let to = [at[0] - self.at[0], at[1] - self.at[1]];
        let along = (to[0] * way[0] + to[1] * way[1]) / (way[0] * way[0] + way[1] * way[1]).max(1e-6);
        let along = along.clamp(0.0, 1.0);
        (to[0] - way[0] * along).hypot(to[1] - way[1] * along) < 0.9 * size
    }
}

/// A hand's size in the metres of its world landmarks, for their smoothing.
const WORLD_SIZE: f32 = 0.2;
/// How much each frame moves the running view of which hand it is: the model
/// changes its mind now and then, above all on the back of a hand, and which
/// way a palm faces is told from it.
const HAND_SAY: f32 = 0.15;

/// Lifts a dark model input, 0 to 1, to where the hand models can read it:
/// they lose hands in dim pictures. One with anything bright in it is left as
/// it is.
fn brighten(input: &mut [f32]) {
    let mut levels = [0u32; 64];
    let mut counted = 0;
    for p in input.as_chunks::<3>().0.iter().step_by(4) {
        let v = p[0].max(p[1]).max(p[2]);
        // Exactly black is the padding round a picture that is not square.
        if v > 0.0 {
            levels[((v * 63.0) as usize).min(63)] += 1;
            counted += 1;
        }
    }
    // The level only one pixel in twenty is above.
    let mut above = 0;
    let top = levels.iter().enumerate().rev().find(|&(_, &n)| {
        above += n;
        above * 20 > counted
    });
    let top = top.map_or(1.0, |(i, _)| (i as f32 + 0.5) / 63.0);
    if top < 0.4 {
        let gain = (0.8 / top).min(5.0);
        for v in input {
            *v = (*v * gain).min(1.0);
        }
    }
}

/// The part of the frame the `turn`th search for new hands looks at, or all of
/// it. A hand across the room is too small for the palm detector to find in
/// the whole picture, so every other search looks closer: at the left, round
/// the head if there is one (else the middle), and at the right.
pub fn search_part(turn: u32, frame: (u32, u32), head: Option<Region>) -> Option<Region> {
    let (w, h) = frame;
    let side = w.min(h);
    let square = |k: u32| Region { x: (w - side) * k / 2, y: (h - side) * k / 2, width: side, height: side };
    match turn % 6 {
        1 => Some(square(0)),
        3 => Some(head.unwrap_or_else(|| square(1))),
        5 => Some(square(2)),
        _ => None,
    }
}

/// Finds palms in a whole image: the slow half of hand tracking. It can run
/// on its own thread, feeding [`HandTracker::track_with`].
pub struct PalmDetector {
    session: Session,
    anchors: Vec<Anchor>,
    input: Vec<f32>,
    /// Minimum detection score.
    pub min_score: f32,
    /// Most palms to return.
    pub max_palms: usize,
}

impl PalmDetector {
    pub fn new(paths: &ModelPaths, model: &ModelOptions) -> Result<Self> {
        let session = load("palm detection", &paths.palm_detection, model, AutoPlacement::Efficient)?;
        expect_io("palm detection", &session, &["input_1"], &["Identity", "Identity_1"])?;
        let defaults = HandOptions::default();
        Ok(Self {
            session,
            anchors: ssd_anchors(192, &[8, 16, 16, 16]),
            input: Vec::new(),
            min_score: defaults.min_detection,
            max_palms: defaults.max_hands,
        })
    }

    /// Finds palms in the whole image, best first.
    pub fn detect(&mut self, img: &ImageView<'_>) -> Result<Vec<Detection>> {
        let roi = letterbox_roi(img.width(), img.height());
        crop_to_tensor(img, &roi, &PALM_SPEC, &mut self.input);
        brighten(&mut self.input);
        let outputs = self.session.run(ort::inputs!["input_1" => TensorRef::from_array_view(([1usize, 192, 192, 3], self.input.as_slice()))?])?;
        let (_, boxes) = outputs["Identity"].try_extract_tensor::<f32>()?;
        let (_, scores) = outputs["Identity_1"].try_extract_tensor::<f32>()?;
        let opts = DecodeOptions { input_size: 192.0, num_keypoints: 7, num_coords: 18, min_score: self.min_score };
        let dets = decode(boxes, scores, &self.anchors, &opts, &roi);
        Ok(weighted_nms(dets, 0.3, self.max_palms))
    }

    /// Finds palms in part of the image, where small hands show larger to the
    /// model. They are given where they are in the whole image.
    pub fn detect_in(&mut self, img: &ImageView<'_>, part: Region) -> Result<Vec<Detection>> {
        let mut found = self.detect(&img.crop(part)?)?;
        let (dx, dy) = (part.x as f32, part.y as f32);
        for d in &mut found {
            d.xmin += dx;
            d.xmax += dx;
            d.ymin += dy;
            d.ymax += dy;
            for k in &mut d.keypoints {
                k.x += dx;
                k.y += dy;
            }
        }
        Ok(found)
    }
}

/// What became of the palms handed to the tracker, counted since it was made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PalmOutcomes {
    /// Palms on a hand already being tracked.
    pub known: u64,
    /// Palms that became newly tracked hands.
    pub accepted: u64,
    /// Palms the landmark model judged not to be a hand.
    pub rejected: u64,
}

pub struct HandTracker {
    palms: Option<PalmDetector>,
    outcomes: PalmOutcomes,
    landmark: Session,
    options: HandOptions,
    tracked: Vec<Tracked>,
    /// Hands lost a moment ago.
    lost: Vec<Tracked>,
    next_id: u32,
    /// Frames tracked since palm detection last had a turn.
    since_palms: u32,
    input: Vec<f32>,
}

impl HandTracker {
    /// Loads the palm and landmark models. [`Self::track`] runs palm
    /// detection itself when it needs to.
    pub fn new(paths: &ModelPaths, model: &ModelOptions, options: HandOptions) -> Result<Self> {
        let mut tracker = Self::without_palms(paths, model, options)?;
        tracker.palms = Some(PalmDetector::new(paths, model)?);
        tracker.set_options(tracker.options.clone());
        Ok(tracker)
    }

    /// Loads only the landmark model, for use with [`Self::track_with`] and a
    /// [`PalmDetector`] elsewhere.
    pub fn without_palms(paths: &ModelPaths, model: &ModelOptions, options: HandOptions) -> Result<Self> {
        let landmark = load("hand landmarks", &paths.hand_landmarks, model, AutoPlacement::Efficient)?;
        expect_io("hand landmarks", &landmark, &["input_1"], &["Identity", "Identity_1", "Identity_2", "Identity_3"])?;
        Ok(Self { palms: None, outcomes: PalmOutcomes::default(), landmark, options, tracked: Vec::new(), lost: Vec::new(), next_id: 1, since_palms: u32::MAX, input: Vec::new() })
    }

    pub fn options(&self) -> &HandOptions {
        &self.options
    }

    pub fn set_options(&mut self, options: HandOptions) {
        if let Some(palms) = &mut self.palms {
            palms.min_score = options.min_detection;
            palms.max_palms = options.max_hands;
        }
        self.options = options;
    }

    /// Finds palms in the whole image, best first.
    pub fn detect_palms(&mut self, img: &ImageView<'_>) -> Result<Vec<Detection>> {
        match &mut self.palms {
            Some(palms) => palms.detect(img),
            None => Err(Error::Model { model: "palm detection", message: "this tracker was made without its palm detector".into() }),
        }
    }

    /// Runs the landmark model on one crop. Returns the hand whatever its
    /// presence score; callers decide what to keep.
    pub fn landmarks_in(&mut self, img: &ImageView<'_>, roi: &RotatedRect) -> Result<Hand> {
        crop_to_tensor(img, roi, &LANDMARK_SPEC, &mut self.input);
        brighten(&mut self.input);
        let outputs = self.landmark.run(ort::inputs!["input_1" => TensorRef::from_array_view(([1usize, 224, 224, 3], self.input.as_slice()))?])?;
        let (_, screen) = outputs["Identity"].try_extract_tensor::<f32>()?;
        let (_, presence) = outputs["Identity_1"].try_extract_tensor::<f32>()?;
        let (_, handed) = outputs["Identity_2"].try_extract_tensor::<f32>()?;
        let (_, world) = outputs["Identity_3"].try_extract_tensor::<f32>()?;

        let mut landmarks = [Landmark::default(); 21];
        let mut world_lm = [Landmark::default(); 21];
        let (s, c) = roi.angle.sin_cos();
        for k in 0..21 {
            let p = roi.to_image(screen[3 * k] / 224.0, screen[3 * k + 1] / 224.0);
            landmarks[k] = Landmark { x: p.x, y: p.y, z: screen[3 * k + 2] / 224.0 * roi.width };
            let (wx, wy) = (world[3 * k], world[3 * k + 1]);
            world_lm[k] = Landmark { x: c * wx - s * wy, y: s * wx + c * wy, z: world[3 * k + 2] };
        }
        let right = handed[0];
        Ok(Hand {
            id: 0,
            landmarks,
            world: world_lm,
            presence: presence[0],
            handedness: if right > 0.5 { Handedness::Right } else { Handedness::Left },
            handedness_score: right.max(1.0 - right),
            roi: *roi,
            taught: None,
            behind: [0.0; 2],
            speed: [0.0; 2],
        })
    }

    /// Finds hands in a single image, with no memory of earlier frames.
    pub fn detect(&mut self, img: &ImageView<'_>) -> Result<Vec<Hand>> {
        let palms = self.detect_palms(img)?;
        let mut hands: Vec<Hand> = Vec::new();
        for palm in &palms {
            let hand = self.landmarks_in(img, &palm_roi(palm))?;
            if hand.presence >= self.options.min_presence && !overlaps_any(&hands, &hand, true) {
                hands.push(hand);
            }
        }
        Ok(hands)
    }

    /// Returns true when it is time to look for new hands in the next frame:
    /// fewer than `max_hands` are tracked and `palm_interval` frames have
    /// passed since the last look. Returning true starts a new interval.
    pub fn take_palm_turn(&mut self) -> bool {
        let due = self.tracked.len() < self.options.max_hands && self.since_palms >= self.options.palm_interval;
        if due {
            self.since_palms = 0;
        }
        due
    }

    /// Tracks hands through video. `time` is the frame's capture time in
    /// seconds.
    pub fn track(&mut self, img: &ImageView<'_>, time: f64) -> Result<Vec<Hand>> {
        let palms = if self.take_palm_turn() { self.detect_palms(img)? } else { Vec::new() };
        self.track_with(img, time, &palms)
    }

    /// Like [`Self::track`], with palms found by a [`PalmDetector`] elsewhere,
    /// typically on another thread in a frame or two before this one, after
    /// [`Self::take_palm_turn`] returned true. Pass no palms on other frames.
    pub fn track_with(&mut self, img: &ImageView<'_>, time: f64, palms: &[Detection]) -> Result<Vec<Hand>> {
        self.since_palms = self.since_palms.saturating_add(1);
        let max = self.options.max_hands;
        self.lost.retain(|t| (0.0..=MISSING).contains(&(time - t.time)));
        // Looked for where they are going, or fast ones leave their crops.
        let mut candidates: Vec<(Option<usize>, RotatedRect)> = self
            .tracked
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let (dt, most) = ((time - t.time).clamp(0.0, 0.1) as f32, 0.3 * t.next_roi.width);
                let [dx, dy] = t.speed.map(|v| (v * dt).clamp(-most, most));
                (Some(i), RotatedRect { cx: t.next_roi.cx + dx, cy: t.next_roi.cy + dy, ..t.next_roi })
            })
            .collect();
        for palm in palms {
            let roi = palm_roi(palm);
            let known = candidates.iter().any(|(_, r)| iou(r.bounds(), roi.bounds()) > 0.5);
            if known {
                self.outcomes.known += 1;
            } else if candidates.len() < max {
                candidates.push((None, roi));
            }
        }

        let mut hands: Vec<Hand> = Vec::new();
        let mut tracked: Vec<Tracked> = Vec::new();
        let mut found = Vec::new();
        for (prev, roi) in candidates {
            found.push((prev, self.landmarks_in(img, &roi)?));
        }
        // Those followed already come first, then the surest of the new.
        found.sort_by(|(a, x), (b, y)| a.is_none().cmp(&b.is_none()).then(if a.is_none() { y.presence.total_cmp(&x.presence) } else { std::cmp::Ordering::Equal }));
        for (prev, mut hand) in found {
            let there = hand.presence >= self.options.min_presence;
            if !there || overlaps_any(&hands, &hand, prev.is_none()) {
                match prev {
                    None => self.outcomes.rejected += 1,
                    Some(i) if !there => self.lost.push(self.tracked[i].clone()),
                    Some(_) => {}
                }
                continue;
            }
            if prev.is_none() {
                self.outcomes.accepted += 1;
            }
            let next_roi = hand_roi_from_landmarks(&hand.landmarks);
            let normal = hand.normal();
            let mut flipped = false;
            let seen_right = if hand.handedness == Handedness::Right { hand.handedness_score } else { 1.0 - hand.handedness_score };
            let (id, mut filters, mut trail, right) = match prev {
                Some(i) => {
                    let t = &self.tracked[i];
                    flipped = normal.iter().zip(t.normal).map(|(a, b)| a * b).sum::<f32>() < 0.0;
                    (t.id, t.filters.clone(), t.trail, t.right + (seen_right - t.right) * HAND_SAY)
                }
                None => {
                    let (at, width) = (knuckles(&hand.landmarks), hand_roi_from_landmarks(&hand.landmarks).width);
                    let again = self.lost.iter().position(|t| t.may_be(at, time, width)).map(|i| self.lost.remove(i));
                    let (id, right) = match again {
                        Some(t) => (t.id, t.right + (seen_right - t.right) * HAND_SAY),
                        None => {
                            self.next_id = self.next_id.wrapping_add(1).max(1);
                            (self.next_id, seen_right)
                        }
                    };
                    (id, Box::new([OneEuro::default(); 126]), Trail::default(), right)
                }
            };
            hand.handedness = if right > 0.5 { Handedness::Right } else { Handedness::Left };
            hand.handedness_score = right.max(1.0 - right);
            let scale = next_roi.width;
            let seen = knuckles(&hand.landmarks);
            if let Some(p) = &self.options.smoothing {
                for (k, lm) in hand.landmarks.iter_mut().enumerate() {
                    lm.x = filters[3 * k].filter(lm.x, time, scale, p);
                    lm.y = filters[3 * k + 1].filter(lm.y, time, scale, p);
                    lm.z = filters[3 * k + 2].filter(lm.z, time, scale, p);
                }
                // Faster than a hand turns: seen edge on, the model takes its
                // palm for its back. Nothing between the two is of use.
                if flipped {
                    filters[63..].fill(OneEuro::default());
                }
                for (k, lm) in hand.world.iter_mut().enumerate() {
                    lm.x = filters[63 + 3 * k].filter(lm.x, time, WORLD_SIZE, p);
                    lm.y = filters[64 + 3 * k].filter(lm.y, time, WORLD_SIZE, p);
                    lm.z = filters[65 + 3 * k].filter(lm.z, time, WORLD_SIZE, p);
                }
            }
            (hand.behind, hand.speed) = trail.see(seen, knuckles(&hand.landmarks), time, scale);
            hand.id = id;
            let speed = hand.speed;
            tracked.push(Tracked { id, next_roi, filters, trail, right, at: seen, time, speed, normal });
            hands.push(hand);
        }
        self.tracked = tracked;
        Ok(hands)
    }

    /// What became of the palms handed to [`Self::track_with`] so far.
    pub fn palm_outcomes(&self) -> PalmOutcomes {
        self.outcomes
    }

    /// Forgets tracked hands, e.g. after the camera changes.
    pub fn reset(&mut self) {
        self.tracked.clear();
        self.lost.clear();
        self.since_palms = u32::MAX;
    }
}

/// The landmark crop for a palm detection: rotated so the fingers point up,
/// shifted toward the fingers and enlarged to hold the whole hand.
pub fn palm_roi(palm: &Detection) -> RotatedRect {
    let c = palm.center();
    let rect = RotatedRect {
        cx: c.x,
        cy: c.y,
        width: palm.width(),
        height: palm.height(),
        angle: upright_rotation(palm.keypoints[0], palm.keypoints[2]),
    };
    rect.shift_square_scale(0.0, -0.5, 2.6)
}

/// The middle of the wrist and knuckles, which move as one, unlike fingers.
fn knuckles(lm: &[Landmark; 21]) -> [f32; 2] {
    let of = [joint::WRIST, joint::INDEX_MCP, joint::MIDDLE_MCP, joint::RING_MCP, joint::PINKY_MCP].map(|i| lm[i]);
    [of.iter().map(|p| p.x).sum::<f32>() / 5.0, of.iter().map(|p| p.y).sum::<f32>() / 5.0]
}

fn landmark_bounds(lm: &[Landmark; 21]) -> (f32, f32, f32, f32) {
    lm.iter().fold((f32::MAX, f32::MAX, f32::MIN, f32::MIN), |b, p| (b.0.min(p.x), b.1.min(p.y), b.2.max(p.x), b.3.max(p.y)))
}

/// Joints this near each other on average, in crop widths, are one hand's:
/// more so for one `NEW` to the picture, unless it is surely the other hand,
/// as when two are cupped together.
const TWICE: f32 = 0.14;
const NEW: f32 = 0.35;

/// Whether `hand` is a second find of a hand already in `hands`.
fn overlaps_any(hands: &[Hand], hand: &Hand, new: bool) -> bool {
    let b = landmark_bounds(&hand.landmarks);
    hands.iter().any(|h| {
        let other = h.handedness != hand.handedness && hand.handedness_score > 0.9;
        let near = if new && !other { NEW } else { TWICE };
        // Two crops of one hand can come out different sizes, but joint for
        // joint they lie close.
        let apart = h.landmarks.iter().zip(&hand.landmarks).map(|(p, q)| (p.x - q.x).hypot(p.y - q.y)).sum::<f32>() / 21.0;
        iou(landmark_bounds(&h.landmarks), b) > 0.5 || apart < near * h.size().max(hand.size())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(at: [f32; 2], width: f32) -> RotatedRect {
        RotatedRect { cx: at[0], cy: at[1], width, height: width, angle: 0.0 }
    }

    #[test]
    fn a_lost_hand_is_known_again_along_its_way() {
        let lost = Tracked {
            id: 1,
            next_roi: rect([400.0, 400.0], 200.0),
            filters: Box::new(std::array::from_fn(|_| OneEuro::default())),
            trail: Trail::default(),
            right: 1.0,
            at: [400.0, 400.0],
            time: 1.0,
            speed: [2000.0, 0.0],
            normal: [0.0, 0.0, 1.0],
        };
        assert!(lost.may_be([900.0, 420.0], 1.2, 220.0), "further on");
        assert!(lost.may_be([410.0, 400.0], 1.2, 200.0), "stopped");
        assert!(!lost.may_be([900.0, 420.0], 1.6, 220.0), "too late");
        assert!(!lost.may_be([900.0, 420.0], 1.2, 80.0), "another size");
        assert!(!lost.may_be([600.0, 700.0], 1.2, 200.0), "off its way");
    }

    /// Joints spread over `size` pixels from `at`.
    fn spread(at: [f32; 2], size: f32, side: Handedness, score: f32) -> Hand {
        let landmarks = std::array::from_fn(|i| Landmark { x: at[0] + (i % 5) as f32 / 5.0 * size, y: at[1] + (i / 5) as f32 / 5.0 * size, z: 0.0 });
        Hand { id: 0, landmarks, world: landmarks, presence: 1.0, handedness: side, handedness_score: score, roi: rect(at, size), taught: None, behind: [0.0; 2], speed: [0.0; 2] }
    }

    #[test]
    fn one_hand_is_not_found_twice_but_cupped_ones_are_two() {
        use Handedness::{Left, Right};
        let known = [spread([400.0, 400.0], 200.0, Right, 0.98)];
        let beside = |side, score| spread([450.0, 440.0], 200.0, side, score);
        assert!(overlaps_any(&known, &spread([405.0, 400.0], 200.0, Left, 0.99), true), "the same place");
        assert!(overlaps_any(&known, &beside(Right, 0.98), true));
        assert!(overlaps_any(&known, &beside(Left, 0.6), true), "not surely the other");
        assert!(!overlaps_any(&known, &beside(Left, 0.98), true));
        assert!(!overlaps_any(&known, &beside(Right, 0.98), false), "followed already");
        assert!(!overlaps_any(&known, &spread([700.0, 400.0], 200.0, Right, 0.98), true));
    }

    #[test]
    fn a_dim_input_is_lifted_and_a_lit_one_left_alone() {
        // Padding, then a dim picture with its brightest at a quarter.
        let mut dim: Vec<f32> = (0..3000).map(|i| if i < 600 { 0.0 } else { (i % 250) as f32 / 1000.0 }).collect();
        brighten(&mut dim);
        let top = dim.iter().copied().fold(0.0, f32::max);
        assert!(top > 0.7 && top <= 1.0, "{top}");
        assert_eq!(dim[0], 0.0);
        let lit: Vec<f32> = (0..3000).map(|i| (i % 900) as f32 / 1000.0).collect();
        let mut same = lit.clone();
        brighten(&mut same);
        assert_eq!(same, lit);
    }

    #[test]
    fn searches_take_turns_looking_closer() {
        let head = Region { x: 500, y: 100, width: 300, height: 300 };
        let parts: Vec<_> = (0..6).map(|t| search_part(t, (1280, 720), Some(head)).map(|r| (r.x, r.width))).collect();
        assert_eq!(parts, [None, Some((0, 720)), None, Some((500, 300)), None, Some((560, 720))]);
        assert_eq!(search_part(3, (1280, 720), None).map(|r| r.x), Some(280));
        assert_eq!(search_part(5, (720, 1280), None).map(|r| (r.x, r.y)), Some((0, 560)));
    }
}
