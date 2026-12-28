//! Hand signs that start an effect, and bring the person back.
//!
//! - Index and middle fingers together on the forehead: Instant Transmission.
//! - The Ram seal: Crow Clone. Both hands together and upright in front of
//!   the body, index and middle fingers of both up, the others folded, the
//!   left hand a little higher with its thumb on top.
//!
//! A sign counts once it has been held a moment, and has to be let go before
//! it counts again.

use kawarimi_vision::hands::joint;
use kawarimi_vision::{FaceDetection, Finger, Hand, HeadBox, HeadFinder, Landmark, PersonMask};

use crate::effects::Kind;

/// What the user has set.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub on: bool,
    /// How long a sign has to be held, in seconds.
    pub hold: f32,
    /// Whether Instant Transmission makes its sound.
    pub sound: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self { on: true, hold: 1.0, sound: true }
    }
}

/// A sign being held.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sign {
    /// The effect it starts.
    pub kind: Kind,
    /// How much of the time it has to be held has passed, 0..1.
    pub progress: f32,
    /// Where the hands make it, in image pixels.
    pub at: [f32; 2],
    /// The length of the hand's crop there, in pixels.
    pub size: f32,
}

pub type Held = Option<Sign>;

/// How long a sign that tracking has lost still counts as held, in seconds.
const GAP: f64 = 0.3;
/// How long a sign that has counted must be gone to have been let go.
const LET_GO: f64 = 0.6;
/// How long one hand still stands for two after they met: held together,
/// they often track as one.
const PAIR_KEPT: f64 = 3.0;

/// A hand whose crop is smaller than this, in pixels, is too small for its
/// fingers to be told.
const SMALLEST_HAND: f32 = 70.0;
/// How straight the index and middle fingers must be to be out.
const OUT: f32 = 0.83;
/// How many times as far from the wrist as its knuckle the tip of a finger
/// that is out reaches, at least: one folded down from the knuckle may be
/// straight all the same.
const REACHING: f32 = 1.45;
/// The furthest apart the two tips may be, as a share of the palm's length:
/// further is a V.
const TOGETHER: f32 = 0.37;
/// The cosine of the widest angle between two fingers pointing the same way.
const SAME_WAY: f32 = 0.93;
/// A ring or little finger straighter than this is held out; one less
/// straight is half curled at least.
const HELD_OUT: f32 = 0.88;
/// Nor is it held out if it is this much less straight than the two are,
/// which is asked too: in a cupped hand all four bend alike.
const BENT_MORE: f32 = 0.05;

fn between(a: &Landmark, b: &Landmark) -> [f32; 3] {
    [b.x - a.x, b.y - a.y, b.z - a.z]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Whether the index and middle fingers are out straight, together and
/// pointing the same way, with the ring and little fingers not held out.
/// Told in 3D, where a finger folded toward the camera does not look straight.
fn two_fingers(hand: &Hand) -> bool {
    if hand.size() < SMALLEST_HAND {
        return false;
    }
    let wrist = &hand.world[joint::WRIST];
    let from_wrist = |i: usize| dot(between(wrist, &hand.world[i]), between(wrist, &hand.world[i])).sqrt();
    let reaches = |f: Finger| from_wrist(f as usize + 3) > REACHING * from_wrist(f as usize);
    let [index, middle] = [Finger::Index, Finger::Middle].map(|f| hand.straightness(f));
    if index.min(middle) < OUT || !reaches(Finger::Index) || !reaches(Finger::Middle) {
        return false;
    }
    let [a, b] = [Finger::Index, Finger::Middle].map(|f| between(&hand.world[f as usize], &hand.world[f as usize + 3]));
    let same_way = dot(a, b) > SAME_WAY * (dot(a, a) * dot(b, b)).sqrt();
    let curled = HELD_OUT.min((index + middle) / 2.0 - BENT_MORE);
    let held_out = |f: Finger| hand.straightness(f) > curled && reaches(f);
    same_way && hand.tips_apart() < TOGETHER && !held_out(Finger::Ring) && !held_out(Finger::Pinky)
}

/// Where the two fingertips are, in image pixels, if the hand holds two
/// fingers to the forehead.
fn on_forehead(hand: &Hand, head: HeadBox) -> Option<[f32; 2]> {
    if !two_fingers(hand) {
        return None;
    }
    let [a, b] = [joint::INDEX_TIP, joint::MIDDLE_TIP].map(|i| hand.landmarks[i]);
    (head.forehead_has(a.x, a.y) && head.forehead_has(b.x, b.y)).then(|| [(a.x + b.x) / 2.0, (a.y + b.y) / 2.0])
}

/// Where two hands met.
#[derive(Clone, Copy, Debug)]
struct Pair {
    at: [f32; 2],
    size: f32,
    seen: f64,
}

#[derive(Default)]
pub struct Signs {
    finder: HeadFinder,
    /// The head on the frame last seen.
    head: Option<HeadBox>,
    pair: Option<Pair>,
    /// The sign being held, since when, and when it was last seen.
    held: Option<(Kind, f64, f64)>,
    /// Where the sign last seen was, and the hand's size.
    at: ([f32; 2], f32),
    /// When a sign that has counted was last seen: it must be let go.
    spent: Option<f64>,
}

impl Signs {
    /// Looks at one frame, with its person mask and size in pixels, if there
    /// are. Gives the effect whose sign has now been held for `hold` seconds,
    /// once.
    pub fn see(&mut self, hands: &[Hand], faces: &[FaceDetection], mask: Option<(&PersonMask, (u32, u32))>, now: f64, hold: f32) -> Option<Kind> {
        self.head = self.finder.find(faces, mask.map(|m| m.0), mask.map_or((0, 0), |m| m.1), now);
        let sign = self.sign(hands, now);

        if let Some(last) = &mut self.spent {
            if sign.is_some() {
                *last = now;
            } else if now - *last > LET_GO {
                self.spent = None;
            }
            self.held = None;
            return None;
        }
        self.held = match (self.held, sign) {
            (Some((kind, since, _)), Some(s)) if s == kind => Some((kind, since, now)),
            (_, Some(s)) => Some((s, now, now)),
            (Some(h), None) if now - h.2 < GAP => Some(h),
            _ => None,
        };
        let (kind, since, seen) = self.held?;
        // Only on a frame that shows it, not in a gap.
        if seen == now && now - since >= f64::from(hold) {
            self.held = None;
            self.spent = Some(now);
            return Some(kind);
        }
        None
    }

    pub fn held(&self, now: f64, hold: f32) -> Held {
        let (at, size) = self.at;
        self.held.map(|(kind, since, _)| Sign { kind, progress: ((now - since) as f32 / hold.max(0.01)).clamp(0.0, 1.0), at, size })
    }

    /// What the signs are told from, for the window's testing part.
    pub fn describe(&self, hands: &[Hand]) -> String {
        let head = match self.head {
            None => "not found",
            Some(_) if self.finder.sees_face() => "from the face",
            Some(_) => "from the outline",
        };
        let mut out = format!("head {head}, {} hand(s){}", hands.len(), if self.pair.is_some() { ", together" } else { "" });
        for h in hands {
            let [i, m, r, p] = [Finger::Index, Finger::Middle, Finger::Ring, Finger::Pinky].map(|f| h.straightness(f));
            let on = self.head.is_some_and(|head| on_forehead(h, head).is_some());
            out += &format!("\nstraight {i:.2} {m:.2} {r:.2} {p:.2}{}{}", if two_fingers(h) { ", two fingers" } else { "" }, if on { ", on forehead" } else { "" });
        }
        out
    }

    /// The sign on this frame.
    fn sign(&mut self, hands: &[Hand], now: f64) -> Option<Kind> {
        if let Some(head) = self.head
            && let Some((tips, size)) = hands.iter().find_map(|h| on_forehead(h, head).map(|tips| (tips, h.size())))
        {
            self.pair = None;
            self.at = (tips, size);
            return Some(Kind::Sweep);
        }
        if !self.together(hands, now) {
            return None;
        }
        if let [h, ..] = hands {
            let at = self.pair.map_or_else(|| { let (x, y) = h.palm(); [x, y] }, |p| p.at);
            self.at = (at, h.size());
        }
        Some(Kind::Crows)
    }

    /// Whether the hands make the Ram seal.
    fn together(&mut self, hands: &[Hand], now: f64) -> bool {
        let up = |h: &Hand| {
            let (wrist, a, b) = (&h.landmarks[joint::WRIST], &h.landmarks[joint::INDEX_TIP], &h.landmarks[joint::MIDDLE_TIP]);
            let (x, y) = ((a.x + b.x) / 2.0 - wrist.x, (a.y + b.y) / 2.0 - wrist.y);
            // Within about 50 degrees of straight up. Folded outer fingers
            // tell it from hands pressed flat together, as in prayer.
            h.two_straight() && h.outer_folded() && -y > 0.85 * x.abs()
        };
        // In front of the body, not by the face: below about the chin.
        let below = |y: f32| self.head.is_none_or(|h| y > h.y + 0.84 * h.height);
        if let [a, b, ..] = hands {
            let ((ax, ay), (bx, by)) = (a.palm(), b.palm());
            let size = a.size().max(b.size());
            let near = (ax - bx).hypot(ay - by) < 0.42 * size;
            self.pair = near.then_some(Pair { at: [(ax + bx) / 2.0, (ay + by) / 2.0], size, seen: now });
            // One hand's fingers can be hidden by the other's.
            return near && below((ay + by) / 2.0) && (up(a) || up(b));
        }
        let Some(pair) = self.pair.filter(|p| now - p.seen < PAIR_KEPT) else {
            self.pair = None;
            return false;
        };
        let Some(h) = hands.first() else { return false };
        let (x, y) = h.palm();
        let still = (x - pair.at[0]).hypot(y - pair.at[1]) < 0.35 * pair.size;
        if !still {
            self.pair = None;
        }
        still && below(y) && up(h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kawarimi_vision::{Handedness, Landmark, Point, RotatedRect};

    /// A hand 200 pixels long with its wrist at `x`, `y`, fingers pointing
    /// up; `folded` says which of the index, middle, ring and little fingers
    /// are, and `spread` how far apart the straight ones fan.
    fn hand(x: f32, y: f32, folded: [bool; 4], spread: f32) -> Hand {
        let zero = Landmark { x: 0.0, y: 0.0, z: 0.0 };
        let mut world = [zero; 21];
        for f in 0..4 {
            let base = (f as f32 - 1.5) * 0.02;
            let lean = (f as f32 - 0.5) * spread;
            for j in 0..4 {
                let along = [0.0, 0.04, 0.065, 0.085][j];
                world[5 + f * 4 + j] = if folded[f] {
                    Landmark { x: base, y: -[0.09, 0.105, 0.085, 0.07][j], z: -[0.0, 0.03, 0.035, 0.015][j] }
                } else {
                    Landmark { x: base * if spread == 0.0 { 1.0 - along * 3.0 } else { 1.0 } + lean * along, y: -0.09 - along, z: 0.0 }
                };
            }
        }
        let landmarks = world.map(|p| Landmark { x: x + p.x * 1150.0, y: y + p.y * 1150.0, z: p.z });
        let roi = RotatedRect { cx: x, cy: y - 100.0, width: 420.0, height: 420.0, angle: 0.0 };
        Hand { id: 0, landmarks, world, presence: 1.0, handedness: Handedness::Left, handedness_score: 1.0, roi, taught: None, behind: [0.0; 2], speed: [0.0; 2] }
    }

    const TWO: [bool; 4] = [false, false, true, true];

    /// Eyes at 640, 250 and the mouth 70 below.
    fn face() -> FaceDetection {
        let p = |x: f32, y: f32| Point { x, y };
        FaceDetection { score: 1.0, xmin: 550.0, ymin: 200.0, width: 180.0, height: 180.0, right_eye: p(605.0, 250.0), left_eye: p(675.0, 250.0), nose: p(640.0, 285.0), mouth: p(640.0, 320.0), right_ear: p(560.0, 260.0), left_ear: p(720.0, 260.0) }
    }

    /// With the fingertips on the forehead.
    fn at_forehead(folded: [bool; 4], spread: f32) -> Hand {
        hand(650.0, 210.0 + 200.0, folded, spread)
    }

    /// How often each frame of `frames` at 30 a second fires.
    fn fires(signs: &mut Signs, from: f64, frames: usize, hands: &[Hand], faces: &[FaceDetection]) -> Vec<Kind> {
        (0..frames).filter_map(|i| signs.see(hands, faces, None, from + i as f64 / 30.0, 0.7)).collect()
    }

    /// Curls a finger toward the camera, turning it by `bend` radians at each
    /// joint past its knuckle, in space only: the picture of it stays as it was.
    fn curl(hand: &mut Hand, finger: Finger, bend: f32) {
        let k = finger as usize;
        let lengths = [1, 2, 3].map(|j| {
            let v = between(&hand.world[k + j - 1], &hand.world[k + j]);
            dot(v, v).sqrt()
        });
        for (j, long) in lengths.into_iter().enumerate() {
            let turn = bend * j as f32;
            let last = hand.world[k + j];
            hand.world[k + j + 1] = Landmark { x: last.x, y: last.y - long * turn.cos(), z: last.z - long * turn.sin() };
        }
    }

    /// Whether this hand, held for two seconds, sends them off.
    fn counts(hand: Hand) -> bool {
        fires(&mut Signs::default(), 0.0, 60, &[hand], &[face()]) == [Kind::Sweep]
    }

    #[test]
    fn two_fingers_on_the_forehead_count_once_after_the_hold() {
        let (f, on) = ([face()], [at_forehead(TWO, 0.0)]);
        let mut s = Signs::default();
        // Held 0.7 s: not after 0.6.
        assert_eq!(fires(&mut s, 0.0, 19, &on, &f), []);
        let sign = s.held(0.6, 0.7).unwrap();
        assert!(sign.kind == Kind::Sweep && sign.progress > 0.8 && (sign.at[1] - 209.0).abs() < 8.0, "{sign:?}");
        assert_eq!(fires(&mut s, 0.64, 90, &on, &f), [Kind::Sweep]);
        // A moment out of sight is not letting go; a second is.
        assert_eq!(fires(&mut s, 3.7, 9, &[], &f), []);
        assert_eq!(fires(&mut s, 4.0, 60, &on, &f), []);
        assert_eq!(fires(&mut s, 6.0, 30, &[], &f), []);
        assert_eq!(fires(&mut s, 7.0, 60, &on, &f), [Kind::Sweep]);
    }

    #[test]
    fn a_momentary_loss_of_the_hand_does_not_start_the_hold_again() {
        let (f, on) = ([face()], [at_forehead(TWO, 0.0)]);
        let mut s = Signs::default();
        assert_eq!(fires(&mut s, 0.0, 12, &on, &f), []);
        assert_eq!(fires(&mut s, 0.4, 5, &[], &f), []);
        assert_eq!(fires(&mut s, 0.57, 8, &on, &f), [Kind::Sweep]);
        // A long loss does.
        let mut s = Signs::default();
        assert_eq!(fires(&mut s, 0.0, 12, &on, &f), []);
        assert_eq!(fires(&mut s, 0.4, 15, &[], &f), []);
        assert_eq!(fires(&mut s, 0.9, 15, &on, &f), []);
    }

    #[test]
    fn a_half_curled_ring_finger_still_counts() {
        let mut h = at_forehead([false, false, false, true], 0.0);
        curl(&mut h, Finger::Ring, 0.8);
        let ring = h.straightness(Finger::Ring);
        assert!((0.75..0.87).contains(&ring), "{ring}");
        assert!(counts(h));
    }

    #[test]
    fn other_hands_do_not_count() {
        assert!(counts(at_forehead(TWO, 0.0)));
        assert!(!counts(at_forehead([false; 4], 0.0)), "a flat hand");
        assert!(!counts(at_forehead([false, false, false, true], 0.0)), "three fingers");
        assert!(!counts(at_forehead([true; 4], 0.0)), "a fist");
        assert!(!counts(at_forehead([false, true, true, true], 0.0)), "one finger");
        assert!(!counts(at_forehead(TWO, 0.5)), "a V");
        assert!(!counts(hand(650.0, 650.0, TWO, 0.0)), "at the chest");
        assert!(!counts(hand(650.0, 500.0, TWO, 0.0)), "at the mouth");

        let mut cupped = at_forehead([false; 4], 0.0);
        for f in [Finger::Index, Finger::Middle, Finger::Ring, Finger::Pinky] {
            curl(&mut cupped, f, 0.75);
        }
        assert!(!counts(cupped), "cupped");

        // Straight in the picture, folded toward the camera in space.
        let mut folded = at_forehead(TWO, 0.0);
        curl(&mut folded, Finger::Index, 1.6);
        curl(&mut folded, Finger::Middle, 1.6);
        assert!(!counts(folded), "folded toward the camera");

        let mut small = at_forehead(TWO, 0.0);
        (small.roi.width, small.roi.height) = (50.0, 50.0);
        assert!(!counts(small), "too small to tell");

        let none = fires(&mut Signs::default(), 0.0, 60, &[at_forehead(TWO, 0.0)], &[]);
        assert_eq!(none, [], "no head to be found");
    }

    #[test]
    fn the_ram_seal_brings_the_crows() {
        let f = [face()];
        let both = [hand(620.0, 650.0, TWO, 0.0), hand(670.0, 650.0, TWO, 0.0)];
        assert_eq!(fires(&mut Signs::default(), 0.0, 60, &both, &f), [Kind::Crows]);
        // They often track as one once they touch.
        let mut s = Signs::default();
        assert_eq!(fires(&mut s, 0.0, 5, &both, &f), []);
        assert_eq!(fires(&mut s, 0.17, 40, &both[..1], &f), [Kind::Crows]);

        let fists = [hand(620.0, 650.0, [true; 4], 0.0), hand(670.0, 650.0, [true; 4], 0.0)];
        let flat = [hand(620.0, 650.0, [false; 4], 0.0), hand(670.0, 650.0, [false; 4], 0.0)];
        let apart = [hand(400.0, 650.0, TWO, 0.0), hand(900.0, 650.0, TWO, 0.0)];
        for (what, hands) in [("clasped", &fists[..]), ("flat, as in prayer", &flat[..]), ("apart", &apart[..]), ("one alone", &both[..1])] {
            assert_eq!(fires(&mut Signs::default(), 0.0, 60, hands, &f), [], "{what}");
        }
    }
}
