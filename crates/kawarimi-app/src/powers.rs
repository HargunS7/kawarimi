//! Hand powers: energy that follows the hands as they move.
//!
//! - An open hand laid flat, palm up: a ball of spinning energy forms over it.
//! - A hand held down with its fingers spread: lightning crackles from it.
//! - Hands cupped together, wrists touching and fingers apart: energy gathers
//!   between them; push it at the camera and it blasts.
//! - Two fists held apart: a golden aura of flames rises round the person.
//! - An OK sign with each hand: blue gathers at one, red at the other; bring
//!   them together and they wind into one, go dark and still, and are purple,
//!   which comes at the camera and leaves nothing.
//! - A hand held as a gun: energy gathers at its fingertip, the more the
//!   longer it is held back, and dropping the thumb, or jerking the hand up as
//!   if it kicked, fires it.
//! - The index and little fingers up: a shield of burning lines turns before
//!   the hand.
//! - A heart made with both hands: hearts float up out of it.
//!
//! A pose has to be held a moment, so a hand passing through it while someone
//! talks does nothing.

use std::f32::consts::{PI, TAU};

use kawarimi_vision::hands::joint;
use kawarimi_vision::{Finger, Hand, PersonMask, Shape, Sign};

use crate::effects::{
    Bend, Bone, GLOW_BLUE, GLOW_GOLD, GLOW_RED, GLOW_ROSE, GLOW_VIOLET, ORB_SPHERE, ORB_THUNDER, ORB_WAVE, Rng, SPRITE_ARC, SPRITE_BEAM, SPRITE_EMBER, SPRITE_GLINT, SPRITE_HEART, SPRITE_HOLLOW, SPRITE_LAPSE, SPRITE_MANDALA, SPRITE_ORB, SPRITE_RING, SPRITE_SPARK, SPRITE_SPIRIT, Sprite, View,
};
use crate::poses::{self, Held, Pose};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Power {
    Sphere,
    Thunder,
    Wave,
    Aura,
    Purple,
    Gun,
    Shield,
    Hearts,
}

impl Power {
    pub const ALL: [Power; 8] = [Power::Sphere, Power::Thunder, Power::Wave, Power::Aura, Power::Purple, Power::Gun, Power::Shield, Power::Hearts];

    pub fn name(self) -> &'static str {
        match self {
            Power::Sphere => "Rasengan",
            Power::Thunder => "Chidori",
            Power::Wave => "Kamehameha",
            Power::Aura => "Power Aura",
            Power::Purple => "Hollow Purple",
            Power::Gun => "Spirit Gun",
            Power::Shield => "Mystic Shield",
            Power::Hearts => "Heart Hands",
        }
    }

    /// The pose, in a few words.
    pub fn how(self) -> &'static str {
        match self {
            Power::Sphere => "Hold a flat hand, palm up",
            Power::Thunder => "Point a spread hand down",
            Power::Wave => "Cup both hands, then push",
            Power::Aura => "Clench both fists, apart",
            Power::Purple => "Make two OK signs, then join them",
            Power::Gun => "Aim a finger gun, drop the thumb",
            Power::Shield => "Raise index and little finger",
            Power::Hearts => "Make a heart with both hands",
        }
    }
}

/// What the user has set: which powers their hands can start.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub on: [bool; Power::ALL.len()],
}

impl Default for Settings {
    fn default() -> Self {
        Self { on: [true; Power::ALL.len()] }
    }
}

/// How long poses have to be held, in seconds.
const HOLD: f64 = 0.45;
const AURA_HOLD: f64 = 0.8;
const CUP_HOLD: f64 = 0.3;
/// A hand lost for less than this is still there: tracking drops frames.
const GAP: f64 = 0.35;
const AURA_GAP: f64 = 0.9;
/// Time to gather a full wave, and how much of that before a push counts.
const CHARGE: f64 = 1.5;
const PUSH_FROM: f64 = 0.3;
/// How long a blast lasts, and the wait before another can gather.
const BLAST: f64 = 1.4;
const AFTER_BLAST: f64 = 0.8;
/// How long the two OK signs have to be held.
const PURPLE_HOLD: f64 = 0.4;
/// Blue and red wind round each other into one point; for a beat all is dark
/// and still; then purple is there, and hangs a moment before it goes.
const WIND: f64 = 0.65;
const STILL: f64 = 0.35;
const FUSE: f64 = WIND + STILL + 0.75;
/// How long purple takes to come over the picture and wear away.
const RUSH: f64 = 1.7;
/// How long the ball at a fingertip takes to gather, how long to swell to its
/// biggest if it is held back, and the least wait from one shot to the next.
const LOAD: f64 = 1.0;
const SWELL: f64 = 1.8;
const RELOAD: f64 = 0.6;
/// How long a shot flies, in seconds, and how fast, in picture heights.
const FLIGHT: f64 = 0.9;
const SHOT: f32 = 2.3;
/// How long the picture shakes from a shot.
const SHAKE: f32 = 0.4;
/// How long a heart floats, and how long after it the next one follows.
const FLOAT: f64 = 2.4;
const NEXT_HEART: f64 = 0.13;
/// How long a hand may be missed before what is on it starts to go.
const BLINK: f64 = 0.12;
/// How long after a face was seen, a hand far away may still start a power.
const FACE_KEPT: f64 = 0.7;
/// A palm is held against the way it faced over about this long, in seconds: a
/// real turn, which takes 0.3 s at the least, keeps within a quarter turn of it.
const TURNING: f32 = 0.12;
/// A palm read the other way round for this long has turned over after all.
/// The longest misreading seen went on for 2.3 s.
const DOUBT: f32 = 3.0;
/// How far up a full gun is jerked, against where it was held of late, to
/// fire it: a turn of 30 degrees in 0.13 s comes to 0.3, one twice as slow to 0.2.
const KICK: f32 = 0.24;
/// How big a hand's crop is, in picture heights, when it is near the camera.
const NEAR: f32 = 0.24;
/// As much for a hand too far away to be held down on purpose: whoever stands
/// back to be seen whole has their arms hanging.
const FAR: f32 = 0.13;
/// How long pressing a power's button plays it for.
pub(crate) fn demo_time(power: Power) -> f64 {
    match power {
        Power::Purple => 1.5 + FUSE + RUSH,
        Power::Gun => 4.4,
        _ => 3.2,
    }
}
/// The drawing's clock starts over this often. The camera's counts from when
/// the machine started, which after weeks is too big for single precision to
/// move by less than half a second.
pub(crate) const CLOCK: f64 = 512.0;
/// An energy ball's radius as a share of its sprite: `ORB_R` in
/// `shaders/sprites.wgsl`.
const ORB_R: f32 = 0.56;
/// The same for the shapes of Hollow Purple and the Spirit Gun: `LAPSE_R`,
/// `HOLLOW_R` and `SPIRIT_R` there.
const LAPSE_R: f32 = 0.3;
const HOLLOW_R: f32 = 0.5;
const SPIRIT_R: f32 = 0.36;

fn dist([ax, ay]: [f32; 2], [bx, by]: [f32; 2]) -> f32 {
    (ax - bx).hypot(ay - by)
}

fn at(hand: &Hand, i: usize) -> [f32; 2] {
    [hand.landmarks[i].x, hand.landmarks[i].y]
}

/// A palm's length in image pixels, however the hand is turned.
fn scale(hand: &Hand) -> f32 {
    let long = dist(at(hand, joint::WRIST), at(hand, joint::MIDDLE_MCP));
    let across = dist(at(hand, joint::INDEX_MCP), at(hand, joint::PINKY_MCP));
    long.max(1.25 * across).max(1.0)
}

/// The middle of the palm, in image pixels.
fn palm(hand: &Hand) -> [f32; 2] {
    let (x, y) = hand.palm();
    [x, y]
}

fn straight(hand: &Hand) -> [f32; 4] {
    [Finger::Index, Finger::Middle, Finger::Ring, Finger::Pinky].map(|f| hand.straightness(f))
}

/// Fingers out past `least`.
fn out(hand: &Hand, least: f32) -> usize {
    straight(hand).iter().filter(|&&s| s > least).count()
}

fn fist(hand: &Hand) -> bool {
    hand.clenched()
}

/// How far up or down a palm has to face, 1 being straight.
const TILT: f32 = 0.5;

/// Flat and open, the palm up. `kept` is for one already going: it may be
/// tipped to any side and closed round what it holds, until it turns over,
/// drops or makes a fist. `palm` is the way it faces.
fn palm_up(hand: &Hand, palm: [f32; 3], kept: bool) -> bool {
    match hand.taught {
        Some(Shape::PalmUp) => true,
        Some(Shape::Fist | Shape::PalmDown) => false,
        Some(_) if !kept => false,
        _ if kept => {
            let down = palm[1];
            down < TURNED_OVER && !fist(hand) && !(down > -0.35 && fall(hand) > 0.7)
        }
        _ => palm[1] < -TILT && out(hand, 0.84) >= 3,
    }
}

/// How far down a palm has to face to drop what it holds.
const TURNED_OVER: f32 = 0.65;

/// How nearly straight down a hand points in the picture, 1 being so.
fn fall(hand: &Hand) -> f32 {
    let (from, to) = (at(hand, joint::WRIST), at(hand, joint::MIDDLE_TIP));
    (to[1] - from[1]) / dist(from, to).max(1.0)
}

/// Flat and open, the palm down.
fn palm_down(hand: &Hand) -> bool {
    match hand.taught {
        Some(shape) => shape == Shape::PalmDown,
        None => hand.facing()[1] > TILT && out(hand, 0.72) >= 3,
    }
}

/// Held down with the fingers spread.
fn pointing_down(hand: &Hand, kept: bool) -> bool {
    let down = fall(hand);
    let spread = dist(at(hand, joint::INDEX_TIP), at(hand, joint::PINKY_TIP)) / scale(hand);
    // A hand laid flat, its fingers toward the camera, hangs down in the
    // picture too, but is not held down.
    let laid = matches!(hand.taught, Some(Shape::PalmDown | Shape::PalmUp));
    if kept { down > 0.55 && !fist(hand) && !laid } else { down > 0.82 && out(hand, 0.7) >= 3 && spread > 0.75 && !palm_down(hand) && !palm_up(hand, hand.facing(), false) }
}

/// Wrists touching, fingers opening away from each other.
fn cupped(a: &Hand, b: &Hand) -> bool {
    let size = (scale(a) + scale(b)) / 2.0;
    let wrists = dist(at(a, joint::WRIST), at(b, joint::WRIST));
    let tips = dist(at(a, joint::MIDDLE_TIP), at(b, joint::MIDDLE_TIP));
    wrists < 1.3 * size && tips > wrists + 0.7 * size && out(a, 0.7) >= 2 && out(b, 0.7) >= 2
}

/// An open palm toward the camera.
fn pushing(hand: &Hand) -> bool {
    hand.facing()[2] < -0.75 && out(hand, 0.9) == 4
}

/// How far apart two joints are, as a share of the palm's length.
fn apart(hand: &Hand, i: usize, j: usize) -> f32 {
    let far = |i: usize, j: usize| {
        let (a, b) = (hand.world[i], hand.world[j]);
        ((a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.z - b.z).powi(2)).sqrt()
    };
    far(i, j) / far(joint::WRIST, joint::MIDDLE_MCP).max(1e-6)
}

/// An OK sign, by the network. Once going, it also stays while the fingers
/// hold their pinch, as they do in passing before the other hand.
fn ok_sign(hand: &Hand, kept: bool) -> bool {
    hand.signs(Sign::Ok, kept) || (kept && apart(hand, joint::THUMB_TIP, joint::INDEX_TIP) < 0.5 && out(hand, 0.6) >= 1 && !fist(hand))
}

/// Where the thumb and index finger of an OK sign meet, in image pixels.
fn pinch(hand: &Hand) -> [f32; 2] {
    let (a, b) = (at(hand, joint::THUMB_TIP), at(hand, joint::INDEX_TIP));
    [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0]
}

/// How far the thumb stands off the index finger's knuckle, away from the
/// other fingers, in palm lengths: about 0.6 up, and 0.2 or less let down.
fn thumb_up(hand: &Hand) -> f32 {
    let [thumb, index, pinky] = [joint::THUMB_TIP, joint::INDEX_MCP, joint::PINKY_MCP].map(|i| hand.world[i]);
    let side = [index.x - pinky.x, index.y - pinky.y, index.z - pinky.z];
    let off = [thumb.x - index.x, thumb.y - index.y, thumb.z - index.z];
    let wide = side.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
    let long = apart(hand, joint::INDEX_MCP, joint::PINKY_MCP).max(1e-6);
    // `wide` metres are `long` palm lengths.
    off.iter().zip(side).map(|(a, b)| a * b).sum::<f32>() / wide / wide * long
}

/// How low a thumb held `high` must come to fire: it lies over the finger
/// rather than on it, by more in some hands than in others.
fn dropped(high: f32) -> f32 {
    (high * 0.72).clamp(0.27, 0.34)
}

/// The way the index finger points: right, down, away from the camera.
fn aim(hand: &Hand) -> [f32; 3] {
    let (a, b) = (hand.world[joint::INDEX_MCP], hand.world[joint::INDEX_TIP]);
    let d = [b.x - a.x, b.y - a.y, b.z - a.z];
    let long = d.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
    d.map(|v| v / long)
}

/// A hand held as a gun: the index finger out, the thumb up and the others
/// folded. It has to point somewhere other than up, as a finger raised to
/// make a point does. Once going, the thumb may come down.
fn gun(hand: &Hand, kept: bool) -> bool {
    let [index, others @ ..] = straight(hand);
    if kept { hand.signs(Sign::Gun, true) || (index > 0.75 && others.iter().filter(|&&s| s < 0.8).count() >= 2) } else { hand.signs(Sign::Gun, false) && thumb_up(hand) > 0.36 && aim(hand)[1] > -0.75 }
}

/// The index and little fingers up, the two between them folded.
fn horns(hand: &Hand, kept: bool) -> bool {
    hand.signs(Sign::Horns, kept) && (kept || fall(hand) < 0.3)
}

/// Two hands making a heart: the index fingers arch over and come down to
/// meet, and the thumbs meet below them. Gives its middle, in image pixels.
fn heart(a: &Hand, b: &Hand, kept: bool) -> Option<[f32; 2]> {
    let size = (scale(a) + scale(b)) / 2.0;
    let slack = if kept { 1.6 } else { 1.0 };
    let meet = |i: usize| (dist(at(a, i), at(b, i)) < 0.55 * slack * size).then(|| [0, 1].map(|k| (at(a, i)[k] + at(b, i)[k]) / 2.0));
    let (top, low) = (meet(joint::INDEX_TIP)?, meet(joint::THUMB_TIP)?);
    // Fingertips put together as in thought point up; a heart's dip.
    let arch = (at(a, joint::INDEX_TIP - 2)[1] + at(b, joint::INDEX_TIP - 2)[1]) / 2.0;
    let dips = top[1] > arch - 0.12 * slack * size;
    (dips && low[1] - top[1] > 0.36 / slack * size && dist(palm(a), palm(b)) > 0.9 * size).then(|| [(top[0] + low[0]) / 2.0, (top[1] + low[1]) / 2.0])
}

/// Whether two hands are close enough to be doing one thing between them.
fn together(a: &Hand, b: &Hand) -> bool {
    dist(palm(a), palm(b)) < 2.6 * (scale(a) + scale(b)) / 2.0
}

/// What a hand is seen to be doing, in a word or two, to help the user.
pub fn reading(hand: &Hand) -> &'static str {
    if hand.two_fingers_together() {
        "Two fingers"
    } else if ok_sign(hand, false) {
        "OK sign"
    } else if horns(hand, false) {
        "Horns"
    } else if gun(hand, false) {
        "Finger gun"
    } else if fist(hand) {
        "Fist"
    } else if palm_up(hand, hand.facing(), false) {
        "Palm up"
    } else if palm_down(hand) {
        // Before pointing down: with its fingers toward the camera, a hand
        // laid flat looks to hang down in the picture too.
        "Palm down"
    } else if pointing_down(hand, false) {
        "Pointing down"
    } else if hand.taught == Some(Shape::Open) {
        "Open palm"
    } else if out(hand, 0.85) == 4 {
        match hand.facing()[2] {
            z if z < -0.5 => "Open palm",
            z if z > 0.5 => "Back of hand",
            _ => "Open hand",
        }
    } else {
        "Hand"
    }
}

/// Where a hand is in the picture, in height units.
#[derive(Clone, Copy, Debug, Default)]
struct Place {
    /// Which hand it is, while it is tracked.
    id: u32,
    /// The middle of the palm.
    at: [f32; 2],
    /// A palm's length.
    size: f32,
    /// The way the palm faces: right, down, away from the camera.
    palm: [f32; 3],
    joints: [[f32; 2]; 21],
    /// How far each joint is behind the middle of the palm, in palm lengths.
    depth: [f32; 21],
}

impl Place {
    /// The wrist and the five fingertips.
    fn tips(&self) -> [[f32; 2]; 6] {
        [joint::WRIST, joint::THUMB_TIP, joint::INDEX_TIP, joint::MIDDLE_TIP, joint::RING_TIP, joint::PINKY_TIP].map(|i| self.joints[i])
    }
}

/// A place that keeps up with a hand. The hand's points come smoothed, so it
/// is put straight on them: smoothing it again only leaves it behind. When
/// the hand was lost for a moment, or is another one, it glides there.
#[derive(Default)]
struct Follow {
    place: Place,
    /// What is left of a glide.
    off: [f32; 2],
    missed: bool,
    /// How fast it goes, per second.
    speed: [f32; 2],
}

impl Follow {
    /// `anew` puts it on the hand at once.
    fn to(&mut self, p: Place, anew: bool, dt: f32) {
        if anew {
            *self = Self { place: p, ..Self::default() };
            return;
        }
        if self.missed || p.id != self.place.id {
            self.off = [0, 1].map(|i| self.place.at[i] - p.at[i]);
        }
        self.missed = false;
        self.off = self.off.map(|v| v * (-dt * 25.0).exp());
        let was = self.place;
        let shift = |q: [f32; 2]| [q[0] + self.off[0], q[1] + self.off[1]];
        if dt > 0.0 {
            let (now, k) = (shift(p.at), 1.0 - (-dt * 30.0).exp());
            self.speed = [0, 1].map(|i| self.speed[i] + ((now[i] - was.at[i]) / dt - self.speed[i]) * k);
        }
        // Size and tilt only wobble if they follow every frame.
        let ease = |was: f32, now: f32, rate: f32| was + (now - was) * (1.0 - (-dt * rate).exp());
        self.place = Place {
            at: shift(p.at),
            size: ease(was.size, p.size, 25.0),
            palm: [0, 1, 2].map(|i| ease(was.palm[i], p.palm[i], 14.0)),
            joints: p.joints.map(shift),
            ..p
        };
    }

    /// Goes on the way it was going, slowing, while the hand is not found.
    fn coast(&mut self, dt: f32) {
        self.missed = true;
        self.speed = self.speed.map(|v| v * (-dt * 9.0).exp());
        for q in std::iter::once(&mut self.place.at).chain(&mut self.place.joints) {
            for i in [0, 1] {
                q[i] += self.speed[i] * dt;
            }
        }
    }
}

/// Turns image pixels into height units.
#[derive(Clone, Copy)]
struct Space {
    frame: (u32, u32),
    aspect: f32,
}

impl Space {
    fn q(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        [x / self.frame.0 as f32 * self.aspect, y / self.frame.1 as f32]
    }

    fn length(&self, pixels: f32) -> f32 {
        pixels / self.frame.1 as f32
    }

    fn place(&self, hand: &Hand) -> Place {
        let (a, b) = (hand.world[joint::WRIST], hand.world[joint::MIDDLE_MCP]);
        let long = ((a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.z - b.z).powi(2)).sqrt().max(1e-6);
        Place {
            id: hand.id,
            at: self.q(palm(hand)),
            size: self.length(scale(hand)),
            palm: hand.facing(),
            joints: std::array::from_fn(|i| self.q(at(hand, i))),
            depth: hand.world.map(|p| (p.z - (a.z + b.z) / 2.0) / long),
        }
    }
}

/// Something that sits on a hand while its pose is held.
#[derive(Default)]
struct Anchor {
    /// Since when the pose has been seen, before it takes.
    since: Option<f64>,
    seen: Option<f64>,
    /// The way the palm it is on has faced of late.
    palm: Option<[f32; 3]>,
    /// For how long that palm has been read the other way round.
    doubted: f32,
    on: bool,
    /// How far in it has faded, 0..1.
    level: f32,
    follow: Follow,
}

impl Anchor {
    /// `still` is the hand it is on, if that is in the picture though not in
    /// the pose.
    fn see(&mut self, found: Option<Place>, still: Option<Place>, now: f64, hold: f64, gap: f64, dt: f32) {
        // A pose not taken yet has to be held, not come and go.
        let gap = if self.on { gap } else { gap.min(BLINK) };
        let away = self.seen.map_or(f64::MAX, |t| now - t);
        let lost = away > gap;
        if let Some(p) = found {
            self.follow.to(p, lost && self.level == 0.0, dt);
            self.seen = Some(now);
            let since = *self.since.get_or_insert(now);
            self.on |= now - since >= hold;
        } else {
            match still {
                Some(p) => self.follow.to(p, false, dt),
                None => self.follow.coast(dt),
            }
            if lost {
                self.on = false;
                self.since = None;
            }
        }
        // With no hand under it, it is soon gone from sight, and as soon back.
        let bare = found.is_none() && still.is_none() && away > BLINK;
        self.level = if self.on && !bare { (self.level + dt / 0.2).min(1.0) } else { (self.level - dt / 0.25).max(0.0) };
    }

    /// For how long it has been on, or as if for long once it goes.
    fn age(&self, now: f64, hold: f64) -> f32 {
        self.since.filter(|_| self.on).map_or(10.0, |since| (now - since - hold).max(0.0) as f32)
    }

    /// How much of the holding is done, before it takes.
    fn arming(&self, now: f64, hold: f64) -> Option<f32> {
        self.since.filter(|_| !self.on).map(|since| ((now - since) / hold) as f32)
    }

    /// The way the palm of `hand` faces. Edge on, or just out of a blur, the
    /// model may take the palm for the back; but no hand turns over in a frame
    /// or three, so while this is held in it, that is not believed.
    fn facing(&self, hand: &Hand) -> [f32; 3] {
        let palm = hand.facing();
        if self.doubts(palm) { palm.map(|v| -v) } else { palm }
    }

    fn doubts(&self, palm: [f32; 3]) -> bool {
        let turned = |was: [f32; 3]| palm.iter().zip(was).map(|(a, b)| a * b).sum::<f32>() < 0.0;
        self.on && self.doubted < DOUBT && palm[1] > -0.35 && self.palm.is_some_and(turned)
    }

    /// Keeps the way the palm it is on faces, for `facing` to go by.
    fn turn(&mut self, hands: &[Hand], dt: f32) {
        let Some(hand) = hands.iter().find(|h| h.id == self.follow.place.id) else { return };
        let (seen, palm) = (hand.facing(), self.facing(hand));
        self.doubted = if self.doubts(seen) { self.doubted + dt } else { 0.0 };
        self.palm = Some(match self.palm {
            Some(was) if self.on && self.doubted < DOUBT => {
                let k = 1.0 - (-dt / TURNING).exp();
                [0, 1, 2].map(|i| was[i] + (palm[i] - was[i]) * k)
            }
            _ => seen,
        });
    }

    /// The hand it is on, whatever that is doing.
    fn under(&self, hands: &[Hand], space: Space) -> Option<Place> {
        hands.iter().find(|h| self.on && h.id == self.follow.place.id).map(|h| space.place(h))
    }

    /// The hand in the pose this frame: once going, the one nearest.
    fn pick<'a>(&self, hands: &'a [Hand], space: Space, fits: impl Fn(&Hand, bool) -> bool) -> Option<&'a Hand> {
        hands
            .iter()
            // Loosely only the hand it is on: any other has to do the pose.
            .filter(|h| fits(h, self.on && h.id == self.follow.place.id))
            .min_by(|a, b| {
                let far = |h: &Hand| (h.id != self.follow.place.id, dist(space.q(palm(h)), self.follow.place.at));
                let ((p, x), (q, y)) = (far(a), far(b));
                p.cmp(&q).then(x.total_cmp(&y))
            })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Wave {
    #[default]
    Idle,
    Arming {
        since: f64,
    },
    /// `usual` is the hands' size of late: a push makes them grow past it.
    /// `faced` if their palms faced the camera from the start, so that doing
    /// so is no push.
    Charging {
        since: f64,
        usual: f32,
        faced: bool,
    },
    Firing {
        since: f64,
    },
}

/// Energy shot from a fingertip.
#[derive(Clone, Copy, Debug)]
struct Shot {
    from: [f32; 2],
    /// The way it goes: right, down, away from the camera.
    aim: [f32; 3],
    radius: f32,
    /// How much was gathered for it: 1 a full ball, 2 the biggest.
    charge: f32,
    born: f64,
}

/// A heart floating up.
#[derive(Clone, Copy, Debug)]
struct Floating {
    from: [f32; 2],
    size: f32,
    born: f64,
    seed: f32,
}

/// What the powers add to a frame.
#[derive(Default)]
pub struct Drawn {
    pub sprites: Vec<Sprite>,
    /// Fingers that may be in front of an energy ball.
    pub fingers: Vec<Bone>,
    pub aura: f32,
    pub flash: f32,
    pub view: View,
}

impl Drawn {
    /// Bends the picture round `at`, if it is not bent in two places already.
    fn bend(&mut self, at: [f32; 2], reach: f32, pull: f32) {
        if let Some(free) = self.view.bends.iter_mut().find(|b| b.reach <= 0.0) {
            *free = Bend { at, reach, pull };
        }
    }
}

/// Which powers are going, and one that is being held for, for the window.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Status {
    pub going: [bool; Power::ALL.len()],
    /// How far the wave has gathered, while it does.
    pub charge: f32,
    /// A pose being held: how far, and where, in the picture, 0..1 each way.
    pub arming: Option<(Power, f32, [f32; 2])>,
    /// What the hands do next for the power under way, if there is more to do.
    pub next: Option<&'static str>,
}

#[derive(Default)]
pub struct Powers {
    sphere: Anchor,
    thunder: Anchor,
    aura: Anchor,
    /// Between the two OK signs, and where each of them is: blue, then red.
    purple: Anchor,
    ends: [[f32; 2]; 2],
    /// Since when blue and red are one.
    fused: Option<f64>,
    gun: Anchor,
    /// How far the gun's thumb is up, its trembling taken out, and whether it
    /// has been since the last shot.
    thumb: f32,
    cocked: bool,
    /// The highest the thumb was since: hands differ in how far one goes up.
    high: f32,
    /// Since when the next shot gathers.
    loading: f64,
    aim: [f32; 3],
    /// Where it has aimed of late: a kick jerks it up from there.
    rest: [f32; 3],
    shots: Vec<Shot>,
    shield: Anchor,
    /// How far the shield is drawn, 0..1.
    open: f32,
    hearts: Anchor,
    floating: Vec<Floating>,
    wave: Wave,
    /// Where the wave is, and when its hands were last seen.
    wave_at: Follow,
    wave_seen: f64,
    wave_hands: Vec<Place>,
    last: Option<f64>,
    after_blast: f64,
    demo: Option<(Power, f64)>,
    /// When a face was last seen.
    face: Option<f64>,
    status: Status,
}

impl Powers {
    /// Plays a power for a few seconds with made-up hands, to show it.
    pub fn demo(&mut self, power: Power, now: f64) {
        *self = Self { demo: Some((power, now)), ..Self::default() };
    }

    /// Says a face is in the picture at `now`. Without one of late, only
    /// hands near the camera start anything.
    pub fn face(&mut self, now: f64) {
        self.face = Some(now);
    }

    pub fn status(&self) -> Status {
        self.status
    }

    /// When a blast, a shot or purple last went off, if one is still in the
    /// picture.
    pub fn went_off(&self) -> Option<f64> {
        let wave = if let Wave::Firing { since } = self.wave { Some(since) } else { None };
        self.shots.iter().map(|s| s.born).chain(wave).chain(self.fused).max_by(f64::total_cmp)
    }

    /// Takes a frame at time `now`, in seconds, from a picture `frame`
    /// pixels across and down, drawn `aspect` wide for its height. With
    /// `blocked`, as during a hand sign or an effect, what is going fades.
    #[allow(clippy::too_many_arguments)]
    pub fn update(&mut self, hands: &[Hand], mask: Option<&PersonMask>, now: f64, settings: Settings, frame: (u32, u32), aspect: f32, blocked: bool) -> Drawn {
        let dt = self.last.map_or(1.0 / 30.0, |t| (now - t) as f32).clamp(0.0, 0.1);
        self.last = Some(now);
        let space = Space { frame, aspect };

        self.demo = self.demo.filter(|&(power, from)| now - from < demo_time(power) && !blocked);
        let made_up;
        let mut on = settings.on;
        let hands = match self.demo {
            Some((power, from)) => {
                made_up = demo_hands(power, now - from, frame);
                // Shown even if its pose is switched off.
                on = Power::ALL.map(|p| p == power);
                &made_up[..]
            }
            None if blocked => &[],
            None => hands,
        };

        // Two hands close together belong to the wave, not to one-hand poses.
        let paired = matches!(hands, [a, b, ..] if together(a, b));
        // Going already, a power gives way only once the wave gathers: one
        // hand is seen as two at times.
        let (idle, arming) = (matches!(self.wave, Wave::Idle), matches!(self.wave, Wave::Arming { .. }));
        // Blue and red, once out, have both hands.
        let joining = self.purple.on || self.fused.is_some();
        let single = |power: Power, going: bool| on[power as usize] && !paired && !joining && (idle || (arming && going));
        // Someone walking about, their hands swinging far from the camera and
        // their face turned away, is not striking a pose.
        let faced = self.demo.is_some() || self.face.is_some_and(|t| (0.0..FACE_KEPT).contains(&(now - t)));
        let gap = if idle || arming { GAP } else { 0.0 };
        let posing = |h: &Hand| faced || h.size() > NEAR * frame.1 as f32;
        // A shape learned as a sign says more than an open or hanging hand.
        let signing = |h: &Hand| faced || h.size() > FAR * frame.1 as f32;

        let found = self.sphere.pick(hands, space, |h, kept| palm_up(h, self.sphere.facing(h), kept) && (kept || (posing(h) && !ok_sign(h, false))));
        let found = found.filter(|_| single(Power::Sphere, self.sphere.on)).map(|h| Place { palm: self.sphere.facing(h), ..space.place(h) });
        self.sphere.turn(hands, dt);
        self.sphere.see(found, self.sphere.under(hands, space), now, HOLD, gap, dt);
        let found = self.thunder.pick(hands, space, |h, kept| pointing_down(h, kept) && (kept || (posing(h) && h.size() > FAR * frame.1 as f32)));
        let found = found.filter(|_| single(Power::Thunder, self.thunder.on)).map(|h| space.place(h));
        self.thunder.see(found, self.thunder.under(hands, space), now, HOLD, gap, dt);

        // A hand that holds something is not free for these.
        let held: Vec<u32> = [&self.sphere, &self.thunder].into_iter().filter(|a| a.on).map(|a| a.follow.place.id).collect();
        let found = self.gun.pick(hands, space, |h, kept| gun(h, kept) && (kept || (signing(h) && !held.contains(&h.id))));
        // The other hand may steady it by the wrist, but not aim too.
        let steadied = found.is_some_and(|h| hands.iter().all(|o| o.id == h.id || !gun(o, false)));
        let free = on[Power::Gun as usize] && !joining && (idle || (arming && self.gun.on));
        let found = found.filter(|_| free && (!paired || steadied));
        self.see_gun(found, hands, space, now, gap, dt);
        let found = self.shield.pick(hands, space, |h, kept| horns(h, kept) && (kept || (signing(h) && !held.contains(&h.id))));
        let found = found.filter(|_| single(Power::Shield, self.shield.on)).map(|h| space.place(h));
        self.shield.see(found, self.shield.under(hands, space), now, HOLD, gap, dt);
        self.open = if self.shield.on { (self.open + dt / 0.55).min(1.0) } else { self.open * f32::from(u8::from(self.shield.level > 0.0)) };
        self.see_purple(hands, space, now, on[Power::Purple as usize] && (idle || arming), blocked, dt);
        self.see_hearts(hands, space, now, on[Power::Hearts as usize] && idle && !joining, blocked, dt);

        let found = match hands {
            [a, b, ..] if on[Power::Aura as usize] && !paired && fist(a) && fist(b) && (self.aura.on || (posing(a) && posing(b))) => Some(midway(space.place(a), space.place(b))),
            // Going on: fists stay half closed, and one may leave the picture.
            [h, ..] if self.aura.on && hands.iter().all(|h| out(h, 0.85) < 2) => Some(space.place(h)),
            _ => None,
        };
        self.aura.see(found, None, now, AURA_HOLD, AURA_GAP, dt);
        self.see_wave(hands, space, now, on[Power::Wave as usize] && !joining && !self.hearts.on, dt);

        let mut drawn = Drawn { aura: self.aura.level, ..Drawn::default() };
        let clock = now % CLOCK;
        if self.aura.level > 0.0 {
            powering(&mut drawn, mask, aspect, self.aura.age(now, AURA_HOLD), clock, self.aura.level);
        }
        if self.sphere.level > 0.0 {
            sphere(&mut drawn, &self.sphere, self.sphere.age(now, HOLD), clock);
        }
        if self.thunder.level > 0.0 {
            thunder(&mut drawn, &self.thunder, self.thunder.age(now, HOLD), clock);
        }
        self.draw_purple(&mut drawn, now, clock, aspect);
        if self.gun.level > 0.0 {
            loading(&mut drawn, &self.gun, self.aim, gathered(now - self.loading), clock);
        }
        for shot in &self.shots {
            fly(&mut drawn, shot, (now - shot.born) as f32, clock);
        }
        if self.shield.level > 0.0 {
            shield(&mut drawn, &self.shield, self.open, clock);
        }
        self.draw_hearts(&mut drawn.sprites, now, clock);
        match self.wave {
            Wave::Charging { since, .. } => {
                let ball = self.wave_at.place;
                charging(&mut drawn, ball, ((now - since) / CHARGE).min(1.0) as f32, clock);
                for hand in &self.wave_hands {
                    let off = dist(hand.at, ball.at) / hand.size.max(1e-6);
                    fingers(&mut drawn.fingers, hand, hand.palm[2] * off.clamp(0.3, 1.0));
                }
            }
            Wave::Firing { since } => {
                blast(&mut drawn, self.wave_at.place, (now - since) as f32, clock, aspect);
            }
            _ => {}
        }
        if self.demo.is_some() {
            // There are no fingers in the picture.
            drawn.fingers.clear();
        }
        self.status = self.sum_up(now, aspect);
        drawn
    }

    fn see_wave(&mut self, hands: &[Hand], space: Space, now: f64, on: bool, dt: f32) {
        let gathering = matches!(self.wave, Wave::Charging { .. });
        // Where the hands cup, or, while gathering, still hold.
        let found = match hands {
            [a, b, ..] if on && (cupped(a, b) || (gathering && together(a, b) && !fist(a) && !fist(b))) => {
                let (p, q) = (space.place(a), space.place(b));
                // Between the palms, toward the fingers that hold it.
                let mut mid = midway(p, q);
                let tip = joint::MIDDLE_TIP;
                mid.at = [0, 1].map(|i| (p.at[i] + q.at[i] + p.joints[tip][i] + q.joints[tip][i]) / 4.0);
                Some((mid, pushing(a) && pushing(b)))
            }
            // Pressed together they often track as one.
            [h] if on && gathering && dist(space.q(palm(h)), self.wave_at.place.at) < 2.0 * self.wave_at.place.size => {
                Some((Place { size: space.length(scale(h)), ..self.wave_at.place }, false))
            }
            _ => None,
        };
        if let Some((p, _)) = found {
            if !matches!(self.wave, Wave::Firing { .. }) {
                if hands.len() > 1 {
                    self.wave_at.to(p, matches!(self.wave, Wave::Idle), dt);
                } else {
                    // Where between the hands it is cannot be told from one.
                    self.wave_at.place.size += (p.size - self.wave_at.place.size) * (1.0 - (-dt * 25.0).exp());
                    self.wave_at.missed = true;
                }
                self.wave_hands = hands.iter().take(2).map(|h| space.place(h)).collect();
            }
            self.wave_seen = now;
        } else {
            self.wave_at.missed = true;
        }
        let lost = now - self.wave_seen > GAP + 0.15;
        self.wave = match self.wave {
            Wave::Idle if found.is_some() && now >= self.after_blast => Wave::Arming { since: now },
            Wave::Arming { .. } if lost => Wave::Idle,
            Wave::Arming { since } if now - since >= CUP_HOLD => match found {
                Some((_, push)) => Wave::Charging { since: now, usual: self.wave_at.place.size, faced: push },
                None => Wave::Arming { since },
            },
            Wave::Charging { .. } if lost => Wave::Idle,
            Wave::Charging { since, usual, faced } => match found {
                Some((p, push)) if now - since >= PUSH_FROM && ((push && !faced) || p.size > 1.28 * usual) => Wave::Firing { since: now },
                Some((p, push)) => Wave::Charging { since, usual: usual + (p.size - usual) * 0.08, faced: faced || (push && now - since < PUSH_FROM) },
                None => Wave::Charging { since, usual, faced },
            },
            Wave::Firing { since } if now - since >= BLAST => {
                self.after_blast = now + AFTER_BLAST;
                Wave::Idle
            }
            same => same,
        };
    }

    /// The gun: gathers at the fingertip, and fires when the thumb comes down.
    fn see_gun(&mut self, found: Option<&Hand>, hands: &[Hand], space: Space, now: f64, gap: f64, dt: f32) {
        let was = self.gun.on;
        self.gun.see(found.map(|h| space.place(h)), self.gun.under(hands, space), now, HOLD, gap, dt);
        if !was && self.gun.on {
            (self.loading, self.cocked, self.thumb, self.high) = (now, false, 0.0, 0.0);
            self.rest = self.aim;
        }
        if let Some(hand) = found {
            let ease = if was { 1.0 - (-dt * 30.0).exp() } else { 1.0 };
            self.thumb += (thumb_up(hand) - self.thumb) * ease;
            let to = aim(hand);
            self.aim = [0, 1, 2].map(|i| self.aim[i] + (to[i] - self.aim[i]) * ease);
        }
        self.high = self.high.max(self.thumb);
        self.cocked |= self.gun.on && self.thumb > 0.4 && now - self.loading >= RELOAD;
        let charge = gathered(now - self.loading);
        // The thumb comes down, or a full gun is jerked up as if it kicked.
        let kicked = charge >= 1.0 && self.rest[1] - self.aim[1] > KICK;
        if self.gun.on && found.is_some() && self.cocked && (self.thumb < dropped(self.high) || kicked) {
            let aim = if kicked { self.rest } else { self.aim };
            let (at, radius) = muzzle(&self.gun.follow.place, aim, charge);
            self.shots.push(Shot { from: at, aim, radius, charge, born: now });
            (self.loading, self.cocked, self.high) = (now, false, 0.0);
        }
        let k = 1.0 - (-dt * 5.0).exp();
        self.rest = [0, 1, 2].map(|i| self.rest[i] + (self.aim[i] - self.rest[i]) * k);
        self.shots.retain(|s| (0.0..FLIGHT).contains(&(now - s.born)));
    }

    /// Blue and red at two OK signs, which fuse where these meet. No one
    /// makes two of them, or a heart, by the way: these need no face.
    #[allow(clippy::too_many_arguments)]
    fn see_purple(&mut self, hands: &[Hand], space: Space, now: f64, on: bool, blocked: bool, dt: f32) {
        if let Some(since) = self.fused {
            // From here it goes by itself: hands this close hide each other.
            if now - since >= FUSE + RUSH || (blocked && now - since < FUSE) {
                self.fused = None;
                self.after_blast = now + AFTER_BLAST;
            } else if let ([a, b, ..], true) = (hands, now - since < FUSE)
                && dist(pinch(a), pinch(b)) < 2.0 * scale(a)
            {
                let mid = midway(Place { at: space.q(pinch(a)), ..space.place(a) }, Place { at: space.q(pinch(b)), ..space.place(b) });
                self.purple.follow.to(mid, false, dt);
            }
            return;
        }
        let kept = self.purple.on;
        let found = match hands {
            [a, b, ..] if on && now >= self.after_blast && ok_sign(a, kept) && ok_sign(b, kept) && (kept || dist(pinch(a), pinch(b)) > 1.5 * scale(a).max(scale(b))) => {
                let (p, q) = (Place { at: space.q(pinch(a)), ..space.place(a) }, Place { at: space.q(pinch(b)), ..space.place(b) });
                Some(if p.at[0] < q.at[0] { (p, q) } else { (q, p) })
            }
            _ => None,
        };
        if let Some((p, q)) = found {
            let ease = if self.purple.level > 0.0 { 1.0 - (-dt * 30.0).exp() } else { 1.0 };
            for (end, to) in self.ends.iter_mut().zip([p.at, q.at]) {
                *end = [0, 1].map(|i| end[i] + (to[i] - end[i]) * ease);
            }
        }
        self.purple.see(found.map(|(p, q)| midway(p, q)), None, now, PURPLE_HOLD, GAP, dt);
        // Near each other two hands may be lost, or tracked as one.
        let (size, between) = (self.purple.follow.place.size, dist(self.ends[0], self.ends[1]));
        if self.purple.on && !blocked && (between < 1.2 * size || (found.is_none() && hands.len() < 2 && between < 2.4 * size)) {
            self.purple.follow.place.at = [0, 1].map(|i| (self.ends[0][i] + self.ends[1][i]) / 2.0);
            let follow = std::mem::take(&mut self.purple).follow;
            self.purple.follow = follow;
            self.fused = Some(now);
        }
    }

    fn draw_purple(&self, drawn: &mut Drawn, now: f64, clock: f64, aspect: f32) {
        let place = self.purple.follow.place;
        match self.fused.map(|since| (now - since) as f32) {
            Some(age) if age < FUSE as f32 => fusing(drawn, place, self.ends, age, clock),
            Some(age) => rush(drawn, place, age - FUSE as f32, clock, aspect),
            None if self.purple.level > 0.0 => blue_and_red(drawn, self.ends, place.size, self.purple.level, clock),
            None => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn see_hearts(&mut self, hands: &[Hand], space: Space, now: f64, on: bool, blocked: bool, dt: f32) {
        let kept = self.hearts.on;
        let found = match hands {
            [a, b, ..] if on => heart(a, b, kept).map(|at| Place { at: space.q(at), ..midway(space.place(a), space.place(b)) }),
            _ => None,
        };
        self.hearts.see(found, None, now, HOLD, GAP, dt);
        if blocked {
            // They hurry off.
            self.floating.iter_mut().for_each(|h| h.born -= f64::from(dt) * 5.0);
        }
        self.floating.retain(|h| (0.0..FLOAT).contains(&(now - h.born)));
        if self.hearts.on && self.hearts.level > 0.3 && self.floating.last().is_none_or(|h| now - h.born >= NEXT_HEART) {
            let mut rng = Rng::new(((now * 60.0) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let Place { at, size, .. } = self.hearts.follow.place;
            self.floating.push(Floating { from: [at[0] + size * rng.range(-0.55, 0.55), at[1] - size * rng.range(0.0, 0.4)], size: size * rng.range(0.16, 0.42), born: now, seed: rng.unit() });
        }
    }

    fn draw_hearts(&self, sprites: &mut Vec<Sprite>, now: f64, clock: f64) {
        for h in &self.floating {
            let (age, sway) = ((now - h.born) as f32, h.seed * TAU);
            let k = age / FLOAT as f32;
            // They fan out as they rise, one after another to other sides.
            let aside = ((h.seed * 7.0).fract() - 0.5) * 0.36 * age;
            let at = [h.from[0] + aside + h.size * 0.9 * ((age * 2.4 + sway).sin() - sway.sin()), h.from[1] - age * (0.17 + 0.14 * h.seed)];
            // It pops up, floats, and thins out.
            let grown = 1.0 - (1.0 - (age / 0.3).min(1.0)).powi(3);
            sprites.push(Sprite { pos: at, size: (h.size * grown).max(1e-3), angle: 0.28 * (age * 2.4 + sway).cos(), alpha: 1.0 - ((k - 0.6) / 0.4).clamp(0.0, 1.0), phase: age * 6.0 + sway, kind: SPRITE_HEART, seed: h.seed, ..Sprite::default() });
        }
        if self.hearts.level > 0.0 {
            let (Place { at, size, .. }, level, t) = (self.hearts.follow.place, self.hearts.level, clock as f32);
            let mut rng = Rng::new(23);
            for _ in 0..12 {
                let (angle, start, pace) = (rng.range(0.0, TAU), rng.unit(), rng.range(0.5, 1.0));
                let k = (t * pace + start).fract();
                let far = size * (0.6 + 1.3 * k);
                sprites.push(glow([at[0] + angle.cos() * far, at[1] + angle.sin() * far], size * 0.07, level * (1.0 - k) * 0.9, GLOW_ROSE, start));
            }
            // With each beat its outline goes out from it.
            for late in [0.0, 0.5] {
                let k = (t * 1.05 + late).fract();
                sprites.push(Sprite { pos: at, size: size * (0.7 + 1.9 * k), alpha: level * (1.0 - k).powi(2) * 0.8, phase: 0.0, kind: SPRITE_HEART, extra: [0.0, 1.0], ..Sprite::default() });
            }
            let mut rng = Rng::new(29);
            for _ in 0..7 {
                let (start, x, y) = (rng.unit(), rng.range(-1.7, 1.7), rng.range(-1.5, 0.9));
                let beat = t * 0.9 + start;
                let (k, away) = (beat.fract(), (beat.floor() * 1.7).sin() * 0.4);
                sprites.push(glint([at[0] + (x + away) * size, at[1] + (y - away) * size], size * 0.34 * (k * PI).sin(), level * (k * PI).sin(), GLOW_ROSE));
            }
            sprites.push(Sprite { pos: at, size: size * 0.62 * level.max(0.02), alpha: level, phase: t * 6.5, kind: SPRITE_HEART, extra: [1.0, 0.0], ..Sprite::default() });
        }
    }

    fn sum_up(&self, now: f64, aspect: f32) -> Status {
        let picture = |[x, y]: [f32; 2]| [x / aspect, y];
        let mut status = Status {
            going: [self.sphere.on, self.thunder.on, matches!(self.wave, Wave::Charging { .. } | Wave::Firing { .. }), self.aura.on, self.purple.on || self.fused.is_some(), self.gun.on, self.shield.on, self.hearts.on],
            ..Status::default()
        };
        if let Wave::Charging { since, .. } = self.wave {
            status.charge = ((now - since) / CHARGE).min(1.0) as f32;
        }
        status.next = match self.wave {
            // Shown with made-up hands: there is nothing for theirs to do.
            _ if self.demo.is_some() => None,
            Wave::Charging { .. } if status.charge > 0.25 => Some("Push toward the camera"),
            Wave::Charging { .. } => Some("Gathering\u{2026}"),
            _ if self.purple.on => Some("Bring your hands together"),
            _ if !self.gun.on => None,
            _ if self.cocked => Some("Drop your thumb to fire"),
            // Its thumb may be up already: then it only has to load.
            _ if now - self.loading < RELOAD => Some("Loading\u{2026}"),
            _ => Some("Lift your thumb"),
        };
        let waiting = match self.wave {
            Wave::Arming { since } => Some((Power::Wave, ((now - since) / CUP_HOLD) as f32, picture(self.wave_at.place.at))),
            _ => None,
        };
        let one = |a: &Anchor, power, hold| a.arming(now, hold).map(|k| (power, k, picture(a.follow.place.at)));
        let anchors = [(&self.sphere, Power::Sphere, HOLD), (&self.thunder, Power::Thunder, HOLD), (&self.aura, Power::Aura, AURA_HOLD), (&self.purple, Power::Purple, PURPLE_HOLD), (&self.gun, Power::Gun, HOLD), (&self.shield, Power::Shield, HOLD), (&self.hearts, Power::Hearts, HOLD)];
        status.arming = waiting.or_else(|| anchors.into_iter().find_map(|(a, power, hold)| one(a, power, hold)));
        status
    }
}

fn midway(a: Place, b: Place) -> Place {
    Place { at: [0, 1].map(|i| (a.at[i] + b.at[i]) / 2.0), size: (a.size + b.size) / 2.0, id: a.id ^ b.id, ..a }
}

/// Hands for showing a power with no one's in view, `t` seconds in.
pub(crate) fn demo_hands(power: Power, t: f64, frame: (u32, u32)) -> Vec<Hand> {
    let (w, h) = (frame.0 as f32, frame.1 as f32);
    let size = h * 0.11;
    // Beside the head, on the side the preview mirrors to the right.
    let (x, y) = (w * 0.28, h * 0.7);
    // It moves a little, to show that it follows.
    let (sway, bob) = ((t as f32 * 1.6).sin() * w * 0.03, (t as f32 * 2.3).sin() * h * 0.02);
    match power {
        Power::Sphere => vec![poses::hand(Pose::Open, Held { flat: true, ..Held::at([x + sway, y + bob], size) })],
        Power::Thunder => vec![poses::hand(Pose::Open, Held { turn: std::f32::consts::PI, ..Held::at([x + sway, y - size + bob], size) })],
        Power::Wave => {
            // Cup, gather, push.
            let near = 1.0 + 0.5 * ((t as f32 - 1.9) / 0.15).clamp(0.0, 1.0);
            let cup = |side: f32, flipped| poses::hand(Pose::Cup, Held { turn: side * 1.0, flipped, ..Held::at([w * 0.5 + side * size * 0.3 * near, h * 0.75], size * near) });
            vec![cup(-1.0, false), cup(1.0, true)]
        }
        Power::Purple => {
            // Apart, then together.
            let near = ((t as f32 - 1.1) / 0.4).clamp(0.0, 1.0);
            let off = w * 0.25 * (1.0 - near * near * (3.0 - 2.0 * near)) + size * 0.75;
            [(-1.0, false), (1.0, true)].into_iter().map(|(side, flipped)| poses::hand(Pose::Ok, Held { flipped, ..Held::at([w * 0.5 + side * off, h * 0.8 + bob], size) })).collect()
        }
        Power::Gun => {
            let down = (1.7..2.0).contains(&t) || t > 3.75;
            vec![poses::hand(if down { Pose::Fired } else { Pose::Gun }, Held { turn: 1.2, flipped: true, ..Held::at([x - size + sway * 0.3, y + bob], size) })]
        }
        Power::Shield => vec![poses::hand(Pose::Horns, Held::at([x + sway, y + bob], size))],
        Power::Hearts => [(-1.0, false), (1.0, true)].into_iter().map(|(side, flipped)| poses::hand(Pose::Heart, Held { flipped, ..Held::at([w * 0.5 + sway * 0.5 + side * size * 1.25, h * 0.82 + bob * 0.5], size) })).collect(),
        Power::Aura => [(-1.0, false), (1.0, true)].into_iter().map(|(side, flipped)| poses::hand(Pose::Fist, Held { flipped, ..Held::at([w * 0.5 + side * w * 0.27, h * 0.85], size) })).collect(),
    }
}

/// A sprite of an arc from `a` to `b`.
fn arc(a: [f32; 2], b: [f32; 2], seed: f32, alpha: f32) -> Sprite {
    let d = [b[0] - a[0], b[1] - a[1]];
    Sprite {
        pos: [a[0] + d[0] / 2.0, a[1] + d[1] / 2.0],
        size: (d[0].hypot(d[1]) / 2.0).max(1e-3),
        angle: d[0].atan2(-d[1]),
        alpha,
        kind: SPRITE_ARC,
        seed,
        ..Sprite::default()
    }
}

fn orb(at: [f32; 2], radius: f32, palette: f32, alpha: f32, now: f64) -> Sprite {
    // Lightning is held in the fingers, not behind them.
    let behind = if palette == ORB_THUNDER { 0.0 } else { 1.0 };
    Sprite { pos: at, size: (radius / ORB_R).max(1e-3), alpha, phase: now as f32, kind: SPRITE_ORB, seed: 0.3 + palette * 0.2, extra: [palette, behind], ..Sprite::default() }
}

/// A blue or gold speck of light.
fn speck(at: [f32; 2], size: f32, alpha: f32, gold: bool, seed: f32) -> Sprite {
    glow(at, size, alpha, if gold { 0.95 } else { GLOW_BLUE }, seed)
}

/// A speck of light, of an ember's heat or a `GLOW_*` colour.
fn glow(at: [f32; 2], size: f32, alpha: f32, colour: f32, seed: f32) -> Sprite {
    Sprite { pos: at, size: size.max(1e-4), alpha: alpha.clamp(0.0, 1.0), kind: SPRITE_EMBER, seed, extra: [colour, 0.0], ..Sprite::default() }
}

/// A streak of light from `a` to its head at `b`.
fn streak(a: [f32; 2], b: [f32; 2], long: f32, alpha: f32, colour: f32) -> Sprite {
    Sprite { kind: SPRITE_SPARK, extra: [colour, long], ..arc(a, b, 0.5, alpha.clamp(0.0, 1.0)) }
}

/// How far off the palm the middle of its ball is, in palm lengths.
const OFF_PALM: f32 = 0.82;

/// The bones of a hand's fingers, for those that reach in front of a ball
/// whose middle is `ball` palm lengths behind the middle of the palm.
fn fingers(bones: &mut Vec<Bone>, p: &Place, ball: f32) {
    // Not all at once, as depth from one camera is only roughly right.
    let front = |i: usize| {
        let k = ((ball - p.depth[i] - 0.1) / 0.35).clamp(0.0, 1.0);
        k * k * (3.0 - 2.0 * k)
    };
    for first in [1, joint::INDEX_MCP, joint::MIDDLE_MCP, joint::RING_MCP, joint::PINKY_MCP] {
        for i in first..first + 3 {
            let front = [front(i), front(i + 1)];
            if front != [0.0; 2] {
                bones.push(Bone { from: p.joints[i], to: p.joints[i + 1], radius: p.size * if first == 1 { 0.125 } else { 0.105 }, front, pad: 0.0 });
            }
        }
    }
}

/// A ball of wound-up wind over the palm: it is spun up out of the air in the
/// first moments, `age` being for how long it has been there, and then holds,
/// the room dimmed by it and the air streaming round.
fn sphere(drawn: &mut Drawn, a: &Anchor, age: f32, now: f64) {
    let place = &a.follow.place;
    fingers(&mut drawn.fingers, place, place.palm[2] * OFF_PALM);
    let t = now as f32;
    let formed = smooth(age / 0.7);
    let grow = (1.0 - (1.0 - a.level).powi(3)) * (0.4 + 0.6 * formed + 0.14 * ((age - 0.55) / 0.3 * PI).clamp(0.0, PI).sin());
    let radius = place.size * 0.8 * grow * (1.0 + 0.035 * (t * 29.0).sin());
    let at = [0, 1].map(|i| place.at[i] + place.palm[i] * place.size * OFF_PALM);
    drawn.view.gloom = drawn.view.gloom.max(0.5 * a.level * formed);
    drawn.bend(at, radius * 2.6, 0.25 * a.level);
    let sprites = &mut drawn.sprites;
    sprites.push(orb(at, radius, ORB_SPHERE, a.level, now));
    // Light tears round it on every slant, each with its tail behind it.
    let mut rng = Rng::new(41);
    for _ in 0..12 {
        let (start, speed, tilt, out) = (rng.range(0.0, TAU), rng.range(6.0, 12.0), rng.range(0.2, 0.9), rng.range(1.1, 1.75));
        let (s, c) = rng.range(0.0, PI).sin_cos();
        let on = |angle: f32| {
            let (x, y) = (angle.cos() * radius * out, angle.sin() * radius * out * tilt);
            [at[0] + c * x - s * y, at[1] + s * x + c * y]
        };
        for step in 0..4 {
            let head = start + speed * t - step as f32 * 0.2;
            sprites.push(streak(on(head - 0.24), on(head), 2.2, a.level * (1.0 - step as f32 * 0.25), GLOW_BLUE));
        }
    }
    // The air is wound in, hardest as it forms.
    let mut rng = Rng::new(43);
    for i in 0..26 {
        let (angle, pace, start, far) = (rng.range(0.0, TAU), rng.range(1.0, 2.0), rng.unit(), rng.range(2.2, 3.8));
        let k = (t * pace + start).fract();
        let on = |k: f32| {
            let (d, angle) = (place.size * (0.7 + (far - 0.7) * (1.0 - k * k)), angle + 2.6 * k);
            [at[0] + angle.cos() * d, at[1] + angle.sin() * d]
        };
        if i < 26 - (14.0 * formed) as usize {
            sprites.push(Sprite { seed: start, ..streak(on((k - 0.12).max(0.0)), on(k), 9.0, a.level * k * (1.0 - 0.35 * formed), GLOW_BLUE) });
        }
    }
    // It throws off a ring of air and glints as it is done.
    let k = (age - 0.55) / 0.5;
    if (0.0..1.0).contains(&k) {
        sprites.push(Sprite { pos: at, size: radius * (1.2 + 3.0 * (1.0 - (1.0 - k).powi(3))), alpha: a.level * (1.0 - k).powi(2), kind: SPRITE_RING, extra: [GLOW_BLUE, 1.0], ..Sprite::default() });
        sprites.push(glint(at, place.size * 2.6 * (k * PI).sin(), a.level * (1.0 - k), GLOW_BLUE));
    }
}

/// Lightning from the palm out along every finger, up the arm and off into the
/// air, in a room gone dark round it.
fn thunder(drawn: &mut Drawn, a: &Anchor, age: f32, now: f64) {
    let (p, t) = (a.follow.place, now as f32);
    let tips = p.tips();
    drawn.view.gloom = drawn.view.gloom.max(0.62 * a.level * smooth(age / 0.4));
    let sprites = &mut drawn.sprites;
    // New arcs a dozen times a second.
    let beat = (now * 14.0) as u64;
    let mut rng = Rng::new(beat.wrapping_mul(0x9e37_79b9) + 3);
    for tip in &tips[1..] {
        let past = [0, 1].map(|i| p.at[i] + (tip[i] - p.at[i]) * rng.range(1.1, 1.5));
        sprites.push(arc(p.at, past, rng.unit(), a.level));
    }
    for _ in 0..7 {
        let from = tips[(rng.next_u64() % 6) as usize];
        let angle = rng.range(0.0, TAU);
        let long = p.size * rng.range(0.6, 2.0);
        sprites.push(arc(from, [from[0] + angle.cos() * long, from[1] + angle.sin() * long], rng.unit(), a.level * rng.range(0.45, 0.9)));
    }
    // It climbs the arm.
    let wrist = p.joints[joint::WRIST];
    let arm = [wrist[0] - p.at[0], wrist[1] - p.at[1]];
    let elbow = [wrist[0] + arm[0] * 2.4, wrist[1] + arm[1] * 2.4];
    for _ in 0..3 {
        let mut jog = |q: [f32; 2]| q.map(|v| v + p.size * rng.range(-0.3, 0.3));
        let (from, to) = (jog(wrist), jog(elbow));
        sprites.push(arc(from, to, rng.unit(), a.level * 0.75));
    }
    // Great bolts, which stay a little longer.
    let mut rng = Rng::new(((now * 8.0) as u64).wrapping_mul(0x9e37_79b9) + 5);
    for _ in 0..3 {
        let (angle, long) = (rng.range(0.0, TAU), p.size * rng.range(2.4, 4.2));
        let mid = [p.at[0] + angle.cos() * long * 0.55, p.at[1] + angle.sin() * long * 0.55];
        let end = [p.at[0] + angle.cos() * long, p.at[1] + angle.sin() * long];
        sprites.push(arc(p.at, end, rng.unit(), a.level * 0.9));
        // Each forks.
        let fork = angle + rng.range(0.4, 0.8) * if rng.unit() < 0.5 { -1.0 } else { 1.0 };
        sprites.push(arc(mid, [mid[0] + fork.cos() * long * 0.4, mid[1] + fork.sin() * long * 0.4], rng.unit(), a.level * 0.6));
    }
    // Sparks burst off it and fall.
    let mut rng = Rng::new(47);
    for _ in 0..34 {
        let (start, pace, turn, fast) = (rng.unit(), rng.range(1.3, 2.6), rng.range(0.0, TAU), rng.range(1.2, 3.2));
        let along = t * pace + start;
        let k = along.fract();
        let angle = turn + along.floor() * 2.4;
        let on = |k: f32| [p.at[0] + angle.cos() * p.size * fast * k, p.at[1] + p.size * (angle.sin() * fast * k + 1.6 * k * k)];
        sprites.push(Sprite { seed: start, ..streak(on((k - 0.12).max(0.0)), on(k), 7.0, a.level * (1.0 - k), GLOW_BLUE) });
    }
    sprites.push(orb(p.at, p.size * 0.6 * a.level * (1.0 + 0.06 * (t * 37.0).sin()), ORB_THUNDER, a.level * 0.9, now));
    let burst = (1.0 - age / 0.35).max(0.0);
    sprites.push(glint(p.at, p.size * (1.5 + 2.2 * burst), a.level * (0.55 + 0.45 * burst), GLOW_BLUE));
    if burst > 0.0 {
        sprites.push(Sprite { pos: p.at, size: p.size * (0.8 + 3.6 * (1.0 - burst * burst)), alpha: a.level * burst * burst, kind: SPRITE_RING, extra: [GLOW_BLUE, 1.0], ..Sprite::default() });
    }
}

/// The wave gathering between the hands, `charge` of the way: the room goes
/// dark, its light all drawn in to the ball.
fn charging(drawn: &mut Drawn, p: Place, charge: f32, now: f64) {
    let t = now as f32;
    let radius = p.size * (0.3 + 0.8 * charge) * (1.0 + 0.05 * (t * 31.0).sin() * charge);
    let shown = (charge * 6.0).min(1.0);
    drawn.view.gloom = drawn.view.gloom.max(shown * (0.3 + 0.5 * charge));
    drawn.bend(p.at, radius * 3.0, shown * (0.25 + 0.3 * charge));
    let sprites = &mut drawn.sprites;
    sprites.push(orb(p.at, radius, ORB_WAVE, 1.0, now));
    let mut rng = Rng::new(97);
    for i in 0..44 {
        let (angle, far, pace, start) = (rng.range(0.0, TAU), rng.range(2.0, 4.6), rng.range(1.1, 2.2), rng.unit());
        let k = (t * pace + start).fract();
        let on = |k: f32| {
            let (d, angle) = (radius * 0.75 + p.size * far * (1.0 - k * k), angle + k * 1.3);
            [p.at[0] + angle.cos() * d, p.at[1] + angle.sin() * d]
        };
        if i < 12 + (32.0 * charge) as usize {
            sprites.push(Sprite { seed: start, ..streak(on((k - 0.16).max(0.0)), on(k), 9.0, k, GLOW_BLUE) });
        }
    }
    if charge > 0.45 {
        crackle(sprites, p.at, radius, 1 + (5.0 * charge) as usize, 0.0, charge - 0.2, now);
    }
    // A glint runs over it once it is full.
    let full = (1.0 - (charge - 0.93).abs() / 0.07).max(0.0);
    sprites.push(glint(p.at, radius * (1.7 + 0.8 * charge) + p.size * 1.6 * full, shown * (0.35 + 0.35 * charge + 0.3 * full), GLOW_BLUE));
}

/// The blast, out of the hands and over the whole picture, `age` seconds
/// after it went off. It shakes the picture and blows the air out in rings.
fn blast(drawn: &mut Drawn, from: Place, age: f32, clock: f64, aspect: f32) {
    let grown = 1.0 - (1.0 - (age / 0.35).min(1.0)).powi(3);
    let size = from.size * 2.0 + (1.7 - from.size * 2.0).max(0.0) * grown;
    let left = 1.0 - smooth((age / BLAST as f32 - 0.6) / 0.4);
    drawn.view.gloom = 0.8 * left;
    let shake = 0.013 * left * (-age * 1.6).exp();
    drawn.view.jolt = [shake * (age * 47.0).sin(), shake * (age * 39.0).cos()];
    drawn.bend(from.at, 0.75 * grown, -0.45 * left);
    let sprites = &mut drawn.sprites;
    sprites.push(Sprite { pos: from.at, size, alpha: 1.0, phase: clock as f32, kind: SPRITE_BEAM, seed: 0.4, extra: [age / BLAST as f32, 0.0], ..Sprite::default() });
    for born in [0.0, 0.16, 0.36] {
        let k = (age - born) / 0.6;
        if (0.0..1.0).contains(&k) {
            sprites.push(Sprite { pos: from.at, size: from.size + 1.5 * (1.0 - (1.0 - k).powi(2)), alpha: (1.0 - k).powi(2), kind: SPRITE_RING, extra: [GLOW_BLUE, 1.0], ..Sprite::default() });
        }
    }
    // Light tears past the camera.
    let mut rng = Rng::new(101);
    for _ in 0..46 {
        let (angle, pace, start) = (rng.range(0.0, TAU), rng.range(1.4, 2.8), rng.unit());
        let k = (age * pace + start).fract();
        let on = |k: f32| {
            let d = from.size + aspect * 0.75 * k * k;
            [from.at[0] + angle.cos() * d, from.at[1] + angle.sin() * d]
        };
        sprites.push(Sprite { seed: start, ..streak(on((k - 0.12).max(0.0)), on(k), 11.0, left * (k * 3.0).min(1.0) * (1.0 - k * k) * grown, GLOW_BLUE) });
    }
    if age < 0.3 {
        sprites.push(glint(from.at, from.size * (3.0 + 14.0 * age), 1.0 - age / 0.3, GLOW_BLUE));
    }
    // One flash as it goes off, never more.
    drawn.flash = 0.45 * (-age * 7.0).exp() * (age / 0.05).min(1.0);
}

/// Eases from 0 to 1 as `x` does.
fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Blue, or red at `red` 1, `radius` across to its edge.
fn lapse(at: [f32; 2], radius: f32, red: f32, alpha: f32, now: f64) -> Sprite {
    Sprite { pos: at, size: (radius / LAPSE_R).max(1e-3), alpha, phase: now as f32, kind: SPRITE_LAPSE, seed: 0.2 + 0.5 * red, extra: [red, 0.0], ..Sprite::default() }
}

/// Purple's sphere: see `SPRITE_HOLLOW`.
fn hollow(at: [f32; 2], radius: f32, rush: f32, thin: f32, now: f64) -> Sprite {
    Sprite { pos: at, size: (radius / HOLLOW_R).max(1e-3), alpha: 1.0, phase: now as f32, kind: SPRITE_HOLLOW, seed: 0.37, extra: [rush, thin], ..Sprite::default() }
}

fn glint(at: [f32; 2], size: f32, alpha: f32, colour: f32) -> Sprite {
    Sprite { pos: at, size: size.max(1e-3), alpha: alpha.clamp(0.0, 1.0), kind: SPRITE_GLINT, extra: [colour, 0.0], ..Sprite::default() }
}

/// Arcs jumping `count` at a time from a ball's edge, a dozen times a second.
fn crackle(sprites: &mut Vec<Sprite>, at: [f32; 2], radius: f32, count: usize, violet: f32, alpha: f32, now: f64) {
    let mut rng = Rng::new((now * 14.0) as u64 + 89);
    for _ in 0..count {
        let (angle, turn, long) = (rng.range(0.0, TAU), rng.range(-0.5, 0.5), rng.range(1.4, 2.1));
        let on = |angle: f32, far: f32| [at[0] + angle.cos() * radius * far, at[1] + angle.sin() * radius * far];
        sprites.push(Sprite { extra: [violet, 0.0], ..arc(on(angle, 0.8), on(angle + turn, long), rng.unit(), alpha) });
    }
}

/// Blue at one hand, which draws light and the picture in, and red at the
/// other, which throws them off, `size` being a palm's length. The room goes
/// dark round them.
fn blue_and_red(drawn: &mut Drawn, ends: [[f32; 2]; 2], size: f32, level: f32, now: f64) {
    let t = now as f32;
    let between = dist(ends[0], ends[1]);
    // They feel each other as they near.
    let near = ((4.5 - between / size.max(1e-6)) / 3.0).clamp(0.0, 1.0);
    let grow = 1.0 - (1.0 - level).powi(3);
    drawn.view.gloom = level * (0.6 + 0.15 * near);
    for (i, (at, colour)) in [(ends[0], GLOW_BLUE), (ends[1], GLOW_RED)].into_iter().enumerate() {
        let inward = i == 0;
        let radius = size * (0.48 + 0.08 * near) * grow * (1.0 + 0.04 * (t * 27.0 + i as f32).sin());
        drawn.bend(at, radius * 3.2, level * if inward { 0.55 } else { -0.4 });
        drawn.sprites.push(lapse(at, radius, i as f32, level, now));
        let mut rng = Rng::new(61 + i as u64);
        for _ in 0..18 {
            let (angle, pace, start) = (rng.range(0.0, TAU), rng.range(0.9, 1.9), rng.unit());
            let k = (t * pace + start).fract();
            // Streaks that wind in to blue, and fly straight off red.
            let on = |k: f32| {
                let far = radius * if inward { 3.6 - 2.7 * k * k } else { 1.0 + 2.8 * k };
                let angle = angle + if inward { 2.2 * k } else { 0.15 * k };
                [at[0] + angle.cos() * far, at[1] + angle.sin() * far]
            };
            drawn.sprites.push(Sprite { seed: start, ..streak(on((k - 0.13).max(0.0)), on(k), 9.0, level * if inward { k } else { 1.0 - k }, colour) });
        }
    }
    if near > 0.1 {
        let mut rng = Rng::new((now * 14.0) as u64 + 71);
        for _ in 0..3 {
            let mut jog = |p: [f32; 2]| p.map(|v| v + size * rng.range(-0.25, 0.25));
            let (a, b) = (jog(ends[0]), jog(ends[1]));
            drawn.sprites.push(Sprite { extra: [1.0, 0.0], ..arc(a, b, rng.unit(), near * level * 0.9) });
        }
    }
}

/// `age` seconds after blue and red met: they wind round each other into one
/// point, all goes dark and still, and purple is there.
fn fusing(drawn: &mut Drawn, p: Place, ends: [[f32; 2]; 2], age: f32, now: f64) {
    let (wind, still) = (WIND as f32, STILL as f32);
    if age < wind {
        let k = age / wind;
        drawn.view.gloom = 0.75 + 0.2 * k;
        let radius = p.size * 0.56 * (1.0 - 0.6 * k * k);
        for (i, end) in ends.into_iter().enumerate() {
            let at = |k: f32| {
                let k = k.clamp(0.0, 1.0);
                let (dx, dy) = (end[0] - p.at[0], end[1] - p.at[1]);
                // Not from nothing, if the hands met already.
                let far = dx.hypot(dy).max(p.size * 0.55) * (1.0 + 0.5 * (k * PI).sin()) * (1.0 - k * k);
                let angle = dy.atan2(dx) + 1.6 * TAU * k * k;
                [p.at[0] + angle.cos() * far, p.at[1] + angle.sin() * far]
            };
            // The path it came along still glows.
            let colour = [GLOW_BLUE, GLOW_RED][i];
            for step in 0..9 {
                let back = step as f32 * 0.022;
                if back < k {
                    drawn.sprites.push(Sprite { alpha: 0.8 * (1.0 - step as f32 / 9.0), ..streak(at(k - back - 0.03), at(k - back), 2.6, 1.0, colour) });
                }
            }
            drawn.sprites.push(lapse(at(k), radius, i as f32, 1.0, now));
        }
        drawn.bend(p.at, p.size * 2.6, 0.5 * k);
        crackle(&mut drawn.sprites, p.at, p.size * 0.5, 1 + (4.0 * k) as usize, 1.0, 0.3 + 0.6 * k, now);
    } else if age < wind + still {
        // One point of light in the dark, that all but goes out.
        let k = (age - wind) / still;
        drawn.view.gloom = 0.95 + 0.04 * smooth(k * 3.0);
        drawn.bend(p.at, p.size * 2.6, 0.5 * (1.0 - k));
        drawn.sprites.push(glint(p.at, p.size * (0.9 - 0.65 * smooth(k * 1.4)), 1.0, GLOW_VIOLET));
    } else {
        let since = age - wind - still;
        let k = (since / (FUSE as f32 - wind - still)).min(1.0);
        // It snaps to its size, a little past it, and swells on.
        let snap = (since / 0.1).min(1.0);
        let radius = p.size * (0.95 * snap + 0.3 * (since * 5.0).min(PI).sin() * (1.0 - k) + 0.35 * k * k);
        drawn.view.gloom = 0.99 - 0.17 * smooth(since / 0.3);
        // The one flash, as it is born.
        drawn.flash = 0.4 * (-since * 9.0).exp() * (since / 0.03).min(1.0);
        drawn.bend(p.at, radius * 1.9, 0.4);
        let sprites = &mut drawn.sprites;
        // The air it threw off.
        if since < 0.4 {
            sprites.push(Sprite { pos: p.at, size: p.size * (1.0 + 14.0 * since), alpha: (1.0 - since / 0.4).powi(2), kind: SPRITE_RING, extra: [GLOW_VIOLET, 1.0], ..Sprite::default() });
        }
        sprites.push(hollow(p.at, radius, 0.35 * k * k, 0.0, now));
        crackle(sprites, p.at, radius, 6, 1.0, 0.95, now);
        let mut rng = Rng::new(83);
        for i in 0..30 {
            let (start, pace, far, lean) = (rng.unit(), rng.range(1.2, 2.2), rng.range(1.9, 3.4), rng.range(0.0, TAU));
            let f = (now as f32 * pace + start).fract();
            let on = |f: f32| {
                let (d, angle) = (radius * (far - (far - 0.95) * f * f), lean + 1.8 * f);
                [p.at[0] + angle.cos() * d, p.at[1] + angle.sin() * d]
            };
            // The last of blue and red go in too.
            let colour = if i % 5 == 0 { [GLOW_BLUE, GLOW_RED][i / 5 % 2] } else { GLOW_VIOLET };
            sprites.push(streak(on((f - 0.12).max(0.0)), on(f), 9.0, f, colour));
        }
    }
}

/// Purple comes at the camera until nothing is left but its dark inside,
/// `age` seconds after it went, and wears away.
fn rush(drawn: &mut Drawn, p: Place, age: f32, clock: f64, aspect: f32) {
    let k = (age / 0.6).min(1.0);
    let from = p.size * 1.3;
    // As a ball flying at steady speed grows: slowly, then all at once.
    let radius = from / (1.0 - k * k * (1.0 - from / 2.6)) + 0.5 * (age - 0.6).max(0.0);
    let to = smooth(k);
    let at = [p.at[0] + (aspect / 2.0 - p.at[0]) * to, p.at[1] + (0.5 - p.at[1]) * to];
    let thin = ((age - 0.85) / (RUSH as f32 - 0.85)).clamp(0.0, 1.0);
    drawn.view.gloom = 0.82 * (1.0 - smooth(thin * 1.6));
    let rumble = 0.012 * k * (1.0 - smooth((age - 0.5) / 0.5));
    drawn.view.jolt = [rumble * (age * 47.0).sin(), rumble * (age * 39.0).cos()];
    if radius < 1.2 {
        drawn.bend(at, radius * 1.8, 0.4);
        crackle(&mut drawn.sprites, at, radius, 7, 1.0, 0.95, clock);
    }
    drawn.sprites.push(hollow(at, radius, 0.35 + 0.65 * k, thin, clock));
    // What is left drifts off.
    if thin > 0.0 {
        let mut rng = Rng::new(113);
        for _ in 0..40 {
            let (x, y, seed) = (rng.range(0.0, aspect), rng.range(0.0, 1.0), rng.unit());
            let rise = thin * rng.range(0.05, 0.25);
            drawn.sprites.push(glow([x, y - rise], rng.range(0.008, 0.022), (thin * 5.0).min(1.0) * (1.0 - thin) * 1.2, GLOW_VIOLET, seed));
        }
    }
}

/// How much is gathered `for_` seconds in: 1 a full ball, and up to 2 as it
/// swells.
fn gathered(for_: f64) -> f32 {
    ((for_ / LOAD).clamp(0.0, 1.0) + ((for_ - LOAD) / SWELL).clamp(0.0, 1.0)) as f32
}

/// Where the ball at the gun's fingertip is, and its radius.
fn muzzle(p: &Place, aim: [f32; 3], charge: f32) -> ([f32; 2], f32) {
    let radius = p.size * (0.13 + 0.25 * charge.min(1.0) + 0.42 * (charge - 1.0).max(0.0));
    let tip = p.joints[joint::INDEX_TIP];
    ([0, 1].map(|i| tip[i] + aim[i] * radius * 0.8), radius)
}

/// Spirit energy: see `SPRITE_SPIRIT`. `angle` is the way it flies.
fn spirit(at: [f32; 2], radius: f32, angle: f32, tail: f32, alpha: f32, now: f64) -> Sprite {
    Sprite { pos: at, size: (radius / SPIRIT_R).max(1e-3), angle, alpha, phase: now as f32, kind: SPRITE_SPIRIT, seed: 0.61, extra: [tail, 0.0], ..Sprite::default() }
}

/// Energy gathering at the fingertip: lines of light race in to it, more of
/// it winds up along the hand, and a glint runs over it once it is full.
fn loading(drawn: &mut Drawn, a: &Anchor, aim: [f32; 3], charge: f32, now: f64) {
    let (p, t) = (&a.follow.place, now as f32);
    let (at, radius) = muzzle(p, aim, charge);
    let (full, more) = (charge.min(1.0), (charge - 1.0).max(0.0));
    drawn.view.gloom = drawn.view.gloom.max(a.level * (0.45 * full + 0.25 * more));
    drawn.bend(at, radius * 3.0, 0.25 * a.level * full);
    let sprites = &mut drawn.sprites;
    // The finger itself glows, more toward its tip.
    for (wide, k) in [(2.2, 0.35), (4.5, 0.6)] {
        sprites.push(streak(p.joints[joint::INDEX_MCP], at, wide, a.level * k * full, GLOW_BLUE));
    }
    // Round the hand and off along the finger.
    let (wrist, tip) = (p.joints[joint::WRIST], p.joints[joint::INDEX_TIP]);
    let along = [tip[0] - wrist[0], tip[1] - wrist[1]];
    let long = along[0].hypot(along[1]).max(1e-6);
    let across = [-along[1] / long, along[0] / long];
    let mut rng = Rng::new(59);
    for _ in 0..(6.0 + 6.0 * more) as usize {
        let (start, pace, seed) = (rng.unit(), rng.range(0.7, 1.1), rng.unit());
        let k = (t * pace + start).fract();
        let on = |k: f32| {
            let side = (k * 2.2 * TAU + start * TAU).sin() * p.size * 0.62 * (1.0 - 0.85 * k);
            [0, 1].map(|i| wrist[i] + along[i] * k + across[i] * side)
        };
        for step in 0..4 {
            let k = k - step as f32 * 0.04;
            if k > 0.05 {
                sprites.push(Sprite { seed, ..streak(on(k - 0.05), on(k + 0.01), 2.2, a.level * full * (1.0 - step as f32 * 0.24) * (k * 5.0).min(1.0), GLOW_BLUE) });
            }
        }
    }
    // Straight lines from all round, as if the air were drawn in.
    let mut rng = Rng::new(53);
    for i in 0..26 {
        let (angle, pace, start, far) = (rng.range(0.0, TAU), rng.range(1.5, 2.8), rng.unit(), rng.range(1.3, 2.6));
        let k = (t * pace + start).fract();
        let on = |k: f32| {
            let d = radius * 0.8 + p.size * far * (1.0 + 0.5 * more) * (1.0 - k * k);
            [at[0] + angle.cos() * d, at[1] + angle.sin() * d]
        };
        if i < 14 + (12.0 * more) as usize {
            sprites.push(Sprite { seed: start, ..streak(on((k - 0.3).max(0.0)), on(k), 9.0, a.level * (k * 1.8).min(1.0), GLOW_BLUE) });
        }
    }
    sprites.push(spirit(at, radius * (1.0 + 0.05 * (t * 33.0).sin()), aim[0].atan2(-aim[1]), 0.0, a.level, now));
    if more > 0.0 {
        crackle(sprites, at, radius, 1 + (3.0 * more) as usize, 0.0, a.level * (0.4 + 0.5 * more), now);
    }
    // It twinkles as it starts, and as it fills.
    let twinkle = (1.0 - (full - 0.12).abs() / 0.12).max(1.0 - (charge - 1.06).abs() / 0.1).max(0.0);
    sprites.push(glint(at, radius * 2.0 + p.size * 1.5 * twinkle, a.level * (0.3 + 0.7 * twinkle), GLOW_BLUE));
}

/// A shot, `age` seconds out: a ball of light with its flame behind it, off
/// out of the picture, and growing if it comes at the camera. It bursts off
/// the fingertip, blows rings into the air and shakes the picture.
fn fly(drawn: &mut Drawn, shot: &Shot, age: f32, now: f64) {
    let near = 1.0 + 6.0 * (-shot.aim[2]).max(0.0) * age;
    let along = |t: f32| [0, 1].map(|i| shot.from[i] + shot.aim[i] * SHOT * t.max(0.0));
    let (at, radius) = (along(age), shot.radius * (1.0 + 0.8 * (age / 0.08).min(1.0)) * near);
    let alpha = 1.0 - ((age / FLIGHT as f32 - 0.75) / 0.25).clamp(0.0, 1.0);
    let angle = shot.aim[0].atan2(-shot.aim[1]);
    // How much of its flight is across the picture, not into it.
    let across = shot.aim[0].hypot(shot.aim[1]);
    if age < SHAKE {
        let kick = 0.011 * shot.charge.max(0.4) * (-age * 9.0).exp();
        let (back, side) = (kick * (age * 50.0).cos(), 0.4 * kick * (age * 63.0).sin());
        drawn.view.jolt = [shot.aim[0] * back - shot.aim[1] * side, shot.aim[1] * back + shot.aim[0] * side];
    }
    drawn.view.gloom = drawn.view.gloom.max(0.7 * alpha * (shot.charge / 2.0));
    drawn.bend(at, radius * 2.6, -0.35 * alpha);
    let sprites = &mut drawn.sprites;
    // The air parts round its path.
    for (i, born) in [0.0, 0.07, 0.15].into_iter().enumerate() {
        let k = (age - born) / 0.4;
        if (0.0..1.0).contains(&k) {
            let size = shot.radius * (1.6 + 5.0 * (1.0 - (1.0 - k).powi(3))) * (1.0 - 0.18 * i as f32);
            sprites.push(Sprite { pos: along(born), size, angle, alpha: (1.0 - k).powi(2), kind: SPRITE_RING, extra: [GLOW_BLUE, (1.0 - across).clamp(0.28, 1.0)], ..Sprite::default() });
        }
    }
    // What flew off the fingertip as it went.
    let mut rng = Rng::new((shot.born * 1000.0) as u64);
    let away = shot.aim[1].atan2(shot.aim[0]);
    for i in 0..34 {
        // Most go along with it, some straight out to the sides.
        let wide = if i % 3 == 0 { PI } else { 0.7 };
        let (turn, fast, seed) = (away + rng.range(-wide, wide), rng.range(0.3, 1.3), rng.unit());
        let k = age / rng.range(0.2, 0.5);
        if k < 1.0 {
            let d = fast * age * (1.0 - 0.5 * k) + shot.radius * 0.5;
            let on = |d: f32| [shot.from[0] + turn.cos() * d, shot.from[1] + turn.sin() * d];
            sprites.push(Sprite { seed, ..streak(on((d - 0.09 * fast).max(0.0)), on(d), 10.0, 1.0 - k, GLOW_BLUE) });
        }
    }
    if age < 0.22 {
        sprites.push(glint(shot.from, shot.radius * (4.0 + 26.0 * age), 1.0 - age / 0.22, GLOW_BLUE));
    }
    let tail = (across * age / 0.12).min(1.0);
    // Its middle sits ahead of the sprite's, to leave room for the tail.
    let size = radius / SPIRIT_R;
    let mid = [at[0] - angle.sin() * 0.55 * tail * size, at[1] + angle.cos() * 0.55 * tail * size];
    if tail > 0.5 {
        sprites.push(streak(along(age - 0.3), at, (dist(along(age - 0.3), at) / radius).max(1.0) * 1.6, alpha * 0.8, GLOW_BLUE));
    }
    sprites.push(spirit(mid, radius, angle, tail, alpha, now));
}

/// The shield before a hand, `open` of the way drawn, tipped as the hand is,
/// with sparks thrown off its rim and a smaller ring of it round the wrist.
fn shield(drawn: &mut Drawn, a: &Anchor, open: f32, now: f64) {
    let (p, t) = (&a.follow.place, now as f32);
    let size = p.size * 2.3;
    let shown = open * a.level;
    // Edge on it would not show, so it tips only part of the way.
    let tip = 0.55 * (p.palm[0].hypot(p.palm[1]) - 0.25).clamp(0.0, 1.0);
    let lean = p.palm[0].atan2(-p.palm[1]);
    // The air shimmers behind it.
    drawn.bend(p.at, size * 0.9, -0.07 * shown);
    drawn.view.gloom = drawn.view.gloom.max(0.38 * shown);
    let sprites = &mut drawn.sprites;
    let wrist = p.joints[joint::WRIST];
    let arm = [wrist[0] - p.at[0], wrist[1] - p.at[1]];
    let cuff = [wrist[0] + arm[0] * 0.5, wrist[1] + arm[1] * 0.5];
    sprites.push(Sprite { pos: cuff, size: p.size * 0.95, angle: arm[0].atan2(-arm[1]), alpha: a.level * 0.9, phase: -1.7 * t, kind: SPRITE_MANDALA, extra: [((open - 0.35) / 0.65).clamp(0.0, 1.0) * a.level, 0.68], ..Sprite::default() });
    sprites.push(Sprite { pos: p.at, size, angle: lean, alpha: a.level, phase: t, kind: SPRITE_MANDALA, extra: [shown, tip], ..Sprite::default() });
    let rim = size * 0.95 * (1.0 - (1.0 - shown).powi(3));
    let (ls, lc) = lean.sin_cos();
    // From the shield's own plane to the picture.
    let on_it = |x: f32, y: f32| {
        let y = y * (1.0 - tip);
        [p.at[0] + lc * x + ls * y, p.at[1] + ls * x - lc * y]
    };
    let mut rng = Rng::new(37);
    // While it is drawn the sparks pour off.
    let many = if open < 1.0 { 90 } else { 44 };
    for _ in 0..many {
        let (start, pace, turn, fast) = (rng.unit(), rng.range(1.2, 2.4), rng.range(0.0, TAU), rng.range(0.25, 0.8));
        let beat = t * pace + start;
        let k = beat.fract();
        // Each time from another place on the rim.
        let angle = turn + beat.floor() * 2.4;
        let (s, c) = angle.sin_cos();
        let on = |k: f32| {
            let (out, round) = (rim + size * 0.16 * k, size * fast * k);
            let q = on_it(c * out - s * round, s * out + c * round);
            [q[0], q[1] + size * 0.3 * k * k]
        };
        sprites.push(streak(on((k - 0.22).max(0.0)), on(k + 0.02), 6.0, a.level * open.max(0.5) * (1.0 - k), 0.75));
    }
}

/// What goes with a person's aura: it bursts out of them as it starts, `age`
/// seconds ago, and then light streams up round them and small lightning jumps
/// over it, the room dim behind.
fn powering(drawn: &mut Drawn, mask: Option<&PersonMask>, aspect: f32, age: f32, now: f64, level: f32) {
    // The box round the person.
    let mut around = [f32::MAX, f32::MAX, f32::MIN];
    if let Some(m) = mask {
        for (i, _) in m.data.iter().enumerate().filter(|&(_, &v)| v > 0.5) {
            let (x, y) = ((i % m.width) as f32 / m.width as f32 * aspect, (i / m.width) as f32 / m.height as f32);
            around = [around[0].min(x), around[1].min(y), around[2].max(x)];
        }
    }
    let [left, top, right] = if around[2] > around[0] { around } else { [aspect * 0.3, 0.25, aspect * 0.7] };
    let t = now as f32;
    drawn.view.gloom = drawn.view.gloom.max(0.5 * level);
    if age < 0.5 {
        let kick = 0.009 * level * (-age * 7.0).exp();
        drawn.view.jolt = [kick * (age * 50.0).sin(), kick * (age * 43.0).cos()];
    }
    let sprites = &mut drawn.sprites;
    let chest = [(left + right) / 2.0, top + 0.6 * (1.0 - top)];
    for born in [0.0, 0.14] {
        let k = (age - born) / 0.55;
        if (0.0..1.0).contains(&k) {
            sprites.push(Sprite { pos: chest, size: 0.2 + 0.95 * (1.0 - (1.0 - k).powi(3)), alpha: level * (1.0 - k).powi(2), kind: SPRITE_RING, extra: [GLOW_GOLD, 1.0], ..Sprite::default() });
        }
    }
    let mut rng = Rng::new(7);
    for _ in 0..55 {
        let (x, pace, start, size) = (rng.range(left - 0.1, right + 0.1), rng.range(0.6, 1.5), rng.unit(), rng.range(0.006, 0.016));
        let k = (t * pace + start).fract();
        let y = 1.02 - k * (1.02 - top + 0.12);
        let x = x + 0.02 * (t * 7.0 + start * 40.0).sin();
        sprites.push(speck([x, y], size * (1.0 - 0.5 * k), level * (1.0 - k * k), true, start));
    }
    // Lines of light, straight up and fast, most beside them.
    let mut rng = Rng::new(9);
    for i in 0..30 {
        let (side, pace, start, long) = (rng.range(-0.06, 0.2), rng.range(1.2, 2.4), rng.unit(), rng.range(0.08, 0.22));
        let x = if i % 2 == 0 { left - side } else { right + side };
        let k = (t * pace + start).fract();
        let y = 1.1 - k * (1.25 - top);
        sprites.push(Sprite { seed: start, ..streak([x, y + long], [x, y], 13.0, level * 0.8 * (1.0 - k), 0.9) });
    }
    let mut rng = Rng::new(((now * 9.0) as u64).wrapping_mul(0x9e37_79b9) + 13);
    for _ in 0..3 {
        // Along a dome over them, from hip to hip.
        let (angle, turn) = (rng.range(PI, TAU), rng.range(0.15, 0.4));
        let (wide, tall) = ((right - left) / 2.0 + 0.03, 1.0 - top);
        let mut on = |angle: f32| {
            let far = rng.range(1.06, 1.25);
            [chest[0] + angle.cos() * wide * far, 1.0 + angle.sin() * tall * far]
        };
        let (from, to) = (on(angle), on(angle + turn));
        sprites.push(arc(from, to, angle.fract(), level * 0.85));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kawarimi_vision::{FaceDetection, Handedness, Point, Sides};

    const FRAME: (u32, u32) = (1280, 720);
    const ASPECT: f32 = 16.0 / 9.0;

    fn run(p: &mut Powers, from: f64, frames: usize, hands: &[Hand]) -> Drawn {
        let mut last = Drawn::default();
        for i in 0..frames {
            last = p.update(hands, None, from + i as f64 / 30.0, Settings::default(), FRAME, ASPECT, false);
        }
        last
    }

    fn flat(x: f32) -> Hand {
        poses::hand(Pose::Open, Held { flat: true, ..Held::at([x, 500.0], 80.0) })
    }

    fn two(pose: Pose, apart: f32, size: f32, turn: f32) -> Vec<Hand> {
        [(-1.0, false), (1.0, true)].into_iter().map(|(side, flipped)| poses::hand(pose, Held { turn: side * turn, flipped, ..Held::at([640.0 + side * apart / 2.0, 520.0], size) })).collect()
    }

    fn orbs(d: &Drawn) -> Vec<[f32; 2]> {
        d.sprites.iter().filter(|s| s.kind == SPRITE_ORB).map(|s| s.pos).collect()
    }

    #[test]
    fn the_sphere_forms_over_a_flat_palm_and_follows_it() {
        let mut p = Powers::default();
        assert!(orbs(&run(&mut p, 0.0, 8, &[flat(400.0)])).is_empty(), "not held long enough");
        let at = orbs(&run(&mut p, 8.0 / 30.0, 20, &[flat(400.0)]))[0];
        assert!(p.status().going[Power::Sphere as usize]);
        assert!(!p.status().going[Power::Thunder as usize], "a hand laid flat is not one held down");
        let moved = orbs(&run(&mut p, 28.0 / 30.0, 10, &[flat(700.0)]))[0];
        assert!(moved[0] - at[0] > 0.3, "{at:?} to {moved:?}");
        // Gone soon after the hand is.
        assert!(run(&mut p, 2.0, 30, &[]).sprites.is_empty());
    }

    #[test]
    fn the_sphere_keeps_with_a_moving_hand() {
        let mut p = Powers::default();
        run(&mut p, 0.0, 30, &[flat(400.0)]);
        let ball = |d: &Drawn| orbs(d)[0][0];
        let at_rest = ball(&run(&mut p, 1.0, 1, &[flat(400.0)])) - 400.0 / 720.0;
        for i in 1..=15 {
            let x = 400.0 + 25.0 * i as f32;
            let d = run(&mut p, 1.0 + f64::from(i) / 30.0, 1, &[flat(x)]);
            assert!((ball(&d) - x / 720.0 - at_rest).abs() < 1e-3, "behind at frame {i}");
        }
        // Lost for three frames as it moves on, it glides there, not jumps.
        run(&mut p, 46.0 / 30.0, 3, &[]);
        let first = ball(&run(&mut p, 49.0 / 30.0, 1, &[flat(900.0)])) - at_rest;
        assert!(first > 780.0 / 720.0 && first < 880.0 / 720.0, "{first}");
        let then = ball(&run(&mut p, 50.0 / 30.0, 8, &[flat(900.0)])) - at_rest;
        assert!((then - 900.0 / 720.0).abs() < 2e-3, "{then}");
    }

    /// A flat hand rolled about the line to the camera by `roll`, clockwise.
    fn rolled(roll: f32) -> Hand {
        poses::hand(Pose::Open, Held { flat: true, turn: roll, ..Held::at([640.0, 500.0], 80.0) })
    }

    #[test]
    fn the_sphere_leans_with_the_palm() {
        let off = |roll: f32| {
            let mut p = Powers::default();
            let h = rolled(roll);
            let palm = palm(&h).map(|v| v / 720.0);
            let at = orbs(&run(&mut p, 0.0, 40, &[h]))[0];
            [at[0] - palm[0], at[1] - palm[1]]
        };
        let (level, right, left) = (off(0.0), off(0.7), off(-0.7));
        assert!(level[0].abs() < 1e-3 && level[1] < -0.05, "{level:?}");
        assert!(right[0] > 0.03 && right[1] < -0.03, "{right:?}");
        assert!(left[0] < -0.03 && left[1] < -0.03, "{left:?}");
    }

    #[test]
    fn the_sphere_stays_when_a_palm_is_taken_for_its_back() {
        let mut p = Powers::default();
        let up = orbs(&run(&mut p, 0.0, 30, &[flat(400.0)]))[0];
        let mut wrong = flat(400.0);
        wrong.handedness = if wrong.handedness == Handedness::Right { Handedness::Left } else { Handedness::Right };
        assert_eq!(reading(&wrong), "Palm down");
        let still = orbs(&run(&mut p, 1.0, 45, &[wrong.clone()]))[0];
        assert!(p.status().going[Power::Sphere as usize]);
        assert!(dist(up, still) < 0.01, "{up:?} to {still:?}");
        // But it does not start there.
        let mut p = Powers::default();
        assert!(run(&mut p, 0.0, 45, &[wrong]).sprites.is_empty());
    }

    #[test]
    fn a_palm_misread_out_of_a_blur_is_not_believed_but_a_real_turn_is() {
        let palm = |turned: f32| {
            let mut hand = flat(500.0);
            // Round the line its fingers point along, toward the camera.
            let (s, c) = turned.sin_cos();
            for w in &mut hand.world {
                (w.x, w.y) = (c * w.x - s * w.y, s * w.x + c * w.y);
            }
            hand
        };
        // Turned over in `frames` frames, then held so for `held` more.
        let after = |frames: usize, held: usize| {
            let mut p = Powers::default();
            run(&mut p, 0.0, 30, &[palm(0.0)]);
            for i in 0..frames + held {
                run(&mut p, 1.0 + i as f64 / 30.0, 1, &[palm(PI * ((i + 1) as f32 / frames as f32).min(1.0))]);
            }
            p.status().going[Power::Sphere as usize]
        };
        assert!(after(3, 30), "no hand turns over in a tenth of a second");
        assert!(!after(9, 15), "turned over in 0.3 s");
        assert!(!after(20, 15), "turned over slowly");
        assert!(!after(3, 105), "read as turned over for so long, it is");
    }

    #[test]
    fn the_sphere_drops_when_the_hand_turns_over() {
        let mut p = Powers::default();
        run(&mut p, 0.0, 30, &[flat(640.0)]);
        for i in 0..=30 {
            run(&mut p, 1.0 + f64::from(i) / 30.0, 1, &[rolled(PI * i as f32 / 30.0)]);
        }
        assert!(run(&mut p, 2.1, 30, &[rolled(PI)]).sprites.is_empty());
    }

    #[test]
    fn one_hand_seen_as_two_for_a_moment_keeps_the_sphere() {
        let mut p = Powers::default();
        let hand = Hand { id: 1, ..flat(640.0) };
        run(&mut p, 0.0, 30, std::slice::from_ref(&hand));
        let mut cup = two(Pose::Cup, 50.0, 80.0, 1.0);
        (cup[0].id, cup[1].id) = (1, 2);
        run(&mut p, 1.0, 1, &cup);
        assert!(matches!(p.wave, Wave::Arming { .. }));
        for i in 1..30 {
            run(&mut p, 1.0 + f64::from(i) / 30.0, 1, std::slice::from_ref(&hand));
            assert!(p.status().going[Power::Sphere as usize], "gone at frame {i}");
        }
        // Really cupped, it makes way for the wave.
        for i in 0..30 {
            run(&mut p, 2.0 + f64::from(i) / 30.0, 1, &cup);
            let going = p.status().going;
            assert!(!(going[Power::Sphere as usize] && going[Power::Wave as usize] && i > 12), "both at frame {i}");
        }
        assert!(p.status().going[Power::Wave as usize]);
    }

    #[test]
    fn far_hands_need_a_face() {
        let far = poses::hand(Pose::Open, Held { flat: true, ..Held::at([640.0, 500.0], 25.0) });
        assert!(far.size() < NEAR * 720.0, "{}", far.size());
        let mut p = Powers::default();
        assert!(run(&mut p, 0.0, 45, std::slice::from_ref(&far)).sprites.is_empty());
        p.face(1.5);
        assert!(!run(&mut p, 1.5, 20, std::slice::from_ref(&far)).sprites.is_empty());
        // Once going it needs none.
        assert!(!run(&mut p, 1.5 + 20.0 / 30.0, 60, &[far]).sprites.is_empty());
    }

    #[test]
    fn only_fingers_nearer_than_the_ball_are_in_front_of_it() {
        // Laid flat, its fingers point at the camera.
        let mut p = Powers::default();
        let d = run(&mut p, 0.0, 30, &[flat(400.0)]);
        assert!(d.fingers.len() >= 12, "{}", d.fingers.len());
        assert!(d.fingers.iter().all(|b| b.radius > 0.0 && b.front.iter().all(|f| (0.0..=1.0).contains(f))));
        // Pointing away, only the root of the thumb is.
        let mut away = flat(400.0);
        for w in &mut away.world {
            (w.x, w.z) = (-w.x, -w.z);
        }
        let mut p = Powers::default();
        let d = run(&mut p, 0.0, 30, &[away]);
        assert_eq!(orbs(&d).len(), 1);
        assert!(d.fingers.len() <= 2, "{:?}", d.fingers);
        // And none of a hand that is only made up.
        let mut p = Powers::default();
        p.demo(Power::Sphere, 0.0);
        let d = run(&mut p, 0.0, 30, &[]);
        assert!(!orbs(&d).is_empty() && d.fingers.is_empty());
    }

    #[test]
    fn palm_fist_and_which_way_up_are_read() {
        let held = Held::at([400.0, 500.0], 80.0);
        let open = poses::hand(Pose::Open, held);
        assert_eq!(reading(&open), "Open palm");
        // The same picture from the other hand shows its back.
        let mut back = open.clone();
        back.handedness = Handedness::Left;
        assert_eq!(reading(&back), "Back of hand");
        let up = poses::hand(Pose::Open, Held { flat: true, ..held });
        assert_eq!(reading(&up), "Palm up");
        let mut down = up.clone();
        down.handedness = Handedness::Left;
        assert_eq!(reading(&down), "Palm down");
        for turn in [0.0, 1.6, PI] {
            assert_eq!(reading(&poses::hand(Pose::Fist, Held { turn, ..held })), "Fist");
        }
    }

    #[test]
    fn a_hand_laid_palm_down_does_not_crackle() {
        // Hanging down in the picture, but turned flat in 3D.
        let mut h = poses::hand(Pose::Open, Held { turn: PI, ..Held::at([400.0, 300.0], 80.0) });
        let w = h.world;
        for (i, p) in h.world.iter_mut().enumerate() {
            (p.y, p.z) = (w[i].z, w[i].y);
        }
        if h.facing()[1] < 0.0 {
            h.handedness = if h.handedness == Handedness::Right { Handedness::Left } else { Handedness::Right };
        }
        assert_eq!(reading(&h), "Palm down");
        let mut p = Powers::default();
        assert!(run(&mut p, 0.0, 30, &[h]).sprites.is_empty());
    }

    #[test]
    fn a_flat_hands_side_says_whether_its_palm_is_up() {
        let face = FaceDetection { score: 1.0, xmin: 540.0, ymin: 100.0, width: 200.0, height: 200.0, right_eye: Point::default(), left_eye: Point::default(), nose: Point::default(), mouth: Point::default(), right_ear: Point::default(), left_ear: Point::default() };
        // An open hand tipped forward, its fingers at the camera. Whatever the
        // model calls it, on the picture's left it is their right hand, palm
        // down, and on the other side their left, palm up.
        for (x, want) in [(250.0, "Palm down"), (1000.0, "Palm up")] {
            for guess in [Handedness::Left, Handedness::Right] {
                let mut h = poses::hand(Pose::Open, Held::at([x, 500.0], 80.0));
                let w = h.world;
                for (i, p) in h.world.iter_mut().enumerate() {
                    (p.y, p.z) = (-w[i].z, w[i].y);
                }
                h.handedness = guess;
                let mut hands = [h];
                Sides::default().settle(&mut hands, std::slice::from_ref(&face));
                assert_eq!(reading(&hands[0]), want, "at {x}, guessed {guess:?}");
            }
        }
        // Reaching across for a second, it is still the hand it was.
        let mut sides = Sides::default();
        for (x, frames) in [(250.0, 60), (1000.0, 30)] {
            for _ in 0..frames {
                let mut hands = [flat(x)];
                hands[0].handedness = Handedness::Left;
                sides.settle(&mut hands, std::slice::from_ref(&face));
                assert_eq!(hands[0].handedness, Handedness::Right, "at {x}");
            }
        }
        // Held upright, the model's word stands.
        let mut hands = [poses::hand(Pose::Open, Held::at([1000.0, 500.0], 80.0))];
        let guess = hands[0].handedness;
        Sides::default().settle(&mut hands, std::slice::from_ref(&face));
        assert_eq!(hands[0].handedness, guess);
    }

    #[test]
    fn what_was_taught_decides() {
        let mut h = flat(400.0);
        h.taught = Some(Shape::PalmDown);
        assert_eq!(reading(&h), "Palm down");
        let mut p = Powers::default();
        assert!(run(&mut p, 0.0, 30, &[h.clone()]).sprites.is_empty(), "no sphere over a palm taught to be down");
        h.taught = Some(Shape::Fist);
        assert_eq!(reading(&h), "Fist");
        let mut open = poses::hand(Pose::Open, Held::at([400.0, 500.0], 80.0));
        open.taught = Some(Shape::PalmUp);
        assert_eq!(reading(&open), "Palm up");
        let mut p = Powers::default();
        assert!(!run(&mut p, 0.0, 30, &[open]).sprites.is_empty());
    }

    #[test]
    fn a_hand_down_and_spread_crackles() {
        let mut p = Powers::default();
        let h = poses::hand(Pose::Open, Held { turn: std::f32::consts::PI, ..Held::at([400.0, 300.0], 80.0) });
        let d = run(&mut p, 0.0, 30, &[h]);
        assert!(d.sprites.iter().filter(|s| s.kind == SPRITE_ARC).count() >= 8);
    }

    #[test]
    fn ordinary_hands_start_nothing() {
        let up = |pose| poses::hand(pose, Held::at([400.0, 500.0], 80.0));
        for (what, hands) in [
            ("an open hand held up, as in a wave", vec![up(Pose::Open)]),
            ("a fist", vec![up(Pose::Fist)]),
            ("two fingers", vec![up(Pose::TwoUp)]),
            ("both hands open and apart", two(Pose::Open, 500.0, 80.0, 0.0)),
            ("hands held up side by side", two(Pose::Open, 180.0, 80.0, 0.0)),
            ("a finger raised to make a point", vec![up(Pose::Gun)]),
            ("one OK sign", vec![up(Pose::Ok)]),
            ("two OK signs side by side", two(Pose::Ok, 180.0, 80.0, 0.0)),
            ("fingertips put together, in thought", two(Pose::Open, 110.0, 80.0, -0.1)),
            ("clasped fists", two(Pose::Fist, 60.0, 80.0, 0.0)),
        ] {
            let mut p = Powers::default();
            let d = run(&mut p, 0.0, 90, &hands);
            assert!(d.sprites.is_empty() && d.aura == 0.0, "{what}: {:?}", p.status());
        }
    }

    #[test]
    fn cupped_hands_gather_and_a_push_blasts_once() {
        let mut p = Powers::default();
        let cup = two(Pose::Cup, 50.0, 80.0, 1.0);
        let d = run(&mut p, 0.0, 45, &cup);
        assert_eq!(orbs(&d).len(), 1, "gathering");
        assert!(d.flash == 0.0 && p.status().charge > 0.5);
        // Pushed at the camera, the hands look bigger.
        let near = two(Pose::Cup, 80.0, 120.0, 1.0);
        let d = run(&mut p, 1.5, 3, &near);
        assert!(d.sprites.iter().any(|s| s.kind == SPRITE_BEAM) && d.flash > 0.1);
        let d = run(&mut p, 1.6, 60, &near);
        assert!(d.sprites.iter().all(|s| s.kind != SPRITE_BEAM) && d.flash == 0.0, "it ends");
    }

    #[test]
    fn two_fists_apart_raise_the_aura() {
        let mut p = Powers::default();
        let fists = two(Pose::Fist, 600.0, 80.0, 0.0);
        assert_eq!(run(&mut p, 0.0, 20, &fists).aura, 0.0);
        assert_eq!(run(&mut p, 20.0 / 30.0, 20, &fists).aura, 1.0);
        assert_eq!(run(&mut p, 3.0, 60, &[]).aura, 0.0);
    }

    /// Whether anything of this kind is drawn.
    fn shows(d: &Drawn, kind: f32) -> bool {
        d.sprites.iter().any(|s| s.kind == kind)
    }

    fn going(p: &Powers) -> Vec<Power> {
        Power::ALL.into_iter().zip(p.status().going).filter(|g| g.1).map(|g| g.0).collect()
    }

    #[test]
    fn two_ok_signs_brought_together_make_purple_once() {
        let mut p = Powers::default();
        let lapses = |d: &Drawn| d.sprites.iter().filter(|s| s.kind == SPRITE_LAPSE).map(|s| s.extra[0]).collect::<Vec<_>>();
        let d = run(&mut p, 0.0, 25, &two(Pose::Ok, 600.0, 80.0, 0.0));
        assert_eq!((lapses(&d), going(&p)), (vec![0.0, 1.0], vec![Power::Purple]));
        assert!(d.view.bends[0].pull > 0.0 && d.view.bends[1].pull < 0.0, "blue draws in, red throws off");
        for i in 0..10 {
            run(&mut p, (25 + i) as f64 / 30.0, 1, &two(Pose::Ok, 600.0 - 46.0 * i as f32, 80.0, 0.0));
        }
        run(&mut p, 34.5 / 30.0, 1, &[]);
        let met = p.fused.expect("they meet");
        // From here even if the hands are lost: both wind in, then it is dark
        // and still, then purple is there, comes, and wears away.
        let (mut flashes, mut was, mut order) = (0, 0.0, Vec::new());
        for i in 35..180 {
            let d = run(&mut p, f64::from(i) / 30.0, 1, &[]);
            flashes += usize::from(was == 0.0 && d.flash > 0.0);
            was = d.flash;
            let stage = if shows(&d, SPRITE_HOLLOW) { "purple" } else if shows(&d, SPRITE_LAPSE) { "winding" } else if shows(&d, SPRITE_GLINT) { "still" } else { "gone" };
            if order.last() != Some(&stage) {
                order.push(stage);
            }
            let age = f64::from(i) / 30.0 - met;
            if stage == "still" {
                assert!(d.view.gloom > 0.9 && d.flash == 0.0);
            } else if stage == "gone" {
                assert!(age >= FUSE + RUSH && d.view == View::default(), "{age}");
            }
            if (FUSE + 0.65..FUSE + 0.8).contains(&age) {
                let ball = d.sprites.iter().find(|s| s.kind == SPRITE_HOLLOW).unwrap();
                assert!(ball.size * HOLLOW_R * 0.9 > (ASPECT / 2.0).hypot(0.5) && ball.extra[1] == 0.0, "nothing else is left to see");
            }
        }
        assert_eq!((flashes, order, going(&p)), (1, vec!["winding", "still", "purple", "gone"], vec![]));
    }

    #[test]
    fn what_no_one_does_by_the_way_needs_no_face() {
        // Far off, and no face found: hands that take two to make a sign.
        for (pose, apart, power) in [(Pose::Heart, 62.5, Power::Hearts), (Pose::Ok, 300.0, Power::Purple)] {
            let far = two(pose, apart, 25.0, 0.0);
            assert!(far[0].size() < NEAR * 720.0, "{}", far[0].size());
            let mut p = Powers::default();
            run(&mut p, 0.0, 45, &far);
            assert_eq!(going(&p), [power]);
        }
    }

    #[test]
    fn an_arm_hanging_far_from_the_camera_does_not_crackle() {
        let hanging = |size: f32| {
            let mut p = Powers::default();
            p.face(0.0);
            run(&mut p, 0.0, 20, &[poses::hand(Pose::Open, Held { turn: PI, ..Held::at([400.0, 300.0], size) })]);
            going(&p)
        };
        assert_eq!(hanging(12.0), []);
        assert_eq!(hanging(50.0), [Power::Thunder]);
    }

    #[test]
    fn the_room_is_dim_only_while_a_power_goes() {
        for (power, times) in [(Power::Sphere, 90), (Power::Thunder, 90), (Power::Wave, 90), (Power::Aura, 90)] {
            let mut p = Powers::default();
            p.demo(power, 0.0);
            let (mut dark, mut flashes, mut was) = (0.0f32, 0, 0.0);
            for i in 0..times {
                let d = run(&mut p, f64::from(i) / 30.0, 1, &[]);
                assert!(d.view.gloom <= 0.85 && d.view.jolt.iter().all(|j| j.abs() < 0.02), "{power:?} at {i}");
                dark = dark.max(d.view.gloom);
                flashes += usize::from(d.flash > 0.1 && was <= 0.1);
                was = d.flash;
            }
            assert!(dark > 0.4 && flashes <= 1, "{power:?}: {dark}, {flashes} flashes");
            let after = run(&mut p, 20.0, 90, &[]);
            assert_eq!((after.view, after.sprites.len()), (View::default(), 0), "{power:?}");
        }
    }

    #[test]
    fn a_thumb_fires_by_how_far_it_came_down() {
        // Read off photos of ten people's hands: thumb up, then dropped.
        for (up, down) in [(0.51, 0.28), (0.57, 0.29), (0.64, 0.21), (0.43, 0.27), (0.52, 0.21), (0.57, 0.29), (0.44, 0.30), (0.61, 0.31), (0.61, 0.29), (0.76, 0.21)] {
            assert!(down < dropped(up), "{up} to {down}");
            assert!(up * 0.83 > dropped(up), "{up}: a hand on the move is no shot");
        }
    }

    #[test]
    fn a_full_gun_fires_when_it_is_jerked_up() {
        let held = |turn| [poses::hand(Pose::Gun, Held { turn, ..Held::at([400.0, 500.0], 80.0) })];
        // Raised by most of a radian from the level in `frames` frames.
        let raised = |wait: usize, frames: usize| {
            let mut p = Powers::default();
            run(&mut p, 0.0, wait, &held(1.5));
            let mut shots = 0;
            for i in 0..frames + 5 {
                let turn = 1.5 - 0.9 * ((i + 1) as f32 / frames as f32).min(1.0);
                run(&mut p, (wait + i) as f64 / 30.0, 1, &held(turn));
                shots = shots.max(p.shots.len());
            }
            (shots, p.shots.first().map(|s| s.aim[1]))
        };
        let (shots, aim) = raised(60, 4);
        assert_eq!(shots, 1);
        assert!(aim.unwrap().abs() < 0.45, "it goes about where it aimed: {aim:?}");
        assert_eq!(raised(60, 45).0, 0, "aimed higher, not kicked");
        assert_eq!(raised(28, 4).0, 0, "not full yet");
    }

    #[test]
    fn the_longer_a_gun_is_held_back_the_bigger_its_ball() {
        let ball = |frames| {
            let mut p = Powers::default();
            let d = run(&mut p, 0.0, frames, &[poses::hand(Pose::Gun, Held { turn: 1.2, ..Held::at([400.0, 500.0], 80.0) })]);
            d.sprites.iter().find(|s| s.kind == SPRITE_SPIRIT).unwrap().size
        };
        let (small, full, biggest, still) = (ball(20), ball(46), ball(110), ball(200));
        assert!(small * 1.4 < full && full * 1.5 < biggest && (still / biggest - 1.0).abs() < 0.15, "{small} {full} {biggest} {still}");
    }

    #[test]
    fn the_hands_are_told_what_comes_next() {
        let gun = |pose| [poses::hand(pose, Held { turn: 1.2, ..Held::at([400.0, 500.0], 80.0) })];
        let next = |p: &Powers| p.status().next;
        let mut p = Powers::default();
        run(&mut p, 0.0, 20, &gun(Pose::Gun));
        assert_eq!((going(&p), next(&p)), (vec![Power::Gun], Some("Loading\u{2026}")));
        run(&mut p, 20.0 / 30.0, 40, &gun(Pose::Gun));
        assert_eq!(next(&p), Some("Drop your thumb to fire"));
        run(&mut p, 2.0, 30, &gun(Pose::Fired));
        assert_eq!(next(&p), Some("Lift your thumb"));

        let mut p = Powers::default();
        run(&mut p, 0.0, 30, &two(Pose::Ok, 600.0, 80.0, 0.0));
        assert_eq!(next(&p), Some("Bring your hands together"));
        for i in 0..12 {
            run(&mut p, 1.0 + f64::from(i) / 30.0, 1, &two(Pose::Ok, 600.0 - 40.0 * i as f32, 80.0, 0.0));
        }
        assert!(p.fused.is_some() && next(&p).is_none(), "{:?}", next(&p));

        // A preview asks nothing of them.
        let mut p = Powers::default();
        p.demo(Power::Gun, 0.0);
        run(&mut p, 0.0, 30, &[]);
        assert_eq!((going(&p), next(&p)), (vec![Power::Gun], None));
    }

    #[test]
    fn a_hand_may_steady_the_gun_by_its_wrist() {
        let mut p = Powers::default();
        let gun = Hand { id: 1, ..poses::hand(Pose::Gun, Held { turn: 1.2, ..Held::at([500.0, 500.0], 80.0) }) };
        let grip = Hand { id: 2, ..poses::hand(Pose::Fist, Held { flipped: true, ..Held::at([430.0, 560.0], 80.0) }) };
        run(&mut p, 0.0, 40, &[gun, grip]);
        assert_eq!(going(&p), [Power::Gun]);
    }

    #[test]
    fn a_finger_gun_fires_when_its_thumb_drops_and_only_then() {
        let mut p = Powers::default();
        let held = |pose| [poses::hand(pose, Held { turn: 1.2, ..Held::at([400.0, 500.0], 80.0) })];
        run(&mut p, 0.0, 60, &held(Pose::Gun));
        assert_eq!((going(&p), p.shots.len()), (vec![Power::Gun], 0));
        run(&mut p, 2.0, 10, &held(Pose::Fired));
        assert_eq!(p.shots.len(), 1, "one shot for one drop of the thumb");
        assert!(p.shots[0].aim[0] > 0.8, "it goes where the finger points: {:?}", p.shots[0].aim);
        run(&mut p, 2.0 + 10.0 / 30.0, 40, &held(Pose::Fired));
        assert!(p.shots.is_empty(), "it is gone, and no other followed");
        // A finger that points, its thumb down from the start, is no gun.
        let mut p = Powers::default();
        assert!(run(&mut p, 0.0, 60, &held(Pose::Fired)).sprites.is_empty());
    }

    #[test]
    fn horns_raise_a_shield_and_a_heart_sends_up_hearts() {
        let mut p = Powers::default();
        let d = run(&mut p, 0.0, 40, &[poses::hand(Pose::Horns, Held::at([400.0, 500.0], 80.0))]);
        assert!(shows(&d, SPRITE_MANDALA) && going(&p) == [Power::Shield], "{:?}", p.status());
        assert!(run(&mut p, 2.0, 60, &[]).sprites.is_empty());

        let mut p = Powers::default();
        let d = run(&mut p, 0.0, 60, &two(Pose::Heart, 200.0, 80.0, 0.0));
        assert!(d.sprites.iter().filter(|s| s.kind == SPRITE_HEART).count() > 5 && going(&p) == [Power::Hearts], "{:?}", p.status());
        let d = run(&mut p, 2.0, 20, &[]);
        assert!(shows(&d, SPRITE_HEART), "those in the air float on");
        assert!(run(&mut p, 3.0, 90, &[]).sprites.is_empty());
    }

    #[test]
    fn a_hand_sign_or_an_effect_puts_powers_away() {
        let mut p = Powers::default();
        run(&mut p, 0.0, 30, &[flat(400.0)]);
        let mut d = Drawn::default();
        for i in 0..30 {
            d = p.update(&[flat(400.0)], None, 1.0 + f64::from(i) / 30.0, Settings::default(), FRAME, ASPECT, true);
        }
        assert!(d.sprites.is_empty());
    }

    #[test]
    fn things_keep_moving_after_weeks_of_uptime() {
        let from = 67.0 * 86_400.0;
        let mut p = Powers::default();
        let fists = two(Pose::Fist, 600.0, 80.0, 0.0);
        run(&mut p, from, 40, &fists);
        let heights = |d: &Drawn| d.sprites.iter().filter(|s| s.kind == SPRITE_EMBER).map(|s| s.pos[1]).collect::<Vec<_>>();
        let (a, b) = (heights(&run(&mut p, from + 40.0 / 30.0, 1, &fists)), heights(&run(&mut p, from + 41.0 / 30.0, 1, &fists)));
        let mut apart = a.clone();
        apart.sort_by(f32::total_cmp);
        apart.dedup_by(|x, y| (*x - *y).abs() < 0.001);
        assert!(apart.len() > 30, "sparks in {} rows", apart.len());
        assert!(a.iter().zip(&b).filter(|(x, y)| x != y).count() > 40, "sparks stand still");

        let mut p = Powers::default();
        let d = run(&mut p, from, 30, &[flat(400.0)]);
        assert!(d.sprites.iter().all(|s| s.phase <= CLOCK as f32), "an orb's wind stops with a clock this big");
    }

    #[test]
    fn every_power_can_be_shown_with_no_one_there() {
        for power in Power::ALL {
            let mut p = Powers::default();
            p.demo(power, 0.0);
            let mut seen = (0, 0.0f32);
            for i in 0..160 {
                let d = p.update(&[], None, f64::from(i) / 30.0, Settings { on: [false; Power::ALL.len()] }, FRAME, ASPECT, false);
                assert!(d.sprites.iter().all(|s| s.size > 0.0 && s.pos.iter().all(|v| v.is_finite()) && (0.0..=1.0).contains(&s.alpha)), "{power:?}");
                seen = (seen.0.max(d.sprites.len()), seen.1.max(d.aura));
                match (power, i) {
                    (Power::Wave, 66) => assert!(shows(&d, SPRITE_BEAM), "the demo pushes"),
                    (Power::Purple, 110) => assert!(shows(&d, SPRITE_HOLLOW), "the demo joins them"),
                    (Power::Gun, 56) => assert!(!p.shots.is_empty(), "the demo fires"),
                    _ => {}
                }
            }
            assert!(seen.0 > 0, "{power:?} drew nothing");
            assert_eq!(seen.1 > 0.9, power == Power::Aura);
        }
    }
}
