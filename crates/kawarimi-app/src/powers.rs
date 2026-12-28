//! Hand powers: energy that follows the hands as they move.
//!
//! - An open hand laid flat, palm up: a ball of spinning energy forms over it.
//! - A hand held down with its fingers spread: lightning crackles from it.
//! - Hands cupped together, wrists touching and fingers apart: energy gathers
//!   between them; push it at the camera and it blasts.
//! - Two fists held apart: a golden aura of flames rises round the person.
//!
//! A pose has to be held a moment, so a hand passing through it while someone
//! talks does nothing.

use std::f32::consts::{PI, TAU};

use kawarimi_vision::hands::joint;
use kawarimi_vision::{Finger, Hand, PersonMask, Shape};

use crate::effects::{Bone, ORB_SPHERE, ORB_THUNDER, ORB_WAVE, Rng, SPRITE_ARC, SPRITE_BEAM, SPRITE_EMBER, SPRITE_ORB, Sprite};
use crate::poses::{self, Held, Pose};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Power {
    Sphere,
    Thunder,
    Wave,
    Aura,
}

impl Power {
    pub const ALL: [Power; 4] = [Power::Sphere, Power::Thunder, Power::Wave, Power::Aura];

    pub fn name(self) -> &'static str {
        match self {
            Power::Sphere => "Rasengan",
            Power::Thunder => "Chidori",
            Power::Wave => "Kamehameha",
            Power::Aura => "Power Aura",
        }
    }

    /// The pose, in a few words.
    pub fn how(self) -> &'static str {
        match self {
            Power::Sphere => "Hold a flat hand, palm up",
            Power::Thunder => "Point a spread hand down",
            Power::Wave => "Cup both hands, then push",
            Power::Aura => "Clench both fists, apart",
        }
    }
}

/// What the user has set: which powers their hands can start.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub on: [bool; 4],
}

impl Default for Settings {
    fn default() -> Self {
        Self { on: [true; 4] }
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
/// How big a hand's crop is, in picture heights, when it is near the camera.
const NEAR: f32 = 0.24;
/// How long pressing a power's button plays it for.
const DEMO: f64 = 3.2;
/// The drawing's clock starts over this often. The camera's counts from when
/// the machine started, which after weeks is too big for single precision to
/// move by less than half a second.
pub(crate) const CLOCK: f64 = 512.0;
/// An energy ball's radius as a share of its sprite: `ORB_R` in
/// `shaders/sprites.wgsl`.
const ORB_R: f32 = 0.56;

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

/// Whether two hands are close enough to be doing one thing between them.
fn together(a: &Hand, b: &Hand) -> bool {
    dist(palm(a), palm(b)) < 2.6 * (scale(a) + scale(b)) / 2.0
}

/// What a hand is seen to be doing, in a word or two, to help the user.
pub fn reading(hand: &Hand) -> &'static str {
    if hand.two_fingers_together() {
        "Two fingers"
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

/// What the powers add to a frame.
#[derive(Default)]
pub struct Drawn {
    pub sprites: Vec<Sprite>,
    /// Fingers that may be in front of an energy ball.
    pub fingers: Vec<Bone>,
    pub aura: f32,
    pub flash: f32,
}

/// Which powers are going, and one that is being held for, for the window.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Status {
    pub going: [bool; 4],
    /// How far the wave has gathered, while it does.
    pub charge: f32,
    /// A pose being held: how far, and where, in the picture, 0..1 each way.
    pub arming: Option<(Power, f32, [f32; 2])>,
}

#[derive(Default)]
pub struct Powers {
    sphere: Anchor,
    thunder: Anchor,
    aura: Anchor,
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

    /// Takes a frame at time `now`, in seconds, from a picture `frame`
    /// pixels across and down, drawn `aspect` wide for its height. With
    /// `blocked`, as during a hand sign or an effect, what is going fades.
    #[allow(clippy::too_many_arguments)]
    pub fn update(&mut self, hands: &[Hand], mask: Option<&PersonMask>, now: f64, settings: Settings, frame: (u32, u32), aspect: f32, blocked: bool) -> Drawn {
        let dt = self.last.map_or(1.0 / 30.0, |t| (now - t) as f32).clamp(0.0, 0.1);
        self.last = Some(now);
        let space = Space { frame, aspect };

        self.demo = self.demo.filter(|&(_, from)| now - from < DEMO && !blocked);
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
        let single = |power: Power, going: bool| on[power as usize] && !paired && (idle || (arming && going));
        // Someone walking about, their hands swinging far from the camera and
        // their face turned away, is not striking a pose.
        let faced = self.demo.is_some() || self.face.is_some_and(|t| (0.0..FACE_KEPT).contains(&(now - t)));
        let gap = if idle || arming { GAP } else { 0.0 };
        let posing = |h: &Hand| faced || h.size() > NEAR * frame.1 as f32;

        let found = self.sphere.pick(hands, space, |h, kept| palm_up(h, self.sphere.facing(h), kept) && (kept || posing(h)));
        let found = found.filter(|_| single(Power::Sphere, self.sphere.on)).map(|h| Place { palm: self.sphere.facing(h), ..space.place(h) });
        self.sphere.turn(hands, dt);
        self.sphere.see(found, self.sphere.under(hands, space), now, HOLD, gap, dt);
        let found = self.thunder.pick(hands, space, |h, kept| pointing_down(h, kept) && (kept || posing(h)));
        let found = found.filter(|_| single(Power::Thunder, self.thunder.on)).map(|h| space.place(h));
        self.thunder.see(found, self.thunder.under(hands, space), now, HOLD, gap, dt);

        let found = match hands {
            [a, b, ..] if on[Power::Aura as usize] && !paired && fist(a) && fist(b) && (self.aura.on || (posing(a) && posing(b))) => Some(midway(space.place(a), space.place(b))),
            // Going on: fists stay half closed, and one may leave the picture.
            [h, ..] if self.aura.on && hands.iter().all(|h| out(h, 0.85) < 2) => Some(space.place(h)),
            _ => None,
        };
        self.aura.see(found, None, now, AURA_HOLD, AURA_GAP, dt);
        self.see_wave(hands, space, now, on[Power::Wave as usize], dt);

        let mut drawn = Drawn { aura: self.aura.level, ..Drawn::default() };
        let clock = now % CLOCK;
        if self.aura.level > 0.0 {
            sparks(&mut drawn.sprites, mask, aspect, clock, self.aura.level);
        }
        if self.sphere.level > 0.0 {
            sphere(&mut drawn, &self.sphere, clock);
        }
        if self.thunder.level > 0.0 {
            thunder(&mut drawn.sprites, &self.thunder, clock);
        }
        match self.wave {
            Wave::Charging { since, .. } => {
                let ball = self.wave_at.place;
                charging(&mut drawn.sprites, ball, ((now - since) / CHARGE).min(1.0) as f32, clock);
                for hand in &self.wave_hands {
                    let off = dist(hand.at, ball.at) / hand.size.max(1e-6);
                    fingers(&mut drawn.fingers, hand, hand.palm[2] * off.clamp(0.3, 1.0));
                }
            }
            Wave::Firing { since } => {
                let age = (now - since) as f32;
                // Out of the hands and over the whole picture.
                let grown = 1.0 - (1.0 - (age / 0.35).min(1.0)).powi(3);
                let from = self.wave_at.place;
                let size = from.size * 2.0 + (1.7 - from.size * 2.0).max(0.0) * grown;
                drawn.sprites.push(Sprite { pos: from.at, size, alpha: 1.0, phase: clock as f32, kind: SPRITE_BEAM, seed: 0.4, extra: [age / BLAST as f32, 0.0], ..Sprite::default() });
                // One flash as it goes off, never more.
                drawn.flash = 0.45 * (-age * 7.0).exp() * (age / 0.05).min(1.0);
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

    fn sum_up(&self, now: f64, aspect: f32) -> Status {
        let picture = |[x, y]: [f32; 2]| [x / aspect, y];
        let mut status = Status {
            going: [self.sphere.on, self.thunder.on, matches!(self.wave, Wave::Charging { .. } | Wave::Firing { .. }), self.aura.on],
            ..Status::default()
        };
        if let Wave::Charging { since, .. } = self.wave {
            status.charge = ((now - since) / CHARGE).min(1.0) as f32;
        }
        let waiting = match self.wave {
            Wave::Arming { since } => Some((Power::Wave, ((now - since) / CUP_HOLD) as f32, picture(self.wave_at.place.at))),
            _ => None,
        };
        let one = |a: &Anchor, power, hold| a.arming(now, hold).map(|k| (power, k, picture(a.follow.place.at)));
        status.arming = waiting.or_else(|| one(&self.sphere, Power::Sphere, HOLD)).or_else(|| one(&self.thunder, Power::Thunder, HOLD)).or_else(|| one(&self.aura, Power::Aura, AURA_HOLD));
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
    Sprite { pos: at, size, alpha: alpha.clamp(0.0, 1.0), kind: SPRITE_EMBER, seed, extra: [if gold { 0.95 } else { -1.0 }, 0.0], ..Sprite::default() }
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

/// The ball over an open palm, on the side the palm faces, with motes
/// circling it.
fn sphere(drawn: &mut Drawn, a: &Anchor, now: f64) {
    let place = &a.follow.place;
    fingers(&mut drawn.fingers, place, place.palm[2] * OFF_PALM);
    let sprites = &mut drawn.sprites;
    let t = now as f32;
    let grow = 1.0 - (1.0 - a.level).powi(3);
    let radius = place.size * 0.75 * grow * (1.0 + 0.035 * (t * 29.0).sin());
    let at = [0, 1].map(|i| place.at[i] + place.palm[i] * place.size * OFF_PALM);
    sprites.push(orb(at, radius, ORB_SPHERE, a.level, now));
    let mut rng = Rng::new(41);
    for _ in 0..14 {
        let (start, speed, tilt, out) = (rng.range(0.0, TAU), rng.range(5.0, 11.0), rng.range(0.25, 1.0), rng.range(1.05, 1.55));
        let angle = start + speed * t;
        let lean = rng.range(0.0, PI);
        let (x, y) = (angle.cos() * radius * out, angle.sin() * radius * out * tilt);
        let (s, c) = lean.sin_cos();
        sprites.push(speck([at[0] + c * x - s * y, at[1] + s * x + c * y], radius * 0.11, a.level * 0.9, false, rng.unit()));
    }
}

/// Lightning from the palm out along every finger, and off into the air.
fn thunder(sprites: &mut Vec<Sprite>, a: &Anchor, now: f64) {
    let p = a.follow.place;
    let tips = p.tips();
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
    sprites.push(orb(p.at, p.size * 0.5 * a.level, ORB_THUNDER, a.level * 0.9, now));
}

/// The wave gathering between the hands, `charge` of the way.
fn charging(sprites: &mut Vec<Sprite>, p: Place, charge: f32, now: f64) {
    let t = now as f32;
    let radius = p.size * (0.3 + 0.75 * charge) * (1.0 + 0.05 * (t * 31.0).sin() * charge);
    sprites.push(orb(p.at, radius, ORB_WAVE, 1.0, now));
    // Light drawn in from all round.
    let mut rng = Rng::new(97);
    for i in 0..30 {
        let (angle, far, pace) = (rng.range(0.0, TAU), rng.range(1.8, 3.6), rng.range(1.1, 2.2));
        let k = (t * pace + rng.unit()).fract();
        let d = radius * (far - (far - 0.7) * k);
        let angle = angle + k * 1.8;
        if i < 8 + (22.0 * charge) as usize {
            sprites.push(speck([p.at[0] + angle.cos() * d, p.at[1] + angle.sin() * d], p.size * 0.09, k, false, rng.unit()));
        }
    }
    if charge > 0.55 {
        let mut rng = Rng::new((now * 14.0) as u64 + 11);
        for _ in 0..3 {
            let angle = rng.range(0.0, TAU);
            let long = radius * rng.range(1.4, 2.3);
            sprites.push(arc(p.at, [p.at[0] + angle.cos() * long, p.at[1] + angle.sin() * long], rng.unit(), charge - 0.4));
        }
    }
}

/// Gold specks rising round the person with their aura.
fn sparks(sprites: &mut Vec<Sprite>, mask: Option<&PersonMask>, aspect: f32, now: f64, level: f32) {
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
    let mut rng = Rng::new(7);
    for _ in 0..55 {
        let (x, pace, start, size) = (rng.range(left - 0.1, right + 0.1), rng.range(0.6, 1.5), rng.unit(), rng.range(0.006, 0.016));
        let k = (t * pace + start).fract();
        let y = 1.02 - k * (1.02 - top + 0.12);
        let x = x + 0.02 * (t * 7.0 + start * 40.0).sin();
        sprites.push(speck([x, y], size * (1.0 - 0.5 * k), level * (1.0 - k * k), true, start));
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
            for i in 0..120 {
                let d = p.update(&[], None, f64::from(i) / 30.0, Settings { on: [false; 4] }, FRAME, ASPECT, false);
                assert!(d.sprites.iter().all(|s| s.size > 0.0 && s.pos.iter().all(|v| v.is_finite()) && (0.0..=1.0).contains(&s.alpha)), "{power:?}");
                seen = (seen.0.max(d.sprites.len()), seen.1.max(d.aura));
                if power == Power::Wave && i == 66 {
                    assert!(d.sprites.iter().any(|s| s.kind == SPRITE_BEAM), "the demo pushes");
                }
            }
            assert!(seen.0 > 0, "{power:?} drew nothing");
            assert_eq!(seen.1 > 0.9, power == Power::Aura);
        }
    }
}
