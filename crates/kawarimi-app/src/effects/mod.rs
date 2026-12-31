//! Effects: what Kawarimi does to the picture beyond showing the camera.
//!
//! An effect takes the person out of the picture (leaving) and puts them back
//! (returning). Each frame it describes what to draw as a [`Scene`]: how far
//! the person has dissolved into the background, and sprites, such as birds,
//! drawn over the picture.

mod burn;
mod cleave;
mod crows;
mod decay;
mod glitch;
mod lightning;
pub mod noise;
mod petals;
mod portal;
mod rift;
mod shadow;
mod shatter;
mod smoke;
mod step;
mod transmission;
mod void;
mod water;

use kawarimi_vision::{FaceDetection, PersonMask};

use noise::Front;

/// One quad drawn over the picture, such as a bird or a feather.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Sprite {
    /// Centre, in height units: x runs 0..aspect, y 0..1 downwards.
    pub pos: [f32; 2],
    /// Half the quad's width, in height units.
    pub size: f32,
    /// Turn, in radians, from pointing up the screen; clockwise.
    pub angle: f32,
    /// How far the sprite moves while the shutter is open, in its own units
    /// (its half-width is 1), along its own axes. Drawn as motion blur.
    pub blur: [f32; 2],
    /// Animation phase, such as where a wing is in its beat, in radians.
    pub phase: f32,
    pub alpha: f32,
    /// One of the `SPRITE_` kinds.
    pub kind: f32,
    /// Varies details between sprites of a kind, 0..1.
    pub seed: f32,
    /// More about the sprite, depending on its kind: for a puff of smoke,
    /// how far it has cleared and how much darker it is, both 0..1; for a
    /// bird, how hard it beats its wings (0 gliding, 1 full beats) and how
    /// far it leans into a turn, in radians; for an ember, how hot it is,
    /// 0..1, or one of the `GLOW_` colours; for a bolt, how far down it has
    /// come and how bright it is.
    pub extra: [f32; 2],
}

pub const SPRITE_BIRD: f32 = 0.0;
pub const SPRITE_FEATHER: f32 = 1.0;
pub const SPRITE_PUFF: f32 = 2.0;
pub const SPRITE_LOG: f32 = 3.0;
pub const SPRITE_PETAL: f32 = 4.0;
/// Everything from here on gives light: see shaders/finish.wgsl. Embers and
/// bolts are only that; the rest also cover what is behind them.
pub const SPRITE_EMBER: f32 = 5.0;
pub const SPRITE_BOLT: f32 = 6.0;
/// A ball of spinning energy; `extra` is its colour (`ORB_*`) and `phase`
/// the time, in seconds.
pub const SPRITE_ORB: f32 = 7.0;
/// A blast coming at the camera; `extra[0]` is how far through it is, 0..1.
pub const SPRITE_BEAM: f32 = 8.0;
/// A thin upright speed line; `extra` is its half length, in half-widths of
/// its quad, and its colour.
pub const SPRITE_STREAK: f32 = 9.0;
/// A crackling arc along the sprite's length: blue, or violet at `extra[0]` 1.
pub const SPRITE_ARC: f32 = 10.0;
/// A flake of the person: `extra` is where on them it came from, whose colour
/// it has, and `phase` how far that has gone to ash, 0..1. This and the next
/// two are pieces of the picture, which cover what is behind them.
pub const SPRITE_DUST: f32 = 11.0;
/// A piece of the broken mirror: `extra` is its cell in the lattice of
/// effects/shatter.rs, `seed` which half of it, and `phase` how far it has
/// tumbled, in radians.
pub const SPRITE_SHARD: f32 = 12.0;
/// A drop of water, falling the way it points.
pub const SPRITE_DROP: f32 = 13.0;
/// A spark flying the way it points; `extra` is its heat, as an ember's, and
/// how many times longer than wide it is.
pub const SPRITE_SPARK: f32 = 14.0;
/// A glossy heart; `phase` is where it is in its beat, in radians, and
/// `extra` how much light it throws about it, and 1 for only its outline.
pub const SPRITE_HEART: f32 = 15.0;
/// A round shield of burning lines: `extra` is how far it is drawn, 0..1, and
/// how far it is tipped away the way it points; `phase` the time, in seconds.
pub const SPRITE_MANDALA: f32 = 16.0;
/// Hollow Purple's sphere; `extra` is how fast it comes and how far it has
/// worn away, both 0..1, and `phase` the time, in seconds, here and below.
pub const SPRITE_HOLLOW: f32 = 17.0;
/// What goes into it: Blue, or Red at `extra[0]` 1.
pub const SPRITE_LAPSE: f32 = 18.0;
/// A star-shaped glint, in the `GLOW_` colour `extra[0]`.
pub const SPRITE_GLINT: f32 = 19.0;
/// A ring blown out along the way the sprite points, in the `GLOW_` colour
/// `extra[0]`; `extra[1]` is how round it looks, 0 edge on.
pub const SPRITE_RING: f32 = 20.0;
/// A ball of spirit energy flying the way it points; `extra[0]` is how long
/// its tail is, 0..1.
pub const SPRITE_SPIRIT: f32 = 21.0;

/// Colours of embers and sparks that glow without being hot.
pub const GLOW_BLUE: f32 = -1.0;
pub const GLOW_VIOLET: f32 = -2.0;
pub const GLOW_RED: f32 = -3.0;
pub const GLOW_ROSE: f32 = -4.0;
pub const GLOW_GOLD: f32 = -5.0;

/// Colours of an energy ball.
pub const ORB_SPHERE: f32 = 0.0;
pub const ORB_THUNDER: f32 = 1.0;
pub const ORB_WAVE: f32 = 2.0;

/// How the edge looks where the camera picture turns into the background.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    /// One cut: the person, then only a faint outline of them. See
    /// effects/transmission.rs.
    Blink = 1,
    /// A slanted, ragged line from the left to the right, for a gust to hide.
    Gust = 2,
    /// The picture burns away from the bottom to the top.
    Burn = 3,
    /// The picture twists and shrinks into a point.
    Rift = 4,
    /// All of it at once, half way.
    Cut = 5,
    /// From here on, see shaders/moves.wgsl. A sphere of space opens on the
    /// picture and closes on the background.
    Void = 6,
    /// The person turns to shadow and sinks.
    Shadow = 7,
    /// The person falls apart along cuts.
    Cleave = 8,
    /// The person is off to the side, leaving images behind.
    Step = 9,
    /// The picture cracks, and falls at half way.
    Shatter = 10,
    /// The person turns to water and falls.
    Water = 11,
    /// A ring opens on the background and grows.
    Portal = 12,
    /// The person comes apart in blocks.
    Glitch = 13,
}

/// The whole camera picture turning into the background, not only where the
/// person is, so there is no outline of them to see.
#[derive(Clone, Copy, Debug)]
pub struct Sweep {
    /// 0 is all camera, 1 all background.
    pub progress: f32,
    pub edge: Edge,
    /// The point a rift closes on, or where another edge has its middle, in
    /// height units.
    pub origin: [f32; 2],
    /// How far edges that open from the origin have to go, in height units.
    pub reach: f32,
    pub seed: u32,
}

/// How far the person has dissolved into the background this frame.
#[derive(Clone, Copy, Debug)]
pub struct Dissolve {
    pub front: Front,
    /// Points the front has passed (front value below this) are gone. At
    /// `-edge` nothing is gone; past `1 + edge` everything is.
    pub progress: f32,
    /// Width, in front values, of the band ahead of the front where the
    /// person darkens into `edge_color`.
    pub edge: f32,
    /// Linear colour the person turns just before dissolving.
    pub edge_color: [f32; 3],
    /// Linear colour of the thin line at the front, added on top.
    pub glow_color: [f32; 3],
}

/// A finger's bone that may be in front of an energy ball: `FINGERS` at most
/// are drawn. Matches the pairs in `Params::bones` in `shaders/common.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Bone {
    /// Its ends, in height units.
    pub from: [f32; 2],
    pub to: [f32; 2],
    /// Half the finger's width, in height units.
    pub radius: f32,
    /// How surely each end is in front, 0..1.
    pub front: [f32; 2],
    pub pad: f32,
}

/// Three bones in each finger of two hands.
pub const FINGERS: usize = 30;

/// Everything effects add to one frame.
#[derive(Clone, Debug, Default)]
pub struct Scene {
    pub dissolve: Option<Dissolve>,
    pub sprites: Vec<Sprite>,
    /// Fingers that may be in front of an energy ball.
    pub fingers: Vec<Bone>,
    pub sweep: Option<Sweep>,
    /// How much of a white flash covers the picture, 0..1.
    pub flash: f32,
    /// How much of the background photo, if there is one, shows in place of
    /// the camera outside the person's place too, 0..1.
    pub whole: f32,
    /// Darkening towards the picture's edges, 0..1.
    pub vignette: f32,
    /// How strong the flames round the person are, 0..1.
    pub aura: f32,
    pub view: View,
}

/// Somewhere the picture bends, as round something very heavy.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Bend {
    pub at: [f32; 2],
    /// How far round it, in height units.
    pub reach: f32,
    /// Above 0 the picture is drawn in, below 0 pushed out.
    pub pull: f32,
}

/// What a power or an effect does to the picture itself.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct View {
    pub bends: [Bend; 2],
    /// How dark the room goes, 0..1.
    pub gloom: f32,
    /// How far the picture is knocked aside, in height units.
    pub jolt: [f32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Crows,
    Smoke,
    Sweep,
    Petals,
    Burn,
    Lightning,
    Rift,
    Void,
    Shadow,
    Cleave,
    Decay,
    Step,
    Shatter,
    Water,
    Portal,
    Glitch,
}

impl Kind {
    /// Recordings keep an effect as its place here: add new ones at the end.
    pub const ALL: [Kind; 16] = [
        Kind::Crows,
        Kind::Smoke,
        Kind::Sweep,
        Kind::Petals,
        Kind::Burn,
        Kind::Lightning,
        Kind::Rift,
        Kind::Void,
        Kind::Shadow,
        Kind::Cleave,
        Kind::Decay,
        Kind::Step,
        Kind::Shatter,
        Kind::Water,
        Kind::Portal,
        Kind::Glitch,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Kind::Crows => "Crow Clone",
            Kind::Smoke => "Substitution Jutsu",
            Kind::Sweep => "Instant Transmission",
            Kind::Petals => "Senbonzakura",
            Kind::Burn => "Ember Burn",
            Kind::Lightning => "Flying Thunder God",
            Kind::Rift => "Kamui",
            Kind::Void => "Infinite Void",
            Kind::Shadow => "Shadow Exchange",
            Kind::Cleave => "Cleave",
            Kind::Decay => "Decay",
            Kind::Step => "Flash Step",
            Kind::Shatter => "Kyoka Suigetsu",
            Kind::Water => "Hydrification",
            Kind::Portal => "Portal",
            Kind::Glitch => "Glitch",
        }
    }

    /// One word for the command line and file names.
    pub fn word(self) -> &'static str {
        match self {
            Kind::Crows => "crows",
            Kind::Smoke => "smoke",
            Kind::Sweep => "sweep",
            Kind::Petals => "petals",
            Kind::Burn => "burn",
            Kind::Lightning => "lightning",
            Kind::Rift => "rift",
            Kind::Void => "void",
            Kind::Shadow => "shadow",
            Kind::Cleave => "cleave",
            Kind::Decay => "decay",
            Kind::Step => "step",
            Kind::Shatter => "shatter",
            Kind::Water => "water",
            Kind::Portal => "portal",
            Kind::Glitch => "glitch",
        }
    }

    /// The kind with this [`word`](Self::word).
    pub fn from_word(word: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.word() == word)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    /// Leave if shown, return if gone.
    Toggle(Kind),
}

/// Where the person is in leaving and coming back, for the window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stage {
    #[default]
    Shown,
    Busy(Kind),
    Gone(Kind),
}

/// What the person looks like now, for an effect starting on this frame.
pub struct Moment<'a> {
    pub mask: Option<&'a PersonMask>,
    pub faces: &'a [FaceDetection],
    /// Size of the camera frame the faces were found in, in pixels.
    pub frame_size: (u32, u32),
    /// Width over height of the output picture.
    pub aspect: f32,
}

/// One way of leaving, which played backwards is the way back.
trait Transition: Send {
    /// How long it takes, in seconds.
    fn duration(&self) -> f32;
    /// The scene `t` seconds after leaving started. When `returning`, time
    /// runs backwards: `t` falls from the duration to 0, and anything that
    /// faces where it moves must turn round.
    fn scene(&self, t: f32, returning: bool) -> Scene;
    /// Where in the effect the way back starts, counting backwards from
    /// here; anything later would show an empty picture for a while.
    fn return_from(&self) -> f32 {
        self.duration()
    }
    /// Keeps up with the person while the effect runs.
    fn follow(&mut self, _: &Moment<'_>) {}
    /// How much of the background photo shows outside the person's place too,
    /// `t` into the transition: by default it comes in while the effect has
    /// the eye, done well before the effect is.
    fn whole(&self, t: f32, _returning: bool) -> f32 {
        smoothstep(0.1, 0.6, t / self.return_from().max(1e-3))
    }
}

fn start(kind: Kind, moment: &Moment<'_>, seed: u32) -> Box<dyn Transition> {
    match kind {
        Kind::Crows => Box::new(crows::CrowScatter::new(moment, seed)),
        Kind::Smoke => Box::new(smoke::SmokeSwap::new(moment, seed)),
        Kind::Sweep => Box::new(transmission::Transmission::new(moment, seed)),
        Kind::Petals => Box::new(petals::PetalStorm::new(moment, seed)),
        Kind::Burn => Box::new(burn::EmberBurn::new(moment, seed)),
        Kind::Lightning => Box::new(lightning::LightningFlash::new(moment, seed)),
        Kind::Rift => Box::new(rift::SpiralRift::new(moment, seed)),
        Kind::Void => Box::new(void::InfiniteVoid::new(moment, seed)),
        Kind::Shadow => Box::new(shadow::ShadowSink::new(moment, seed)),
        Kind::Cleave => Box::new(cleave::Cleave::new(moment, seed)),
        Kind::Decay => Box::new(decay::Decay::new(moment, seed)),
        Kind::Step => Box::new(step::FlashStep::new(moment, seed)),
        Kind::Shatter => Box::new(shatter::MirrorShatter::new(moment, seed)),
        Kind::Water => Box::new(water::Hydrify::new(moment, seed)),
        Kind::Portal => Box::new(portal::SparkPortal::new(moment, seed)),
        Kind::Glitch => Box::new(glitch::Glitch::new(moment, seed)),
    }
}

enum State {
    Shown,
    Leaving { kind: Kind, started: f64, transition: Box<dyn Transition> },
    Gone { kind: Kind },
    Returning { kind: Kind, started: f64, transition: Box<dyn Transition> },
}

pub struct Effects {
    state: State,
    seed: u32,
}

impl Effects {
    pub fn new() -> Self {
        Self { state: State::Shown, seed: 1 }
    }

    /// Acts on a command at time `now`, in seconds.
    pub fn command(&mut self, command: Command, now: f64, moment: &Moment<'_>) {
        let Command::Toggle(kind) = command;
        self.seed = self.seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        self.state = match std::mem::replace(&mut self.state, State::Shown) {
            State::Shown => State::Leaving { kind, started: now, transition: start(kind, moment, self.seed) },
            State::Gone { .. } => State::Returning { kind, started: now, transition: start(kind, moment, self.seed) },
            // Mid-way: finish what is under way.
            busy => busy,
        };
    }

    /// Tells a transition under way where the person is now.
    pub fn follow(&mut self, moment: &Moment<'_>) {
        if let State::Leaving { transition, .. } | State::Returning { transition, .. } = &mut self.state {
            transition.follow(moment);
        }
    }

    /// The scene at time `now`, in seconds; moves on when a transition ends.
    pub fn scene(&mut self, now: f64) -> Scene {
        match &self.state {
            State::Shown => Scene::default(),
            State::Gone { .. } => gone(),
            State::Leaving { kind, started, transition } => {
                let t = (now - started) as f32;
                if t < transition.duration() {
                    return with_whole(&**transition, t, false);
                }
                self.state = State::Gone { kind: *kind };
                gone()
            }
            State::Returning { started, transition, .. } => {
                let t = (now - started) as f32;
                let from = transition.return_from();
                if t < from {
                    return with_whole(&**transition, from - t, true);
                }
                self.state = State::Shown;
                Scene::default()
            }
        }
    }

    /// A word on what is happening, for the window.
    pub fn status(&self) -> String {
        match &self.state {
            State::Shown => "Visible".into(),
            State::Leaving { kind, .. } => format!("{}: leaving…", kind.name()),
            State::Gone { kind } => format!("{}: gone", kind.name()),
            State::Returning { kind, .. } => format!("{}: returning…", kind.name()),
        }
    }

    /// What is happening, and the effect doing it unless they are shown.
    pub fn stage(&self) -> Stage {
        match self.state {
            State::Shown => Stage::Shown,
            State::Leaving { kind, .. } | State::Returning { kind, .. } => Stage::Busy(kind),
            State::Gone { kind } => Stage::Gone(kind),
        }
    }

    /// Whether the transition under way is bringing them back.
    pub fn is_returning(&self) -> bool {
        matches!(self.state, State::Returning { .. })
    }

    /// Whether a transition is under way.
    pub fn is_busy(&self) -> bool {
        matches!(self.state, State::Leaving { .. } | State::Returning { .. })
    }

    /// Whether the background shows where the person is, in part or wholly.
    pub fn shows_background(&self) -> bool {
        !matches!(self.state, State::Shown)
    }
}

/// The transition's scene, with the rest of the picture turning into the
/// background photo.
fn with_whole(transition: &dyn Transition, t: f32, returning: bool) -> Scene {
    Scene { whole: transition.whole(t, returning), ..transition.scene(t, returning) }
}

/// The person fully dissolved, and with a background photo, all of the
/// picture that photo.
fn gone() -> Scene {
    Scene {
        dissolve: Some(Dissolve {
            front: Front { origin: [0.0; 2], reach: 1.0, spread: 0.0, scale: 1.0, seed: 0 },
            progress: 3.0,
            edge: 0.1,
            edge_color: [0.0; 3],
            glow_color: [0.0; 3],
        }),
        whole: 1.0,
        ..Default::default()
    }
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// How far `origin` is from the picture's farthest corner.
fn corner(origin: [f32; 2], aspect: f32) -> f32 {
    origin[0].max(aspect - origin[0]).hypot(origin[1].max(1.0 - origin[1]))
}

fn normalize([x, y]: [f32; 2]) -> [f32; 2] {
    let l = x.hypot(y).max(1e-6);
    [x / l, y / l]
}

/// Motion during a shutter open for `shutter` seconds, for a sprite moving
/// at `v`, in its own units and axes; see [`Sprite::blur`]. Kept under
/// `most` (in half-widths): past about a sprite width, a shape smears into
/// an unreadable streak.
fn blur(v: [f32; 2], angle: f32, size: f32, shutter: f32, most: f32) -> [f32; 2] {
    let (s, c) = angle.sin_cos();
    let (right, forward) = ([c, s], [s, -c]);
    let d = [v[0] * shutter, v[1] * shutter];
    let b = [(d[0] * right[0] + d[1] * right[1]) / size, (d[0] * forward[0] + d[1] * forward[1]) / size];
    let k = (most / b[0].hypot(b[1]).max(1e-6)).min(1.0);
    [b[0] * k, b[1] * k]
}

/// A small, fast random number generator (SplitMix64).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in 0..1.
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform in lo..hi.
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
}

/// Where the person is: points sampled inside them, their centre, and where
/// an effect should start from (the face, if there is one).
pub struct Body {
    /// Points inside the person, in height units.
    pub points: Vec<[f32; 2]>,
    pub centre: [f32; 2],
    pub origin: [f32; 2],
    /// Distance from `origin` to the farthest part of the person.
    pub reach: f32,
}

impl Body {
    /// Samples up to `count` points inside the person.
    pub fn find(moment: &Moment<'_>, count: usize, rng: &mut Rng) -> Self {
        let aspect = moment.aspect;
        let mut inside = Vec::new();
        if let Some(mask) = moment.mask {
            for y in 0..mask.height {
                for x in 0..mask.width {
                    if mask.data[y * mask.width + x] > 0.5 {
                        inside.push((x, y));
                    }
                }
            }
        }
        let to_q = |x: f32, y: f32, w: usize, h: usize| [x / w as f32 * aspect, y / h as f32];
        let face = moment.faces.first().map(|f| {
            let (w, h) = moment.frame_size;
            [(f.xmin + f.width / 2.0) / w as f32 * aspect, (f.ymin + f.height / 2.0) / h as f32]
        });
        let Some(mask) = moment.mask.filter(|_| !inside.is_empty()) else {
            let origin = face.unwrap_or([aspect / 2.0, 0.5]);
            return Self { points: Vec::new(), centre: origin, origin, reach: 0.5 };
        };
        let n = inside.len() as f32;
        let (sx, sy) = inside.iter().fold((0.0, 0.0), |(a, b), &(x, y)| (a + x as f32 + 0.5, b + y as f32 + 0.5));
        let centre = to_q(sx / n, sy / n, mask.width, mask.height);
        let origin = face.unwrap_or(centre);
        let reach = inside
            .iter()
            .map(|&(x, y)| {
                let q = to_q(x as f32 + 0.5, y as f32 + 0.5, mask.width, mask.height);
                (q[0] - origin[0]).hypot(q[1] - origin[1])
            })
            .fold(0.05f32, f32::max)
            * 1.05;
        let points = (0..count)
            .map(|_| {
                let (x, y) = inside[(rng.next_u64() % inside.len() as u64) as usize];
                to_q(x as f32 + rng.unit(), y as f32 + rng.unit(), mask.width, mask.height)
            })
            .collect();
        Self { points, centre, origin, reach }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every effect, out and back: numbers the GPU can draw, nothing left of
    /// it at either end, and with the whole picture swapped where it says so.
    #[test]
    fn every_effect_starts_and_ends_clean() {
        let (width, height) = (64, 36);
        let data = (0..width * height).map(|i| if (20..44).contains(&(i % width)) && i / width > 8 { 1.0 } else { 0.0 }).collect();
        let mask = PersonMask { width, height, data };
        for kind in Kind::ALL {
            for mask in [Some(&mask), None] {
                let moment = Moment { mask, faces: &[], frame_size: (1280, 720), aspect: 16.0 / 9.0 };
                for seed in 1..6 {
                    let e = start(kind, &moment, seed);
                    let (out, back) = (e.duration(), e.return_from());
                    assert!((0.2..4.0).contains(&out) && back > 0.2 && back <= out, "{kind:?}: {out} s, back {back} s");
                    let loud = |s: &Scene| s.sprites.iter().filter(|s| s.alpha > 0.35).count();
                    let ends = [("start", e.scene(0.0, false)), ("end", e.scene(out - 0.001, false)), ("return", e.scene(back, true)), ("back", e.scene(0.001, true))];
                    for (what, scene) in &ends {
                        // Instant Transmission starts with its speed lines at once.
                        let at_once = kind == Kind::Sweep && matches!(*what, "start" | "return");
                        assert!((loud(scene) <= 1 || at_once) && scene.flash < 0.05 && scene.vignette < 0.05, "{kind:?} {what}: {} sprites, flash {}", loud(scene), scene.flash);
                    }
                    if let (Some(a), Some(b)) = (ends[0].1.sweep, ends[1].1.sweep) {
                        assert!(a.progress <= 0.01 && b.progress >= 0.99, "{kind:?}: {} to {}", a.progress, b.progress);
                    }
                    for i in 0..60 {
                        for (t, returning) in [(out * i as f32 / 60.0, false), (back * i as f32 / 60.0, true)] {
                            for s in e.scene(t, returning).sprites {
                                let all = [s.pos[0], s.pos[1], s.size, s.angle, s.blur[0], s.blur[1], s.phase, s.alpha, s.extra[0], s.extra[1]];
                                assert!(all.iter().all(|v| v.is_finite()) && s.size > 0.0 && (0.0..=1.0).contains(&s.alpha), "{kind:?} at {t}: {s:?}");
                            }
                        }
                    }
                }
            }
        }
    }
}
