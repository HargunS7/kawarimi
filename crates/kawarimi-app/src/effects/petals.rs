//! Senbonzakura: a gust full of blossom petals blows across the picture, and
//! behind it the person is gone. Coming back, the gust blows the other way.

use std::f32::consts::{PI, TAU};

use super::{Edge, Moment, Rng, SPRITE_PETAL, Scene, Sprite, Sweep, Transition, blur, smoothstep};

/// Petals in the thick of the gust, and stragglers all about it.
const THICK: usize = 330;
const LOOSE: usize = 130;
/// When the line that turns the picture starts across, and how long it takes.
const CROSS_START: f32 = 0.25;
const CROSS_TIME: f32 = 0.95;
const DURATION: f32 = 1.7;
/// How far past the picture's sides the line runs, as a share of its width.
const OVER: f32 = 0.2;
/// How much the line leans: how far left its foot is of its head, in heights.
/// As in fs_composite.
const LEAN: f32 = 0.35;
const SHUTTER: f32 = 0.35 / 30.0;
const MAX_BLUR: f32 = 0.9;

struct Petal {
    /// How far ahead of the line it flies, in heights.
    ahead: f32,
    y: f32,
    /// How much slower or faster than the line, as a share.
    pace: f32,
    /// Up and down: size, rate, start.
    wave: [f32; 3],
    fall: f32,
    size: f32,
    spin: f32,
    angle0: f32,
    /// How fast it tumbles, showing its thin side.
    tumble: f32,
    tumble0: f32,
    seed: f32,
}

pub struct PetalStorm {
    petals: Vec<Petal>,
    aspect: f32,
    seed: u32,
}

fn progress(t: f32) -> f32 {
    ((t - CROSS_START) / CROSS_TIME).clamp(0.0, 1.0)
}

impl PetalStorm {
    pub fn new(moment: &Moment<'_>, seed: u32) -> Self {
        let mut rng = Rng::new(u64::from(seed) * 0x51_7cc1 + 3);
        let mut petals: Vec<Petal> = (0..THICK + LOOSE)
            .map(|i| {
                let thick = i < THICK;
                // Two draws added up bunch the thick ones about the line.
                let ahead = if thick { (rng.unit() + rng.unit() - 1.0) * 0.36 } else { rng.range(-0.75, 0.55) };
                let near = rng.unit();
                Petal {
                    ahead,
                    y: rng.range(-0.08, 1.08),
                    pace: if thick { rng.range(-0.06, 0.06) } else { rng.range(-0.3, 0.2) },
                    wave: [rng.range(0.01, 0.06), rng.range(3.0, 8.0), rng.range(0.0, TAU)],
                    fall: rng.range(-0.05, 0.16),
                    size: if near > 0.94 { rng.range(0.06, 0.1) } else if thick { rng.range(0.024, 0.05) } else { rng.range(0.01, 0.03) },
                    spin: rng.range(-5.0, 5.0),
                    angle0: rng.range(0.0, TAU),
                    tumble: rng.range(4.0, 11.0),
                    tumble0: rng.range(0.0, TAU),
                    seed: rng.unit(),
                }
            })
            .collect();
        // Nearer ones in front.
        petals.sort_by(|a, b| a.size.total_cmp(&b.size));
        Self { petals, aspect: moment.aspect, seed }
    }

    fn pos(&self, p: &Petal, t: f32) -> [f32; 2] {
        // The line's place, carrying on at the same speed past either end.
        let speed = (1.0 + 2.0 * OVER) * self.aspect / CROSS_TIME;
        let mid = CROSS_START + CROSS_TIME / 2.0;
        let line = self.aspect / 2.0 + speed * (1.0 + p.pace) * (t - mid);
        let y = p.y + p.wave[0] * (p.wave[1] * t + p.wave[2]).sin() + p.fall * (t - mid);
        [line + p.ahead - LEAN * (y - 0.5), y]
    }
}

impl Transition for PetalStorm {
    fn duration(&self) -> f32 {
        DURATION
    }

    fn scene(&self, t: f32, _: bool) -> Scene {
        // The last stragglers fade at both ends.
        let fade = smoothstep(0.0, 0.12, t) * (1.0 - smoothstep(DURATION - 0.25, DURATION, t));
        let sprites = self
            .petals
            .iter()
            .filter_map(|p| {
                let pos = self.pos(p, t);
                let margin = p.size * 2.0;
                if !(-margin..self.aspect + margin).contains(&pos[0]) || !(-margin..1.0 + margin).contains(&pos[1]) {
                    return None;
                }
                let h = 1.0 / 240.0;
                let (a, b) = (self.pos(p, t - h), self.pos(p, t + h));
                let v = [(b[0] - a[0]) / (2.0 * h), (b[1] - a[1]) / (2.0 * h)];
                let angle = (p.angle0 + p.spin * t) % (2.0 * PI);
                Some(Sprite {
                    pos,
                    size: p.size,
                    angle,
                    blur: blur(v, angle, p.size, SHUTTER, MAX_BLUR),
                    phase: p.tumble0 + p.tumble * t,
                    alpha: fade,
                    kind: SPRITE_PETAL,
                    seed: p.seed,
                    extra: [0.0; 2],
                })
            })
            .collect();
        Scene { sweep: Some(Sweep { progress: progress(t), edge: Edge::Gust, origin: [0.0; 2], reach: 1.0, seed: self.seed }), sprites, ..Scene::default() }
    }
}
