//! Ember Burn: the picture catches fire along the bottom and burns away
//! upwards, like paper, to the background behind it. Coming back, the fire
//! runs down again and leaves the picture whole.

use std::f32::consts::TAU;

use super::{Edge, Moment, Rng, SPRITE_EMBER, Scene, Sprite, Sweep, Transition, smoothstep};

const EMBERS: usize = 220;
const BURN_TIME: f32 = 1.25;
/// The embers left in the air after the fire is out.
const AFTER: f32 = 0.55;

struct Ember {
    born: f32,
    p0: [f32; 2],
    rise: f32,
    /// Side to side: size, rate, start.
    sway: [f32; 3],
    drift: f32,
    size: f32,
    life: f32,
    seed: f32,
}

pub struct EmberBurn {
    embers: Vec<Ember>,
    seed: u32,
}

/// How far up the fire is, `t` seconds in: slow to catch, then steady.
fn progress(t: f32) -> f32 {
    let k = (t / BURN_TIME).clamp(0.0, 1.0);
    k * k * (1.6 - 0.6 * k)
}

impl EmberBurn {
    pub fn new(moment: &Moment<'_>, seed: u32) -> Self {
        let mut rng = Rng::new(u64::from(seed) * 0x2f_6e2b + 5);
        let embers = (0..EMBERS)
            .map(|_| {
                let born = BURN_TIME * rng.range(0.08, 0.97);
                Ember {
                    born,
                    // About where the fire is then.
                    p0: [rng.range(0.0, moment.aspect), 1.0 - progress(born) + rng.range(-0.06, 0.08)],
                    rise: rng.range(0.15, 0.6),
                    sway: [rng.range(0.005, 0.03), rng.range(3.0, 9.0), rng.range(0.0, TAU)],
                    drift: rng.range(-0.1, 0.1),
                    size: if rng.unit() > 0.9 { rng.range(0.016, 0.026) } else { rng.range(0.005, 0.013) },
                    life: rng.range(0.35, 0.9),
                    seed: rng.unit(),
                }
            })
            .collect();
        Self { embers, seed }
    }
}

impl Transition for EmberBurn {
    fn duration(&self) -> f32 {
        BURN_TIME + AFTER
    }

    fn return_from(&self) -> f32 {
        BURN_TIME
    }

    fn scene(&self, t: f32, returning: bool) -> Scene {
        let end = if returning { smoothstep(0.0, 0.15, BURN_TIME - t) } else { 1.0 - smoothstep(BURN_TIME + AFTER - 0.2, BURN_TIME + AFTER, t) };
        let sprites = self
            .embers
            .iter()
            .filter_map(|e| {
                let age = t - e.born;
                if !(0.0..e.life).contains(&age) {
                    return None;
                }
                let k = age / e.life;
                Some(Sprite {
                    pos: [e.p0[0] + e.drift * age + e.sway[0] * (e.sway[1] * age + e.sway[2]).sin(), e.p0[1] - e.rise * age * (1.0 + 0.4 * k)],
                    size: e.size * (1.0 - 0.5 * k),
                    alpha: smoothstep(0.0, 0.06, age) * (1.0 - k * k) * end,
                    kind: SPRITE_EMBER,
                    seed: e.seed,
                    extra: [1.0 - k, 0.0],
                    ..Sprite::default()
                })
            })
            .collect();
        Scene { sweep: Some(Sweep { progress: progress(t), edge: Edge::Burn, origin: [0.0; 2], reach: 1.0, seed: self.seed }), sprites, ..Scene::default() }
    }
}
