//! Portal: a ring of sparks is drawn in the air before the person, opens on
//! the room without them, and grows until it has passed over everything. The
//! ring is drawn by `portal_at` in shaders/moves.wgsl; its sparks are here.

use std::f32::consts::{PI, TAU};

use super::{Body, Edge, Moment, Rng, SPRITE_SPARK, Scene, Sprite, Sweep, Transition, corner, smoothstep};

const TIME: f32 = 1.9;
const SPARKS: usize = 420;

struct Spark {
    born: f32,
    life: f32,
    /// Where on the ring, from the top, clockwise, 0..1 round.
    at: f32,
    speed: f32,
    out: f32,
    size: f32,
    long: f32,
}

pub struct SparkPortal {
    origin: [f32; 2],
    reach: f32,
    sparks: Vec<Spark>,
    seed: u32,
}

/// The ring's radius: as in `portal_at`.
fn ring(k: f32, reach: f32) -> f32 {
    let grown = smoothstep(0.3, 1.0, k);
    0.2 * smoothstep(0.0, 0.1, k) + (1.12 * reach - 0.2) * grown * grown
}

impl SparkPortal {
    pub fn new(moment: &Moment<'_>, seed: u32) -> Self {
        let mut rng = Rng::new(u64::from(seed) * 0x6e_2f83 + 23);
        let body = Body::find(moment, 0, &mut rng);
        let origin = [body.centre[0].clamp(0.3, moment.aspect - 0.3), (0.5 * (body.centre[1] + body.origin[1])).clamp(0.3, 0.65)];
        let sparks = (0..SPARKS)
            .map(|_| {
                let k = rng.range(0.03, 0.86);
                // While the ring is being drawn they come off its lead.
                let drawn = smoothstep(0.02, 0.27, k);
                let at = if k < 0.27 && rng.unit() > 0.35 { drawn - rng.range(0.0, 0.06) } else { rng.unit() * drawn };
                // All are out before the photo has come, and so before it goes.
                Spark { born: k * TIME, life: rng.range(0.14, 0.42).min((0.91 - k) * TIME), at, speed: rng.range(0.35, 1.25), out: rng.range(-0.05, 0.6), size: rng.range(0.008, 0.022), long: rng.range(6.0, 13.0) }
            })
            .collect();
        Self { origin, reach: corner(origin, moment.aspect), sparks, seed: seed & 0xffff }
    }
}

impl Transition for SparkPortal {
    fn duration(&self) -> f32 {
        TIME
    }

    fn return_from(&self) -> f32 {
        TIME * 0.92
    }

    fn scene(&self, t: f32, returning: bool) -> Scene {
        let k = (t / TIME).clamp(0.0, 1.0);
        let sprites = self
            .sparks
            .iter()
            .filter_map(|s| {
                let age = t - s.born;
                if !(0.0..s.life).contains(&age) {
                    return None;
                }
                let r = ring(s.born / TIME, self.reach);
                let (sin, cos) = (s.at * TAU).sin_cos();
                // Along the ring, a little outwards, and falling.
                let v = [s.speed * cos + s.out * sin, s.speed * sin - s.out * cos + 1.5 * age];
                let turned = if returning { PI } else { 0.0 };
                Some(Sprite {
                    pos: [self.origin[0] + r * sin + (s.speed * cos + s.out * sin) * age, self.origin[1] - r * cos + (s.speed * sin - s.out * cos) * age + 0.75 * age * age],
                    size: s.size,
                    angle: v[0].atan2(-v[1]) + turned,
                    alpha: smoothstep(0.0, 0.03, age) * (1.0 - age / s.life),
                    kind: SPRITE_SPARK,
                    extra: [1.0 - 0.7 * age / s.life, s.long],
                    ..Sprite::default()
                })
            })
            .collect();
        Scene { sweep: Some(Sweep { progress: k, edge: Edge::Portal, origin: self.origin, reach: self.reach, seed: self.seed }), sprites, ..Scene::default() }
    }

    fn whole(&self, t: f32, _: bool) -> f32 {
        // The ring brings the photo with it; outside it is still the camera.
        f32::from(u8::from(t >= TIME))
    }
}
