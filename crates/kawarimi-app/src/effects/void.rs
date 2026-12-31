//! Infinite Void: a sphere of space opens from behind the person's head and
//! swallows the room; they turn to starlight in it, and it closes on nobody.
//! All of it is drawn by `void_at` in shaders/moves.wgsl.

use super::{Body, Edge, GLOW_BLUE, Moment, Rng, SPRITE_EMBER, Scene, Sprite, Sweep, Transition, corner, smoothstep};

const TIME: f32 = 2.7;
const MOTES: usize = 170;

/// A mote of their light, drawn into the hole.
struct Mote {
    from: [f32; 2],
    born: f32,
    life: f32,
    turn: f32,
    size: f32,
    seed: f32,
}

pub struct InfiniteVoid {
    origin: [f32; 2],
    reach: f32,
    motes: Vec<Mote>,
}

impl InfiniteVoid {
    pub fn new(moment: &Moment<'_>, seed: u32) -> Self {
        let mut rng = Rng::new(u64::from(seed) * 0x51_3a07 + 3);
        let body = Body::find(moment, MOTES, &mut rng);
        let origin = [body.origin[0].clamp(0.3, moment.aspect - 0.3), body.origin[1].clamp(0.3, 0.6)];
        let motes = body
            .points
            .into_iter()
            .map(|from| Mote { from, born: TIME * rng.range(0.38, 0.62), life: rng.range(0.3, 0.75), turn: rng.range(0.6, 1.8), size: rng.range(0.004, 0.012), seed: rng.unit() })
            .collect();
        Self { origin, reach: corner(origin, moment.aspect), motes }
    }
}

impl Transition for InfiniteVoid {
    fn duration(&self) -> f32 {
        TIME
    }

    fn scene(&self, t: f32, _: bool) -> Scene {
        let k = (t / TIME).clamp(0.0, 1.0);
        let sprites = self
            .motes
            .iter()
            .filter_map(|m| {
                let age = (t - m.born) / m.life;
                if !(0.0..1.0).contains(&age) {
                    return None;
                }
                // Round and in, faster the nearer it is.
                let rel = [m.from[0] - self.origin[0], m.from[1] - self.origin[1]];
                let (s, c) = (m.turn * age * age).sin_cos();
                let left = 1.0 - age * age;
                Some(Sprite {
                    pos: [self.origin[0] + (c * rel[0] - s * rel[1]) * left, self.origin[1] + (s * rel[0] + c * rel[1]) * left],
                    size: m.size,
                    alpha: smoothstep(0.0, 0.2, age) * (1.0 - smoothstep(0.7, 1.0, age)),
                    kind: SPRITE_EMBER,
                    seed: m.seed,
                    extra: [GLOW_BLUE, 0.0],
                    ..Sprite::default()
                })
            })
            .collect();
        Scene { sweep: Some(Sweep { progress: k, edge: Edge::Void, origin: self.origin, reach: self.reach, seed: 0 }), sprites, ..Scene::default() }
    }

    fn whole(&self, t: f32, _: bool) -> f32 {
        // While space covers all of the room.
        smoothstep(0.36, 0.6, t / TIME)
    }
}
