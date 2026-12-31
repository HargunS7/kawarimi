//! Hydrification: the person turns to clear water from the ground up, holds
//! their shape for a moment, and falls as a wave. The water is drawn by
//! `water_at` in shaders/moves.wgsl; the drops are here.

use super::{Body, Edge, Moment, Rng, SPRITE_DROP, Scene, Sprite, Sweep, Transition, smoothstep};

const TIME: f32 = 2.0;
const DROPS: usize = 150;

struct Drop {
    from: [f32; 2],
    v: [f32; 2],
    born: f32,
    size: f32,
}

pub struct Hydrify {
    centre: [f32; 2],
    drops: Vec<Drop>,
    seed: u32,
}

impl Hydrify {
    pub fn new(moment: &Moment<'_>, seed: u32) -> Self {
        let mut rng = Rng::new(u64::from(seed) * 0x35_08cd + 19);
        let body = Body::find(moment, DROPS, &mut rng);
        let drops = body
            .points
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let size = rng.range(0.005, 0.016);
                if i % 3 == 0 {
                    // Shaken loose as they come down.
                    return Drop { from: p, v: [rng.range(-0.3, 0.3), rng.range(-0.4, 0.1)], born: TIME * (0.5 + 0.16 * p[1] + rng.range(0.0, 0.1)), size };
                }
                // Thrown up where they land.
                let side = (p[0] - body.centre[0]) * 1.6;
                Drop { from: [p[0], 1.02], v: [side + rng.range(-0.4, 0.4), rng.range(-1.7, -0.5)], born: TIME * rng.range(0.62, 0.8), size }
            })
            .collect();
        Self { centre: body.centre, drops, seed: seed & 0xffff }
    }
}

impl Transition for Hydrify {
    fn duration(&self) -> f32 {
        TIME
    }

    fn scene(&self, t: f32, returning: bool) -> Scene {
        let k = (t / TIME).clamp(0.0, 1.0);
        let sprites = self
            .drops
            .iter()
            .filter_map(|d| {
                let age = t - d.born;
                let pos = [d.from[0] + d.v[0] * age, d.from[1] + d.v[1] * age + 2.4 * age * age];
                if age <= 0.0 || pos[1] > 1.05 {
                    return None;
                }
                let v = [d.v[0], d.v[1] + 4.8 * age];
                let turned = if returning { std::f32::consts::PI } else { 0.0 };
                Some(Sprite {
                    pos,
                    size: d.size,
                    angle: v[0].atan2(-v[1]) + turned,
                    alpha: smoothstep(0.0, 0.05, age) * (1.0 - smoothstep(0.93, 1.0, k)),
                    kind: SPRITE_DROP,
                    ..Sprite::default()
                })
            })
            .collect();
        Scene { sweep: Some(Sweep { progress: k, edge: Edge::Water, origin: self.centre, reach: 1.0, seed: self.seed }), sprites, ..Scene::default() }
    }
}
