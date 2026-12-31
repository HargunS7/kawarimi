//! Cleave: slashes cross the person too fast to see who made them, there is a
//! still moment, and they come apart along the cuts. Drawn by `cleave_at` in
//! shaders/moves.wgsl.

use super::{Body, Edge, GLOW_RED, Moment, Rng, SPRITE_SPARK, Scene, Sprite, Sweep, Transition, View, smoothstep};

const TIME: f32 = 1.75;
const SPARKS: usize = 70;

struct Spark {
    from: [f32; 2],
    v: [f32; 2],
    born: f32,
    life: f32,
    size: f32,
}

pub struct Cleave {
    origin: [f32; 2],
    sparks: Vec<Spark>,
    seed: u32,
}

impl Cleave {
    pub fn new(moment: &Moment<'_>, seed: u32) -> Self {
        let mut rng = Rng::new(u64::from(seed) * 0x2b_90f1 + 17);
        let body = Body::find(moment, SPARKS, &mut rng);
        let sparks = body
            .points
            .iter()
            .map(|&from| {
                let (s, c) = rng.range(0.0, std::f32::consts::TAU).sin_cos();
                let speed = rng.range(0.25, 1.1);
                Spark { from, v: [speed * c, speed * s - 0.25], born: TIME * rng.range(0.42, 0.52), life: rng.range(0.18, 0.5), size: rng.range(0.008, 0.02) }
            })
            .collect();
        Self { origin: body.origin, sparks, seed: seed & 0xffff }
    }
}

impl Transition for Cleave {
    fn duration(&self) -> f32 {
        TIME
    }

    fn return_from(&self) -> f32 {
        TIME * 0.95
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
                let v = [s.v[0], s.v[1] + 1.8 * age];
                let turned = if returning { std::f32::consts::PI } else { 0.0 };
                Some(Sprite {
                    pos: [s.from[0] + s.v[0] * age, s.from[1] + (s.v[1] + 0.9 * age) * age],
                    size: s.size,
                    angle: v[0].atan2(-v[1]) + turned,
                    alpha: smoothstep(0.0, 0.03, age) * (1.0 - age / s.life),
                    kind: SPRITE_SPARK,
                    extra: [GLOW_RED, 9.0],
                    ..Sprite::default()
                })
            })
            .collect();
        // The room darkens for the cuts, and is knocked as they open.
        let gloom = 0.6 * smoothstep(0.0, 0.12, k) * (1.0 - smoothstep(0.55, 0.85, k));
        let since = t - TIME * 0.42;
        let knock = if returning || since < 0.0 { 0.0 } else { 0.011 * (-since * 11.0).exp() };
        let view = View { gloom, jolt: [knock * (since * 70.0).cos(), 0.6 * knock * (since * 57.0).sin()], ..View::default() };
        Scene { view, sweep: Some(Sweep { progress: k, edge: Edge::Cleave, origin: self.origin, reach: 1.0, seed: self.seed }), sprites, ..Scene::default() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_room_is_as_it_was_before_and_after() {
        let cleave = Cleave { origin: [0.8, 0.5], sparks: Vec::new(), seed: 3 };
        for returning in [false, true] {
            for t in [0.0, TIME] {
                let view = cleave.scene(t, returning).view;
                assert!(view.gloom == 0.0 && view.jolt.iter().all(|v| v.abs() < 1e-4), "{view:?}");
            }
        }
        let at = |k: f32| cleave.scene(TIME * k, false).view;
        let [x, y] = at(0.43).jolt;
        assert!(at(0.35).gloom > 0.5 && at(0.35).jolt == [0.0; 2] && x.hypot(y) > 0.004, "{x} {y}");
    }
}
