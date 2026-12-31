//! Flash Step: the person is gone to the side faster than the eye follows,
//! and the images they leave behind come apart in lines. Drawn by `step_at`
//! in shaders/moves.wgsl, with a few lines of speed over it.

use std::f32::consts::FRAC_PI_2;

use super::{Body, Edge, Moment, Rng, SPRITE_STREAK, Scene, Sprite, Sweep, Transition, smoothstep};

const TIME: f32 = 0.85;
const LINES: usize = 26;

struct Line {
    y: f32,
    from: f32,
    born: f32,
    speed: f32,
    size: f32,
    pale: f32,
}

pub struct FlashStep {
    centre: [f32; 2],
    /// Which way they go: 1 to the right of the camera's picture.
    way: f32,
    lines: Vec<Line>,
    seed: u32,
}

impl FlashStep {
    pub fn new(moment: &Moment<'_>, seed: u32) -> Self {
        let mut rng = Rng::new(u64::from(seed) * 0x19_c44b + 7);
        let body = Body::find(moment, LINES, &mut rng);
        // Across the longer side of the picture: as in `step_at`.
        let way = if body.centre[0] > 0.5 * moment.aspect { -1.0 } else { 1.0 };
        let lines = body
            .points
            .iter()
            .map(|p| Line { y: p[1], from: p[0], born: TIME * rng.range(0.2, 0.42), speed: rng.range(3.5, 6.5), size: rng.range(0.1, 0.26), pale: f32::from(u8::from(rng.unit() > 0.35)) })
            .collect();
        Self { centre: body.centre, way, lines, seed: seed & 0xffff }
    }
}

impl Transition for FlashStep {
    fn duration(&self) -> f32 {
        TIME
    }

    fn scene(&self, t: f32, _: bool) -> Scene {
        let sprites = self
            .lines
            .iter()
            .filter_map(|l| {
                let age = (t - l.born) / 0.24;
                (0.0..1.0).contains(&age).then(|| Sprite {
                    pos: [l.from + self.way * l.speed * age * 0.24, l.y],
                    size: l.size,
                    // Lying along the way they go.
                    angle: FRAC_PI_2,
                    alpha: smoothstep(0.0, 0.2, age) * (1.0 - age) * 0.8,
                    phase: 0.011,
                    kind: SPRITE_STREAK,
                    extra: [1.0, l.pale],
                    ..Sprite::default()
                })
            })
            .collect();
        Scene { sweep: Some(Sweep { progress: (t / TIME).clamp(0.0, 1.0), edge: Edge::Step, origin: self.centre, reach: 1.0, seed: self.seed }), sprites, ..Scene::default() }
    }
}
