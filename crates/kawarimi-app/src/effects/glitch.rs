//! Glitch: the person comes apart like a bad signal, a block at a time. Drawn
//! by `glitch_at` in shaders/moves.wgsl.

use super::{Body, Edge, Moment, Rng, Scene, Sweep, Transition};

const TIME: f32 = 1.3;

pub struct Glitch {
    centre: [f32; 2],
    seed: u32,
}

impl Glitch {
    pub fn new(moment: &Moment<'_>, seed: u32) -> Self {
        let mut rng = Rng::new(u64::from(seed));
        Self { centre: Body::find(moment, 0, &mut rng).centre, seed: seed & 0xffff }
    }
}

impl Transition for Glitch {
    fn duration(&self) -> f32 {
        TIME
    }

    fn scene(&self, t: f32, _: bool) -> Scene {
        Scene { sweep: Some(Sweep { progress: (t / TIME).clamp(0.0, 1.0), edge: Edge::Glitch, origin: self.centre, reach: 1.0, seed: self.seed }), ..Scene::default() }
    }
}
