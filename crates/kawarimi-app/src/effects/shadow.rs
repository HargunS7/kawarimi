//! Shadow Exchange: the person is swallowed by their own shadow, which looks
//! back for a moment with lit eyes and sinks into the floor. The shadow is
//! drawn by `shadow_at` in shaders/moves.wgsl.

use super::{Body, Edge, GLOW_VIOLET, Moment, Rng, SPRITE_EMBER, Scene, Sprite, Sweep, Transition, View, smoothstep};

const TIME: f32 = 2.0;
const MOTES: usize = 130;

struct Mote {
    p0: [f32; 2],
    born: f32,
    life: f32,
    rise: f32,
    sway: [f32; 3],
    size: f32,
    seed: f32,
}

pub struct ShadowSink {
    centre: [f32; 2],
    /// Where their eyes are, and how big to draw them.
    eyes: Vec<([f32; 2], f32)>,
    motes: Vec<Mote>,
    seed: u32,
}

/// How far down the shadow has sunk: as in `shadow_at`.
fn sunk(k: f32) -> f32 {
    1.12 * smoothstep(0.42, 0.96, k).powf(1.5)
}

fn eyes(moment: &Moment<'_>) -> Vec<([f32; 2], f32)> {
    let Some(face) = moment.faces.first() else { return Vec::new() };
    let (w, h) = moment.frame_size;
    let place = |x: f32, y: f32| [x / w as f32 * moment.aspect, y / h as f32];
    let (a, b) = (place(face.left_eye.x, face.left_eye.y), place(face.right_eye.x, face.right_eye.y));
    let size = ((a[0] - b[0]).hypot(a[1] - b[1]) * 0.36).clamp(0.008, 0.06);
    vec![(a, size), (b, size)]
}

impl ShadowSink {
    pub fn new(moment: &Moment<'_>, seed: u32) -> Self {
        let mut rng = Rng::new(u64::from(seed) * 0x63_11d5 + 29);
        let body = Body::find(moment, MOTES, &mut rng);
        let motes = body
            .points
            .iter()
            .map(|&p0| Mote {
                // The darkness climbs, so what is low gives off motes first.
                born: TIME * (0.08 + 0.26 * (1.0 - p0[1]) + rng.range(0.0, 0.34)),
                p0,
                life: rng.range(0.35, 0.8),
                rise: rng.range(0.12, 0.42),
                sway: [rng.range(0.004, 0.022), rng.range(3.0, 8.0), rng.range(0.0, std::f32::consts::TAU)],
                size: rng.range(0.004, 0.013),
                seed: rng.unit(),
            })
            .collect();
        Self { centre: body.centre, eyes: eyes(moment), motes, seed: seed & 0xffff }
    }
}

impl Transition for ShadowSink {
    fn duration(&self) -> f32 {
        TIME
    }

    fn follow(&mut self, moment: &Moment<'_>) {
        let now = eyes(moment);
        if self.eyes.is_empty() {
            self.eyes = now;
        } else {
            for (eye, new) in self.eyes.iter_mut().zip(now) {
                for i in 0..2 {
                    eye.0[i] += (new.0[i] - eye.0[i]) * 0.6;
                }
                eye.1 = new.1;
            }
        }
    }

    fn scene(&self, t: f32, _: bool) -> Scene {
        let k = (t / TIME).clamp(0.0, 1.0);
        let mut sprites: Vec<Sprite> = self
            .motes
            .iter()
            .filter_map(|m| {
                let age = (t - m.born) / m.life;
                if !(0.0..1.0).contains(&age) || k > 0.94 {
                    return None;
                }
                let s = age * m.life;
                Some(Sprite {
                    pos: [m.p0[0] + m.sway[0] * (m.sway[1] * s + m.sway[2]).sin(), m.p0[1] + sunk(m.born / TIME) - m.rise * s],
                    size: m.size * (1.0 - 0.6 * age),
                    alpha: smoothstep(0.0, 0.15, age) * (1.0 - age) * (1.0 - smoothstep(0.86, 0.94, k)),
                    kind: SPRITE_EMBER,
                    seed: m.seed,
                    extra: [GLOW_VIOLET, 0.0],
                    ..Sprite::default()
                })
            })
            .collect();
        // Its eyes, open while it is whole.
        let lit = smoothstep(0.36, 0.44, k) * (1.0 - smoothstep(0.78, 0.86, k));
        if lit > 0.0 {
            sprites.extend(self.eyes.iter().map(|&(at, size)| Sprite {
                pos: [at[0], at[1] + sunk(k)],
                size: size * 1.5,
                alpha: lit,
                kind: SPRITE_EMBER,
                seed: 0.5,
                extra: [GLOW_VIOLET, 0.0],
                ..Sprite::default()
            }));
        }
        // The light goes out of the room while it is there.
        let view = View { gloom: 0.62 * smoothstep(0.03, 0.34, k) * (1.0 - smoothstep(0.72, 0.96, k)), ..View::default() };
        Scene { view, sweep: Some(Sweep { progress: k, edge: Edge::Shadow, origin: self.centre, reach: 1.0, seed: self.seed }), sprites, ..Scene::default() }
    }
}
