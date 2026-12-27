//! Kamui: space twists into the person's right eye, as a space-time
//! technique would take them, and shrinks to a point of light, leaving the
//! background. Coming back, it unwinds out of the eye. It follows the eye as
//! they move.

use super::{Body, Edge, Moment, Rng, SPRITE_EMBER, Scene, Sprite, Sweep, Transition, smoothstep};

const CLOSE_TIME: f32 = 0.95;
/// The spark left where it closed.
const AFTER: f32 = 0.3;
const MOTES: usize = 90;

struct Mote {
    /// Where it circles: how far out as a share of the rift's edge, and at
    /// what angle at the start.
    out: f32,
    angle: f32,
    size: f32,
    born: f32,
    seed: f32,
}

pub struct SpiralRift {
    origin: [f32; 2],
    /// From the origin to the picture's farthest corner.
    reach: f32,
    aspect: f32,
    motes: Vec<Mote>,
}

/// The person's right eye, on the left of the camera's picture, in height
/// units.
fn eye(moment: &Moment<'_>) -> Option<[f32; 2]> {
    let face = moment.faces.first()?;
    let eye = if face.right_eye.x < face.left_eye.x { face.right_eye } else { face.left_eye };
    let (w, h) = moment.frame_size;
    Some([eye.x / w as f32 * moment.aspect, eye.y / h as f32])
}

/// Where the rift closes, kept a little inside the picture, and how far that
/// is from its farthest corner.
fn centred([x, y]: [f32; 2], aspect: f32) -> ([f32; 2], f32) {
    let origin = [x.clamp(0.2, aspect - 0.2), y.clamp(0.15, 0.85)];
    let reach = [[0.0, 0.0], [aspect, 0.0], [0.0, 1.0], [aspect, 1.0]].iter().map(|c: &[f32; 2]| (c[0] - origin[0]).hypot(c[1] - origin[1])).fold(0.0, f32::max);
    (origin, reach)
}

fn progress(t: f32) -> f32 {
    smoothstep(0.0, CLOSE_TIME, t)
}

/// The rift's edge, as a share of its reach: as in fs_composite.
fn radius(progress: f32) -> f32 {
    1.06 * (1.0 - progress).powf(1.25)
}

impl SpiralRift {
    pub fn new(moment: &Moment<'_>, seed: u32) -> Self {
        let mut rng = Rng::new(u64::from(seed) * 0x3a_0c17 + 13);
        let (origin, reach) = centred(eye(moment).unwrap_or_else(|| Body::find(moment, 0, &mut rng).centre), moment.aspect);
        let motes = (0..MOTES)
            .map(|_| Mote { out: rng.range(0.9, 1.35), angle: rng.range(0.0, std::f32::consts::TAU), size: rng.range(0.005, 0.014), born: rng.range(0.1, 0.6), seed: rng.unit() })
            .collect();
        Self { origin, reach, aspect: moment.aspect, motes }
    }
}

impl Transition for SpiralRift {
    fn duration(&self) -> f32 {
        CLOSE_TIME + AFTER
    }

    fn return_from(&self) -> f32 {
        CLOSE_TIME + AFTER * 0.5
    }

    fn follow(&mut self, moment: &Moment<'_>) {
        let Some(at) = eye(moment) else { return };
        // Most of the way each frame: close behind the head, without its
        // jitter.
        let to = [0, 1].map(|i| self.origin[i] + (at[i] - self.origin[i]) * 0.6);
        (self.origin, self.reach) = centred(to, self.aspect);
    }

    fn scene(&self, t: f32, _: bool) -> Scene {
        let k = progress(t);
        let r = radius(k) * self.reach;
        let mut sprites: Vec<Sprite> = self
            .motes
            .iter()
            .filter(|m| t < CLOSE_TIME && t > m.born)
            .map(|m| {
                let a = m.angle + 7.0 * k * k;
                let d = r * m.out;
                Sprite {
                    pos: [self.origin[0] + d * a.cos(), self.origin[1] + d * a.sin()],
                    size: m.size,
                    alpha: smoothstep(m.born, m.born + 0.12, t) * (1.0 - smoothstep(CLOSE_TIME - 0.12, CLOSE_TIME, t)),
                    kind: SPRITE_EMBER,
                    seed: m.seed,
                    extra: [-1.0, 0.0],
                    ..Sprite::default()
                }
            })
            .collect();
        // A glint as it closes.
        let glint = smoothstep(CLOSE_TIME - 0.25, CLOSE_TIME - 0.05, t) * (1.0 - smoothstep(CLOSE_TIME, CLOSE_TIME + AFTER * 0.5, t));
        if glint > 0.0 {
            sprites.push(Sprite { pos: self.origin, size: 0.05 + 0.13 * glint, alpha: glint, kind: SPRITE_EMBER, seed: 0.5, extra: [-1.0, 0.0], ..Sprite::default() });
        }
        Scene { sweep: Some(Sweep { progress: k, edge: Edge::Rift, origin: self.origin, seed: 0 }), sprites, ..Scene::default() }
    }
}
