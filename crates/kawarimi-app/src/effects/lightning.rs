//! Flying Thunder God: a bolt strikes the person, and in its flash they are
//! gone. Coming back, a new bolt leaves them standing there.
//!
//! One flash each way, which fades and never flickers: several a second can
//! set off seizures.

use super::{Body, Edge, Moment, Rng, SPRITE_BOLT, SPRITE_EMBER, Scene, Sprite, Sweep, Transition, smoothstep};

/// The bolt comes down, then the flash is brightest and hides the swap.
const STRIKE: f32 = 0.13;
const SWAP: f32 = 0.19;
const DURATION: f32 = 0.95;
const SPARKS: usize = 70;
/// The brightest the flash gets.
const BRIGHTEST: f32 = 0.97;

struct Spark {
    v0: [f32; 2],
    size: f32,
    life: f32,
    seed: f32,
}

struct Bolt {
    from: [f32; 2],
    born: f32,
    bright: f32,
    seed: f32,
}

pub struct LightningFlash {
    target: [f32; 2],
    bolts: Vec<Bolt>,
    sparks: Vec<Spark>,
}

/// How white the picture is `u` seconds after the start.
fn flash(u: f32) -> f32 {
    BRIGHTEST * smoothstep(STRIKE - 0.03, SWAP - 0.02, u) * (-(u - SWAP - 0.03).max(0.0) * 7.5).exp() * (1.0 - smoothstep(0.6, 0.85, u))
}

impl LightningFlash {
    pub fn new(moment: &Moment<'_>, seed: u32) -> Self {
        let mut rng = Rng::new(u64::from(seed) * 0x11_8d3f + 9);
        let body = Body::find(moment, 0, &mut rng);
        let target = [body.centre[0], (body.origin[1] + body.centre[1]) / 2.0];
        let bolts = (0..3)
            .map(|i| Bolt {
                from: [target[0] + rng.range(-0.35, 0.35) + (i as f32 - 1.0) * 0.3, -0.08],
                born: if i == 1 { 0.0 } else { rng.range(0.03, 0.06) },
                bright: if i == 1 { 1.0 } else { 0.45 },
                seed: rng.unit(),
            })
            .collect();
        let sparks = (0..SPARKS)
            .map(|_| {
                let (a, speed) = (rng.range(0.0, std::f32::consts::TAU), rng.range(0.3, 1.5));
                Spark { v0: [a.cos() * speed, a.sin() * speed - 0.4], size: rng.range(0.005, 0.014), life: rng.range(0.3, 0.7), seed: rng.unit() }
            })
            .collect();
        Self { target, bolts, sparks }
    }
}

impl Transition for LightningFlash {
    fn duration(&self) -> f32 {
        DURATION
    }

    fn scene(&self, t: f32, returning: bool) -> Scene {
        // A new strike on the way back, not this one undone.
        let u = if returning { DURATION - t } else { t };
        let swapped = u >= SWAP;
        let progress = if swapped != returning { 1.0 } else { 0.0 };
        let mut sprites = Vec::new();
        for b in &self.bolts {
            let age = u - b.born;
            // Gone soon after the flash starts to fade.
            let alpha = smoothstep(0.0, 0.02, age) * (1.0 - smoothstep(0.3, 0.55, u));
            if alpha <= 0.0 {
                continue;
            }
            let d = [self.target[0] - b.from[0], self.target[1] - b.from[1]];
            sprites.push(Sprite {
                pos: [b.from[0] + d[0] / 2.0, b.from[1] + d[1] / 2.0],
                size: d[0].hypot(d[1]) / 2.0,
                // Its top is ahead: it points back up to where it came from.
                angle: (-d[0]).atan2(d[1]),
                alpha,
                kind: SPRITE_BOLT,
                seed: b.seed,
                extra: [smoothstep(0.0, STRIKE - 0.02, age), b.bright],
                ..Sprite::default()
            });
        }
        for s in &self.sparks {
            let age = u - STRIKE;
            if !(0.0..s.life).contains(&age) {
                continue;
            }
            let k = age / s.life;
            let slide = (1.0 - (-3.0 * age).exp()) / 3.0;
            sprites.push(Sprite {
                pos: [self.target[0] + s.v0[0] * slide, self.target[1] + s.v0[1] * slide + 0.7 * age * age],
                size: s.size * (1.0 - 0.6 * k),
                alpha: 1.0 - k * k,
                kind: SPRITE_EMBER,
                seed: s.seed,
                // Below 0: blue-white rather than fire.
                extra: [-1.0, 0.0],
                ..Sprite::default()
            });
        }
        Scene { sweep: Some(Sweep { progress, edge: Edge::Cut, origin: self.target, reach: 1.0, seed: 0 }), flash: flash(u), sprites, ..Scene::default() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_flash_that_hides_the_swap() {
        let moment = Moment { mask: None, faces: &[], frame_size: (1280, 720), aspect: 16.0 / 9.0 };
        let e = LightningFlash::new(&moment, 1);
        for returning in [false, true] {
            let frames: Vec<Scene> = (0..=57).map(|i| i as f32 / 60.0).map(|u| e.scene(if returning { DURATION - u } else { u }, returning)).collect();
            let at = frames.windows(2).position(|w| w[0].sweep.unwrap().progress != w[1].sweep.unwrap().progress).unwrap();
            assert!(frames[at].flash > 0.85 && frames[at + 1].flash > 0.85, "swap seen: {} {}", frames[at].flash, frames[at + 1].flash);
            // Up once and down once.
            let turns = frames.windows(3).filter(|w| (w[1].flash - w[0].flash) * (w[2].flash - w[1].flash) < 0.0).count();
            assert!(turns <= 1, "{turns} turns");
        }
    }
}
