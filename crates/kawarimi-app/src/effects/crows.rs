//! Crow Clone: the person darkens into a flock of crows that bursts out of
//! them and flies off, leaving the background. Played backwards, the flock
//! flies in and becomes the person again.

use std::f32::consts::TAU;

use super::noise::Front;
use super::{Body, Dissolve, Moment, Rng, SPRITE_BIRD, SPRITE_FEATHER, Scene, Sprite, Transition, normalize, smoothstep};

const BIRDS: usize = 150;
/// Of those, the ones that fly close past the camera.
const CLOSE: usize = 7;
const FEATHERS: usize = 60;
/// When the front starts across the person, and how long it takes.
const FRONT_START: f32 = 0.06;
const FRONT_TIME: f32 = 0.7;
/// Width of the darkening band ahead of the front, in front values.
const EDGE: f32 = 0.3;
/// How long the birds' motion blur lasts. Much shorter than a real camera's
/// shutter: blur along the flight path smears the wings away, and a crow
/// that reads as a crow matters more than a true blur.
const SHUTTER: f32 = 0.2 / 30.0;
/// Most motion blur, in sprite half-widths.
const MAX_BLUR: f32 = 0.18;
/// The turn, in height units a second squared, that a bird leans into at
/// 45 degrees.
const LEAN_AT: f32 = 1.6;
/// The most a bird leans, in radians.
const MAX_LEAN: f32 = 0.8;

struct Bird {
    born: f32,
    /// The middle of the flock, which it circles as it leaves.
    centre: [f32; 2],
    /// Where it starts, from there.
    p0: [f32; 2],
    v0: [f32; 2],
    acc: [f32; 2],
    /// How far round the flock's middle it circles, in radians, and how
    /// soon it breaks away.
    swirl: [f32; 2],
    /// Side-to-side weave: size, rate (radians per second), start.
    weave: [f32; 3],
    size: f32,
    /// How much bigger the bird gets as it flies (it comes towards the camera).
    grow: f32,
    flap_rate: f32,
    flap0: f32,
    /// When it stops beating to glide, and for how long, by its age.
    glide: [f32; 2],
    life: f32,
    seed: f32,
}

struct Feather {
    born: f32,
    p0: [f32; 2],
    v0: [f32; 2],
    drag: f32,
    fall: f32,
    flutter: [f32; 3],
    spin: f32,
    angle0: f32,
    size: f32,
    life: f32,
    seed: f32,
}

pub struct CrowScatter {
    front: Front,
    birds: Vec<Bird>,
    feathers: Vec<Feather>,
    duration: f32,
    return_from: f32,
}

/// The front's progress `t` seconds in.
fn progress(t: f32) -> f32 {
    -EDGE + (1.0 + 2.0 * EDGE) * ((t - FRONT_START) / FRONT_TIME).clamp(0.0, 1.0)
}

/// When the front reaches front value `d`.
fn reached(d: f32) -> f32 {
    FRONT_START + FRONT_TIME * (d + EDGE) / (1.0 + 2.0 * EDGE)
}

/// The sprite angle that points along `v`; see [`Sprite::angle`].
fn heading([x, y]: [f32; 2]) -> f32 {
    x.atan2(-y)
}

/// Motion blur for a crow or feather: see [`blur`](super::blur).
fn blur(v: [f32; 2], angle: f32, size: f32) -> [f32; 2] {
    super::blur(v, angle, size, SHUTTER, MAX_BLUR)
}

impl Bird {
    fn pos(&self, age: f32) -> [f32; 2] {
        let dir = normalize(self.v0.map(|v| v + 1e-6));
        let side = [-dir[1], dir[0]];
        let w = self.weave[0] * (self.weave[1] * age + self.weave[2]).sin() * smoothstep(0.0, 0.25, age);
        let straight = [0, 1].map(|i| self.p0[i] + self.v0[i] * age + 0.5 * self.acc[i] * age * age + side[i] * w);
        let (s, c) = (self.swirl[0] * (1.0 - (-self.swirl[1] * age).exp())).sin_cos();
        [self.centre[0] + c * straight[0] - s * straight[1], self.centre[1] + s * straight[0] + c * straight[1]]
    }

    /// When the bird is last in the picture.
    fn last_seen(&self, aspect: f32) -> f32 {
        let margin = self.size * self.grow.max(1.0) * 1.2;
        (0..=(self.life * 60.0) as u32)
            .rev()
            .map(|i| i as f32 / 60.0)
            .find(|&age| {
                let [x, y] = self.pos(age);
                (-margin..aspect + margin).contains(&x) && (-margin..1.0 + margin).contains(&y)
            })
            .map_or(self.born, |age| self.born + age)
    }

    fn sprite(&self, t: f32, returning: bool) -> Option<Sprite> {
        let age = t - self.born;
        if age < 0.0 || age > self.life {
            return None;
        }
        let pos = self.pos(age);
        let h = 1.0 / 240.0;
        let (a, b) = (self.pos(age - h), self.pos(age + h));
        let v = [(b[0] - a[0]) / (2.0 * h), (b[1] - a[1]) / (2.0 * h)];
        // Bursts out small, then grows as it comes towards the camera.
        let near = (age / 1.2).min(1.0);
        let size = self.size * (0.55 + 0.45 * smoothstep(0.0, 0.12, age)) * (1.0 + (self.grow - 1.0) * near * near);
        let alpha = smoothstep(0.0, 0.05, age) * (1.0 - smoothstep(self.life - 0.25, self.life, age));
        // Played backwards the bird flies the other way, so it faces round.
        let angle = heading(v) + if returning { std::f32::consts::PI } else { 0.0 };
        // It leans into its turns. Backwards in time it speeds up the same
        // way, so only which side that is changes, as it faces round.
        let here = [0, 1].map(|i| (a[i] + b[i] - 2.0 * pos[i]) / (h * h));
        let turn = here[0] * angle.cos() + here[1] * angle.sin();
        let lean = (turn / LEAN_AT).atan().clamp(-MAX_LEAN, MAX_LEAN);
        let gliding = smoothstep(self.glide[0], self.glide[0] + 0.1, age) * (1.0 - smoothstep(self.glide[0] + self.glide[1], self.glide[0] + self.glide[1] + 0.12, age));
        Some(Sprite {
            pos,
            size,
            angle,
            blur: blur(v, angle, size),
            // Beats faster while taking off.
            phase: self.flap0 + TAU * self.flap_rate * (age + 0.08 * (1.0 - (-age * 6.0).exp())),
            alpha,
            kind: SPRITE_BIRD,
            seed: self.seed,
            extra: [1.0 - 0.9 * gliding, lean],
        })
    }
}

impl Feather {
    fn pos(&self, age: f32) -> [f32; 2] {
        let k = self.drag;
        let drift = (1.0 - (-k * age).exp()) / k;
        let flutter = self.flutter[0] * (self.flutter[1] * age + self.flutter[2]).sin();
        [self.p0[0] + self.v0[0] * drift + flutter, self.p0[1] + self.v0[1] * drift + self.fall * age * age.min(1.0)]
    }

    fn sprite(&self, t: f32) -> Option<Sprite> {
        let age = t - self.born;
        if age < 0.0 || age > self.life {
            return None;
        }
        let h = 1.0 / 240.0;
        let (a, b) = (self.pos(age - h), self.pos(age + h));
        let v = [(b[0] - a[0]) / (2.0 * h), (b[1] - a[1]) / (2.0 * h)];
        let angle = self.angle0 + self.spin * age + 0.7 * (self.flutter[1] * age + self.flutter[2]).cos();
        let alpha = smoothstep(0.0, 0.08, age) * (1.0 - smoothstep(self.life - 0.4, self.life, age));
        Some(Sprite {
            pos: self.pos(age),
            size: self.size,
            angle,
            blur: blur(v, angle, self.size),
            phase: 0.0,
            alpha: alpha * 0.9,
            kind: SPRITE_FEATHER,
            seed: self.seed,
            extra: [0.0; 2],
        })
    }
}

impl CrowScatter {
    pub fn new(moment: &Moment<'_>, seed: u32) -> Self {
        let mut rng = Rng::new(u64::from(seed) * 0x9e37_79b9 + 7);
        let body = Body::find(moment, BIRDS + FEATHERS, &mut rng);
        let front = Front { origin: body.origin, reach: body.reach, spread: 0.6, scale: 13.0, seed };
        let up = [0.0, -1.0];
        // The whole flock circles the same way, whichever it is this time.
        let way = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
        let mut birds = Vec::with_capacity(BIRDS);
        let mut feathers = Vec::with_capacity(FEATHERS);
        for (i, &p0) in body.points.iter().enumerate() {
            let out = normalize([p0[0] - body.centre[0], p0[1] - body.centre[1]]);
            let born = reached(front.value(p0)) + rng.range(-0.02, 0.04);
            let wander = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
            if i < BIRDS {
                let dir = normalize([0, 1].map(|k| out[k] * 0.9 + up[k] * 0.65 + wander[k] * 0.45));
                let close = i < CLOSE;
                let (speed, push) = if close { (rng.range(0.1, 0.25), rng.range(1.1, 1.7)) } else { (rng.range(0.08, 0.3), rng.range(0.8, 2.3)) };
                // A bigger bird beats its wings slower. At 30 frames a second
                // anything past about 7 beats turns to flicker.
                let size = if close { rng.range(0.07, 0.09) } else { rng.range(0.04, 0.078) };
                let grow = if close { rng.range(3.2, 4.6) } else if rng.unit() < 0.6 { rng.range(1.1, 1.9) } else { rng.range(0.4, 0.8) };
                birds.push(Bird {
                    // Out just before the front, to cover it.
                    born: (born - 0.1).max(0.0),
                    centre: body.centre,
                    p0: [p0[0] - body.centre[0], p0[1] - body.centre[1]],
                    v0: dir.map(|d| d * speed),
                    acc: [dir[0] * push, dir[1] * push - 0.25],
                    weave: [rng.range(0.004, 0.014), rng.range(5.0, 9.0), rng.range(0.0, TAU)],
                    swirl: [way * rng.range(0.5, 1.5), rng.range(1.2, 2.2)],
                    size,
                    grow,
                    flap_rate: if close { rng.range(3.0, 3.8) } else { (0.27 / size).clamp(3.8, 6.5) * rng.range(0.9, 1.1) },
                    flap0: rng.range(0.0, TAU),
                    glide: [rng.range(0.45, 1.1), rng.range(0.15, 0.45)],
                    life: rng.range(1.25, 1.75),
                    seed: rng.unit(),
                });
            } else {
                let dir = normalize([0, 1].map(|k| out[k] + wander[k] * 0.8));
                let speed = rng.range(0.1, 0.35);
                feathers.push(Feather {
                    born,
                    p0,
                    v0: dir.map(|d| d * speed),
                    drag: rng.range(2.0, 4.0),
                    fall: rng.range(0.04, 0.1),
                    flutter: [rng.range(0.006, 0.02), rng.range(3.0, 6.0), rng.range(0.0, TAU)],
                    spin: rng.range(-3.0, 3.0),
                    angle0: rng.range(0.0, TAU),
                    size: rng.range(0.01, 0.022),
                    life: rng.range(1.1, 1.8),
                    seed: rng.unit(),
                });
            }
        }
        // The ones that come closest are drawn last, in front.
        birds.sort_by(|a, b| (a.size * a.grow).total_cmp(&(b.size * b.grow)));
        let ends = birds.iter().map(|b| b.born + b.life).chain(feathers.iter().map(|f| f.born + f.life));
        let duration = ends.fold(FRONT_START + FRONT_TIME + 0.1, f32::max);
        // The way back starts when nine birds in ten have flown out of the
        // picture; the rest fade in.
        let mut last_seen: Vec<f32> = birds.iter().map(|b| b.last_seen(moment.aspect)).collect();
        last_seen.sort_by(f32::total_cmp);
        let return_from = last_seen.get(last_seen.len() * 9 / 10).copied().unwrap_or(duration).clamp(FRONT_START + FRONT_TIME + 0.1, duration);
        Self { front, birds, feathers, duration, return_from }
    }
}

impl Transition for CrowScatter {
    fn duration(&self) -> f32 {
        self.duration
    }

    fn return_from(&self) -> f32 {
        self.return_from
    }

    fn scene(&self, t: f32, returning: bool) -> Scene {
        let end = if returning { self.return_from } else { self.duration };
        // On the way back, whatever is still about when it starts fades in.
        let fade = if returning { smoothstep(0.0, 0.15, self.return_from - t) } else { 1.0 };
        // Feathers first, so birds pass in front of them.
        let sprites = self
            .feathers
            .iter()
            .filter_map(|f| f.sprite(t))
            .chain(self.birds.iter().filter_map(|b| b.sprite(t, returning)))
            .map(|s| Sprite { alpha: s.alpha * fade, ..s })
            .collect();
        let vignette = 0.3 * smoothstep(0.0, 0.35, t) * (1.0 - smoothstep(end * 0.55, end, t));
        Scene {
            dissolve: Some(Dissolve {
                front: self.front,
                progress: progress(t),
                edge: EDGE,
                edge_color: [0.006, 0.006, 0.009],
                glow_color: [0.0; 3],
            }),
            sprites,
            vignette,
            ..Scene::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kawarimi_vision::PersonMask;

    fn person() -> PersonMask {
        let (width, height) = (256, 144);
        let data = (0..width * height)
            .map(|i| {
                let (x, y) = ((i % width) as f32, (i / width) as f32);
                let head = ((x - 128.0) / 18.0).powi(2) + ((y - 50.0) / 24.0).powi(2) < 1.0;
                let body = (x - 128.0).abs() < 50.0 && y > 75.0;
                if head || body { 1.0 } else { 0.0 }
            })
            .collect();
        PersonMask { width, height, data }
    }

    #[test]
    fn birds_face_where_they_fly_both_ways() {
        let mask = person();
        let moment = Moment { mask: Some(&mask), faces: &[], frame_size: (1280, 720), aspect: 16.0 / 9.0 };
        let crows = CrowScatter::new(&moment, 7);
        assert_eq!(crows.birds.len(), BIRDS);
        assert!(crows.return_from() > FRONT_START + FRONT_TIME && crows.return_from() <= crows.duration());
        let dot = |a: [f32; 2], b: [f32; 2]| a[0] * b[0] + a[1] * b[1];
        for bird in &crows.birds {
            let t = bird.born + bird.life * 0.5;
            let age = t - bird.born;
            let ahead = bird.pos(age + 0.01);
            let here = bird.pos(age);
            let moving = [ahead[0] - here[0], ahead[1] - here[1]];
            let facing = |s: Sprite| [s.angle.sin(), -s.angle.cos()];
            assert!(dot(moving, facing(bird.sprite(t, false).unwrap())) > 0.0, "faces forward leaving");
            // On the way back time runs backwards, so it flies the other way.
            assert!(dot(moving, facing(bird.sprite(t, true).unwrap())) < 0.0, "faces forward returning");
        }
        // Mid-way out there is a flock, and the front has passed most of the person.
        let mid = crows.scene(FRONT_START + FRONT_TIME * 0.7, false);
        assert!(mid.sprites.len() > BIRDS / 2, "only {} sprites", mid.sprites.len());
    }
}
