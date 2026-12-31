//! Decay: the person crumbles from one side to the other into dust of their
//! own colours, which greys and blows away.

use super::{Body, Dissolve, Moment, Rng, SPRITE_DUST, Scene, Sprite, Transition, noise::Front, smoothstep};

const FLAKES: usize = 5200;
/// How long the front takes to cross them.
const CRUMBLE: f32 = 1.55;
const LONGEST: f32 = 1.05;
/// Width of the greying ahead of the front, in front values.
const GREY: f32 = 0.13;

struct Flake {
    home: [f32; 2],
    born: f32,
    life: f32,
    v: [f32; 2],
    sway: [f32; 3],
    size: f32,
    spin: f32,
    seed: f32,
}

pub struct Decay {
    front: Front,
    /// Where it first meets them and last leaves them, in front values.
    span: [f32; 2],
    flakes: Vec<Flake>,
}

/// The front's progress `t` seconds in, for a body between `low` and `high`.
fn progress(t: f32, [low, high]: [f32; 2]) -> f32 {
    let k = (t / CRUMBLE).clamp(0.0, 1.0);
    // Clear of the whole picture at both ends.
    if k <= 0.0 {
        return -GREY - 0.01;
    }
    if k >= 1.0 {
        return 1.0 + GREY + 0.01;
    }
    let from = low - GREY;
    from + (high + GREY - from) * k * (0.55 + 0.45 * k)
}

/// When the front reaches front value `d`: `progress` backwards.
fn reached(d: f32, [low, high]: [f32; 2]) -> f32 {
    let from = low - GREY;
    let p = ((d - from) / (high + GREY - from)).clamp(0.0, 1.0);
    // 0.45 k² + 0.55 k = p
    CRUMBLE * ((0.55f32 * 0.55 + 4.0 * 0.45 * p).sqrt() - 0.55) / 0.9
}

impl Decay {
    pub fn new(moment: &Moment<'_>, seed: u32) -> Self {
        let mut rng = Rng::new(u64::from(seed) * 0x7d_4e19 + 41);
        let body = Body::find(moment, FLAKES, &mut rng);
        // From the upper corner on one side, towards the wind.
        let way = if rng.unit() > 0.5 { 1.0 } else { -1.0 };
        let far = |sign: f32| body.points.iter().map(|p| (p[0] - body.centre[0]) * sign).fold(0.15, f32::max);
        let origin = [body.centre[0] + way * far(way), (body.origin[1] - 0.25).max(0.0)];
        let reach = body.points.iter().map(|p| (p[0] - origin[0]).hypot(p[1] - origin[1])).fold(0.3, f32::max);
        let front = Front { origin, reach, spread: 0.72, scale: 15.0, seed: seed & 0xffff };
        let span = body.points.iter().map(|&p| front.value(p)).fold([1.0f32, 0.0f32], |[low, high], d| [low.min(d), high.max(d)]);
        let span = if span[0] < span[1] { span } else { [0.0, 1.0] };
        let flakes = body
            .points
            .iter()
            .map(|&home| Flake {
                home,
                born: reached(front.value(home), span) + rng.range(-0.03, 0.03),
                life: rng.range(0.35, LONGEST),
                v: [way * rng.range(0.1, 0.62), rng.range(-0.34, 0.06)],
                sway: [rng.range(0.004, 0.03), rng.range(2.0, 7.0), rng.range(0.0, std::f32::consts::TAU)],
                size: if rng.unit() > 0.93 { rng.range(0.006, 0.010) } else { rng.range(0.0022, 0.0055) },
                spin: rng.range(-6.0, 6.0),
                seed: rng.unit(),
            })
            .collect();
        Self { front, span, flakes }
    }
}

impl Transition for Decay {
    fn duration(&self) -> f32 {
        CRUMBLE + LONGEST * 0.75
    }

    fn return_from(&self) -> f32 {
        CRUMBLE + LONGEST * 0.5
    }

    fn scene(&self, t: f32, returning: bool) -> Scene {
        // The last of it thins out at whichever end the empty picture is.
        let end = if returning { smoothstep(0.0, 0.3, self.return_from() - t) } else { 1.0 - smoothstep(self.duration() - 0.35, self.duration(), t) };
        let sprites = self
            .flakes
            .iter()
            .filter_map(|f| {
                let age = t - f.born;
                if !(0.0..f.life).contains(&age) || t <= 0.0 {
                    return None;
                }
                let k = age / f.life;
                // It hangs a moment, then the wind has it.
                let gone = age * k * (1.4 - 0.4 * k);
                let sway = f.sway[0] * k * (f.sway[1] * age + f.sway[2]).sin();
                Some(Sprite {
                    pos: [f.home[0] + f.v[0] * gone + sway, f.home[1] + f.v[1] * gone + 0.5 * sway + 0.05 * age * age],
                    size: f.size * (1.0 - 0.55 * k),
                    angle: f.spin * age,
                    alpha: smoothstep(0.0, 0.05, age) * (1.0 - k * k) * end,
                    phase: 0.25 + 0.75 * smoothstep(0.0, 0.8, k),
                    kind: SPRITE_DUST,
                    seed: f.seed,
                    extra: f.home,
                    ..Sprite::default()
                })
            })
            .collect();
        let dissolve = Dissolve { front: self.front, progress: progress(t, self.span), edge: GREY, edge_color: [0.085, 0.076, 0.071], glow_color: [0.0; 3] };
        Scene { dissolve: Some(dissolve), sprites, ..Scene::default() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flakes_leave_as_the_front_reaches_them() {
        for span in [[0.0, 1.0], [0.3, 0.8]] {
            for d in [0.3, 0.45, 0.6, 0.8] {
                let p = progress(reached(d, span), span);
                assert!((p - d).abs() < 1e-3, "{d}: {p}");
            }
            assert!(progress(0.0, span) < -GREY && progress(CRUMBLE, span) > 1.0 + GREY);
        }
    }
}
