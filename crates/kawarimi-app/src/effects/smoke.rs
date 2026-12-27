//! Substitution Jutsu: a burst of smoke hides the person, and as it clears they are
//! gone and a log tumbles down where they stood. Coming back, a new burst
//! hides the spot and clears to show them again.
//!
//! The way back is a fresh burst rather than this one played backwards:
//! smoke drawn back into itself looks wrong. Only the swap under the smoke,
//! and the log, would run backwards, and the log is left out.

use std::f32::consts::TAU;

use super::noise::Front;
use super::{Body, Dissolve, Moment, Rng, SPRITE_LOG, SPRITE_PUFF, Scene, Sprite, Transition, blur, normalize, smoothstep};

/// Puffs that fill the person, and smaller ones thrown out around them.
const PUFFS: usize = 30;
const SPLASH: usize = 16;
/// Points inside the person the puffs are picked from.
const CANDIDATES: usize = 600;
/// How long the burst takes to spread from the face to the farthest puff.
const BURST: f32 = 0.06;
/// When the swap starts under the smoke, and how long it takes.
const SWAP_START: f32 = 0.18;
const SWAP_TIME: f32 = 0.14;
/// Width of the band ahead of the swap where the person turns smoke-coloured.
const EDGE: f32 = 0.12;
/// When the smoke over the log starts to clear; the rest follows, the
/// farther away the later, by up to `CLEAR_SPREAD`.
const CLEAR_START: f32 = 0.38;
const CLEAR_SPREAD: f32 = 0.25;
/// The part of a puff, as a share of its size, that is solid smoke until
/// it starts to clear: a little inside `PUFF_CORE` in `shaders/sprites.wgsl`.
const SOLID: f32 = 0.5;
/// How far round the person's mask the swap reaches: see `grown_mask` in
/// `shaders/composite.wgsl`, with a little to spare.
const MARGIN: f32 = 0.035;
/// How fast a puff swells to full size: a time constant, in seconds.
const GROW: f32 = 0.04;
/// Linear colour the person turns as the swap passes: the smoke's.
const SMOKE: [f32; 3] = [0.55, 0.56, 0.58];
/// When the log, there since the swap, drops: about when the smoke round it
/// has thinned enough to see it.
const LOG_DROP: f32 = 0.72;
/// Gravity on the log, in heights per second squared: less than real for a
/// person-sized log in a head-and-shoulders picture.
const GRAVITY: f32 = 2.0;
const LOG_SHUTTER: f32 = 0.5 / 30.0;
const LOG_MAX_BLUR: f32 = 0.3;

struct Puff {
    born: f32,
    p0: [f32; 2],
    v0: [f32; 2],
    drag: f32,
    /// Upward pull, in heights per second squared: smoke rises.
    rise: f32,
    size: f32,
    /// Share of its full size it starts at.
    start: f32,
    /// When it starts to clear, and how long that takes.
    clear: [f32; 2],
    /// How far it drifts while it clears.
    drift: [f32; 2],
    /// How much darker it is, 0..1: the bottom of the cloud is in shadow.
    tone: f32,
    /// How fast its outline boils.
    boil: f32,
    alpha: f32,
    seed: f32,
}

impl Puff {
    fn cleared(&self, t: f32) -> f32 {
        ((t - self.clear[0]) / self.clear[1]).clamp(0.0, 1.0)
    }

    fn pos(&self, t: f32) -> [f32; 2] {
        let age = t - self.born;
        let k = (1.0 - (-self.drag * age).exp()) / self.drag;
        // Drifting only once it clears keeps the swap covered.
        let c = self.cleared(t);
        let drift = c * (2.0 - c);
        [
            self.p0[0] + self.v0[0] * k + self.drift[0] * drift,
            self.p0[1] + self.v0[1] * k - 0.5 * self.rise * age * age + self.drift[1] * drift,
        ]
    }

    fn size(&self, age: f32) -> f32 {
        self.size * (self.start + (1.0 - self.start) * (1.0 - (-age / GROW).exp())) * (1.0 + 0.3 * age)
    }

    fn end(&self) -> f32 {
        self.clear[0] + self.clear[1]
    }

    fn sprite(&self, t: f32) -> Option<Sprite> {
        let age = t - self.born;
        if age < 0.0 || t >= self.end() {
            return None;
        }
        let cleared = self.cleared(t);
        let alpha = self.alpha * smoothstep(0.0, 0.03, age) * (1.0 - smoothstep(0.4, 1.0, cleared));
        Some(Sprite {
            pos: self.pos(t),
            size: self.size(age),
            // It rolls slowly over as it goes.
            angle: (self.seed - 0.5) * 0.9 * age,
            blur: [0.0; 2],
            phase: self.boil * age,
            alpha,
            kind: SPRITE_PUFF,
            seed: self.seed,
            extra: [cleared, self.tone],
        })
    }
}

/// What the person leaves behind: a log where they were, that hangs there
/// a moment as the smoke thins, then hops and tumbles down out of the picture.
struct Log {
    born: f32,
    drop: f32,
    p0: [f32; 2],
    v0: [f32; 2],
    angle0: f32,
    spin: f32,
    /// Half its length.
    size: f32,
    seed: f32,
    /// When it has fallen out of the picture.
    gone: f32,
}

impl Log {
    fn sprite(&self, t: f32) -> Option<Sprite> {
        let age = t - self.born;
        if age < 0.0 || t >= self.gone {
            return None;
        }
        let fall = (t - self.drop).max(0.0);
        let v = if fall > 0.0 { [self.v0[0], self.v0[1] + GRAVITY * fall] } else { [0.0; 2] };
        let angle = self.angle0 + self.spin * fall;
        Some(Sprite {
            pos: [self.p0[0] + self.v0[0] * fall, self.p0[1] + self.v0[1] * fall + 0.5 * GRAVITY * fall * fall],
            size: self.size,
            angle,
            blur: blur(v, angle, self.size, LOG_SHUTTER, LOG_MAX_BLUR),
            phase: 0.0,
            alpha: smoothstep(0.0, 0.03, age),
            kind: SPRITE_LOG,
            seed: self.seed,
            extra: [0.0; 2],
        })
    }
}

pub struct SmokeSwap {
    front: Front,
    /// In drawing order: the splash first, then the cloud from the top down,
    /// so the lower puffs are in front.
    puffs: Vec<Puff>,
    log: Log,
    /// When the last puff has cleared.
    smoke_end: f32,
    duration: f32,
}

/// Picks `n` of `points`, spread out as evenly as possible (farthest-point
/// sampling), starting with the one nearest `start`. Also returns how far
/// the farthest point is from the nearest one picked.
fn spread_out(points: &[[f32; 2]], n: usize, start: [f32; 2]) -> (Vec<[f32; 2]>, f32) {
    let dist = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
    let mut nearest = vec![f32::INFINITY; points.len()];
    let mut picked = Vec::with_capacity(n);
    let mut next = (0..points.len()).min_by(|&a, &b| dist(points[a], start).total_cmp(&dist(points[b], start)));
    while let Some(i) = next.filter(|_| picked.len() < n) {
        let p = points[i];
        picked.push(p);
        for (d, &q) in nearest.iter_mut().zip(points) {
            *d = d.min(dist(p, q));
        }
        // Stop early if every point has been picked.
        next = (0..points.len()).max_by(|&a, &b| nearest[a].total_cmp(&nearest[b])).filter(|&j| nearest[j] > 0.0);
    }
    let fill = nearest.iter().copied().fold(0.0, f32::max);
    (picked, fill)
}

/// For each of `centres`, how far it is to the farthest of `points` that
/// are nearer to it than to any other centre.
fn cell_reach(points: &[[f32; 2]], centres: &[[f32; 2]]) -> Vec<f32> {
    let dist = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
    let mut reach = vec![0.0f32; centres.len()];
    for &p in points {
        let nearest = centres.iter().map(|&c| dist(p, c)).enumerate().min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((i, d)) = nearest {
            reach[i] = reach[i].max(d);
        }
    }
    reach
}

impl SmokeSwap {
    pub fn new(moment: &Moment<'_>, seed: u32) -> Self {
        let mut rng = Rng::new(u64::from(seed) * 0x2545_f491 + 11);
        let body = Body::find(moment, CANDIDATES, &mut rng);
        let mut candidates = body.points.clone();
        if candidates.is_empty() {
            // No one found: a burst the size of a head and shoulders where
            // they should be.
            for _ in 0..CANDIDATES {
                let (a, r) = (rng.range(0.0, TAU), rng.unit().sqrt());
                candidates.push([body.origin[0] + 0.22 * r * a.cos(), body.origin[1] + 0.3 * r * a.sin()]);
            }
        }
        let dist = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
        let out = |p: [f32; 2]| normalize([p[0] - body.centre[0], p[1] - body.centre[1]]);
        // The log takes the person's place about chest high, and the smoke
        // there clears first.
        let log_size = (0.3 * body.reach).clamp(0.13, 0.24);
        let log_at = [(body.origin[0] + body.centre[0]) / 2.0, ((body.origin[1] + body.centre[1]) / 2.0).min(0.62)];

        let (mut picked, fill) = spread_out(&candidates, PUFFS, body.origin);
        // Nudged off the even spacing, so the cloud does not form rows.
        for p in &mut picked {
            let (a, r) = (rng.range(0.0, TAU), rng.range(0.0, 0.35) * fill);
            *p = [p[0] + r * a.cos(), p[1] + r * a.sin()];
        }
        // Every puff big enough that the points nearer it than any other,
        // and the margin round the person, are inside its solid middle.
        let cells = cell_reach(&candidates, &picked);
        let base = (fill + MARGIN) * 1.1 / SOLID;
        let (top, bottom) = picked.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(t, b), p| (t.min(p[1]), b.max(p[1])));

        let mut splash = Vec::with_capacity(SPLASH);
        for _ in 0..SPLASH {
            let p0 = candidates[(rng.next_u64() % candidates.len() as u64) as usize];
            let dir = out(p0);
            let speed = rng.range(0.7, 1.3);
            splash.push(Puff {
                born: rng.range(0.0, 0.05),
                p0,
                v0: [dir[0] * speed, dir[1] * speed - 0.2],
                drag: rng.range(7.0, 9.0),
                rise: rng.range(0.05, 0.15),
                size: base * rng.range(0.35, 0.6),
                start: 0.5,
                clear: [rng.range(0.2, 0.3), rng.range(0.35, 0.55)],
                drift: [dir[0] * 0.05, dir[1] * 0.05 - 0.03],
                tone: 0.3,
                boil: rng.range(1.6, 2.8),
                alpha: rng.range(0.85, 0.95),
                seed: rng.unit(),
            });
        }
        let mut cloud: Vec<(f32, Puff)> = picked
            .iter()
            .zip(&cells)
            .map(|(&p0, &cell)| {
                let from_face = dist(p0, body.origin) / body.reach;
                let from_log = dist(p0, log_at) / body.reach;
                let dir = out(p0);
                let (speed, drift) = (rng.range(0.05, 0.2), rng.range(0.04, 0.12));
                let puff = Puff {
                    born: BURST * from_face.min(1.0) + rng.range(0.0, 0.02),
                    p0,
                    v0: dir.map(|d| d * speed),
                    drag: rng.range(4.0, 7.0),
                    rise: rng.range(0.05, 0.15),
                    size: ((cell.max(0.5 * fill) + MARGIN) * 1.1 / SOLID * rng.range(1.0, 1.4)).max(0.07),
                    start: rng.range(0.4, 0.5),
                    clear: [CLEAR_START + CLEAR_SPREAD * from_log.min(1.0) + rng.range(0.0, 0.08), rng.range(0.5, 0.8)],
                    drift: [dir[0] * drift, dir[1] * drift - 0.04],
                    tone: ((p0[1] - top) / (bottom - top).max(1e-3)).clamp(0.0, 1.0),
                    boil: rng.range(1.2, 2.4),
                    alpha: rng.range(0.94, 0.98),
                    seed: rng.unit(),
                };
                (p0[1] + rng.range(-0.3, 0.3) * fill, puff)
            })
            .collect();
        // Lower puffs in front, roughly: the cloud heaps up like a mound.
        cloud.sort_by(|a, b| a.0.total_cmp(&b.0));
        let puffs: Vec<Puff> = splash.into_iter().chain(cloud.into_iter().map(|(_, p)| p)).collect();
        let smoke_end = puffs.iter().map(Puff::end).fold(SWAP_START + SWAP_TIME, f32::max);

        let born = SWAP_START + SWAP_TIME;
        let v0 = [rng.range(-0.1, 0.1), rng.range(-0.35, -0.25)];
        // It is gone once its top, wherever it has turned, is below the picture.
        let below = log_at[1] - log_size * 1.05 - 1.0;
        let falls_for = (-v0[1] + (v0[1] * v0[1] - 2.0 * GRAVITY * below).sqrt()) / GRAVITY;
        let log = Log {
            born,
            drop: LOG_DROP,
            p0: log_at,
            v0,
            angle0: rng.range(-0.35, 0.35),
            spin: rng.range(0.8, 1.8) * if rng.unit() < 0.5 { -1.0 } else { 1.0 },
            size: log_size,
            seed: rng.unit(),
            gone: LOG_DROP + falls_for,
        };
        let front = Front { origin: body.origin, reach: body.reach, spread: 0.6, scale: 5.0, seed };
        let duration = smoke_end.max(log.gone);
        Self { front, puffs, log, smoke_end, duration }
    }
}

impl Transition for SmokeSwap {
    fn duration(&self) -> f32 {
        self.duration
    }

    fn return_from(&self) -> f32 {
        self.smoke_end
    }

    fn scene(&self, t: f32, returning: bool) -> Scene {
        // Time since the burst; on the way back `t` counts down.
        let u = if returning { self.smoke_end - t } else { t };
        let mut sprites = Vec::with_capacity(self.puffs.len() + 1);
        if !returning {
            sprites.extend(self.log.sprite(u));
        }
        sprites.extend(self.puffs.iter().filter_map(|p| p.sprite(u)));
        let swap = (1.0 + 2.0 * EDGE) * ((u - SWAP_START) / SWAP_TIME).clamp(0.0, 1.0);
        let progress = if returning { 1.0 + EDGE - swap } else { swap - EDGE };
        Scene {
            dissolve: Some(Dissolve { front: self.front, progress, edge: EDGE, edge_color: SMOKE, glow_color: [0.0; 3] }),
            sprites,
            vignette: 0.0,
            ..Scene::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::noise::fbm;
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

    const ASPECT: f32 = 16.0 / 9.0;

    /// How much of the point `q` a puff hides: `puff` in
    /// `shaders/sprites.wgsl`, less its anti-aliasing.
    fn cover(s: &Sprite, q: [f32; 2]) -> f32 {
        let (dx, dy) = ((q[0] - s.pos[0]) / s.size, (s.pos[1] - q[1]) / s.size);
        let (sin, cos) = s.angle.sin_cos();
        let p = [cos * dx - sin * dy, sin * dx + cos * dy];
        let (seed, boil, cleared) = (s.seed, s.phase, s.extra[0]);
        let k = (seed * 65535.0) as u32;
        let r = p[0].hypot(p[1]);
        let eaten = if cleared > 0.0 { cleared * (0.25 + 1.1 * fbm([p[0] * 2.6 + seed * 13.0, p[1] * 2.6 + boil * 0.3], k + 11)) } else { 0.0 };
        let w = [fbm([p[0] * 1.8, p[1] * 1.8 + boil * 0.45], k + 3) - 0.5, fbm([p[0] * 1.8 + 5.2, p[1] * 1.8 - boil * 0.35], k + 5) - 0.5];
        let v = [p[0] + 0.6 * w[0], p[1] + 0.6 * w[1]];
        let billow = 0.8 * fbm([v[0] * 2.6, v[1] * 2.6 - boil * 0.5], k) + 0.2 * fbm([v[0] * 6.0 + boil * 0.4, v[1] * 6.0 - boil * 0.8], k + 7);
        let d = 0.78 - v[0].hypot(v[1]) + (billow - 0.5) * 1.25 - eaten;
        let core = 1.0 - smoothstep(PUFF_CORE, PUFF_CORE + 0.26, r + eaten);
        let wisps = smoothstep(-0.04, 0.36, d);
        core.max(wisps) * (1.0 - smoothstep(0.9, 1.08, r)) * (1.0 - 0.3 * cleared) * s.alpha
    }

    /// As in `shaders/sprites.wgsl`.
    const PUFF_CORE: f32 = 0.56;

    fn moment(mask: Option<&PersonMask>) -> Moment<'_> {
        Moment { mask, faces: &[], frame_size: (1280, 720), aspect: ASPECT }
    }

    /// Both ways, the effect starts and ends on what `Effects` shows
    /// around it: the person there with nothing drawn, or fully gone.
    #[test]
    fn ends_match_shown_and_gone() {
        let mask = person();
        for m in [moment(Some(&mask)), moment(None)] {
            let smoke = SmokeSwap::new(&m, 3);
            assert!(smoke.puffs.len() == PUFFS + SPLASH, "{} puffs", smoke.puffs.len());
            assert!(smoke.return_from() <= smoke.duration());
            let shown = |s: &Scene| s.dissolve.unwrap().progress <= -EDGE;
            let gone = |s: &Scene| s.dissolve.unwrap().progress >= 1.0 + EDGE;
            let clear = |s: &Scene| s.sprites.iter().all(|p| p.alpha == 0.0);
            let start = smoke.scene(0.0, false);
            assert!(shown(&start) && clear(&start));
            let end = smoke.scene(smoke.duration(), false);
            assert!(gone(&end) && end.sprites.is_empty());
            let back = smoke.scene(smoke.return_from(), true);
            assert!(gone(&back) && clear(&back));
            let home = smoke.scene(0.0, true);
            assert!(shown(&home) && home.sprites.is_empty());
            // The log is only there on the way out.
            let mid = SWAP_START + SWAP_TIME;
            assert!(smoke.scene(mid, false).sprites.iter().any(|s| s.kind == SPRITE_LOG));
            assert!(!smoke.scene(smoke.return_from() - mid, true).sprites.iter().any(|s| s.kind == SPRITE_LOG));
        }
    }

    /// While the swap happens, every part of the person, and a margin
    /// round them, is behind solid smoke.
    #[test]
    fn smoke_hides_the_swap() {
        let mask = person();
        let smoke = SmokeSwap::new(&moment(Some(&mask)), 5);
        let (w, h) = (mask.width, mask.height);
        let margin = 0.03;
        assert!(margin < MARGIN);
        let near_person = |q: [f32; 2]| {
            (0..8).any(|i| {
                let a = i as f32 * TAU / 8.0;
                let p = [q[0] + margin * a.cos(), q[1] + margin * a.sin()];
                let (x, y) = ((p[0] / ASPECT * w as f32) as usize, (p[1] * h as f32) as usize);
                x < w && y < h && mask.data[y * w + x] > 0.5
            })
        };
        let points: Vec<[f32; 2]> = (0..h)
            .flat_map(|y| (0..w).map(move |x| [(x as f32 + 0.5) / w as f32 * ASPECT, (y as f32 + 0.5) / h as f32]))
            .filter(|&q| near_person(q))
            .collect();
        assert!(points.len() > 3000, "{} points", points.len());
        for k in 0..=10 {
            let u = SWAP_START - 0.01 + (SWAP_TIME + 0.03) * k as f32 / 10.0;
            // Only puffs that have not started to clear count as solid.
            let sprites: Vec<Sprite> = smoke.scene(u, false).sprites.into_iter().filter(|s| s.kind == SPRITE_PUFF && s.extra[0] == 0.0).collect();
            for q in &points {
                let through: f32 = sprites
                    .iter()
                    .filter(|s| (q[0] - s.pos[0]).hypot(q[1] - s.pos[1]) < SOLID * s.size)
                    .map(|s| 1.0 - s.alpha)
                    .product();
                assert!(through < 0.1, "at {u:.2} s, {:.0}% of the person shows through at {q:?}", through * 100.0);
            }
        }
    }

    /// The log is the point of the effect: it is in the picture, through
    /// thin smoke, for a good while before it falls out.
    #[test]
    fn log_shows_as_the_smoke_clears() {
        let mask = person();
        for m in [moment(Some(&mask)), moment(None)] {
            for seed in 0..8 {
                let smoke = SmokeSwap::new(&m, seed);
                let step = 1.0 / 60.0;
                let (mut run, mut longest, mut t) = (0.0f32, 0.0f32, 0.0);
                while t < smoke.duration() {
                    let scene = smoke.scene(t, false);
                    let seen = scene.sprites.iter().find(|s| s.kind == SPRITE_LOG).is_some_and(|log| {
                        let through: f32 = scene.sprites.iter().filter(|s| s.kind == SPRITE_PUFF).map(|s| 1.0 - cover(s, log.pos)).product();
                        log.pos[1] < 1.0 && (0.0..ASPECT).contains(&log.pos[0]) && through > 0.5
                    });
                    run = if seen { run + step } else { 0.0 };
                    longest = longest.max(run);
                    t += step;
                }
                assert!(longest >= 0.4, "seed {seed}: the log is in sight for only {longest:.2} s");
            }
        }
    }

    #[test]
    fn spread_out_covers_the_points() {
        let points: Vec<[f32; 2]> = (0..400).map(|i| [(i % 20) as f32 * 0.05, (i / 20) as f32 * 0.05]).collect();
        let (picked, fill) = spread_out(&points, 16, [0.5, 0.5]);
        assert_eq!(picked.len(), 16);
        let dist = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
        let farthest = points.iter().map(|&p| picked.iter().map(|&q| dist(p, q)).fold(f32::INFINITY, f32::min)).fold(0.0, f32::max);
        assert_eq!(fill, farthest);
        // At best, 16 points on a 4 x 4 grid leave none of the 0.95-wide
        // square more than 0.17 away; picking this way is within twice that.
        assert!(fill < 0.34, "fill {fill}");
        assert_eq!(spread_out(&points[..3], 16, [0.0, 0.0]).0.len(), 3);
    }
}
