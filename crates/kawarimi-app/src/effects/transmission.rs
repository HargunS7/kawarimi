//! Instant Transmission: the photo of the empty room takes over all round the
//! person, and after a beat they are gone in one cut, with upright speed lines
//! left to fade where they stood. Coming back is the same backwards.

use super::{Edge, Moment, Rng, SPRITE_STREAK, Scene, Sprite, Sweep, Transition, smoothstep};

const DURATION: f32 = 0.25;
/// When the person goes: just long enough to be seen standing in the room.
const CUT: f32 = 0.045;
/// Leaving, the lines hold this long, then go out one by one, the first and
/// the last of them at these times.
const HOLD: f32 = 0.08;
const OUT: [f32; 2] = [0.17, 0.245];
const LINES: usize = 44;
/// How far the lines move while the effect runs, in the person's heights.
const DRIFT: f32 = 0.07;
/// Half the width of a line's quad, which holds its light too, in the
/// person's heights.
const QUAD: f32 = 0.016;
/// The person must cover this share of the picture to be drawn round.
const LEAST: f32 = 0.005;

struct Line {
    /// The middle of the line as leaving starts, in height units.
    pos: [f32; 2],
    half_length: f32,
    /// The quad's half-width, and the line's as a share of it.
    size: f32,
    weight: f32,
    /// 0 is ink, 1 pale.
    tone: f32,
    alpha: f32,
    /// When it has gone out, leaving.
    out: f32,
}

pub struct Transmission {
    lines: Vec<Line>,
    /// How far down the lines move, leaving, in height units.
    drift: f32,
}

/// The person's top and bottom rows in each column of the mask that has any of
/// them, with the column; nothing if there is hardly anyone.
fn columns(moment: &Moment<'_>) -> Vec<(usize, usize, usize)> {
    let Some(mask) = moment.mask else { return Vec::new() };
    let mut found = Vec::new();
    let mut covered = 0;
    for x in 0..mask.width {
        let mut ends = None;
        for y in 0..mask.height {
            if mask.data[y * mask.width + x] > 0.5 {
                covered += 1;
                ends = Some((ends.map_or(y, |(top, _)| top), y + 1));
            }
        }
        if let Some((top, bottom)) = ends {
            found.push((x, top, bottom));
        }
    }
    if (covered as f32) < LEAST * (mask.width * mask.height) as f32 {
        found.clear();
    }
    found
}

/// The lines over and just round the person, scaled to them, and how far they
/// drift.
fn lines_round(moment: &Moment<'_>, rng: &mut Rng) -> (Vec<Line>, f32) {
    let columns = columns(moment);
    let (Some(mask), Some(&(left, ..)), Some(&(right, ..))) = (moment.mask, columns.first(), columns.last()) else {
        return (Vec::new(), 0.0);
    };
    let aspect = moment.aspect;
    let rows = mask.height as f32;
    let top = columns.iter().map(|c| c.1).min().unwrap_or(0);
    let bottom = columns.iter().map(|c| c.2).max().unwrap_or(0);
    let tall = ((bottom - top) as f32 / rows).clamp(0.2, 1.0);
    let drift = DRIFT * tall;
    let margin = 0.1 * (right + 1 - left) as f32;
    let (from, to) = (left as f32 - margin, (right + 1) as f32 + margin);
    let lines = (0..LINES)
        .map(|i| {
            // Each in its own share of the width, so none of it is left bare.
            let across = from + (to - from) * (i as f32 + rng.unit()) / LINES as f32;
            let nearest = columns.iter().min_by(|a, b| (a.0 as f32 + 0.5 - across).abs().total_cmp(&(b.0 as f32 + 0.5 - across).abs()));
            let &(_, head, foot) = nearest.expect("there is at least one column");
            let half_length = tall * rng.range(0.035, 0.19);
            let size = tall * QUAD;
            // Mostly fine, a few heavy.
            let heavy = rng.unit();
            let weight = 0.09 + 0.4 * heavy * heavy;
            // More of them high up, about the head and shoulders.
            let (high, low) = (head as f32 / rows - 0.06 * tall, foot as f32 / rows);
            let y = high + (low - high) * rng.unit().powf(1.5);
            let x = across / mask.width as f32 * aspect;
            Line {
                pos: [x.clamp(1.1 * size, aspect - 1.1 * size), y.clamp(half_length, 1.0 - half_length - drift)],
                half_length,
                size,
                weight,
                tone: if rng.unit() < 0.5 { 0.0 } else { 1.0 },
                alpha: rng.range(0.6, 0.95),
                out: rng.range(OUT[0], OUT[1]),
            }
        })
        .collect();
    (lines, drift)
}

impl Transmission {
    pub fn new(moment: &Moment<'_>, seed: u32) -> Self {
        let mut rng = Rng::new(u64::from(seed) * 0x2c_94b7 + 5);
        let (lines, drift) = lines_round(moment, &mut rng);
        Self { lines, drift }
    }
}

/// How far through the effect is at `t`, as fs_composite reads it: the cut is
/// half way.
fn progress(t: f32) -> f32 {
    if t < CUT { 0.5 * t / CUT } else { 0.5 + 0.5 * (t - CUT) / (DURATION - CUT) }
}

impl Transition for Transmission {
    fn duration(&self) -> f32 {
        DURATION
    }

    fn whole(&self, t: f32, returning: bool) -> f32 {
        // All at once; the camera has it all back as they return.
        if returning { smoothstep(0.0, 0.012, t) } else { 1.0 }
    }

    fn scene(&self, t: f32, returning: bool) -> Scene {
        // Time runs backwards on the way back, so the same drift rises then.
        let moved = self.drift * (t / DURATION).clamp(0.0, 1.0);
        let sprites = self
            .lines
            .iter()
            .filter_map(|line| {
                // Coming back they are there at once and fade after the cut,
                // which is towards 0.
                let shown = if returning { smoothstep(0.0, CUT, t) } else { 1.0 - smoothstep(HOLD, line.out, t) };
                let long = line.half_length / line.size;
                (shown > 0.0).then_some(Sprite {
                    pos: [line.pos[0], line.pos[1] + moved],
                    size: line.size,
                    // Not motion: it stretches the quad to the line's length.
                    blur: [0.0, 2.0 * long],
                    phase: line.weight,
                    alpha: line.alpha * shown,
                    kind: SPRITE_STREAK,
                    extra: [long, line.tone],
                    ..Sprite::default()
                })
            })
            .collect();
        let sweep = Sweep { progress: progress(t), edge: Edge::Blink, origin: [0.0; 2], reach: 1.0, seed: 0 };
        Scene { sweep: Some(sweep), sprites, ..Scene::default() }
    }
}

#[cfg(test)]
mod tests {
    use kawarimi_vision::PersonMask;

    use super::*;

    const ASPECT: f32 = 16.0 / 9.0;

    /// A block of a person from column `left` to `right` and row `top` to the
    /// bottom of a 64 by 36 mask.
    fn block(left: usize, right: usize, top: usize) -> PersonMask {
        let data = (0..64 * 36).map(|i| f32::from(u8::from((left..right).contains(&(i % 64)) && i / 64 >= top))).collect();
        PersonMask { width: 64, height: 36, data }
    }

    fn effect(mask: Option<&PersonMask>, seed: u32) -> Transmission {
        Transmission::new(&Moment { mask, faces: &[], frame_size: (1280, 720), aspect: ASPECT }, seed)
    }

    #[test]
    fn one_cut_with_the_room_there_at_once() {
        let e = effect(None, 1);
        assert_eq!(e.duration(), 0.25);
        for returning in [false, true] {
            let at = |t: f32| e.scene(t, returning).sweep.unwrap();
            assert!(at(CUT - 0.001).progress < 0.5 && at(CUT).progress >= 0.5);
            assert!(at(0.1).edge == Edge::Blink);
        }
        assert_eq!(e.whole(0.0, false), 1.0);
        assert_eq!(e.whole(0.02, true), 1.0);
        assert!(e.whole(0.001, true) < 0.1);
    }

    #[test]
    fn no_one_no_lines() {
        assert!(effect(None, 1).scene(0.0, false).sprites.is_empty());
        assert!(effect(Some(&block(0, 0, 0)), 1).scene(0.0, false).sprites.is_empty());
    }

    #[test]
    fn ink_and_pale_lines_at_once_of_many_lengths_and_weights() {
        let e = effect(Some(&block(20, 44, 9)), 7);
        let lines = e.scene(0.0, false).sprites;
        assert_eq!(lines.len(), LINES);
        for tone in [0.0, 1.0] {
            assert!(lines.iter().filter(|s| s.extra[1] == tone && s.alpha > 0.5).count() > 8);
        }
        let spread = |of: &dyn Fn(&Sprite) -> f32| {
            let all = lines.iter().map(of);
            all.clone().fold(0.0, f32::max) / all.fold(f32::MAX, f32::min)
        };
        assert!(spread(&|s| s.extra[0] * s.size) > 2.0 && spread(&|s| s.phase * s.size) > 2.0);
        // Over them and not far to either side.
        let (left, right) = (20.0 / 64.0 * ASPECT, 44.0 / 64.0 * ASPECT);
        let margin = 0.15 * (right - left);
        assert!(lines.iter().all(|s| (left - margin..right + margin).contains(&s.pos[0])));
    }

    #[test]
    fn lines_drift_without_reshuffling_and_fade_after_the_cut() {
        let e = effect(Some(&block(20, 44, 9)), 3);
        let at = |t: f32, returning: bool| e.scene(t, returning).sprites;
        let (early, late) = (at(0.0, false), at(HOLD, false));
        for (a, b) in early.iter().zip(&late) {
            assert!(a.pos[0] == b.pos[0] && b.pos[1] > a.pos[1] && a.extra == b.extra && a.alpha == b.alpha, "{a:?} {b:?}");
        }
        // Back, time falls from the end: the lines rise.
        for (a, b) in at(DURATION, true).iter().zip(&at(0.1, true)) {
            assert!(a.pos[0] == b.pos[0] && b.pos[1] < a.pos[1] && b.alpha == a.alpha);
        }
        assert!(at(DURATION - 0.001, false).is_empty());
        assert!(at(0.001, true).iter().all(|s| s.alpha < 0.05));
    }

    #[test]
    fn lines_scale_with_the_person_and_stay_in_the_picture() {
        let long = |e: &Transmission| e.lines.iter().map(|l| l.half_length).sum::<f32>();
        assert!(long(&effect(Some(&block(28, 36, 24)), 2)) < 0.6 * long(&effect(Some(&block(16, 48, 2)), 2)));
        // Filling the picture, against either side.
        for mask in [block(0, 64, 0), block(0, 8, 30), block(56, 64, 0)] {
            for seed in 0..20 {
                let e = effect(Some(&mask), seed);
                for t in [0.0, 0.1, DURATION] {
                    for s in e.scene(t, true).sprites {
                        let (half, wide) = (s.extra[0] * s.size, s.phase * s.size);
                        assert!(s.pos[1] - half >= -1e-5 && s.pos[1] + half <= 1.0 + 1e-5, "{s:?}");
                        assert!(s.pos[0] - wide >= 0.0 && s.pos[0] + wide <= ASPECT, "{s:?}");
                    }
                }
            }
        }
    }
}
