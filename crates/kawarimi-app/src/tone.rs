//! Matching a background photo's tones to the camera's of now.
//!
//! When someone sits down in front of it, a camera does not only get
//! brighter: it lifts the dark parts far more than the bright ones. In the
//! seventh live test a dark curtain came up 4.6 times and the ceiling 1.5.
//! So a photo of the empty room is matched by a curve per channel, from each
//! level then to the level now, fitted over the parts of the picture where
//! the background still shows.

use crate::fill::linear;

/// Levels the curve is told at, evenly apart, straight between them.
const KNOTS: usize = 18;
const GAP: f32 = 255.0 / (KNOTS - 1) as f32;
/// What a bend between knots costs, against one patch being a level off.
const BEND: f64 = 9.0;
/// What being far from plain brightening costs: next to nothing, for levels
/// nothing in the picture tells of.
const PLAIN: f64 = 1e-2;
/// Patches further off the curve than this, in levels, count less: they
/// are something that changed, not the light.
const ODD: f32 = 4.0;
/// Times the curve is fitted again with the odd patches counting less.
const ROUNDS: usize = 4;
/// Fewest patches to tell a curve by.
const LEAST: usize = 24;

/// Levels on the sRGB scale, 0..255, that each knot's level has become.
#[derive(Clone, Debug, PartialEq)]
pub struct Tone([[f32; KNOTS]; 3]);

fn level(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    255.0 * if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

fn light(level: f32) -> f32 {
    let s = level.clamp(0.0, 255.0) / 255.0;
    if s <= 0.040_45 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
}

/// The knot at or below a level, and how far on to the next it is.
fn place(level: f32) -> (usize, f32) {
    let at = level.clamp(0.0, 255.0) / GAP;
    let i = (at as usize).min(KNOTS - 2);
    (i, at - i as f32)
}

impl Tone {
    /// Every level as it was.
    pub fn same() -> Self {
        Tone([std::array::from_fn(|i| i as f32 * GAP); 3])
    }

    /// From the linear colours of the same patches then and now; None with
    /// too few of them.
    pub fn fit(patches: &[([f32; 3], [f32; 3])]) -> Option<Self> {
        if patches.len() < LEAST {
            return None;
        }
        let mut curves = [[0.0; KNOTS]; 3];
        for (k, curve) in curves.iter_mut().enumerate() {
            let mut gains: Vec<f32> = patches.iter().map(|(then, now)| now[k] / then[k].max(1e-3)).collect();
            let mid = gains.len() / 2;
            let gain = *gains.select_nth_unstable_by(mid, f32::total_cmp).1;
            let plain: [f64; KNOTS] = std::array::from_fn(|i| f64::from(level(light(i as f32 * GAP) * gain)));
            let pairs: Vec<(usize, f32, f32)> = patches
                .iter()
                .map(|(then, now)| {
                    let (i, t) = place(level(then[k]));
                    (i, t, level(now[k]))
                })
                .collect();
            let mut weights = vec![1.0f64; pairs.len()];
            for _ in 0..ROUNDS {
                let mut m = [[0.0f64; KNOTS]; KNOTS];
                let mut rhs = [0.0f64; KNOTS];
                for (&(i, t, want), &w) in pairs.iter().zip(&weights) {
                    let (a, b) = (f64::from(1.0 - t), f64::from(t));
                    m[i][i] += w * a * a;
                    m[i][i + 1] += w * a * b;
                    m[i + 1][i] += w * a * b;
                    m[i + 1][i + 1] += w * b * b;
                    rhs[i] += w * a * f64::from(want);
                    rhs[i + 1] += w * b * f64::from(want);
                }
                for i in 0..KNOTS {
                    m[i][i] += PLAIN;
                    rhs[i] += PLAIN * plain[i];
                }
                for i in 0..KNOTS - 2 {
                    let bend = [1.0, -2.0, 1.0];
                    for (r, x) in bend.iter().enumerate() {
                        for (c, y) in bend.iter().enumerate() {
                            m[i + r][i + c] += BEND * x * y;
                        }
                    }
                }
                let fitted = solve(m, rhs);
                *curve = fitted.map(|v| v as f32);
                for (&(i, t, want), w) in pairs.iter().zip(&mut weights) {
                    let off = (curve[i] * (1.0 - t) + curve[i + 1] * t - want).abs();
                    *w = f64::from((ODD / off.max(1e-3)).min(1.0));
                }
            }
            // Brighter then is never darker now.
            let mut most = 0.0f32;
            for v in curve.iter_mut() {
                most = most.max(v.clamp(0.0, 255.0));
                *v = most;
            }
        }
        Some(Tone(curves))
    }

    /// What a linear colour then has become.
    pub fn of(&self, colour: [f32; 3]) -> [f32; 3] {
        std::array::from_fn(|k| {
            let (i, t) = place(level(colour[k]));
            light(self.0[k][i] * (1.0 - t) + self.0[k][i + 1] * t)
        })
    }

    /// Moves `rate` of the way to `to`.
    pub fn follow(&mut self, to: &Tone, rate: f32) {
        for (v, to) in self.0.iter_mut().flatten().zip(to.0.iter().flatten()) {
            *v += (to - *v) * rate;
        }
    }

    /// The linear colour each byte level becomes, for the GPU.
    pub fn table(&self) -> Vec<[f32; 3]> {
        (0..=255u8).map(|v| self.of([linear(v); 3])).collect()
    }
}

/// Solves `m` x = `rhs` for a symmetric `m` that leans on its diagonal.
fn solve(mut m: [[f64; KNOTS]; KNOTS], mut rhs: [f64; KNOTS]) -> [f64; KNOTS] {
    for col in 0..KNOTS {
        for row in col + 1..KNOTS {
            let f = m[row][col] / m[col][col];
            for c in col..KNOTS {
                m[row][c] -= f * m[col][c];
            }
            rhs[row] -= f * rhs[col];
        }
    }
    let mut x = [0.0; KNOTS];
    for row in (0..KNOTS).rev() {
        let rest: f64 = (row + 1..KNOTS).map(|c| m[row][c] * x[c]).sum();
        x[row] = (rhs[row] - rest) / m[row][row];
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fill::srgb_byte;

    fn patches(now: impl Fn(f32) -> f32) -> Vec<([f32; 3], [f32; 3])> {
        (0..200).map(|i| 20.0 + i as f32).map(|v| ([light(v); 3], [light(now(v)); 3])).collect()
    }

    fn off(tone: &Tone, v: f32, want: f32) -> f32 {
        (level(tone.of([light(v); 3])[1]) - want).abs()
    }

    #[test]
    fn follows_dark_parts_lifted_more_than_bright_ones() {
        let lifted = |v: f32| 255.0 * (v / 255.0).powf(0.55);
        let mut seen = patches(lifted);
        // Some patches are something else now.
        for p in seen.iter_mut().step_by(9) {
            p.1 = [0.01; 3];
        }
        let tone = Tone::fit(&seen).unwrap();
        for v in [25.0, 47.0, 100.0, 188.0, 215.0] {
            assert!(off(&tone, v, lifted(v)) < 3.0, "{v}: off by {}", off(&tone, v, lifted(v)));
        }
    }

    #[test]
    fn one_level_seen_brightens_the_rest_alike() {
        let seen = vec![([light(100.0); 3], [light(120.0); 3]); 50];
        let tone = Tone::fit(&seen).unwrap();
        assert!(off(&tone, 100.0, 120.0) < 1.0);
        let table = tone.table();
        assert!(table.windows(2).all(|w| w[1][0] >= w[0][0]) && srgb_byte(table[200][0]) > 200);
    }

    #[test]
    fn the_same_stays_the_same() {
        let tone = Tone::fit(&patches(|v| v)).unwrap();
        assert!((0..=255).all(|v| off(&tone, v as f32, v as f32) < 0.5));
        assert!((0..=255).all(|v| off(&Tone::same(), v as f32, v as f32) < 0.01));
        assert_eq!(Tone::fit(&patches(|v| v)[..10]), None);
    }
}
