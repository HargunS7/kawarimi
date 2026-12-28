//! What one person's hands look like: examples they held up, and the nearest
//! of them to a hand seen now. The built-in rules go by how a hand is turned
//! in 3D, which the model gets only roughly for one laid flat; how it gets it
//! wrong is much the same every time, so their own examples tell the poses
//! apart where a rule cannot.

use crate::Landmark;
use crate::hands::{Hand, Handedness, joint};
use crate::shape::features;
use crate::shape_weights::SPREAD;

/// A pose a hand can be taught.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Open,
    Fist,
    PalmUp,
    PalmDown,
    /// None of the others, so that not every hand is taken for one of them.
    Other,
}

impl Shape {
    pub const ALL: [Shape; 5] = [Shape::Open, Shape::Fist, Shape::PalmUp, Shape::PalmDown, Shape::Other];

    pub fn name(self) -> &'static str {
        match self {
            Shape::Open => "Open palm",
            Shape::Fist => "Fist",
            Shape::PalmUp => "Palm up",
            Shape::PalmDown => "Palm down",
            Shape::Other => "Anything else",
        }
    }
}

/// The finger shape, then which way the palm faces, then which way the hand
/// points.
const LENGTH: usize = 25;

/// What is remembered of a hand.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look([f32; LENGTH]);

impl Look {
    pub fn of(hand: &Hand) -> Look {
        let mut out = [0.0; LENGTH];
        out[..19].copy_from_slice(&features(&hand.world));
        out[19..22].copy_from_slice(&hand.facing());
        let w = &hand.world;
        let (a, b) = (w[joint::WRIST], w[joint::MIDDLE_MCP]);
        let d = [b.x - a.x, b.y - a.y, b.z - a.z];
        let long = d.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-9);
        out[22..].copy_from_slice(&d.map(|v| v / long));
        Look(out)
    }

    /// How unlike two looks are. The same pose made with the other hand is a
    /// mirror image, so the nearer of the two ways round counts.
    fn apart(&self, other: &Look) -> f32 {
        let shape: f32 = (0..19).map(|i| ((self.0[i] - other.0[i]) / SPREAD[i]).powi(2)).sum::<f32>() / 19.0;
        // Sideways parts of the two directions, which a mirror turns over.
        let turned = |mirror: f32| -> f32 {
            let part = |from: usize| (0..3).map(|i| (self.0[from + i] - other.0[from + i] * if i == 0 { mirror } else { 1.0 }).powi(2)).sum::<f32>();
            2.25 * part(19) + 0.5 * part(22)
        };
        (shape + turned(1.0).min(turned(-1.0))).sqrt()
    }
}

/// How many of the nearest examples have a say, and how many of them must be
/// near at all.
const NEAREST: usize = 7;
const ENOUGH: usize = 3;
/// Marks a kept example. Those kept without it were taken while palm up and
/// palm down came out the wrong way about, and are not used.
const FORMAT: &str = "v2";
/// The share of the say a pose needs to be the answer.
const CLEAR: f32 = 0.6;
/// The examples of a pose are split into this many stretches of time, to
/// check each against the others.
const STRETCHES: usize = 4;

#[derive(Clone, Copy)]
struct Sample {
    shape: Shape,
    look: Look,
    stretch: usize,
}

/// The examples, in the order they were taken.
#[derive(Clone, Default)]
pub struct Taught {
    samples: Vec<Sample>,
    /// Farther than this from every example, a hand is left to the rules.
    reach: f32,
}

impl Taught {
    pub fn new(taken: &[(Shape, Look)]) -> Taught {
        let count = |shape| taken.iter().filter(|t| t.0 == shape).count();
        let mut seen = [0; Shape::ALL.len()];
        let samples: Vec<Sample> = taken
            .iter()
            .map(|&(shape, look)| {
                let n = &mut seen[shape as usize];
                let stretch = *n * STRETCHES / count(shape);
                *n += 1;
                Sample { shape, look, stretch }
            })
            .collect();
        // How far a pose is from itself some other moment: nearly all are
        // within this, and a hand a half farther off is still likely it.
        let mut gaps: Vec<f32> = samples
            .iter()
            .filter_map(|s| samples.iter().filter(|o| o.shape == s.shape && o.stretch != s.stretch).map(|o| s.look.apart(&o.look)).min_by(f32::total_cmp))
            .collect();
        gaps.sort_by(f32::total_cmp);
        let reach = gaps.get(gaps.len() * 95 / 100).map_or(0.0, |g| (g * 1.5).clamp(0.35, 1.5));
        Taught { samples, reach }
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// The pose of a hand, if it is near enough to what was taught to say.
    pub fn read(&self, look: &Look) -> Option<Shape> {
        self.among(look, |_| true)
    }

    fn among(&self, look: &Look, which: impl Fn(&Sample) -> bool) -> Option<Shape> {
        let mut near: Vec<(f32, Shape)> = self.samples.iter().filter(|s| which(s)).map(|s| (s.look.apart(look), s.shape)).filter(|n| n.0 <= self.reach).collect();
        if near.len() < ENOUGH {
            return None;
        }
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut say = [0.0f32; Shape::ALL.len()];
        for &(apart, shape) in near.iter().take(NEAREST) {
            say[shape as usize] += 1.0 / (apart + 0.05);
        }
        // Where two poses look alike, the examples cannot say which.
        let all: f32 = say.iter().sum();
        Shape::ALL.into_iter().max_by(|&a, &b| say[a as usize].total_cmp(&say[b as usize])).filter(|&s| say[s as usize] > CLEAR * all)
    }

    /// For each pose, the share of its examples told right by the examples
    /// from other stretches of time. Nothing for a pose never shown.
    pub fn check(&self) -> [Option<f32>; Shape::ALL.len()] {
        Shape::ALL.map(|shape| {
            let of: Vec<&Sample> = self.samples.iter().filter(|s| s.shape == shape).collect();
            let right = of.iter().filter(|s| self.among(&s.look, |o| o.stretch != s.stretch) == Some(shape)).count();
            (!of.is_empty()).then(|| right as f32 / of.len() as f32)
        })
    }

    /// One example to a line: [`FORMAT`], the pose's number, then its numbers.
    pub fn save(&self) -> String {
        self.samples.iter().map(|s| format!("{FORMAT} {} {}\n", s.shape as usize, s.look.0.map(|v| format!("{v:.5}")).join(" "))).collect()
    }

    /// Reads what [`Self::save`] wrote; a line that makes no sense is left
    /// out.
    pub fn load(text: &str) -> Taught {
        let line = |line: &str| {
            let mut words = line.split_ascii_whitespace();
            words.next().filter(|&w| w == FORMAT)?;
            let shape = *Shape::ALL.get(words.next()?.parse::<usize>().ok()?)?;
            let numbers: Vec<f32> = words.filter_map(|w| w.parse().ok()).filter(|v: &f32| v.is_finite()).collect();
            Some((shape, Look(numbers.try_into().ok()?)))
        };
        Taught::new(&text.lines().filter_map(line).collect::<Vec<_>>())
    }
}

impl Hand {
    /// The way the palm faces: x right, y down, z away from the camera.
    pub fn facing(&self) -> [f32; 3] {
        let side = if self.handedness == Handedness::Right { 1.0 } else { -1.0 };
        self.normal().map(|v| side * v)
    }

    /// The way the palm would face, were it a right hand's and rightly read.
    pub(crate) fn normal(&self) -> [f32; 3] {
        let w = &self.world;
        let from = |i: usize| -> Landmark { Landmark { x: w[i].x - w[joint::WRIST].x, y: w[i].y - w[joint::WRIST].y, z: w[i].z - w[joint::WRIST].z } };
        let (u, v) = (from(joint::INDEX_MCP), from(joint::PINKY_MCP));
        let n = [u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x];
        let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-9);
        n.map(|v| v / length)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape_weights::MEAN;

    /// A look near one of five, a little different each time.
    fn near(shape: Shape, n: usize) -> Look {
        let mut out = [0.0; LENGTH];
        for (i, v) in out.iter_mut().enumerate() {
            let wobble = ((n * 31 + i * 7) % 11) as f32 / 11.0 - 0.5;
            *v = if i < 19 { MEAN[i] + 0.2 * SPREAD[i] * wobble } else { 0.05 * wobble };
        }
        let [x, y, z] = match shape {
            Shape::Open => [0.0, 0.0, -1.0],
            Shape::PalmUp => [0.2, -0.98, 0.0],
            Shape::PalmDown => [-0.2, 0.98, 0.0],
            Shape::Fist => [1.0, 0.0, 0.0],
            Shape::Other => [0.0, 0.0, 1.0],
        };
        out[19] += x;
        out[20] += y;
        out[21] += z;
        if shape == Shape::Fist {
            out[1..5].iter_mut().zip(&SPREAD[1..5]).for_each(|(v, s)| *v -= 2.0 * s);
        }
        Look(out)
    }

    fn lesson() -> Taught {
        let taken: Vec<_> = Shape::ALL.into_iter().flat_map(|s| (0..40).map(move |n| (s, near(s, n)))).collect();
        Taught::new(&taken)
    }

    #[test]
    fn tells_apart_what_it_was_shown_and_leaves_the_rest() {
        let taught = lesson();
        for shape in Shape::ALL {
            assert_eq!(taught.read(&near(shape, 101)), Some(shape));
        }
        assert_eq!(taught.check(), [Some(1.0); 5]);
        let mut strange = near(Shape::Open, 3);
        strange.0[0] += 40.0 * SPREAD[0];
        assert_eq!(taught.read(&strange), None);
        assert_eq!(Taught::default().read(&near(Shape::Fist, 1)), None);
    }

    #[test]
    fn the_other_hand_reads_the_same() {
        let taught = lesson();
        let mut mirrored = near(Shape::PalmUp, 5);
        mirrored.0[19] = -mirrored.0[19];
        mirrored.0[22] = -mirrored.0[22];
        assert_eq!(taught.read(&mirrored), Some(Shape::PalmUp));
    }

    #[test]
    fn two_poses_shown_alike_are_left_to_the_rules() {
        let taken: Vec<_> = [Shape::PalmUp, Shape::PalmDown].into_iter().flat_map(|s| (0..40).map(move |n| (s, near(Shape::PalmUp, n)))).collect();
        assert_eq!(Taught::new(&taken).read(&near(Shape::PalmUp, 101)), None);
    }

    #[test]
    fn keeps_what_it_learned() {
        let taught = lesson();
        let again = Taught::load(&(taught.save() + "nonsense\nv2 9 1 2\n"));
        assert_eq!(again.samples.len(), 200);
        assert_eq!(again.read(&near(Shape::PalmDown, 77)), Some(Shape::PalmDown));
        assert!((again.reach - taught.reach).abs() < 1e-3);
    }
}
