//! Whether a hand is a fist: every finger folded, or a small network trained
//! on labelled photos (`tools/train_hands.py`) is sure of it. A fist seen from
//! an awkward side often has a finger that looks half straight. The network
//! takes the distances between a hand's 3D points, so it does not matter which
//! way the hand is turned.

use crate::Landmark;
use crate::hands::{Finger, Hand, joint};
use crate::taught::Shape;
use crate::shape_weights::{FIST_FLOOR, HIDDEN, HIDDEN_BIAS, MEAN, OUT, OUT_BIAS, SPREAD};

pub(crate) fn apart(a: &Landmark, b: &Landmark) -> f32 {
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.z - b.z).powi(2)).sqrt()
}

/// The same nineteen numbers as `features` in tools/train_hands.py.
pub(crate) fn features(w: &[Landmark; 21]) -> [f32; 19] {
    let palm = apart(&w[joint::WRIST], &w[joint::MIDDLE_MCP]).max(1e-6);
    let tips = [joint::THUMB_TIP, joint::INDEX_TIP, joint::MIDDLE_TIP, joint::RING_TIP, joint::PINKY_TIP];
    let mut out = [0.0; 19];
    // How straight each finger is, the thumb first.
    for (f, &tip) in tips.iter().enumerate() {
        let bones: f32 = (tip - 3..tip).map(|i| apart(&w[i], &w[i + 1])).sum();
        out[f] = apart(&w[tip - 3], &w[tip]) / bones.max(1e-6);
        out[5 + f] = apart(&w[joint::WRIST], &w[tip]) / palm;
    }
    for f in 0..4 {
        out[10 + f] = apart(&w[tips[f]], &w[tips[f + 1]]) / palm;
    }
    let base = [joint::WRIST, joint::INDEX_MCP, joint::MIDDLE_MCP, joint::RING_MCP, joint::PINKY_MCP];
    let mean = |of: fn(&Landmark) -> f32| base.iter().map(|&i| of(&w[i])).sum::<f32>() / 5.0;
    let centre = Landmark { x: mean(|p| p.x), y: mean(|p| p.y), z: mean(|p| p.z) };
    for (f, &tip) in tips.iter().enumerate() {
        out[14 + f] = apart(&centre, &w[tip]) / palm;
    }
    out
}

/// How likely a hand with these world points is a fist, open, or neither.
fn scores(world: &[Landmark; 21]) -> [f32; 3] {
    let x = features(world);
    let z: [f32; 19] = std::array::from_fn(|i| (x[i] - MEAN[i]) / SPREAD[i]);
    let hidden: [f32; 16] = std::array::from_fn(|j| (HIDDEN_BIAS[j] + (0..19).map(|i| z[i] * HIDDEN[i][j]).sum::<f32>()).tanh());
    let out: [f32; 3] = std::array::from_fn(|k| OUT_BIAS[k] + (0..16).map(|j| hidden[j] * OUT[j][k]).sum::<f32>());
    let top = out.iter().copied().fold(f32::MIN, f32::max);
    let q = out.map(|v| (v - top).exp());
    let sum: f32 = q.iter().sum();
    q.map(|v| v / sum)
}

impl Hand {
    /// Whether the hand is clenched.
    pub fn clenched(&self) -> bool {
        if let Some(shape) = self.taught {
            return shape == Shape::Fist;
        }
        let folded = [Finger::Index, Finger::Middle, Finger::Ring, Finger::Pinky].iter().all(|&f| self.straightness(f) < 0.6);
        folded || scores(&self.world)[0] > FIST_FLOOR
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape_weights::CHECKS;

    #[test]
    fn works_out_what_the_trainer_did() {
        for (points, want) in CHECKS {
            let got = scores(&points.map(|[x, y, z]| Landmark { x, y, z }));
            // The points are written to six places, a micrometre.
            assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-3), "{got:?} for {want:?}");
        }
    }
}
