//! Which of the signs that start a power a hand makes: an OK sign, horns or a
//! finger gun, by a small network trained on labelled photos
//! (`tools/train_signs.py`). Like `shape`, it goes by the distances between a
//! hand's 3D points, so it does not matter which way the hand is turned.

use crate::Landmark;
use crate::hands::{Hand, joint};
use crate::shape::{apart, features};
use crate::sign_weights::{HIDDEN, HIDDEN_BIAS, KEEP, MEAN, OUT, OUT_BIAS, SPREAD, START};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sign {
    /// Thumb and index finger touching, the others out.
    Ok,
    /// The index and little fingers out, the two between them folded.
    Horns,
    /// The index finger and thumb out, the others folded.
    Gun,
}

/// The same numbers as `features` in tools/train_signs.py: those that tell a
/// fist, and how far some fingertips are from where the signs put them.
fn sign_features(w: &[Landmark; 21]) -> [f32; 26] {
    let palm = apart(&w[joint::WRIST], &w[joint::MIDDLE_MCP]).max(1e-6);
    let pairs = [(4, 5), (4, 6), (4, 7), (4, 10), (4, 12), (4, 16), (8, 20)];
    let shape = features(w);
    std::array::from_fn(|i| if i < 19 { shape[i] } else { apart(&w[pairs[i - 19].0], &w[pairs[i - 19].1]) / palm })
}

/// How likely a hand with these world points makes each `Sign`, or none.
fn scores(world: &[Landmark; 21]) -> [f32; 4] {
    let x = sign_features(world);
    let z: [f32; 26] = std::array::from_fn(|i| (x[i] - MEAN[i]) / SPREAD[i]);
    let hidden: [f32; 24] = std::array::from_fn(|j| (HIDDEN_BIAS[j] + (0..26).map(|i| z[i] * HIDDEN[i][j]).sum::<f32>()).tanh());
    let out: [f32; 4] = std::array::from_fn(|k| OUT_BIAS[k] + (0..24).map(|j| hidden[j] * OUT[j][k]).sum::<f32>());
    let top = out.iter().copied().fold(f32::MIN, f32::max);
    let q = out.map(|v| (v - top).exp());
    let sum: f32 = q.iter().sum();
    q.map(|v| v / sum)
}

impl Hand {
    /// Whether the hand makes `sign`; `kept` is for one already seen to, which
    /// need not be so clear.
    pub fn signs(&self, sign: Sign, kept: bool) -> bool {
        scores(&self.world)[sign as usize] > if kept { KEEP } else { START }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sign_weights::CHECKS;

    #[test]
    fn works_out_what_the_trainer_did() {
        for (points, want) in CHECKS {
            let got = scores(&points.map(|[x, y, z]| Landmark { x, y, z }));
            assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 2e-3), "{got:?} for {want:?}");
        }
    }
}
