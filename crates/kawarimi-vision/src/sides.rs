//! Which hand is which, from the side of the face it is on.
//!
//! A right hand laid flat palm down and a left hand laid flat palm up make
//! nearly the same picture, and the hand model often takes one for the other,
//! which turns "palm up" and "palm down" about. A person's right hand is
//! nearly always on their right, so for a flat hand that says which it is.

use crate::face::FaceDetection;
use crate::hands::{Hand, Handedness, joint};

/// How far from the middle of the face, in face widths, a hand has to be to
/// be surely on one side.
const CLEAR: f32 = 0.35;
/// A hand pointing more nearly straight up or down than this is not lying
/// flat, and the model is left to say which it is.
const LEVEL: f32 = 0.85;

#[derive(Default)]
pub struct Sides {
    /// The middle and width of the face last seen, which a hand may hide.
    face: Option<(f32, f32)>,
    /// The side each tracked hand was last surely on.
    known: Vec<(u32, Handedness)>,
}

fn lies_flat(hand: &Hand) -> bool {
    let (a, b) = (hand.world[joint::WRIST], hand.world[joint::MIDDLE_MCP]);
    let long = ((b.x - a.x).powi(2) + (b.y - a.y).powi(2) + (b.z - a.z).powi(2)).sqrt();
    (b.y - a.y).abs() < LEVEL * long
}

impl Sides {
    /// Sets which hand each flat one is, in a picture that is not mirrored.
    pub fn settle(&mut self, hands: &mut [Hand], faces: &[FaceDetection]) {
        if let Some(f) = faces.iter().max_by(|a, b| a.width.total_cmp(&b.width)) {
            self.face = Some((f.xmin + f.width / 2.0, f.width));
        }
        let Some((middle, width)) = self.face else { return };
        let mut known = Vec::new();
        for hand in hands {
            let off = (hand.palm().0 - middle) / width;
            // Unmirrored, their right is the picture's left.
            let side = if off < -CLEAR {
                Some(Handedness::Right)
            } else if off > CLEAR {
                Some(Handedness::Left)
            } else {
                self.known.iter().find(|k| k.0 == hand.id).map(|k| k.1)
            };
            if let Some(side) = side {
                known.push((hand.id, side));
                if lies_flat(hand) {
                    hand.handedness = side;
                }
            }
        }
        self.known = known;
    }
}
