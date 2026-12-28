//! Which hand is which, from the side of the face it is on.
//!
//! A right hand laid flat palm down and a left hand laid flat palm up make
//! nearly the same picture, and the hand model often takes one for the other,
//! which turns "palm up" and "palm down" about. A person's right hand is
//! nearly always on their right, so for a flat hand that says which it is.
//! One that then reaches across is still the hand it was.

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
    /// How surely each tracked hand is a right one, 1, or a left one, -1,
    /// from the sides it has been on.
    known: Vec<(u32, f32)>,
}

/// How far a frame on one side moves that, and what a hand's first frame
/// there is worth. A hand long on its own side can reach across for some
/// three seconds; one first seen across is put right within one.
const SAY: f32 = 0.01;
const FIRST: f32 = 0.2;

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
        for hand in hands.iter_mut() {
            let off = (hand.palm().0 - middle) / width;
            // Unmirrored, their right is the picture's left.
            let here = if off < -CLEAR {
                1.0
            } else if off > CLEAR {
                -1.0
            } else {
                0.0
            };
            let right = match self.known.iter().find(|k| k.0 == hand.id) {
                Some(&(_, was)) => {
                    let now = was + here * SAY;
                    // Changing sides, it starts from as little as a new one.
                    if now * was <= 0.0 { here * FIRST } else { now.clamp(-1.0, 1.0) }
                }
                None if here == 0.0 => continue,
                None => here * FIRST,
            };
            known.push((hand.id, right));
            if lies_flat(hand) {
                hand.handedness = if right > 0.0 { Handedness::Right } else { Handedness::Left };
            }
        }
        // Lost hands may be back, as the same ones.
        known.extend(self.known.iter().filter(|k| !hands.iter().any(|h| h.id == k.0)));
        known.truncate(8);
        self.known = known;
    }
}
