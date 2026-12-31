//! Hand shapes, as the 21 points hand tracking finds, for making up hands in
//! tests, offline scenes and drawings of the signs.
//!
//! Points are in palm lengths (wrist to the middle knuckle), from the wrist,
//! x to the right and y downwards, z away from the camera: a hand held up
//! with its palm to the camera and its thumb on the right.

use kawarimi_vision::hands::joint;
use kawarimi_vision::{Hand, Handedness, Landmark, RotatedRect};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pose {
    /// Every finger out, spread.
    Open,
    /// Index and middle fingers out together, the others folded.
    TwoUp,
    Fist,
    /// Fingers out and a little curled, as round a ball.
    Cup,
    /// Thumb and index finger touching, the others out.
    Ok,
    /// Index finger out and thumb up, the others folded.
    Gun,
    /// The same with the thumb let down.
    Fired,
    /// Index and little fingers out, the others folded.
    Horns,
    /// One half of a heart made with two hands.
    Heart,
}

type Points = [[f32; 3]; 21];

const OPEN: Points = [
    [0.0, 0.0, 0.0],
    [0.34, -0.22, 0.0], [0.62, -0.5, 0.0], [0.82, -0.74, 0.0], [1.0, -0.96, 0.0],
    [0.34, -0.95, 0.0], [0.47, -1.38, 0.0], [0.54, -1.66, 0.0], [0.6, -1.92, 0.0],
    [0.08, -1.0, 0.0], [0.1, -1.49, 0.0], [0.11, -1.81, 0.0], [0.12, -2.1, 0.0],
    [-0.17, -0.95, 0.0], [-0.24, -1.39, 0.0], [-0.28, -1.69, 0.0], [-0.32, -1.96, 0.0],
    [-0.4, -0.85, 0.0], [-0.54, -1.16, 0.0], [-0.63, -1.39, 0.0], [-0.72, -1.61, 0.0],
];

/// The other fingers folded into the palm, and the thumb across.
const RING_FOLDED: [[f32; 3]; 4] = [[-0.17, -0.95, 0.0], [-0.2, -1.2, -0.26], [-0.2, -0.95, -0.42], [-0.18, -0.74, -0.24]];
const PINKY_FOLDED: [[f32; 3]; 4] = [[-0.4, -0.85, 0.0], [-0.44, -1.06, -0.24], [-0.43, -0.86, -0.38], [-0.4, -0.68, -0.22]];
const MIDDLE_FOLDED: [[f32; 3]; 4] = [[0.08, -1.0, 0.0], [0.09, -1.28, -0.28], [0.08, -1.0, -0.46], [0.07, -0.77, -0.28]];
const THUMB_ACROSS: [[f32; 3]; 4] = [[0.32, -0.22, 0.0], [0.42, -0.55, -0.2], [0.18, -0.74, -0.34], [-0.1, -0.8, -0.34]];

/// The points of a pose.
pub fn points(pose: Pose) -> Points {
    let mut p = OPEN;
    let mut set = |from: usize, joints: [[f32; 3]; 4]| p[from..from + 4].copy_from_slice(&joints);
    match pose {
        Pose::Open => {}
        Pose::TwoUp => {
            set(1, THUMB_ACROSS);
            set(joint::INDEX_MCP, [[0.3, -0.95, 0.0], [0.27, -1.43, 0.0], [0.26, -1.73, 0.0], [0.25, -2.0, 0.0]]);
            set(joint::MIDDLE_MCP, [[0.05, -1.0, 0.0], [0.04, -1.49, 0.0], [0.03, -1.81, 0.0], [0.03, -2.1, 0.0]]);
            set(joint::RING_MCP, RING_FOLDED);
            set(joint::PINKY_MCP, PINKY_FOLDED);
        }
        Pose::Fist => {
            set(1, THUMB_ACROSS);
            set(joint::INDEX_MCP, [[0.34, -0.95, 0.0], [0.38, -1.22, -0.26], [0.36, -0.96, -0.44], [0.32, -0.74, -0.26]]);
            set(joint::MIDDLE_MCP, MIDDLE_FOLDED);
            set(joint::RING_MCP, RING_FOLDED);
            set(joint::PINKY_MCP, PINKY_FOLDED);
        }
        Pose::Ok => {
            set(1, [[0.34, -0.22, 0.0], [0.6, -0.5, -0.15], [0.72, -0.75, -0.35], [0.72, -0.95, -0.5]]);
            set(joint::INDEX_MCP, [[0.34, -0.95, 0.0], [0.6, -1.3, -0.25], [0.74, -1.2, -0.5], [0.72, -1.0, -0.58]]);
        }
        Pose::Gun | Pose::Fired => {
            if pose == Pose::Fired {
                set(1, [[0.32, -0.22, 0.0], [0.5, -0.5, -0.1], [0.5, -0.8, -0.15], [0.44, -1.08, -0.18]]);
            }
            set(joint::MIDDLE_MCP, MIDDLE_FOLDED);
            set(joint::RING_MCP, RING_FOLDED);
            set(joint::PINKY_MCP, PINKY_FOLDED);
        }
        Pose::Horns => {
            set(1, THUMB_ACROSS);
            set(joint::MIDDLE_MCP, MIDDLE_FOLDED);
            set(joint::RING_MCP, RING_FOLDED);
        }
        Pose::Heart => {
            // The fingers arch over to the other hand and down.
            set(1, [[0.34, -0.2, 0.0], [0.62, -0.34, -0.05], [0.92, -0.32, -0.08], [1.18, -0.14, -0.1]]);
            set(joint::INDEX_MCP, [[0.34, -0.95, 0.0], [0.62, -1.4, 0.0], [0.94, -1.5, 0.0], [1.2, -1.32, 0.0]]);
            set(joint::MIDDLE_MCP, [[0.08, -1.0, 0.0], [0.38, -1.52, 0.1], [0.74, -1.7, 0.12], [1.04, -1.56, 0.12]]);
            set(joint::RING_MCP, [[-0.17, -0.95, 0.0], [0.14, -1.46, 0.16], [0.48, -1.66, 0.2], [0.78, -1.58, 0.2]]);
            set(joint::PINKY_MCP, [[-0.4, -0.85, 0.0], [-0.14, -1.24, 0.18], [0.12, -1.42, 0.24], [0.36, -1.42, 0.26]]);
        }
        Pose::Cup => {
            // Each finger bends forward a little more at each joint.
            for finger in [joint::INDEX_MCP, joint::MIDDLE_MCP, joint::RING_MCP, joint::PINKY_MCP] {
                for (i, reach, z) in [(1, 0.93, -0.1), (2, 0.7, -0.4), (3, 0.5, -0.65)] {
                    p[finger + i][1] = p[finger][1] + (OPEN[finger + i][1] - OPEN[finger][1]) * reach;
                    p[finger + i][2] = z;
                }
            }
        }
    }
    p
}

/// How a made-up hand is held.
#[derive(Clone, Copy, Debug)]
pub struct Held {
    /// Its wrist, in image pixels.
    pub wrist: [f32; 2],
    /// Its palm's length, in pixels.
    pub size: f32,
    /// Turned in the picture, in radians clockwise from fingers up.
    pub turn: f32,
    /// Its thumb on the other side.
    pub flipped: bool,
    /// Laid back flat, palm up, its fingers toward the camera.
    pub flat: bool,
}

impl Held {
    pub fn at(wrist: [f32; 2], size: f32) -> Self {
        Self { wrist, size, turn: 0.0, flipped: false, flat: false }
    }
}

/// A hand in a pose, as tracking would give it.
pub fn hand(pose: Pose, held: Held) -> Hand {
    /// A palm's length, in metres.
    const PALM: f32 = 0.09;
    let (s, c) = held.turn.sin_cos();
    let side = if held.flipped { -1.0 } else { 1.0 };
    let world = points(pose).map(|[x, y, z]| {
        let x = x * side;
        // Laid back: a quarter turn about the line along the wrist, then
        // round so the fingers point at the camera.
        let (x, y, z) = if held.flat { (-x, z, y) } else { (x, y, z) };
        Landmark { x: (c * x - s * y) * PALM, y: (s * x + c * y) * PALM, z: z * PALM }
    });
    let scale = held.size / PALM;
    let landmarks = world.map(|p| {
        // Fingers pointing at the camera come out short, but not to nothing.
        let y = if held.flat { p.y - 0.45 * p.z } else { p.y };
        Landmark { x: held.wrist[0] + p.x * scale, y: held.wrist[1] + y * scale, z: p.z * scale }
    });
    let roi = RotatedRect { cx: held.wrist[0], cy: held.wrist[1] - held.size, width: held.size * 2.6, height: held.size * 2.6, angle: held.turn };
    // The model reads a camera's picture as a mirror, so a hand with its
    // palm to the camera and thumb on the right is its "right".
    let handedness = if held.flipped { Handedness::Left } else { Handedness::Right };
    Hand { id: 0, landmarks, world, presence: 1.0, handedness, handedness_score: 1.0, roi, taught: None, behind: [0.0; 2], speed: [0.0; 2] }
}

/// A hand laid flat, palm up, then tipped back by `raised` radians: its
/// fingers rise from pointing at the camera, and its back turns to it.
pub fn raised(pose: Pose, held: Held, raised: f32) -> Hand {
    let mut hand = hand(pose, Held { flat: true, turn: 0.0, ..held });
    let ((s, c), (rs, rc)) = (raised.sin_cos(), held.turn.sin_cos());
    let scale = hand.landmarks[joint::MIDDLE_TIP].z / hand.world[joint::MIDDLE_TIP].z;
    for (p, w) in hand.landmarks.iter_mut().zip(&mut hand.world) {
        let (x, y, z) = (w.x, c * w.y + s * w.z, c * w.z - s * w.y);
        *w = Landmark { x: rc * x - rs * y, y: rs * x + rc * y, z };
        *p = Landmark { x: held.wrist[0] + w.x * scale, y: held.wrist[1] + w.y * scale, z: z * scale };
    }
    hand
}

#[cfg(test)]
mod tests {
    use super::*;
    use kawarimi_vision::Finger::{Index, Middle, Pinky, Ring};

    #[test]
    fn poses_read_as_what_they_are() {
        let straight = |pose| {
            let h = hand(pose, Held::at([0.0, 0.0], 100.0));
            [Index, Middle, Ring, Pinky].map(|f| h.straightness(f))
        };
        assert!(straight(Pose::Open).iter().all(|&s| s > 0.95), "{:?}", straight(Pose::Open));
        assert!(straight(Pose::Fist).iter().all(|&s| s < 0.55), "{:?}", straight(Pose::Fist));
        assert!(straight(Pose::Cup).iter().all(|&s| s > 0.75 && s < 0.92), "{:?}", straight(Pose::Cup));
        assert!(hand(Pose::TwoUp, Held::at([0.0, 0.0], 100.0)).two_fingers_together());
    }
}
