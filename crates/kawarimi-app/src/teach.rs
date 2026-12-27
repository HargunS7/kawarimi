//! Teaching Kawarimi the user's own hands: it asks for each pose in turn,
//! remembers what it sees of their hand, and keeps that in a file.

use std::path::PathBuf;

use kawarimi_vision::{Hand, Look, Shape, Taught};

/// The poses asked for, what to call each and how to hold it.
pub const STEPS: [(Shape, &str, &str); 5] = [
    (Shape::Open, "Open hand, palm to the camera", "Move it about: nearer, farther, tilted"),
    (Shape::Fist, "Make a fist", "Turn it every way, upside down too"),
    (Shape::PalmUp, "Flat hand, palm up", "As if something sat on it. Move it about"),
    (Shape::PalmDown, "Flat hand, palm down", "As over a table. Move it about"),
    (Shape::Other, "Anything else", "Point, count, relax: none of those four"),
];

/// Seconds to get into a pose before it is remembered.
const READY: f64 = 3.0;
/// Frames of a hand remembered for each pose.
const WANT: usize = 100;
/// Seconds to wait for them before giving up.
const PATIENCE: f64 = 20.0;

/// What the window asks of the lesson.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ask {
    Start,
    /// Stops the lesson, or puts away what it said at the end.
    Close,
    Forget,
}

/// Where the lesson is, for the window to show.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Status {
    #[default]
    Idle,
    /// On `STEPS[step]`: `ready` seconds to go before it is remembered, then
    /// `done` of it, 0..1. `hand` if one is in view.
    Step { step: usize, ready: u8, done: f32, hand: bool },
    Learned,
    GaveUp,
}

#[derive(Default)]
pub struct Lesson {
    step: usize,
    since: Option<f64>,
    hand: bool,
    taken: Vec<(Shape, Look)>,
}

pub enum Outcome {
    Going(Status),
    Learned(Taught),
    GaveUp,
}

impl Lesson {
    /// Takes the hands of one frame at `now`, in seconds; `fresh` if they
    /// were found in that frame and not an earlier one.
    pub fn see(&mut self, hands: &[Hand], fresh: bool, now: f64) -> Outcome {
        let since = *self.since.get_or_insert(now);
        let waited = now - since - READY;
        // One hand, the nearest: the other may be resting on something.
        let hand = hands.iter().max_by(|a, b| a.size().total_cmp(&b.size()));
        if fresh {
            self.hand = hand.is_some();
        }
        let (shape, ..) = STEPS[self.step];
        if let Some(hand) = hand.filter(|_| fresh && waited >= 0.0) {
            self.taken.push((shape, Look::of(hand)));
        }
        let got = self.taken.iter().filter(|t| t.0 == shape).count();
        if got >= WANT {
            self.step += 1;
            self.since = Some(now);
            if self.step == STEPS.len() {
                return Outcome::Learned(Taught::new(&self.taken));
            }
            return Outcome::Going(Status::Step { step: self.step, ready: READY as u8, done: 0.0, hand: self.hand });
        }
        if waited > PATIENCE {
            return Outcome::GaveUp;
        }
        Outcome::Going(Status::Step { step: self.step, ready: (-waited).max(0.0).ceil() as u8, done: got as f32 / WANT as f32, hand: self.hand })
    }
}

/// Where what was learned is kept.
pub fn file() -> Option<PathBuf> {
    Some(PathBuf::from(std::env::var_os("HOME")?).join("Library/Application Support/Kawarimi/hands.txt"))
}

pub fn load() -> Taught {
    file().and_then(|f| std::fs::read_to_string(f).ok()).map_or_else(Taught::default, |text| Taught::load(&text))
}

pub fn keep(taught: &Taught) -> std::io::Result<()> {
    let Some(file) = file() else { return Ok(()) };
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir)?;
    }
    // Whole or not at all.
    let part = file.with_extension("part");
    std::fs::write(&part, taught.save())?;
    std::fs::rename(part, file)
}

pub fn forget() -> std::io::Result<()> {
    match file().map(std::fs::remove_file) {
        Some(Err(e)) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::poses::{self, Held, Pose};

    fn hand(pose: Pose) -> Vec<Hand> {
        vec![poses::hand(pose, Held::at([640.0, 500.0], 80.0))]
    }

    #[test]
    fn asks_for_each_pose_and_learns_them() {
        let mut lesson = Lesson::default();
        let poses = [Pose::Open, Pose::Fist, Pose::Open, Pose::Open, Pose::TwoUp];
        let mut steps = Vec::new();
        let taught = (0..2000).find_map(|i| {
            let step = steps.len().saturating_sub(1);
            match lesson.see(&hand(poses[step]), true, f64::from(i) / 30.0) {
                Outcome::Going(Status::Step { step, .. }) => {
                    if step == steps.len() {
                        steps.push(i);
                    }
                    None
                }
                Outcome::Learned(taught) => Some(taught),
                _ => panic!("gave up"),
            }
        });
        let taught = taught.expect("finished");
        assert_eq!(steps.len(), 5);
        // Three seconds to get ready, then a hundred frames.
        assert!((180..200).contains(&steps[1]), "{steps:?}");
        assert_eq!(taught.read(&Look::of(&hand(Pose::Fist)[0])), Some(Shape::Fist));
    }

    #[test]
    fn gives_up_with_no_hand() {
        let mut lesson = Lesson::default();
        let gave_up = (0..900).any(|i| matches!(lesson.see(&[], true, f64::from(i) / 30.0), Outcome::GaveUp));
        assert!(gave_up);
        // Nor do frames seen twice count.
        let mut lesson = Lesson::default();
        for i in 0..400 {
            let Outcome::Going(Status::Step { step, done, .. }) = lesson.see(&hand(Pose::Fist), false, f64::from(i) / 30.0) else { panic!() };
            assert_eq!((step, done), (0, 0.0));
        }
    }
}
