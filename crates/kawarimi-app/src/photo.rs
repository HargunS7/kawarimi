//! When to take the background photo: once the person has left the view
//! and the plate has learned the background without them, with the light
//! steady if it will settle soon.

use std::collections::VecDeque;

/// Learned frames in a row with nobody in view before the photo: the plate
/// has then forgotten all but 1% of what it showed before (0.9^45).
pub const EMPTY_FRAMES: usize = 45;
/// The most of the picture a mask may cover and still count as nobody, as
/// [`crate::backdrop::Backdrop::seen_behind`] counts it.
const NOBODY: f32 = 1.0 / 200.0;
/// How far the picture's brightness may wander over those frames, as a
/// share of it, for the light to count as steady: as the person leaves,
/// the camera sets its exposure again.
const STEADY: f32 = 0.02;
/// Seconds to wait for the light to settle once nobody is in view, before
/// taking the photo anyway: the light map follows a camera still settling.
const SETTLE_AT_MOST: f64 = 4.0;
/// Seconds to wait for the person to leave before giving up.
pub const GIVE_UP: f64 = 30.0;

/// What one frame shows, for the capture.
#[derive(Clone, Copy, Debug)]
pub struct View {
    /// Whether the plate learned from the frame: it had its own mask and
    /// was not black.
    pub learned: bool,
    /// The share of the picture the person mask covers.
    pub person: f32,
    pub faces: usize,
    /// The picture's brightness, as [`crate::compositor::brightness`] gives it.
    pub brightness: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step {
    /// Someone is in view, with this many seconds left to leave.
    Waiting { left: f64 },
    /// Nobody is in view: the plate is learning the background, or the
    /// light settling.
    Clear,
    /// Copy the plate now.
    Take,
    /// They did not leave in time.
    GiveUp,
}

/// Waiting to take the background photo.
#[derive(Clone, Debug, PartialEq)]
pub struct Capture {
    asked: f64,
    /// The brightness of the learned frames in a row with nobody in view,
    /// the last `EMPTY_FRAMES` of them.
    light: VecDeque<f32>,
    /// When there had first been enough of them.
    ready_at: Option<f64>,
    /// Since the last report: the most of the picture the mask covered, and
    /// the most faces, on frames learned from.
    peak: (f32, usize),
    /// Since the last report: frames seen, and of them learned from.
    frames: (u32, u32),
    reported_at: f64,
}

impl Capture {
    /// Starts waiting at `now`, in seconds on any clock that `see` is given.
    pub fn new(now: f64) -> Self {
        Capture { asked: now, light: VecDeque::with_capacity(EMPTY_FRAMES + 1), ready_at: None, peak: (0.0, 0), frames: (0, 0), reported_at: now }
    }

    /// Notes a frame drawn at `now`, and says what to do.
    pub fn see(&mut self, now: f64, view: View) -> Step {
        self.frames.0 += 1;
        if view.learned {
            self.frames.1 += 1;
            self.peak = (self.peak.0.max(view.person), self.peak.1.max(view.faces));
            if view.person > NOBODY || view.faces > 0 {
                self.light.clear();
                self.ready_at = None;
            } else {
                self.light.push_back(view.brightness);
                if self.light.len() > EMPTY_FRAMES {
                    self.light.pop_front();
                }
                if self.light.len() == EMPTY_FRAMES && self.ready_at.is_none() {
                    self.ready_at = Some(now);
                }
            }
        }
        if let Some(ready_at) = self.ready_at
            && (self.steady() || now - ready_at >= SETTLE_AT_MOST)
        {
            return Step::Take;
        }
        let waited = now - self.asked;
        // Once they are out, the plate takes a couple of seconds more.
        let late = if self.light.is_empty() { GIVE_UP } else { GIVE_UP + SETTLE_AT_MOST + 5.0 };
        if waited >= late {
            Step::GiveUp
        } else if self.light.is_empty() {
            Step::Waiting { left: GIVE_UP - waited }
        } else {
            Step::Clear
        }
    }

    /// What it has seen lately, once a second, for the log.
    pub fn report(&mut self, now: f64) -> Option<String> {
        if now - self.reported_at < 1.0 {
            return None;
        }
        self.reported_at = now;
        let line = self.summary();
        self.peak = (0.0, 0);
        self.frames = (0, 0);
        Some(line)
    }

    /// What it has seen since the last report.
    pub fn summary(&self) -> String {
        let (lo, hi) = self.light.iter().fold((f32::MAX, f32::MIN), |(lo, hi), &b| (lo.min(b), hi.max(b)));
        let range = if self.light.is_empty() { 0.0 } else { (hi - lo) / (hi.max(1e-3)) * 100.0 };
        format!(
            "{} frame(s) seen, {} learned from: mask up to {:.2}% of the picture, up to {} face(s), {} empty frame(s) in a row, their brightness within {range:.1}%",
            self.frames.0,
            self.frames.1,
            self.peak.0 * 100.0,
            self.peak.1,
            self.light.len()
        )
    }

    fn steady(&self) -> bool {
        let (lo, hi) = self.light.iter().fold((f32::MAX, f32::MIN), |(lo, hi), &b| (lo.min(b), hi.max(b)));
        let mean = self.light.iter().sum::<f32>() / self.light.len().max(1) as f32;
        mean > 0.0 && hi - lo <= STEADY * mean
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FPS: f64 = 30.0;

    fn view(person: f32, faces: usize, brightness: f32) -> View {
        View { learned: true, person, faces, brightness }
    }

    /// Runs `frames` frames from frame `from`, giving each the view `at`
    /// gives, and says the frame on which the photo was taken, if any, and
    /// the last step.
    fn run(capture: &mut Capture, from: u32, frames: u32, at: impl Fn(u32) -> View) -> (Option<u32>, Step) {
        let mut last = Step::Clear;
        for i in from..from + frames {
            last = capture.see(f64::from(i) / FPS, at(i));
            if last == Step::Take {
                return (Some(i), last);
            }
            if last == Step::GiveUp {
                break;
            }
        }
        (None, last)
    }

    #[test]
    fn takes_the_photo_once_the_plate_has_learned_the_empty_view() {
        let mut capture = Capture::new(0.0);
        // In view for two seconds, then gone.
        let (taken, _) = run(&mut capture, 0, 200, |i| if i < 60 { view(0.2, 1, 100.0) } else { view(0.0, 0, 100.0) });
        assert_eq!(taken, Some(60 + EMPTY_FRAMES as u32 - 1));
    }

    #[test]
    fn waits_for_the_light_to_settle_but_not_for_ever() {
        // The exposure creeps up 0.5% a frame after they leave, for two
        // seconds, then holds: wait for that, and no longer than it takes
        // the creep to leave the frames looked at.
        let mut capture = Capture::new(0.0);
        let creeping = |i: u32| view(0.0, 0, 100.0 * (1.0 + 0.005 * i.min(60) as f32));
        let (taken, _) = run(&mut capture, 0, 300, creeping);
        let taken = taken.unwrap();
        assert!((60 + EMPTY_FRAMES as u32 / 2..=60 + EMPTY_FRAMES as u32).contains(&taken), "{taken}");
        // A light that never settles: take it anyway, a few seconds on.
        let mut capture = Capture::new(0.0);
        let (taken, _) = run(&mut capture, 0, 600, |i| view(0.0, 0, 100.0 * (1.0 + 0.002 * i as f32)));
        let seconds = f64::from(taken.unwrap()) / FPS;
        let ready = (EMPTY_FRAMES - 1) as f64 / FPS;
        assert!((seconds - ready - SETTLE_AT_MOST).abs() < 0.1, "{seconds}");
    }

    #[test]
    fn coming_back_starts_the_count_again() {
        let mut capture = Capture::new(0.0);
        // Out for 30 frames, a face shows for one, then out for good.
        let at = |i: u32| if i == 30 { view(0.0, 1, 100.0) } else { view(0.0, 0, 100.0) };
        let (taken, _) = run(&mut capture, 0, 200, at);
        assert_eq!(taken, Some(31 + EMPTY_FRAMES as u32 - 1));
        // A hand at the edge of the view is someone too; a speck is not.
        let mut capture = Capture::new(0.0);
        let at = |i: u32| if i == 30 { view(0.02, 0, 100.0) } else { view(0.001, 0, 100.0) };
        assert_eq!(run(&mut capture, 0, 200, at).0, Some(31 + EMPTY_FRAMES as u32 - 1));
    }

    #[test]
    fn frames_not_learned_from_neither_count_nor_reset() {
        let mut capture = Capture::new(0.0);
        // Every other frame has no mask of its own, or is black.
        let at = |i: u32| if i % 2 == 1 { View { learned: false, person: 0.3, faces: 1, brightness: 0.0 } } else { view(0.0, 0, 100.0) };
        assert_eq!(run(&mut capture, 0, 200, at).0, Some(2 * (EMPTY_FRAMES as u32 - 1)));
    }

    #[test]
    fn gives_up_if_they_stay() {
        let mut capture = Capture::new(0.0);
        let (taken, step) = run(&mut capture, 0, 2000, |_| view(0.2, 1, 100.0));
        assert_eq!((taken, step), (None, Step::GiveUp));
        // But not while the plate is learning the view they have just left.
        let mut capture = Capture::new(0.0);
        let leave = (GIVE_UP * FPS) as u32 - 10;
        let (taken, _) = run(&mut capture, 0, 2000, |i| if i < leave { view(0.2, 1, 100.0) } else { view(0.0, 0, 100.0) });
        assert_eq!(taken, Some(leave + EMPTY_FRAMES as u32 - 1));
    }

    #[test]
    fn says_how_long_is_left() {
        let mut capture = Capture::new(10.0);
        let Step::Waiting { left } = capture.see(12.5, view(0.2, 1, 100.0)) else { panic!() };
        assert!((left - (GIVE_UP - 2.5)).abs() < 1e-9);
        assert_eq!(capture.see(12.6, view(0.0, 0, 100.0)), Step::Clear);
    }
}
