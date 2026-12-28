//! Keeps count of how much of the background behind the person has been
//! seen. The compositor's plate learns the background only where no one is
//! (see `fs_plate`), so a person who has not moved since the app started
//! leaves a hole there that effects can only fill with a blur.

use kawarimi_vision::PersonMask;

use crate::compositor::PLATE_RATE;

/// How far past the person's edge the plate stays clear, in height units:
/// the `grown_mask` radius `fs_plate` uses.
const GROW: f32 = 0.045;

/// How wide the masks are looked at, about: finer ones only take longer.
const ACROSS: usize = 256;

pub struct Backdrop {
    /// How much of the plate has been learnt, 0..1, at the resolution of a
    /// mask `ACROSS` wide.
    seen: Vec<f32>,
    size: (usize, usize),
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Backdrop {
    pub fn new() -> Self {
        Self { seen: Vec::new(), size: (0, 0) }
    }

    /// Learns from a fresh mask, as the plate does from the frame it came with.
    pub fn learn(&mut self, mask: &PersonMask, aspect: f32) {
        let mask = mask.coarser(ACROSS);
        let (w, h) = (mask.width, mask.height);
        if self.size != (w, h) {
            self.seen = vec![0.0; w * h];
            self.size = (w, h);
        }
        // The eight directions `grown_mask` looks in, at its full and half
        // radius, in mask pixels.
        let r = [GROW / aspect * w as f32, GROW * h as f32];
        let offsets: Vec<(isize, isize)> = (0..8)
            .flat_map(|i| {
                let a = i as f32 * std::f32::consts::FRAC_PI_4;
                [1.0, 0.5].map(|k| ((a.cos() * r[0] * k).round() as isize, (a.sin() * r[1] * k).round() as isize))
            })
            .collect();
        let at = |x: isize, y: isize| mask.data[y.clamp(0, h as isize - 1) as usize * w + x.clamp(0, w as isize - 1) as usize];
        for y in 0..h as isize {
            for x in 0..w as isize {
                let grown = offsets.iter().fold(at(x, y), |m, &(dx, dy)| m.max(at(x + dx, y + dy)));
                let learn = PLATE_RATE * (1.0 - smoothstep(0.04, 0.25, grown));
                let seen = &mut self.seen[y as usize * w + x as usize];
                *seen += learn * (1.0 - *seen);
            }
        }
    }

    /// How much of the background the person now covers has been seen,
    /// 0..1, or None with no one in view.
    pub fn seen_behind(&self, mask: &PersonMask) -> Option<f32> {
        let mask = mask.coarser(ACROSS);
        if self.size != (mask.width, mask.height) {
            return None;
        }
        let (mut sum, mut count) = (0.0, 0usize);
        for (&m, &seen) in mask.data.iter().zip(&self.seen) {
            if m > 0.5 {
                sum += seen;
                count += 1;
            }
        }
        // Too small to be a person, or nobody.
        (count * 200 > mask.data.len()).then(|| sum / count as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn person(width: usize, height: usize, x0: usize, x1: usize) -> PersonMask {
        let data = (0..width * height).map(|i| if (x0..x1).contains(&(i % width)) && i / width > height / 4 { 1.0 } else { 0.0 }).collect();
        PersonMask { width, height, data }
    }

    #[test]
    fn sitting_still_hides_the_background_until_the_person_moves() {
        let aspect = 16.0 / 9.0;
        let mut backdrop = Backdrop::new();
        let still = person(256, 144, 100, 160);
        for _ in 0..90 {
            backdrop.learn(&still, aspect);
        }
        assert!(backdrop.seen_behind(&still).unwrap() < 0.01, "nothing behind a still person is seen");

        // They step aside for a second, then come back.
        let aside = person(256, 144, 200, 250);
        for _ in 0..30 {
            backdrop.learn(&aside, aspect);
        }
        let seen = backdrop.seen_behind(&still).unwrap();
        assert!(seen > 0.9, "a second away shows most of it, got {seen}");

        let empty = PersonMask { width: 256, height: 144, data: vec![0.0; 256 * 144] };
        assert_eq!(backdrop.seen_behind(&empty), None);
    }
}
