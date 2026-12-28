//! The One Euro filter: smooths jitter when a point is still and stays
//! responsive when it moves fast (Casiez, Roussel and Vogel, CHI 2012).

use std::f32::consts::TAU;

/// Tuning for [`OneEuro`]. Speeds are in units of the `scale` passed to
/// [`OneEuro::filter`] per second, so one setting works at any hand size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OneEuroParams {
    /// Cut-off frequency (Hz) when still. Lower is smoother but laggier.
    pub min_cutoff: f32,
    /// How fast the cut-off rises with speed. Higher reacts faster.
    pub beta: f32,
    /// Cut-off (Hz) for the speed estimate itself.
    pub d_cutoff: f32,
}

impl Default for OneEuroParams {
    fn default() -> Self {
        Self { min_cutoff: 1.0, beta: 2.0, d_cutoff: 1.0 }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct OneEuro {
    last: Option<(f64, f32)>,
    speed: f32,
}

impl OneEuro {
    /// Filters sample `x` taken at `time` seconds. `scale` is the size of the
    /// tracked object in the same units as `x`.
    pub fn filter(&mut self, x: f32, time: f64, scale: f32, p: &OneEuroParams) -> f32 {
        let Some((t0, x0)) = self.last else {
            self.last = Some((time, x));
            return x;
        };
        let dt = (time - t0) as f32;
        if dt <= 0.0 {
            return x0;
        }
        let speed = (x - x0) / dt / scale.max(1e-6);
        self.speed += (speed - self.speed) * alpha(p.d_cutoff, dt);
        let cutoff = p.min_cutoff + p.beta * self.speed.abs();
        let y = x0 + (x - x0) * alpha(cutoff, dt);
        self.last = Some((time, y));
        y
    }
}

/// How far smoothing leaves a moving point behind, and how fast it moves.
///
/// Smoothing buys steadiness with delay. What it took off each frame is that
/// delay plus jitter, so the average over the last few frames is close to the
/// delay alone, and adding it back puts the point where it is now.
#[derive(Clone, Copy, Debug, Default)]
pub struct Trail {
    last: Option<(f64, [f32; 2])>,
    speed: [f32; 2],
    behind: [f32; 2],
}

/// Cut-off (Hz) for the averages in [`Trail`].
const TRAIL_CUTOFF: f32 = 8.0;
/// Speeds, in scales per second, under which a point counts as still, its
/// movement being jitter, and over which it surely moves.
const STILL: f32 = 0.05;
const MOVING: f32 = 0.25;

impl Trail {
    /// Takes where a point was seen and where smoothing put it, at `time`
    /// seconds. Gives how far behind it is and its speed per second, both
    /// nothing while it is still.
    pub fn see(&mut self, seen: [f32; 2], smooth: [f32; 2], time: f64, scale: f32) -> ([f32; 2], [f32; 2]) {
        if let Some((t0, was)) = self.last {
            let dt = (time - t0) as f32;
            if dt > 0.0 {
                let k = alpha(TRAIL_CUTOFF, dt);
                for i in 0..2 {
                    self.speed[i] += ((smooth[i] - was[i]) / dt - self.speed[i]) * k;
                    self.behind[i] += (seen[i] - smooth[i] - self.behind[i]) * k;
                }
            }
        }
        self.last = Some((time, smooth));
        let pace = self.speed[0].hypot(self.speed[1]) / scale.max(1e-6);
        let k = ((pace - STILL) / (MOVING - STILL)).clamp(0.0, 1.0);
        let k = k * k * (3.0 - 2.0 * k);
        (self.behind.map(|v| v * k), self.speed.map(|v| v * k))
    }
}

fn alpha(cutoff: f32, dt: f32) -> f32 {
    let tau = 1.0 / (TAU * cutoff);
    1.0 / (1.0 + tau / dt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn still_signal_is_smoothed_fast_motion_follows() {
        let p = OneEuroParams::default();
        let mut f = OneEuro::default();
        // Jitter of +-1 around 100 settles close to 100.
        let mut y = 0.0;
        for i in 0..60 {
            y = f.filter(100.0 + if i % 2 == 0 { 1.0 } else { -1.0 }, i as f64 / 30.0, 100.0, &p);
        }
        assert!((y - 100.0).abs() < 0.5, "{y}");
        // A jump of 5 hand widths is followed most of the way within 3 frames.
        for i in 60..63 {
            y = f.filter(600.0, i as f64 / 30.0, 100.0, &p);
        }
        assert!(y > 450.0, "{y}");
    }

    /// Smooths a path as hand tracking does, in units of 100 a scale, and
    /// gives, for each frame, where it is, its smoothed place, and that with
    /// the trail made up for.
    fn follow(path: impl Fn(f64) -> f32) -> Vec<[f32; 3]> {
        let (mut f, mut trail) = (OneEuro::default(), Trail::default());
        (0..90)
            .map(|i| {
                let t = f64::from(i) / 30.0;
                let x = path(t);
                let y = f.filter(x, t, 100.0, &OneEuroParams::default());
                let (behind, _) = trail.see([x, 0.0], [y, 0.0], t, 100.0);
                [x, y, y + behind[0]]
            })
            .collect()
    }

    #[test]
    fn a_trail_is_made_up_for_without_running_past_a_stop() {
        let off = |v: &[[f32; 3]], k: usize| (v.iter().map(|p| (p[k] - p[0]).powi(2)).sum::<f32>() / v.len() as f32).sqrt();
        let wave = follow(|t| 50.0 * (t as f32 * TAU * 0.8).sin());
        assert!(off(&wave, 2) < 0.25 * off(&wave, 1), "{} against {}", off(&wave, 2), off(&wave, 1));
        let stop = follow(|t| {
            let k = (t as f32 / 0.5).min(1.0);
            120.0 * k * k * (3.0 - 2.0 * k)
        });
        let past = stop.iter().map(|p| p[2] - 120.0).fold(0.0, f32::max);
        assert!(past < 1.5, "{past} past where it stopped");
    }

    #[test]
    fn a_still_point_is_no_less_steady() {
        // Jitter no two frames of which are alike.
        let v = follow(|t| 0.4 * (t as f32 * 947.0).sin());
        for p in &v[30..] {
            assert!((p[2] - p[1]).abs() < 0.02, "{p:?}");
        }
    }
}
