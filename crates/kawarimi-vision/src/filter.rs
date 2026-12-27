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
}
