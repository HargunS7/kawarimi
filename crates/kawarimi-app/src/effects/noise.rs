//! Noise matching `shaders/noise.wgsl` exactly, so effects can place particles
//! where the GPU dissolves pixels.

pub(super) fn hash2(ix: i32, iy: i32, seed: u32) -> f32 {
    let mut h = (ix as u32).wrapping_mul(0x8da6_b343) ^ (iy as u32).wrapping_mul(0xd816_3841) ^ seed.wrapping_mul(0xcb1a_b31f);
    h = (h ^ (h >> 16)).wrapping_mul(0x7feb_352d);
    h = (h ^ (h >> 15)).wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    (h >> 8) as f32 / 16_777_216.0
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn value_noise([x, y]: [f32; 2], seed: u32) -> f32 {
    let (ix, iy) = (x.floor(), y.floor());
    let (fx, fy) = (x - ix, y - iy);
    let (ux, uy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let (ix, iy) = (ix as i32, iy as i32);
    let a = hash2(ix, iy, seed);
    let b = hash2(ix + 1, iy, seed);
    let c = hash2(ix, iy + 1, seed);
    let d = hash2(ix + 1, iy + 1, seed);
    mix(mix(a, b, ux), mix(c, d, ux), uy)
}

/// Three octaves of value noise, 0..1.
pub fn fbm([x, y]: [f32; 2], seed: u32) -> f32 {
    0.5 * value_noise([x, y], seed)
        + 0.3 * value_noise([x * 2.03 + 17.1, y * 2.03 + 5.3], seed.wrapping_add(1))
        + 0.2 * value_noise([x * 4.01 + 3.7, y * 4.01 + 31.7], seed.wrapping_add(2))
}

/// Where a dissolve starts and how it spreads; see `front_value` in
/// `shaders/noise.wgsl`. Points are in height units: x runs 0..aspect.
#[derive(Clone, Copy, Debug)]
pub struct Front {
    pub origin: [f32; 2],
    pub reach: f32,
    pub spread: f32,
    pub scale: f32,
    pub seed: u32,
}

impl Front {
    /// When the front reaches `q`, 0..1.
    pub fn value(&self, q: [f32; 2]) -> f32 {
        let dist = ((q[0] - self.origin[0]).hypot(q[1] - self.origin[1])) / self.reach;
        (self.spread * dist + (1.0 - self.spread) * fbm([q[0] * self.scale, q[1] * self.scale], self.seed)).clamp(0.0, 1.0)
    }
}
