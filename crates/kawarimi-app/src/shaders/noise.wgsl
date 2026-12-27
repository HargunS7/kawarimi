// Noise shared with the CPU side (src/effects/noise.rs), which must compute
// the same values: effects place particles where the GPU dissolves pixels.

fn hash2(ix: i32, iy: i32, seed: u32) -> f32 {
    var h = (u32(ix) * 0x8da6b343u) ^ (u32(iy) * 0xd8163841u) ^ (seed * 0xcb1ab31fu);
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    h = h ^ (h >> 16u);
    return f32(h >> 8u) / 16777216.0;
}

fn value_noise(p: vec2<f32>, seed: u32) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let ix = i32(i.x);
    let iy = i32(i.y);
    let a = hash2(ix, iy, seed);
    let b = hash2(ix + 1, iy, seed);
    let c = hash2(ix, iy + 1, seed);
    let d = hash2(ix + 1, iy + 1, seed);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Three octaves, 0..1.
fn fbm(p: vec2<f32>, seed: u32) -> f32 {
    return 0.5 * value_noise(p, seed)
        + 0.3 * value_noise(p * 2.03 + vec2<f32>(17.1, 5.3), seed + 1u)
        + 0.2 * value_noise(p * 4.01 + vec2<f32>(3.7, 31.7), seed + 2u);
}

// When the dissolve front reaches a point, 0..1. `q` is the point in height
// units (x scaled by the aspect ratio), `origin` where the front starts,
// `reach` the distance it covers, `spread` how much it follows distance
// rather than noise, `scale` the size of noise features.
fn front_value(q: vec2<f32>, origin: vec2<f32>, reach: f32, spread: f32, scale: f32, seed: u32) -> f32 {
    let dist = distance(q, origin) / reach;
    return clamp(spread * dist + (1.0 - spread) * fbm(q * scale, seed), 0.0, 1.0);
}
