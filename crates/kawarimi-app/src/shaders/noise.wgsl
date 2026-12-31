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

// The pieces a broken mirror falls into: a lattice of corners, each moved a
// little, whose cells are cut in two. As in src/effects/shatter.rs.
const SHARD_CELL: f32 = 0.15;

fn shard_corner(ix: i32, iy: i32, seed: u32) -> vec2<f32> {
    let off = vec2<f32>(hash2(ix, iy, seed + 101u), hash2(ix, iy, seed + 103u)) - 0.5;
    return (vec2<f32>(f32(ix), f32(iy)) + 0.72 * off) * SHARD_CELL;
}

// The corners of one half of a cell, in order round it.
fn shard_corners(ix: i32, iy: i32, half: i32, seed: u32) -> array<vec2<f32>, 3> {
    let a = shard_corner(ix, iy, seed);
    let b = shard_corner(ix + 1, iy, seed);
    let c = shard_corner(ix + 1, iy + 1, seed);
    let d = shard_corner(ix, iy + 1, seed);
    if hash2(ix, iy, seed + 107u) < 0.5 {
        if half == 0 {
            return array<vec2<f32>, 3>(a, b, c);
        }
        return array<vec2<f32>, 3>(a, c, d);
    }
    if half == 0 {
        return array<vec2<f32>, 3>(a, b, d);
    }
    return array<vec2<f32>, 3>(b, c, d);
}

// How far askew a piece sits once it is cracked: its picture no longer meets
// its neighbours'.
fn shard_askew(ix: i32, iy: i32, half: i32, seed: u32) -> vec2<f32> {
    return vec2<f32>(hash2(ix, iy, seed + 73u + u32(half)), hash2(iy, ix, seed + 75u + u32(half))) - 0.5;
}

// How far inside a triangle `q` is, below 0 outside.
fn inside_shard(q: vec2<f32>, corners: array<vec2<f32>, 3>) -> f32 {
    var c = corners;
    var d = 10.0;
    for (var i = 0; i < 3; i++) {
        let from_corner = c[i];
        let along = normalize(c[(i + 1) % 3] - from_corner);
        let rel = q - from_corner;
        d = min(d, along.x * rel.y - along.y * rel.x);
    }
    return d;
}

// The piece `q` is in: its cell, which half of it, and how far in from its
// edge.
fn shard_at(q: vec2<f32>, seed: u32) -> vec4<f32> {
    let at = vec2<i32>(floor(q / SHARD_CELL));
    var best = vec4<f32>(0.0, 0.0, 0.0, -10.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            for (var half = 0; half < 2; half++) {
                let d = inside_shard(q, shard_corners(at.x + x, at.y + y, half, seed));
                if d > best.w {
                    best = vec4<f32>(f32(at.x + x), f32(at.y + y), f32(half), d);
                }
            }
        }
    }
    return best;
}
