//! Kyoka Suigetsu: what everyone was looking at was a mirror. It cracks from
//! the person outwards, by `mirror_at` in shaders/moves.wgsl, and falls in
//! pieces that keep the picture they held, with the empty room behind it.

use super::{Body, Edge, Moment, Rng, SPRITE_SHARD, Scene, Sprite, Sweep, Transition, corner, noise::hash2, smoothstep};

/// While the cracks spread, before anything falls.
const CRACK: f32 = 0.55;
const FALL: f32 = 1.15;
/// Shared with `shaders/noise.wgsl`.
const CELL: f32 = 0.15;
/// Half the width of a piece's sprite: no corner is farther from its middle.
const SIZE: f32 = 0.215;

struct Piece {
    cell: [i32; 2],
    half: i32,
    middle: [f32; 2],
    /// How long after the mirror breaks it lets go, in seconds.
    late: f32,
    v: [f32; 2],
    spin: f32,
    tumble: f32,
}

pub struct MirrorShatter {
    origin: [f32; 2],
    reach: f32,
    pieces: Vec<Piece>,
    seed: u32,
}

/// The lattice's corners, as in `shaders/noise.wgsl`.
fn corner_at(ix: i32, iy: i32, seed: u32) -> [f32; 2] {
    let off = [hash2(ix, iy, seed + 101) - 0.5, hash2(ix, iy, seed + 103) - 0.5];
    [(ix as f32 + 0.72 * off[0]) * CELL, (iy as f32 + 0.72 * off[1]) * CELL]
}

fn corners(ix: i32, iy: i32, half: i32, seed: u32) -> [[f32; 2]; 3] {
    let [a, b, c, d] = [[ix, iy], [ix + 1, iy], [ix + 1, iy + 1], [ix, iy + 1]].map(|[x, y]| corner_at(x, y, seed));
    match (hash2(ix, iy, seed + 107) < 0.5, half) {
        (true, 0) => [a, b, c],
        (true, _) => [a, c, d],
        (false, 0) => [a, b, d],
        (false, _) => [b, c, d],
    }
}

fn middle(c: &[[f32; 2]; 3]) -> [f32; 2] {
    [(c[0][0] + c[1][0] + c[2][0]) / 3.0, (c[0][1] + c[1][1] + c[2][1]) / 3.0]
}

impl MirrorShatter {
    pub fn new(moment: &Moment<'_>, seed: u32) -> Self {
        let mut rng = Rng::new(u64::from(seed) * 0x44_7a1d + 11);
        let origin = Body::find(moment, 0, &mut rng).origin;
        let reach = corner(origin, moment.aspect);
        let seed = seed & 0xffff;
        let mut pieces = Vec::new();
        for iy in -1..=(1.0 / CELL).ceil() as i32 {
            for ix in -1..=(moment.aspect / CELL).ceil() as i32 {
                for half in 0..2 {
                    let middle = middle(&corners(ix, iy, half, seed));
                    let rel = [middle[0] - origin[0], middle[1] - origin[1]];
                    let far = rel[0].hypot(rel[1]).max(0.05);
                    // Struck from the middle: what is near goes first and
                    // is thrown harder.
                    let push = 0.5 * (-1.6 * far).exp() + 0.06;
                    pieces.push(Piece {
                        cell: [ix, iy],
                        half,
                        middle,
                        late: 0.22 * far / reach + rng.range(0.0, 0.14),
                        v: [rel[0] / far * push + rng.range(-0.08, 0.08), rel[1] / far * push * 0.6 + rng.range(-0.22, 0.02)],
                        spin: rng.range(-2.4, 2.4),
                        tumble: rng.range(2.0, 6.5) * if rng.unit() > 0.5 { 1.0 } else { -1.0 },
                    });
                }
            }
        }
        // Drawn far to near: the last to let go lie behind.
        pieces.sort_by(|a, b| b.late.total_cmp(&a.late));
        Self { origin, reach, pieces, seed }
    }
}

impl Transition for MirrorShatter {
    fn duration(&self) -> f32 {
        CRACK + FALL
    }

    fn return_from(&self) -> f32 {
        CRACK + FALL * 0.85
    }

    fn scene(&self, t: f32, _: bool) -> Scene {
        let since = t - CRACK;
        let progress = if since < 0.0 { 0.49 * (t / CRACK).max(0.0) } else { 0.5 + 0.5 * (since / (FALL * 0.8)).min(1.0) };
        let sprites = if since < 0.0 {
            Vec::new()
        } else {
            self.pieces
                .iter()
                .filter_map(|p| {
                    let age = (since - p.late).max(0.0);
                    let pos = [p.middle[0] + p.v[0] * age, p.middle[1] + p.v[1] * age + 1.9 * age * age];
                    let alpha = 1.0 - smoothstep(FALL * 0.7, FALL * 0.9, since);
                    (pos[1] < 1.0 + SIZE && alpha > 0.0).then(|| Sprite {
                        pos,
                        size: SIZE,
                        angle: p.spin * age,
                        alpha,
                        phase: p.tumble * age,
                        kind: SPRITE_SHARD,
                        seed: p.half as f32,
                        extra: [p.cell[0] as f32, p.cell[1] as f32],
                        ..Sprite::default()
                    })
                })
                .collect()
        };
        Scene { sweep: Some(Sweep { progress, edge: Edge::Shatter, origin: self.origin, reach: self.reach, seed: self.seed }), sprites, ..Scene::default() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_piece_fits_its_sprite_and_keeps_its_shape() {
        for seed in [1, 77, 40_000] {
            for (ix, iy) in (-1..14).flat_map(|x| (-1..8).map(move |y| (x, y))) {
                for half in 0..2 {
                    let c = corners(ix, iy, half, seed);
                    let m = middle(&c);
                    for p in c {
                        assert!((p[0] - m[0]).hypot(p[1] - m[1]) < SIZE, "sticks out at {ix} {iy}");
                    }
                    // The shader needs its corners in order round it.
                    let turn = (c[1][0] - c[0][0]) * (c[2][1] - c[0][1]) - (c[1][1] - c[0][1]) * (c[2][0] - c[0][0]);
                    assert!(turn > 0.0, "inside out at {ix} {iy} {half}");
                }
            }
        }
    }
}
