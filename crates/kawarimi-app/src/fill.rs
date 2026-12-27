//! Guessing the background nobody has seen yet.
//!
//! The plate only learns what is behind someone once they move, and people
//! usually sit still. So now and then the compositor hands over a copy of
//! the plate, and an inpainting model paints in the parts never seen, on its
//! own thread, off the frame's path. The compositor shows the guess wherever
//! the plate is still unsure.

use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Instant;

use kawarimi_vision::{Inpainter, ModelPaths, PersonMask};

use crate::tone::Tone;

/// A copy of the plate's top level: half-float RGBA, premultiplied, alpha
/// how much has been seen.
pub struct PlateCopy {
    pub width: u32,
    pub height: u32,
    /// Bytes between rows.
    pub stride: usize,
    pub data: Vec<u8>,
    /// A coarse mip level of the plate, copied with it.
    pub grid: Grid,
}

/// A coarse mip level of the plate, premultiplied linear RGBA: each cell is
/// the average of a patch of the picture.
#[derive(Clone)]
pub struct Grid {
    pub width: usize,
    pub height: usize,
    pub cells: Vec<[f32; 4]>,
}

impl Grid {
    /// From `height` rows of half-float RGBA, `stride` bytes apart.
    pub fn decode(bytes: &[u8], stride: usize, width: usize, height: usize) -> Self {
        let cells = (0..height)
            .flat_map(|y| bytes[y * stride..][..width * 8].as_chunks::<8>().0)
            .map(|px| [0, 2, 4, 6].map(|i| f16_to_f32(u16::from_le_bytes([px[i], px[i + 1]]))))
            .collect();
        Grid { width, height, cells }
    }
}

/// The colours of the background around a guess when it was made, so the
/// guess can follow the light when it changes.
///
/// The guess keeps the light it was made in, while the camera's changes: it
/// is still settling just after it starts, and rooms get lighter and darker.
/// Comparing the wall just around the guess then and now says how much. Not
/// the whole picture: cameras brighten the edges more than the middle as
/// they settle. Only patches of it that were seen when the guess was made
/// count, the same ones each time, and not those near the person now, which
/// the plate is not learning; the middle of the changes is taken, so a few
/// patches gone wrong, such as the person learned where the mask missed
/// them, do not count.
#[derive(Clone)]
pub struct Pin {
    width: usize,
    height: usize,
    /// For each cell, whether it is in the band around the guess, and its
    /// colour then.
    cells: Vec<Option<[f32; 3]>>,
}

/// The band around the guess, in cells past the one next to it.
const BAND: usize = 5;

/// Fewest cells in the band: with fewer, the whole picture is the band.
const LEAST_BAND: usize = 12;

/// Fewest band cells to tell the light by.
const LEAST_TO_TELL: usize = 6;

impl Pin {
    /// For a guess with alpha `guess_alpha` at `width` x `height`, on the
    /// plate whose coarse level was `grid` when it was copied.
    pub fn new(grid: &Grid, guess_alpha: impl Iterator<Item = u8>, width: usize, height: usize) -> Self {
        let (gw, gh) = (grid.width, grid.height);
        let mut guessed = vec![false; gw * gh];
        for (i, a) in guess_alpha.enumerate() {
            if a > 0 {
                let (x, y) = (i % width, i / width);
                guessed[(y * gh / height).min(gh - 1) * gw + (x * gw / width).min(gw - 1)] = true;
            }
        }
        // A cell's patch can reach past its share of the picture: mip levels
        // of odd sizes are not exact halves. So the band starts a cell out.
        let distance = cell_distance(&guessed, gw, gh);
        let colour = |[r, g, b, a]: [f32; 4]| (a >= SEEN).then(|| [r / a, g / a, b / a]);
        let band = |near: usize| -> Vec<Option<[f32; 3]>> {
            grid.cells.iter().zip(&distance).map(|(&c, &d)| if (2..=near).contains(&d) { colour(c) } else { None }).collect()
        };
        let mut cells = band(BAND + 1);
        if cells.iter().flatten().count() < LEAST_BAND {
            cells = band(usize::MAX);
        }
        Pin { width: gw, height: gh, cells }
    }

    /// For a photo of the whole background, on the plate whose coarse level
    /// was `grid` when it was taken: every cell it saw tells the light.
    pub fn whole(grid: &Grid) -> Self {
        let colour = |&[r, g, b, a]: &[f32; 4]| (a >= SEEN).then(|| [r / a, g / a, b / a]);
        Pin { width: grid.width, height: grid.height, cells: grid.cells.iter().map(colour).collect() }
    }

    /// One for no guess: it never changes the light.
    pub fn none() -> Self {
        Pin { width: 0, height: 0, cells: Vec::new() }
    }

    /// Whether no cell counts, as for no guess.
    pub fn is_empty(&self) -> bool {
        self.cells.iter().all(Option::is_none)
    }

    /// The average colour of the band then, linear.
    pub fn light(&self) -> [f32; 3] {
        let n = self.cells.iter().flatten().count().max(1) as f32;
        let sum = self.cells.iter().flatten().fold([0.0f32; 3], |sum, c| std::array::from_fn(|k| sum[k] + c[k]));
        sum.map(|v| v / n)
    }

    /// For a photo of the whole background: how its tones have changed in
    /// `now`, and how much brighter each part of it is beyond that, told
    /// where the person does not cover it. None when too little is left.
    pub fn matched(&self, now: &Grid, covered: &[bool]) -> Option<(Tone, Light)> {
        if (now.width, now.height) != (self.width, self.height) {
            return None;
        }
        let patches: Vec<([f32; 3], [f32; 3])> = self
            .cells
            .iter()
            .zip(&now.cells)
            .enumerate()
            .filter(|(i, (_, now))| now[3] >= SEEN && !covered.get(*i).copied().unwrap_or(false))
            .filter_map(|(_, (then, &[r, g, b, a]))| then.map(|then| (then, [r / a, g / a, b / a])))
            .collect();
        let tone = Tone::fit(&patches)?;
        let toned = Pin { width: self.width, height: self.height, cells: self.cells.iter().map(|c| c.map(|c| tone.of(c))).collect() };
        let light = toned.gain(now, covered)?;
        Some((tone, light))
    }

    /// How much brighter each channel is in `now` than then, across the
    /// picture: matched on the band cells not `covered` by the person now,
    /// and spread smoothly between them, as the light changes differently
    /// on each side. None when too few are left to tell by.
    pub fn gain(&self, now: &Grid, covered: &[bool]) -> Option<Light> {
        if (now.width, now.height) != (self.width, self.height) {
            return None;
        }
        let mut ratios: Vec<(usize, [f32; 3])> = Vec::new();
        for (i, (then, &[r, g, b, a])) in self.cells.iter().zip(&now.cells).enumerate() {
            let Some(then) = then else { continue };
            if a < SEEN || covered.get(i).copied().unwrap_or(false) || then.iter().any(|&v| v < 1e-3) {
                continue;
            }
            ratios.push((i, [r / a / then[0], g / a / then[1], b / a / then[2]]));
        }
        let (middle, cells, odd) = spread(&ratios, self.width, self.height, SPREAD, Lean::Picture)?;
        let clamp = |v: f32| v.clamp(0.5, 2.0);
        Some(Light { width: self.width, height: self.height, cells: cells.iter().map(|c| c.map(clamp)).collect(), middle: middle.map(clamp), odd })
    }
}

/// Spreads `changes` told on some cells of a `width` x `height` grid, each a
/// gain per channel, smoothly over all of it, about `reach` cells from each,
/// with the middle change. Those far from the change fitted through the
/// rest are not the light changing but a patch, such as the person learned
/// where the mask missed them, and are left out. None when
/// too few cells are left to tell by. Also says what share of the cells were
/// left out so.
///
/// Each cell gets the change on a plane fitted through the cells around it,
/// nearer ones counting more, not their average: the light often changes
/// more toward one side of the picture, and in a hole the nearest cells on
/// each side are further out than the hole's own edge, so an average would
/// carry each side's change too far in. Leaning the plane away from
/// `Lean::Picture`'s costs a little, so a few cells all on one side do not
/// tip it far; and far from any cell, as deep in a person reaching the
/// bottom of the picture, that is what is left.
fn spread(changes: &[(usize, [f32; 3])], width: usize, height: usize, reach: usize, lean: Lean) -> Option<([f32; 3], Vec<[f32; 3]>, f32)> {
    if changes.len() < LEAST_TO_TELL {
        return None;
    }
    let middle: [f32; 3] = std::array::from_fn(|k| {
        let mut r: Vec<f32> = changes.iter().map(|(_, c)| c[k]).collect();
        let mid = r.len() / 2;
        *r.select_nth_unstable_by(mid, f32::total_cmp).1
    });
    let mut change = [vec![0.0f32; width * height], vec![0.0f32; width * height], vec![0.0f32; width * height]];
    for &(i, c) in changes {
        for k in 0..3 {
            change[k][i] = c[k];
        }
    }
    // First the cells near the middle change; then, again, those near the
    // change fitted through them, as the light changes more on some side
    // and on bright things than dark: so the cells left out at first for
    // being far from the middle come back where the light says they should.
    let mut known = vec![0.0f32; width * height];
    for &(i, c) in changes {
        if (0..3).all(|k| (c[k] / middle[k]).ln().abs() < ODD_PATCH) {
            known[i] = 1.0;
        }
    }
    let mut cells = fit(&known, &change, width, height, reach, lean, middle);
    for _ in 0..REFIT {
        known.fill(0.0);
        for &(i, c) in changes {
            if (0..3).all(|k| (c[k] / cells[i][k]).ln().abs() < ODD_PATCH) {
                known[i] = 1.0;
            }
        }
        cells = fit(&known, &change, width, height, reach, lean, middle);
    }
    let odd = 1.0 - known.iter().sum::<f32>() / changes.len() as f32;
    Some((middle, cells, odd))
}

/// How many times the cells are told again against the change fitted
/// through them.
const REFIT: usize = 2;

/// The change at every cell, fitted through the `known` cells' `change`.
fn fit(known: &[f32], change: &[Vec<f32>; 3], width: usize, height: usize, reach: usize, lean: Lean, middle: [f32; 3]) -> Vec<[f32; 3]> {
    let whole = match lean {
        Lean::Picture => whole_surface(known, change, width, height, middle),
        Lean::Flat => middle.map(Surface::level),
    };
    // Weights by distance, times the distance to the power 0, 1 and 2, for
    // the sums the plane is fitted from.
    let reach = reach as isize;
    let kernel = |power: i32| -> Vec<f32> { (-3 * reach..=3 * reach).map(|d| (d as f32).powi(power) * (-0.5 * (d as f32 / reach as f32).powi(2)).exp()).collect() };
    let k = [kernel(0), kernel(1), kernel(2)];
    let sum = |values: &[f32], across: usize, down: usize| blur(values, width, height, &k[across], &k[down]);
    let (n, nx, ny, nxx, nyy, nxy) = (sum(known, 0, 0), sum(known, 1, 0), sum(known, 0, 1), sum(known, 2, 0), sum(known, 0, 2), sum(known, 1, 1));
    let weighted: Vec<Vec<f32>> = change.iter().map(|c| c.iter().zip(known).map(|(c, m)| c * m).collect()).collect();
    let fits: Vec<[Vec<f32>; 3]> = weighted.iter().map(|g| [sum(g, 0, 0), sum(g, 1, 0), sum(g, 0, 1)]).collect();
    (0..width * height)
        .map(|i| {
            let n0 = f64::from(n[i]);
            let lean = LEAN * n0 + 1e-9;
            let m = [
                [n0 + f64::from(FAR), f64::from(nx[i]), f64::from(ny[i])],
                [f64::from(nx[i]), f64::from(nxx[i]) + lean, f64::from(nxy[i])],
                [f64::from(ny[i]), f64::from(nxy[i]), f64::from(nyy[i]) + lean],
            ];
            let (x, y) = ((i % width) as f64, (i / width) as f64);
            std::array::from_fn(|c| {
                let [g, gx, gy] = &fits[c];
                let (there, px, py) = whole[c].at(x, y);
                let rhs = [f64::from(g[i]) + f64::from(FAR) * there, f64::from(gx[i]) + lean * px, f64::from(gy[i]) + lean * py];
                // The plane's height at this cell, by Cramer's rule.
                let mut top = m;
                for (row, v) in top.iter_mut().zip(rhs) {
                    row[0] = v;
                }
                (det3(&top) / det3(&m)) as f32
            })
        })
        .collect()
}

/// What the change is like far from the cells it is told on.
#[derive(Clone, Copy)]
enum Lean {
    /// The light: it changes across the whole picture, often more toward
    /// one side or more at the edges, so the surface through all the
    /// cells.
    Picture,
    /// The middle change, level: for a guess's colours, which are wrong
    /// here and there, not across the picture.
    Flat,
}

/// How much leaning the plane away from the whole picture's costs, against
/// the cells it is fitted through: as much as a cell's spread of one cell
/// each way.
const LEAN: f64 = 1.0;

/// The change over the whole picture, through the `change` on the `known`
/// cells, per channel: a plane that may also curve across and down, as the
/// camera brightens the edges more than the middle as it settles. Its
/// height at a cell is [`Surface::at`]. Level at `middle` when the cells do
/// not tell more, such as when there are only a few.
#[derive(Clone, Copy, Debug)]
struct Surface {
    /// Height at the middle of the grid, rise per cell across and down, and
    /// curve across and down, about the middle of the grid.
    terms: [f64; 5],
    middle: (f64, f64),
}

impl Surface {
    fn level(value: f32) -> Self {
        Surface { terms: [f64::from(value), 0.0, 0.0, 0.0, 0.0], middle: (0.0, 0.0) }
    }

    fn basis(&self, x: f64, y: f64) -> [f64; 5] {
        let (dx, dy) = (x - self.middle.0, y - self.middle.1);
        [1.0, dx, dy, dx * dx, dy * dy]
    }

    /// Height at cell (x, y), and how much it rises a cell across and down
    /// there.
    fn at(&self, x: f64, y: f64) -> (f64, f64, f64) {
        let [h, sx, sy, cx, cy] = self.terms;
        let (dx, dy) = (x - self.middle.0, y - self.middle.1);
        (h + sx * dx + sy * dy + cx * dx * dx + cy * dy * dy, sx + 2.0 * cx * dx, sy + 2.0 * cy * dy)
    }
}

/// How much bending the whole picture's surface costs, against the cells it
/// is fitted through, per cell.
const BEND: f64 = 1e-3;

fn whole_surface(known: &[f32], change: &[Vec<f32>; 3], width: usize, height: usize, middle: [f32; 3]) -> [Surface; 3] {
    let cells: Vec<usize> = (0..width * height).filter(|&i| known[i] > 0.0).collect();
    if cells.len() < 12 {
        return middle.map(Surface::level);
    }
    let shape = Surface { terms: [0.0; 5], middle: ((width as f64 - 1.0) / 2.0, (height as f64 - 1.0) / 2.0) };
    // In units of the grid's height, so the terms are alike in size.
    let scale = height as f64;
    let mut m = [[0.0f64; 5]; 5];
    let mut rhs = [[0.0f64; 5]; 3];
    for &i in &cells {
        let b = shape.basis((i % width) as f64, (i / width) as f64);
        let b = [b[0], b[1] / scale, b[2] / scale, b[3] / (scale * scale), b[4] / (scale * scale)];
        for r in 0..5 {
            for c in 0..5 {
                m[r][c] += b[r] * b[c];
            }
            for k in 0..3 {
                rhs[k][r] += b[r] * f64::from(change[k][i]);
            }
        }
    }
    let n = cells.len() as f64;
    for (r, row) in m.iter_mut().enumerate().skip(1) {
        row[r] += BEND * n;
    }
    std::array::from_fn(|k| match solve5(m, rhs[k]) {
        Some(t) => Surface { terms: [t[0], t[1] / scale, t[2] / scale, t[3] / (scale * scale), t[4] / (scale * scale)], middle: shape.middle },
        None => Surface::level(middle[k]),
    })
}

/// Solves `m` x = `rhs` by elimination, or None if `m` is singular.
fn solve5(mut m: [[f64; 5]; 5], mut rhs: [f64; 5]) -> Option<[f64; 5]> {
    for col in 0..5 {
        let pivot = (col..5).max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))?;
        if m[pivot][col].abs() < 1e-12 {
            return None;
        }
        m.swap(col, pivot);
        rhs.swap(col, pivot);
        for row in col + 1..5 {
            let f = m[row][col] / m[col][col];
            for c in col..5 {
                m[row][c] -= f * m[col][c];
            }
            rhs[row] -= f * rhs[col];
        }
    }
    let mut x = [0.0; 5];
    for row in (0..5).rev() {
        let rest: f64 = (row + 1..5).map(|c| m[row][c] * x[c]).sum();
        x[row] = (rhs[row] - rest) / m[row][row];
    }
    Some(x)
}

fn det3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Adds up `values` on a `width` x `height` grid around each cell, with
/// `across` and `down` weights for each distance from -reach to reach.
fn blur(values: &[f32], width: usize, height: usize, across: &[f32], down: &[f32]) -> Vec<f32> {
    let reach = (across.len() / 2) as isize;
    let pass = |values: &[f32], weights: &[f32], along_rows: bool| -> Vec<f32> {
        let mut out = vec![0.0f32; width * height];
        for y in 0..height {
            for x in 0..width {
                let mut total = 0.0;
                for d in -reach..=reach {
                    let (nx, ny) = if along_rows { (x as isize + d, y as isize) } else { (x as isize, y as isize + d) };
                    if nx < 0 || ny < 0 || nx >= width as isize || ny >= height as isize {
                        continue;
                    }
                    total += weights[(d + reach) as usize] * values[ny as usize * width + nx as usize];
                }
                out[y * width + x] = total;
            }
        }
        out
    };
    pass(&pass(values, across, true), down, false)
}

/// How far a band cell's change can be from the middle one, as a log, and
/// still count.
pub(crate) const ODD_PATCH: f32 = 0.25;

/// How far the light's change is spread from the cells it is known on, in
/// cells: a quarter of a wide hole.
const SPREAD: usize = 4;

/// The weight the middle change has against those spread from the band.
const FAR: f32 = 0.05;

/// How much brighter the background is than when a guess was made, per
/// channel, for each cell of the grid it was told on.
#[derive(Clone, Debug, PartialEq)]
pub struct Light {
    pub width: usize,
    pub height: usize,
    pub cells: Vec<[f32; 3]>,
    /// The middle change around the guess.
    pub middle: [f32; 3],
    /// The share of the cells told on whose change was too far from the
    /// middle to be the light, and was left out: the person learned where
    /// the mask missed them, or, when many, the camera moved.
    pub odd: f32,
}

impl Light {
    /// The change at cell (x, y).
    #[cfg(test)]
    pub fn at(&self, x: usize, y: usize) -> [f32; 3] {
        self.cells[y * self.width + x]
    }
}

/// Which `width` x `height` cells the person in `mask` is on or near now:
/// the plate is not learning those.
pub fn covered(mask: &PersonMask, width: usize, height: usize) -> Vec<bool> {
    let mut on = vec![false; width * height];
    for (i, &v) in mask.data.iter().enumerate() {
        if v > 0.1 {
            let (x, y) = (i % mask.width, i / mask.width);
            on[(y * height / mask.height).min(height - 1) * width + (x * width / mask.width).min(width - 1)] = true;
        }
    }
    // The plate stops learning 0.045 of the height from the mask; a cell
    // more for a mask a frame old.
    let reach = (0.045 * height as f32).ceil() as usize + 1;
    cell_distance(&on, width, height).into_iter().map(|d| d <= reach).collect()
}

/// For each cell, how many cells away the nearest marked one is, counting
/// diagonal steps as one; usize::MAX with none marked.
fn cell_distance(marked: &[bool], width: usize, height: usize) -> Vec<usize> {
    let mut distance: Vec<usize> = marked.iter().map(|&m| if m { 0 } else { usize::MAX }).collect();
    let mut queue: std::collections::VecDeque<usize> = (0..marked.len()).filter(|&i| marked[i]).collect();
    while let Some(i) = queue.pop_front() {
        let (x, y) = (i % width, i / width);
        for ny in y.saturating_sub(1)..(y + 2).min(height) {
            for nx in x.saturating_sub(1)..(x + 2).min(width) {
                let n = ny * width + nx;
                if distance[n] == usize::MAX {
                    distance[n] = distance[i] + 1;
                    queue.push_back(n);
                }
            }
        }
    }
    distance
}

/// The guessed background, sRGB RGBA bytes.
pub struct Fill {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    /// Share of the picture that was guessed.
    pub guessed: f32,
    pub ms: f32,
    /// The background around it when it was made.
    pub pin: Pin,
    /// How much the model's colours were changed to agree with the plate
    /// around the hole, per channel: the middle change.
    pub matched: [f32; 3],
    /// The plate it was guessed from, sRGB, three bytes a pixel, magenta
    /// where nothing was seen: to look at with it.
    pub plate: Vec<u8>,
    /// Whether it is a photo of the whole background rather than a guess.
    pub photo: bool,
}

/// Plate coverage from which a pixel counts as seen. The compositor trusts a
/// pixel fully at a third, so a sixth is half sure.
const SEEN: f32 = 1.0 / 6.0;

/// Least share of the plate to guess: below it the guess is not worth it.
const LEAST: f32 = 0.002;

/// The plate as sRGB bytes, three per pixel, with which pixels were seen and
/// the share that was not.
pub fn unpack(plate: &PlateCopy) -> (Vec<u8>, Vec<u8>, f32) {
    let (w, h) = (plate.width as usize, plate.height as usize);
    let mut rgb = vec![0u8; w * h * 3];
    let mut known = vec![0u8; w * h];
    let mut unseen = 0usize;
    for y in 0..h {
        let row = plate.data[y * plate.stride..][..w * 8].as_chunks::<8>().0;
        for (x, px) in row.iter().enumerate() {
            let [r, g, b, a] = [0, 2, 4, 6].map(|i| f16_to_f32(u16::from_le_bytes([px[i], px[i + 1]])));
            let i = y * w + x;
            if a >= SEEN {
                known[i] = 1;
                for (c, v) in [r, g, b].into_iter().enumerate() {
                    rgb[i * 3 + c] = srgb_byte(v / a);
                }
            } else {
                unseen += 1;
            }
        }
    }
    (rgb, known, unseen as f32 / (w * h) as f32)
}

/// How much the plate must have learned of a pixel for the background photo
/// to show it fully; less, and the plate shows through as much.
const PHOTO_SURE: f32 = 0.9;

/// A photo of the background, from a plate that has learned it with no one
/// in view: the plate is a running average, so the camera's grain is gone
/// from it. Shown first where the person is, as a guess is, and brightened
/// to follow the light, compared with the whole picture then.
pub fn photo(plate: &PlateCopy) -> Fill {
    let (w, h) = (plate.width as usize, plate.height as usize);
    let mut rgba = vec![0u8; w * h * 4];
    let mut unseen = 0usize;
    for y in 0..h {
        let row = plate.data[y * plate.stride..][..w * 8].as_chunks::<8>().0;
        for (x, px) in row.iter().enumerate() {
            let [r, g, b, a] = [0, 2, 4, 6].map(|i| f16_to_f32(u16::from_le_bytes([px[i], px[i + 1]])));
            unseen += usize::from(a < SEEN);
            if a > 1e-3 {
                rgba[(y * w + x) * 4..][..4].copy_from_slice(&[srgb_byte(r / a), srgb_byte(g / a), srgb_byte(b / a), (a / PHOTO_SURE * 255.0).round().min(255.0) as u8]);
            }
        }
    }
    Fill {
        width: plate.width,
        height: plate.height,
        rgba,
        guessed: unseen as f32 / (w * h) as f32,
        ms: 0.0,
        pin: Pin::whole(&plate.grid),
        matched: [1.0; 3],
        plate: Vec::new(),
        photo: true,
    }
}

/// How far past the unseen part the guess replaces the plate, in pixels of a
/// picture 1280 wide. Where the person mask falls short, the plate learns the
/// person's own edge, hair or sleeve, as background; the model would carry it
/// on into the hole.
const GROW: f32 = 16.0;

/// Past that, the guess fades into the plate over this many pixels.
const FEATHER: f32 = 8.0;

/// Guesses what the plate has not seen. None when nearly everything has been
/// seen, or nothing has. The guess's alpha is how much it replaces the plate.
pub fn fill(inpainter: &mut Inpainter, plate: &PlateCopy) -> Result<Option<Fill>, kawarimi_vision::Error> {
    let started = Instant::now();
    let (rgb, known, guessed) = unpack(plate);
    if !(LEAST..=0.9).contains(&guessed) {
        println!("background guess: none made, {:.2}% of the picture unseen", guessed * 100.0);
        return Ok(None);
    }
    let (w, h) = (plate.width as usize, plate.height as usize);
    let scale = w as f32 / 1280.0;
    let (grow, feather) = (GROW * scale, FEATHER * scale);
    let distance = distance_to_unseen(&known, w, h);
    let hole: Vec<u8> = distance.iter().map(|&d| u8::from(d <= grow + feather)).collect();
    let mut filled = inpainter.fill(&rgb, &hole, w, h)?;
    let matched = match_border(&mut filled, &rgb, &distance, (MATCH_FROM * scale, grow + feather), (w, h), (plate.grid.width, plate.grid.height));
    let mut rgba = vec![0u8; w * h * 4];
    for ((out, px), &d) in rgba.as_chunks_mut::<4>().0.iter_mut().zip(filled.as_chunks::<3>().0).zip(&distance) {
        out[..3].copy_from_slice(px);
        out[3] = (255.0 * ((grow + feather - d) / feather).clamp(0.0, 1.0)).round() as u8;
    }
    let pin = Pin::new(&plate.grid, rgba.as_chunks::<4>().0.iter().map(|px| px[3]), w, h);
    let mut seen = rgb;
    for (px, _) in seen.as_chunks_mut::<3>().0.iter_mut().zip(&known).filter(|&(_, &k)| k == 0) {
        *px = [255, 0, 255];
    }
    Ok(Some(Fill { width: plate.width, height: plate.height, rgba, guessed, ms: started.elapsed().as_secs_f32() * 1000.0, pin, matched, plate: seen, photo: false }))
}

/// How far past the unseen part the plate starts to tell how bright the
/// guess should be, in pixels of a picture 1280 wide: as far as the guess
/// fully covers the plate (GROW). Nearer, the plate may have learned the
/// person's own edge; offline, starting at 8 made one stretch of the edge
/// 0.5 levels worse that 16 left alone.
const MATCH_FROM: f32 = 16.0;

/// Fewest pixels to tell a cell's change by.
const LEAST_PIXELS: usize = 12;

/// How far a pixel's change can be from its cell's middle one, as a log,
/// and still count.
const ODD_PIXEL: f32 = 0.1;

/// How far each cell's change is spread, in cells: the model's colours
/// drift along the edge faster than the light does.
const EDGE_SPREAD: usize = 2;

/// The most the guess is changed, as a log: more is not the model's colours
/// but the plate gone wrong.
const MOST_MATCH: f32 = 0.15;

/// Changes the model's guess `filled` smoothly to agree with the plate `rgb`
/// where it repainted what was seen, between `from` and `to` pixels from the
/// unseen part: the model's colours come out a little darker or lighter than
/// the picture around them, which shows as an edge. The changes are told and
/// spread on a `cells` grid. Returns the middle change.
fn match_border(filled: &mut [u8], rgb: &[u8], distance: &[f32], (from, to): (f32, f32), (w, h): (usize, usize), (gw, gh): (usize, usize)) -> [f32; 3] {
    if gw == 0 || gh == 0 {
        return [1.0; 3];
    }
    let lut: [f32; 256] = std::array::from_fn(|v| linear(v as u8));
    let mut pairs: Vec<Vec<([f32; 3], [f32; 3])>> = vec![Vec::new(); gw * gh];
    for (i, &d) in distance.iter().enumerate() {
        if !(from..=to).contains(&d) {
            continue;
        }
        let plate: [f32; 3] = std::array::from_fn(|k| lut[usize::from(rgb[i * 3 + k])]);
        let guess: [f32; 3] = std::array::from_fn(|k| lut[usize::from(filled[i * 3 + k])]);
        if plate.iter().chain(&guess).any(|&v| v < 1e-3) {
            continue;
        }
        let (x, y) = (i % w, i / w);
        pairs[(y * gh / h).min(gh - 1) * gw + (x * gw / w).min(gw - 1)].push((plate, guess));
    }
    let mut changes = Vec::new();
    for (i, cell) in pairs.iter().enumerate().filter(|(_, c)| c.len() >= LEAST_PIXELS) {
        // The middle pixel's change, then the cell's over the pixels near it.
        let middle: [f32; 3] = std::array::from_fn(|k| {
            let mut r: Vec<f32> = cell.iter().map(|(p, g)| p[k] / g[k]).collect();
            let mid = r.len() / 2;
            *r.select_nth_unstable_by(mid, f32::total_cmp).1
        });
        let near: Vec<_> = cell.iter().filter(|(p, g)| (0..3).all(|k| (p[k] / g[k] / middle[k]).ln().abs() < ODD_PIXEL)).collect();
        if near.len() < LEAST_PIXELS {
            continue;
        }
        changes.push((i, std::array::from_fn(|k| near.iter().map(|(p, _)| p[k]).sum::<f32>() / near.iter().map(|(_, g)| g[k]).sum::<f32>())));
    }
    let Some((middle, cells, _)) = spread(&changes, gw, gh, EDGE_SPREAD, Lean::Flat) else {
        return [1.0; 3];
    };
    let most = MOST_MATCH.exp();
    let clamp = |v: f32| v.clamp(1.0 / most, most);
    let cells: Vec<[f32; 3]> = cells.iter().map(|c| c.map(clamp)).collect();
    // Each pixel the guess painted, by the cells around it.
    let at = |v: usize, len: usize, cells: usize| {
        let f = ((v as f32 + 0.5) * cells as f32 / len as f32 - 0.5).clamp(0.0, (cells - 1) as f32);
        let near = f.floor() as usize;
        (near, (near + 1).min(cells - 1), f - near as f32)
    };
    for y in 0..h {
        let (y0, y1, ty) = at(y, h, gh);
        for x in 0..w {
            let i = y * w + x;
            if distance[i] > to {
                continue;
            }
            let (x0, x1, tx) = at(x, w, gw);
            let [a, b, c, d] = [cells[y0 * gw + x0], cells[y0 * gw + x1], cells[y1 * gw + x0], cells[y1 * gw + x1]];
            for k in 0..3 {
                let change = (a[k] * (1.0 - tx) + b[k] * tx) * (1.0 - ty) + (c[k] * (1.0 - tx) + d[k] * tx) * ty;
                filled[i * 3 + k] = srgb_byte(lut[usize::from(filled[i * 3 + k])] * change);
            }
        }
    }
    middle.map(clamp)
}

/// How far each pixel is from the nearest unseen one, in pixels, roughly:
/// 0 on unseen pixels, and infinite if every pixel was seen.
fn distance_to_unseen(known: &[u8], w: usize, h: usize) -> Vec<f32> {
    const DIAGONAL: f32 = std::f32::consts::SQRT_2;
    let mut d: Vec<f32> = known.iter().map(|&k| if k == 0 { 0.0 } else { f32::INFINITY }).collect();
    // Down and right, then up and left, each pixel taking the best of the
    // neighbours already visited.
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let mut v = d[i];
            if x > 0 {
                v = v.min(d[i - 1] + 1.0);
            }
            if y > 0 {
                v = v.min(d[i - w] + 1.0);
                if x > 0 {
                    v = v.min(d[i - w - 1] + DIAGONAL);
                }
                if x + 1 < w {
                    v = v.min(d[i - w + 1] + DIAGONAL);
                }
            }
            d[i] = v;
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let i = y * w + x;
            let mut v = d[i];
            if x + 1 < w {
                v = v.min(d[i + 1] + 1.0);
            }
            if y + 1 < h {
                v = v.min(d[i + w] + 1.0);
                if x + 1 < w {
                    v = v.min(d[i + w + 1] + DIAGONAL);
                }
                if x > 0 {
                    v = v.min(d[i + w - 1] + DIAGONAL);
                }
            }
            d[i] = v;
        }
    }
    d
}

/// Runs [`fill`] on its own low-priority thread, one plate at a time.
pub struct Filler {
    tx: mpsc::SyncSender<PlateCopy>,
    rx: mpsc::Receiver<Result<Option<Fill>, String>>,
    busy: bool,
}

impl Filler {
    /// Starts the thread. The model loads on the first plate, so it does not
    /// slow the start.
    pub fn start(models: PathBuf) -> Self {
        let (tx, plates) = mpsc::sync_channel::<PlateCopy>(1);
        let (done, rx) = mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("kawarimi-fill".into())
            .spawn(move || {
                set_background_priority();
                let mut inpainter = None;
                for plate in plates {
                    if inpainter.is_none() {
                        match Inpainter::new(&ModelPaths::in_dir(&models), 2) {
                            Ok(i) => inpainter = Some(i),
                            Err(e) => {
                                let _ = done.send(Err(format!("could not load the inpainting model: {e}")));
                                return;
                            }
                        }
                    }
                    let result = inpainter.as_mut().map(|i| fill(i, &plate).map_err(|e| e.to_string()));
                    if done.send(result.unwrap_or(Ok(None))).is_err() {
                        return;
                    }
                }
            })
            .expect("spawn thread");
        Self { tx, rx, busy: false }
    }

    /// Whether a plate is being filled.
    pub fn busy(&self) -> bool {
        self.busy
    }

    pub fn send(&mut self, plate: PlateCopy) {
        self.busy = self.tx.try_send(plate).is_ok();
    }

    /// The finished guess, if one is ready.
    pub fn take(&mut self) -> Option<Result<Option<Fill>, String>> {
        let result = self.rx.try_recv().ok()?;
        self.busy = false;
        Some(result)
    }
}

/// Lets frames, vision and the window go first.
fn set_background_priority() {
    #[cfg(target_os = "macos")]
    {
        const QOS_CLASS_UTILITY: u32 = 0x11;
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        // SAFETY: only changes this thread's scheduling class.
        unsafe { pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0) };
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1f);
    let frac = f32::from(bits & 0x3ff);
    match exp {
        0 => sign * frac * 2f32.powi(-24),
        31 => if frac == 0.0 { sign * f32::INFINITY } else { f32::NAN },
        _ => sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    }
}

/// An sRGB byte to linear light.
pub(crate) fn linear(byte: u8) -> f32 {
    let s = f32::from(byte) / 255.0;
    if s <= 0.040_45 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
}

/// Linear light to an sRGB byte.
pub fn srgb_byte(linear: f32) -> u8 {
    let v = linear.clamp(0.0, 1.0);
    let s = if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0 + 0.5) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `w` x `h` grid of one colour.
    fn plain(w: usize, h: usize, c: [f32; 4]) -> Grid {
        Grid { width: w, height: h, cells: vec![c; w * h] }
    }

    #[test]
    fn grid_decodes_rows() {
        // Two cells a row, rows 24 bytes apart.
        let mut bytes = vec![0u8; 48];
        for (i, half) in [0x3c00u16, 0x3800, 0, 0x3c00, 0x3800, 0x3800, 0x3800, 0x3c00].into_iter().enumerate() {
            bytes[24 + i * 2..][..2].copy_from_slice(&half.to_le_bytes());
        }
        let g = Grid::decode(&bytes, 24, 2, 2);
        assert_eq!(g.cells, vec![[0.0; 4], [0.0; 4], [1.0, 0.5, 0.0, 1.0], [0.5, 0.5, 0.5, 1.0]]);
    }

    /// A 40x24 grid over a 400x240 picture, guessed in the cells x 18..22,
    /// y 8..16, as a person in the middle.
    fn middle_guess(then: &Grid) -> Pin {
        let alpha = (0..400 * 240).map(|i| u8::from((180..220).contains(&(i % 400)) && (80..160).contains(&(i / 400))) * 255);
        Pin::new(then, alpha, 400, 240)
    }

    fn close(a: [f32; 3], b: f32) -> bool {
        a.iter().all(|v| (v - b).abs() < 1e-4)
    }

    /// Whether the light is `b` on every guessed cell.
    fn even(light: &Light, b: f32) -> bool {
        (8..16).all(|y| (18..22).all(|x| close(light.at(x, y), b)))
    }

    #[test]
    fn gain_follows_the_light_around_the_guess() {
        let then = plain(40, 24, [0.4, 0.3, 0.2, 0.8]);
        let pin = middle_guess(&then);
        let light = pin.light();
        assert!(light.iter().zip([0.5, 0.375, 0.25]).all(|(a, b)| (a - b).abs() < 1e-6), "{light:?}");
        let none = vec![false; 40 * 24];
        assert!(even(&pin.gain(&then, &none).unwrap(), 1.0));

        // The edges come up more than the middle: what counts is the wall
        // around the guess.
        let mut uneven = then.clone();
        for (i, c) in uneven.cells.iter_mut().enumerate() {
            let (x, y) = (i % 40, i / 40);
            let k = if (10..30).contains(&x) && (1..23).contains(&y) { 1.05 } else { 1.4 };
            *c = [c[0] * k, c[1] * k, c[2] * k, c[3]];
        }
        let light = pin.gain(&uneven, &none).unwrap();
        assert!(close(light.middle, 1.05), "{:?}", light.middle);
        assert!(even(&light, 1.05), "{:?}", light.at(20, 12));
    }

    #[test]
    fn gain_differs_across_the_guess_as_the_light_does() {
        let then = plain(40, 24, [0.4, 0.3, 0.2, 0.8]);
        let pin = middle_guess(&then);
        // Brighter by 3% on the left, 9% on the right.
        let mut now = then.clone();
        for (i, c) in now.cells.iter_mut().enumerate() {
            let k = if i % 40 < 20 { 1.03 } else { 1.09 };
            *c = [c[0] * k, c[1] * k, c[2] * k, c[3]];
        }
        let light = pin.gain(&now, &vec![false; 40 * 24]).unwrap();
        // Nothing tells where in the guess the change is; across it, from
        // one side's to the other's, is as good as any.
        let (left, right) = (light.at(18, 12)[0], light.at(21, 12)[0]);
        assert!((1.03..1.06).contains(&left), "{left}");
        assert!((1.06..1.09).contains(&right), "{right}");
        // Darker on the left on every row, and the left's far from the change.
        assert!((8..16).all(|y| light.at(18, y)[0] < light.at(21, y)[0] - 0.01));
        assert!((light.at(12, 12)[0] - 1.03).abs() < 0.01, "{:?}", light.at(12, 12));
    }

    #[test]
    fn gain_follows_light_changing_across_a_hole() {
        // A photo of the whole wall, and the light now brighter to the left
        // and darker to the right, 0.3% a cell; the person covers x 14..26.
        let then = plain(40, 24, [0.4, 0.3, 0.2, 0.8]);
        let pin = Pin::whole(&then);
        let ramp = |x: usize| 1.0 + 0.003 * (20.0 - x as f32);
        let mut now = then.clone();
        for (i, c) in now.cells.iter_mut().enumerate() {
            let k = ramp(i % 40);
            *c = [c[0] * k, c[1] * k, c[2] * k, c[3]];
        }
        let covered: Vec<bool> = (0..40 * 24).map(|i| (14..26).contains(&(i % 40)) && i / 40 >= 6).collect();
        let light = pin.gain(&now, &covered).unwrap();
        for x in 14..26 {
            let got = light.at(x, 15)[0];
            assert!((got - ramp(x)).abs() < 0.002, "at {x}: {got}, not {}", ramp(x));
        }
    }

    #[test]
    fn gain_follows_light_changing_deep_in_a_wide_hole() {
        // As above, but the person is most of the picture wide and reaches
        // the bottom: the middle of the bottom is far from any cell seen.
        let then = plain(40, 24, [0.4, 0.3, 0.2, 0.8]);
        let pin = Pin::whole(&then);
        let ramp = |x: usize, y: usize| 1.0 + 0.003 * (20.0 - x as f32) + 0.001 * y as f32;
        let mut now = then.clone();
        for (i, c) in now.cells.iter_mut().enumerate() {
            let k = ramp(i % 40, i / 40);
            *c = [c[0] * k, c[1] * k, c[2] * k, c[3]];
        }
        let covered: Vec<bool> = (0..40 * 24).map(|i| (6..34).contains(&(i % 40)) && i / 40 >= 4).collect();
        let light = pin.gain(&now, &covered).unwrap();
        for x in (6..34).step_by(3) {
            let got = light.at(x, 23)[0];
            assert!((got - ramp(x, 23)).abs() < 0.002, "at {x}: {got}, not {}", ramp(x, 23));
        }
    }

    #[test]
    fn gain_follows_a_settling_camera_deep_in_a_wide_hole() {
        // The photo was taken while the camera was settling, the corners
        // darker: now they have come up 22% and the middle hardly at all.
        let then = plain(40, 24, [0.4, 0.3, 0.2, 0.8]);
        let pin = Pin::whole(&then);
        let bowl = |x: usize, y: usize| 1.0 + 0.0004 * ((x as f32 - 19.5).powi(2) + (y as f32 - 11.5).powi(2));
        let mut now = then.clone();
        for (i, c) in now.cells.iter_mut().enumerate() {
            let k = bowl(i % 40, i / 40);
            *c = [c[0] * k, c[1] * k, c[2] * k, c[3]];
        }
        let covered: Vec<bool> = (0..40 * 24).map(|i| (6..34).contains(&(i % 40)) && i / 40 >= 4).collect();
        let light = pin.gain(&now, &covered).unwrap();
        for (x, y) in [(20, 12), (12, 16), (28, 20), (20, 23)] {
            let got = light.at(x, y)[0];
            assert!((got - bowl(x, y)).abs() < 0.01, "at ({x}, {y}): {got}, not {}", bowl(x, y));
        }
    }

    #[test]
    fn gain_ignores_the_guess_and_a_few_bad_patches() {
        let then = plain(40, 24, [0.4, 0.3, 0.2, 0.8]);
        let pin = middle_guess(&then);
        let none = vec![false; 40 * 24];
        let mut now = then.clone();
        // The guessed part is learned with new colours, and the person is
        // learned into a few cells of the band where the mask missed them.
        for y in 7..17 {
            for x in 17..23 {
                now.cells[y * 40 + x] = [0.9, 0.1, 0.1, 1.0];
            }
        }
        for x in 12..16 {
            now.cells[12 * 40 + x] = [0.05, 0.05, 0.05, 1.0];
        }
        let light = pin.gain(&now, &none).unwrap();
        assert!(close(light.middle, 1.0) && even(&light, 1.0), "{:?}", light.at(18, 12));
    }

    #[test]
    fn gain_skips_where_the_person_is_now() {
        let then = plain(40, 24, [0.4, 0.3, 0.2, 0.8]);
        let pin = middle_guess(&then);
        // The person has learned into the whole band left of the guess, and
        // the mask covers them there.
        let mut now = then.clone();
        let mut covered = vec![false; 40 * 24];
        for (i, c) in now.cells.iter_mut().enumerate() {
            if i % 40 < 18 {
                *c = [0.05, 0.05, 0.05, 1.0];
                covered[i] = true;
            }
        }
        let light = pin.gain(&now, &covered).unwrap();
        assert!(close(light.middle, 1.0) && even(&light, 1.0), "{:?}", light.at(18, 12));
        // With nothing left to tell by, there is no answer.
        assert_eq!(pin.gain(&now, &vec![true; 40 * 24]), None);
    }

    #[test]
    fn covered_reaches_past_the_mask() {
        // A 64x36 mask, the person a block in the middle, on a 32x18 grid.
        let data = (0..64 * 36).map(|i| if (28..36).contains(&(i % 64)) && (10..36).contains(&(i / 64)) { 1.0 } else { 0.0 }).collect();
        let mask = PersonMask { width: 64, height: 36, data };
        let covered = covered(&mask, 32, 18);
        // On the person, and two cells past them (0.045 of 18, and one more).
        assert!(covered[9 * 32 + 15]);
        assert!(covered[9 * 32 + 12]);
        assert!(!covered[9 * 32 + 11]);
        assert!(!covered[0]);
    }

    #[test]
    fn no_pin_no_gain() {
        assert_eq!(Pin::none().gain(&plain(4, 4, [0.1; 4]), &[]), None);
        assert!(Pin::none().is_empty());
    }

    #[test]
    fn half_floats_and_srgb() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(srgb_byte(0.0), 0);
        assert_eq!(srgb_byte(1.0), 255);
        assert_eq!(srgb_byte(0.215_861), 128);
        assert_eq!(srgb_byte(0.05), 63);
    }

    /// A 320 x 180 plate of sRGB `wall`, unseen in a disc of radius 40 in the
    /// middle, and a guess painted over it out to 24 pixels past it: `left`
    /// and `right` of the middle. With the distances to the unseen part.
    fn border_scene(wall: u8, left: u8, right: u8) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
        let (w, h) = (320usize, 180usize);
        let known: Vec<u8> = (0..w * h).map(|i| u8::from((i % w).abs_diff(160).pow(2) + (i / w).abs_diff(90).pow(2) > 40 * 40)).collect();
        let distance = distance_to_unseen(&known, w, h);
        let rgb = vec![wall; w * h * 3];
        let filled = (0..w * h).flat_map(|i| [if distance[i] > 24.0 { wall } else if i % w < 160 { left } else { right }; 3]).collect();
        (rgb, filled, distance)
    }

    /// Matches a [`border_scene`] on a 20 x 12 grid, 8 to 24 pixels out.
    fn matched(rgb: &[u8], filled: &mut [u8], distance: &[f32]) -> [f32; 3] {
        match_border(filled, rgb, distance, (8.0, 24.0), (320, 180), (20, 12))
    }

    fn at(rgb: &[u8], x: usize, y: usize) -> u8 {
        rgb[(y * 320 + x) * 3]
    }

    #[test]
    fn border_match_brings_the_guess_to_the_plate() {
        let (rgb, mut filled, distance) = border_scene(200, 190, 198);
        let change = matched(&rgb, &mut filled, &distance);
        assert!(change.iter().all(|&c| c > 1.0 && c <= linear(200) / linear(190) + 1e-4), "{change:?}");
        // On each side the edge meets the plate, each by its own change.
        for (x, side) in [(104, "left"), (216, "right"), (110, "left"), (210, "right")] {
            let v = at(&filled, x, 90);
            assert!(v.abs_diff(200) <= 2, "{side} edge at {x}: {v}");
        }
        // Inside, the guess still darker on the left than on the right.
        assert!(at(&filled, 140, 90) < at(&filled, 180, 90));
        // What the model did not paint is left alone.
        assert_eq!(at(&filled, 10, 10), 200);
    }

    #[test]
    fn border_match_trusts_the_plate_only_past_the_person() {
        let (mut rgb, mut filled, distance) = border_scene(200, 200, 200);
        // Hair learned next to the unseen part, darker still on one side.
        for (i, &d) in distance.iter().enumerate() {
            if d > 0.0 && d < 8.0 {
                rgb[i * 3..][..3].fill(if i % 320 < 160 { 60 } else { 120 });
            }
        }
        let change = matched(&rgb, &mut filled, &distance);
        assert!(change.iter().all(|&c| (c - 1.0).abs() < 1e-3), "{change:?}");
        assert_eq!(at(&filled, 110, 90), 200);
    }

    #[test]
    fn border_match_goes_only_so_far() {
        let (rgb, mut filled, distance) = border_scene(240, 120, 120);
        let change = matched(&rgb, &mut filled, &distance);
        assert!(change.iter().all(|&c| (c - MOST_MATCH.exp()).abs() < 1e-4), "{change:?}");
        assert!(at(&filled, 110, 90) < 140);
    }

    #[test]
    fn border_match_needs_a_border() {
        let (rgb, mut filled, mut distance) = border_scene(200, 190, 190);
        // Nothing painted was ever seen.
        distance.iter_mut().filter(|d| **d > 0.0).for_each(|d| *d = f32::INFINITY);
        let before = filled.clone();
        assert_eq!(matched(&rgb, &mut filled, &distance), [1.0; 3]);
        assert_eq!(filled, before);
    }

    #[test]
    fn srgb_bytes_round_trip() {
        assert!((0..=255u8).all(|v| srgb_byte(linear(v)) == v));
    }

    #[test]
    fn distances_to_the_unseen_part() {
        let (w, h) = (21, 21);
        let mut known = vec![1u8; w * h];
        known[10 * w + 10] = 0;
        let d = distance_to_unseen(&known, w, h);
        assert_eq!(d[10 * w + 10], 0.0);
        assert_eq!(d[10 * w + 15], 5.0);
        assert_eq!(d[3 * w + 10], 7.0);
        assert!((d[14 * w + 14] - 4.0 * std::f32::consts::SQRT_2).abs() < 1e-4);
        // Chamfer distances stay within about 8% of the true ones.
        let off = d[12 * w + 18];
        assert!((off - (8f32.hypot(2.0))).abs() < 0.08 * 8f32.hypot(2.0), "{off}");
        assert!(distance_to_unseen(&[1; 4], 2, 2).iter().all(|v| v.is_infinite()));
    }
}
