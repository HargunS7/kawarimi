//! `--replay-light PHOTO FRAME DIR`: a dumped background photo and a dumped
//! camera frame of someone sitting in front of the same background, run
//! through the photo's light matching as the app does it, with no camera.
//!
//! Says where the light is matched badly, as maps, and scores how the
//! person's place would look: on the person themselves, by the step at the
//! edge of the place filled in; and on a made-up hole over the wall beside
//! them, where the frame itself says what should be there.

use std::error::Error;
use std::fmt::Write as _;
use std::path::Path;

use eframe::wgpu;
use kawarimi_camera::Frame;
use kawarimi_vision::model::ModelOptions;
use kawarimi_vision::{ImageView, ModelPaths, PersonMask, PersonSegmenter, PixelFormat};

use crate::compositor::{Compositor, Look};
use crate::effects::noise::Front;
use crate::effects::{Dissolve, Scene};
use crate::fill::{Grid, ODD_PATCH, Pin, covered, linear, srgb_byte};
use crate::offline::block_on;

/// Pixels a side of a cell of the plate's coarse level at 1280x720.
const CELL: usize = 20;

/// How far the place filled in reaches past the person, in picture heights,
/// as in composite.wgsl.
pub(crate) const GROW: f32 = 0.03;

/// The made-up hole over the wall: centre and half sizes, in pixels.
const HOLE: (f32, f32, f32, f32) = (190.0, 330.0, 110.0, 210.0);

/// Pixels the made-up hole's score reaches past it: the feather's reach.
const AROUND_HOLE: f32 = 100.0;

/// How much further the person is grown for the ring, in picture heights.
const RING: f32 = 0.07;




/// Pixels a side of the blocks scored.
const BLOCK: usize = 8;

struct Picture {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
}

impl Picture {
    fn linear(&self) -> Vec<[f32; 3]> {
        self.rgb.as_chunks::<3>().0.iter().map(|c| c.map(linear)).collect()
    }

    fn frame(&self) -> Frame {
        let bgra = self.rgb.as_chunks::<3>().0.iter().flat_map(|&[r, g, b]| [b, g, r, 255]).collect();
        Frame::new(self.width as u32, self.height as u32, bgra, 0.0, 0)
    }
}

/// Frames to draw for the plate and the seam to settle.
const SETTLE: usize = 60;

/// The app's own compositor, on the GPU.
pub(crate) struct Gpu {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
}

impl Gpu {
    pub(crate) fn new() -> Result<Self, Box<dyn Error>> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))?;
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))?;
        device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("GPU error: {e}")));
        Ok(Self { device, queue })
    }

    /// What the app shows with the person fully gone: the photo shown to an
    /// empty room until the plate has learned it and taken as the
    /// background photo, as the app takes it, then `frame` with `mask` until
    /// the light and the seam have settled. Linear.
    fn gone(&self, photo: &Picture, frame: &Picture, mask: &PersonMask, seam: bool) -> Result<Vec<[f32; 3]>, Box<dyn Error>> {
        let (width, height) = (frame.width as u32, frame.height as u32);
        let mut compositor = Compositor::new(&self.device, &self.queue, width, height);
        compositor.measure_seam = seam;
        let look = Look::default();
        let empty = PersonMask { width: 256, height: 144, data: vec![0.0; 256 * 144] };
        let shown = photo.frame();
        for _ in 0..SETTLE {
            compositor.render(&shown, Some(&empty), true, look, &Scene::default(), false);
        }
        compositor.copy_plate();
        compositor.render(&shown, Some(&empty), true, look, &Scene::default(), false);
        let started = std::time::Instant::now();
        let plate = loop {
            if let Some(plate) = compositor.take_plate() {
                break plate;
            }
            if !compositor.copying_plate() || started.elapsed().as_secs() > 5 {
                return Err("the plate copy failed".into());
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        };
        compositor.set_fill(&crate::fill::photo(&plate));
        let scene = Scene {
            dissolve: Some(Dissolve {
                front: Front { origin: [0.0, 0.0], reach: 1.0, spread: 1.0, scale: 1.0, seed: 0 },
                progress: 10.0,
                edge: 0.1,
                edge_color: [0.0; 3],
                glow_color: [0.0; 3],
            }),
            ..Scene::default()
        };
        let now = frame.frame();
        for i in 0..SETTLE {
            compositor.render(&now, Some(mask), true, look, &scene, i + 1 == SETTLE);
            // The light is told from a copy of the plate the GPU hands back
            // a frame or so later, as when the camera runs.
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }
        compositor
            .read_program(|bgra, stride| {
                (0..frame.height).flat_map(|y| bgra[y * stride..][..frame.width * 4].as_chunks::<4>().0.iter().map(|&[b, g, r, _]| [r, g, b].map(linear)).collect::<Vec<_>>()).collect()
            })
            .ok_or_else(|| "the picture did not come back".into())
    }
}

fn read_bmp(path: &Path) -> Result<Picture, Box<dyn Error>> {
    let b = std::fs::read(path)?;
    let word = |at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
    let (offset, w, h) = (word(10) as usize, word(18) as i32, word(22) as i32);
    let bytes = usize::from(u16::from_le_bytes([b[28], b[29]])) / 8;
    let (width, height) = (w as usize, h.unsigned_abs() as usize);
    let row = (width * bytes).div_ceil(4) * 4;
    let mut rgb = vec![0; width * height * 3];
    for y in 0..height {
        let from = if h > 0 { height - 1 - y } else { y };
        for x in 0..width {
            let i = offset + from * row + x * bytes;
            rgb[(y * width + x) * 3..][..3].copy_from_slice(&[b[i + 2], b[i + 1], b[i]]);
        }
    }
    Ok(Picture { width, height, rgb })
}

fn write_bmp(path: &Path, pixels: &[[f32; 3]], width: usize, height: usize) -> std::io::Result<()> {
    let bgra: Vec<u8> = pixels.iter().flat_map(|p| [srgb_byte(p[2]), srgb_byte(p[1]), srgb_byte(p[0]), 255]).collect();
    std::fs::write(path, crate::pipeline::bmp(&bgra, width * 4, width as u32, height as u32))
}

/// The plate's coarse level, as the grid copy has it.
fn grid(pixels: &[[f32; 3]], width: usize, height: usize) -> Grid {
    let (gw, gh) = (width / CELL, height / CELL);
    let cells = (0..gw * gh)
        .map(|i| {
            let (cx, cy) = (i % gw, i / gw);
            let mut sum = [0.0f32; 3];
            for y in cy * CELL..(cy + 1) * CELL {
                for x in cx * CELL..(cx + 1) * CELL {
                    let p = pixels[y * width + x];
                    for k in 0..3 {
                        sum[k] += p[k];
                    }
                }
            }
            let n = (CELL * CELL) as f32;
            [sum[0] / n, sum[1] / n, sum[2] / n, 1.0]
        })
        .collect();
    Grid { width: gw, height: gh, cells }
}

pub(crate) fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The person mask grown by `radius`, as composite.wgsl's grown_mask.
pub(crate) fn grown(mask: &PersonMask, u: f32, v: f32, radius: f32, aspect: f32) -> f32 {
    let (rx, ry) = (radius / aspect, radius);
    let mut m = mask.sample(u, v);
    for i in 0..8 {
        let a = i as f32 * std::f32::consts::FRAC_PI_4;
        let (ox, oy) = (a.cos() * rx, a.sin() * ry);
        m = m.max(mask.sample(u + ox, v + oy)).max(mask.sample(u + ox * 0.5, v + oy * 0.5));
    }
    m
}

/// How much of each pixel shows the background in place of the camera:
/// the grown mask's edge, and with `feather`, fading out over that many
/// picture heights past it.
pub(crate) fn region(mask: &PersonMask, width: usize, height: usize, grow: f32, feather: f32) -> Vec<f32> {
    let aspect = width as f32 / height as f32;
    let steps = if feather > 0.0 { 5 } else { 1 };
    (0..width * height)
        .map(|i| {
            let (u, v) = (((i % width) as f32 + 0.5) / width as f32, ((i / width) as f32 + 0.5) / height as f32);
            let mut sum = 0.0;
            for s in 0..steps {
                let r = grow + feather * s as f32 / steps as f32;
                sum += smoothstep(0.08, 0.4, grown(mask, u, v, r, aspect));
            }
            sum / steps as f32
        })
        .collect()
}

/// The light's change at pixel (x, y), as the GPU's linear sampler reads
/// it from the grid's cells.
fn light_at(cells: &[[f32; 3]], gw: usize, gh: usize, x: usize, y: usize) -> [f32; 3] {
    let fx = ((x as f32 + 0.5) / CELL as f32 - 0.5).clamp(0.0, (gw - 1) as f32);
    let fy = ((y as f32 + 0.5) / CELL as f32 - 0.5).clamp(0.0, (gh - 1) as f32);
    let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(gw - 1), (y0 + 1).min(gh - 1));
    let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
    std::array::from_fn(|k| {
        let at = |x: usize, y: usize| cells[y * gw + x][k];
        let top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * tx;
        let bottom = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * tx;
        top + (bottom - top) * ty
    })
}

/// How far the camera is from what is shown behind, as a gain per pixel,
/// measured where the camera shows (`region` 0) and filled in elsewhere
/// from the nearest of it, coarser further in: at a quarter of the
/// picture's size.
fn seam(camera: &[[f32; 3]], behind: &[[f32; 3]], region: &[f32], width: usize, height: usize, drop: f32) -> Vec<[f32; 3]> {
    let (w, h) = (width / 4, height / 4);
    let first: Vec<[f32; 4]> = (0..w * h)
        .map(|i| {
            let (cx, cy) = (i % w, i / w);
            let mut sum = [0.0f32; 4];
            for y in cy * 4..cy * 4 + 4 {
                for x in cx * 4..cx * 4 + 4 {
                    let j = y * width + x;
                    if region[j] > 0.0 {
                        continue;
                    }
                    let r: [f32; 3] = std::array::from_fn(|k| (camera[j][k] / behind[j][k].max(1e-3)).clamp(0.5, 2.0));
                    if r.iter().any(|v| v.ln().abs() > drop) {
                        continue;
                    }
                    for k in 0..3 {
                        sum[k] += r[k];
                    }
                    sum[3] += 1.0;
                }
            }
            sum.map(|v| v / 16.0)
        })
        .collect();
    let b = pull_push(first, w, h);
    (0..width * height).map(|i| sample(&b, w, h, ((i % width) as f32 + 0.5) / width as f32, ((i / width) as f32 + 0.5) / height as f32)).collect()
}

/// As [`seam`], but each 4x4 block's change is its camera over what is
/// behind, summed, and a block that changed more than `odd` (as a log, from
/// its start to its end) counts less, down to not at all: as the GPU does it.
fn seam_blocks(camera: &[[f32; 3]], behind: &[[f32; 3]], region: &[f32], width: usize, height: usize, odd: (f32, f32)) -> Vec<[f32; 3]> {
    let (w, h) = (width / 4, height / 4);
    let first: Vec<[f32; 4]> = (0..w * h)
        .map(|i| {
            let (cx, cy) = (i % w, i / w);
            let (mut now, mut then, mut n) = ([0.0f32; 3], [0.0f32; 3], 0.0f32);
            for y in cy * 4..cy * 4 + 4 {
                for x in cx * 4..cx * 4 + 4 {
                    let j = y * width + x;
                    if region[j] > 0.0 || behind[j].iter().cloned().fold(0.0, f32::max) < 0.002 {
                        continue;
                    }
                    for k in 0..3 {
                        now[k] += camera[j][k];
                        then[k] += behind[j][k];
                    }
                    n += 1.0;
                }
            }
            if n == 0.0 {
                return [0.0; 4];
            }
            let r: [f32; 3] = std::array::from_fn(|k| (now[k] / then[k].max(1e-4)).clamp(0.5, 2.0));
            let far = r.iter().map(|v| v.ln().abs()).fold(0.0, f32::max);
            let weight = n / 16.0 * (1.0 - smoothstep(odd.0, odd.1, far));
            [r[0] * weight, r[1] * weight, r[2] * weight, weight]
        })
        .collect();
    let b = pull_push(first, w, h);
    (0..width * height).map(|i| sample(&b, w, h, ((i % width) as f32 + 0.5) / width as f32, ((i / width) as f32 + 0.5) / height as f32)).collect()
}

/// Fills in a `w` x `h` grid of values, each summed with its weight in the
/// last place, where they are not known: from the nearest known, coarser
/// further away.
fn pull_push(first: Vec<[f32; 4]>, w: usize, h: usize) -> Vec<[f32; 3]> {
    let mut levels: Vec<(usize, usize, Vec<[f32; 4]>)> = vec![(w, h, first)];
    let (mut w, mut h) = (w, h);
    while w > 2 && h > 2 {
        let (pw, ph) = (w, h);
        (w, h) = (w / 2, h / 2);
        let prev = &levels.last().unwrap().2;
        let next = (0..w * h)
            .map(|i| {
                let (cx, cy) = (i % w, i / w);
                let mut sum = [0.0f32; 4];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let (x, y) = ((cx * 2 + dx).min(pw - 1), (cy * 2 + dy).min(ph - 1));
                    for k in 0..4 {
                        sum[k] += prev[y * pw + x][k] / 4.0;
                    }
                }
                sum
            })
            .collect();
        levels.push((w, h, next));
    }
    // From the coarsest up: each level's own where it knows, the coarser
    // one's where it does not.
    let mut below: Option<(usize, usize, Vec<[f32; 3]>)> = None;
    for (w, h, cells) in levels.iter().rev() {
        let filled: Vec<[f32; 3]> = (0..w * h)
            .map(|i| {
                let c = cells[i];
                let sure = (c[3] * 4.0).min(1.0);
                let own = [c[0], c[1], c[2]].map(|v| v / c[3].max(1e-6));
                let under = match &below {
                    Some((bw, bh, b)) => sample(b, *bw, *bh, ((i % w) as f32 + 0.5) / *w as f32, ((i / w) as f32 + 0.5) / *h as f32),
                    None => [1.0; 3],
                };
                std::array::from_fn(|k| own[k] * sure + under[k] * (1.0 - sure))
            })
            .collect();
        below = Some((*w, *h, filled));
    }
    below.unwrap().2
}

fn sample(cells: &[[f32; 3]], w: usize, h: usize, u: f32, v: f32) -> [f32; 3] {
    let fx = (u * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
    std::array::from_fn(|k| {
        let at = |x: usize, y: usize| cells[y * w + x][k];
        let top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * tx;
        let bottom = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * tx;
        top + (bottom - top) * ty
    })
}

/// The step across the edge of the person's place, row by row: a few
/// pixels in, against a few out, at the first and last crossing; mean size
/// on the left and right.
pub(crate) fn edge_step(shown: &[[f32; 3]], real: &[f32], width: usize, height: usize) -> (f32, f32) {
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for y in (0..height).step_by(4) {
        let row = &real[y * width..][..width];
        let Some(first) = row.iter().position(|&r| r >= 0.5) else { continue };
        let last = row.iter().rposition(|&r| r >= 0.5).unwrap();
        let mean = |from: usize, to: usize| (from..to).map(|x| level(shown[y * width + x][1])).sum::<f32>() / (to - from) as f32;
        if first >= 12 {
            left.push(mean(first + 3, first + 9) - mean(first - 9, first - 3));
        }
        if last + 12 < width {
            right.push(mean(last - 8, last - 2) - mean(last + 4, last + 10));
        }
    }
    let abs = |v: &[f32]| v.iter().map(|d| d.abs()).sum::<f32>() / v.len().max(1) as f32;
    (abs(&left), abs(&right))
}

/// Maps of the light, green channel, as percentages: measured on the cells
/// told on, fitted, and how far the fit is from what was measured.
fn maps(report: &mut String, light: &crate::fill::Light, then: &Grid, now: &Grid, cover: &[bool]) -> std::fmt::Result {
    let (gw, gh) = (then.width, then.height);
    let (mut measured, mut fitted, mut off) = (String::new(), String::new(), String::new());
    for y in 0..gh {
        for x in 0..gw {
            let i = y * gw + x;
            let ratio = now.cells[i][1] / then.cells[i][1].max(1e-3);
            let fit = light.cells[i][1];
            let odd = (0..3).any(|k| ((now.cells[i][k] / then.cells[i][k].max(1e-3)) / light.cells[i][k]).ln().abs() >= ODD_PATCH);
            if cover[i] {
                measured.push_str("   #");
                off.push_str("   #");
            } else {
                write!(measured, "{:>3}{}", (ratio * 100.0).round() as i32, if odd { '!' } else { ' ' })?;
                write!(off, "{:>4}", ((ratio / fit - 1.0) * 100.0).round() as i32)?;
            }
            write!(fitted, "{:>4}", (fit * 100.0).round() as i32)?;
        }
        measured.push('\n');
        fitted.push('\n');
        off.push('\n');
    }
    writeln!(report, "measured gain, green, % (# covered, ! odd):\n{measured}")?;
    writeln!(report, "fitted gain, green, %:\n{fitted}")?;
    writeln!(report, "measured over fitted, -1, %:\n{off}")
}

fn level(v: f32) -> f32 {
    f32::from(srgb_byte(v))
}

/// One way of filling the person's place, scored.
struct Way {
    name: &'static str,
    feather: f32,
    /// Matching the camera at the edge: dropping what is further off than
    /// this, as a log, measured this much further out than the edge.
    seam: Option<(f32, f32)>,
    /// Or by blocks, counting those that changed more than this less.
    blocks: Option<(f32, f32)>,
}

pub fn run(photo: &Path, frame: &Path, dir: &Path, models: &Path) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(dir)?;
    let (photo, frame) = (read_bmp(photo)?, read_bmp(frame)?);
    let (width, height) = (frame.width, frame.height);
    if (photo.width, photo.height) != (width, height) {
        return Err("the photo and the frame are different sizes".into());
    }
    let mut segmenter = PersonSegmenter::new(&ModelPaths::in_dir(models), &ModelOptions::default())?;
    let person = segmenter.segment(&ImageView::packed(&frame.rgb, width as u32, height as u32, PixelFormat::Rgb8)?)?;
    let (then, now) = (photo.linear(), frame.linear());
    let (then_grid, now_grid) = (grid(&then, width, height), grid(&now, width, height));
    let (gw, gh) = (then_grid.width, then_grid.height);
    let pin = Pin::whole(&then_grid);

    // The person, and the person with the made-up hole beside them, at
    // full size.
    let full = |hole: bool| PersonMask {
        width,
        height,
        data: (0..width * height)
            .map(|i| {
                let (x, y) = ((i % width) as f32 + 0.5, (i / width) as f32 + 0.5);
                let inside = ((x - HOLE.0) / HOLE.2).powi(2) + ((y - HOLE.1) / HOLE.3).powi(2) <= 1.0;
                if hole && inside { 1.0 } else { person.sample(x / width as f32, y / height as f32) }
            })
            .collect(),
    };
    let (alone, with_hole) = (full(false), full(true));
    // The person grown further, for the ring between: what the camera shows
    // there is what the fill should, where the light changes most.
    let aspect = width as f32 / height as f32;
    let bigger = PersonMask {
        width,
        height,
        data: (0..width * height).map(|i| grown(&person, ((i % width) as f32 + 0.5) / width as f32, ((i / width) as f32 + 0.5) / height as f32, RING, aspect)).collect(),
    };
    let real = region(&alone, width, height, GROW, 0.0);
    let gpu = Gpu::new()?;

    let mut report = String::new();
    for (name, mask) in [("person", &alone), ("person and hole", &with_hole), ("person grown", &bigger)] {
        let cover = covered(mask, gw, gh);
        let Some(light) = pin.gain(&now_grid, &cover) else {
            writeln!(report, "{name}: too few cells to tell the light by")?;
            continue;
        };
        writeln!(report, "\n{name}: middle gain {:.3?}, {:.1}% of the cells told on odd", light.middle, light.odd * 100.0)?;
        maps(&mut report, &light, &then_grid, &now_grid, &cover)?;
        let lit: Vec<[f32; 3]> = (0..width * height)
            .map(|i| {
                let g = light_at(&light.cells, gw, gh, i % width, i / width);
                std::array::from_fn(|k| then[i][k] * g[k])
            })
            .collect();
        let tight = region(mask, width, height, GROW, 0.0);
        let ways = [
            Way { name: "as now", feather: 0.0, seam: None, blocks: None },
            Way { name: "seam", feather: 0.0, seam: Some((0.7, 0.0)), blocks: None },
            Way { name: "seam drop 0.3", feather: 0.0, seam: Some((0.3, 0.0)), blocks: None },
            Way { name: "blocks 0.2-0.4", feather: 0.0, seam: None, blocks: Some((0.2, 0.4)) },
            Way { name: "blocks 0.3-0.6", feather: 0.0, seam: None, blocks: Some((0.3, 0.6)) },
            Way { name: "blocks 0.5-0.9", feather: 0.0, seam: None, blocks: Some((0.5, 0.9)) },
            Way { name: "blocks none", feather: 0.0, seam: None, blocks: Some((5.0, 6.0)) },
        ];
        let mut shown_ways: Vec<(String, Vec<[f32; 3]>, Vec<f32>)> = Vec::new();
        for way in ways {
            let place = if way.feather > 0.0 { region(mask, width, height, GROW, way.feather) } else { tight.clone() };
            let gain = match way.seam {
                Some((drop, 0.0)) => seam(&now, &lit, &tight, width, height, drop),
                Some((drop, guard)) => seam(&now, &lit, &region(mask, width, height, GROW + guard, 0.0), width, height, drop),
                None => match way.blocks {
                    Some(odd) => seam_blocks(&now, &lit, &tight, width, height, odd),
                    None => vec![[1.0; 3]; width * height],
                },
            };
            let shown: Vec<[f32; 3]> = (0..width * height).map(|i| std::array::from_fn(|k| now[i][k] + (lit[i][k] * gain[i][k] - now[i][k]) * place[i])).collect();
            shown_ways.push((way.name.to_string(), shown, place));
        }
        for (label, seam) in [("app as now", false), ("app seam", true)] {
            shown_ways.push((label.to_string(), gpu.gone(&photo, &frame, mask, seam)?, tight.clone()));
        }
        for (way, shown, place) in &shown_ways {
            let file = format!("{}-{}.bmp", name.replace(' ', "-"), way.replace(' ', "-"));
            write_bmp(&dir.join(&file), shown, width, height)?;
            write!(report, "  {way:<18}")?;
            if std::ptr::eq(mask, &alone) {
                let (left, right) = edge_step(shown, &real, width, height);
                write!(report, " person's edge step, green levels: left |{left:.1}|, right |{right:.1}|")?;
            }
            // Against the frame itself, in blocks, so the camera's noise
            // does not count.
            let off_by = |zone: &dyn Fn(usize, usize) -> Option<usize>| -> [f32; 3] {
                let mut sums = [(0.0f32, 0usize); 3];
                for by in 0..height / BLOCK {
                    for bx in 0..width / BLOCK {
                        let pixels = (0..BLOCK * BLOCK).map(|i| (by * BLOCK + i / BLOCK) * width + bx * BLOCK + i % BLOCK);
                        if pixels.clone().any(|i| real[i] > 0.0) {
                            continue;
                        }
                        let Some(z) = zone(bx * BLOCK + BLOCK / 2, by * BLOCK + BLOCK / 2) else { continue };
                        let e = (0..3).map(|k| (pixels.clone().map(|i| level(shown[i][k]) - level(now[i][k])).sum::<f32>() / (BLOCK * BLOCK) as f32).abs()).sum::<f32>() / 3.0;
                        sums[z].0 += e;
                        sums[z].1 += 1;
                    }
                }
                sums.map(|(s, n)| s / n.max(1) as f32)
            };
            if std::ptr::eq(mask, &with_hole) {
                let [middle, edge, around] = off_by(&|x, y| {
                    let d = (((x as f32 - HOLE.0) / HOLE.2).powi(2) + ((y as f32 - HOLE.1) / HOLE.3).powi(2)).sqrt();
                    if d < 0.75 { Some(0) } else if d < 1.15 { Some(1) } else if d < 1.0 + AROUND_HOLE / HOLE.2 { Some(2) } else { None }
                });
                write!(report, " hole off by: middle {middle:.1}, edge {edge:.1}, around {around:.1}")?;
            }
            if std::ptr::eq(mask, &bigger) {
                let hard = region(&bigger, width, height, GROW, 0.0);
                let [ring, fringe, _] = off_by(&|x, y| {
                    let i = y * width + x;
                    if hard[i] >= 0.99 { Some(0) } else if place[i] > 0.0 { Some(1) } else { None }
                });
                write!(report, " ring off by {ring:.1}, past it {fringe:.1}")?;
            }
            writeln!(report, " -> {file}")?;
        }
    }
    std::fs::write(dir.join("light.txt"), &report)?;
    for line in report.lines().filter(|l| l.contains(" -> ") || l.contains("middle gain") || l.contains("too few")) {
        println!("{line}");
    }
    println!("maps in {}", dir.join("light.txt").display());
    Ok(())
}
