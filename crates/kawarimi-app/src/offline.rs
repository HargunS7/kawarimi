//! Renders an effect on a made-up scene without a camera or window, for
//! checking how effects look and that the shaders work (testing only).
//!
//!     kawarimi --offline DIR [--room EMPTY-ROOM.bmp]

use std::path::Path;
use std::task::{Context, Poll, Waker};

use eframe::wgpu;
use kawarimi_camera::Frame;
use kawarimi_vision::{FaceDetection, Hand, Inpainter, ModelPaths, PersonMask, Point};

use crate::compositor::{Compositor, Look};
use crate::photo::View;
use crate::powers::{Power, Powers};
use crate::record::{Entry, Recorder};
use crate::pipeline::{Guessing, PhotoAsk, PhotoStatus};
use crate::effects::{Command, Effects, Kind, Moment, SPRITE_BIRD, SPRITE_BOLT, SPRITE_EMBER, SPRITE_FEATHER, SPRITE_LOG, SPRITE_PETAL, SPRITE_PUFF, Scene, Sprite};
use crate::{HEIGHT, WIDTH};

const FPS: f64 = 30.0;
const MASK: (usize, usize) = (256, 144);
/// How bright the picture is while the camera is still settling, on the
/// sRGB scale, in the middle and in the corners: in the second live test
/// the edges came up more than the middle.
const WARMING_MIDDLE: f32 = 0.98;
const WARMING_CORNERS: f32 = 0.82;

/// Black frames at the start of the starting scene: in the fourth live test
/// the camera's first frames were black, the mask found no one in them, and
/// the plate learned black behind the person (two learns, 19%).
const BLACK_START: u64 = 2;

/// The scene where the person steps out of view and back, and maybe a
/// background photo is taken while they are out, when [`Capture`] says:
/// when they start walking out, as the photo is asked for, and when they
/// start walking back. Each walk takes `STEP_WALK` frames.
const STEP_OUT: u64 = 30;
const STEP_BACK: u64 = 125;
const STEP_WALK: u64 = 30;

/// How much the light changes across the picture after the photo: about as
/// much as the camera's start changed it in the fifth live test (198 to 224).
const SHIFT: f32 = 0.15;

/// How far the camera is knocked after the photo, in pixels.
const NUDGE: f32 = 8.0;

/// The power the camera lifts dark parts by when someone sits down, about as
/// in the seventh live test: levels 47 and 188 became 101 and 223.
const LIFT: f32 = 0.55;

/// Stepping out of view and back, for the background photo.
#[derive(Clone, Copy)]
struct StepOut {
    /// Whether a background photo is taken while the person is out.
    photo: bool,
    /// How much the light changes across the picture once they are back,
    /// lighter on the left and darker on the right by half of it each.
    shift: f32,
    /// Whether the camera is still settling until they come back, darker
    /// toward the corners, as just after it starts.
    warm: bool,
    /// How far the camera is knocked to the left as they come back, in
    /// pixels: the room moves right in the picture.
    nudge: f32,
    /// Whether the camera lifts the dark parts as they come back.
    lift: bool,
    /// When the photo is forgotten, if it is.
    forget: Forget,
}

/// When a step-out scene forgets its background photo.
#[derive(Clone, Copy, PartialEq)]
enum Forget {
    Never,
    /// Once they are back in their seat, before the effect.
    Seated,
    /// A few frames into the effect's gone frames.
    Gone,
}

impl StepOut {
    const PLAIN: StepOut = StepOut { photo: false, shift: 0.0, warm: false, nudge: 0.0, lift: false, forget: Forget::Never };
}

/// Where the person sits in the moving scene, in front of the bookshelf, and
/// how far they slide left once gone.
const SHELF_SEAT: f32 = 1010.0;
const SLIDE: f32 = 150.0;

pub(crate) fn block_on<F: Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

/// Whether the made-up person, head centred at `cx` and grown by `grow`
/// pixels (less than 0 shrinks them), covers (x, y).
fn person_at(x: f32, y: f32, cx: f32, grow: f32) -> bool {
    let ellipse = |rx: f32, ry: f32, cy: f32| ((x - cx) / (rx + grow)).powi(2) + ((y - cy) / (ry + grow)).powi(2) < 1.0;
    let neck = (x - cx).abs() < 45.0 + grow && (330.0..420.0).contains(&y);
    let torso = (x - cx).abs() < 250.0 + grow && y > 590.0;
    ellipse(92.0, 118.0, 250.0) || neck || ellipse(250.0, 190.0, 590.0) || torso
}

fn hair_at(x: f32, y: f32, cx: f32) -> bool {
    ((x - cx) / 96.0).powi(2) + ((y - 215.0) / 95.0).powi(2) < 1.0 && y < 235.0
}

/// 0..1 from a number, the same every time.
fn hash(n: u64) -> f32 {
    let mut x = n.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 29;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (x >> 40) as f32 / (1u64 << 24) as f32
}

/// A 24-bit BMP file the size of the output, as camera pixels.
pub(crate) fn still(path: &Path) -> std::io::Result<Vec<u8>> {
    let room = Room::load(path)?;
    let photo = room.photo.unwrap_or_default();
    Ok(photo.iter().flat_map(|&[r, g, b]| [b as u8, g as u8, r as u8, 255]).collect())
}

/// What is behind the person: the made-up room, or a photo of a real one.
struct Room {
    photo: Option<Vec<[f32; 3]>>,
}

impl Room {
    /// Reads a 24-bit BMP file the size of the output.
    fn load(path: &Path) -> std::io::Result<Self> {
        let bad = |what: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: {what}", path.display()));
        let file = std::fs::read(path)?;
        if file.len() < 54 || &file[..2] != b"BM" {
            return Err(bad("not a BMP file"));
        }
        let int = |at: usize| i32::from_le_bytes([file[at], file[at + 1], file[at + 2], file[at + 3]]);
        let (offset, width, height, bits) = (int(10) as usize, int(18), int(22), u16::from_le_bytes([file[28], file[29]]));
        let (w, h) = (WIDTH as usize, HEIGHT as usize);
        if bits != 24 || width != WIDTH as i32 || height.unsigned_abs() != HEIGHT {
            return Err(bad(&format!("want 24-bit {w}x{h}, got {bits}-bit {width}x{height}")));
        }
        let row = (w * 3).div_ceil(4) * 4;
        if file.len() < offset + row * h {
            return Err(bad("too short"));
        }
        let mut photo = vec![[0.0; 3]; w * h];
        for y in 0..h {
            // Rows go bottom up unless the height is negative.
            let from = if height > 0 { h - 1 - y } else { y };
            for x in 0..w {
                let px = &file[offset + from * row + x * 3..][..3];
                photo[y * w + x] = [f32::from(px[2]), f32::from(px[1]), f32::from(px[0])];
            }
        }
        Ok(Self { photo: Some(photo) })
    }

    /// sRGB colour at (x, y).
    fn at(&self, x: f32, y: f32) -> [f32; 3] {
        match &self.photo {
            Some(photo) => photo[(y as usize).min(HEIGHT as usize - 1) * WIDTH as usize + (x as usize).min(WIDTH as usize - 1)],
            None => room_at(x, y),
        }
    }
}

/// sRGB colour of the made-up room at (x, y).
fn room_at(x: f32, y: f32) -> [f32; 3] {
    let wall = [205.0 - y * 0.05, 192.0 - y * 0.05, 168.0 - y * 0.06];
    // A window on the left.
    if (90.0..400.0).contains(&x) && (80.0..380.0).contains(&y) {
        let bar = (x - 245.0).abs() < 6.0 || (y - 230.0).abs() < 6.0;
        return if bar { [235.0, 235.0, 228.0] } else { [150.0 + y * 0.12, 190.0 + y * 0.08, 235.0] };
    }
    // A bookshelf on the right with coloured spines.
    if (840.0..1180.0).contains(&x) && (120.0..600.0).contains(&y) {
        let shelf = ((y - 120.0) % 120.0) < 14.0;
        if shelf {
            return [110.0, 72.0, 45.0];
        }
        let book = ((x - 840.0) / 26.0) as i32;
        let colors = [[160.0, 40.0, 45.0], [40.0, 90.0, 150.0], [210.0, 170.0, 60.0], [60.0, 120.0, 70.0], [230.0, 225.0, 210.0], [90.0, 50.0, 110.0]];
        return colors[(book * 7 + ((y - 120.0) / 120.0) as i32 * 3).rem_euclid(6) as usize];
    }
    // A desk at the bottom.
    if y > 640.0 {
        return [120.0, 85.0, 60.0];
    }
    wall
}

fn person_color(x: f32, y: f32, cx: f32) -> [f32; 3] {
    let hair = ((x - cx) / 96.0).powi(2) + ((y - 215.0) / 95.0).powi(2) < 1.0 && y < 235.0;
    if hair {
        [45.0, 32.0, 26.0]
    } else if y < 400.0 {
        let shade = 1.0 - ((x - cx) / 120.0).powi(2) * 0.25;
        [224.0 * shade, 176.0 * shade, 146.0 * shade]
    } else {
        [34.0, 84.0, 96.0]
    }
}

/// The level the camera shows at a place in the picture, 0..1 across and
/// down, for a level of the scene there, both on the sRGB scale, 0..255.
type Light<'a> = &'a dyn Fn(f32, f32, f32) -> f32;

/// The light as it is.
fn steady(_: f32, _: f32, level: f32) -> f32 {
    level
}

/// The light while the camera is still settling: darker toward the corners.
fn settling(u: f32, v: f32, level: f32) -> f32 {
    let r2 = 0.5 * ((u - 0.5) * 2.0).powi(2) + 0.5 * ((v - 0.5) * 2.0).powi(2);
    level * (WARMING_MIDDLE - (WARMING_MIDDLE - WARMING_CORNERS) * r2)
}

/// The camera picture: the room, with the person in it if `cx` is given,
/// in `light`.
fn picture(room: &Room, cx: Option<f32>, time: f64, seq: u64, light: Light<'_>, nudge: f32) -> Frame {
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let mut data = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
            let c = match cx {
                Some(cx) if person_at(fx, fy, cx, 0.0) => person_color(fx, fy, cx),
                _ => room.at(fx - nudge, fy),
            }
            .map(|v| light(fx / w as f32, fy / h as f32, v));
            // A little grain, like a camera.
            let grain = (((x * 7919 + y * 104_729 + seq as usize * 31) % 13) as f32 - 6.0) * 0.6;
            let px = &mut data[(y * w + x) * 4..][..4];
            px[0] = (c[2] + grain).clamp(0.0, 255.0) as u8;
            px[1] = (c[1] + grain).clamp(0.0, 255.0) as u8;
            px[2] = (c[0] + grain).clamp(0.0, 255.0) as u8;
            px[3] = 255;
        }
    }
    Frame::new(WIDTH, HEIGHT, data, time, seq)
}

/// A person mask as rough as a real one: a little too small by an amount
/// that changes every frame, and unsure about hair.
fn rough_mask(cx: Option<f32>, seq: u64) -> PersonMask {
    let (w, h) = (WIDTH as f32, HEIGHT as f32);
    let shrink = 4.0 + 5.0 * hash(seq);
    let mut mask = vec![0.0; MASK.0 * MASK.1];
    if let Some(cx) = cx {
        for my in 0..MASK.1 {
            for mx in 0..MASK.0 {
                let mut sum = 0.0;
                for sy in 0..4 {
                    for sx in 0..4 {
                        let x = (mx as f32 + (sx as f32 + 0.5) / 4.0) * w / MASK.0 as f32;
                        let y = (my as f32 + (sy as f32 + 0.5) / 4.0) * h / MASK.1 as f32;
                        if person_at(x, y, cx, -shrink) {
                            sum += if hair_at(x, y, cx) { 0.4 } else { 1.0 };
                        }
                    }
                }
                mask[my * MASK.0 + mx] = sum / 16.0;
            }
        }
    }
    PersonMask { width: MASK.0, height: MASK.1, data: mask }
}

fn face_at(cx: f32) -> FaceDetection {
    let p = |x: f32, y: f32| Point { x, y };
    FaceDetection {
        score: 0.95,
        xmin: cx - 85.0,
        ymin: 150.0,
        width: 170.0,
        height: 200.0,
        right_eye: p(cx - 35.0, 240.0),
        left_eye: p(cx + 35.0, 240.0),
        nose: p(cx, 275.0),
        mouth: p(cx, 310.0),
        right_ear: p(cx - 90.0, 255.0),
        left_ear: p(cx + 90.0, 255.0),
    }
}

/// A copy of the program picture, half size, for a contact sheet.
pub(crate) fn half(bgra: &[u8], stride: usize) -> Vec<u8> {
    let (w, h) = (WIDTH as usize / 2, HEIGHT as usize / 2);
    let mut out = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            for c in 0..4 {
                let at = |dx: usize, dy: usize| u32::from(bgra[(2 * y + dy) * stride + (2 * x + dx) * 4 + c]);
                out[(y * w + x) * 4 + c] = ((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1) + 2) / 4) as u8;
            }
        }
    }
    out
}

/// Half-size pictures in rows of two, as one BMP.
pub(crate) fn contact(pictures: &[Vec<u8>]) -> Vec<u8> {
    let (w, h) = (WIDTH as usize / 2, HEIGHT as usize / 2);
    let rows = pictures.len().div_ceil(2);
    let mut out = vec![0u8; 2 * w * rows * h * 4];
    for (i, pic) in pictures.iter().enumerate() {
        let (cx, cy) = (i % 2 * w, i / 2 * h);
        for y in 0..h {
            out[((cy + y) * 2 * w + cx) * 4..][..w * 4].copy_from_slice(&pic[y * w * 4..][..w * 4]);
        }
    }
    crate::pipeline::bmp(&out, 2 * w * 4, 2 * w as u32, (rows * h) as u32)
}

/// Every kind of sprite on a plain background. On light grey: across, the
/// wing beat; down, still birds, birds in motion, and birds and feathers at
/// their usual size. On dark grey: puffs of smoke clearing, left to right,
/// and logs, the last one moving.
fn sprite_sheet(device: &wgpu::Device, queue: &wgpu::Queue, dir: &Path) {
    let mut compositor = Compositor::new(device, queue, WIDTH, HEIGHT);
    let dark_from = (HEIGHT as f32 * 0.62) as usize;
    let data = (0..HEIGHT as usize).flat_map(|y| if y < dark_from { [200, 200, 200, 255] } else { [70, 70, 70, 255] }.repeat(WIDTH as usize)).collect();
    let frame = Frame::new(WIDTH, HEIGHT, data, 0.0, 0);
    let mask = PersonMask { width: MASK.0, height: MASK.1, data: vec![0.0; MASK.0 * MASK.1] };
    let mut sprites = Vec::new();
    let sprite = |pos, size, angle, blur, phase, kind, seed| Sprite { pos, size, angle, blur, phase, alpha: 1.0, kind, seed, extra: [0.0; 2] };
    for i in 0..8 {
        let x = 0.12 + i as f32 * 0.22;
        let phase = i as f32 / 8.0 * std::f32::consts::TAU;
        let bird = |s: Sprite, beat, lean| Sprite { extra: [beat, lean], ..s };
        sprites.push(bird(sprite([x, 0.1], 0.1, 0.0, [0.0, 0.0], phase, SPRITE_BIRD, i as f32 / 8.0), 1.0, 0.0));
        sprites.push(bird(sprite([x, 0.29], 0.1, 1.2, [0.0, 0.1], phase, SPRITE_BIRD, 0.5), 1.0, 0.0));
        sprites.push(bird(sprite([x, 0.45], 0.06, i as f32 * 0.8, [0.0, 0.1], phase, SPRITE_BIRD, 0.3), 0.1, i as f32 * 0.2 - 0.7));
        sprites.push(bird(sprite([x + 0.08, 0.53], 0.03, -0.6 + i as f32 * 0.3, [0.0, 0.15], phase + 1.0, SPRITE_BIRD, 0.8), 1.0, 0.0));
        sprites.push(sprite([x - 0.06, 0.55], 0.03, i as f32 * 0.5, [0.0, 0.0], phase, SPRITE_PETAL, i as f32 / 8.0));
        sprites.push(Sprite { extra: [if i < 6 { i as f32 / 5.0 } else { -1.0 }, 0.0], ..sprite([x, 0.87], 0.03, 0.0, [0.0, 0.0], 0.0, SPRITE_EMBER, 0.5) });
        sprites.push(sprite([x, 0.57], 0.011, i as f32 * 0.9, [0.0, 0.0], 0.0, SPRITE_FEATHER, 0.0));
        sprites.push(Sprite { extra: [i as f32 / 8.0, 0.0], ..sprite([x, 0.75], 0.09, 0.0, [0.0, 0.0], i as f32 * 0.4, SPRITE_PUFF, i as f32 / 8.0) });
    }
    for (i, (angle, blur)) in [(0.0, [0.0, 0.0]), (0.5, [0.0, 0.0]), (-0.3, [0.05, 0.3])].into_iter().enumerate() {
        sprites.push(sprite([0.3 + i as f32 * 0.6, 0.92], 0.12, angle, blur, 0.0, SPRITE_LOG, i as f32 / 3.0));
    }
    sprites.push(Sprite { extra: [1.0, 1.0], ..sprite([1.7, 0.8], 0.18, 0.0, [0.0, 0.0], 0.0, SPRITE_BOLT, 0.4) });
    let scene = Scene { sprites, ..Scene::default() };
    compositor.render(&frame, Some(&mask), true, Look { time: 0.0, ..Default::default() }, &scene, true);
    compositor.read_program(|bgra, stride| {
        let _ = std::fs::write(dir.join("sprites.bmp"), crate::pipeline::bmp(bgra, stride, WIDTH, HEIGHT));
    });
}

/// Paints a made-up hand into the picture, so that what follows it can be
/// seen to.
fn paint_hand(frame: &mut Frame, hand: &Hand) {
    const BONES: [(usize, usize); 24] = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17), (1, 5)];
    let at = |i: usize| (hand.landmarks[i].x, hand.landmarks[i].y);
    let long = (at(9).0 - at(0).0).hypot(at(9).1 - at(0).1).max((at(17).0 - at(5).0).hypot(at(17).1 - at(5).1) * 1.25);
    let radius = (long * 0.14).max(6.0);
    for (a, b) in BONES {
        let ((ax, ay), (bx, by)) = (at(a), at(b));
        let (dx, dy) = (bx - ax, by - ay);
        let span = |lo: f32, hi: f32, most: u32| (lo - radius).max(0.0) as u32..((hi + radius + 1.0).max(0.0) as u32).min(most);
        for y in span(ay.min(by), ay.max(by), HEIGHT) {
            for x in span(ax.min(bx), ax.max(bx), WIDTH) {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let k = (((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy).max(1e-6)).clamp(0.0, 1.0);
                if (px - ax - k * dx).hypot(py - ay - k * dy) < radius {
                    frame.data[((y * WIDTH + x) * 4) as usize..][..4].copy_from_slice(&[120, 150, 205, 255]);
                }
            }
        }
    }
}

/// Adds a made-up hand to the person's mask, roughly.
fn mask_hand(mask: &mut PersonMask, hand: &Hand) {
    let (sx, sy) = (WIDTH as f32 / mask.width as f32, HEIGHT as f32 / mask.height as f32);
    let near = hand.size() * 0.09;
    for (i, v) in mask.data.iter_mut().enumerate() {
        let (x, y) = (((i % mask.width) as f32 + 0.5) * sx, ((i / mask.width) as f32 + 0.5) * sy);
        if hand.landmarks.iter().any(|p| (p.x - x).hypot(p.y - y) < near) {
            *v = 1.0;
        }
    }
}

/// Each hand power as made-up hands start it, over the made-up person, and the
/// glint of concentrating for Instant Transmission.
fn powers_sheets(device: &wgpu::Device, queue: &wgpu::Queue, room: &Room, dir: &Path, only: &str) -> std::io::Result<()> {
    let aspect = WIDTH as f32 / HEIGHT as f32;
    let word = |power: Power| power.name().to_lowercase().replace(' ', "-");
    for power in Power::ALL.into_iter().filter(|&p| only.is_empty() || only == word(p)) {
        let mut compositor = Compositor::new(device, queue, WIDTH, HEIGHT);
        let mut powers = Powers::default();
        let settings = crate::powers::Settings { on: Power::ALL.map(|p| p == power) };
        let moments: [u64; 8] = match power {
            Power::Wave => [12, 24, 40, 55, 61, 66, 78, 92],
            Power::Purple => [26, 48, 56, 66, 72, 90, 106, 128],
            Power::Gun => [22, 40, 50, 52, 55, 60, 110, 115],
            _ => [14, 18, 24, 30, 45, 62, 80, 99],
        };
        let mut pictures = Vec::new();
        for seq in 0..=moments[7] {
            let time = seq as f64 / FPS;
            let mut frame = picture(room, Some(640.0), time, seq, &steady, 0.0);
            let hands = if time < crate::powers::demo_time(power) { crate::powers::demo_hands(power, time, (WIDTH, HEIGHT)) } else { Vec::new() };
            let mut mask = rough_mask(Some(640.0), seq);
            for hand in &hands {
                paint_hand(&mut frame, hand);
                mask_hand(&mut mask, hand);
            }
            let drawn = powers.update(&hands, Some(&mask), time, settings, (WIDTH, HEIGHT), aspect, false);
            let scene = Scene { sprites: drawn.sprites, fingers: drawn.fingers, aura: drawn.aura, flash: drawn.flash, view: drawn.view, ..Scene::default() };
            compositor.render(&frame, Some(&mask), true, Look { time: time as f32, ..Default::default() }, &scene, true);
            compositor.read_program(|bgra, stride| {
                if moments.contains(&seq) {
                    pictures.push(half(bgra, stride));
                }
            });
        }
        std::fs::write(dir.join(format!("power-{}.bmp", word(power))), contact(&pictures))?;
    }
    // The ball in a hand curled round it, held in eight ways.
    let mut pictures = Vec::new();
    for i in 0..8u64 {
        let mut compositor = Compositor::new(device, queue, WIDTH, HEIGHT);
        let mut powers = Powers::default();
        let raised = [0.1, 0.35, 0.6, 0.85][i as usize % 4];
        let (turn, x) = if i < 4 { (0.0, 400.0) } else { ([-0.5, 0.5][i as usize % 2], 640.0) };
        let held = |pose| crate::poses::raised(pose, crate::poses::Held { turn, ..crate::poses::Held::at([x, 520.0], 110.0) }, raised);
        // The ball only starts over an open hand.
        let (open, curled) = (held(crate::poses::Pose::Open), held(crate::poses::Pose::Cup));
        for seq in 0..=40 {
            let hand = if seq < 20 { &open } else { &curled };
            let time = seq as f64 / FPS;
            let mut frame = picture(room, Some(640.0), time, seq, &steady, 0.0);
            let mut mask = rough_mask(Some(640.0), seq);
            paint_hand(&mut frame, hand);
            mask_hand(&mut mask, hand);
            powers.face(time);
            let drawn = powers.update(std::slice::from_ref(hand), Some(&mask), time, Default::default(), (WIDTH, HEIGHT), aspect, false);
            let scene = Scene { sprites: drawn.sprites, fingers: drawn.fingers, ..Scene::default() };
            compositor.render(&frame, Some(&mask), true, Look { time: time as f32, ..Default::default() }, &scene, true);
            compositor.read_program(|bgra, stride| {
                if seq == 40 {
                    pictures.push(half(bgra, stride));
                }
            });
        }
    }
    std::fs::write(dir.join("power-in-hand.bmp"), contact(&pictures))?;
    Ok(())
}

/// How far a Gone picture is from the empty room in the light of the time,
/// in 0..255 sRGB steps.
#[derive(Default)]
struct Gap {
    /// Where the person is: sum, count, and how many pixels are off by more than 12.
    inside: (f64, usize, usize),
    /// Up to 24 pixels outside their edge.
    edge: (f64, usize, usize),
    /// More than 80 pixels inside their edge.
    core: (f64, usize, usize),
    /// Change since the last Gone picture where the person is or near it.
    flicker: (f64, usize),
}

impl Gap {
    #[allow(clippy::too_many_arguments)]
    fn add(&mut self, room: &Room, light: Light<'_>, nudge: f32, bgra: &[u8], stride: usize, cx: f32, last: Option<&[u8]>) {
        for y in (0..HEIGHT as usize).step_by(2) {
            for x in (0..WIDTH as usize).step_by(2) {
                let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                let inside = person_at(fx, fy, cx, 0.0);
                let near = person_at(fx, fy, cx, 24.0);
                if !near {
                    continue;
                }
                let want = room.at(fx - nudge, fy).map(|v| light(fx / WIDTH as f32, fy / HEIGHT as f32, v));
                let px = &bgra[y * stride + x * 4..][..3];
                let d = (0..3).map(|c| (f32::from(px[2 - c]) - want[c]).abs()).fold(0.0, f32::max);
                let slot = if inside { &mut self.inside } else { &mut self.edge };
                slot.0 += f64::from(d);
                slot.1 += 1;
                slot.2 += usize::from(d > 12.0);
                if person_at(fx, fy, cx, -80.0) {
                    self.core.0 += f64::from(d);
                    self.core.1 += 1;
                    self.core.2 += usize::from(d > 12.0);
                }
                if let Some(last) = last {
                    let before = &last[y * stride + x * 4..][..3];
                    self.flicker.0 += (0..3).map(|c| f64::from((i16::from(px[c]) - i16::from(before[c])).unsigned_abs())).sum::<f64>() / 3.0;
                    self.flicker.1 += 1;
                }
            }
        }
    }

    fn report(&self) -> String {
        let part = |(sum, n, off): (f64, usize, usize)| format!("mean {:.1}, {:.1}% off by >12", sum / n.max(1) as f64, 100.0 * off as f64 / n.max(1) as f64);
        format!(
            "where the person was: {} (in the middle of it: {}); just outside them: {}; change from frame to frame: {:.2}",
            part(self.inside),
            part(self.core),
            part(self.edge),
            self.flicker.0 / self.flicker.1.max(1) as f64
        )
    }
}

/// Plays an effect out and back on the made-up scene and writes contact
/// sheets: `NAME-leaving`, `NAME-returning` (its start) and `NAME-reforming`
/// (its end), and one full-size Gone picture, `NAME-gone`.
///
/// With `lead_in` frames the room is empty first and the person walks in, so
/// the background behind them has been seen; without, they sit there from the
/// first frame, as people usually do. With `inpainter`, the background they
/// hide is guessed just before they leave, as the app does. With `warming`,
/// the camera is still settling when the guess is made: the picture is
/// darker until just after, the corners most. With `moving`, the person sits in front of the
/// bookshelf and, once gone, slides part of the way off it, so some of what
/// they hid when the guess was made is seen and learned.
#[allow(clippy::too_many_arguments)]
///
/// The first `black` frames are black, as from a camera starting, and the
/// mask finds no one in them.
///
/// With `step_out`, the person sits, walks out of view to the right, comes
/// back and sits again before leaving.
fn scenario(device: &wgpu::Device, queue: &wgpu::Queue, room: &Room, dir: &Path, kind: Kind, name: &str, lead_in: u64, mut inpainter: Option<&mut Inpainter>, warming: bool, moving: bool, black: u64, step_out: Option<StepOut>, mut recorder: Option<&mut Recorder>) -> std::io::Result<()> {
    let mut compositor = Compositor::new(device, queue, WIDTH, HEIGHT);
    let mut effects = Effects::new();
    let walk = if lead_in > 0 { 30 } else { 0 };
    let leave_at = if step_out.is_some() { STEP_BACK + STEP_WALK + 15 } else { lead_in + walk + 15 };
    let seat = if moving { SHELF_SEAT } else { 640.0 };
    // Set once the person is gone, in the moving scene.
    let slide_from = std::cell::Cell::new(None::<u64>);
    let place = |seq: u64| -> Option<f32> {
        let sway = 4.0 * (seq as f32 * 0.21).sin();
        if step_out.is_some() {
            let ease = |from: u64| {
                let k = (seq.saturating_sub(from) as f32 / STEP_WALK as f32).min(1.0);
                k * k * (3.0 - 2.0 * k)
            };
            return if seq < STEP_OUT + STEP_WALK {
                Some(seat + 1100.0 * ease(STEP_OUT) + sway)
            } else if seq < STEP_BACK {
                None
            } else {
                Some(seat + 1100.0 * (1.0 - ease(STEP_BACK)) + sway)
            };
        }
        if let Some(from) = slide_from.get().filter(|&from| seq >= from) {
            let k = ((seq - from) as f32 / 10.0).min(1.0);
            Some(seat - SLIDE * k * k * (3.0 - 2.0 * k) + sway)
        } else if seq < lead_in {
            None
        } else if seq < lead_in + walk {
            let k = (seq - lead_in) as f32 / walk as f32;
            Some(-300.0 + 940.0 * k * k * (3.0 - 2.0 * k) + sway)
        } else {
            Some(seat + sway)
        }
    };
    let mut leaving = Vec::new();
    let (mut busy_ms, mut quiet_ms) = (Vec::new(), Vec::new());
    let mut returning = Vec::new();
    let mut gap = Gap::default();
    let mut last_gone: Option<Vec<u8>> = None;
    let (mut gone_at, mut return_at, mut visible_at) = (None, None, None);
    let mut mask = rough_mask(None, 0);
    // The background photo, as the app takes it: asked for as they start
    // to leave, and taken when nobody is in view. Nothing is guessed.
    let mut guessing = Guessing::default();
    let mut filler = crate::fill::Filler::start(std::path::PathBuf::new());
    let started = std::time::Instant::now();
    let mut photo_from = None;
    for seq in 0u64.. {
        let time = seq as f64 / FPS;
        let cx = place(seq);
        // Stepping out: the light goes from how it was while they were out
        // (settling, or not) to how it is when they are back (lighter on
        // the left and darker on the right, a little down too, or not) as
        // they walk back; and the camera is knocked as they sit.
        let back = (seq.saturating_sub(STEP_BACK) as f32 / STEP_WALK as f32).min(1.0);
        let out = step_out.unwrap_or(StepOut::PLAIN);
        let stepped = move |u: f32, v: f32, level: f32| {
            let before = if out.warm { settling(u, v, 1.0) } else { 1.0 };
            let after = 1.0 + out.shift * ((0.5 - u) + 0.3 * (v - 0.5));
            let level = level * (before + (after - before) * back);
            // Dark parts come up far more than bright ones.
            let lifted = 255.0 * (level / 255.0).powf(LIFT);
            if out.lift { level + (lifted - level) * back } else { level }
        };
        let nudge = if seq >= STEP_BACK + STEP_WALK { out.nudge } else { 0.0 };
        let light: Light<'_> = if warming && seq + 2 < leave_at {
            &settling
        } else if step_out.is_some() {
            &stepped
        } else {
            &steady
        };
        let mut frame = picture(room, cx, time, seq, light, nudge);
        if seq < black {
            for px in frame.data.as_chunks_mut::<4>().0 {
                *px = [1, 1, 1, 255];
            }
        }
        // One mask in five comes too late and the last one is used again.
        // The background is only learned from a frame with its own mask, as
        // in the app.
        let fresh = seq % 5 != 3;
        if fresh {
            mask = rough_mask(cx.filter(|_| seq >= black), seq);
        }
        let faces: Vec<FaceDetection> = cx.into_iter().map(face_at).collect();
        let toggled = seq == leave_at || return_at == Some(seq);
        let mut asked: &[PhotoAsk] = &[];
        if toggled {
            let moment = Moment { mask: Some(&mask), faces: &faces, frame_size: (WIDTH, HEIGHT), aspect: WIDTH as f32 / HEIGHT as f32 };
            effects.command(Command::Toggle(kind), time, &moment);
        }
        let scene = effects.scene(time);
        let status = effects.status();
        if gone_at.is_none() && status.ends_with("gone") {
            gone_at = Some(seq);
            return_at = Some(seq + if moving { 40 } else { 12 });
            if moving {
                slide_from.set(Some(seq));
            }
        }
        // How far the guess's gain has moved, with the light steady, just
        // before coming back.
        let light_check = moving && inpainter.is_some() && return_at == Some(seq + 1);
        if visible_at.is_none() && return_at.is_some_and(|r| seq > r) && status == "Visible" {
            visible_at = Some(seq);
        }
        let guess_now = inpainter.is_some() && seq + 3 == leave_at;
        if guess_now {
            compositor.copy_plate();
        }
        let drawing = std::time::Instant::now();
        compositor.render(&frame, Some(&mask), fresh, Look { time: time as f32, ..Default::default() }, &scene, true);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let ms = drawing.elapsed().as_secs_f32() * 1000.0;
        if effects.is_busy() { busy_ms.push(ms) } else { quiet_ms.push(ms) }
        if let Some(out) = step_out.filter(|s| s.photo) {
            let asks: &[PhotoAsk] = if seq == STEP_OUT {
                &[PhotoAsk::Take]
            } else if (out.forget == Forget::Seated && seq == STEP_BACK + STEP_WALK)
                || (out.forget == Forget::Gone && gone_at.is_some_and(|g| seq == g + 4))
            {
                &[PhotoAsk::Forget]
            } else {
                &[]
            };
            asked = asks;
            let person = mask.data.iter().filter(|&&v| v > 0.5).count() as f32 / mask.data.len() as f32;
            let view = View { learned: compositor.learned(), person, faces: faces.len(), brightness: compositor.brightness() };
            guessing.step(&mut compositor, &mut filler, effects.shows_background(), started, time, view, asks, None);
            if photo_from.is_none() && matches!(guessing.status, PhotoStatus::Taken { .. }) {
                photo_from = Some(seq);
                println!("{name}: background photo in use from frame {seq}, they come back from {STEP_BACK}");
            }
        }
        if light_check {
            let gain = compositor.fill_gain();
            println!("{name}: with the light steady, the guess's gain drifted to {:.3}, {:.3}, {:.3}", gain[0], gain[1], gain[2]);
        }
        if warming && inpainter.is_some() && seq == leave_at + 10 {
            let gain = compositor.fill_gain();
            println!("{name}: once the camera settled, the guess's gain was {:.3}, {:.3}, {:.3}", gain[0], gain[1], gain[2]);
        }
        if guess_now && let Some(inpainter) = inpainter.as_deref_mut() {
            let plate = (0..400).find_map(|_| {
                std::thread::sleep(std::time::Duration::from_millis(5));
                compositor.take_plate()
            });
            if let Some(p) = &plate {
                let (rgb, known, _) = crate::fill::unpack(p);
                let bgra: Vec<u8> = rgb.as_chunks::<3>().0.iter().zip(&known).flat_map(|(c, &k)| if k > 0 { [c[2], c[1], c[0], 255] } else { [255, 0, 255, 255] }).collect();
                std::fs::write(dir.join(format!("{name}-plate.bmp")), crate::pipeline::bmp(&bgra, WIDTH as usize * 4, WIDTH, HEIGHT))?;
                let raw: Vec<u8> = rgb.as_chunks::<3>().0.iter().flat_map(|c| [c[2], c[1], c[0], 255]).collect();
                std::fs::write(dir.join(format!("{name}-plate-raw.bmp")), crate::pipeline::bmp(&raw, WIDTH as usize * 4, WIDTH, HEIGHT))?;
                let mask: Vec<u8> = known.iter().flat_map(|&k| [k * 255; 4]).collect();
                std::fs::write(dir.join(format!("{name}-known.bmp")), crate::pipeline::bmp(&mask, WIDTH as usize * 4, WIDTH, HEIGHT))?;
            }
            // Twice, to time a first and a later guess.
            let first = plate.as_ref().map(|p| crate::fill::fill(inpainter, p));
            if let Some(Ok(Some(fill))) = &first {
                println!("{name}: first guess took {:.0} ms", fill.ms);
            }
            match plate.map(|p| crate::fill::fill(inpainter, &p)) {
                Some(Ok(Some(fill))) => {
                    let [mr, mg, mb] = fill.matched;
                    println!("{name}: guessed {:.1}% of the background in {:.0} ms, its colours matched to the edge by {mr:.3},{mg:.3},{mb:.3}", fill.guessed * 100.0, fill.ms);
                    let guess: Vec<u8> = fill.rgba.as_chunks::<4>().0.iter().flat_map(|c| [c[2], c[1], c[0], 255]).collect();
                    std::fs::write(dir.join(format!("{name}-guess.bmp")), crate::pipeline::bmp(&guess, WIDTH as usize * 4, WIDTH, HEIGHT))?;
                    let alpha: Vec<u8> = fill.rgba.as_chunks::<4>().0.iter().flat_map(|c| [c[3]; 4]).collect();
                    std::fs::write(dir.join(format!("{name}-guess-alpha.bmp")), crate::pipeline::bmp(&alpha, WIDTH as usize * 4, WIDTH, HEIGHT))?;
                    compositor.set_fill(&fill);
                }
                Some(Ok(None)) => println!("{name}: nothing to guess"),
                Some(Err(e)) => println!("{name}: guess failed: {e}"),
                None => println!("{name}: no plate copy came back"),
            }
        }
        let mut program = Vec::new();
        let (gain, odd) = (compositor.fill_gain(), compositor.fill_odd());
        compositor.read_program(|bgra, stride| {
            if recorder.is_some() {
                program = crate::record::sample(bgra, stride, WIDTH as usize, HEIGHT as usize);
            }
            if seq >= leave_at && gone_at.is_none() {
                leaving.push(half(bgra, stride));
            }
            if return_at.is_some_and(|r| seq >= r) && visible_at.is_none_or(|v| seq <= v) {
                returning.push(half(bgra, stride));
            }
            if status.ends_with("gone") {
                let cx = cx.unwrap_or(640.0);
                gap.add(room, light, nudge, bgra, stride, cx, last_gone.as_deref());
                if last_gone.is_none() {
                    let _ = std::fs::write(dir.join(format!("{name}-gone.bmp")), crate::pipeline::bmp(bgra, stride, WIDTH, HEIGHT));
                    if step_out.is_some() {
                        let [r, g, b] = gain;
                        println!("{name}: when gone, gain {r:.3},{g:.3},{b:.3}, {:.1}% of the wall around changed", odd * 100.0);
                        // The room as the camera sees it now, and where the person was, for seam_truth.
                        let truth = picture(room, None, time, seq, light, nudge);
                        let _ = std::fs::write(dir.join(format!("{name}-truth.bmp")), crate::pipeline::bmp(&truth.data, truth.stride(), WIDTH, HEIGHT));
                        let known: Vec<u8> = (0..HEIGHT as usize * WIDTH as usize).flat_map(|i| [if person_at((i % WIDTH as usize) as f32 + 0.5, (i / WIDTH as usize) as f32 + 0.5, cx, 0.0) { 0 } else { 255 }; 4]).collect();
                        let _ = std::fs::write(dir.join(format!("{name}-known.bmp")), crate::pipeline::bmp(&known, WIDTH as usize * 4, WIDTH, HEIGHT));
                    }
                }
                last_gone = Some(bgra[..stride * HEIGHT as usize].to_vec());
            }
        });
        if let Some(r) = recorder.as_deref_mut() {
            let mask = PersonMask { width: mask.width, height: mask.height, data: mask.data.clone() };
            let commands = if toggled { vec![Command::Toggle(kind)] } else { Vec::new() };
            r.push(Entry { frame: std::sync::Arc::new(frame), mask: Some(mask), faces, fresh, commands, asks: asked.to_vec(), program });
        }
        if visible_at.is_some_and(|v| seq >= v + 2) || seq > 600 {
            break;
        }
    }
    println!("{name}: ms to draw a frame (median/95th/most): {} with the effect on, {} without", crate::stats::spread(&busy_ms), crate::stats::spread(&quiet_ms));
    let gone_frames = return_at.zip(gone_at).map_or(0, |(r, g)| r - g);
    println!("{name}: left at frame {leave_at}, gone at {gone_at:?}, back at {return_at:?}, visible at {visible_at:?}, {} dark frame(s) skipped", compositor.dark_frames());
    println!("{name}: over {gone_frames} gone frames, {}", gap.report());
    let pick = |frames: &[Vec<u8>], ks: &[usize]| ks.iter().filter_map(|&k| frames.get(k.min(frames.len().saturating_sub(1))).cloned()).collect::<Vec<_>>();
    let n = returning.len();
    std::fs::write(dir.join(format!("{name}-leaving.bmp")), contact(&pick(&leaving, &[2, 5, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44])))?;
    std::fs::write(dir.join(format!("{name}-returning.bmp")), contact(&pick(&returning, &[2, 5, 8, 12, 18, 26])))?;
    let ends = [24, 18, 13, 9, 5, 1].map(|k| n.saturating_sub(k));
    std::fs::write(dir.join(format!("{name}-reforming.bmp")), contact(&pick(&returning, &ends)))?;
    Ok(())
}

/// Only the scenes named in `only`, without the effect's name (such as
/// `photo-warm`), or all of them if it is empty: separate runs can then
/// share the work.
pub fn run(dir: &Path, models: &Path, room: Option<&Path>, kind: Kind, only: &[String], record: Option<&Path>) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(dir)?;
    let room = match room {
        Some(path) => Room::load(path)?,
        None => Room { photo: None },
    };
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))?;
    println!("GPU: {}", adapter.get_info().name);
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))?;
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("GPU error: {e}")));
    if record.is_some() && only.len() != 1 {
        return Err("to record, name one scene with --scenes".into());
    }
    let mut recorder = record.map(|path| Recorder::start(path, true)).transpose()?;
    let wanted = |scene: &str| only.is_empty() || only.iter().any(|o| o == scene);
    let word = kind.word();
    if wanted("ui") {
        // Any picture will do for the camera's.
        let mut compositor = Compositor::new(&device, &queue, WIDTH, HEIGHT);
        let mask = PersonMask { width: MASK.0, height: MASK.1, data: vec![0.0; MASK.0 * MASK.1] };
        let frame = picture(&room, Some(640.0), 0.0, 0, &steady, 0.0);
        let slot = compositor.render(&frame, Some(&mask), true, Look::default(), &Scene::default(), false);
        crate::ui::sheet_of_states(&device, &queue, dir, &compositor.views[slot])?;
    }
    if wanted("sprites") {
        sprite_sheet(&device, &queue, dir);
    }
    // All of them, or one, as in "power-hollow-purple".
    let one = only.iter().find_map(|o| o.strip_prefix("power-"));
    if wanted("powers") || one.is_some() {
        powers_sheets(&device, &queue, &room, dir, one.unwrap_or(""))?;
    }
    for (scene, lead_in) in [("seen", 20), ("unseen", 0)] {
        if wanted(scene) {
            scenario(&device, &queue, &room, dir, kind, &format!("{word}-{scene}"), lead_in, None, false, false, 0, None, recorder.as_mut())?;
        }
    }
    let guessed = [("guessed", false, false, 0), ("warming", true, false, 0), ("moving", false, true, 0), ("starting", false, false, BLACK_START)];
    if guessed.iter().any(|g| wanted(g.0)) {
        let started = std::time::Instant::now();
        let mut inpainter = Inpainter::new(&ModelPaths::in_dir(models), 2)?;
        println!("inpainting model loaded in {:.0} ms", started.elapsed().as_secs_f32() * 1000.0);
        for (scene, warming, moving, black) in guessed {
            if wanted(scene) {
                scenario(&device, &queue, &room, dir, kind, &format!("{word}-{scene}"), 0, Some(&mut inpainter), warming, moving, black, None, recorder.as_mut())?;
            }
        }
    }
    let p = StepOut { photo: true, ..StepOut::PLAIN };
    for (scene, out) in [
        ("out", StepOut::PLAIN),
        ("photo", p),
        ("out-shift", StepOut { shift: SHIFT, ..StepOut::PLAIN }),
        ("photo-shift", StepOut { shift: SHIFT, ..p }),
        ("out-warm", StepOut { warm: true, ..StepOut::PLAIN }),
        ("photo-warm", StepOut { warm: true, ..p }),
        ("photo-warm-shift", StepOut { warm: true, shift: SHIFT, ..p }),
        ("photo-lift", StepOut { lift: true, shift: SHIFT, ..p }),
        ("photo-nudge", StepOut { nudge: NUDGE, ..p }),
        ("photo-forget", StepOut { forget: Forget::Seated, ..p }),
        ("photo-forget-gone", StepOut { forget: Forget::Gone, ..p }),
    ] {
        if wanted(scene) {
            scenario(&device, &queue, &room, dir, kind, &format!("{word}-{scene}"), 0, None, false, false, 0, Some(out), recorder.as_mut())?;
        }
    }
    println!("wrote the sheets to {}", dir.display());
    Ok(())
}
