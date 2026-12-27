//! A test pattern that survives scaling: coloured corners show colour order
//! and flips, and two rows of black/white cells carry a frame number and the
//! time the frame was sent.

// Each example uses half of this module.
#![allow(dead_code)]

/// Pixel colours as (blue, green, red).
pub const CORNERS: [(&str, [u8; 3]); 4] =
    [("red", [0, 0, 255]), ("green", [0, 255, 0]), ("blue", [255, 0, 0]), ("white", [255, 255, 255])];
const CELLS: usize = 32;

/// Where a corner square sits: top-left, top-right, bottom-left, bottom-right.
fn corner_rect(i: usize, w: usize, h: usize) -> (usize, usize, usize) {
    let s = h / 5;
    let x = if i.is_multiple_of(2) { 0 } else { w - s };
    let y = if i < 2 { 0 } else { h - s };
    (x, y, s)
}

/// The cell for bit `bit` of row `row`, as (x0, x1, y0, y1).
fn cell(row: usize, bit: usize, w: usize, h: usize) -> (usize, usize, usize, usize) {
    let (x0, x1) = (w * 15 / 100, w * 85 / 100);
    let cw = (x1 - x0) / CELLS;
    let y0 = if row == 0 { h * 35 / 100 } else { h * 55 / 100 };
    (x0 + bit * cw, x0 + (bit + 1) * cw, y0, y0 + h / 10)
}

/// Draws the pattern into a BGRA buffer of `w` by `h`, rows packed.
pub fn draw(buf: &mut [u8], w: usize, h: usize, words: [u32; 2]) {
    for px in buf.as_chunks_mut::<4>().0 {
        *px = [96, 96, 96, 255];
    }
    let mut fill = |x0: usize, x1: usize, y0: usize, y1: usize, bgr: [u8; 3]| {
        for y in y0..y1 {
            for x in x0..x1 {
                buf[(y * w + x) * 4..][..3].copy_from_slice(&bgr);
            }
        }
    };
    for (i, (_, bgr)) in CORNERS.iter().enumerate() {
        let (x, y, s) = corner_rect(i, w, h);
        fill(x, x + s, y, y + s, *bgr);
    }
    for (row, word) in words.iter().enumerate() {
        for bit in 0..CELLS {
            let (x0, x1, y0, y1) = cell(row, bit, w, h);
            let v = if word >> (CELLS - 1 - bit) & 1 == 1 { 255 } else { 0 };
            fill(x0, x1, y0, y1, [v; 3]);
        }
    }
}

/// What a received frame shows.
pub struct Decoded {
    /// The colour name seen in each corner (top-left, top-right, bottom-left,
    /// bottom-right).
    pub corners: [&'static str; 4],
    pub words: [u32; 2],
}

impl Decoded {
    pub fn is_pattern(&self) -> bool {
        let mut seen = self.corners;
        seen.sort();
        let mut want = CORNERS.map(|(n, _)| n);
        want.sort();
        seen == want
    }
}

/// Reads the pattern back from a BGRA frame of any size.
pub fn decode(data: &[u8], w: usize, h: usize, stride: usize) -> Decoded {
    let at = |x: usize, y: usize| -> [u8; 3] {
        let i = y * stride + x * 4;
        [data[i], data[i + 1], data[i + 2]]
    };
    let name = |bgr: [u8; 3]| -> &'static str {
        let hi = bgr.map(|c| c > 160);
        match hi {
            [false, false, true] => "red",
            [false, true, false] => "green",
            [true, false, false] => "blue",
            [true, true, true] => "white",
            _ => "other",
        }
    };
    let corners = std::array::from_fn(|i| {
        let (x, y, s) = corner_rect(i, w, h);
        name(at(x + s / 2, y + s / 2))
    });
    let words = std::array::from_fn(|row| {
        (0..CELLS).fold(0u32, |word, bit| {
            let (x0, x1, y0, y1) = cell(row, bit, w, h);
            let [b, g, r] = at((x0 + x1) / 2, (y0 + y1) / 2);
            let on = (b as u32 + g as u32 + r as u32) / 3 > 128;
            word << 1 | on as u32
        })
    });
    Decoded { corners, words }
}

/// Microseconds on the host clock, wrapped to 32 bits.
pub fn now_us() -> u32 {
    (kawarimi_camera::now() * 1e6) as u64 as u32
}
