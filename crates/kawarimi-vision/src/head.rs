//! Where the person's head is, for telling signs made at the forehead and for
//! looking closer for hands: from their face when one is found, else from the
//! top of their outline.

use crate::face::FaceDetection;
use crate::segmentation::PersonMask;

/// A whole-pixel part of an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// A head in image pixels, from about the brows to the chin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadBox {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

/// How far the brows are above the eyes, and the chin below the mouth, as
/// shares of the distance from between the eyes to the mouth.
const BROWS: f32 = 0.35;
const CHIN: f32 = 0.7;

/// How far the forehead reaches above the brows, hairline and all, and below
/// them, short of the eyes: shares of the box's height.
const HAIRLINE: f32 = 0.6;
const UNDER_BROWS: f32 = 0.12;
/// And past the box's sides at the temples, as a share of its width.
const TEMPLE: f32 = 0.08;
/// A head narrower or shorter than this, in pixels, is not to be trusted.
const SMALLEST: f32 = 40.0;

/// How sure the mask must be that a pixel is the person, in their outline.
const SOLID: f32 = 0.5;
/// A head's outline is measured where it is this far below its top, as a
/// share of its width there.
const MEASURE_AT: f32 = 0.6;
/// Widening by more than this at once, half a head or more down, is the
/// shoulders.
const SHOULDERS: f32 = 1.45;

/// How far round the head to search for hands, in head sizes: across and
/// down, and how much of that is above the brows.
const SEARCH: f32 = 3.6;
const SEARCH_ABOVE: f32 = 1.2;
/// The narrowest part of a picture worth searching, in pixels.
const SEARCH_LEAST: u32 = 96;

/// How long a face no longer found stands, in seconds: a hand at the face
/// often hides it.
const REMEMBERED: f64 = 1.5;

impl HeadBox {
    pub fn of_face(face: &FaceDetection) -> Self {
        let eyes_x = (face.left_eye.x + face.right_eye.x) / 2.0;
        let eyes_y = (face.left_eye.y + face.right_eye.y) / 2.0;
        // The distance, not the height: it holds when the head is tipped to a
        // side.
        let drop = (face.mouth.x - eyes_x).hypot(face.mouth.y - eyes_y).max(0.25 * face.height);
        Self { x: face.xmin, y: eyes_y - BROWS * drop, width: face.width, height: (BROWS + 1.0 + CHIN) * drop }
    }

    /// The head going by the top of the person's outline, in a picture of
    /// `frame` pixels, when it can be told.
    pub fn of_silhouette(mask: &PersonMask, frame: (u32, u32)) -> Option<Self> {
        if mask.width == 0 || mask.height == 0 || mask.data.len() < mask.width * mask.height {
            return None;
        }
        let sx = frame.0 as f32 / mask.width as f32;
        let sy = frame.1 as f32 / mask.height as f32;
        // Narrower than this is not a head's top.
        let least = (3 * mask.width).div_ceil(256).max(3);
        // The stretch of the person followed down from their top, as columns
        // from and to, and the row the top is on.
        let mut followed: Option<(usize, usize)> = None;
        let mut top = 0;
        // The widest it has been, and the middle there.
        let (mut widest, mut middle) = (0.0f32, 0.0f32);
        for (row, line) in mask.data.chunks_exact(mask.width).take(mask.height).enumerate() {
            let next = match followed {
                None => stretches(line).filter(|s| s.1 - s.0 >= least).max_by_key(|s| s.1 - s.0),
                Some((from, to)) => stretches(line).filter(|s| s.0 < to && s.1 > from).max_by_key(|s| s.1.min(to) - s.0.max(from)),
            };
            let Some((from, to)) = next else {
                if followed.is_some() {
                    break;
                }
                continue;
            };
            if followed.is_none() {
                top = row;
            }
            followed = next;
            let wide = (to - from) as f32 * sx;
            let deep = (row + 1 - top) as f32 * sy;
            let crown = top as f32 * sy;
            if widest >= SMALLEST && deep > 0.5 * widest && wide > SHOULDERS * widest {
                return Self::under(crown, middle, widest, frame);
            }
            let centre = (from + to) as f32 / 2.0 * sx;
            if wide > widest {
                (widest, middle) = (wide, centre);
            }
            if deep >= MEASURE_AT * wide {
                return Self::under(crown, centre, wide, frame);
            }
        }
        None
    }

    /// The head below a crown at `crown`, centred on `middle`, whose outline
    /// is `wide`.
    fn under(crown: f32, middle: f32, wide: f32, frame: (u32, u32)) -> Option<Self> {
        // Hair and ears make the outline a little wider than the face.
        let head = Self { x: middle - 0.45 * wide, y: crown + 0.5 * wide, width: 0.9 * wide, height: 0.75 * wide };
        (head.plausible() && head.y < frame.1 as f32).then_some(head)
    }

    fn plausible(&self) -> bool {
        self.width >= SMALLEST && self.height >= SMALLEST
    }

    /// Whether a point is on the forehead, with some leeway at the hairline
    /// and the temples.
    pub fn forehead_has(&self, x: f32, y: f32) -> bool {
        let side = TEMPLE * self.width;
        self.plausible()
            && (self.x - side..=self.x + self.width + side).contains(&x)
            && (self.y - HAIRLINE * self.height..=self.y + UNDER_BROWS * self.height).contains(&y)
    }

    /// The part of a picture of `frame` pixels round the head and upper
    /// chest, to search for hands too small to be found in the whole of it.
    pub fn around(&self, frame: (u32, u32)) -> Option<Region> {
        if !self.plausible() {
            return None;
        }
        let side = SEARCH * self.width.max(self.height);
        let left = self.x + self.width / 2.0 - side / 2.0;
        let top = self.y - SEARCH_ABOVE * self.height;
        // Casting to u32 takes anything left of or above the picture to 0.
        let (x, y) = (left as u32, top as u32);
        let right = ((left + side).ceil() as u32).min(frame.0);
        let bottom = ((top + side).ceil() as u32).min(frame.1);
        let (width, height) = (right.saturating_sub(x), bottom.saturating_sub(y));
        (width.min(height) >= SEARCH_LEAST).then_some(Region { x, y, width, height })
    }
}

/// The unbroken stretches of the person along one row of a mask, as columns
/// from and up to.
fn stretches(line: &[f32]) -> impl Iterator<Item = (usize, usize)> {
    let mut at = 0;
    std::iter::from_fn(move || {
        let from = at + line[at..].iter().position(|&v| v > SOLID)?;
        let to = line[from..].iter().position(|&v| v <= SOLID).map_or(line.len(), |n| from + n);
        at = to;
        Some((from, to))
    })
}

/// Keeps track of the head from frame to frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct HeadFinder {
    /// The head from the last face found, and when that was.
    face: Option<(HeadBox, f64)>,
}

impl HeadFinder {
    /// The head on the frame taken at `now`, in seconds: from the largest
    /// face, or one found a moment ago, or else from the person's outline.
    pub fn find(&mut self, faces: &[FaceDetection], mask: Option<&PersonMask>, frame: (u32, u32), now: f64) -> Option<HeadBox> {
        if let Some(face) = faces.iter().max_by(|a, b| (a.width * a.height).total_cmp(&(b.width * b.height))) {
            self.face = Some((HeadBox::of_face(face), now));
        } else if self.face.is_some_and(|(_, seen)| now - seen > REMEMBERED) {
            self.face = None;
        }
        self.face.map(|f| f.0).or_else(|| HeadBox::of_silhouette(mask?, frame))
    }

    /// Whether the head last given came from a face, found then or a moment
    /// before.
    pub fn sees_face(&self) -> bool {
        self.face.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Point;

    const FRAME: (u32, u32) = (1280, 720);

    /// Eyes at 640, 250 and the mouth 70 below.
    fn face(x: f32, width: f32) -> FaceDetection {
        let p = |x: f32, y: f32| Point { x, y };
        FaceDetection {
            score: 1.0,
            xmin: x,
            ymin: 200.0,
            width,
            height: width,
            right_eye: p(605.0, 250.0),
            left_eye: p(675.0, 250.0),
            nose: p(640.0, 285.0),
            mouth: p(640.0, 320.0),
            right_ear: p(560.0, 260.0),
            left_ear: p(720.0, 260.0),
        }
    }

    /// A head 184 by 236 pixels centred on `cx`, 250, on a neck and
    /// shoulders.
    fn outline(cx: f32) -> PersonMask {
        let (width, height) = (256, 144);
        let data = (0..width * height)
            .map(|i| {
                let (x, y) = (((i % width) as f32 + 0.5) * 5.0, ((i / width) as f32 + 0.5) * 5.0);
                let inside = |rx: f32, ry: f32, cy: f32| ((x - cx) / rx).powi(2) + ((y - cy) / ry).powi(2) < 1.0;
                let neck = (x - cx).abs() < 45.0 && (330.0..420.0).contains(&y);
                f32::from(u8::from(inside(92.0, 118.0, 250.0) || neck || inside(250.0, 190.0, 590.0)))
            })
            .collect();
        PersonMask { width, height, data }
    }

    #[test]
    fn a_face_gives_brows_to_chin() {
        let head = HeadBox::of_face(&face(550.0, 180.0));
        assert!((220.0..235.0).contains(&head.y), "{head:?}");
        assert!((355.0..385.0).contains(&(head.y + head.height)), "{head:?}");
        assert_eq!((head.x, head.width), (550.0, 180.0));
    }

    #[test]
    fn an_outline_gives_much_the_same_head() {
        let head = HeadBox::of_silhouette(&outline(400.0), FRAME).unwrap();
        assert!((head.x + head.width / 2.0 - 400.0).abs() < 6.0, "{head:?}");
        assert!((150.0..185.0).contains(&head.width), "{head:?}");
        assert!((205.0..245.0).contains(&head.y) && (340.0..385.0).contains(&(head.y + head.height)), "{head:?}");
    }

    #[test]
    fn no_outline_no_head() {
        let empty = PersonMask { width: 256, height: 144, data: vec![0.0; 256 * 144] };
        assert_eq!(HeadBox::of_silhouette(&empty, FRAME), None);
        assert_eq!(HeadBox::of_silhouette(&PersonMask::default(), FRAME), None);
        let mut speck = empty;
        for y in 10..14 {
            speck.data[y * 256 + 100..y * 256 + 104].fill(1.0);
        }
        assert_eq!(HeadBox::of_silhouette(&speck, FRAME), None);
    }

    #[test]
    fn the_forehead_is_above_the_eyes() {
        let head = HeadBox::of_face(&face(550.0, 180.0));
        for (x, y) in [(640.0, 210.0), (640.0, 160.0), (560.0, 220.0), (725.0, 220.0)] {
            assert!(head.forehead_has(x, y), "{x}, {y}");
        }
        for (x, y) in [(640.0, 285.0), (640.0, 320.0), (640.0, 100.0), (500.0, 210.0), (780.0, 210.0), (640.0, 500.0)] {
            assert!(!head.forehead_has(x, y), "{x}, {y}");
        }
        let tiny = HeadBox { x: 100.0, y: 100.0, width: 20.0, height: 16.0 };
        assert!(!tiny.forehead_has(110.0, 95.0));
        assert_eq!(tiny.around(FRAME), None);
    }

    #[test]
    fn the_part_to_search_is_inside_the_picture_and_holds_the_head() {
        let head = HeadBox::of_face(&face(550.0, 180.0));
        let part = head.around(FRAME).unwrap();
        assert!(part.x + part.width <= FRAME.0 && part.y + part.height <= FRAME.1, "{part:?}");
        assert!((part.x as f32) < head.x && (part.x + part.width) as f32 > head.x + head.width);
        // Down to the chest.
        assert!((part.y + part.height) as f32 > head.y + 2.5 * head.height);
        let corner = HeadBox { x: -30.0, y: 10.0, width: 100.0, height: 90.0 }.around(FRAME).unwrap();
        assert_eq!((corner.x, corner.y), (0, 0));
        assert_eq!(HeadBox { x: 3000.0, ..head }.around(FRAME), None);
    }

    #[test]
    fn a_hidden_face_is_remembered_a_while_then_the_outline_serves() {
        let mut finder = HeadFinder::default();
        assert_eq!(finder.find(&[], None, FRAME, 0.0), None);
        assert!(!finder.sees_face());
        // The nearer of two.
        let faces = [face(100.0, 60.0), face(550.0, 180.0)];
        let head = finder.find(&faces, None, FRAME, 1.0).unwrap();
        assert_eq!(head, HeadBox::of_face(&faces[1]));
        let mask = outline(400.0);
        assert_eq!(finder.find(&[], Some(&mask), FRAME, 2.0), Some(head));
        assert!(finder.sees_face());
        assert_eq!(finder.find(&[], Some(&mask), FRAME, 3.0), HeadBox::of_silhouette(&mask, FRAME));
        assert!(!finder.sees_face());
    }
}
