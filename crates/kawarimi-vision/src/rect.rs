//! Rotated rectangles in image pixels, and the ROI rules MediaPipe's hand graph uses.

use crate::{Landmark, Point, normalize_radians};

/// A rectangle centred on (`cx`, `cy`) and turned clockwise by `angle` radians.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RotatedRect {
    pub cx: f32,
    pub cy: f32,
    pub width: f32,
    pub height: f32,
    pub angle: f32,
}

impl RotatedRect {
    /// Maps a point given in the rectangle's own frame, as fractions of its size
    /// from its top-left corner (0..1), to image pixels.
    #[inline]
    pub fn to_image(&self, u: f32, v: f32) -> Point {
        let (s, c) = self.angle.sin_cos();
        let dx = (u - 0.5) * self.width;
        let dy = (v - 0.5) * self.height;
        Point::new(self.cx + c * dx - s * dy, self.cy + s * dx + c * dy)
    }

    /// The four corners: top-left, top-right, bottom-right, bottom-left.
    pub fn corners(&self) -> [Point; 4] {
        [self.to_image(0.0, 0.0), self.to_image(1.0, 0.0), self.to_image(1.0, 1.0), self.to_image(0.0, 1.0)]
    }

    /// Axis-aligned bounds as (min_x, min_y, max_x, max_y).
    pub fn bounds(&self) -> (f32, f32, f32, f32) {
        let c = self.corners();
        let mut b = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for p in c {
            b.0 = b.0.min(p.x);
            b.1 = b.1.min(p.y);
            b.2 = b.2.max(p.x);
            b.3 = b.3.max(p.y);
        }
        b
    }

    /// Moves the centre by a fraction of the size along the rectangle's own axes,
    /// makes it square on its longer side, then scales it.
    pub fn shift_square_scale(&self, shift_x: f32, shift_y: f32, scale: f32) -> RotatedRect {
        let (s, c) = self.angle.sin_cos();
        let dx = self.width * shift_x;
        let dy = self.height * shift_y;
        let side = self.width.max(self.height) * scale;
        RotatedRect {
            cx: self.cx + c * dx - s * dy,
            cy: self.cy + s * dx + c * dy,
            width: side,
            height: side,
            angle: self.angle,
        }
    }
}

/// Intersection over union of two axis-aligned boxes given as (min_x, min_y, max_x, max_y).
pub fn iou(a: (f32, f32, f32, f32), b: (f32, f32, f32, f32)) -> f32 {
    let iw = (a.2.min(b.2) - a.0.max(b.0)).max(0.0);
    let ih = (a.3.min(b.3) - a.1.max(b.1)).max(0.0);
    let inter = iw * ih;
    let union = (a.2 - a.0) * (a.3 - a.1) + (b.2 - b.0) * (b.3 - b.1) - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

/// Angle that turns the line from `from` to `to` so it points straight up.
pub fn upright_rotation(from: Point, to: Point) -> f32 {
    normalize_radians(std::f32::consts::FRAC_PI_2 - (-(to.y - from.y)).atan2(to.x - from.x))
}

/// Landmarks MediaPipe uses to frame a hand: wrist, thumb base, and the two
/// lowest joints of each finger.
const HAND_ROI_LANDMARKS: [usize; 12] = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18];

/// The rectangle to crop next frame for a hand whose landmarks are known.
pub fn hand_roi_from_landmarks(lm: &[Landmark; 21]) -> RotatedRect {
    let p = |i: usize| Point::new(lm[i].x, lm[i].y);
    let knuckles = Point::new((p(5).x + p(13).x) / 2.0, (p(5).y + p(13).y) / 2.0);
    let palm_top = Point::new((knuckles.x + p(9).x) / 2.0, (knuckles.y + p(9).y) / 2.0);
    let angle = upright_rotation(p(0), palm_top);

    let (mut min_x, mut min_y, mut max_x, mut max_y) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for &i in &HAND_ROI_LANDMARKS {
        min_x = min_x.min(lm[i].x);
        min_y = min_y.min(lm[i].y);
        max_x = max_x.max(lm[i].x);
        max_y = max_y.max(lm[i].y);
    }
    let ax = (min_x + max_x) / 2.0;
    let ay = (min_y + max_y) / 2.0;

    // Bounds of the points in a frame turned back by `angle`.
    let (s, c) = (-angle).sin_cos();
    let (mut pmin_x, mut pmin_y, mut pmax_x, mut pmax_y) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for &i in &HAND_ROI_LANDMARKS {
        let ox = lm[i].x - ax;
        let oy = lm[i].y - ay;
        let px = ox * c - oy * s;
        let py = ox * s + oy * c;
        pmin_x = pmin_x.min(px);
        pmin_y = pmin_y.min(py);
        pmax_x = pmax_x.max(px);
        pmax_y = pmax_y.max(py);
    }
    let pcx = (pmin_x + pmax_x) / 2.0;
    let pcy = (pmin_y + pmax_y) / 2.0;
    let (s, c) = angle.sin_cos();
    let tight = RotatedRect {
        cx: pcx * c - pcy * s + ax,
        cy: pcx * s + pcy * c + ay,
        width: pmax_x - pmin_x,
        height: pmax_y - pmin_y,
        angle,
    };
    tight.shift_square_scale(0.0, -0.1, 2.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corners_follow_rotation() {
        let r = RotatedRect { cx: 10.0, cy: 20.0, width: 4.0, height: 2.0, angle: std::f32::consts::FRAC_PI_2 };
        // Turned a quarter clockwise on screen, the top-left corner ends up top-right.
        let tl = r.to_image(0.0, 0.0);
        assert!((tl.x - 11.0).abs() < 1e-5 && (tl.y - 18.0).abs() < 1e-5, "{tl:?}");
    }

    #[test]
    fn upright_hand_has_no_rotation() {
        assert!(upright_rotation(Point::new(0.0, 10.0), Point::new(0.0, 0.0)).abs() < 1e-6);
        // For a hand pointing right, the crop's "up" must turn a quarter clockwise.
        let a = upright_rotation(Point::new(0.0, 0.0), Point::new(10.0, 0.0));
        assert!((a - std::f32::consts::FRAC_PI_2).abs() < 1e-6, "{a}");
    }

    #[test]
    fn iou_basics() {
        assert!((iou((0., 0., 2., 2.), (1., 0., 3., 2.)) - 1.0 / 3.0).abs() < 1e-6);
        assert_eq!(iou((0., 0., 1., 1.), (2., 2., 3., 3.)), 0.0);
    }
}
