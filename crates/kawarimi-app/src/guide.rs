//! Drawings of the hand signs, for the notes above the dock's moves: the
//! made-up hands of [`poses`], drawn flat, as the user sees their own in the
//! mirrored preview.

use std::f32::consts::PI;

use eframe::egui::{Color32, Painter, Pos2, Rect, Shape, Stroke, Vec2, pos2, vec2};
use kawarimi_vision::Hand;

use crate::effects::Kind;
use crate::poses::{self, Held, Pose};
use crate::powers::Power;

/// One picture of a sign.
#[derive(Default)]
pub struct Step {
    hands: Vec<Hand>,
    /// Where their head is, for a sign made at it.
    head: Option<[f32; 2]>,
    /// The hands go toward each other from here.
    inward: bool,
    /// What gathers over the hand, and how big it is.
    ball: Option<([f32; 2], f32)>,
}

/// How long a palm is in these drawings, before they are fitted.
const PALM: f32 = 100.0;

fn one(pose: Pose, x: f32, held: impl FnOnce(Held) -> Held) -> Hand {
    poses::hand(pose, held(Held::at([x, 0.0], PALM)))
}

/// Two hands as each other's mirror image, their wrists `apart` from the
/// middle and turned in by `turn`.
fn both(pose: Pose, apart: f32, turn: f32) -> Step {
    let hands = [(-1.0, false), (1.0, true)].map(|(side, flipped)| one(pose, side * apart, |h| Held { flipped, turn: -side * turn, ..h }));
    Step { hands: hands.into(), ..Step::default() }
}

fn single(pose: Pose, held: impl FnOnce(Held) -> Held) -> Step {
    Step { hands: vec![one(pose, 0.0, held)], ..Step::default() }
}

/// An open hand held out level, palm up: seen from just above it.
fn laid_flat() -> Step {
    let mut hand = one(Pose::Open, 0.0, |h| Held { turn: PI / 2.0, ..h });
    for p in &mut hand.landmarks {
        p.y *= 0.45;
    }
    Step { hands: vec![hand], ..Step::default() }
}

/// A power's gesture, a picture for each part of it.
pub fn power(power: Power) -> Vec<Step> {
    match power {
        Power::Sphere => vec![Step { ball: Some(([85.0, -95.0], 52.0)), ..laid_flat() }],
        Power::Thunder => vec![single(Pose::Open, |h| Held { turn: PI, ..h })],
        Power::Wave => vec![both(Pose::Cup, 32.0, -1.0), Step { hands: both(Pose::Open, 105.0, 0.0).hands, ..Step::default() }],
        Power::Aura => vec![both(Pose::Fist, 130.0, 0.0)],
        Power::Purple => vec![Step { inward: true, ..both(Pose::Ok, 190.0, 0.0) }, both(Pose::Ok, 85.0, 0.0)],
        Power::Gun => [Pose::Gun, Pose::Fired].map(|pose| single(pose, |h| Held { turn: 1.4, flipped: true, ..h })).into(),
        Power::Shield => vec![single(Pose::Horns, |h| h)],
        Power::Hearts => vec![both(Pose::Heart, 122.0, 0.0)],
    }
}

/// The sign for an effect, if it has one.
pub fn effect(kind: Kind) -> Vec<Step> {
    match kind {
        Kind::Sweep => vec![Step { head: Some([118.0, -125.0]), ..single(Pose::TwoUp, |h| Held { turn: 0.35, ..h }) }],
        Kind::Crows => vec![both(Pose::TwoUp, 62.0, 0.0)],
        _ => Vec::new(),
    }
}

/// How the drawings are coloured: the hands, and what they lie on.
#[derive(Clone, Copy)]
pub struct Ink {
    pub hand: Color32,
    pub paper: Color32,
    pub mark: Color32,
}

/// How big their head is, across and down, against a palm.
const HEAD: Vec2 = vec2(92.0, 122.0);

impl Step {
    /// What it covers, before it is fitted.
    fn bounds(&self) -> Rect {
        let mut all = Rect::NOTHING;
        for p in self.hands.iter().flat_map(|h| &h.landmarks) {
            all.extend_with(pos2(p.x, p.y));
        }
        // A finger is about this thick on either side of its bones.
        all = all.expand(PALM * 0.14);
        if let Some([x, y]) = self.head {
            all = all.union(Rect::from_center_size(pos2(x, y), HEAD * 2.0));
        }
        if let Some(([x, y], radius)) = self.ball {
            all = all.union(Rect::from_center_size(pos2(x, y), Vec2::splat(2.0 * radius)));
        }
        all
    }

    /// How wide it is, drawn `high`.
    fn width(&self, high: f32) -> f32 {
        let size = self.bounds().size();
        size.x * high / size.y
    }

    fn draw(&self, p: &Painter, rect: Rect, ink: Ink) {
        let from = self.bounds();
        let scale = (rect.width() / from.width()).min(rect.height() / from.height());
        // As in a mirror.
        let at = |x: f32, y: f32| rect.center() + vec2(from.center().x - x, y - from.center().y) * scale;
        if let Some([x, y]) = self.head {
            p.add(Shape::ellipse_filled(at(x, y), HEAD * scale, ink.hand.gamma_multiply(0.28)));
        }
        for hand in &self.hands {
            draw_hand(p, &hand.landmarks.map(|l| (at(l.x, l.y), l.z)), PALM * scale, ink);
        }
        if let Some(([x, y], radius)) = self.ball {
            p.circle_filled(at(x, y), radius * scale, ink.mark);
        }
        if self.inward {
            // Between the hands, one arrow from each.
            let y = rect.center().y;
            for side in [-1.0, 1.0] {
                let tip = pos2(rect.center().x + side * 3.0, y);
                arrow(p, tip + vec2(side * 11.0, 0.0), tip, ink.mark);
            }
        }
    }
}

/// Bones as a round-ended line.
fn limb(p: &Painter, points: &[Pos2], wide: f32, color: Color32) {
    for ends in points.windows(2) {
        p.line_segment([ends[0], ends[1]], Stroke::new(wide, color));
    }
    for &at in points {
        p.circle_filled(at, wide / 2.0, color);
    }
}

/// The palm, then the fingers over it, the nearest last, each with a gap
/// round it so that folded ones show.
fn draw_hand(p: &Painter, at: &[(Pos2, f32); 21], palm: f32, ink: Ink) {
    let wide = palm * 0.25;
    let gap = (palm * 0.055).max(1.0);
    // Broader at the wrist than the one point there.
    let across = (at[9].0 - at[0].0).normalized().rot90() * wide * 0.55;
    let thumb_side = if across.dot(at[1].0 - at[0].0) > 0.0 { 1.0 } else { -1.0 };
    let mut round = vec![at[0].0 - across * thumb_side, at[0].0 + across * thumb_side];
    round.extend([1, 5, 9, 13, 17].map(|i| at[i].0));
    let middle = (round.iter().fold(Vec2::ZERO, |sum, e| sum + e.to_vec2()) / round.len() as f32).to_pos2();
    round.push(round[0]);
    for side in round.windows(2) {
        // Triangles from the middle, as the outline may turn inward, and a
        // line over the seam between each and the next.
        p.add(Shape::convex_polygon(vec![middle, side[0], side[1]], ink.hand, Stroke::NONE));
        p.line_segment([middle, side[0]], Stroke::new(wide * 0.5, ink.hand));
    }
    limb(p, &round, wide, ink.hand);

    let mut fingers = [1, 5, 9, 13, 17];
    let depth = |from: usize| (from..from + 4).map(|i| at[i].1).sum::<f32>();
    fingers.sort_by(|&a, &b| depth(b).total_cmp(&depth(a)));
    for from in fingers {
        let bones: Vec<Pos2> = (from..from + 4).map(|i| at[i].0).collect();
        // The gap starts past the knuckle: there the finger joins the palm.
        limb(p, &bones[1..], wide + 2.0 * gap, ink.paper);
        limb(p, &bones, wide, ink.hand);
    }
}

fn arrow(p: &Painter, from: Pos2, to: Pos2, color: Color32) {
    let along = (to - from).normalized();
    let stroke = Stroke::new(2.0, color);
    p.line_segment([from, to], stroke);
    for side in [-1.0, 1.0] {
        p.line_segment([to, to - along * 5.0 + along.rot90() * 4.0 * side], stroke);
    }
}

/// The room between two steps, with an arrow in it.
const BETWEEN: f32 = 34.0;

/// Draws the steps side by side in the middle of `rect`.
pub fn draw(p: &Painter, steps: &[Step], rect: Rect, ink: Ink) {
    let gaps = BETWEEN * steps.len().saturating_sub(1) as f32;
    let wide: Vec<f32> = steps.iter().map(|s| s.width(rect.height())).collect();
    let shrink = ((rect.width() - gaps) / wide.iter().sum::<f32>()).min(1.0);
    let mut x = rect.center().x - (wide.iter().sum::<f32>() * shrink + gaps) / 2.0;
    for (i, (step, wide)) in steps.iter().zip(wide).enumerate() {
        if i > 0 {
            let y = rect.center().y;
            arrow(p, pos2(x + 9.0, y), pos2(x + BETWEEN - 9.0, y), ink.mark);
            x += BETWEEN;
        }
        step.draw(p, Rect::from_min_size(pos2(x, rect.top()), vec2(wide * shrink, rect.height())), ink);
        x += wide * shrink;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_power_has_a_drawing() {
        for p in Power::ALL {
            let steps = power(p);
            assert!((1..=2).contains(&steps.len()), "{p:?}");
            assert!(steps.iter().all(|s| s.width(60.0) > 15.0 && s.width(60.0) < 220.0), "{p:?}");
        }
    }

    /// What is drawn for the signs told by a network is what it takes for them.
    #[test]
    fn the_drawn_signs_read_as_themselves() {
        for (p, label) in [(Power::Purple, "OK sign"), (Power::Shield, "Horns")] {
            for hand in power(p).iter().flat_map(|s| &s.hands) {
                assert_eq!(crate::powers::reading(hand), label);
            }
        }
    }
}
