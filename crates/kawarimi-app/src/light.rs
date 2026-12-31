//! The light that glowing things throw: a ball of energy, a bolt, a blast or
//! the aura lights the person and the room in its colour. Without that they
//! look stuck on top of the picture.

use kawarimi_vision::PersonMask;

use crate::effects::{GLOW_BLUE, ORB_THUNDER, ORB_WAVE, SPRITE_BEAM, SPRITE_BOLT, SPRITE_GLINT, SPRITE_HEART, SPRITE_HOLLOW, SPRITE_LAPSE, SPRITE_MANDALA, SPRITE_ORB, SPRITE_SPIRIT, Sprite};

/// The most lights in one frame; the strongest are kept.
pub const LIGHTS: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Light {
    /// In height units: x runs 0..aspect, y 0..1 downwards.
    pub at: [f32; 2],
    /// How far it reaches, in height units.
    pub reach: f32,
    /// Linear colour, times its strength.
    pub colour: [f32; 3],
    /// How much the rest of the picture darkens for it, 0..1, as when a
    /// camera meets something bright: on a pale wall little else shows light.
    pub dims: f32,
}

impl Light {
    fn strength(&self) -> f32 {
        self.reach * self.colour.iter().sum::<f32>()
    }
}

fn times(colour: [f32; 3], k: f32) -> [f32; 3] {
    colour.map(|c| c * k)
}

/// The light a sprite throws, if it is one that glows.
fn of(s: &Sprite) -> Option<Light> {
    let (colour, reach, dims) = if s.kind == SPRITE_ORB {
        if s.extra[0] == ORB_THUNDER {
            // Lightning's light is never steady.
            let flicker = 0.65 + 0.7 * ((s.phase * 14.0).floor() * 12.9898).sin().abs();
            (times([0.5, 0.45, 1.4], flicker), s.size * 6.0, 0.12)
        } else if s.extra[0] == ORB_WAVE {
            ([0.25, 0.75, 1.6], s.size * 4.5, 0.14)
        } else {
            ([0.2, 0.65, 1.5], s.size * 4.5, 0.12)
        }
    } else if s.kind == SPRITE_BEAM {
        // Swells and dies with the blast.
        let age = s.extra[0];
        let k = (age / 0.12).clamp(0.0, 1.0) * ((1.0 - age) / 0.34).clamp(0.0, 1.0);
        (times([0.35, 0.95, 1.9], k), 1.5, 0.55 * k)
    } else if s.kind == SPRITE_LAPSE {
        // In a dark room, so stronger than most.
        (if s.extra[0] > 0.5 { [4.6, 0.4, 0.25] } else { [0.3, 1.5, 4.8] }, s.size * 3.4, 0.0)
    } else if s.kind == SPRITE_HOLLOW {
        (times([3.4, 0.7, 6.0], 1.0 - s.extra[1]), (s.size * 3.2).min(2.0), 0.0)
    } else if s.kind == SPRITE_SPIRIT {
        ([0.4, 1.7, 3.6], s.size * 3.6, 0.0)
    } else if s.kind == SPRITE_GLINT && s.extra[0] <= GLOW_BLUE && s.size > 0.1 {
        ([0.5, 0.5, 1.0], s.size * 2.0, 0.0)
    } else if s.kind == SPRITE_BOLT {
        (times([0.8, 0.9, 1.6], s.extra[1].clamp(0.0, 1.0)), s.size * 1.5, 0.12)
    } else if s.kind == SPRITE_MANDALA {
        (times([1.3, 0.55, 0.1], s.extra[0]), s.size * 1.9, 0.1)
    } else if s.kind == SPRITE_HEART {
        (times([0.9, 0.16, 0.4], s.extra[0]), s.size * 3.0, 0.03 * s.extra[0])
    } else {
        return None;
    };
    let light = Light { at: s.pos, reach, colour: times(colour, s.alpha), dims: dims * s.alpha };
    (light.strength() > 0.01).then_some(light)
}

/// The gold light of the aura, `aura` strong, from the middle of the person.
fn of_aura(aura: f32, mask: &PersonMask, aspect: f32) -> Option<Light> {
    let (mut x, mut y, mut n) = (0.0, 0.0, 0u32);
    for (i, _) in mask.data.iter().enumerate().step_by(7).filter(|&(_, &v)| v > 0.5) {
        x += (i % mask.width) as f32;
        y += (i / mask.width) as f32;
        n += 1;
    }
    (aura > 0.0 && n > 0).then(|| {
        let at = [x / n as f32 / mask.width as f32 * aspect, y / n as f32 / mask.height as f32];
        Light { at, reach: 1.0, colour: times([0.9, 0.55, 0.12], aura), dims: 0.2 * aura }
    })
}

/// A frame's lights, strongest first.
pub fn lights(sprites: &[Sprite], aura: f32, mask: Option<&PersonMask>, aspect: f32) -> [Light; LIGHTS] {
    let mut all: Vec<Light> = sprites.iter().filter_map(of).collect();
    all.extend(mask.and_then(|m| of_aura(aura, m, aspect)));
    all.sort_by(|a, b| b.strength().total_cmp(&a.strength()));
    std::array::from_fn(|i| all.get(i).copied().unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::ORB_SPHERE;

    #[test]
    fn what_glows_throws_light_where_it_is() {
        let orb = Sprite { pos: [0.4, 0.6], size: 0.1, alpha: 1.0, kind: SPRITE_ORB, extra: [ORB_SPHERE, 0.0], ..Sprite::default() };
        let found = lights(&[orb], 0.0, None, 16.0 / 9.0);
        assert_eq!(found[0].at, [0.4, 0.6]);
        assert!(found[0].colour[2] > found[0].colour[0], "blue");
        assert_eq!(found[1], Light::default());
        // Gone with the sprite.
        assert_eq!(lights(&[Sprite { alpha: 0.0, ..orb }], 0.0, None, 1.0), [Light::default(); LIGHTS]);
    }

    #[test]
    fn the_aura_lights_from_the_person() {
        let mut data = vec![0.0; 100 * 100];
        for y in 40..80 {
            data[y * 100 + 20..y * 100 + 40].fill(1.0);
        }
        let mask = PersonMask { width: 100, height: 100, data };
        let l = lights(&[], 1.0, Some(&mask), 2.0)[0];
        assert!((l.at[0] - 0.6).abs() < 0.05 && (l.at[1] - 0.6).abs() < 0.05, "{:?}", l.at);
        assert!(l.colour[0] > l.colour[2], "gold");
    }
}
