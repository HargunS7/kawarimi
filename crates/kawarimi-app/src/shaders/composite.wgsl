// The background plate and the output picture. Needs common.wgsl and
// noise.wgsl before it, and moves.wgsl after it.
//
// The plate remembers what is behind the person: each frame, the camera is
// blended into it where no one is. It stores premultiplied colour with how
// much has been seen in alpha, and its mip levels fill holes (parts never
// seen) with the average of what is around them, unless there is a guess.

@group(1) @binding(0) var plate_tex: texture_2d<f32>;
// A guess at the background the plate has not seen, from an inpainting
// model. Its alpha is how much it replaces the plate: 0 where there is no
// guess, and everywhere until there is one.
@group(1) @binding(1) var fill_tex: texture_2d<f32>;
// How much brighter the background is, per channel, than when the guess
// was made, coarse and smooth: the guess is multiplied by it.
@group(1) @binding(2) var light_tex: texture_2d<f32>;
// What each level of a background photo has become, per channel: 256 levels
// on the sRGB scale across, linear values.
@group(1) @binding(3) var tone_tex: texture_2d<f32>;
// How much brighter the camera is than the guess just outside the person,
// at a quarter of the picture's size, filled in under the person from
// around them: premultiplied by how sure it is, which is alpha. Its mip
// levels fill in further. Only fs_composite reads it.
@group(2) @binding(0) var seam_tex: texture_2d<f32>;

// The light this pixel gives, on top of its colour: see finish.wgsl.
var<private> glow: vec3<f32>;

// The light that looks like `c` in the dark.
fn emit(c: vec3<f32>) -> vec3<f32> {
    return -log(max(1.0 - c, vec3<f32>(0.03)));
}

fn mask_at(uv: vec2<f32>) -> f32 {
    return textureSampleLevel(mask_tex, linear_sampler, uv, 0.0).r;
}

// The person mask grown by `radius` (in height units), to cover the edges
// the segmentation misses, such as hair.
fn grown_mask(uv: vec2<f32>, radius: f32) -> f32 {
    let r = vec2<f32>(radius / params.aspect, radius);
    var m = mask_at(uv);
    for (var i = 0; i < 8; i++) {
        let a = f32(i) * 0.7853982;
        let o = vec2<f32>(cos(a), sin(a)) * r;
        m = max(m, max(mask_at(uv + o), mask_at(uv + o * 0.5)));
    }
    return m;
}

// Where the person is, with a margin for what the mask misses: where the
// picture shows what is behind them, as much as they are gone.
fn region_at(uv: vec2<f32>) -> f32 {
    return smoothstep(0.08, 0.4, grown_mask(uv, 0.03));
}

// Blends the camera into the plate where no one is. The pipeline blends
// colour with SrcAlpha/OneMinusSrcAlpha and alpha with One/OneMinusSrcAlpha,
// which keeps the plate premultiplied.
@fragment
fn fs_plate(in: VsOut) -> @location(0) vec4<f32> {
    let camera = textureSampleLevel(camera_tex, linear_sampler, in.uv, 0.0).rgb;
    let someone = smoothstep(0.04, 0.25, grown_mask(in.uv, 0.045));
    return vec4<f32>(camera, params.plate_rate * (1.0 - someone));
}

// Makes one plate mip level from the one above it (bound as plate_tex).
@fragment
fn fs_down(in: VsOut) -> @location(0) vec4<f32> {
    return textureSampleLevel(plate_tex, linear_sampler, in.uv, 0.0);
}

// The guess at `uv` in the light of now, as the coarse light grid tells it;
// a photo in the tones of now too.
fn guess_at(uv: vec2<f32>) -> vec4<f32> {
    var guess = textureSampleLevel(fill_tex, linear_sampler, uv, 0.0);
    if params.photo > 0.5 {
        let low = guess.rgb * 12.92;
        let high = 1.055 * pow(max(guess.rgb, vec3<f32>(1e-6)), vec3<f32>(1.0 / 2.4)) - 0.055;
        let s = (select(high, low, guess.rgb <= vec3<f32>(0.0031308)) * 255.0 + 0.5) / 256.0;
        guess = vec4<f32>(
            textureSampleLevel(tone_tex, linear_sampler, vec2<f32>(s.r, 0.5), 0.0).r,
            textureSampleLevel(tone_tex, linear_sampler, vec2<f32>(s.g, 0.5), 0.0).g,
            textureSampleLevel(tone_tex, linear_sampler, vec2<f32>(s.b, 0.5), 0.0).b,
            guess.a,
        );
    }
    return vec4<f32>(guess.rgb * textureSampleLevel(light_tex, linear_sampler, uv, 0.0).rgb, guess.a);
}

// Seam blocks whose camera differs from the guess by more than the first
// (as a log, in any channel) count less, down to not at all past the second:
// a dark door the camera brightened many times over, or hair the mask missed,
// is not how the light changed.
const SEAM_ODD: vec2<f32> = vec2<f32>(0.3, 0.6);

// Measures the seam for one block of 4x4 picture pixels: the camera over the
// guess, summed over the pixels outside the person's place where the guess
// has something, weighted by how many there were and how ordinary the change.
@fragment
fn fs_seam(in: VsOut) -> @location(0) vec4<f32> {
    let size = vec2<f32>(params.out_height * params.aspect, params.out_height);
    var now = vec3<f32>(0.0);
    var then = vec3<f32>(0.0);
    var n = 0.0;
    for (var i = 0; i < 16; i++) {
        let uv = in.uv + (vec2<f32>(f32(i % 4), f32(i / 4)) - 1.5) / size;
        let behind = guess_at(uv).rgb;
        if region_at(uv) > 0.0 || max(behind.r, max(behind.g, behind.b)) < 0.002 {
            continue;
        }
        now += textureSampleLevel(camera_tex, linear_sampler, uv, 0.0).rgb;
        then += behind;
        n += 1.0;
    }
    if n == 0.0 {
        return vec4<f32>(0.0);
    }
    let r = clamp(now / max(then, vec3<f32>(1e-4)), vec3<f32>(0.5), vec3<f32>(2.0));
    let l = abs(log(r));
    let weight = n / 16.0 * (1.0 - smoothstep(SEAM_ODD.x, SEAM_ODD.y, max(l.r, max(l.g, l.b))));
    return vec4<f32>(r * weight, weight);
}

// How sure a seam level must be to hide the coarser ones: a quarter of a
// block measured is enough.
const SEAM_GAIN: f32 = 4.0;

// The seam at `uv`: where it was measured, from its finest level; under the
// person, from coarser and coarser ones, so it spreads in from all around
// them; 1 where nothing was.
fn seam_at(uv: vec2<f32>) -> vec3<f32> {
    let levels = i32(textureNumLevels(seam_tex));
    var sum = vec3<f32>(0.0);
    var have = 0.0;
    for (var level = 0; level < levels; level++) {
        if have > 0.995 {
            break;
        }
        let s = textureSampleLevel(seam_tex, linear_sampler, uv, f32(level));
        let w = clamp(s.a * SEAM_GAIN, 0.0, 1.0) * (1.0 - have);
        sum += w * s.rgb / max(s.a, 1e-4);
        have += w;
    }
    return clamp(sum + (1.0 - have), vec3<f32>(0.5), vec3<f32>(2.0));
}

// The plate at `uv`, holes filled from the guess or else from coarser
// levels. Alpha says how much of it is known or guessed; 0 means nothing.
// The guess is multiplied by `seam`, to meet the camera at the person's edge.
fn plate_at(uv: vec2<f32>, seam: vec3<f32>) -> vec4<f32> {
    let levels = i32(textureNumLevels(plate_tex));
    // The guess goes first: it covers what was never seen and the plate's
    // doubtful edge around it, fading out past that. It is made brighter or
    // darker as the light has changed since it was made.
    let guess = guess_at(uv);
    var sum = guess.a * guess.rgb * seam;
    var have = guess.a;
    for (var level = 0; level < levels; level++) {
        if have > 0.995 {
            break;
        }
        let s = textureSampleLevel(plate_tex, linear_sampler, uv, f32(level));
        let w = clamp(s.a * params.plate_gain, 0.0, 1.0) * (1.0 - have);
        sum += w * s.rgb / max(s.a, 1e-4);
        have += w;
    }
    return vec4<f32>(sum / max(have, 1e-4), have);
}

// What is behind the person at `uv`, or the camera where nothing is known.
fn behind_at(uv: vec2<f32>, camera: vec3<f32>) -> vec3<f32> {
    var seam = vec3<f32>(1.0);
    if params.photo < 0.5 {
        seam = seam_at(uv);
    }
    let plate = plate_at(uv, seam);
    return mix(camera, plate.rgb, plate.a);
}

fn camera_at(uv: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(camera_tex, linear_sampler, uv, 0.0).rgb;
}

// Hot metal from dull red to yellow-white, by how hot, 0..1.
fn fire(heat: f32) -> vec3<f32> {
    let h = clamp(heat, 0.0, 1.0);
    return vec3<f32>(2.2 * h, 1.3 * h * h * h, 0.5 * pow(h, 7.0));
}

// How high above the person the aura's tallest flames reach, in heights.
const AURA_REACH: f32 = 0.46;
const AURA_STEPS: i32 = 24;

// How much of the person is `d` below `q`, for a flame that leans by `bend`
// and narrows as it rises, to end in a point. Low enough to rise from hair
// too, which the mask is unsure of.
fn aura_foot(q: vec2<f32>, bend: f32, d: f32) -> f32 {
    let to_uv = vec2<f32>(1.0 / params.aspect, 1.0);
    let foot = q + vec2<f32>(bend * d, d);
    let pinch = vec2<f32>(0.25 * d, 0.0);
    return smoothstep(0.12, 0.42, min(mask_at((foot - pinch) * to_uv), mask_at((foot + pinch) * to_uv)));
}

// How hot the aura is at `q`, in height units, 0..1: 1 against the person,
// cooling to 0 at the top of the flame that rises from below, and a little
// way out to the sides.
fn aura_heat(q: vec2<f32>) -> f32 {
    let to_uv = vec2<f32>(1.0 / params.aspect, 1.0);
    // Flames bend as they rise, each its own way.
    let bend = (value_noise(vec2<f32>(q.x * 5.0, q.y * 6.0 + params.time * 4.0), 5u) - 0.5) * 0.9
        + (value_noise(vec2<f32>(q.x * 14.0, q.y * 13.0 + params.time * 9.0), 6u) - 0.5) * 0.4;
    var heat = 0.0;
    var last = 0.0;
    var above = 0.0;
    for (var i = 1; i <= AURA_STEPS; i++) {
        // Closer steps near the person.
        let k = f32(i) / f32(AURA_STEPS);
        var d = AURA_REACH * k * (0.35 + 0.65 * k);
        let next = d;
        let foot = aura_foot(q, bend, d);
        if foot >= 0.5 && above < 0.5 {
            // The person starts within this step. Find where, or the steps
            // show in the flame as ledges.
            var out = last;
            for (var j = 0; j < 5; j++) {
                let half = 0.5 * (out + d);
                if aura_foot(q, bend, half) >= 0.5 {
                    d = half;
                } else {
                    out = half;
                }
            }
            // How tall the flame rising from there is.
            let tall = 0.1 + (AURA_REACH - 0.1) * value_noise(vec2<f32>((q.x + bend * d) * 8.0, params.time * 2.2), 9u);
            if d < tall {
                // Less of one from what is thin, down to none from what a
                // step can miss: that would leave its edge in teeth.
                var thick = 0.0;
                for (var j = 1; j <= 4; j++) {
                    thick += 0.25 * aura_foot(q, bend, d + 0.01 * f32(j));
                }
                heat = max(heat, smoothstep(0.3, 1.0, thick) * (1.0 - d / tall));
            }
        }
        last = next;
        above = foot;
    }
    // A skin of it all round them.
    var near = 0.0;
    for (var i = 0; i < 8; i++) {
        let a = f32(i) * 0.7853982;
        let o = vec2<f32>(cos(a), sin(a));
        near += mask_at((q + o * 0.016) * to_uv) + mask_at((q + o * 0.036) * to_uv);
    }
    return max(heat, 0.8 * smoothstep(0.0, 0.6, near / 16.0));
}

// The power-up aura: flames of energy rising off the person, `params.aura`
// strong, in `params.aura_color`.
fn aura_over(uv: vec2<f32>, camera: vec3<f32>) -> vec3<f32> {
    let q = vec2<f32>(uv.x * params.aspect, uv.y);
    // The mask is unsure of hair, and flames must not cover it.
    let here = smoothstep(0.12, 0.42, mask_at(uv));
    var flame = 0.0;
    if here < 1.0 {
        // Broken up by noise that rises, more the cooler it is, so that tips
        // are torn and nothing of the outline's own shape is left in them.
        let rough = fbm(vec2<f32>(q.x * 10.0, q.y * 4.5 + params.time * 5.0), 13u);
        let heat = aura_heat(q);
        let body = smoothstep(0.0, 0.7, heat * 1.7 + 1.5 * (rough - 0.75)) * smoothstep(0.0, 0.2, heat);
        flame = body * (0.35 + 0.65 * heat * smoothstep(0.3, 0.7, rough)) * (1.0 - here);
    }
    let tint = params.aura_color.rgb;
    let cover = clamp(flame * params.aura, 0.0, 0.85);
    var color = camera * (1.0 - cover);
    glow += emit(tint) * cover;
    // White hot at the heart of each tongue.
    glow += (tint + vec3<f32>(0.5)) * 1.3 * smoothstep(0.6, 1.0, flame) * params.aura;
    // Its light on their edge, and a little on all of them.
    let inner = min(mask_at(uv + vec2<f32>(0.011 / params.aspect, 0.0)), min(mask_at(uv - vec2<f32>(0.011 / params.aspect, 0.0)), mask_at(uv - vec2<f32>(0.0, 0.014))));
    glow += tint * here * (1.0 - smoothstep(0.12, 0.42, inner)) * 1.2 * params.aura;
    color = mix(color, color * (vec3<f32>(0.9) + 0.35 * tint), here * params.aura * 0.6);
    return color;
}

// The cool light of Instant Transmission's rim, and of the outline it leaves.
const RIM_LIGHT: vec3<f32> = vec3<f32>(0.3, 0.62, 1.0);

// The person as the outline has them: low enough to take in hair, which the
// mask is unsure of, so that no line is drawn across the forehead.
fn shape_at(uv: vec2<f32>) -> f32 {
    return smoothstep(0.12, 0.42, mask_at(uv));
}

// Where the person's outline runs: how much of their shape changes within
// `r`, in heights, of `uv`.
fn outline_at(uv: vec2<f32>, r: f32) -> f32 {
    let x = vec2<f32>(r / params.aspect, 0.0);
    let y = vec2<f32>(0.0, r);
    let a = shape_at(uv + x);
    let b = shape_at(uv - x);
    let c = shape_at(uv + y);
    let d = shape_at(uv - y);
    return max(max(a, b), max(c, d)) - min(min(a, b), min(c, d));
}

// Instant Transmission: see effects/transmission.rs. The cut is half way
// through `params.swept`: before it the person stands in the empty room with a
// rim of light, after it a faint outline shows where they stood.
fn blink_at(uv: vec2<f32>, camera: vec3<f32>) -> vec3<f32> {
    let behind = behind_at(uv, camera);
    // A photo of the room is there all round them.
    let room = mix(camera, behind, params.whole * params.photo);
    let region = region_at(uv);
    if params.swept < 0.5 {
        let rim = outline_at(uv, 0.008) * shape_at(uv);
        return mix(room, mix(camera, RIM_LIGHT, 0.32 * rim), region);
    }
    let after = 2.0 * params.swept - 1.0;
    // A little up and to the side of where they were.
    let line = outline_at(uv - vec2<f32>(0.012 / params.aspect, -0.008), 0.0035);
    let ghost = 0.5 * line * (1.0 - smoothstep(0.25, 0.95, after));
    return mix(mix(room, behind, region), RIM_LIGHT, ghost);
}

// The whole camera picture as it turns into the background: `params.swept`
// of the way, with the edge of `params.sweep`.
fn swept_at(uv: vec2<f32>, camera: vec3<f32>) -> vec3<f32> {
    let k = params.swept;
    let q = vec2<f32>(uv.x * params.aspect, uv.y);
    if params.sweep < 1.5 {
        return blink_at(uv, camera);
    }
    if params.sweep < 2.5 {
        // Slanted as LEAN in effects/petals.rs, which hides it, and run OVER
        // the sides as there.
        let front = (k * 1.4 - 0.2) * params.aspect - 0.35 * (uv.y - 0.5);
        let d = front - q.x + 0.12 * (fbm(q * 6.0, params.seed) - 0.5);
        let there = smoothstep(-0.05, 0.05, d) * step(1e-4, k);
        return mix(camera, behind_at(uv, camera), max(there, step(0.9999, k)));
    }
    if params.sweep < 3.5 {
        // Where the fire has come to here: up the picture, in tongues.
        let rough = 0.24 * (fbm(q * vec2<f32>(5.0, 3.5), params.seed) - 0.5) + 0.05 * (fbm(q * 24.0, params.seed + 7u) - 0.5);
        // Above 0 is burnt, below still to burn.
        let d = k * 1.5 - 0.25 - (1.0 - uv.y) - rough;
        if d < -0.16 {
            let near = exp((d + 0.16) * 5.0) * smoothstep(0.02, 0.15, k) * (1.0 - smoothstep(0.85, 1.0, k));
            let waver = 0.8 + 0.4 * value_noise(vec2<f32>(params.time * 9.0, q.x * 2.0), params.seed + 5u);
            return camera * (vec3<f32>(1.0) + vec3<f32>(0.7, 0.24, 0.04) * near * waver);
        }
        let flicker = 0.75 + 0.5 * value_noise(q * 14.0 + vec2<f32>(0.0, params.time * 7.0), params.seed + 3u);
        if d < 0.0 {
            // It browns, then chars, with the last of it alight.
            let near = 1.0 + d / 0.16;
            let grey = dot(camera, vec3<f32>(0.3, 0.55, 0.15));
            var paper = mix(camera, grey * vec3<f32>(0.85, 0.45, 0.2), smoothstep(0.0, 0.6, near));
            paper = mix(paper, vec3<f32>(0.006, 0.004, 0.003), smoothstep(0.45, 0.88, near));
            let veins = smoothstep(0.58, 0.72, fbm(q * 30.0, params.seed + 11u)) * smoothstep(0.55, 0.95, near);
            glow += 1.5 * fire(flicker * max(smoothstep(-0.02, -0.002, d), 0.6 * veins));
            return paper;
        }
        // Its light on what is behind it.
        glow += fire(0.5 * flicker) * 0.35 * exp(-d * 30.0) * (1.0 - smoothstep(0.1, 0.16, d));
        return behind_at(uv, camera);
    }
    if params.sweep < 4.5 {
        let rel = q - params.origin;
        // To the picture's farthest corner.
        let far = max(params.origin, vec2<f32>(params.aspect, 1.0) - params.origin);
        let reach = length(far);
        // As in effects/rift.rs.
        let edge = 1.06 * pow(max(1.0 - k, 0.0), 1.25) * reach;
        let r = length(rel);
        let angle = atan2(rel.y, rel.x);
        let wavy = edge * (1.0 + 0.05 * k * sin(angle * 5.0 + k * 16.0) + 0.03 * k * sin(angle * 11.0 - k * 23.0));
        let rim = 0.012 + 0.03 * edge;
        let shine = vec3<f32>(0.9, 1.9, 5.0) * smoothstep(0.02, 0.2, k) * (1.0 - smoothstep(0.93, 1.0, k));
        glow += shine * exp(-abs(r - wavy) / rim);
        if r > wavy || k >= 1.0 {
            return behind_at(uv, camera);
        }
        // Twisted more towards the middle, and shrunk with the edge.
        let inside = r / max(wavy, 1e-4);
        let turn = 7.0 * k * k * (1.0 - 0.6 * inside);
        let c = cos(turn);
        let s = sin(turn);
        let zoom = mix(1.0, reach * 0.62 / max(edge, 1e-3), smoothstep(0.0, 0.5, k) * step(edge, reach * 0.62));
        let from_q = params.origin + vec2<f32>(c * rel.x + s * rel.y, c * rel.y - s * rel.x) * zoom;
        // Mirrored at the picture's sides, rather than smeared.
        let source_uv = 1.0 - abs(1.0 - abs(from_q / vec2<f32>(params.aspect, 1.0)));
        // Darker towards the edge as it closes.
        return camera_at(source_uv) * (1.0 - 0.55 * k * inside * inside);
    }
    if params.sweep < 5.5 {
        if k < 0.5 {
            return camera;
        }
        return behind_at(uv, camera);
    }
    return moved_at(uv, camera, q, k);
}

// What the glowing things light: surfaces take their colour, the person, who
// is nearer to them, more than the wall behind. The rest of the picture
// darkens, as a camera does when something bright comes into it.
fn lit(color: vec3<f32>, uv: vec2<f32>, person: f32) -> vec3<f32> {
    let q = vec2<f32>(uv.x * params.aspect, uv.y);
    var light = vec3<f32>(0.0);
    var stopped = 0.0;
    for (var i = 0; i < 4; i++) {
        let place = params.lights[2 * i];
        if place.z <= 0.0 {
            continue;
        }
        let colour = params.lights[2 * i + 1].rgb;
        let d = distance(q, place.xy) / place.z;
        light += colour * (1.0 - smoothstep(0.5, 1.5, d)) / (1.0 + 5.0 * d * d);
        stopped = max(stopped, params.lights[2 * i + 1].a);
    }
    let takes = mix(0.55, 1.0, smoothstep(0.25, 0.65, person));
    return color * (1.0 - stopped) * (vec3<f32>(1.0) + 0.9 * takes * light) + 0.025 * takes * light;
}

struct FsOut {
    @location(0) picture: vec4<f32>,
    @location(1) light: vec4<f32>,
};

// Where in the picture a point of the screen shows: elsewhere where the
// picture bends round something, or is jolted.
fn seen_at(uv: vec2<f32>) -> vec2<f32> {
    if params.jolt.z <= 0.0 && params.bends[0].z <= 0.0 && params.bends[1].z <= 0.0 {
        return uv;
    }
    let wide = vec2<f32>(params.aspect, 1.0);
    var q = ((uv - 0.5) * (1.0 - params.jolt.z) + 0.5) * wide + params.jolt.xy;
    let from_q = q;
    for (var i = 0; i < 2; i++) {
        let bend = params.bends[i];
        if bend.z <= 0.0 {
            continue;
        }
        let d = from_q - bend.xy;
        let r = length(d) / bend.z;
        let k = bend.w * exp(-r * r * 2.2);
        let c = cos(0.9 * k);
        let s = sin(0.9 * k);
        q += vec2<f32>(c * d.x - s * d.y, s * d.x + c * d.y) * (1.0 + k) - d;
    }
    // Past an edge it comes back in.
    let at = q / wide;
    return 1.0 - abs(1.0 - abs(at));
}

@fragment
fn fs_composite(in: VsOut) -> FsOut {
    let uv = seen_at(in.uv);
    let camera = textureSampleLevel(camera_tex, linear_sampler, uv, 0.0).rgb;
    let person = mask_at(uv);
    var color = camera;
    if params.sweep > 0.5 {
        color = swept_at(uv, camera);
    } else if params.dissolve > 0.5 {
        let region = region_at(uv);
        let whole = params.whole * params.photo;
        if region > 0.0 || whole > 0.0 {
            let q = vec2<f32>(uv.x * params.aspect, uv.y);
            let d = front_value(q, params.origin, params.reach, params.spread, params.scale, params.seed);
            let p = params.progress;
            let gone = 1.0 - smoothstep(p - 0.006, p + 0.006, d);
            // 1 at the front, 0 well ahead of it.
            let near = 1.0 - smoothstep(p, p + params.edge, d);
            let body = smoothstep(0.25, 0.65, person);
            var figure = mix(camera, params.edge_color.rgb, body * near * near * 0.96);
            let rim = (1.0 - smoothstep(p, p + 0.03, d)) * (1.0 - gone);
            glow += params.glow_color.rgb * rim * body * region;
            let behind = behind_at(uv, camera);
            color = mix(mix(camera, behind, whole), mix(figure, behind, gone), region);
        }
    } else if params.aura > 0.0 {
        color = aura_over(uv, camera);
    }
    // Dark, and cold with it.
    color *= mix(vec3<f32>(1.0), vec3<f32>(0.012, 0.01, 0.026), params.gloom);
    color = lit(color, in.uv, person);
    let from_centre = length((in.uv - 0.5) * vec2<f32>(params.aspect, 1.0)) / (0.5 * length(vec2<f32>(params.aspect, 1.0)));
    color *= 1.0 - params.vignette * smoothstep(0.45, 1.05, from_centre);
    color = mix(color, vec3<f32>(0.93, 0.96, 1.0), params.flash);

    var out: FsOut;
    out.picture = vec4<f32>(color, 1.0);
    out.light = vec4<f32>(glow, 1.0);
    return out;
}
