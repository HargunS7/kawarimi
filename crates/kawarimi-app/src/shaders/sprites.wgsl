// Sprites drawn over the picture, such as birds, feathers, smoke and a log,
// each a quad coloured by a shape function. Needs common.wgsl and
// noise.wgsl before it.
//
// A sprite's own units: its half-width is 1, x points right of where it
// faces and y the way it faces.

struct SpriteIn {
    // Centre (height units), half-width (height units), turn (radians).
    @location(0) place: vec4<f32>,
    // Motion during the shutter (own units), animation phase, alpha.
    @location(1) motion: vec4<f32>,
    // Kind, seed, and two values that depend on the kind.
    @location(2) look: vec4<f32>,
};

struct SpriteOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) @interpolate(flat) blur: vec2<f32>,
    // Phase, alpha, kind, seed.
    @location(2) @interpolate(flat) info: vec4<f32>,
    // One pixel, in the sprite's own units.
    @location(3) @interpolate(flat) px: f32,
    @location(4) @interpolate(flat) extra: vec2<f32>,
    // Which way is up the screen, in the sprite's own axes.
    @location(5) @interpolate(flat) up: vec2<f32>,
};

@vertex
fn vs_sprite(@builtin(vertex_index) vi: u32, s: SpriteIn) -> SpriteOut {
    var corners = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u);
    let c = corners[vi];
    let corner = vec2<f32>(f32(c & 1u) * 2.0 - 1.0, f32(c >> 1u) * 2.0 - 1.0);
    let blur = s.motion.xy;
    let local = corner * (vec2<f32>(1.1) + abs(blur) * 0.5);
    let size = s.place.z;
    let a = s.place.w;
    let right = vec2<f32>(cos(a), sin(a));
    let forward = vec2<f32>(sin(a), -cos(a));
    let p = s.place.xy + (local.x * right + local.y * forward) * size;
    var out: SpriteOut;
    out.pos = vec4<f32>(p.x / params.aspect * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
    out.local = local;
    out.blur = blur;
    out.info = vec4<f32>(s.motion.z, s.motion.w, s.look.x, s.look.y);
    out.px = 1.0 / (size * params.out_height);
    out.extra = s.look.zw;
    out.up = vec2<f32>(-sin(a), cos(a));
    return out;
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

// One wing's two parts, from the shoulder to the wrist and from there to the
// tip, as shares of the half-width.
const ARM: f32 = 0.4;
const HAND: f32 = 0.56;
// How much of a wing's height shows as a shift up the screen: the flock is
// seen from a little to the side, not from straight below.
const TILT: f32 = 0.62;

// A crow in flight: x is roughly the distance to its edge, negative inside;
// y how the wing there is raised, -1..1, for its shading; z how far out along
// the wing it is, 0 on the body. `phase` is where the wings are in their
// beat, `beat` how hard they beat, `lean` how far it banks and `up` the way
// up the screen.
fn bird_shape(p: vec2<f32>, phase: f32, seed: f32, beat: f32, lean: f32, up: vec2<f32>) -> vec3<f32> {
    let body = (length((p - vec2<f32>(0.0, 0.0)) / vec2<f32>(0.098, 0.27)) - 1.0) * 0.098;
    let head = length((p - vec2<f32>(0.0, 0.275)) / vec2<f32>(0.9, 1.1)) - 0.066;
    // A stout beak, coming to a point.
    let beak = max(abs(p.x) - 0.034 * clamp((0.44 - p.y) / 0.12, 0.0, 1.0), max(p.y - 0.44, 0.3 - p.y));
    // The tail spreads as it glides or turns.
    let fan = 0.1 + 0.07 * (1.0 - beat) + 0.08 * abs(lean);
    let tt = clamp((-0.16 - p.y) / 0.36, 0.0, 1.0);
    let tail = max(abs(p.x) - mix(0.05, fan + 0.03, tt), max(p.y + 0.14, length(p - vec2<f32>(0.0, -0.1)) - 0.41));
    var d = smin(body, head, 0.05);
    d = min(d, beak);
    d = smin(d, tail, 0.05);
    var raised = 0.0;
    var along = 0.0;

    // The arm swings, and the hand follows late, bending at the wrist: that
    // is what makes a beat look like one. The upstroke folds it in.
    let swing = beat * 0.95 * sin(phase) + 0.12 + 0.1 * (1.0 - beat);
    let follow = beat * 1.25 * sin(phase - 1.0) + 0.05;
    let fold = beat * (0.5 + 0.5 * cos(phase));
    for (var i = 0; i < 2; i++) {
        let side = f32(i) * 2.0 - 1.0;
        let e1 = clamp(swing - side * lean, -1.2, 1.2);
        let e2 = clamp(follow - side * lean, -1.35, 1.35);
        // Where a step along each part goes on the screen: outwards, and up
        // as far as it is raised.
        var a1 = vec2<f32>(side * cos(e1), 0.0) + sin(e1) * TILT * up;
        var a2 = vec2<f32>(side * cos(e2), 0.0) + sin(e2) * TILT * up;
        a1.x = side * max(a1.x * side, 0.2);
        a2.x = side * max(a2.x * side, 0.24);
        let shoulder = vec2<f32>(side * 0.035, 0.1);
        let wrist = shoulder + a1 * ARM + vec2<f32>(0.0, 0.05);

        // The arm: s along it, c across it from the front edge.
        let s1 = (p.x - shoulder.x) / a1.x;
        let t1 = clamp(s1 / ARM, 0.0, 1.0);
        let front1 = shoulder.y + a1.y * s1 + 0.05 * t1 + 0.035 * sin(3.1416 * t1);
        let c1 = front1 - p.y;
        // The trailing edge is a row of feather ends.
        let ends1 = 0.018 * abs(sin(t1 * 3.1416 * 4.0));
        let chord1 = 0.3 + 0.05 * sin(3.1416 * t1) + ends1;
        let arm = max(max(-c1, c1 - chord1), max(s1 - ARM - 0.06, -s1 - 0.05)) * 0.8;

        // The hand, swept back, ending in the spread fingers crows show.
        let long = HAND * (1.0 - 0.28 * fold) * (0.95 + 0.1 * seed);
        let s2 = (p.x - wrist.x) / a2.x;
        let t2 = clamp(s2 / long, 0.0, 1.0);
        let back = (0.1 + 0.26 * fold) * t2 * t2;
        let c2 = wrist.y + a2.y * s2 + 0.03 * sin(3.1416 * t2) - back - p.y;
        let chord2 = mix(0.3, 0.2, t2);
        let across = clamp(c2 / chord2, 0.0, 1.0);
        let slot = abs(fract(across * 5.0) - 0.5) * 2.0;
        let finger = 0.42 * (1.0 - 0.45 * fold);
        let reach = long * (1.0 - 0.34 * across * across) - long * finger * smoothstep(0.45, 1.0, slot);
        let hand = max(max(-c2, c2 - chord2), max(s2 - reach, -s2 - 0.06)) * 0.75;

        let wing = min(arm, hand);
        if wing < d {
            raised = select(sin(e2), sin(e1), arm < hand);
            along = select(0.4 + 0.6 * t2, 0.4 * t1, arm < hand);
        }
        d = smin(d, wing, 0.03);
    }
    return vec3<f32>(d, raised, along);
}

// A small curved feather, pointing along y.
fn feather_shape(p: vec2<f32>) -> f32 {
    let x = p.x - 0.22 * p.y * p.y;
    let y = clamp(p.y, -1.0, 1.0);
    let w = 0.26 * sqrt(max(1.0 - y * y, 0.0)) * (1.0 - 0.3 * y) + 0.012;
    return max(abs(x) - w, abs(p.y) - 1.0) * 0.8;
}

// Half the thickness of a log, whose length runs -1..1 along x.
const LOG_R: f32 = 0.24;
// Where its ends are, and their shape: seen a little from the side, a
// cut end is an ellipse.
const LOG_END: f32 = 0.86;
const LOG_END_R: vec2<f32> = vec2<f32>(0.1, 0.24);

// A short log lying along x with its cut end to the right, and the stub
// of a branch.
fn log_shape(p: vec2<f32>, seed: f32) -> f32 {
    let r = LOG_R * (1.0 + 0.05 * sin(p.x * 11.0 + seed * 40.0) + 0.04 * sin(p.x * 23.0 + seed * 13.0));
    let body = max(abs(p.y) - r, abs(p.x) - LOG_END);
    let right = (length((p - vec2<f32>(LOG_END, 0.0)) / LOG_END_R) - 1.0) * LOG_END_R.x;
    let left = (length((p + vec2<f32>(LOG_END, 0.0)) / LOG_END_R) - 1.0) * LOG_END_R.x;
    let q = p - vec2<f32>(-0.3 + 0.25 * seed, LOG_R * 0.75);
    let c = cos(-0.5);
    let s = sin(-0.5);
    let b = vec2<f32>(c * q.x - s * q.y, s * q.x + c * q.y);
    let stub = max(abs(b.x) - 0.055, abs(b.y - 0.06) - 0.1);
    return min(min(body, stub), min(right, left));
}

// Bark in two tones, lit from above, with grooves along it; the cut end
// pale wood with rings.
fn log_color(p: vec2<f32>, seed: f32) -> vec3<f32> {
    let bark_dark = vec3<f32>(0.045, 0.022, 0.010);
    let e = length((p - vec2<f32>(LOG_END, 0.0)) / LOG_END_R);
    if e < 1.0 {
        let rings = 0.5 + 0.5 * cos(e * 24.0 + 1.5 * value_noise(p * 9.0, u32(seed * 997.0)));
        var wood = mix(vec3<f32>(0.40, 0.22, 0.09), vec3<f32>(0.60, 0.38, 0.17), 0.55 + 0.45 * rings);
        wood = mix(wood, vec3<f32>(0.26, 0.13, 0.05), 0.6 * (1.0 - smoothstep(0.0, 0.22, e)));
        return mix(wood, bark_dark, smoothstep(0.8, 0.9, e));
    }
    let y = clamp(p.y / LOG_R, -1.0, 1.0);
    let light = 0.55 * y + 0.8 * sqrt(1.0 - y * y);
    let lit = smoothstep(0.6, 0.7, light + 0.15 * (value_noise(p * vec2<f32>(4.0, 20.0), u32(seed * 991.0)) - 0.5));
    var bark = mix(vec3<f32>(0.075, 0.037, 0.016), vec3<f32>(0.20, 0.10, 0.042), lit);
    let groove = abs(fract(y * 3.2 + 0.3 * sin(p.x * 5.0 + seed * 20.0)) - 0.5) * 2.0;
    bark = mix(bark_dark, bark, smoothstep(0.08, 0.35, groove));
    // Darker towards the far end, which turns away.
    return bark * (0.8 + 0.2 * smoothstep(-1.0, 0.6, p.x));
}

fn shape(p: vec2<f32>, kind: f32, phase: f32, seed: f32) -> f32 {
    if kind < 1.5 {
        return feather_shape(p);
    }
    if kind > 3.5 {
        return petal_shape(p, phase);
    }
    return log_shape(p, seed);
}

// A blossom petal, narrow where it grew and notched at the other end,
// tumbling: `phase` turns it edge on and round.
fn petal_shape(p: vec2<f32>, phase: f32) -> f32 {
    let turn = cos(phase);
    let thin = max(abs(turn), 0.16);
    // Curled, so it bows as it turns.
    let x = (p.x - 0.22 * sin(phase) * (1.0 - p.y * p.y)) / thin;
    let y = p.y;
    let t = clamp((y + 0.9) / 1.75, 0.0, 1.0);
    let w = 0.62 * pow(sin(3.1416 * pow(t, 0.72) * 0.93), 0.75);
    let notch = 0.85 - 0.24 * max(1.0 - abs(x) / 0.2, 0.0) - 0.25 * x * x;
    return max((abs(x) - w) * thin, max(y - notch, -0.9 - y)) * 0.8;
}

fn petal_color(p: vec2<f32>, phase: f32, seed: f32) -> vec3<f32> {
    // Deeper pink where it grew, paler at the tip; the back is paler too.
    let tip = smoothstep(-0.8, 0.7, p.y);
    var c = mix(vec3<f32>(0.78, 0.16, 0.30), vec3<f32>(0.96, 0.62, 0.72), tip);
    c = mix(c, vec3<f32>(0.98, 0.80, 0.85), 0.55 * seed);
    let lit = 0.78 + 0.22 * cos(phase - 0.6);
    let vein = 1.0 - 0.1 * smoothstep(0.05, 0.0, abs(p.x)) * (1.0 - tip);
    return c * lit * vein;
}

// The light that looks like `c` in the dark: see finish.wgsl.
fn emit(c: vec3<f32>) -> vec3<f32> {
    return -log(max(1.0 - c, vec3<f32>(0.03)));
}

struct Cold {
    core: vec3<f32>,
    halo: vec3<f32>,
};

// The colours of what glows without being hot: `GLOW_*` in
// src/effects/mod.rs.
fn cold(which: f32) -> Cold {
    if which > -1.5 {
        return Cold(vec3<f32>(1.6, 2.6, 4.5), vec3<f32>(0.15, 0.4, 1.3));
    }
    if which > -2.5 {
        return Cold(vec3<f32>(2.4, 1.1, 5.2), vec3<f32>(0.5, 0.12, 1.5));
    }
    if which > -3.5 {
        return Cold(vec3<f32>(4.6, 0.9, 1.1), vec3<f32>(1.4, 0.06, 0.12));
    }
    if which > -4.5 {
        return Cold(vec3<f32>(4.4, 1.6, 2.7), vec3<f32>(1.3, 0.18, 0.5));
    }
    return Cold(vec3<f32>(4.4, 2.8, 0.9), vec3<f32>(1.3, 0.55, 0.06));
}

// Light from a glowing speck: a bright middle and a soft halo.
fn ember_light(p: vec2<f32>, heat: f32, seed: f32) -> vec3<f32> {
    let r = length(p);
    let core = 1.0 - smoothstep(0.12, 0.34, r);
    let halo = pow(max(1.0 - r, 0.0), 2.6) * 0.4;
    if heat < 0.0 {
        let c = cold(heat);
        return c.core * core + c.halo * halo;
    }
    let hot = mix(vec3<f32>(1.8, 0.25, 0.03), vec3<f32>(4.5, 1.9, 0.5), heat * (0.6 + 0.4 * seed));
    return hot * core + vec3<f32>(1.0, 0.22, 0.03) * halo * (0.4 + 0.6 * heat);
}

// How far a bolt strays sideways at `y`, held at both ends.
fn bolt_path(y: f32, seed: u32) -> f32 {
    let held = 1.0 - y * y;
    var x = 0.0;
    var size = 0.3;
    var rate = 2.6;
    for (var i = 0u; i < 4u; i++) {
        // Straight between kinks.
        let at = y * rate + 31.7;
        let k = i32(floor(at));
        x += size * (mix(hash2(k, i32(i), seed), hash2(k + 1, i32(i), seed), fract(at)) - 0.5);
        size *= 0.5;
        rate *= 2.3;
    }
    return x * min(held * 2.5, 1.0);
}

// Light from a bolt that comes down from y = 1 to -1, `down` of the way so
// far, with two branches off it.
fn bolt_light(p: vec2<f32>, down: f32, bright: f32, seed: f32, px: f32) -> vec3<f32> {
    let s = u32(seed * 65535.0);
    let foot = 1.0 - 2.0 * down;
    var light = vec3<f32>(0.0);
    for (var i = 0; i < 3; i++) {
        var from_y = 1.0;
        var to_y = max(foot, -1.0);
        var lean = 0.0;
        var width = 0.011;
        if i > 0 {
            from_y = 0.55 - 0.65 * f32(i - 1) - 0.2 * hash2(i, 9, s);
            to_y = max(foot, from_y - 0.55);
            lean = (f32(i) * 2.0 - 3.0) * (0.35 + 0.3 * hash2(i, 10, s));
            width = 0.005;
        }
        if p.y > from_y || p.y < to_y {
            continue;
        }
        var x = bolt_path(p.y, s);
        if i > 0 {
            x = bolt_path(from_y, s) + (from_y - p.y) * lean + 0.35 * (bolt_path(p.y, s + u32(i)) - bolt_path(from_y, s + u32(i)));
            width *= 1.0 - 0.8 * (from_y - p.y) / 0.55;
        }
        // Across the path, which is steeper than it looks at the kinks.
        let d = abs(p.x - x) * 0.8;
        let core = 1.0 - smoothstep(width, width + 1.5 * px + 0.004, d);
        light += vec3<f32>(3.2, 4.0, 6.0) * core + vec3<f32>(0.2, 0.4, 1.4) * exp(-d * 26.0) * (width / 0.011);
    }
    return light * bright;
}

// A ball of energy wound with wind: white at the heart, streaks spiralling
// round it, and a halo. Its own radius is ORB_R; the rest of the quad holds
// the halo. Gives its light, and in alpha how much it covers.
const ORB_R: f32 = 0.56;

fn orb(p: vec2<f32>, time: f32, palette: f32, seed: f32, px: f32) -> vec4<f32> {
    var deep = vec3<f32>(0.02, 0.2, 0.9);
    var pale = vec3<f32>(0.3, 0.7, 1.1);
    if palette > 0.5 && palette < 1.5 {
        deep = vec3<f32>(0.1, 0.14, 0.9);
        pale = vec3<f32>(0.65, 0.75, 1.2);
    } else if palette > 1.5 {
        deep = vec3<f32>(0.01, 0.3, 0.85);
        pale = vec3<f32>(0.45, 0.95, 1.15);
    }
    let s = u32(seed * 997.0);
    let r = length(p) / ORB_R;
    let a = atan2(p.y, p.x);
    // Two winds turning opposite ways, on circles so there is no seam.
    let one = a + r * 3.6 - time * 13.0;
    let two = -a + r * 5.0 - time * 8.0;
    let wind = fbm(vec2<f32>(cos(one), sin(one)) * 2.1 + vec2<f32>(r * 2.4, 0.0), s);
    let back = fbm(vec2<f32>(cos(two), sin(two)) * 2.6 + vec2<f32>(0.0, r * 3.1), s + 5u);
    let ragged = 0.16 * (fbm(vec2<f32>(cos(one), sin(one)) * 3.5 + time * 3.0, s + 9u) - 0.5);
    let inner = 1.0 - smoothstep(0.94 - px, 1.06 + px, r + ragged);
    var color = mix(deep, pale, smoothstep(0.42, 0.7, wind));
    color = emit(color);
    // Hotter toward the heart, where even the blue runs to white.
    let hot = emit(pale) + vec3<f32>(1.3, 1.5, 1.5);
    color = mix(color, hot, 0.85 * smoothstep(0.6, 0.78, back));
    color = mix(color, hot * 1.8, 1.0 - smoothstep(0.05, 0.52, r));
    color += pale * exp(-abs(r - 0.92) * 13.0) * 0.5;
    let cover = inner * (0.8 + 0.2 * (1.0 - smoothstep(0.45, 1.0, r)));
    // The halo hides a little of what it is on, so it is blue on a white wall.
    let halo = exp(-max(r - 0.9, 0.0) * 3.4) * (1.0 - inner) * (1.0 - smoothstep(0.7, 1.0, length(p)));
    return vec4<f32>(color * cover + deep * halo * 1.5, cover + 0.15 * halo);
}

// Noise in three dimensions, `z` the third.
fn deep_noise(p: vec2<f32>, z: f32, s: u32) -> f32 {
    let k = floor(z);
    let f = z - k;
    let layer = s + u32(i32(k) + 4096) * 31u;
    return mix(value_noise(p, layer), value_noise(p, layer + 31u), f * f * (3.0 - 2.0 * f));
}

// A blast coming at the camera, `age` of the way through: energy rushing out
// of a white-hot heart in twisting strands, its edge torn into tongues, with
// rays and rings blown ahead of it. Gives its light, and in alpha how much it
// covers.
fn beam(p: vec2<f32>, age: f32, time: f32, seed: f32) -> vec4<f32> {
    let r = length(p);
    let s = u32(seed * 997.0);
    // It dies by drawing back into itself.
    let dying = smoothstep(0.66, 1.0, age);
    let size = (0.07 + 0.16 * smoothstep(0.0, 0.3, age)) * (1.0 - 0.75 * dying) * (1.0 + 0.04 * sin(time * 31.0));
    // Things near its middle are far off and those at its edge are close, so
    // what comes straight at the camera spreads evenly in the log of r.
    let far = log(max(r, 0.004));
    let twist = 0.9 * far - time * 1.3;
    let turn = p / max(r, 1e-4);
    let c = cos(twist);
    let sn = sin(twist);
    let wound = vec2<f32>(c * turn.x - sn * turn.y, sn * turn.x + c * turn.y);

    // The torn edge, its tongues streaming outward.
    let rough = deep_noise(wound * 2.6, far * 1.8 - time * 5.0, s) - 0.5;
    let fine = deep_noise(wound * 7.0, far * 2.6 - time * 8.0, s + 3u) - 0.5;
    let x = r / (size * (1.0 + 0.55 * rough + 0.4 * fine));
    let body = 1.0 - smoothstep(0.86, 1.12, x);
    // Strands along the flow, sharp where two noises meet.
    let one = 1.0 - abs(2.0 * deep_noise(wound * 5.0, far * 1.5 - time * 6.0, s + 7u) - 1.0);
    let two = 1.0 - abs(2.0 * deep_noise(vec2<f32>(wound.y, wound.x) * 9.0, far * 2.0 - time * 9.0, s + 11u) - 1.0);
    let strands = smoothstep(0.62, 0.98, one) + 0.7 * smoothstep(0.66, 0.98, two);

    let heart = exp(-x * x * 9.0);
    var light = vec3<f32>(0.02, 0.42, 1.9) * (1.15 - 0.55 * x);
    light += vec3<f32>(0.3, 1.35, 3.0) * strands * (0.35 + 0.65 * smoothstep(0.1, 0.5, x));
    light += vec3<f32>(2.6, 4.2, 7.0) * heart;
    // The edge burns brighter than what is just inside it.
    light += vec3<f32>(0.25, 1.1, 2.4) * exp(-abs(x - 0.95) * 9.0);
    light *= body;

    // Rays: thin, streaming, each fading in and out in its own time.
    let out = smoothstep(0.9, 1.5, x) * (1.0 - smoothstep(0.5, 1.02, r));
    let spoke = deep_noise(turn * 19.0, time * 3.0, s + 17u);
    let streaming = 0.45 + 0.55 * deep_noise(turn * 9.0, far * 3.0 - time * 11.0, s + 23u);
    let rays = smoothstep(0.66, 0.95, spoke) * out * streaming;
    // Rings, blown out one after another.
    var ring = 0.0;
    for (var i = 0; i < 3; i++) {
        let since = age - 0.2 * f32(i);
        if since > 0.0 {
            let at = 0.16 + since * 1.9;
            ring += exp(-abs(r - at) * (30.0 - 14.0 * at)) * exp(-since * 5.0);
        }
    }
    ring *= smoothstep(0.8, 1.2, x) * (1.0 - smoothstep(0.85, 1.05, r));
    light += vec3<f32>(0.15, 0.75, 2.2) * (1.6 * rays + 0.9 * ring);
    // Rays and rings hide a little too, or they would not show on a white wall.
    let cover = max(body * 0.94, min(0.55 * rays + 0.35 * ring, 0.6));
    let fade = 1.0 - smoothstep(0.86, 1.0, age);
    return vec4<f32>(light, cover) * fade;
}

// A crackling arc from one end of the sprite to the other, blue, or violet at
// `violet` 1: see `bolt_path`.
fn arc(p: vec2<f32>, violet: f32, seed: f32, px: f32) -> vec4<f32> {
    if abs(p.y) > 1.0 {
        return vec4<f32>(0.0);
    }
    let d = abs(p.x - bolt_path(p.y, u32(seed * 65535.0)) * 1.3) * 0.8;
    let thin = max(1.1 * px, 0.01) * (1.0 - 0.4 * abs(p.y));
    let core = 1.0 - smoothstep(thin, thin + 1.2 * px, d);
    let blue = 1.0 - smoothstep(thin * 1.8, thin * 4.0 + 2.0 * px, d);
    let glow = exp(-d / max(px * 8.0, 0.045));
    let color = mix(mix(vec3<f32>(0.08, 0.4, 2.2), vec3<f32>(1.3, 0.12, 2.6), violet), mix(vec3<f32>(2.4, 3.2, 5.0), vec3<f32>(4.4, 2.6, 5.4), violet), core);
    let cover = max(core, blue * 0.75);
    let taper = 1.0 - smoothstep(0.86, 1.0, abs(p.y));
    return vec4<f32>((color * cover + mix(vec3<f32>(0.05, 0.22, 0.9), vec3<f32>(0.5, 0.05, 1.0), violet) * glow * 0.55) * taper, cover * taper);
}

// A puff of smoke: a churning, ragged ball of it, thick in the middle, fraying
// into wisps and lit from the upper left, so that puffs heaped together read
// as one billowing cloud. As it clears, noise eats it into shreds. Until then
// the middle is solid out to PUFF_CORE, which `SOLID` in effects/smoke.rs
// counts on. The tests there copy its cover.
const PUFF_CORE: f32 = 0.56;

// How thick the smoke is at `p`: above 0 inside the puff.
fn smoke_density(p: vec2<f32>, boil: f32, s: u32) -> f32 {
    // Turbulence: the point looked up is pushed about, and more so as the
    // puff ages, so its billows roll.
    let w = vec2<f32>(
        fbm(p * 1.8 + vec2<f32>(0.0, boil * 0.45), s + 3u),
        fbm(p * 1.8 + vec2<f32>(5.2, -boil * 0.35), s + 5u),
    ) - 0.5;
    let q = p + 0.6 * w;
    // Billows, and finer curls on them.
    let billow = 0.8 * fbm(q * 2.6 + vec2<f32>(0.0, -boil * 0.5), s)
        + 0.2 * fbm(q * 6.0 + vec2<f32>(boil * 0.4, -boil * 0.8), s + 7u);
    return 0.78 - length(q) + (billow - 0.5) * 1.25;
}

fn puff(p: vec2<f32>, boil: f32, cleared: f32, tone: f32, seed: f32, px: f32, up: vec2<f32>) -> vec4<f32> {
    let s = u32(seed * 65535.0);
    let r = length(p);
    // How much clearing has taken here.
    var eaten = 0.0;
    if cleared > 0.0 {
        eaten = cleared * (0.25 + 1.1 * fbm(p * 2.6 + vec2<f32>(seed * 13.0, boil * 0.3), s + 11u));
    }
    let d = smoke_density(p, boil, s) - eaten;
    let core = 1.0 - smoothstep(PUFF_CORE, PUFF_CORE + 0.26, r + eaten);
    let wisps = smoothstep(-0.04 - 1.5 * px, 0.36, d);
    let a = max(core, wisps) * (1.0 - smoothstep(0.9, 1.08, r)) * (1.0 - 0.3 * cleared);
    if a <= 0.0 {
        return vec4<f32>(0.0);
    }
    // Light reaches a point the less, the more smoke lies between it and the
    // light; and the puff as a whole is round.
    let light = normalize(0.85 * up - 0.55 * vec2<f32>(up.y, -up.x));
    let toward = smoke_density(p + light * 0.2, boil, s) - eaten;
    let round = dot(p, light);
    let lit = clamp(0.54 + 1.7 * (d - toward) + 0.42 * round, 0.0, 1.0);
    let dim = (1.0 - 0.3 * tone) * (0.93 + 0.14 * seed);
    let shade = vec3<f32>(0.14, 0.15, 0.18);
    let bright = vec3<f32>(0.82, 0.82, 0.80);
    // Thin smoke scatters light, and pales toward its edges.
    let thin = 1.0 - smoothstep(0.0, 0.35, d);
    let color = mix(mix(shade, bright, smoothstep(0.0, 1.0, lit)), vec3<f32>(0.66, 0.67, 0.68), 0.5 * thin) * dim;
    return vec4<f32>(color, a);
}

// Black with a blue sheen: a raised wing catches the light, a lowered one is
// in shadow, and a thin paler edge keeps crows apart from each other and
// from a dark room.
fn bird_color(p: vec2<f32>, b: vec3<f32>, seed: f32, px: f32) -> vec3<f32> {
    var c = vec3<f32>(0.007, 0.007, 0.010);
    let wing = smoothstep(0.04, 0.25, b.z);
    let lit = 0.5 + 0.5 * b.y;
    c += vec3<f32>(0.012, 0.016, 0.040) * wing * lit * (0.7 + 0.6 * seed);
    // Feathers side by side along the wing.
    let barb = abs(fract(b.z * 11.0) - 0.5) * 2.0;
    c *= 1.0 - 0.45 * wing * smoothstep(0.7, 1.0, barb) * smoothstep(0.05, 0.02, px);
    let rim = smoothstep(-0.028, -0.004, b.x);
    c += vec3<f32>(0.020, 0.024, 0.040) * rim * (0.4 + 0.6 * lit);
    // A glint in each eye, on birds near enough to show one.
    let eye = length(vec2<f32>(abs(p.x) - 0.037, p.y - 0.3));
    c += vec3<f32>(0.5, 0.45, 0.35) * (1.0 - smoothstep(0.006, 0.014, eye)) * smoothstep(0.02, 0.012, px);
    return c;
}

// How much of the picture at `at`, in height units, is a finger in front of
// an energy ball. The bones say roughly where fingers are, and the picture
// where they end: round a bone, what has its colour is finger too.
fn finger(at: vec2<f32>) -> f32 {
    let size = vec2<f32>(params.aspect, 1.0);
    var cover = 0.0;
    var here = vec3<f32>(-1.0);
    for (var i = 0; i < i32(params.fingers); i++) {
        let ends = params.bones[2 * i];
        let more = params.bones[2 * i + 1];
        let along = ends.zw - ends.xy;
        let k = clamp(dot(at - ends.xy, along) / max(dot(along, along), 1e-8), 0.0, 1.0);
        let axis = ends.xy + k * along;
        let d = distance(at, axis) / max(more.x, 1e-5);
        let front = mix(more.y, more.z, k);
        if d > 1.6 || front <= cover {
            continue;
        }
        if here.x < 0.0 {
            here = sqrt(textureSampleLevel(camera_tex, linear_sampler, at / size, 0.0).rgb);
        }
        let skin = sqrt(textureSampleLevel(camera_tex, linear_sampler, axis / size, 0.0).rgb);
        let alike = 1.0 - smoothstep(0.07, 0.16, distance(here, skin));
        let c = max(1.0 - smoothstep(0.55, 0.85, d), alike * (1.0 - smoothstep(1.2, 1.6, d)));
        cover = max(cover, c * front);
    }
    if cover <= 0.0 {
        return 0.0;
    }
    // Only where someone is.
    return cover * smoothstep(0.1, 0.45, textureSampleLevel(mask_tex, linear_sampler, at / size, 0.0).r);
}

// The light a piece of the picture gives.
var<private> own_light: vec3<f32>;

fn picture_at(q: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(camera_tex, linear_sampler, clamp(q / vec2<f32>(params.aspect, 1.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
}

// A flake of the person, of the colour they have at `home`, going to ash as
// `aged` goes to 1.
fn dust(p: vec2<f32>, home: vec2<f32>, aged: f32, seed: f32, px: f32) -> vec4<f32> {
    let a = atan2(p.y, p.x);
    let r = length(p) * (1.0 + 0.22 * sin(a * 3.0 + seed * 40.0) + 0.14 * sin(a * 5.0 - seed * 90.0));
    let soft = min(px, 0.7);
    let ash = vec3<f32>(0.075, 0.068, 0.064) * (0.6 + 1.3 * seed);
    return vec4<f32>(mix(picture_at(home), ash, aged), 1.0 - smoothstep(0.8 - soft, 0.8 + soft, r));
}

// A piece of the mirror: half `seed` of the lattice cell `cell`, tumbling by
// `phase` about its upright axis. Its sprite sits on its middle.
fn shard(p: vec2<f32>, cell: vec2<f32>, phase: f32, half: f32, px: f32) -> vec4<f32> {
    let size = 1.0 / (px * params.out_height);
    var corners = shard_corners(i32(cell.x), i32(cell.y), i32(half), params.seed);
    let middle = (corners[0] + corners[1] + corners[2]) / 3.0;
    let turn = cos(phase);
    let thin = select(-1.0, 1.0, turn >= 0.0) * max(abs(turn), 0.05);
    let q = middle + vec2<f32>(p.x / thin, -p.y) * size;
    let d = inside_shard(q, corners) * abs(thin);
    let one = 1.0 / params.out_height;
    let cover = smoothstep(-0.5 * one, 0.7 * one, d);
    // Its edge catches the light, and its face does as it turns past.
    let facing = pow(abs(sin(phase * 1.5 + half + 0.7 * p.y)), 14.0) * smoothstep(0.02, 0.3, abs(phase));
    own_light = vec3<f32>(0.6, 0.75, 0.9) * (0.6 * (1.0 - smoothstep(0.0, 0.006, d)) + 0.55 * facing);
    let askew = shard_askew(i32(cell.x), i32(cell.y), i32(half), params.seed);
    var color = picture_at(q + askew * 0.035) * (1.0 + 0.34 * askew.x) * (0.62 + 0.38 * abs(turn));
    if turn < 0.0 {
        // The back of it is silvered.
        color = mix(vec3<f32>(0.10, 0.12, 0.15), vec3<f32>(0.42, 0.47, 0.54), smoothstep(-0.6, 0.6, p.y + 0.4 * p.x));
    }
    return vec4<f32>(color, cover);
}

// A drop of water, falling along its length: it shows what is behind it
// upside down, with a light in its corner.
fn drop(p: vec2<f32>, at: vec2<f32>, px: f32, up: vec2<f32>) -> vec4<f32> {
    let narrow = mix(1.0, 0.42, smoothstep(-0.1, 0.95, -p.y));
    let r = length(vec2<f32>(p.x / (0.62 * narrow), p.y / 0.92));
    let cover = 1.0 - smoothstep(1.0 - 1.6 * px, 1.0 + 1.6 * px, r);
    let size = 1.0 / (px * params.out_height);
    let bent = picture_at(at + vec2<f32>(-p.x, p.y) * size * 2.4);
    let light = normalize(0.8 * up - 0.6 * vec2<f32>(up.y, -up.x));
    let glint = 1.0 - smoothstep(0.05, 0.3, length(p - light * 0.34));
    own_light = vec3<f32>(0.7, 0.95, 1.1) * (1.3 * glint + 0.35 * smoothstep(0.7, 1.0, r));
    return vec4<f32>(bent * vec3<f32>(0.5, 0.8, 0.95) + vec3<f32>(0.01, 0.05, 0.075), cover * 0.92);
}

// A flying spark: a streak of light along its flight, `long` times as long as
// it is wide, hottest at its head.
fn spark(p: vec2<f32>, heat: f32, long: f32) -> vec4<f32> {
    let along = clamp(0.5 + 0.5 * p.y / 0.94, 0.0, 1.0);
    let wide = 0.9 / max(long, 1.0) * (0.25 + 0.75 * along);
    let d = length(vec2<f32>(p.x, max(abs(p.y) - 0.9, 0.0))) / wide;
    let core = exp(-d * d * 5.0) * along;
    let halo = exp(-d * 1.4) * along * along * 0.35;
    if heat < 0.0 {
        let c = cold(heat);
        return vec4<f32>(c.core * core + c.halo * halo, 0.4 * core);
    }
    return vec4<f32>(mix(vec3<f32>(2.0, 0.32, 0.03), vec3<f32>(5.0, 2.5, 0.8), heat * along) * core + vec3<f32>(1.0, 0.22, 0.03) * halo, 0.4 * core);
}

// How far `p` is outside a heart about as wide as the sprite.
fn heart_edge(p: vec2<f32>) -> f32 {
    let q = vec2<f32>(abs(p.x), p.y + 0.62) / 1.24;
    if q.x + q.y > 1.0 {
        return (length(q - vec2<f32>(0.25, 0.75)) - 0.35355) * 1.24;
    }
    let low = q - vec2<f32>(0.0, 1.0);
    let side = q - 0.5 * max(q.x + q.y, 0.0);
    return sqrt(min(dot(low, low), dot(side, side))) * sign(q.x - q.y) * 1.24;
}

// A glossy heart that beats with `phase`; at `line` 1 only its outline.
fn heart(p: vec2<f32>, phase: f32, line: f32, px: f32) -> vec4<f32> {
    let beat = 1.0 + 0.07 * sin(phase);
    let at = p * 1.25 / beat;
    let d = heart_edge(at);
    let body = 1.0 - smoothstep(-px, 1.5 * px, d);
    if line > 0.5 {
        let edge = exp(-abs(d) / max(0.022, px));
        let round = exp(-abs(d) * 9.0) * (1.0 - smoothstep(0.75, 1.08, length(p)));
        return vec4<f32>(vec3<f32>(3.6, 0.9, 1.9) * edge + vec3<f32>(1.1, 0.08, 0.34) * round * 0.6, 0.6 * edge);
    }
    let deep = clamp(-d * 2.6, 0.0, 1.0);
    var light = mix(vec3<f32>(1.5, 0.10, 0.36), vec3<f32>(2.0, 0.34, 0.75), smoothstep(-0.5, 0.6, at.y)) * (0.75 + 0.5 * deep);
    let gloss = 1.0 - smoothstep(0.08, 0.2, length((at - vec2<f32>(-0.32, 0.3)) * vec2<f32>(1.0, 1.35)));
    light += vec3<f32>(2.0, 1.5, 1.8) * gloss * 0.8;
    light += vec3<f32>(1.6, 0.4, 0.8) * exp(-abs(d) * 26.0) * 0.4;
    let halo = exp(-max(d, 0.0) * 7.0) * (1.0 - body) * (1.0 - smoothstep(0.75, 1.08, length(p)));
    return vec4<f32>(light * body + vec3<f32>(1.1, 0.08, 0.34) * halo * 0.4, body * 0.92 + 0.12 * halo);
}

// A line of light `d` from its middle.
fn drawn(d: f32, wide: f32, px: f32) -> f32 {
    return 1.0 - smoothstep(wide, wide + 1.6 * px, abs(d));
}

// The edge of a square turned by `a`, whose sides are `r` from the middle.
fn square(p: vec2<f32>, a: f32, r: f32) -> f32 {
    let q = abs(vec2<f32>(cos(a) * p.x + sin(a) * p.y, cos(a) * p.y - sin(a) * p.x));
    return max(q.x, q.y) - r;
}

// A shield of burning lines: rings, two squares and a row of signs between
// them, turning against each other, drawn `open` of the way out.
fn mandala(p: vec2<f32>, time: f32, open: f32, px: f32) -> vec4<f32> {
    let grown = max(1.0 - pow(1.0 - clamp(open, 0.0, 1.0), 3.0), 0.02);
    let q = p / grown;
    let one = px / grown;
    let r = length(q);
    if r > 1.1 {
        return vec4<f32>(0.0);
    }
    let a = atan2(q.y, q.x);
    let wide = 0.009;
    var line = drawn(r - 0.95, wide * 1.5, one) + drawn(r - 0.88, wide * 0.7, one) + drawn(r - 0.66, wide, one) + drawn(r - 0.24, wide, one) + 0.6 * drawn(r - 0.19, wide * 0.6, one);
    let turn = time * 0.7;
    line += drawn(square(q, turn, 0.466), wide, one) * step(r, 0.67) + drawn(square(q, turn + 0.7853982, 0.466), wide, one) * step(r, 0.67);
    line += 0.7 * drawn(square(q, -turn * 1.4, 0.33), wide * 0.7, one) * step(r, 0.47);
    // Signs in the band between the rings, each its own strokes.
    let slot = (a - time * 0.45) / 6.2831853 * 24.0;
    let n = ((i32(floor(slot)) % 24) + 24) % 24;
    let cell = vec2<f32>(fract(slot) - 0.5, (r - 0.77) / 0.17);
    if abs(cell.y) < 0.5 && abs(cell.x) < 0.36 {
        let g = floor((cell + vec2<f32>(0.36, 0.5)) / vec2<f32>(0.24, 0.25));
        line += 0.85 * step(0.5, hash2(i32(g.x) + n * 7, i32(g.y), 211u)) * smoothstep(0.36, 0.3, abs(cell.x));
    }
    // Spokes from the middle ring out to the signs.
    let spoke = abs(fract((a + turn) / 6.2831853 * 8.0) - 0.5) / 8.0 * 6.2831853 * r;
    line += 0.7 * (1.0 - smoothstep(wide * 0.6, wide * 0.6 + 1.6 * one, spoke)) * step(0.24, r) * step(r, 0.42);
    line = min(line, 1.4);
    // It burns unevenly, brightest at its rim.
    let rough = fbm(q * 6.0 + vec2<f32>(time * 0.8, -time * 1.3), 215u);
    let veil = (0.05 + 0.16 * smoothstep(0.55, 0.95, r)) * step(r, 0.95) * (0.5 + rough);
    let halo = exp(-abs(r - 0.95) * 22.0) * 0.5 * (1.0 - smoothstep(1.0, 1.1, r));
    let light = vec3<f32>(3.6, 1.45, 0.22) * line * (0.55 + 0.9 * rough) + vec3<f32>(1.6, 0.42, 0.03) * (veil + halo);
    return vec4<f32>(light, min(0.75 * line + 0.12 * halo + veil * 0.8, 0.9)) * smoothstep(0.0, 0.15, open);
}

// Blue, which draws everything in, or Red at `red` 1, which throws it off: a
// small dense ball, LAPSE_R across the quad, with arms of light spiralling
// into the one and spikes bursting from the other.
const LAPSE_R: f32 = 0.3;

fn lapse(p: vec2<f32>, time: f32, red: f32, seed: f32) -> vec4<f32> {
    let s = u32(seed * 997.0);
    let long = length(p);
    let r = long / LAPSE_R;
    let turn = p / max(long, 1e-4);
    let far = log(max(r, 0.03));
    let deep = mix(vec3<f32>(0.01, 0.12, 1.7), vec3<f32>(1.8, 0.01, 0.03), red);
    let mid = mix(vec3<f32>(0.12, 0.8, 3.2), vec3<f32>(3.6, 0.07, 0.1), red);
    let hot = mix(vec3<f32>(3.2, 4.8, 7.0), vec3<f32>(7.0, 3.0, 2.9), red);
    // Blue winds up tight and streams inward; Red boils straight out.
    let twist = mix(2.3, 0.35, red) * far + time * mix(4.0, 1.2, red);
    let c = cos(twist);
    let sn = sin(twist);
    let wound = vec2<f32>(c * turn.x - sn * turn.y, sn * turn.x + c * turn.y);
    let flow = mix(1.0, -1.0, red) * time * 4.0;
    let one = 1.0 - abs(2.0 * deep_noise(wound * 2.4, far * 1.7 + flow, s) - 1.0);
    let two = 1.0 - abs(2.0 * deep_noise(wound * 5.0, far * 2.4 + flow * 1.6, s + 7u) - 1.0);
    let strands = smoothstep(0.6, 0.98, one) + 0.6 * smoothstep(0.66, 0.98, two);

    let edge = 1.0 + 0.1 * red * (deep_noise(turn * 5.0, time * 5.0, s + 3u) - 0.5);
    let body = 1.0 - smoothstep(0.92, 1.06, r / edge);
    var light = (deep + mid * strands * smoothstep(0.1, 0.6, r) + mid * 0.9 * exp(-abs(r - 0.93) * 12.0) + hot * exp(-r * r * 9.0)) * body;

    let outside = (1.0 - body) * (1.0 - smoothstep(0.6, 1.0, long));
    let spoke = deep_noise(turn * 7.0, time * 4.0, s + 17u);
    let spikes = smoothstep(0.52, 0.92, spoke) * exp(-(r - 1.0) * mix(3.0, 1.0, spoke));
    let arms = strands * exp(-(r - 1.0) * 1.3) * 0.8;
    let thrown = mix(arms, spikes * 1.5, red) * outside;
    let halo = exp(-(r - 1.0) * 1.8) * outside;
    light += mid * thrown + deep * halo * 0.5;
    return vec4<f32>(light, min(body * 0.95 + 0.45 * thrown + 0.18 * halo, 1.0));
}

// Hollow Purple: a sphere HOLLOW_R across the quad, dark violet inside, with
// veins of light winding down into it and a thin rim that burns white.
// `rush` is how fast it comes, 0..1, and `thin` how far it has worn away.
const HOLLOW_R: f32 = 0.5;

fn hollow(p: vec2<f32>, time: f32, rush: f32, thin: f32, seed: f32) -> vec4<f32> {
    let s = u32(seed * 997.0);
    let long = length(p);
    let turn = p / max(long, 1e-4);
    let far = log(max(long / HOLLOW_R, 0.02));
    let twist = mix(1.5, 0.6, rush) * far - time * 1.7;
    let c = cos(twist);
    let sn = sin(twist);
    let wound = vec2<f32>(c * turn.x - sn * turn.y, sn * turn.x + c * turn.y);
    let flow = time * mix(1.6, 5.0, rush);
    // Its edge licks like a flame.
    let rough = deep_noise(wound * 2.2, far - flow, s) - 0.5;
    let fine = deep_noise(wound * 6.0, far * 2.0 - flow * 1.7, s + 3u) - 0.5;
    let x = long / HOLLOW_R / (1.0 + 0.09 * rough + 0.07 * fine);
    let body = 1.0 - smoothstep(0.96, 1.03, x);
    let one = 1.0 - abs(2.0 * deep_noise(wound * 3.0, far * 1.6 - flow, s + 7u) - 1.0);
    let two = 1.0 - abs(2.0 * deep_noise(wound.yx * 6.5, far * 2.2 - flow * 1.5, s + 11u) - 1.0);
    let veins = smoothstep(0.7, 0.99, one) + 0.6 * smoothstep(0.74, 0.99, two);

    let shell = pow(clamp(x, 0.0, 1.0), 5.0);
    var light = vec3<f32>(0.03, 0.002, 0.1);
    light += vec3<f32>(0.6, 0.04, 1.6) * veins * (0.12 + 0.9 * x * x);
    light += vec3<f32>(0.95, 0.07, 2.3) * shell * shell;
    light += vec3<f32>(4.6, 2.6, 5.6) * exp(-abs(x - 0.965) * 34.0);
    // A last glimmer of what went into it, deep down.
    light += vec3<f32>(3.0, 1.5, 4.6) * exp(-x * x * 34.0) * (1.0 - rush);
    light *= body;

    let outside = (1.0 - body) * (1.0 - smoothstep(0.66, 1.0, long));
    let tongues = smoothstep(0.4, 0.85, deep_noise(wound * 4.0, far * 1.4 - flow * 1.3, s + 19u)) * exp(-(x - 1.0) * 3.0) * outside;
    let halo = exp(-(x - 1.0) * 3.6) * outside;
    light += vec3<f32>(1.5, 0.16, 2.9) * tongues + vec3<f32>(0.4, 0.03, 1.0) * halo;
    var cover = min(body * 0.97 + 0.5 * tongues + 0.3 * halo, 1.0);

    if thin > 0.0 {
        // Noise eats it, its torn edges still burning.
        let n = fbm(p * 9.0 + vec2<f32>(0.0, time * 0.5), s + 23u);
        let front = thin * 1.3 - 0.1;
        let left = smoothstep(front - 0.05, front + 0.09, n);
        light = light * left + vec3<f32>(0.8, 0.06, 1.7) * exp(-abs(n - front) * 60.0) * body * (1.0 - thin);
        cover *= left;
    }
    return vec4<f32>(light, cover);
}

// A glint: a bright point with four long thin rays.
fn glint(p: vec2<f32>, colour: f32, px: f32) -> vec4<f32> {
    let c = cold(colour);
    let q = abs(p);
    let thin = min(55.0, 0.7 / px);
    let rays = exp(-q.x * thin) * pow(max(1.0 - q.y, 0.0), 3.0) + exp(-q.y * thin) * pow(max(1.0 - q.x, 0.0), 3.0);
    let r = length(p);
    let core = exp(-r * r * 70.0);
    let halo = exp(-r * 6.0) * (1.0 - smoothstep(0.6, 1.0, r));
    return vec4<f32>(c.core * 1.3 * (rays + core) + c.halo * halo, min(0.7 * (rays + core), 0.9));
}

// A ring of air blown out along a shot, seen `flat` of the way round from its
// edge.
fn air_ring(p: vec2<f32>, flat_: f32, colour: f32, px: f32) -> vec4<f32> {
    let c = cold(colour);
    let q = vec2<f32>(p.x, p.y / max(flat_, 0.08));
    let r = length(q);
    let steep = length(vec2<f32>(q.x, q.y / max(flat_, 0.08))) / max(r, 1e-4);
    let d = abs(r - 0.88) / max(steep, 1e-4);
    let line = exp(-d / max(0.022, px));
    return vec4<f32>(c.core * line * 0.8 + c.halo * exp(-d * 13.0) * step(r, 1.3), 0.5 * line) * (1.0 - smoothstep(0.95, 1.08, length(p)));
}

// A ball of spirit energy: white-hot, in a skin of blue flame, that streams
// out behind it as it flies the way it points. `tail` is how long that is,
// 0..1; the ball is SPIRIT_R across the quad.
const SPIRIT_R: f32 = 0.36;

fn spirit(p: vec2<f32>, time: f32, tail: f32, seed: f32) -> vec4<f32> {
    let s = u32(seed * 997.0);
    let q = p - vec2<f32>(0.0, 0.55 * tail);
    let r = length(q) / SPIRIT_R;
    let turn = q / max(length(q), 1e-4);
    let lick = deep_noise(turn * 3.2 + vec2<f32>(0.0, time * 3.0), time * 4.0, s) - 0.5;
    var x = r * (1.0 - 0.16 * lick);
    var fading = 1.0;
    if q.y < 0.0 && tail > 0.0 {
        let along = -q.y / (1.5 * tail);
        let torn = fbm(vec2<f32>(q.x * 7.0, q.y * 3.5 + time * 9.0), s + 5u) - 0.5;
        let wide = SPIRIT_R * pow(max(1.0 - along, 0.0), 0.75) * (1.0 + 0.9 * torn * min(along * 3.0, 1.0));
        let behind = abs(q.x + 0.12 * torn * along) / max(wide, 1e-3);
        if behind < x {
            x = behind;
            fading = 1.0 - 0.75 * smoothstep(0.0, 1.0, along);
        }
    }
    let body = 1.0 - smoothstep(0.86, 1.08, x);
    var light = vec3<f32>(0.06, 0.55, 2.6) + vec3<f32>(0.4, 1.7, 3.6) * smoothstep(0.95, 0.45, x);
    light += vec3<f32>(4.6, 5.4, 6.0) * smoothstep(0.72, 0.15, x) * fading;
    light += vec3<f32>(0.3, 1.2, 2.6) * exp(-abs(x - 0.9) * 10.0);
    light *= body * fading;
    let halo = exp(-max(r - 0.9, 0.0) * 2.6) * (1.0 - body) * (1.0 - smoothstep(0.7, 1.0, length(p)));
    return vec4<f32>(light + vec3<f32>(0.05, 0.4, 1.7) * halo * 0.8, min(body * fading * 0.95 + 0.2 * halo, 1.0));
}

// What a sprite covers, in its colour, and the light it gives; alpha hides
// what is behind it in both.
struct SpriteFsOut {
    @location(0) picture: vec4<f32>,
    @location(1) light: vec4<f32>,
};

const BLUR_SAMPLES: i32 = 8;

// Noise that differs from pixel to pixel, so the blur samples turn into
// fine grain instead of separate copies of the shape.
fn pixel_noise(frag: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(frag, vec2<f32>(0.06711056, 0.00583715))));
}

const STREAK_INK: vec3<f32> = vec3<f32>(0.004, 0.006, 0.016);
const STREAK_PALE: vec3<f32> = vec3<f32>(0.86, 0.94, 1.0);

// An upright speed line, widest in the middle and drawn to a point at both
// ends: ink at `colour` 0 and pale at 1, premultiplied by its cover. Where it
// is finer than a pixel it grows fainter rather than breaking up.
fn streak(p: vec2<f32>, half_length: f32, half_width: f32, colour: f32, px: f32) -> SpriteFsOut {
    let along = p.y / half_length;
    if abs(along) >= 1.0 {
        return SpriteFsOut();
    }
    let taper = 1.0 - along * along;
    let wide = half_width * taper;
    let drawn = max(wide, 0.7 * px);
    let cover = (1.0 - smoothstep(drawn - 0.7 * px, drawn + 0.7 * px, abs(p.x))) * (wide / max(drawn, 1e-6));
    // Pale lines have a little cool light about them.
    let halo = colour * 0.16 * taper * pow(max(1.0 - abs(p.x), 0.0), 3.0);
    return SpriteFsOut(vec4<f32>(mix(STREAK_INK, STREAK_PALE, colour) * cover, cover), vec4<f32>(vec3<f32>(0.2, 0.45, 1.0) * halo, cover));
}

@fragment
fn fs_sprite(in: SpriteOut) -> SpriteFsOut {
    let phase = in.info.x;
    let kind = in.info.z;
    let seed = in.info.w;
    var out: SpriteFsOut;
    if kind > 10.5 && kind < 13.5 {
        // Pieces of the picture itself.
        var piece = vec4<f32>(0.0);
        if kind < 11.5 {
            piece = dust(in.local, in.extra, phase, seed, in.px);
        } else if kind < 12.5 {
            piece = shard(in.local, in.extra, phase, seed, in.px);
        } else {
            piece = drop(in.local, in.pos.xy / params.out_height, in.px, in.up);
        }
        let a = piece.a * in.info.y;
        return SpriteFsOut(vec4<f32>(piece.rgb * a, a), vec4<f32>(own_light * a, a));
    }
    if kind > 4.5 {
        if kind > 8.5 && kind < 9.5 {
            let line = streak(in.local, in.extra.x, phase, in.extra.y, in.px);
            return SpriteFsOut(line.picture * in.info.y, line.light * in.info.y);
        }
        // Light. Embers and bolts only add it; the rest also cover what is
        // behind them, by their alpha, so they show on a bright wall too.
        var light = vec4<f32>(0.0);
        if kind < 5.5 {
            light = vec4<f32>(ember_light(in.local, in.extra.x, seed), 0.0);
        } else if kind < 6.5 {
            light = vec4<f32>(bolt_light(in.local, in.extra.x, in.extra.y, seed, in.px), 0.0);
        } else if kind < 7.5 {
            light = orb(in.local, phase, in.extra.x, seed, in.px);
            if in.extra.y > 0.5 {
                light *= 1.0 - 0.94 * finger(in.pos.xy / params.out_height);
            }
        } else if kind < 8.5 {
            light = beam(in.local, in.extra.x, phase, seed);
        } else if kind < 10.5 {
            light = arc(in.local, in.extra.x, seed, in.px);
        } else if kind < 14.5 {
            light = spark(in.local, in.extra.x, in.extra.y);
        } else if kind < 15.5 {
            light = heart(in.local, phase, in.extra.y, in.px);
        } else if kind < 16.5 {
            // Tipped away from the camera, it is squashed the way it points.
            light = mandala(vec2<f32>(in.local.x, in.local.y / (1.0 - in.extra.y)), phase, in.extra.x, in.px);
        } else if kind < 17.5 {
            light = hollow(in.local, phase, in.extra.x, in.extra.y, seed);
        } else if kind < 18.5 {
            light = lapse(in.local, phase, in.extra.x, seed);
        } else if kind < 19.5 {
            light = glint(in.local, in.extra.x, in.px);
        } else if kind < 20.5 {
            light = air_ring(in.local, in.extra.y, in.extra.x, in.px);
        } else {
            light = spirit(in.local, phase, in.extra.x, seed);
        }
        out.light = light * in.info.y;
        out.picture = vec4<f32>(0.0, 0.0, 0.0, out.light.a);
        return out;
    }
    var cover = 0.0;
    var color = vec3<f32>(0.0);
    if kind > 1.5 && kind < 2.5 {
        // Smoke is soft and slow enough to need no motion blur.
        let smoke = puff(in.local, phase, in.extra.x, in.extra.y, seed, in.px, in.up);
        cover = smoke.a;
        color = smoke.rgb;
    } else {
        // Average coverage along the motion during the shutter: motion blur.
        let jitter = pixel_noise(in.pos.xy);
        // Depth, told from a crow's size: the big ones near the camera are
        // out of focus, the small ones farther off are hazed by the air.
        let size = 1.0 / (in.px * params.out_height);
        let soft = in.px * (1.0 + 7.0 * smoothstep(0.062, 0.088, size));
        let far = 1.0 - smoothstep(0.042, 0.064, size);
        for (var i = 0; i < BLUR_SAMPLES; i++) {
            let o = in.blur * ((f32(i) + jitter) / f32(BLUR_SAMPLES) - 0.5);
            let p = in.local - o;
            if kind < 0.5 {
                let b = bird_shape(p, phase, seed, in.extra.x, in.extra.y, in.up);
                let c = clamp(0.5 - b.x / soft, 0.0, 1.0);
                cover += c;
                color += c * mix(bird_color(p, b, seed, in.px), vec3<f32>(0.085, 0.09, 0.11), 0.6 * far);
            } else {
                cover += clamp(0.5 - shape(p, kind, phase, seed) / in.px, 0.0, 1.0);
            }
        }
        if kind < 0.5 {
            color /= max(cover, 1e-3);
        } else if kind < 1.5 {
            // A pale quill down a dark feather.
            let x = in.local.x - 0.22 * in.local.y * in.local.y;
            color = mix(vec3<f32>(0.012, 0.012, 0.018), vec3<f32>(0.07, 0.07, 0.09), 1.0 - smoothstep(0.02, 0.06, abs(x)));
        } else if kind < 3.5 {
            color = log_color(in.local, seed);
        } else {
            color = petal_color(in.local, phase, seed);
        }
        cover /= f32(BLUR_SAMPLES);
    }
    let a = cover * in.info.y;
    out.picture = vec4<f32>(color * a, a);
    out.light = vec4<f32>(0.0, 0.0, 0.0, a);
    return out;
}
