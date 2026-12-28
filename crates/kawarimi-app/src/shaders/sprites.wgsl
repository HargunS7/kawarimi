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

// Light from a glowing speck: a bright middle and a soft halo.
fn ember_light(p: vec2<f32>, heat: f32, seed: f32) -> vec3<f32> {
    let r = length(p);
    let core = 1.0 - smoothstep(0.12, 0.34, r);
    let halo = pow(max(1.0 - r, 0.0), 2.6) * 0.4;
    if heat < 0.0 {
        return vec3<f32>(1.6, 2.6, 4.5) * core + vec3<f32>(0.15, 0.4, 1.3) * halo;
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

// A crackling arc from one end of the sprite to the other: see `bolt_path`.
fn arc(p: vec2<f32>, seed: f32, px: f32) -> vec4<f32> {
    if abs(p.y) > 1.0 {
        return vec4<f32>(0.0);
    }
    let d = abs(p.x - bolt_path(p.y, u32(seed * 65535.0)) * 1.3) * 0.8;
    let thin = max(1.1 * px, 0.01) * (1.0 - 0.4 * abs(p.y));
    let core = 1.0 - smoothstep(thin, thin + 1.2 * px, d);
    let blue = 1.0 - smoothstep(thin * 1.8, thin * 4.0 + 2.0 * px, d);
    let glow = exp(-d / max(px * 8.0, 0.045));
    let color = mix(vec3<f32>(0.08, 0.4, 2.2), vec3<f32>(2.4, 3.2, 5.0), core);
    let cover = max(core, blue * 0.75);
    let taper = 1.0 - smoothstep(0.86, 1.0, abs(p.y));
    return vec4<f32>((color * cover + vec3<f32>(0.05, 0.22, 0.9) * glow * 0.55) * taper, cover * taper);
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
        } else {
            light = arc(in.local, seed, in.px);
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
