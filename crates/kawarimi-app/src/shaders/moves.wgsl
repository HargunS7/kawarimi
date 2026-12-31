// The ways of leaving that need more than one edge crossing the picture: see
// `Edge` in src/effects/mod.rs. Needs composite.wgsl.
//
// Each is a timeline in `k`, `params.swept`: the camera's own picture at 0,
// and at 1 the background where the person is. `behind` is that background
// here, `q` the place in height units.

// The picture with the person taken out as much as `gone`: a photo of the
// room is there all round them.
fn emptied(uv: vec2<f32>, camera: vec3<f32>, behind: vec3<f32>, gone: f32) -> vec3<f32> {
    return mix(mix(camera, behind, params.whole * params.photo), behind, region_at(uv) * gone);
}

// The person's shape at `q`, in height units, and nothing past the picture's
// top and sides. They go on below it.
fn figure_at(q: vec2<f32>) -> f32 {
    if q.y < 0.0 || q.x < 0.0 || q.x > params.aspect {
        return 0.0;
    }
    return shape_at(q / vec2<f32>(params.aspect, 1.0));
}

fn picture_at(q: vec2<f32>) -> vec3<f32> {
    return camera_at(q / vec2<f32>(params.aspect, 1.0));
}

// Stars that stream out from the middle of a sky, `cells` of them round it:
// `turn` is the direction from the middle and `far` the log of the distance.
fn stars(angle: f32, far: f32, cells: f32, speed: f32, s: u32) -> f32 {
    let g = vec2<f32>((angle / 6.2831853 + 0.5) * cells, far * cells * 0.16 - params.time * speed);
    let cell = floor(g);
    let ix = i32(cell.x);
    let iy = i32(cell.y);
    if hash2(ix, iy, s) < 0.55 {
        return 0.0;
    }
    let at = vec2<f32>(0.25 + 0.5 * hash2(ix, iy, s + 1u), 0.3 + 0.4 * hash2(ix, iy, s + 2u));
    let d = (g - cell - at) * vec2<f32>(1.0, 0.36);
    return smoothstep(0.17, 0.0, length(d)) * (0.3 + 0.7 * hash2(ix, iy, s + 3u));
}

// The inside of the Infinite Void at `rel` from its middle: its colour, with
// its light in `glow`, `seen` of it.
fn void_sky(rel: vec2<f32>, seen: f32) -> vec3<f32> {
    let r = max(length(rel), 1e-3);
    let turn = rel / r;
    let angle = atan2(rel.y, rel.x);
    let far = log(r);
    // Clouds wound round the hole, slower farther out.
    let twist = 1.6 * far - params.time * 0.35;
    let wound = vec2<f32>(cos(twist) * turn.x - sin(twist) * turn.y, sin(twist) * turn.x + cos(twist) * turn.y);
    let cloud = fbm(wound * 2.3 + vec2<f32>(far * 1.7, -params.time * 0.25), params.seed + 21u);
    let fine = fbm(wound * 6.0 + vec2<f32>(-far * 3.0, params.time * 0.4), params.seed + 25u);
    let hole = 0.3;
    let open = smoothstep(hole, hole * 1.9, r);
    var sky = vec3<f32>(0.004, 0.005, 0.016);
    let mist = smoothstep(0.42, 0.8, cloud) * open;
    var light = mix(vec3<f32>(0.05, 0.10, 0.55), vec3<f32>(0.42, 0.10, 0.62), smoothstep(0.35, 0.65, fine)) * mist * (0.25 + 1.1 * fine) * 0.8;
    light += vec3<f32>(0.85, 0.95, 1.3) * 0.95 * open * (stars(angle, far, 60.0, 0.9, params.seed + 31u) + 0.6 * stars(angle, far, 130.0, 0.6, params.seed + 37u));
    // The ring of light round the hole, and the bright disc that crosses it.
    let ring = exp(-abs(r - hole) * 95.0) * 1.7 + exp(-abs(r - hole * 1.05) * 24.0) * 0.16;
    light += vec3<f32>(0.75, 0.9, 1.35) * ring * (0.75 + 0.5 * fine);
    let tilt = vec2<f32>(rel.x + 0.22 * rel.y, rel.y - 0.22 * rel.x);
    let across = abs(tilt.x);
    let disc = exp(-abs(tilt.y) * (75.0 - 40.0 * smoothstep(0.3, 1.0, across))) * smoothstep(0.9, 0.3, across) * smoothstep(hole * 0.75, hole * 1.1, across);
    light += vec3<f32>(1.2, 1.0, 1.4) * disc * (0.5 + 0.9 * fine);
    glow += light * seen;
    return sky * seen;
}

// Infinite Void: a sphere of space opens round the person and swallows the
// room, they turn to starlight in it, and it closes on nobody.
fn void_at(uv: vec2<f32>, camera: vec3<f32>, behind: vec3<f32>, q: vec2<f32>, k: f32) -> vec3<f32> {
    let rel = q - params.origin;
    let r = length(rel);
    let out = 1.0 - pow(1.0 - smoothstep(0.02, 0.32, k), 2.0);
    let shut = pow(smoothstep(0.68, 0.98, k), 1.5);
    let edge = 1.12 * params.reach * out * (1.0 - shut);
    let angle = atan2(rel.y, rel.x);
    let wavy = edge * (1.0 + 0.025 * sin(angle * 7.0 + params.time * 5.0) + 0.018 * sin(angle * 13.0 - params.time * 8.0));
    let there = smoothstep(0.02, 0.08, k) * (1.0 - smoothstep(0.92, 0.985, k));
    let rim = exp(-abs(r - wavy) / (0.008 + 0.016 * edge));
    glow += vec3<f32>(0.9, 1.3, 3.4) * rim * there;
    // Their light goes out over the sky before it closes.
    let going = smoothstep(0.38, 0.62, k);
    if r > wavy {
        if k < 0.5 {
            // Space bends the room round the edge.
            let bend = 0.05 * there * exp(-(r - wavy) * 9.0);
            return picture_at(q - rel / max(r, 1e-3) * bend);
        }
        return mix(emptied(uv, camera, behind, 1.0), vec3<f32>(0.0), 0.35 * exp(-(r - wavy) * 9.0) * there);
    }
    let d = fbm(q * 9.0, params.seed + 3u);
    let left = figure_at(q) * smoothstep(going * 1.1 - 0.08, going * 1.1, d + 0.02);
    let deep = smoothstep(0.0, 0.06, wavy - r);
    let sky = void_sky(rel, (1.0 - left) * deep);
    // The person stands dark against it, edged with its light, and turns to
    // light from the edges of what is left.
    var figure = camera * mix(vec3<f32>(1.0), vec3<f32>(0.46, 0.52, 0.78), out);
    let line = outline_at(uv, 0.007) * left;
    glow += vec3<f32>(0.35, 0.6, 1.5) * line * out;
    let turning = (1.0 - smoothstep(going * 1.1, going * 1.1 + 0.1, d)) * smoothstep(0.38, 0.42, k);
    glow += vec3<f32>(1.0, 1.6, 3.2) * turning * left;
    return mix(sky, figure, left);
}

const SHADOW_INK: vec3<f32> = vec3<f32>(0.004, 0.002, 0.012);
const SHADOW_LIGHT: vec3<f32> = vec3<f32>(0.55, 0.16, 1.9);

// Shadow Exchange: darkness climbs the person until they are a shadow with
// burning edges, which sinks into the floor. As SINK in effects/shadow.rs.
fn shadow_at(uv: vec2<f32>, camera: vec3<f32>, behind: vec3<f32>, q: vec2<f32>, k: f32) -> vec3<f32> {
    let sink = 1.12 * pow(smoothstep(0.42, 0.96, k), 1.5);
    let dark = smoothstep(0.02, 0.42, k);
    let sway = (fbm(vec2<f32>(q.x * 3.0, q.y * 5.0 + params.time * 1.6), params.seed + 1u) - 0.5) * 0.12 * smoothstep(0.4, 0.8, k);
    let from_q = q - vec2<f32>(sway, sink);
    let here = figure_at(from_q);
    // How far up them the darkness has come.
    let climb = (1.0 - from_q.y) + 0.22 * (fbm(from_q * 7.0, params.seed + 5u) - 0.5);
    let inked = smoothstep(climb - 0.02, climb + 0.05, dark * 1.4 - 0.12);
    let front = exp(-abs(dark * 1.4 - 0.12 - climb) * 26.0) * smoothstep(0.02, 0.1, k) * (1.0 - smoothstep(0.4, 0.46, k));

    let base = emptied(uv, camera, behind, max(inked, smoothstep(0.4, 0.44, k)));
    // Flames of shadow off the outline: how much of them is below.
    var flame = 0.0;
    if here < 1.0 {
        let bend = (value_noise(vec2<f32>(q.x * 6.0, q.y * 7.0 + params.time * 3.4), 41u) - 0.5) * 1.1;
        for (var i = 1; i <= 24; i++) {
            let d = 0.2 * f32(i) / 24.0;
            let foot = from_q + vec2<f32>(bend * d, d);
            let up = (1.0 - foot.y) + 0.1;
            flame = max(flame, figure_at(foot) * (1.0 - d / 0.2) * smoothstep(up - 0.05, up + 0.05, dark * 1.4));
        }
        let rough = fbm(vec2<f32>(q.x * 13.0, q.y * 6.0 + params.time * 3.8), 43u);
        flame = smoothstep(0.12, 0.6, flame * (0.45 + 1.1 * rough)) * (1.0 - here);
    }
    // The pool on the floor they go down into.
    let wave = fbm(vec2<f32>(q.x * 3.2 + params.time * 0.5, params.time * 0.9), params.seed + 9u);
    let high = 0.26 * smoothstep(0.24, 0.5, k) * (1.0 - smoothstep(0.86, 1.0, k)) * (0.45 + 1.1 * wave) * exp(-pow(abs(q.x - params.origin.x) / 0.75, 4.0));
    let depth = high - (1.0 - q.y);
    let pool = smoothstep(-0.035, 0.025, depth) * step(1e-3, high);

    let curl = smoothstep(0.52, 0.8, fbm(vec2<f32>(from_q.x * 9.0, from_q.y * 6.0 + params.time * 1.4), 47u));
    let ink = here * inked;
    let line = here * (1.0 - min(min(figure_at(from_q + vec2<f32>(0.007, 0.0)), figure_at(from_q - vec2<f32>(0.007, 0.0))), figure_at(from_q - vec2<f32>(0.0, 0.008))));
    glow += SHADOW_LIGHT * (0.022 * curl * ink + 0.75 * line * inked + 0.9 * front * here) * (1.0 - pool);
    // Violet where the flames and the pool thin out, black within.
    glow += SHADOW_LIGHT * (1.0 * flame * (1.0 - flame) + 1.1 * pool * (1.0 - pool) + 0.016 * pool * curl);
    var color = mix(base, mix(picture_at(from_q), SHADOW_INK, inked), here);
    color = mix(color, SHADOW_INK, 0.94 * flame);
    return mix(color, SHADOW_INK, 0.97 * pool);
}

const CUTS: i32 = 4;

// A cut across the person: the way across it, and how far from the origin.
fn cut_at(i: i32) -> vec3<f32> {
    var angles = array<f32, 4>(1.02, 2.2, 1.45, 0.62);
    var places = array<f32, 4>(-0.03, 0.10, 0.27, 0.13);
    let a = angles[i] + 0.3 * (hash2(i, 1, params.seed) - 0.5);
    return vec3<f32>(cos(a), sin(a), places[i] + 0.06 * (hash2(i, 2, params.seed) - 0.5));
}

// Cleave: slashes nobody sees made cross the person one after another, and a
// moment later they come apart along them.
fn cleave_at(uv: vec2<f32>, camera: vec3<f32>, behind: vec3<f32>, q: vec2<f32>, k: f32) -> vec3<f32> {
    let rel = q - params.origin;
    let open = smoothstep(0.42, 1.0, k);
    // The slashes: each a bright line drawn across in no time, then fading.
    for (var i = 0; i < CUTS; i++) {
        let cut = cut_at(i);
        let since = k - 0.05 - 0.085 * f32(i);
        if since <= 0.0 || since > 0.3 {
            continue;
        }
        let along = (dot(rel, vec2<f32>(-cut.y, cut.x)) + 0.95) / 1.9;
        let drawn = smoothstep(0.0, 0.05, since) * 1.1;
        let taper = max(1.0 - pow(abs(2.0 * along - 1.0), 3.0), 0.0) * step(0.0, along) * step(along, 1.0);
        let d = abs(dot(rel, cut.xy) - cut.z);
        let thin = 0.0055 * taper * (1.0 - smoothstep(0.03, 0.3, since));
        // Never thinner than the output can show: dimmer instead.
        let wide = max(thin, 1.4 / params.out_height);
        let shown = step(along, drawn) * thin / wide;
        glow += shown * (vec3<f32>(5.0, 4.4, 4.4) * smoothstep(wide, wide * 0.4, d) + vec3<f32>(1.3, 0.05, 0.08) * exp(-d / (0.4 * wide + 0.007)) * taper * (1.0 - smoothstep(0.05, 0.3, since)));
    }
    var color = emptied(uv, camera, behind, smoothstep(0.42, 0.45, k));
    if open <= 0.0 {
        return color;
    }
    // Which piece of them is here: pieces move whole, so look at where this
    // place would have come from in each, and whether it is in that piece.
    for (var piece = 0; piece < 16; piece++) {
        var shift = vec2<f32>(0.0);
        for (var i = 0; i < CUTS; i++) {
            let side = select(-1.0, 1.0, ((piece >> u32(i)) & 1) == 1);
            let cut = cut_at(i);
            shift += side * cut.xy * (0.032 * smoothstep(0.0, 0.25, open) + 0.05 * open);
            // The two sides slip along the cut too.
            shift += side * vec2<f32>(-cut.y, cut.x) * 0.022 * open;
        }
        let late = hash2(piece, 3, params.seed);
        let falling = max(open - 0.14 - 0.12 * late, 0.0);
        shift.y += 2.1 * falling * falling;
        let from_q = q - shift;
        var edge = 1.0;
        var within = true;
        for (var i = 0; i < CUTS; i++) {
            let cut = cut_at(i);
            let d = dot(from_q - params.origin, cut.xy) - cut.z;
            if (d > 0.0) != (((piece >> u32(i)) & 1) == 1) {
                within = false;
                break;
            }
            edge = min(edge, abs(d));
        }
        if !within {
            continue;
        }
        let here = figure_at(from_q) * smoothstep(0.0, 1.5 / params.out_height, edge);
        if here <= 0.0 {
            continue;
        }
        // What is left goes to ash before it is out of sight.
        let ash = smoothstep(0.55, 0.98, open);
        let d = fbm(from_q * 14.0, params.seed + 17u);
        let kept = here * smoothstep(ash * 1.15 - 0.1, ash * 1.15, d + 0.02);
        let hot = exp(-edge * 190.0) * (1.0 - smoothstep(0.25, 0.8, open));
        glow *= 1.0 - kept;
        glow += (vec3<f32>(2.6, 0.12, 0.1) * hot + vec3<f32>(1.6, 0.12, 0.06) * (1.0 - smoothstep(ash * 1.15, ash * 1.15 + 0.07, d)) * step(0.01, ash)) * kept;
        color = mix(color, picture_at(from_q) * (1.0 - 0.45 * open), kept);
    }
    return color;
}

// Flash Step: the person is off to the side in a smear, and the images they
// leave behind come apart in lines. As in effects/step.rs.
fn step_at(uv: vec2<f32>, camera: vec3<f32>, behind: vec3<f32>, q: vec2<f32>, k: f32) -> vec3<f32> {
    let way = select(1.0, -1.0, params.origin.x > 0.5 * params.aspect);
    let dash = smoothstep(0.16, 0.62, k);
    let far = 1.35 * params.aspect;
    let moved = far * dash * dash;
    var color = emptied(uv, camera, behind, smoothstep(0.1, 0.17, k));
    // The images left on the way, the last to be left the last to go.
    for (var i = 0; i < 4; i++) {
        let at = 0.21 * f32(i);
        let born = 0.18 + 0.075 * f32(i);
        let age = (k - born) / (0.5 + 0.03 * f32(i));
        if age <= 0.0 || age >= 1.0 {
            continue;
        }
        // Lines of it slip away, some sooner than others.
        let row = i32(floor(q.y * 110.0));
        let when = 0.2 + 0.68 * mix(hash2(row, i, params.seed), value_noise(vec2<f32>(q.y * 9.0, f32(i)), params.seed + 4u), 0.55);
        let slip = max(age - when + 0.25, 0.0);
        let from_q = q - vec2<f32>(way * (at + 1.6 * slip * slip * (0.4 + hash2(row, i + 9, params.seed))), 0.0);
        let there = figure_at(from_q) * (1.0 - smoothstep(when, when + 0.1, age)) * (0.86 - 0.14 * f32(i));
        let grey = dot(picture_at(from_q), vec3<f32>(0.3, 0.55, 0.15));
        let ghost = mix(picture_at(from_q), grey * vec3<f32>(0.5, 0.72, 1.15), 0.25 + 0.6 * age);
        color = mix(color, ghost, there * smoothstep(0.0, 0.06, age));
        glow += vec3<f32>(0.10, 0.22, 0.5) * there * age * (1.0 - age);
    }
    // They themselves, smeared by how fast they go.
    if moved < far {
        let smear = 0.5 * smoothstep(0.16, 0.45, k);
        var sum = vec4<f32>(0.0);
        for (var i = 0; i < 14; i++) {
            let from_q = q - vec2<f32>(way * (moved - smear * f32(i) / 14.0), 0.0);
            let here = figure_at(from_q);
            sum += vec4<f32>(picture_at(from_q) * here, here);
        }
        sum /= 14.0;
        color = color * (1.0 - sum.a) + sum.rgb;
    }
    return color;
}

// Kyoka Suigetsu: the picture is a mirror. It cracks from the person outwards,
// and at half way falls: the pieces are sprites, from effects/shatter.rs.
fn mirror_at(uv: vec2<f32>, camera: vec3<f32>, behind: vec3<f32>, q: vec2<f32>, k: f32) -> vec3<f32> {
    if k >= 0.5 {
        return behind;
    }
    let grown = k / 0.45;
    let piece = shard_at(q, params.seed);
    let r = distance(q, params.origin) / params.reach;
    let ragged = 0.35 * (hash2(i32(piece.x) * 2 + i32(piece.z), i32(piece.y), params.seed + 71u) - 0.5);
    let cracked = smoothstep(0.0, 0.08, grown * 1.35 - r - ragged - 0.12);
    if cracked <= 0.0 {
        return camera;
    }
    let askew = shard_askew(i32(piece.x), i32(piece.y), i32(piece.z), params.seed);
    var color = picture_at(clamp(q + askew * 0.035 * cracked, vec2<f32>(0.0), vec2<f32>(params.aspect, 1.0))) * (1.0 + 0.34 * askew.x * cracked);
    let line = 1.0 - smoothstep(0.0012, 0.0012 + 1.6 / params.out_height, piece.w);
    let pale = 1.0 - smoothstep(0.0, 0.006, piece.w);
    color = mix(color, vec3<f32>(0.03, 0.04, 0.05), 0.7 * line * cracked);
    glow += vec3<f32>(0.5, 0.65, 0.8) * pale * cracked * 0.4;
    return color;
}

// How high the water stands at `p`, for its ripples.
fn ripple(p: vec2<f32>) -> f32 {
    let bent = p + 0.035 * vec2<f32>(sin(p.y * 13.0 + params.time * 2.2), sin(p.x * 11.0 - params.time * 1.7));
    return value_noise(bent * vec2<f32>(9.0, 6.0) + vec2<f32>(0.0, -params.time * 1.5), 61u) + 0.32 * value_noise(bent * vec2<f32>(21.0, 14.0) + vec2<f32>(params.time * 0.8, -params.time * 2.2), 65u);
}

// Hydrification: the person turns to clear water, holds a moment, and falls
// as a wave.
fn water_at(uv: vec2<f32>, camera: vec3<f32>, behind: vec3<f32>, q: vec2<f32>, k: f32) -> vec3<f32> {
    let turned = smoothstep(0.02, 0.4, k);
    let fall = pow(smoothstep(0.46, 0.96, k), 1.7);
    // Taller parts come down later, in lobes, and the foot of it spreads.
    let lobes = value_noise(vec2<f32>(q.x * 6.0, 2.0), params.seed + 1u) - 0.5 + 0.3 * sin(q.x * 17.0 + params.time * 6.0) * 0.3;
    let spread = 1.0 + 1.3 * fall * smoothstep(0.35, 1.0, q.y);
    let from_q = vec2<f32>(params.origin.x + (q.x - params.origin.x) / spread, q.y - fall * 1.2 * (1.0 + 0.3 * lobes));
    let e = 0.012;
    let l = figure_at(from_q - vec2<f32>(e, 0.0));
    let r = figure_at(from_q + vec2<f32>(e, 0.0));
    let t = figure_at(from_q - vec2<f32>(0.0, e));
    let b = figure_at(from_q + vec2<f32>(0.0, e));
    let here = figure_at(from_q);
    // The swell that runs out along the bottom as they land.
    let swell = 0.17 * smoothstep(0.55, 0.8, k) * (1.0 - smoothstep(0.84, 1.0, k));
    let away = abs(q.x - params.origin.x) - 1.5 * smoothstep(0.55, 1.0, k);
    let top = swell * (0.55 + 0.45 * sin(q.x * 9.0 - params.time * 7.0) * 0.6 + 0.4 * lobes) * (1.0 - smoothstep(-0.3, 0.12, away));
    let low = smoothstep(-0.004, 0.004, top - (1.0 - q.y)) * step(1e-3, top);

    let climb = (1.0 - from_q.y) + 0.35 * (fbm(from_q * 5.0, params.seed + 5u) - 0.5);
    let wet = max(smoothstep(climb - 0.03, climb + 0.06, turned * 1.5 - 0.2), low);
    let body = max(here, low);
    let base = emptied(uv, camera, behind, max(wet, smoothstep(0.4, 0.44, k)));
    if body <= 0.0 {
        return base;
    }
    // Which way its surface leans, from its ripples and its round edges.
    let p = from_q + vec2<f32>(0.0, 0.4 * fall);
    let h = ripple(p);
    let lean = vec2<f32>(ripple(p + vec2<f32>(0.01, 0.0)) - h, ripple(p + vec2<f32>(0.0, 0.01)) - h) * 3.2 + 0.75 * vec2<f32>(l - r, t - b) * (1.0 - low);
    let size = vec2<f32>(params.aspect, 1.0);
    let through_uv = clamp(uv + lean * 0.075 / size, vec2<f32>(0.0), vec2<f32>(1.0));
    let through = behind_at(through_uv, camera_at(through_uv));
    // Some of them is still in it at first.
    let memory = picture_at(clamp(from_q + lean * 0.03 * wet, vec2<f32>(0.0), size));
    var water = mix(through, memory, 0.42 * (1.0 - smoothstep(0.35, 0.75, k)) * (1.0 - low));
    // Deeper, so bluer, towards its middle.
    let deep = smoothstep(0.35, 1.0, min(min(l, r), min(t, b))) * (1.0 - 0.5 * low);
    water = water * mix(vec3<f32>(0.5, 0.82, 0.98), vec3<f32>(0.2, 0.6, 0.95), deep) + vec3<f32>(0.004, 0.03, 0.06);
    // Light from the upper left, and the bright line round its edge.
    let toward = dot(lean, vec2<f32>(-0.62, -0.78));
    let shine = pow(clamp(0.5 + toward, 0.0, 1.0), 7.0);
    let rim = clamp(1.0 - min(min(l, r), min(t, b)), 0.0, 1.0) * here;
    // The net of light water throws, slow and faint.
    let net = pow(1.0 - abs(2.0 * clamp(1.15 * h - 0.26, 0.0, 1.0) - 1.0), 9.0);
    let crest = low * exp(-abs(top - (1.0 - q.y)) * 90.0);
    glow += vec3<f32>(0.55, 0.85, 1.0) * (0.85 * shine + 0.42 * rim + 0.7 * crest + 0.2 * net) * wet * body;
    let edge = exp(-abs(turned * 1.5 - 0.2 - climb) * 30.0) * smoothstep(0.02, 0.1, k) * (1.0 - smoothstep(0.4, 0.46, k));
    glow += vec3<f32>(0.15, 0.55, 0.8) * edge * here;
    return mix(base, mix(memory, water, wet), body);
}

// Portal: a ring of sparks is drawn in the air before the person, opens on
// the room without them, and grows until it has passed over everything. As
// `ring` in effects/portal.rs.
fn portal_at(uv: vec2<f32>, camera: vec3<f32>, behind: vec3<f32>, q: vec2<f32>, k: f32) -> vec3<f32> {
    let rel = q - params.origin;
    let r = length(rel);
    let grown = smoothstep(0.3, 1.0, k);
    let edge = 0.2 * smoothstep(0.0, 0.1, k) + (1.12 * params.reach - 0.2) * grown * grown;
    // The ring is drawn once round, from the top.
    let round = fract(atan2(rel.x, -rel.y) / 6.2831853 + 1.0);
    let drawn = smoothstep(0.02, 0.27, k) * 1.04;
    let lead = smoothstep(0.0, 0.02, drawn - round);
    let turn = rel / max(r, 1e-4);
    let spin = params.time * 5.0;
    let wheel = vec2<f32>(cos(spin) * turn.x + sin(spin) * turn.y, cos(spin) * turn.y - sin(spin) * turn.x);
    // It burns unevenly, and the unevenness runs round it.
    let rough = fbm(wheel * 5.0 + vec2<f32>(0.0, params.time * 2.0), params.seed + 1u);
    let grain = fbm(wheel * 17.0 + r * 9.0, params.seed + 7u);
    let d = r - edge * (1.0 + 0.05 * (rough - 0.5));
    let about = smoothstep(0.02, 0.27, k) * (1.0 - smoothstep(0.93, 1.0, k));
    let there = lead * smoothstep(0.01, 0.05, k) * (1.0 - smoothstep(0.93, 1.0, k));
    let wide = 0.006 + 0.012 * smoothstep(0.1, 1.0, edge);
    let line = exp(-abs(d) / wide);
    let spray = smoothstep(0.5, 0.85, grain) * exp(-abs(d - 0.02) / (0.03 + 0.03 * edge));
    glow += (vec3<f32>(4.0, 1.35, 0.2) * line * (0.4 + 1.2 * rough) + vec3<f32>(2.2, 0.62, 0.07) * spray) * there + vec3<f32>(0.3, 0.07, 0.005) * exp(-abs(d) * 13.0) * about;
    let through = smoothstep(0.2, 0.36, k);
    let inside = smoothstep(0.004, -0.004, d);
    let hole = max(inside * through, step(0.9999, k));
    // Its light on what is near it, on both sides.
    let warm = vec3<f32>(1.0) + vec3<f32>(0.7, 0.24, 0.03) * exp(-abs(d) * 8.0) * about;
    let shade = 1.0 - 0.5 * exp(d * 22.0) * inside * about;
    return mix(camera, behind * shade, hole) * warm;
}

// Glitch: the person comes apart like a bad signal, a block at a time, for
// good. Few and small changes: nothing here may flicker.
fn glitch_at(uv: vec2<f32>, camera: vec3<f32>, behind: vec3<f32>, q: vec2<f32>, k: f32) -> vec3<f32> {
    let beat = i32(floor(k * 7.0));
    let strong = smoothstep(0.0, 0.3, k) * (1.0 - 0.4 * smoothstep(0.8, 1.0, k));
    // Bands of rows pushed sideways, wide ones and thin ones.
    let wide = i32(floor(q.y * 13.0 + 3.0 * hash2(beat, 3, params.seed)));
    let thin = i32(floor(q.y * 47.0));
    var push = 0.0;
    if hash2(wide, beat, params.seed + 1u) > 0.5 {
        push += 0.26 * (hash2(wide, beat, params.seed + 2u) - 0.5);
    }
    if hash2(thin, beat, params.seed + 3u) > 0.72 {
        push += 0.18 * (hash2(thin, beat, params.seed + 4u) - 0.5);
    }
    push *= strong;
    let split = 0.02 * strong + 0.12 * abs(push);
    let base = emptied(uv, camera, behind, smoothstep(0.0, 0.05, k));
    let at = q - vec2<f32>(push, 0.0);
    let red = at + vec2<f32>(split, 0.0);
    let blue = at - vec2<f32>(split, 0.0);
    // Blocks go out for good, the ones low down first.
    let cell = vec2<f32>(0.075, 0.032);
    let bx = i32(floor(at.x / cell.x));
    let by = i32(floor(at.y / cell.y));
    let when = min(0.3 + 0.78 * mix(hash2(bx, by, params.seed + 6u), 1.0 - at.y, 0.4), 0.96);
    let kept = 1.0 - step(when, k);
    let here = vec3<f32>(figure_at(red), figure_at(at), figure_at(blue)) * kept;
    let seen = vec3<f32>(picture_at(red).r, picture_at(at).g, picture_at(blue).b);
    let rows = 1.0 - 0.16 * strong * step(0.5, fract(q.y * params.out_height / 6.0));
    // A block lights up in its last moment.
    let last = smoothstep(when - 0.07, when, k) * here.g;
    let tint = select(vec3<f32>(0.05, 0.75, 0.95), vec3<f32>(0.95, 0.08, 0.55), hash2(bx, by, params.seed + 8u) > 0.5);
    glow += tint * last * 0.7;
    return mix(base, seen * rows, here);
}

fn moved_at(uv: vec2<f32>, camera: vec3<f32>, q: vec2<f32>, k: f32) -> vec3<f32> {
    if k <= 1e-4 {
        return camera;
    }
    let behind = behind_at(uv, camera);
    if params.sweep < 6.5 {
        return void_at(uv, camera, behind, q, k);
    }
    if params.sweep < 7.5 {
        return shadow_at(uv, camera, behind, q, k);
    }
    if params.sweep < 8.5 {
        return cleave_at(uv, camera, behind, q, k);
    }
    if params.sweep < 9.5 {
        return step_at(uv, camera, behind, q, k);
    }
    if params.sweep < 10.5 {
        return mirror_at(uv, camera, behind, q, k);
    }
    if params.sweep < 11.5 {
        return water_at(uv, camera, behind, q, k);
    }
    if params.sweep < 12.5 {
        return portal_at(uv, camera, behind, q, k);
    }
    return glitch_at(uv, camera, behind, q, k);
}
