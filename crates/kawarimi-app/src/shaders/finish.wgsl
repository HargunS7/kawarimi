// Spreads the light in a frame and puts it on the picture. Needs common.wgsl
// before it.
//
// Effects draw what they cover into one texture and the light they give into
// another, which can be far brighter than white. The light bleeds into what is
// round it, as it does in a lens, and then the picture takes it the way film
// does: the brighter it is already, the less is added. So strong blue light
// runs through pale blue to white instead of stopping at a flat colour, and a
// picture without any light comes out exactly as it went in.

// The light, or the level of the glow above or below the one being made.
@group(1) @binding(0) var light_tex: texture_2d<f32>;
@group(1) @binding(1) var picture_tex: texture_2d<f32>;
@group(1) @binding(2) var glow_tex: texture_2d<f32>;

// Half the size, each pixel the mean of 4x4 above it, with the middle four
// counting most: thin arcs then do not twinkle as they move.
@fragment
fn fs_shrink(in: VsOut) -> @location(0) vec4<f32> {
    let px = 1.0 / vec2<f32>(textureDimensions(light_tex));
    var sum = textureSampleLevel(light_tex, linear_sampler, in.uv, 0.0).rgb * 0.5;
    for (var i = 0; i < 4; i++) {
        let o = vec2<f32>(f32(i & 1) * 2.0 - 1.0, f32(i >> 1u) * 2.0 - 1.0);
        sum += textureSampleLevel(light_tex, linear_sampler, in.uv + o * px, 0.0).rgb * 0.125;
    }
    return vec4<f32>(sum, 1.0);
}

// Twice the size, blurred by a 3x3 tent, so no blocks show. The pipeline
// blends it with the level it goes into.
@fragment
fn fs_grow(in: VsOut) -> @location(0) vec4<f32> {
    let px = 1.0 / vec2<f32>(textureDimensions(light_tex));
    var sum = vec3<f32>(0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let w = f32((2 - abs(x)) * (2 - abs(y))) / 16.0;
            sum += w * textureSampleLevel(light_tex, linear_sampler, in.uv + vec2<f32>(f32(x), f32(y)) * px, 0.0).rgb;
        }
    }
    return vec4<f32>(sum, 1.0);
}

// How much of the glow is added to the light.
const GLOW: f32 = 1.0;

struct FsOut {
    // What the window shows, with debug views.
    @location(0) preview: vec4<f32>,
    // What other apps get through the virtual camera.
    @location(1) program: vec4<f32>,
};

@fragment
fn fs_finish(in: VsOut) -> FsOut {
    let at = vec2<i32>(in.pos.xy);
    var color = textureLoad(picture_tex, at, 0).rgb;
    var light = textureLoad(light_tex, at, 0).rgb;
    // Less where there is light already, or the glow of an effect's heart
    // would wash out the pattern round it.
    let lit = max(light.r, max(light.g, light.b));
    light += GLOW / (1.0 + 3.0 * lit) * textureSampleLevel(glow_tex, linear_sampler, in.uv, 0.0).rgb;
    if max(light.r, max(light.g, light.b)) > 1e-4 {
        color = 1.0 - (1.0 - color) * exp(-light);
        // Fine grain, less than a step of colour, so a wide soft glow does
        // not show bands.
        let grain = fract(52.9829189 * fract(dot(in.pos.xy, vec2<f32>(0.06711056, 0.00583715)))) - 0.5;
        color = max(color + grain * (0.0006 + 0.008 * color), vec3<f32>(0.0));
    }
    var out: FsOut;
    out.program = vec4<f32>(color, 1.0);
    let person = textureSampleLevel(mask_tex, linear_sampler, in.uv, 0.0).r;
    let tinted = mix(color, vec3<f32>(0.05, 0.8, 0.35), 0.4);
    out.preview = vec4<f32>(mix(color, tinted, person * params.mask_tint), 1.0);
    return out;
}
