// Shared by every Kawarimi shader module; the compositor puts it first.
// Colours are linear: textures decode sRGB on read and encode it on write.

struct Params {
    time: f32,
    // 0 hides the debug person mask in the preview, 1 tints the person fully.
    mask_tint: f32,
    // Output width over height. Effect positions are in height units:
    // x runs 0..aspect, y 0..1 downwards.
    aspect: f32,
    // Darkening towards the picture's edges, 0..1.
    vignette: f32,
    // The dissolve front: where it starts, how far it reaches, how much it
    // follows distance rather than noise, and the size of noise features.
    origin: vec2<f32>,
    reach: f32,
    spread: f32,
    scale: f32,
    // Points with front values below this are gone.
    progress: f32,
    // Width of the darkening band ahead of the front.
    edge: f32,
    // How much of each frame goes into the background plate where no one is.
    plate_rate: f32,
    seed: u32,
    // 1 while a dissolve is on.
    dissolve: f32,
    // Output height in pixels.
    out_height: f32,
    // How sure a part of the plate must be before it hides the coarser fill.
    plate_gain: f32,
    // How the edge looks where the whole picture is turning into the
    // background (`Edge` in src/effects/mod.rs; 0 when it is not), and how
    // far that has come, 0..1.
    sweep: f32,
    swept: f32,
    // 1 when the guess is a photo of the whole background.
    photo: f32,
    // How much of that photo shows outside the person's place too.
    whole: f32,
    // How much of a white flash covers the picture.
    flash: f32,
    // How strong the flames round the person are, 0..1.
    aura: f32,
    // How many bones there are in `bones`.
    fingers: f32,
    // How dark the room goes, 0..1, round what glows in it.
    gloom: f32,
    // Linear colour the person turns just before dissolving.
    edge_color: vec4<f32>,
    // Linear colour of the line at the front, added on top.
    glow_color: vec4<f32>,
    // Linear colour of the flames round the person.
    aura_color: vec4<f32>,
    // Where the picture bends, in height units, how far round it, and how
    // much: above 0 it is drawn in, below 0 pushed out.
    bends: array<vec4<f32>, 2>,
    // How far the picture is shifted, in height units, and how much closer it
    // comes so that its edges stay out of sight.
    jolt: vec4<f32>,
    // For each light, where it is (height units) and how far it reaches,
    // then its linear colour times its strength, and how much the picture
    // darkens for it (src/light.rs).
    lights: array<vec4<f32>, 8>,
    // Fingers that may be in front of an energy ball (`Bone` in
    // src/effects/mod.rs): for each bone its two ends, in height units, then
    // half its width and how surely each end is in front.
    bones: array<vec4<f32>, 60>,
};

@group(0) @binding(0) var camera_tex: texture_2d<f32>;
@group(0) @binding(1) var mask_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var<uniform> params: Params;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// One triangle that covers the target.
@vertex
fn vs(@builtin(vertex_index) i: u32) -> VsOut {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var out: VsOut;
    out.pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}
