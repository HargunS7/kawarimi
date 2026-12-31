//! Draws output frames on the GPU.
//!
//! Each frame:
//! 1. If the frame has its own person mask, the camera is blended into the
//!    background plate where no one is, and the plate's mip levels are
//!    rebuilt; effects show the plate where the person was. Where the plate
//!    has never seen the background, a guess from [`crate::fill`] stands in.
//! 2. One pass draws the picture, then the effect's sprites over it, and
//!    beside it the light they give, which can be far brighter than white.
//! 3. The light is shrunk and grown again into a glow round what is bright.
//! 4. The last pass puts light and glow on the picture, twice: the preview,
//!    into the next texture of a small ring so the window can show one while
//!    the next is drawn, and the program, the clean picture other apps get
//!    through the virtual camera (no debug tint). The program can be read
//!    back to the CPU.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use eframe::wgpu;
use kawarimi_camera::Frame;
use kawarimi_vision::PersonMask;

use crate::effects::{Bone, FINGERS, SPRITE_EMBER, Scene, Sprite};
use crate::fill::{covered, Fill, Grid, Pin, PlateCopy};
use crate::tone::Tone;

/// How many output textures to cycle through.
pub const RING: usize = 3;

use crate::light::LIGHTS;

/// Matches `Params` in `shaders/common.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    time: f32,
    mask_tint: f32,
    aspect: f32,
    vignette: f32,
    origin: [f32; 2],
    reach: f32,
    spread: f32,
    scale: f32,
    progress: f32,
    edge: f32,
    plate_rate: f32,
    seed: u32,
    dissolve: f32,
    out_height: f32,
    plate_gain: f32,
    sweep: f32,
    swept: f32,
    photo: f32,
    whole: f32,
    flash: f32,
    aura: f32,
    /// How many of `bones` there are.
    fingers: f32,
    gloom: f32,
    edge_color: [f32; 4],
    glow_color: [f32; 4],
    aura_color: [f32; 4],
    bends: [[f32; 4]; 2],
    jolt: [f32; 4],
    /// For each light, where it is and how far it reaches, then its colour.
    lights: [[f32; 4]; 2 * LIGHTS],
    bones: [Bone; FINGERS],
}

/// Linear colour of the power-up aura: gold.
const AURA_COLOR: [f32; 4] = [1.0, 0.62, 0.06, 1.0];

/// How much of each frame goes into the background plate where no one is:
/// it catches up with a change in about a second.
pub const PLATE_RATE: f32 = 0.1;
/// The darkest a frame can be, on average over its brightest channel in
/// sRGB steps, and still be learned from: a camera's first frames can be
/// black while a person mask finds no one in them, and black learned behind
/// the person counts as seen there.
const DARKEST_TO_LEARN: u32 = 8;

/// How bright a BGRA frame is, on average over its brightest channel in
/// sRGB steps, by a sparse sample of it.
pub fn brightness(frame: &Frame) -> f32 {
    let (w, h, stride) = (frame.width as usize, frame.height as usize, frame.stride());
    let (mut sum, mut count) = (0u32, 0u32);
    for y in (0..h).step_by(8) {
        for px in frame.data[y * stride..][..w * 4].as_chunks::<4>().0.iter().step_by(8) {
            sum += u32::from(px[0].max(px[1]).max(px[2]));
            count += 1;
        }
    }
    if count == 0 { 0.0 } else { sum as f32 / count as f32 }
}

/// Whether a frame shows anything, by its `brightness`.
fn lit(brightness: f32) -> bool {
    brightness >= DARKEST_TO_LEARN as f32
}

/// How many times brighter than the first frame the plate learned from a
/// frame must be for the plate to start over. A camera waking up fades in
/// from black, and for some frames is bright enough to learn from but too
/// dark for the person mask to find anyone: the plate then takes the person,
/// nearly black, for background, and keeps them until they move away.
const START_OVER: f32 = 1.5;

/// Whether a plate first learned from at brightness `first` is of no use at
/// brightness `now`.
fn outgrown(first: Option<f32>, now: f32) -> bool {
    first.is_some_and(|first| now > first * START_OVER)
}

/// Plate coverage at which a level hides coarser ones.
const PLATE_GAIN: f32 = 3.0;
/// The plate's format: half floats, so slow blending does not band.
const PLATE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The most plate mip levels; the last is a few pixels across.
const PLATE_LEVELS: u32 = 10;
/// The camera's bytes as they are, which is what the window draws.
const OWN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8Unorm;
/// The guessed background's format.
const FILL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// Picture pixels a side of each seam texel.
const SEAM_BLOCK: u32 = 4;
/// How much of each frame's seam goes into the one shown, so it follows the
/// camera's light without flickering as the mask's edge does.
const SEAM_RATE: f64 = 0.25;

/// The light's format: half floats, as it goes far past white.
const LIGHT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// How many times the light is halved for the glow. Each doubles how far the
/// glow reaches; the last is about 20 pixels across.
const GLOW_LEVELS: u32 = 6;
/// How much of each level comes from the wider ones below it.
const GLOW_WIDE: f64 = 0.68;

/// How much of each frame's match goes into the photo's tones and light: they
/// catch up with the camera in about a second.
const MATCH_RATE: f32 = 0.1;
/// How often to tell the camera's tones and light again, in frames.
const MATCH_EVERY: u32 = 4;

/// Per-frame settings for the compositor.
#[derive(Clone, Copy, Debug, Default)]
pub struct Look {
    /// What flames move by, in seconds: see [`Look::clock`].
    pub time: f32,
    /// 0 hides the person mask, 1 tints the person fully.
    pub mask_tint: f32,
    /// Keep a copy of the camera's own picture in [`Compositor::self_view`].
    pub self_view: bool,
}

impl Look {
    /// The `time` for a clock at `seconds`. It starts over every hour: the
    /// shaders' noise turns to blocks at times too large for an `f32` to
    /// hold finely.
    pub fn clock(seconds: f64) -> f32 {
        (seconds % 3600.0) as f32
    }
}

pub struct Compositor {
    device: wgpu::Device,
    queue: wgpu::Queue,
    size: (u32, u32),
    camera: wgpu::Texture,
    camera_size: (u32, u32),
    mask: wgpu::Texture,
    mask_size: (u32, u32),
    params: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    bind_group: wgpu::BindGroup,
    pipeline: wgpu::RenderPipeline,
    plate_pipeline: wgpu::RenderPipeline,
    down_pipeline: wgpu::RenderPipeline,
    seam_pipeline: wgpu::RenderPipeline,
    sprite_pipeline: wgpu::RenderPipeline,
    shrink_pipeline: wgpu::RenderPipeline,
    grow_pipeline: wgpu::RenderPipeline,
    finish_pipeline: wgpu::RenderPipeline,
    /// The picture before its light is put on it, and the light.
    picture_view: wgpu::TextureView,
    shine_view: wgpu::TextureView,
    /// The glow: one view per level to draw into; for each, what to shrink
    /// into it; and each level alone, to grow into the one before.
    glow_levels: Vec<wgpu::TextureView>,
    shrink_groups: Vec<wgpu::BindGroup>,
    grow_groups: Vec<wgpu::BindGroup>,
    finish_group: wgpu::BindGroup,
    /// Whether the glow has light in it from the last frame.
    glowing: bool,
    /// One view per plate mip level, to draw into.
    plate_levels: Vec<wgpu::TextureView>,
    /// The whole plate, for the picture.
    plate_group: wgpu::BindGroup,
    /// Level `i - 1` of the plate, for making level `i`; index 0 unused.
    down_groups: Vec<wgpu::BindGroup>,
    /// How much brighter the camera is than the guess around the person,
    /// for the guess to meet it at their edge: one view per mip level to
    /// draw into, the whole of it for the picture, and level `i - 1` for
    /// making level `i` (index 0 unused).
    seam_levels: Vec<wgpu::TextureView>,
    seam_group: wgpu::BindGroup,
    seam_down_groups: Vec<wgpu::BindGroup>,
    /// Whether there is a guess to measure the seam of, and whether the
    /// next seam replaces the last rather than joining it.
    seam_on: bool,
    seam_fresh: bool,
    /// Whether the guess is a photo of the whole background.
    photo: bool,
    /// False leaves the seam at 1, to compare with it.
    pub(crate) measure_seam: bool,
    sprites: wgpu::Buffer,
    /// Views of the output textures, for the window to show.
    pub views: Arc<Vec<wgpu::TextureView>>,
    /// The camera's picture as it is, for the window to show the person when
    /// the effect has taken them out: see [`Look::self_view`].
    own: wgpu::Texture,
    pub self_view: wgpu::TextureView,
    render_views: Vec<wgpu::TextureView>,
    next: usize,
    /// Whether the plate learned from the last frame drawn.
    learned: bool,
    /// How bright the first frame the plate learned from was, and whether
    /// that was the last frame drawn, in place of what it had learned.
    first_learned: Option<f32>,
    started_over: bool,
    /// The last frame's brightness.
    brightness: f32,
    /// Frames with their own mask not learned from because they were dark.
    dark: u32,
    program: wgpu::Texture,
    program_view: wgpu::TextureView,
    /// Where the program is copied for reading, rows padded to `readback_stride`.
    readback: wgpu::Buffer,
    readback_stride: usize,
    /// The submission that copied the program into `readback`, not yet read.
    pending: Option<wgpu::SubmissionIndex>,
    plate: wgpu::Texture,
    /// The guessed background, shown where the plate is unsure.
    fill: wgpu::Texture,
    /// The background around the guess shown when it was made, and how much
    /// brighter it is now, per channel, in the middle and as a grid-sized
    /// texture the guess is multiplied by.
    pin: Pin,
    fill_gain: [f32; 3],
    fill_odd: f32,
    light: wgpu::Texture,
    /// The photo's tones and light as shown, which follow the camera's
    /// slowly, so the photo does not flicker while it fills the picture;
    /// None until first told.
    matched: Option<(Tone, Vec<[f32; 3]>)>,
    /// The camera's, as last told, and in how many frames to tell them again.
    match_to: Option<(Tone, Vec<[f32; 3]>)>,
    match_in: u32,
    tone_table: wgpu::Texture,
    /// Where the plate is copied for the guess, rows padded to `plate_stride`,
    /// followed by its coarse level `grid`.
    plate_copy: wgpu::Buffer,
    plate_stride: usize,
    grid: GridLevel,
    /// Where `grid` is copied each frame while a guess is shown, to follow
    /// the light; set while it is being mapped, as `plate_mapping`.
    grid_copy: wgpu::Buffer,
    grid_mapping: Option<Arc<AtomicU8>>,
    want_plate: bool,
    /// Set while `plate_copy` is being mapped: 0 waiting, 1 mapped, 2 failed.
    plate_mapping: Option<Arc<AtomicU8>>,
}

/// The plate's coarse mip level, as copied after the plate: a cell every
/// 16 pixels or so of a picture 1280 wide.
struct GridLevel {
    level: u32,
    size: wgpu::Extent3d,
    /// Where it starts in the plate copy, and the bytes between its rows.
    offset: usize,
    stride: usize,
}

/// Fewest cells across the grid.
const GRID_WIDTH: u32 = 64;

/// Output textures store sRGB-encoded bytes in plain `Rgba8Unorm`, the format
/// egui shows native textures in. The shader writes through an sRGB view, so it
/// can blend in linear light and still have the bytes come out encoded.
pub const OUTPUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const RENDER_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// The program is BGRA, the layout virtual cameras take, encoded the same way.
const PROGRAM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8Unorm;
const PROGRAM_RENDER_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8UnormSrgb;

impl Compositor {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32) -> Self {
        let camera_size = (width, height);
        let camera = camera_texture(device, camera_size);
        let mask_size = (256, 144);
        let mask = mask_texture(device, mask_size);
        let outputs: Vec<wgpu::Texture> = (0..RING)
            .map(|_| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("output"),
                    size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: OUTPUT_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[RENDER_FORMAT],
                })
            })
            .collect();
        let views = Arc::new(outputs.iter().map(|t| t.create_view(&Default::default())).collect());
        let own = texture(device, "camera as it is", width, height, OWN_FORMAT, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        let self_view = own.create_view(&Default::default());
        let render_views = outputs
            .iter()
            .map(|t| t.create_view(&wgpu::TextureViewDescriptor { format: Some(RENDER_FORMAT), ..Default::default() }))
            .collect();

        let program = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("program"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: PROGRAM_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[PROGRAM_RENDER_FORMAT],
        });
        let program_view =
            program.create_view(&wgpu::TextureViewDescriptor { format: Some(PROGRAM_RENDER_FORMAT), ..Default::default() });
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
        let readback_stride = (width as usize * 4).div_ceil(align) * align;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("program readback"),
            size: (readback_stride * height as usize) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let tex_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame"),
            entries: &[
                tex_entry(0),
                tex_entry(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let plate_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("plate"), entries: &[tex_entry(0), tex_entry(1), tex_entry(2), tex_entry(3)] });
        let seam_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("seam"), entries: &[tex_entry(0)] });

        let common = include_str!("shaders/common.wgsl");
        let picture = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("composite"),
            source: wgpu::ShaderSource::Wgsl([common, include_str!("shaders/noise.wgsl"), include_str!("shaders/composite.wgsl"), include_str!("shaders/moves.wgsl")].concat().into()),
        });
        let sprite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sprites"),
            source: wgpu::ShaderSource::Wgsl([common, include_str!("shaders/noise.wgsl"), include_str!("shaders/sprites.wgsl")].concat().into()),
        });
        let frame_only = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("frame"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let with_plate = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("frame and plate"),
            bind_group_layouts: &[Some(&layout), Some(&plate_layout)],
            immediate_size: 0,
        });
        let with_seam = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("frame, plate and seam"),
            bind_group_layouts: &[Some(&layout), Some(&plate_layout), Some(&seam_layout)],
            immediate_size: 0,
        });
        let fullscreen_of = |module: &wgpu::ShaderModule, label, layout: &wgpu::PipelineLayout, entry, targets: &[Option<wgpu::ColorTargetState>]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState { module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module, entry_point: Some(entry), compilation_options: Default::default(), targets }),
                multiview_mask: None,
                cache: None,
            })
        };
        let fullscreen = |label, layout: &wgpu::PipelineLayout, entry, targets: &[Option<wgpu::ColorTargetState>]| fullscreen_of(&picture, label, layout, entry, targets);
        let opaque = |format| Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL });
        let pipeline = fullscreen("composite", &with_seam, "fs_composite", &[opaque(RENDER_FORMAT), opaque(LIGHT_FORMAT)]);
        let plate_blend = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
        };
        let plate_pipeline = fullscreen(
            "plate update",
            &frame_only,
            "fs_plate",
            &[Some(wgpu::ColorTargetState { format: PLATE_FORMAT, blend: Some(plate_blend), write_mask: wgpu::ColorWrites::ALL })],
        );
        let down_pipeline = fullscreen("plate levels", &with_plate, "fs_down", &[opaque(PLATE_FORMAT)]);
        // A running average: the blend constant says how much of the new.
        let follow = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Constant, dst_factor: wgpu::BlendFactor::OneMinusConstant, operation: wgpu::BlendOperation::Add };
        let seam_pipeline = fullscreen(
            "seam",
            &with_plate,
            "fs_seam",
            &[Some(wgpu::ColorTargetState { format: PLATE_FORMAT, blend: Some(wgpu::BlendState { color: follow, alpha: follow }), write_mask: wgpu::ColorWrites::ALL })],
        );
        let over = |format| Some(wgpu::ColorTargetState { format, blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL });
        let sprite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sprites"),
            layout: Some(&frame_only),
            vertex: wgpu::VertexState {
                module: &sprite_shader,
                entry_point: Some("vs_sprite"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Sprite>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4],
                })],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &sprite_shader,
                entry_point: Some("fs_sprite"),
                compilation_options: Default::default(),
                targets: &[over(RENDER_FORMAT), over(LIGHT_FORMAT)],
            }),
            multiview_mask: None,
            cache: None,
        });

        // The light and its glow.
        let finish = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("finish"),
            source: wgpu::ShaderSource::Wgsl([common, include_str!("shaders/finish.wgsl")].concat().into()),
        });
        let light_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("light"), entries: &[tex_entry(0), tex_entry(1), tex_entry(2)] });
        let with_light = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("frame and light"),
            bind_group_layouts: &[Some(&layout), Some(&light_layout)],
            immediate_size: 0,
        });
        let shrink_pipeline = fullscreen_of(&finish, "glow shrinks", &with_light, "fs_shrink", &[opaque(LIGHT_FORMAT)]);
        let grow_pipeline = fullscreen_of(
            &finish,
            "glow grows",
            &with_light,
            "fs_grow",
            &[Some(wgpu::ColorTargetState { format: LIGHT_FORMAT, blend: Some(wgpu::BlendState { color: follow, alpha: follow }), write_mask: wgpu::ColorWrites::ALL })],
        );
        let finish_pipeline = fullscreen_of(&finish, "finish", &with_light, "fs_finish", &[opaque(RENDER_FORMAT), opaque(PROGRAM_RENDER_FORMAT)]);
        let drawn = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let picture_view = texture(device, "picture", width, height, RENDER_FORMAT, drawn).create_view(&Default::default());
        let shine_view = texture(device, "light", width, height, LIGHT_FORMAT, drawn).create_view(&Default::default());
        // A texture for each level, not mip levels of one: some drivers will
        // not read one level while drawing another.
        let glow_levels: Vec<wgpu::TextureView> = (1..=GLOW_LEVELS)
            .map(|l| texture(device, "glow", (width >> l).max(1), (height >> l).max(1), LIGHT_FORMAT, drawn).create_view(&Default::default()))
            .collect();
        let light_bind = |light: &wgpu::TextureView, glow: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("light"),
                layout: &light_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(light) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&picture_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(glow) },
                ],
            })
        };
        // Neither shrinking nor growing reads the last two, so they only
        // must not be what is being drawn into.
        let shrink_groups = std::iter::once(&shine_view).chain(&glow_levels[..glow_levels.len() - 1]).map(|from| light_bind(from, from)).collect();
        let grow_groups = glow_levels.iter().map(|from| light_bind(from, from)).collect();
        let finish_group = light_bind(&shine_view, &glow_levels[0]);

        let levels = PLATE_LEVELS.min(32 - width.min(height).leading_zeros());
        let plate = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("background plate"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: PLATE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        // Starts clear: alpha 0 says there is no guess yet.
        let fill = texture(device, "background guess", width, height, FILL_FORMAT, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        let fill_view = fill.create_view(&Default::default());
        let plate_stride = (width as usize * 8).div_ceil(align) * align;
        let level = (0..levels).rev().find(|&l| width >> l >= GRID_WIDTH).unwrap_or(0);
        let size = wgpu::Extent3d { width: (width >> level).max(1), height: (height >> level).max(1), depth_or_array_layers: 1 };
        let grid = GridLevel { level, size, offset: plate_stride * height as usize, stride: (size.width as usize * 8).div_ceil(align) * align };
        let grid_copy = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plate grid copy"),
            size: (grid.stride * size.height as usize) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let light = texture(device, "light on the guess", size.width, size.height, wgpu::TextureFormat::Rgba16Float, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        let light_view = light.create_view(&Default::default());
        let tone_table = texture(device, "tones of the photo", 256, 1, wgpu::TextureFormat::Rgba16Float, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        let tone_view = tone_table.create_view(&Default::default());
        let plate_copy = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plate copy"),
            size: (grid.offset + grid.stride * size.height as usize) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let plate_levels: Vec<wgpu::TextureView> = (0..levels)
            .map(|level| plate.create_view(&wgpu::TextureViewDescriptor { base_mip_level: level, mip_level_count: Some(1), ..Default::default() }))
            .collect();
        let plate_bind = |view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("plate"),
                layout: &plate_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&fill_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&light_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&tone_view) },
                ],
            })
        };
        let plate_group = plate_bind(&plate.create_view(&Default::default()));
        let down_groups = std::iter::once(plate_group.clone()).chain(plate_levels[..plate_levels.len() - 1].iter().map(plate_bind)).collect();

        let (seam_w, seam_h) = ((width / SEAM_BLOCK).max(1), (height / SEAM_BLOCK).max(1));
        let seam = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("seam"),
            size: wgpu::Extent3d { width: seam_w, height: seam_h, depth_or_array_layers: 1 },
            mip_level_count: 32 - seam_w.min(seam_h).leading_zeros(),
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: PLATE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let seam_levels: Vec<wgpu::TextureView> = (0..seam.mip_level_count())
            .map(|level| seam.create_view(&wgpu::TextureViewDescriptor { base_mip_level: level, mip_level_count: Some(1), ..Default::default() }))
            .collect();
        let seam_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("seam"),
            layout: &seam_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&seam.create_view(&Default::default())) }],
        });
        let seam_down_groups = std::iter::once(seam_group.clone()).chain(seam_levels[..seam_levels.len() - 1].iter().map(plate_bind)).collect();

        let bind_group = bind(device, &layout, &camera, &mask, &sampler, &params);
        Self {
            device: device.clone(),
            queue: queue.clone(),
            size: (width, height),
            camera,
            camera_size,
            mask,
            mask_size,
            params,
            layout,
            sampler,
            bind_group,
            pipeline,
            plate_pipeline,
            down_pipeline,
            seam_pipeline,
            sprite_pipeline,
            shrink_pipeline,
            grow_pipeline,
            finish_pipeline,
            picture_view,
            shine_view,
            glow_levels,
            shrink_groups,
            grow_groups,
            finish_group,
            // Unknown until first drawn.
            glowing: true,
            plate_levels,
            plate_group,
            down_groups,
            seam_levels,
            seam_group,
            seam_down_groups,
            seam_on: false,
            seam_fresh: true,
            photo: false,
            measure_seam: true,
            sprites: sprite_buffer(device, 256),
            views,
            own,
            self_view,
            render_views,
            next: 0,
            program,
            program_view,
            readback,
            readback_stride,
            pending: None,
            plate,
            fill,
            pin: Pin::none(),
            matched: None,
            match_to: None,
            match_in: 0,
            tone_table,
            fill_gain: [1.0; 3],
            fill_odd: 0.0,
            light,
            plate_copy,
            plate_stride,
            grid,
            grid_copy,
            grid_mapping: None,
            want_plate: false,
            plate_mapping: None,
            learned: false,
            first_learned: None,
            started_over: false,
            brightness: 0.0,
            dark: 0,
        }
    }

    /// Draws one frame and returns the ring slot its preview went into. The
    /// frame is stretched to the output size. `mask` is the newest person
    /// mask; `own_mask` says it was found in this very frame, so the plate
    /// can learn from it. With `capture`, the program is also copied out for
    /// [`Self::read_program`].
    pub fn render(&mut self, frame: &Frame, mask: Option<&PersonMask>, own_mask: bool, look: Look, scene: &Scene, capture: bool) -> usize {
        self.follow_light(mask);
        if (frame.width, frame.height) != self.camera_size {
            self.camera_size = (frame.width, frame.height);
            self.camera = camera_texture(&self.device, self.camera_size);
            self.bind_group = bind(&self.device, &self.layout, &self.camera, &self.mask, &self.sampler, &self.params);
        }
        self.queue.write_texture(
            self.camera.as_image_copy(),
            &frame.data,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(frame.stride() as u32), rows_per_image: Some(frame.height) },
            wgpu::Extent3d { width: frame.width, height: frame.height, depth_or_array_layers: 1 },
        );
        if let Some(mask) = mask {
            let size = (mask.width as u32, mask.height as u32);
            if size != self.mask_size {
                self.mask_size = size;
                self.mask = mask_texture(&self.device, size);
                self.bind_group = bind(&self.device, &self.layout, &self.camera, &self.mask, &self.sampler, &self.params);
            }
            self.queue.write_texture(
                self.mask.as_image_copy(),
                &mask.to_u8(),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(size.0), rows_per_image: Some(size.1) },
                wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            );
        }
        let (w, h) = self.size;
        let mut params = Params {
            time: look.time,
            mask_tint: if mask.is_some() { look.mask_tint } else { 0.0 },
            aspect: w as f32 / h as f32,
            vignette: scene.vignette,
            plate_rate: PLATE_RATE,
            out_height: h as f32,
            plate_gain: PLATE_GAIN,
            flash: scene.flash,
            aura: if mask.is_some() { scene.aura } else { 0.0 },
            aura_color: AURA_COLOR,
            photo: if self.photo { 1.0 } else { 0.0 },
            whole: scene.whole,
            gloom: scene.view.gloom,
            bends: scene.view.bends.map(|b| [b.at[0], b.at[1], b.reach, b.pull]),
            jolt: [scene.view.jolt[0], scene.view.jolt[1], 2.0 * scene.view.jolt[0].abs().max(scene.view.jolt[1].abs()), 0.0],
            ..Default::default()
        };
        for (i, l) in crate::light::lights(&scene.sprites, params.aura, mask, params.aspect).into_iter().enumerate() {
            params.lights[2 * i] = [l.at[0], l.at[1], l.reach, 0.0];
            params.lights[2 * i + 1] = [l.colour[0], l.colour[1], l.colour[2], l.dims];
        }
        for (to, bone) in params.bones.iter_mut().zip(&scene.fingers) {
            *to = *bone;
        }
        params.fingers = scene.fingers.len().min(FINGERS) as f32;
        if let Some(s) = &scene.sweep {
            params.sweep = s.edge as u32 as f32;
            params.swept = s.progress;
            params.origin = s.origin;
            params.reach = s.reach;
            params.seed = s.seed;
        }
        if let Some(d) = &scene.dissolve {
            params.dissolve = 1.0;
            params.origin = d.front.origin;
            params.reach = d.front.reach;
            params.spread = d.front.spread;
            params.scale = d.front.scale;
            params.seed = d.front.seed;
            params.progress = d.progress;
            params.edge = d.edge;
            params.edge_color = [d.edge_color[0], d.edge_color[1], d.edge_color[2], 1.0];
            params.glow_color = [d.glow_color[0], d.glow_color[1], d.glow_color[2], 1.0];
        }
        self.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        if !scene.sprites.is_empty() {
            let needed = (scene.sprites.len() * std::mem::size_of::<Sprite>()) as u64;
            if needed > self.sprites.size() {
                self.sprites = sprite_buffer(&self.device, scene.sprites.len().next_power_of_two());
            }
            self.queue.write_buffer(&self.sprites, 0, bytemuck::cast_slice(&scene.sprites));
        }

        let slot = self.next;
        self.next = (self.next + 1) % RING;
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("composite") });
        // The plate only learns from frames whose own mask says where the
        // person is; an older mask could let the person into the plate.
        let own = own_mask && mask.is_some();
        self.brightness = brightness(frame);
        self.learned = own && lit(self.brightness);
        if own && !self.learned {
            self.dark += 1;
        }
        self.started_over = self.learned && outgrown(self.first_learned, self.brightness);
        if self.learned && (self.started_over || self.first_learned.is_none()) {
            self.first_learned = Some(self.brightness);
        }
        if self.learned {
            for (level, target) in self.plate_levels.iter().enumerate() {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("plate"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: if self.started_over { wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT) } else { wgpu::LoadOp::Load },
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_bind_group(0, &self.bind_group, &[]);
                if level == 0 {
                    pass.set_pipeline(&self.plate_pipeline);
                } else {
                    pass.set_pipeline(&self.down_pipeline);
                    pass.set_bind_group(1, &self.down_groups[level], &[]);
                }
                pass.draw(0..3, 0..1);
            }
        }
        // The seam is measured whenever there is a guess, so it is ready
        // the moment the person goes.
        if self.seam_on && self.measure_seam {
            for (level, target) in self.seam_levels.iter().enumerate() {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("seam"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_bind_group(0, &self.bind_group, &[]);
                if level == 0 {
                    let rate = if self.seam_fresh { 1.0 } else { SEAM_RATE };
                    pass.set_pipeline(&self.seam_pipeline);
                    pass.set_bind_group(1, &self.plate_group, &[]);
                    pass.set_blend_constant(wgpu::Color { r: rate, g: rate, b: rate, a: rate });
                } else {
                    pass.set_pipeline(&self.down_pipeline);
                    pass.set_bind_group(1, &self.seam_down_groups[level], &[]);
                }
                pass.draw(0..3, 0..1);
            }
            self.seam_fresh = false;
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("composite"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.picture_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.shine_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_bind_group(1, &self.plate_group, &[]);
            pass.set_bind_group(2, &self.seam_group, &[]);
            pass.draw(0..3, 0..1);
            if !scene.sprites.is_empty() {
                pass.set_pipeline(&self.sprite_pipeline);
                pass.set_vertex_buffer(0, self.sprites.slice(..));
                pass.draw(0..6, 0..scene.sprites.len() as u32);
            }
        }
        // Nothing glows most of the time; the frame after the last light
        // clears the glow.
        let glows = gives_light(scene, params.aura);
        if glows || self.glowing {
            self.spread(&mut encoder);
        }
        self.glowing = glows;
        {
            let ops = wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("finish"),
                color_attachments: &[&self.render_views[slot], &self.program_view].map(|view| Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops })),
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.finish_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_bind_group(1, &self.finish_group, &[]);
            pass.draw(0..3, 0..1);
        }
        let copy_plate = self.want_plate && self.plate_mapping.is_none();
        if copy_plate {
            self.want_plate = false;
            encoder.copy_texture_to_buffer(
                self.plate.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.plate_copy,
                    layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(self.plate_stride as u32), rows_per_image: Some(h) },
                },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            self.copy_grid(&mut encoder, &self.plate_copy, self.grid.offset);
        }
        let copy_grid = !self.pin.is_empty() && self.grid_mapping.is_none();
        if copy_grid {
            self.copy_grid(&mut encoder, &self.grid_copy, 0);
        }
        if look.self_view && self.camera_size == self.size {
            encoder.copy_texture_to_texture(self.camera.as_image_copy(), self.own.as_image_copy(), self.own.size());
        }
        let capture = capture && self.pending.is_none();
        if capture {
            let size = self.program.size();
            encoder.copy_texture_to_buffer(
                self.program.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(self.readback_stride as u32),
                        rows_per_image: Some(size.height),
                    },
                },
                size,
            );
        }
        let submitted = self.queue.submit([encoder.finish()]);
        if capture {
            self.pending = Some(submitted);
        }
        if copy_plate {
            let state = Arc::new(AtomicU8::new(0));
            let done = state.clone();
            self.plate_copy.slice(..).map_async(wgpu::MapMode::Read, move |r| done.store(if r.is_ok() { 1 } else { 2 }, Ordering::Release));
            self.plate_mapping = Some(state);
        }
        if copy_grid {
            let state = Arc::new(AtomicU8::new(0));
            let done = state.clone();
            self.grid_copy.slice(..).map_async(wgpu::MapMode::Read, move |r| done.store(if r.is_ok() { 1 } else { 2 }, Ordering::Release));
            self.grid_mapping = Some(state);
        }
        slot
    }

    /// Makes the glow from the frame's light: halved level by level, then
    /// grown back up, each level taking in the wider ones below it.
    fn spread(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut draw = |target: &wgpu::TextureView, pipeline: &wgpu::RenderPipeline, from: &wgpu::BindGroup, load| {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("glow"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: target, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load, store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_blend_constant(wgpu::Color { r: GLOW_WIDE, g: GLOW_WIDE, b: GLOW_WIDE, a: GLOW_WIDE });
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_bind_group(1, from, &[]);
            pass.draw(0..3, 0..1);
        };
        for (level, from) in self.glow_levels.iter().zip(&self.shrink_groups) {
            draw(level, &self.shrink_pipeline, from, wgpu::LoadOp::Clear(wgpu::Color::BLACK));
        }
        for (level, from) in self.glow_levels.iter().zip(&self.grow_groups[1..]).rev() {
            draw(level, &self.grow_pipeline, from, wgpu::LoadOp::Load);
        }
    }

    fn copy_grid(&self, encoder: &mut wgpu::CommandEncoder, buffer: &wgpu::Buffer, offset: usize) {
        let grid = &self.grid;
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &self.plate, mip_level: grid.level, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: offset as u64, bytes_per_row: Some(grid.stride as u32), rows_per_image: Some(grid.size.height) },
            },
            grid.size,
        );
    }

    /// Updates the guess's gain from the last grid copy, if the GPU has made
    /// it. Does not wait: the gain is a frame or two behind.
    /// Takes the plate's coarse level copied for the guess's light, if the
    /// GPU has made it, and says how much the guess should be brightened,
    /// leaving out the cells near the person in `mask`. Keeps the last
    /// answer when there are too few cells left to tell by.
    fn follow_light(&mut self, mask: Option<&PersonMask>) {
        let Some(state) = self.grid_mapping.as_ref() else { return };
        let _ = self.device.poll(wgpu::PollType::Poll);
        match state.load(Ordering::Acquire) {
            0 => {}
            1 => {
                let g = &self.grid;
                let now = self.grid_copy.slice(..).get_mapped_range().ok().map(|view| Grid::decode(&view, g.stride, g.size.width as usize, g.size.height as usize));
                self.grid_copy.unmap();
                self.grid_mapping = None;
                if let Some(now) = now {
                    let covered = mask.map(|m| covered(m, now.width, now.height)).unwrap_or_default();
                    if self.photo {
                        self.match_photo(&now, &covered);
                    } else if let Some(light) = self.pin.gain(&now, &covered) {
                        self.fill_gain = light.middle;
                        self.fill_odd = light.odd;
                        self.write_light(&light.cells);
                    }
                }
            }
            // The map failed, so the buffer is free again.
            _ => self.grid_mapping = None,
        }
    }

    /// Whether the plate learned from the last frame drawn: not from one
    /// without its own mask, nor from a black one.
    pub fn learned(&self) -> bool {
        self.learned
    }

    /// Whether the plate forgot what it had learned at the last frame drawn,
    /// as the picture has become much brighter since.
    pub fn started_over(&self) -> bool {
        self.started_over
    }

    /// How many frames with their own mask were not learned from because
    /// they were dark, so far.
    pub fn dark_frames(&self) -> u32 {
        self.dark
    }

    /// The last frame's brightness, as [`brightness`] gives it.
    pub fn brightness(&self) -> f32 {
        self.brightness
    }

    /// How much the guess shown is brightened, per channel, to follow the
    /// light: the middle of it, as it differs across the picture.
    pub fn fill_gain(&self) -> [f32; 3] {
        self.fill_gain
    }

    /// The share of the background around the person that no longer looks
    /// as it did when the guess or photo was made, beyond the light: see
    /// [`crate::fill::Light::odd`].
    pub fn fill_odd(&self) -> f32 {
        self.fill_odd
    }

    /// Moves the photo's tones and light toward the camera's.
    fn match_photo(&mut self, now: &Grid, covered: &[bool]) {
        // Telling them takes some 10 ms, and they change slowly: so only now
        // and then, moving toward the last ones told on every frame.
        if self.match_in == 0 || self.match_to.is_none() {
            if let Some((tone, light)) = self.pin.matched(now, covered) {
                self.fill_gain = light.middle;
                self.fill_odd = light.odd;
                self.match_to = Some((tone, light.cells));
            }
            self.match_in = MATCH_EVERY;
        }
        self.match_in -= 1;
        let Some((to_tone, to_cells)) = &self.match_to else { return };
        let (tone, cells) = match self.matched.take() {
            Some((mut shown, mut cells)) => {
                shown.follow(to_tone, MATCH_RATE);
                for (c, to) in cells.iter_mut().flatten().zip(to_cells.iter().flatten()) {
                    *c += (to - *c) * MATCH_RATE;
                }
                (shown, cells)
            }
            None => (to_tone.clone(), to_cells.clone()),
        };
        self.write_tone(&tone);
        self.write_light(&cells);
        self.matched = Some((tone, cells));
    }

    fn write_tone(&mut self, tone: &Tone) {
        let bytes: Vec<u8> = tone.table().iter().flat_map(|&[r, g, b]| [r, g, b, 1.0]).flat_map(|v| half(v).to_le_bytes()).collect();
        self.queue.write_texture(
            self.tone_table.as_image_copy(),
            &bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256 * 8), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 256, height: 1, depth_or_array_layers: 1 },
        );
    }

    /// Sets how much the guess is brightened on each cell of the grid.
    fn write_light(&mut self, cells: &[[f32; 3]]) {
        let size = self.grid.size;
        if cells.len() != (size.width * size.height) as usize {
            return;
        }
        let bytes: Vec<u8> = cells.iter().flat_map(|&[r, g, b]| [r, g, b, 1.0]).flat_map(|v| half(v).to_le_bytes()).collect();
        self.queue.write_texture(
            self.light.as_image_copy(),
            &bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(size.width * 8), rows_per_image: Some(size.height) },
            size,
        );
    }

    /// Asks for a copy of the plate with the next frame drawn, for
    /// [`Self::take_plate`].
    pub fn copy_plate(&mut self) {
        self.want_plate = true;
    }

    /// Whether a plate copy has been asked for and not yet taken: false
    /// again if it failed.
    pub fn copying_plate(&self) -> bool {
        self.want_plate || self.plate_mapping.is_some()
    }

    /// The plate copy asked for, once the GPU has made it. Does not wait.
    pub fn take_plate(&mut self) -> Option<PlateCopy> {
        let state = self.plate_mapping.as_ref()?;
        let _ = self.device.poll(wgpu::PollType::Poll);
        match state.load(Ordering::Acquire) {
            0 => None,
            1 => {
                let data = self.plate_copy.slice(..).get_mapped_range().ok().map(|view| view.to_vec());
                self.plate_copy.unmap();
                self.plate_mapping = None;
                let (width, height) = self.size;
                let g = &self.grid;
                data.map(|data| {
                    let grid = Grid::decode(&data[g.offset..], g.stride, g.size.width as usize, g.size.height as usize);
                    PlateCopy { width, height, stride: self.plate_stride, data, grid }
                })
            }
            // The map failed, so the buffer is free again.
            _ => {
                self.plate_mapping = None;
                None
            }
        }
    }

    /// Drops the background guess, from the next frame on.
    pub fn clear_fill(&mut self) {
        let (width, height) = self.size;
        let clear = Fill { width, height, rgba: vec![0; (width * height * 4) as usize], guessed: 0.0, ms: 0.0, pin: Pin::none(), matched: [1.0; 3], plate: Vec::new(), photo: false };
        self.set_fill(&clear);
        self.seam_on = false;
    }

    /// Shows `fill` over the plate as much as its alpha says, from the next
    /// frame on.
    pub fn set_fill(&mut self, fill: &Fill) {
        if (fill.width, fill.height) != self.size {
            return;
        }
        self.pin = fill.pin.clone();
        self.matched = None;
        self.match_to = None;
        self.write_tone(&Tone::same());
        // A photo fills the whole picture, so it has no seam.
        self.photo = fill.photo;
        self.seam_on = !fill.photo;
        self.seam_fresh = true;
        // Until the next grid copy says otherwise.
        self.fill_gain = [1.0; 3];
        self.fill_odd = 0.0;
        let size = self.grid.size;
        self.write_light(&vec![[1.0; 3]; (size.width * size.height) as usize]);
        self.queue.write_texture(
            self.fill.as_image_copy(),
            &fill.rgba,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(fill.width * 4), rows_per_image: Some(fill.height) },
            wgpu::Extent3d { width: fill.width, height: fill.height, depth_or_array_layers: 1 },
        );
    }

    /// Waits for the last captured program frame and calls `f` with its BGRA
    /// pixels and the bytes between rows. None if no frame was captured or
    /// the GPU did not deliver it.
    pub fn read_program<R>(&mut self, f: impl FnOnce(&[u8], usize) -> R) -> Option<R> {
        let submitted = self.pending.take()?;
        let slice = self.readback.slice(..);
        let (tx, rx) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let timeout = Duration::from_millis(250);
        // Another thread may poll the device and run the callback, so wait
        // on the channel either way.
        let _ = self.device.poll(wgpu::PollType::Wait { submission_index: Some(submitted), timeout: Some(timeout) });
        match rx.recv_timeout(timeout) {
            Ok(Ok(())) => {
                let out = slice.get_mapped_range().ok().map(|view| f(&view, self.readback_stride));
                self.readback.unmap();
                out
            }
            // The map failed, so the buffer is free again.
            Ok(Err(_)) => None,
            // Still waiting: unmapping cancels the map, so the buffer can be
            // copied into again.
            Err(_) => {
                self.readback.unmap();
                None
            }
        }
    }
}

/// Whether anything in a scene may give light.
fn gives_light(scene: &Scene, aura: f32) -> bool {
    aura > 0.0 || scene.sweep.is_some() || scene.dissolve.is_some() || scene.sprites.iter().any(|s| s.kind >= SPRITE_EMBER)
}

/// `v` as a half float, for values from about 6e-5 to 65000, as the light's.
fn half(v: f32) -> u16 {
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    if exp <= 0 {
        return 0;
    }
    // Round to nearest, carrying into the exponent.
    let rounded = (((exp as u32) << 10) | ((bits & 0x7f_ffff) >> 13)) + ((bits >> 12) & 1);
    rounded.min(0x7bff) as u16
}

fn texture(device: &wgpu::Device, label: &str, width: u32, height: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

fn camera_texture(device: &wgpu::Device, (w, h): (u32, u32)) -> wgpu::Texture {
    texture(device, "camera", w, h, wgpu::TextureFormat::Bgra8UnormSrgb, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC)
}

fn mask_texture(device: &wgpu::Device, (w, h): (u32, u32)) -> wgpu::Texture {
    texture(device, "mask", w, h, wgpu::TextureFormat::R8Unorm, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST)
}

fn sprite_buffer(device: &wgpu::Device, count: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sprites"),
        size: (count * std::mem::size_of::<Sprite>()) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn bind(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, camera: &wgpu::Texture, mask: &wgpu::Texture, sampler: &wgpu::Sampler, params: &wgpu::Buffer) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("composite"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&camera.create_view(&Default::default())) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&mask.create_view(&Default::default())) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
            wgpu::BindGroupEntry { binding: 3, resource: params.as_entire_binding() },
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::{Compositor, Look, brightness, half, lit, outgrown};
    use crate::effects::{ORB_SPHERE, SPRITE_ORB, Scene, Sprite};
    use crate::fill::Grid;
    use crate::offline::block_on;
    use eframe::wgpu;
    use kawarimi_camera::Frame;

    fn flat(bgra: [u8; 4]) -> Frame {
        Frame::new(64, 36, bgra.repeat(64 * 36), 0.0, 0)
    }

    #[test]
    fn black_frames_are_not_learned_from() {
        // A camera's first frames, as in the fourth live test: 0..2 of 255.
        assert!(!lit(brightness(&flat([1, 2, 1, 255]))));
        assert!(!lit(brightness(&flat([0, 0, 0, 255]))));
        // A dim room still counts, by its brightest channel.
        assert!(lit(brightness(&flat([2, 3, 30, 255]))));
        assert!(lit(brightness(&flat([20, 20, 20, 255]))));
        // A bright lamp in a black frame is not enough on its own.
        let mut frame = flat([0, 0, 0, 255]);
        frame.data[..4].copy_from_slice(&[255, 255, 255, 255]);
        assert!(!lit(brightness(&frame)));
    }

    #[test]
    fn a_plate_learned_while_the_camera_woke_is_dropped() {
        // Fading in from black, quickly or slowly, to 145 as in a live test.
        for rise in [1.02f32, 1.1, 1.45] {
            let (mut first, mut now) = (None, 8.0f32);
            while now < 145.0 {
                if first.is_none() || outgrown(first, now) {
                    first = Some(now);
                }
                now *= rise;
            }
            assert!(first.unwrap() > 145.0 / 1.5 / rise, "still holds what it learned at {first:?}, rising by {rise}");
        }
        // Flicker, and a hand over the camera, do not lose the background.
        for now in [100.0, 130.0, 40.0, 100.0, 140.0] {
            assert!(!outgrown(Some(100.0), now));
        }
        assert!(!outgrown(None, 145.0));
    }

    #[test]
    fn halves_round_trip() {
        assert_eq!([half(1.0), half(0.5), half(1.5), half(2.0)], [0x3c00, 0x3800, 0x3e00, 0x4000]);
        // Read back as the plate's grid is: within half a step of 1/1024.
        for v in [0.53f32, 0.97, 1.03, 1.0995, 1.87] {
            let bytes: Vec<u8> = [v, v, v, v].iter().flat_map(|&v| half(v).to_le_bytes()).collect();
            let back = Grid::decode(&bytes, 8, 1, 1).cells[0][0];
            assert!((back - v).abs() <= v / 2048.0, "{v} came back {back}");
        }
    }

    /// The program's pixels, as rows of BGRA, for a frame with `scene` on it.
    fn program(compositor: &mut Compositor, frame: &Frame, scene: &Scene) -> Vec<u8> {
        compositor.render(frame, None, false, Look::default(), scene, true);
        let mut out = Vec::new();
        let row = frame.width as usize * 4;
        compositor.read_program(|bgra, stride| out = bgra.chunks(stride).take(frame.height as usize).flat_map(|r| r[..row].to_vec()).collect());
        out
    }

    #[test]
    fn light_spreads_and_leaves_the_rest_of_the_time_alone() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
            eprintln!("no GPU here: skipped");
            return;
        };
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
        let (w, h) = (640u32, 360u32);
        let mut compositor = Compositor::new(&device, &queue, w, h);
        // Every shade, up to a wall of white, which must not glow by itself.
        let shades = (0..w * h).flat_map(|i| {
            let (x, y) = (i % w, i / w);
            if x > w / 2 { [255, 255, 255, 255] } else { [(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8, 255] }
        });
        let camera = Frame::new(w, h, shades.collect(), 0.0, 0);
        let plain = program(&mut compositor, &camera, &Scene::default());
        let most = plain.iter().zip(&camera.data[..]).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        assert!(most == 0, "the camera's picture came out up to {most} steps off");

        let dark = Frame::new(w, h, [10, 10, 10, 255].repeat((w * h) as usize), 0.0, 1);
        let ball = Sprite { pos: [0.89, 0.5], size: 0.15, alpha: 1.0, kind: SPRITE_ORB, seed: 0.3, extra: [ORB_SPHERE, 0.0], ..Sprite::default() };
        let blue = |picture: &[u8], x: u32| picture[((h / 2 * w + x) * 4) as usize];
        let lit = program(&mut compositor, &dark, &Scene { sprites: vec![ball], ..Scene::default() });
        assert!(blue(&lit, w / 2) > 200, "the ball is {}", blue(&lit, w / 2));
        // Outside its own quad, a third of the height away from its middle.
        assert!(blue(&lit, w / 2 + h / 3) > 14, "beside it is {}", blue(&lit, w / 2 + h / 3));
        let after = program(&mut compositor, &dark, &Scene::default());
        assert!(after == dark.data[..], "light stayed behind");
    }

    #[test]
    fn the_clock_stays_fine_enough_for_noise() {
        assert_eq!(Look::clock(12.5), 12.5);
        // A recording's times count from when the computer started.
        let (a, b) = (Look::clock(900_000.0), Look::clock(900_000.0 + 1.0 / 60.0));
        assert!((b - a - 1.0 / 60.0).abs() < 1e-3, "{a} {b}");
    }
}
