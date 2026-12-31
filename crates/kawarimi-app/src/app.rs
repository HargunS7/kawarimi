//! The app: runs the pipeline and shows it in the window (see ui.rs).

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use eframe::egui::{self, Color32, Pos2, Rect, Stroke, TextureId, pos2, vec2};
use eframe::{egui_wgpu, wgpu};

use crate::compositor::{Compositor, RING};
use crate::effects::{Command, Kind};
use crate::pipeline::{PhotoAsk, Pipeline, Shown, lock};
use crate::ui::{Art, Ask, COMPACT, Options, SMALLEST, View};

/// Where the window's choices are kept between runs.
const OPTIONS: &str = "options";

/// Bones between the 21 hand landmarks, for drawing.
const HAND_BONES: [(usize, usize); 21] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
];

/// Things the app does on its own, for testing.
#[derive(Clone, Debug)]
pub struct Timers {
    pub quit_after: Option<f64>,
    pub minimize_at: Option<f64>,
    /// Seconds after start at which to start or reverse `effect`.
    pub trigger_at: Vec<f64>,
    /// Seconds after start at which to ask for the background photo.
    pub photo_at: Option<f64>,
    /// Seconds after start at which to start teaching it the hands.
    pub teach_at: Option<f64>,
    pub effect: Kind,
    /// Where to write program frames while an effect runs.
    pub dump: Option<PathBuf>,
    pub record: Option<PathBuf>,
    /// A picture to use in place of the camera.
    pub still: Option<PathBuf>,
}

pub struct App {
    pipeline: Pipeline,
    _responsive: crate::platform::Responsive,
    textures: Vec<TextureId>,
    art: Art,
    _art: [egui::TextureHandle; 4],
    /// The system asks for less movement.
    still: bool,
    /// Whether the window is at its compact size, and the size it had before.
    compact: bool,
    full_size: egui::Vec2,
    options: Options,
    timers: Timers,
    started: Instant,
    /// The window's surface was not set up, because the GPU was in use.
    surface_failed: Arc<AtomicBool>,
    surface: Option<egui_wgpu::SurfaceConfig>,
}

/// Setting up the window's surface (at each change of size) fails if the video
/// thread gives the GPU work at that moment. wgpu ends the app for any error by
/// default, so note this one for `ui` to try again, and end for the others.
fn survive_busy_gpu(device: &wgpu::Device, ctx: egui::Context) -> Arc<AtomicBool> {
    let failed = Arc::new(AtomicBool::new(false));
    let noted = failed.clone();
    device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
        let text = error.to_string();
        if !text.contains("idle before reconfiguring the Surface") {
            panic!("wgpu error: {text}");
        }
        noted.store(true, Ordering::Relaxed);
        ctx.request_repaint();
    }));
    failed
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, models: PathBuf, timers: Timers) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        crate::ui::style(&cc.egui_ctx);
        let (art, handles) = crate::ui::art(&cc.egui_ctx);
        let render_state: &egui_wgpu::RenderState = cc.wgpu_render_state.as_ref().ok_or("Kawarimi needs the wgpu renderer")?;
        let device = &render_state.device;
        let surface_failed = survive_busy_gpu(device, cc.egui_ctx.clone());
        let compositor = Compositor::new(device, &render_state.queue, crate::WIDTH, crate::HEIGHT);
        // The output ring, then the camera's own picture.
        let textures = {
            let mut renderer = render_state.renderer.write();
            compositor.views.iter().chain([&compositor.self_view]).map(|view| renderer.register_native_texture(device, view, wgpu::FilterMode::Linear)).collect()
        };
        println!("GPU: {} ({:?})", render_state.adapter.get_info().name, render_state.adapter.get_info().backend);
        let pipeline = Pipeline::start(compositor, cc.egui_ctx.clone(), models, timers.dump.clone(), timers.record.clone(), timers.still.clone());
        if !timers.trigger_at.is_empty() {
            // From a thread, so it works while the window is minimized.
            let (shared, times, kind) = (pipeline.shared.clone(), timers.trigger_at.clone(), timers.effect);
            std::thread::spawn(move || {
                let start = Instant::now();
                for at in times {
                    std::thread::sleep(std::time::Duration::from_secs_f64(at).saturating_sub(start.elapsed()));
                    lock(&shared.commands).push(Command::Toggle(kind));
                }
            });
        }
        if let Some(at) = timers.photo_at {
            let shared = pipeline.shared.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs_f64(at));
                lock(&shared.photo_asks).push(PhotoAsk::Take);
            });
        }
        if let Some(at) = timers.teach_at {
            let shared = pipeline.shared.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs_f64(at));
                lock(&shared.teach_asks).push(crate::teach::Ask::Start);
            });
        }
        if let Some(seconds) = timers.quit_after {
            // A minimized window may not run `ui`, so ask from another thread too.
            let ctx = cc.egui_ctx.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs_f64(seconds + 0.5));
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                ctx.request_repaint();
            });
        }
        let options = cc.storage.and_then(|s| s.get_string(OPTIONS)).map_or_else(Options::default, |text| Options::load(&text));
        // The camera inside a signed build of the app.
        crate::install::camera();
        Ok(Self {
            pipeline,
            _responsive: crate::platform::Responsive::begin(),
            surface_failed,
            surface: None,
            textures,
            art,
            _art: handles,
            still: crate::platform::reduce_motion(),
            compact: false,
            full_size: egui::vec2(1280.0, 800.0),
            options,
            timers,
            started: Instant::now(),
        })
    }
}

impl App {
    /// Sets up the window's surface again if that failed. egui only does so for a
    /// changed configuration, so ask for another one for a frame.
    fn retry_surface(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        let Some(now) = frame.wgpu_surface_config() else { return };
        let usual = *self.surface.get_or_insert(now);
        if self.surface_failed.swap(false, Ordering::Relaxed) && now == usual {
            let latency = if usual.desired_maximum_frame_latency == Some(1) { 2 } else { 1 };
            frame.set_wgpu_surface_config(egui_wgpu::SurfaceConfig { desired_maximum_frame_latency: Some(latency), ..usual });
            ctx.request_repaint();
        } else if now != usual {
            frame.set_wgpu_surface_config(usual);
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        self.retry_surface(ui.ctx(), frame);
        let elapsed = self.started.elapsed().as_secs_f64();
        if self.timers.quit_after.is_some_and(|s| elapsed >= s) {
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
        }
        if self.timers.minimize_at.is_some_and(|s| elapsed >= s) {
            self.timers.minimize_at = None;
            println!("minimizing the window at {elapsed:.1} s");
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Minimized(true));
        }
        let shared = self.pipeline.shared.clone();

        let shown = lock(&shared.shown).clone();
        let view = View {
            picture: shown.as_ref().map(|s| self.textures[s.slot]),
            // Only a camera of the output's size is copied.
            own: shown.as_ref().filter(|s| s.size == (crate::WIDTH, crate::HEIGHT)).map(|_| self.textures[RING]),
            art: self.art,
            returning: shared.returning.load(std::sync::atomic::Ordering::Relaxed),
            still: self.still,
            status: lock(&shared.status).clone(),
            virtual_camera: lock(&shared.virtual_camera).clone(),
            summary: lock(&shared.summary).clone(),
            stage: *lock(&shared.stage),
            photo: *lock(&shared.photo),
            seen: *lock(&shared.backdrop),
            sign: shown.as_ref().zip(*lock(&shared.sign)).map(|(s, sign)| (sign.kind, sign.progress, [sign.at[0] / s.size.0 as f32, sign.at[1] / s.size.1 as f32])),
            powers: *lock(&shared.powers),
            sign_seen: lock(&shared.sign_seen).clone(),
            lesson: *lock(&shared.lesson),
            learned: *lock(&shared.learned),
            guessing: shared.guessing.load(std::sync::atomic::Ordering::Relaxed),
        };
        let out = crate::ui::window(ui, &view, &mut self.options);
        self.size_window(ui.ctx());
        for ask in out.asks {
            match ask {
                Ask::Effect(kind) if self.timers.trigger_at.is_empty() => lock(&shared.commands).push(Command::Toggle(kind)),
                // A timed test runs its own plan, which a stray key or click
                // would turn the other way round.
                Ask::Effect(kind) => println!("effect: {} ignored at {:.2} s, during a timed test", kind.name(), self.started.elapsed().as_secs_f64()),
                Ask::Photo(ask) => lock(&shared.photo_asks).push(ask),
                Ask::Power(power) => lock(&shared.power_asks).push(power),
                Ask::Teach(ask) => lock(&shared.teach_asks).push(ask),
            }
        }
        // Nor do hand signs start anything during a timed test.
        let live = self.timers.trigger_at.is_empty();
        *lock(&shared.sign_settings) = crate::signs::Settings { on: self.options.signs.on && live, ..self.options.signs };
        *lock(&shared.power_settings) = if live { self.options.powers } else { crate::powers::Settings { on: [false; crate::powers::Power::ALL.len()] } };
        lock(&shared.look).mask_tint = if self.options.mask { 1.0 } else { 0.0 };
        // Over their own picture while they are gone, else over the preview.
        // While being taught, to show the hand is seen.
        let teaching = matches!(view.lesson, crate::teach::Status::Step { .. });
        if let (true, Some(shown), Some(rect)) = (self.options.landmarks || teaching, &shown, out.own.or(out.picture)) {
            self.draw_overlay(&ui.painter().with_clip_rect(rect), rect, shown);
        }
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        storage.set_string(OPTIONS, self.options.save());
    }

    fn on_exit(&mut self) {
        self.pipeline.stop();
    }
}

impl App {
    /// Shrinks the window to compact, or back, when the user asks.
    fn size_window(&mut self, ctx: &egui::Context) {
        if self.options.compact == self.compact {
            return;
        }
        self.compact = self.options.compact;
        let now = ctx.input(|i| i.viewport().inner_rect.map(|r| r.size()));
        if self.compact {
            if let Some(size) = now.filter(|s| s.x >= SMALLEST.x) {
                self.full_size = size;
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(false));
            ctx.send_viewport_cmd(egui::ViewportCommand::MinInnerSize(COMPACT));
            ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(COMPACT));
        } else {
            // Settings and the help on calls open at the smallest full size.
            let size = if self.options.settings || self.options.calls_open { SMALLEST } else { self.full_size };
            ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(size));
            ctx.send_viewport_cmd(egui::ViewportCommand::MinInnerSize(SMALLEST));
        }
    }

    fn draw_overlay(&self, painter: &egui::Painter, rect: Rect, shown: &Shown) {
        let Some(vision) = &shown.vision else { return };
        let (w, h) = (shown.size.0 as f32, shown.size.1 as f32);
        let to_screen = |x: f32, y: f32| -> Pos2 {
            let u = if self.options.mirror { 1.0 - x / w } else { x / w };
            pos2(rect.left() + u * rect.width(), rect.top() + y / h * rect.height())
        };
        const EYES: Color32 = Color32::from_rgb(255, 98, 119);
        const BONES: Color32 = Color32::from_rgb(92, 200, 255);
        let graphite = Color32::from_rgba_unmultiplied(22, 23, 27, 230);
        // Smaller over the small picture of themselves.
        let scale = (rect.width() / 900.0).clamp(0.4, 1.0);
        for face in &vision.faces {
            let a = to_screen(face.xmin, face.ymin);
            let b = to_screen(face.xmin + face.width, face.ymin + face.height);
            painter.rect_stroke(Rect::from_two_pos(a, b), 4.0, Stroke::new(3.0 * scale, Color32::WHITE), egui::StrokeKind::Middle);
            for p in [face.right_eye, face.left_eye] {
                painter.circle_filled(to_screen(p.x, p.y), 5.0 * scale, EYES);
            }
        }
        for hand in &vision.hands {
            let pts: Vec<Pos2> = hand.landmarks.iter().map(|l| to_screen(l.x, l.y)).collect();
            for (a, b) in HAND_BONES {
                painter.line_segment([pts[a], pts[b]], Stroke::new(3.0 * scale, BONES));
            }
            for p in &pts {
                painter.circle_filled(*p, 4.0 * scale, Color32::WHITE);
            }
            // What it is taken to be doing.
            let text = painter.layout_no_wrap(crate::powers::reading(hand).to_owned(), egui::FontId::proportional(13.0), Color32::WHITE);
            let around = Rect::from_center_size(pts[0] + vec2(0.0, 18.0), text.size() + vec2(16.0, 6.0));
            painter.rect_filled(around, 7.0, graphite);
            painter.galley(around.center() - text.size() / 2.0, text, Color32::WHITE);
        }
    }
}
