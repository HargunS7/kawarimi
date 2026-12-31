//! What the window looks like. It is drawn from a [`View`], plain data, so
//! `--offline DIR --scenes ui` can draw it with no camera and no window: see
//! `sheet`.
//!
//! The camera picture is the window: it runs edge to edge, with a dock of
//! moves along the bottom and a few things floating on it. Graphite and white
//! at rest; red marks vanishing, blue the hand powers, amber something to fix.
//! While others can't see you the dock turns red and a red frame closes round
//! the window.

use std::sync::Arc;

use eframe::egui::{
    self, Align, Align2, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Frame, Id, Key, LayerId, Layout, Margin, Order, Painter, Pos2, Rect, Response, RichText, Sense, Shape, Stroke, StrokeKind, TextureHandle, TextureId, Ui,
    UiBuilder, Vec2, pos2,
    epaint::{Shadow, text::VariationCoords},
    text::{LayoutJob, TextFormat},
    vec2,
};

use crate::effects::{Kind, Stage};
use crate::guide;
use crate::photo::GIVE_UP;
use crate::pipeline::{PhotoAsk, PhotoStatus};
use crate::powers::{self, Power};
use crate::teach;

const fn rgb(r: u8, g: u8, b: u8) -> Color32 {
    Color32::from_rgb(r, g, b)
}

const TEXT: Color32 = rgb(246, 247, 249);
const RED: Color32 = rgb(229, 40, 67);
const RED_HOVER: Color32 = rgb(242, 58, 85);
const RED_BRIGHT: Color32 = rgb(255, 98, 119);
const RED_DARK: Color32 = rgb(199, 31, 56);
const BLUE: Color32 = rgb(14, 134, 184);
const CYAN: Color32 = rgb(69, 199, 245);
const AMBER: Color32 = rgb(255, 181, 71);
const GREEN: Color32 = rgb(61, 220, 151);
const SHEET: Color32 = rgb(29, 31, 36);
const SHEET_LINE: Color32 = rgb(48, 51, 59);
const GRAPHITE: Color32 = rgb(22, 23, 27);
const BEHIND: Color32 = rgb(11, 12, 14);
const PLAIN: Color32 = rgb(56, 59, 69);
const PLAIN_HOVER: Color32 = rgb(75, 79, 92);
const MUTED: Color32 = rgb(166, 171, 184);
const OFF_SWITCH: Color32 = rgb(69, 73, 85);

/// Labels on the picture: graphite, mostly solid.
fn over() -> Color32 {
    GRAPHITE.gamma_multiply(0.9)
}

/// The dock's colours, which turn while the person is gone.
#[derive(Clone, Copy)]
struct Palette {
    dock: Color32,
    tile: Color32,
    line: Color32,
    soft: Color32,
}

impl Palette {
    /// `gone` of the way from the colours at rest to the red ones.
    fn at(gone: f32) -> Self {
        let mix = |a: Color32, b: Color32| a.lerp_to_gamma(b, gone);
        Palette { dock: mix(GRAPHITE, RED_DARK), tile: mix(rgb(38, 40, 47), rgb(163, 21, 43)), line: mix(PLAIN, rgb(233, 99, 122)), soft: mix(MUTED, rgb(255, 211, 217)) }
    }
}

/// Keys that start or reverse each effect, in `Kind::ALL` order.
const KEYS: [Key; Kind::ALL.len()] = [
    Key::Num1,
    Key::Num2,
    Key::Num3,
    Key::Num4,
    Key::Num5,
    Key::Num6,
    Key::Num7,
    Key::Num8,
    Key::A,
    Key::S,
    Key::D,
    Key::F,
    Key::G,
    Key::H,
    Key::J,
    Key::K,
];
/// Keys that show each hand power, in `Power::ALL` order.
const POWER_KEYS: [Key; Power::ALL.len()] = [Key::Q, Key::W, Key::E, Key::R, Key::T, Key::Y, Key::U, Key::I];
/// The key that takes the background photo.
const PHOTO_KEY: Key = Key::B;

/// The window while compact, and the smallest it is otherwise.
pub const COMPACT: Vec2 = vec2(360.0, 280.0);
pub const SMALLEST: Vec2 = vec2(760.0, 520.0);

const READY_HINT: &str = "Ready. Calls see the picture unmirrored.";

/// What the window shows.
pub struct View {
    pub picture: Option<TextureId>,
    /// The camera's own picture, for while an effect has taken the person
    /// out of `picture`.
    pub own: Option<TextureId>,
    pub art: Art,
    pub status: String,
    pub virtual_camera: String,
    pub summary: String,
    pub stage: Stage,
    /// Whether a transition under way is bringing them back.
    pub returning: bool,
    pub photo: PhotoStatus,
    /// How much of the background behind the person has been seen, 0..1.
    pub seen: Option<f32>,
    pub guessing: bool,
    /// The hand sign being held, and where it is in the picture, 0..1.
    pub sign: Option<(Kind, f32, [f32; 2])>,
    pub sign_seen: String,
    pub powers: powers::Status,
    pub lesson: teach::Status,
    /// How well each taught pose is told apart, if the hands were taught.
    pub learned: Option<[Option<f32>; 5]>,
    /// The system asks for less movement.
    pub still: bool,
}

/// The pictures the window is drawn with.
#[derive(Clone, Copy, Default)]
pub struct Art {
    /// The mark, large and small.
    pub logo: TextureId,
    pub mark: TextureId,
    /// Every [`Icon`], white, in a grid.
    pub icons: TextureId,
    /// A picture of each effect and then of each power, in a grid.
    pub moves: TextureId,
}

/// What the user has set in the window.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub mirror: bool,
    pub mask: bool,
    pub landmarks: bool,
    pub settings: bool,
    pub signs: crate::signs::Settings,
    pub powers: powers::Settings,
    /// The effect the big button uses: the last one used.
    pub chosen: Kind,
    /// The user has put off the photo tip, or followed it.
    pub tip_done: bool,
    /// The user has read how to set up calls.
    pub calls_tip_done: bool,
    /// The window is small, to sit beside a call.
    pub compact: bool,
    /// The help on calls is open.
    pub calls_open: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self { mirror: true, mask: false, landmarks: false, settings: false, signs: Default::default(), powers: Default::default(), chosen: Kind::Sweep, tip_done: false, calls_tip_done: false, compact: false, calls_open: false }
    }
}

impl Options {
    /// The choices worth keeping between runs, as text.
    pub fn save(&self) -> String {
        let on: String = self.powers.on.iter().map(|&b| if b { '1' } else { '0' }).collect();
        format!(
            "mirror={}\nsigns={}\nsign_hold={}\nsound={}\npowers={on}\nchosen={}\ntip={}\ncalls_tip={}\ncompact={}",
            u8::from(self.mirror),
            u8::from(self.signs.on),
            self.signs.hold,
            u8::from(self.signs.sound),
            self.chosen.word(),
            u8::from(self.tip_done),
            u8::from(self.calls_tip_done),
            u8::from(self.compact)
        )
    }

    pub fn load(text: &str) -> Self {
        let mut o = Self::default();
        for (name, value) in text.lines().filter_map(|l| l.split_once('=')) {
            match name {
                "mirror" => o.mirror = value == "1",
                "signs" => o.signs.on = value == "1",
                "sign_hold" => o.signs.hold = value.parse().ok().filter(|h| (0.3..=2.0).contains(h)).unwrap_or(o.signs.hold),
                "sound" => o.signs.sound = value == "1",
                "powers" => {
                    for (on, c) in o.powers.on.iter_mut().zip(value.chars()) {
                        *on = c == '1';
                    }
                }
                "chosen" => o.chosen = Kind::from_word(value).unwrap_or(o.chosen),
                "tip" => o.tip_done = value == "1",
                "calls_tip" => o.calls_tip_done = value == "1",
                "compact" => o.compact = value == "1",
                _ => {}
            }
        }
        o
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Ask {
    Effect(Kind),
    Power(Power),
    Photo(PhotoAsk),
    Teach(teach::Ask),
}

#[derive(Default)]
pub struct Out {
    pub asks: Vec<Ask>,
    /// Where the picture is.
    pub picture: Option<Rect>,
    /// Where the picture of the person's own camera is, while shown.
    pub own: Option<Rect>,
}

/// The narrower face used for move names.
fn narrow_face() -> FontFamily {
    FontFamily::Name("narrow".into())
}

fn fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let fallback = fonts.families.get(&FontFamily::Proportional).cloned().unwrap_or_default();
    fonts.families.insert(narrow_face(), fallback);
    for (name, bytes, family) in [
        ("sofia", &include_bytes!("../../../assets/fonts/SofiaSans.ttf")[..], FontFamily::Proportional),
        ("sofia narrow", &include_bytes!("../../../assets/fonts/SofiaSansSemiCondensed.ttf")[..], narrow_face()),
    ] {
        fonts.font_data.insert(name.into(), Arc::new(FontData::from_static(bytes)));
        fonts.families.entry(family).or_default().insert(0, name.into());
    }
    ctx.set_fonts(fonts);
}

/// Sets the window's fonts, colours and shapes.
pub fn style(ctx: &egui::Context) {
    fonts(ctx);
    ctx.set_theme(egui::Theme::Dark);
    let mut v = egui::Visuals::dark();
    v.panel_fill = GRAPHITE;
    v.window_fill = GRAPHITE;
    v.override_text_color = Some(TEXT);
    v.selection.bg_fill = RED;
    v.selection.stroke = Stroke::new(2.0, CYAN);
    let corner = CornerRadius::same(9);
    for (w, fill) in [(&mut v.widgets.inactive, PLAIN), (&mut v.widgets.hovered, PLAIN_HOVER), (&mut v.widgets.active, PLAIN_HOVER), (&mut v.widgets.open, PLAIN)] {
        w.bg_fill = fill;
        w.weak_bg_fill = fill;
        w.bg_stroke = Stroke::NONE;
        w.corner_radius = corner;
        w.expansion = 0.0;
    }
    v.slider_trailing_fill = true;
    ctx.set_visuals_of(egui::Theme::Dark, v);
    ctx.global_style_mut(|s| {
        s.spacing.button_padding = vec2(12.0, 6.0);
        s.spacing.item_spacing = vec2(8.0, 6.0);
        s.spacing.interact_size.y = 24.0;
        s.interaction.selectable_labels = false;
    });
}

/// The app's icon, as eframe and the window want it.
pub fn icon() -> egui::IconData {
    eframe::icon_data::from_png_bytes(include_bytes!("../../../assets/icon.png")).unwrap_or_default()
}

fn load(ctx: &egui::Context, name: &str, png: &[u8]) -> TextureHandle {
    let icon = eframe::icon_data::from_png_bytes(png).unwrap_or_default();
    let image = egui::ColorImage::from_rgba_unmultiplied([icon.width as usize, icon.height as usize], &icon.rgba);
    ctx.load_texture(name, image, egui::TextureOptions { mipmap_mode: Some(egui::TextureFilter::Linear), ..egui::TextureOptions::LINEAR })
}

/// The window's pictures, loaded. The handles have to be kept.
pub fn art(ctx: &egui::Context) -> (Art, [TextureHandle; 4]) {
    let handles = [
        load(ctx, "logo", include_bytes!("../../../assets/icon.png")),
        load(ctx, "mark", include_bytes!("../../../assets/icon-small.png")),
        load(ctx, "icons", include_bytes!("../../../assets/icons.png")),
        load(ctx, "moves", include_bytes!("../../../assets/moves.png")),
    ];
    (Art { logo: handles[0].id(), mark: handles[1].id(), icons: handles[2].id(), moves: handles[3].id() }, handles)
}

/// The icons, in their order in `assets/icons.png`, 8 to a row.
#[derive(Clone, Copy, Debug)]
pub enum Icon {
    Crow,
    Swap,
    Runner,
    Flower,
    Fire,
    Lightning,
    Spiral,
    Hurricane,
    Star,
    Meteor,
    Sun,
    Hand,
    Fist,
    HandUp,
    HandDown,
    Pointing,
    Camera,
    Picture,
    Calls,
    Gear,
    Compact,
    Full,
    Busy,
    Infinity,
    Ghost,
    Sword,
    Wind,
    Sneaker,
    Diamonds,
    Waves,
    Portal,
    Circuit,
    Atom,
    Crosshair,
    Seal,
    Heart,
}

const ICON_GRID: Vec2 = vec2(8.0, 5.0);
/// The pictures in `assets/moves.png`, from `tools/make_previews.py`: how many
/// across and down, and how wide each is for its height.
const MOVE_GRID: [usize; 2] = [6, 4];
const MOVE_SHAPE: f32 = 16.0 / 9.0;

fn paint_icon(ui: &Ui, art: Art, icon: Icon, centre: Pos2, size: f32, color: Color32) {
    let i = icon as u32;
    let cell = vec2(1.0 / ICON_GRID.x, 1.0 / ICON_GRID.y);
    let uv = Rect::from_min_size(pos2((i % 8) as f32 * cell.x, (i / 8) as f32 * cell.y), cell);
    let rect = Rect::from_center_size(centre, Vec2::splat(size));
    egui::Image::from_texture((art.icons, rect.size())).uv(uv).tint(color).paint_at(ui, rect);
}

fn icon_of(kind: Kind) -> Icon {
    match kind {
        Kind::Crows => Icon::Crow,
        Kind::Smoke => Icon::Swap,
        Kind::Sweep => Icon::Runner,
        Kind::Petals => Icon::Flower,
        Kind::Burn => Icon::Fire,
        Kind::Lightning => Icon::Lightning,
        Kind::Rift => Icon::Spiral,
        Kind::Void => Icon::Infinity,
        Kind::Shadow => Icon::Ghost,
        Kind::Cleave => Icon::Sword,
        Kind::Decay => Icon::Wind,
        Kind::Step => Icon::Sneaker,
        Kind::Shatter => Icon::Diamonds,
        Kind::Water => Icon::Waves,
        Kind::Portal => Icon::Portal,
        Kind::Glitch => Icon::Circuit,
    }
}

fn power_icon(power: Power) -> Icon {
    match power {
        Power::Sphere => Icon::Hurricane,
        Power::Thunder => Icon::Star,
        Power::Wave => Icon::Meteor,
        Power::Aura => Icon::Sun,
        Power::Purple => Icon::Atom,
        Power::Gun => Icon::Crosshair,
        Power::Shield => Icon::Seal,
        Power::Hearts => Icon::Heart,
    }
}

/// The hand sign for an effect, in a few words.
fn sign_for(kind: Kind) -> Option<&'static str> {
    match kind {
        Kind::Sweep => Some("Two fingers to your forehead"),
        Kind::Crows => Some("Ram seal: two fingers of each hand up"),
        _ => None,
    }
}

/// What an effect does, shown where it has no sign, or its sign is off.
fn effect_line(kind: Kind) -> &'static str {
    match kind {
        Kind::Crows => "You break into crows",
        Kind::Smoke => "Swap with a log in a puff of smoke",
        Kind::Sweep => "Gone in a quarter second",
        Kind::Petals => "Blow away on a gust of blossom",
        Kind::Burn => "Burn away like paper",
        Kind::Lightning => "Gone in one flash",
        Kind::Rift => "Twist into your own eye",
        Kind::Void => "Space swallows the room, and you",
        Kind::Shadow => "Your shadow takes you into the floor",
        Kind::Cleave => "Fall apart along unseen cuts",
        Kind::Decay => "Crumble to dust on the wind",
        Kind::Step => "Leave only afterimages",
        Kind::Shatter => "They were looking at a mirror",
        Kind::Water => "Turn to water and fall",
        Kind::Portal => "A ring of sparks takes you",
        Kind::Glitch => "Drop out like a bad signal",
    }
}

/// A line of text in one weight and colour.
fn job(text: &str, size: f32, weight: f32, family: FontFamily, color: Color32) -> LayoutJob {
    let format = TextFormat { font_id: FontId::new(size, family), color, coords: VariationCoords::new([(b"wght", weight)]), ..TextFormat::default() };
    LayoutJob::single_section(text.to_owned(), format)
}

/// Text in the main face.
fn words(text: &str, size: f32, weight: f32, color: Color32) -> LayoutJob {
    job(text, size, weight, FontFamily::Proportional, color)
}

/// Lays out `text`, wrapped to `room`.
fn wrapped(p: &Painter, mut job: LayoutJob, room: f32, centred: bool) -> Arc<egui::Galley> {
    job.wrap.max_width = room;
    if centred {
        job.halign = Align::Center;
    }
    p.layout_job(job)
}

/// Paints a line of text at `at`.
fn write(p: &Painter, at: Pos2, anchor: Align2, job: LayoutJob) -> Rect {
    let galley = p.layout_job(job);
    let rect = anchor.anchor_size(at, galley.size());
    p.galley(rect.min, galley, TEXT);
    rect
}

/// The window's sizes, for how big it is.
#[derive(Clone, Copy, PartialEq)]
enum Class {
    Large,
    Small,
    Compact,
}

impl Class {
    fn of(size: Vec2) -> Self {
        if size.x < 600.0 {
            Class::Compact
        } else if size.x < 1100.0 || size.y < 680.0 {
            Class::Small
        } else {
            Class::Large
        }
    }

    /// The value for this size, of one for each.
    fn pick<T: Copy>(self, large: T, small: T, compact: T) -> T {
        match self {
            Class::Large => large,
            Class::Small => small,
            Class::Compact => compact,
        }
    }
}

/// Where the parts of the window are.
struct Places {
    class: Class,
    window: Rect,
    picture: Rect,
    dock: Rect,
    /// The settings sheet, off to the right while shut.
    sheet: Rect,
    /// How far open the sheet is, 0..1.
    open: f32,
    /// Whether the dock's names go beside their icons, not below them.
    beside: bool,
}

/// The width from which every name fits beside its icon.
const ROOMY: f32 = 1480.0;

impl Places {
    fn new(window: Rect, open: f32) -> Self {
        let class = Class::of(window.size());
        let (w, h) = (window.width(), window.height());
        let sheet_w = class.pick(344.0, 318.0, 318.0);
        let roomy = class == Class::Large && w >= ROOMY;
        let shut_dock: f32 = if roomy { 136.0 } else { class.pick(176.0, 163.0, 78.0) };
        let dock_h = shut_dock + (class.pick(176.0, 84.0, 78.0) - shut_dock) * open;
        let dock_top = window.bottom() - dock_h;
        let dock = Rect::from_min_max(pos2(window.left(), dock_top), pos2(window.right() - sheet_w * open, window.bottom()));
        // Edge to edge, running under the dock; centred above it in a tall window.
        let width = w.min(h * 16.0 / 9.0);
        let height = width * 9.0 / 16.0;
        let top = window.top() + ((dock_top - window.top() - height) / 2.0).max(0.0);
        let full = Rect::from_min_size(pos2(window.center().x - width / 2.0, top), vec2(width, height));
        // Whole, beside the sheet.
        let margin = class.pick(16.0, 12.0, 12.0);
        let room = vec2(w - sheet_w - 2.0 * margin, dock_top - window.top() - 8.0);
        let beside_w = room.x.min(room.y * 16.0 / 9.0).max(1.0);
        let beside_h = beside_w * 9.0 / 16.0;
        let beside = Rect::from_min_size(pos2(window.left() + margin, window.top() + (dock_top - window.top() - beside_h) / 2.0 + 4.0), vec2(beside_w, beside_h));
        let picture = Rect::from_min_max(full.min.lerp(beside.min, open), full.max.lerp(beside.max, open));
        let sheet = Rect::from_min_size(pos2(window.right() - sheet_w * open, window.top()), vec2(sheet_w, h));
        Places { class, window, picture, dock, sheet, open, beside: roomy && open == 0.0 }
    }

    /// The part of the picture the dock leaves in view.
    fn seen(&self) -> Rect {
        let mut r = self.picture;
        r.max.y = r.max.y.min(self.dock.top());
        r
    }
}

pub fn window(ui: &mut Ui, view: &View, options: &mut Options) -> Out {
    let mut out = Out::default();
    keys(ui, view, options, &mut out);
    egui::CentralPanel::default().frame(Frame::new().fill(GRAPHITE)).show(ui, |ui| {
        let window = ui.max_rect();
        ui.allocate_rect(window, Sense::hover());
        let lesson = view.lesson != teach::Status::Idle;
        // A lesson has the dock to itself, so the hands are not covered.
        let settings = options.settings && !lesson && Class::of(window.size()) != Class::Compact;
        let time = if view.still { 0.0 } else { 0.24 };
        let open = ui.ctx().animate_bool_with_time(Id::unique("settings open"), settings, time);
        let gone = ui.ctx().animate_bool_with_time(Id::unique("gone"), matches!(view.stage, Stage::Gone(_)), time);
        let places = Places::new(window, open);
        let pal = Palette::at(gone);

        // The window behind, then the picture and what lies on it.
        ui.painter().rect_filled(window, 0.0, pal.dock);
        picture(ui, &places, view, options, &mut out);
        top(ui, &places, view, options, &mut out);
        under(ui, &places, view, options, &mut out);
        dock(ui, &places, pal, view, options, &mut out);
        if open > 0.0 {
            sheet(ui, &places, view, options, &mut out);
        }
        cards(ui, &places, view, options, &mut out);
        if gone > 0.0 {
            let width = places.class.pick(6.0, 6.0, 4.0) * gone;
            ui.painter().rect_stroke(window, 10.0, Stroke::new(width, RED_DARK), StrokeKind::Inside);
        }
    });
    // Whatever was last used is what the big button does next.
    if let Some(&Ask::Effect(kind)) = out.asks.iter().find(|a| matches!(a, Ask::Effect(_))) {
        options.chosen = kind;
    }
    out
}

/// Keys are read apart from the buttons, so they work whatever is on show;
/// taken, so that Space does not also press a button that has the focus.
fn keys(ui: &mut Ui, view: &View, options: &mut Options, out: &mut Out) {
    // Not while a number is being typed, or a lesson is under way.
    let typing = ui.ctx().text_edit_focused();
    let teaching = matches!(view.lesson, teach::Status::Step { .. });
    ui.input_mut(|input| {
        if input.modifiers.any() || typing || teaching {
            return;
        }
        let mut pressed = |key| input.consume_key(egui::Modifiers::NONE, key);
        for (kind, key) in Kind::ALL.into_iter().zip(KEYS) {
            if pressed(key) {
                out.asks.push(Ask::Effect(kind));
            }
        }
        for (power, key) in Power::ALL.into_iter().zip(POWER_KEYS) {
            if pressed(key) {
                out.asks.push(Ask::Power(power));
            }
        }
        if pressed(PHOTO_KEY) {
            out.asks.push(Ask::Photo(PhotoAsk::Take));
        }
        if pressed(Key::Space) {
            out.asks.push(Ask::Effect(shown_effect(view, options)));
        }
        if options.calls_open && pressed(Key::Escape) {
            options.calls_open = false;
        }
    });
}

/// The effect the big button is about: the one under way, or the one chosen.
fn shown_effect(view: &View, options: &Options) -> Kind {
    match view.stage {
        Stage::Busy(kind) | Stage::Gone(kind) => kind,
        Stage::Shown => options.chosen,
    }
}

/// Words on a rounded label.
fn label(p: &Painter, at: Pos2, anchor: Align2, job: LayoutJob, fill: Color32) -> Rect {
    let size = job.sections.first().map_or(14.0, |s| s.format.font_id.size);
    let galley = p.layout_job(job);
    let rect = anchor.anchor_size(at, galley.size() + vec2(size * 1.7, size * 0.75));
    p.rect_filled(rect, size * 0.65, fill);
    p.galley(rect.center() - galley.size() / 2.0, galley, TEXT);
    rect
}

/// Draws an image with its corners rounded, mirrored if asked.
fn image(ui: &Ui, texture: TextureId, rect: Rect, mirror: bool, corner: f32) {
    let uv = if mirror { Rect::from_min_max(pos2(1.0, 0.0), pos2(0.0, 1.0)) } else { Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)) };
    egui::Image::from_texture((texture, rect.size())).uv(uv).corner_radius(corner).paint_at(ui, rect);
}

/// Points along a curve through `at(0..=1)`.
fn curve(n: usize, at: impl Fn(f32) -> Pos2) -> Vec<Pos2> {
    (0..=n).map(|i| at(i as f32 / n as f32)).collect()
}

/// An arc clockwise from the top, `part` of the way round.
fn arc(p: &Painter, centre: Pos2, radius: f32, part: f32, stroke: Stroke) {
    let line = curve(64, |t| {
        let (s, c) = (t * part.clamp(0.0, 1.0) * std::f32::consts::TAU).sin_cos();
        centre + vec2(s, -c) * radius
    });
    p.add(Shape::line(line, stroke));
}

/// The camera picture, with the things that belong on it.
fn picture(ui: &mut Ui, places: &Places, view: &View, options: &Options, out: &mut Out) {
    let class = places.class;
    let rect = places.picture;
    let seen = places.seen();
    let corner = 14.0 * places.open;
    let Some(texture) = view.picture else {
        ui.painter().rect_filled(rect.union(seen), corner, BEHIND);
        let large = class.pick(76.0, 76.0, 40.0);
        let logo = Rect::from_center_size(seen.center() - vec2(0.0, large * 0.4), Vec2::splat(large));
        egui::Image::from_texture((view.art.logo, logo.size())).paint_at(ui, logo);
        let p = ui.painter();
        let galley = wrapped(p, words(&view.status, class.pick(18.0, 18.0, 14.0), 600.0, TEXT), seen.width() - 40.0, true);
        p.galley(pos2(seen.center().x, logo.bottom() + 16.0), galley, TEXT);
        return;
    };
    image(ui, texture, rect, options.mirror, corner);
    out.picture = Some(rect);

    // While they are gone, their own picture in a corner, to sign by.
    let gone = matches!(view.stage, Stage::Gone(_));
    let mut hands_in = rect;
    if let (true, Some(own)) = (gone, view.own) {
        let width = rect.width() * 0.3;
        let size = vec2(width, width * 9.0 / 16.0);
        let margin = vec2(class.pick(20.0, 16.0, 9.0), class.pick(20.0, 12.0, 7.0));
        let inset = Rect::from_min_size(pos2(seen.right() - margin.x, seen.bottom() - margin.y) - size, size);
        let corner = class.pick(14.0, 14.0, 8.0);
        image(ui, own, inset, options.mirror, corner);
        let p = ui.painter();
        p.rect_stroke(inset, corner, Stroke::new(class.pick(3.0, 3.0, 2.0), Color32::WHITE), StrokeKind::Outside);
        label(p, inset.left_bottom() + vec2(6.0, -6.0), Align2::LEFT_BOTTOM, words("Only you see this", class.pick(13.0, 13.0, 11.0), 600.0, TEXT), over());
        hands_in = inset;
        out.own = Some(inset);
    }

    // Where something in the picture is, on screen.
    let on_screen = |[x, y]: [f32; 2]| pos2(hands_in.left() + if options.mirror { 1.0 - x } else { x } * hands_in.width(), hands_in.top() + y * hands_in.height());
    let p = ui.painter();
    let across = (rect.height() * 0.22).min(hands_in.height() * 0.45);
    if let Some((kind, held, at)) = view.sign {
        ring(p, on_screen(at), across, held, RED_BRIGHT, kind.name(), seen, class);
    } else if let Some((power, held, at)) = view.powers.arming {
        ring(p, on_screen(at), across, held, CYAN, power.name(), seen, class);
    }

    match view.photo {
        PhotoStatus::Waiting(left) => {
            let d = rect.height() * 0.4;
            let centre = seen.center() - vec2(0.0, class.pick(26.0, 20.0, 6.0));
            p.circle_filled(centre, d / 2.0, GRAPHITE.gamma_multiply(0.88));
            arc(p, centre, d * 0.45, left as f32 / GIVE_UP as f32, Stroke::new(d * 0.04, RED_BRIGHT));
            write(p, centre, Align2::CENTER_CENTER, words(&left.to_string(), rect.height() * 0.23, 800.0, TEXT));
            label(p, centre + vec2(0.0, d / 2.0 + 12.0), Align2::CENTER_TOP, words("Step out of the picture", class.pick(18.0, 16.0, 12.0), 700.0, TEXT), over());
        }
        PhotoStatus::Clear => {
            label(p, seen.center(), Align2::CENTER_CENTER, words("Stay out: taking the photo\u{2026}", class.pick(18.0, 16.0, 12.0), 700.0, TEXT), over());
        }
        _ => {}
    }
}

/// A ring round the hand that fills as its pose is held.
#[allow(clippy::too_many_arguments)]
fn ring(p: &Painter, at: Pos2, across: f32, held: f32, color: Color32, name: &str, inside: Rect, class: Class) {
    let radius = across.max(24.0) * 0.44;
    p.circle_stroke(at, radius, Stroke::new(radius * 0.27, GRAPHITE.gamma_multiply(0.6)));
    arc(p, at, radius, held, Stroke::new(radius * 0.18, color));
    let size = class.pick(15.0, 15.0, 12.0);
    let above = at.y - radius - size * 2.4 > inside.top();
    let y = if above { at.y - radius - 8.0 } else { at.y + radius + 8.0 };
    let x = at.x.clamp(inside.left() + 80.0, (inside.right() - 80.0).max(inside.left() + 80.0));
    label(p, pos2(x, y), if above { Align2::CENTER_BOTTOM } else { Align2::CENTER_TOP }, words(name, size, 700.0, color.lerp_to_gamma(Color32::WHITE, 0.25)), over());
}

/// What a button on the picture has to say: all is well, something wants
/// doing, something is under way, or nothing.
#[derive(Clone, Copy, PartialEq)]
enum State {
    Fine,
    Fix,
    Busy,
    Plain,
}

/// A button on the picture: an icon, with a word when something wants doing,
/// or a dot when all is well. They are laid out from `right`.
#[allow(clippy::too_many_arguments)]
fn top_button(ui: &mut Ui, right: &mut f32, top: f32, class: Class, art: Art, icon: Icon, state: State, word: &str, tip: &str) -> Response {
    let compact = class == Class::Compact;
    let high = class.pick(40.0, 40.0, 28.0);
    let color = match state {
        State::Fix => AMBER,
        State::Busy => CYAN,
        _ => TEXT,
    };
    let galley = (!compact && matches!(state, State::Fix | State::Busy)).then(|| ui.painter().layout_job(words(word, 15.0, 600.0, color)));
    let width = galley.as_ref().map_or(high, |g| g.size().x + 49.0);
    let rect = Rect::from_min_size(pos2(*right - width, top), vec2(width, high));
    *right = rect.left() - class.pick(8.0, 8.0, 5.0);
    let response = ui.interact(rect, Id::unique(("top", icon as u32)), Sense::click());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, word));
    let fill = if response.hovered() || response.has_focus() { PLAIN } else { over() };
    ui.painter().rect_filled(rect, class.pick(12.0, 12.0, 9.0), fill);
    let size = class.pick(20.0, 20.0, 16.0);
    let x = if galley.is_some() { rect.left() + 11.0 + size / 2.0 } else { rect.center().x };
    paint_icon(ui, art, icon, pos2(x, rect.center().y), size, color);
    if let Some(galley) = galley {
        ui.painter().galley(pos2(x + size / 2.0 + 7.0, rect.center().y - galley.size().y / 2.0), galley, color);
    }
    if state == State::Fine {
        let in_from = class.pick(9.0, 9.0, 6.0);
        ui.painter().circle_filled(rect.right_top() + vec2(-in_from, in_from), class.pick(3.5, 3.5, 3.0), GREEN);
    }
    response.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(tip)
}

/// The name at the top left, and what is set up at the top right.
fn top(ui: &mut Ui, places: &Places, view: &View, options: &mut Options, out: &mut Out) {
    let class = places.class;
    let compact = class == Class::Compact;
    let margin = class.pick(14.0, 14.0, 8.0);
    let top = places.window.top() + margin;
    let left = places.window.left() + margin;

    // The name.
    let p = ui.painter();
    let (mark, high) = (class.pick(30.0, 30.0, 28.0), class.pick(40.0, 40.0, 28.0));
    let name = p.layout_job(words("Kawarimi", 18.0, 700.0, TEXT));
    if !compact {
        p.rect_filled(Rect::from_min_size(pos2(left, top), vec2(mark + name.size().x + 28.0, high)), 12.0, over());
    }
    let at = Rect::from_min_size(pos2(left + if compact { 0.0 } else { 5.0 }, top + (high - mark) / 2.0), Vec2::splat(mark));
    egui::Image::from_texture((view.art.mark, at.size())).alt_text("Kawarimi").paint_at(ui, at);
    if !compact {
        ui.painter().galley(pos2(at.right() + 9.0, top + (high - name.size().y) / 2.0), name, TEXT);
    }

    // What is set up, from the right. Beside the sheet while it is open.
    let mut right = places.window.right() - margin - places.open * (places.sheet.width() + 2.0);
    let gone = matches!(view.stage, Stage::Gone(_));
    if places.open == 0.0 {
        if compact {
            if top_button(ui, &mut right, top, class, view.art, Icon::Full, State::Plain, "Full window", "Full window").clicked() {
                options.compact = false;
            }
        } else if top_button(ui, &mut right, top, class, view.art, Icon::Compact, State::Plain, "Compact window", "Compact window").clicked() {
            options.compact = true;
            options.settings = false;
            options.calls_open = false;
        }
        if !compact && top_button(ui, &mut right, top, class, view.art, Icon::Gear, State::Plain, "Settings", "Settings").clicked() {
            options.settings = true;
            options.calls_open = false;
        }
    }
    // Room for the banner while compact.
    if compact && gone {
        return;
    }
    let calls = view.virtual_camera.starts_with("Virtual camera: on");
    let (state, word) = if calls { (State::Fine, "In calls") } else { (State::Fix, "Not in calls") };
    if top_button(ui, &mut right, top, class, view.art, Icon::Calls, state, word, "How to use Kawarimi in calls").clicked() {
        options.calls_open = !options.calls_open;
        options.compact = false;
    }
    let (icon, state, word) = match view.photo {
        PhotoStatus::Waiting(_) | PhotoStatus::Clear => (Icon::Busy, State::Busy, "Taking photo\u{2026}"),
        PhotoStatus::Taken { changed: true } => (Icon::Picture, State::Fix, "Retake room photo"),
        PhotoStatus::Taken { .. } | PhotoStatus::GaveUp { kept: true } => (Icon::Picture, State::Fine, "Room photo"),
        _ => (Icon::Picture, State::Fix, "No room photo"),
    };
    if top_button(ui, &mut right, top, class, view.art, icon, state, word, "Take a photo of your empty room (B)").clicked() {
        out.asks.push(Ask::Photo(PhotoAsk::Take));
    }
    let (state, word) = if view.picture.is_some() { (State::Fine, "Camera") } else { (State::Fix, "No camera") };
    top_button(ui, &mut right, top, class, view.art, Icon::Camera, state, word, &view.status);
}

/// What the user should know or do next.
fn hint(view: &View) -> String {
    match view.photo {
        PhotoStatus::Waiting(_) | PhotoStatus::Clear => "Stay out of the picture until the photo is taken.".into(),
        PhotoStatus::Taken { changed: true } => "Your view has changed since the room photo. Press B to retake it.".into(),
        PhotoStatus::GaveUp { kept: false } => "No photo taken, as you stayed in view. Press B to try again.".into(),
        PhotoStatus::GaveUp { kept: true } => "No new photo, as you stayed in view. The earlier one is still used.".into(),
        PhotoStatus::Taken { .. } => READY_HINT.into(),
        PhotoStatus::None => match view.seen {
            Some(seen) if seen < 0.9 => format!("Without a room photo, only {:.0}% of what is behind you is known{}.", seen * 100.0, if view.guessing { ", and the rest is guessed" } else { "" }),
            _ => "A photo of your empty room makes vanishing look clean.".into(),
        },
    }
}

/// The banner while no one can see them, the big button over the picture, and
/// what to do next.
fn under(ui: &mut Ui, places: &Places, view: &View, options: &mut Options, out: &mut Out) {
    let class = places.class;
    let compact = class == Class::Compact;
    let gone = matches!(view.stage, Stage::Gone(_));
    let kind = shown_effect(view, options);

    if gone && view.picture.is_some() {
        let p = ui.painter();
        let centre = places.picture.center().x;
        let title = p.layout_job(words("Others can\u{2019}t see you", class.pick(24.0, 19.0, 14.0), 800.0, Color32::WHITE));
        let signed = sign_for(kind).is_some() && options.signs.on && !compact;
        let sub = signed.then(|| p.layout_job(words("Make the sign again to come back.", class.pick(14.0, 13.0, 12.0), 600.0, Color32::WHITE)));
        let width = title.size().x.max(sub.as_ref().map_or(0.0, |s| s.size().x)) + class.pick(52.0, 40.0, 24.0);
        let pad = class.pick(14.0, 12.0, 9.0);
        let height = title.size().y + sub.as_ref().map_or(0.0, |s| s.size().y + 3.0) + 2.0 * pad;
        let rect = Rect::from_min_size(pos2(centre - width / 2.0, places.window.top()), vec2(width, height));
        let round = class.pick(18, 18, 12);
        p.rect_filled(rect, CornerRadius { nw: 0, ne: 0, sw: round, se: round }, RED_DARK);
        let y = rect.top() + pad + title.size().y;
        p.galley(pos2(centre - title.size().x / 2.0, rect.top() + pad), title, Color32::WHITE);
        if let Some(sub) = sub {
            p.galley(pos2(centre - sub.size().x / 2.0, y + 3.0), sub, Color32::WHITE);
        }
    }

    // The button: what it does, and with what.
    let busy = matches!(view.stage, Stage::Busy(_));
    let under_way = matches!(view.photo, PhotoStatus::Waiting(_) | PhotoStatus::Clear);
    let free = !busy && !under_way && view.picture.is_some() && view.lesson == teach::Status::Idle;
    let title = if busy { "\u{2026}" } else if gone { "Come back" } else { "Vanish" };
    let with = format!("{} {}", if gone || view.returning { "from" } else { "with" }, kind.name());
    let text = match (gone, free) {
        (_, false) => MUTED,
        (true, _) => GRAPHITE,
        _ => Color32::WHITE,
    };
    let p = ui.painter();
    let title_g = p.layout_job(words(title, class.pick(21.0, 18.0, 15.0), 800.0, text));
    let sub = (!compact).then(|| p.layout_job(words(&with, class.pick(14.0, 13.0, 12.0), 600.0, text)));
    let space = p.layout_job(words("Space", class.pick(12.0, 12.0, 11.0), 700.0, text));
    let (pad_left, pad_right, gap) = (class.pick(22.0, 17.0, 12.0), class.pick(12.0, 9.0, 5.0), class.pick(18.0, 13.0, 9.0));
    let cap = space.size() + class.pick(vec2(20.0, 14.0), vec2(16.0, 12.0), vec2(12.0, 8.0));
    let text_w = title_g.size().x.max(sub.as_ref().map_or(0.0, |s| s.size().x));
    let size = vec2(pad_left + text_w + gap + cap.x + pad_right, class.pick(58.0, 48.0, 32.0));
    // Just above the dock, or inside the picture while the sheet is open.
    let bottom = (places.dock.top() - class.pick(16.0, 10.0, 7.0)).min(places.picture.bottom() - 14.0);
    // Clear of their own picture in the smallest window.
    let x = if compact && gone { places.picture.left() + 9.0 + size.x / 2.0 } else { places.picture.center().x };
    let rect = Rect::from_min_size(pos2(x - size.x / 2.0, bottom - size.y), size);
    let response = ui.interact(rect, Id::unique("vanish"), if free { Sense::click() } else { Sense::hover() });
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, free, format!("{title} {with}")));
    let lit = free && (response.hovered() || response.has_focus());
    let fill = match (free, gone) {
        (false, _) => PLAIN,
        (true, true) => if lit { rgb(255, 227, 231) } else { Color32::WHITE },
        (true, false) => if lit { RED_HOVER } else { RED },
    };
    let corner = class.pick(18.0, 15.0, 11.0);
    let p = ui.painter();
    p.add(Shadow { offset: [0, 6], blur: 18, spread: 0, color: Color32::from_black_alpha(100) }.as_shape(rect, corner));
    p.rect_filled(rect, corner, fill);
    let left = rect.left() + pad_left;
    let high = title_g.size().y + sub.as_ref().map_or(0.0, |s| s.size().y);
    let mut y = rect.center().y - high / 2.0;
    let title_h = title_g.size().y;
    p.galley(pos2(left, y), title_g, text);
    y += title_h;
    if let Some(sub) = sub {
        p.galley(pos2(left, y), sub, text);
    }
    let cap = Rect::from_min_size(pos2(rect.right() - pad_right - cap.x, rect.center().y - cap.y / 2.0), cap);
    p.rect_filled(cap, 8.0, if gone { GRAPHITE.gamma_multiply(0.09) } else { Color32::from_black_alpha(50) });
    p.galley(cap.center() - space.size() / 2.0, space, text);
    if response.on_hover_cursor(if free { egui::CursorIcon::PointingHand } else { egui::CursorIcon::Default }).clicked() {
        out.asks.push(Ask::Effect(kind));
    }

    // What to do next, above the button.
    if view.picture.is_none() || places.open > 0.0 {
        return;
    }
    let above = pos2(places.picture.center().x, rect.top() - class.pick(10.0, 8.0, 5.0));
    if let Some(text) = view.powers.next {
        label(ui.painter(), above, Align2::CENTER_BOTTOM, words(text, class.pick(18.0, 18.0, 14.0), 700.0, CYAN), over());
        return;
    }
    if gone || busy || view.lesson != teach::Status::Idle {
        return;
    }
    let text = hint(view);
    // The word that all is well goes after a few seconds.
    let now = ui.input(|i| i.time);
    let id = Id::unique("hint since");
    let since = match ui.data(|d| d.get_temp::<(String, f64)>(id)) {
        Some((last, since)) if last == text => since,
        _ => {
            ui.data_mut(|d| d.insert_temp(id, (text.clone(), now)));
            now
        }
    };
    let shown = if text == READY_HINT { (1.0 - ((now - since - 4.0) / if view.still { 0.001 } else { 0.3 }) as f32).clamp(0.0, 1.0) } else { 1.0 };
    if shown <= 0.0 {
        return;
    }
    let size = class.pick(15.0, 14.0, 12.0);
    let p = ui.painter();
    let room = (places.picture.width() - 60.0).min(class.pick(640.0, 520.0, 330.0));
    let galley = wrapped(p, words(&text, size, 500.0, TEXT.gamma_multiply(shown)), room, true);
    let back = Rect::from_center_size(pos2(above.x, above.y - galley.size().y / 2.0 - 6.0), galley.size() + vec2(26.0, 12.0));
    p.rect_filled(back, 10.0, over().gamma_multiply(shown));
    p.galley(pos2(above.x, back.top() + 6.0), galley, TEXT);
}

/// One move in the dock.
struct Tile<'a> {
    name: &'a str,
    how: &'a str,
    key: &'a str,
    icon: Icon,
    /// Its colour, and the brighter one for outlines.
    color: Color32,
    bright: Color32,
    /// Going now.
    running: bool,
    /// What the big button does.
    chosen: bool,
    free: bool,
    off: bool,
    /// How far its sign has been held.
    held: Option<f32>,
    /// Which picture in [`Art::moves`] is of it.
    picture: usize,
    /// Its hand sign, if it can be started by one now.
    sign: Option<Sign>,
}

#[derive(Clone, Copy)]
enum Sign {
    Effect(Kind),
    Power(Power),
}

impl Sign {
    fn steps(self) -> Vec<guide::Step> {
        match self {
            Sign::Effect(kind) => guide::effect(kind),
            Sign::Power(power) => guide::power(power),
        }
    }
}

/// How the dock's tiles are drawn at this size.
struct TileLook {
    chip: Vec2,
    corner: f32,
    icon: f32,
    /// The size of names, or 0 for none.
    name: f32,
    /// Names go beside the chip, not below it.
    beside: bool,
    /// Where notes on the moves end: above them all, to hide none.
    notes: f32,
}

impl TileLook {
    fn of(places: &Places) -> Self {
        let (chip, corner, icon, name) = match (places.class, places.open > 0.0) {
            (Class::Large, _) if places.beside => (vec2(45.0, 40.0), 12.0, 25.0, 13.5),
            (Class::Large, _) => (vec2(44.0, 34.0), 11.0, 23.0, 12.5),
            (Class::Small, false) => (vec2(40.0, 33.0), 11.0, 22.0, 11.5),
            (Class::Small, true) => (vec2(32.0, 31.0), 9.0, 19.0, 0.0),
            (Class::Compact, _) => (vec2(26.0, 28.0), 8.0, 18.0, 0.0),
        };
        Self { chip, corner, icon, name, beside: places.beside, notes: places.dock.top() - 8.0 }
    }

    /// The least width a name takes in at most two lines, each `wide`.
    fn least(&self, name: &str, wide: impl Fn(&[&str]) -> f32) -> f32 {
        if self.name == 0.0 {
            return 0.0;
        }
        let words: Vec<&str> = name.split(' ').collect();
        let text = (1..words.len()).map(|at| wide(&words[..at]).max(wide(&words[at..]))).reduce(f32::min).unwrap_or_else(|| wide(&words));
        if self.beside { self.chip.x + BESIDE + text + 5.0 } else { text }
    }

    /// How high a tile is, and the gap below it.
    fn row(&self) -> (f32, f32) {
        let names = if self.name == 0.0 || self.beside { 0.0 } else { 3.0 + 2.0 * self.name * 1.08 };
        (self.chip.y + names, if self.beside { 9.0 } else { 5.0 })
    }
}

/// The gap between a chip and the name beside it.
const BESIDE: f32 = 6.0;

/// The dock's rows, and how many of the moves and of the powers are in each.
const ROWS: usize = 2;
const COLUMNS: [usize; 2] = [Kind::ALL.len().div_ceil(ROWS), Power::ALL.len().div_ceil(ROWS)];

impl Tile<'_> {
    fn name(&self) -> String {
        if self.off { format!("{} off", self.name) } else { self.name.to_owned() }
    }

    fn show(&self, ui: &mut Ui, rect: Rect, look: &TileLook, pal: Palette, gone: bool, art: Art) -> Response {
        let response = ui.interact(rect, Id::unique(("tile", self.key)), if self.free { Sense::click() } else { Sense::hover() });
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, self.free, format!("{}. {}. Key {}", self.name, self.how, self.key)));
        let over_it = self.free && (response.hovered() || response.has_focus());
        let fade = if self.free || self.running { 1.0 } else { 0.36 };
        let left = if look.beside { rect.left() } else { rect.center().x - look.chip.x / 2.0 };
        let chip = Rect::from_min_size(pos2(left, rect.top()), look.chip);
        let fill = match (self.running, gone) {
            (true, true) => Color32::WHITE,
            (true, false) => self.color,
            _ if over_it => pal.line,
            _ => pal.tile,
        };
        let p = ui.painter();
        p.rect_filled(chip, look.corner, fill.gamma_multiply(fade));
        if let Some(held) = self.held {
            // The colour rises up the tile.
            let level = chip.bottom() - chip.height() * held.clamp(0.0, 1.0);
            let part = Rect::from_min_max(pos2(chip.left(), level), chip.max);
            p.with_clip_rect(part).rect_filled(chip, look.corner, self.color);
        }
        let ink = match (self.running, gone, self.chosen) {
            (true, true, _) => RED_DARK,
            (true, false, _) => Color32::WHITE,
            (false, _, true) => self.bright,
            _ => TEXT,
        };
        if self.chosen && !self.running {
            p.rect_stroke(chip, look.corner, Stroke::new(2.5, self.bright), StrokeKind::Inside);
        }
        let nudge = if look.beside { vec2(-4.0, 1.5) } else { Vec2::ZERO };
        paint_icon(ui, art, self.icon, chip.center() + nudge, look.icon, ink.gamma_multiply(fade));
        if look.name > 0.0 {
            let p = ui.painter();
            let mut job = job(&self.name(), look.name, 600.0, narrow_face(), TEXT.gamma_multiply(fade));
            job.sections[0].format.line_height = Some(look.name * 1.08);
            if look.beside {
                // The key sits in the corner of the chip.
                let ink = if self.running { ink } else { pal.soft };
                write(p, chip.right_top() + vec2(-5.0, 8.5), Align2::RIGHT_CENTER, words(self.key, 10.5, 700.0, ink.gamma_multiply(fade)));
                let name = wrapped(p, job, rect.right() - chip.right() - BESIDE, false);
                p.galley(pos2(chip.right() + BESIDE, chip.center().y - name.size().y / 2.0), name, TEXT);
            } else {
                let key = p.layout_job(words(self.key, look.name - 2.0, 700.0, pal.soft.gamma_multiply(fade)));
                p.galley(pos2(chip.right() + 3.0, chip.top()), key, pal.soft);
                let name = wrapped(p, job, rect.width(), true);
                p.galley(pos2(rect.center().x, chip.bottom() + 3.0), name, TEXT);
            }
        }
        if response.hovered() || response.has_focus() {
            self.tip(ui, pos2(chip.center().x, look.notes), art);
        }
        response.on_hover_cursor(if self.free { egui::CursorIcon::PointingHand } else { egui::CursorIcon::Default })
    }

    /// A light note, its foot in the middle there: what the move looks like, its name and
    /// key, how to do it, and its hand sign. Only the words where there is no
    /// room, or while it is going, so as not to cover it.
    fn tip(&self, ui: &Ui, foot: Pos2, art: Art) {
        let window = ui.ctx().content_rect();
        let full = Class::of(window.size()) != Class::Compact && !self.running;
        let soft = rgb(92, 96, 108);
        let p = ui.ctx().layer_painter(LayerId::new(Order::Tooltip, Id::unique("move tip")));
        let name = p.layout_job(words(self.name, if full { 17.0 } else { 15.0 }, 700.0, GRAPHITE));
        let key = p.layout_job(words(self.key, 13.0, 700.0, soft));
        let how = p.layout_job(words(self.how, 14.0, 500.0, GRAPHITE));
        let steps = self.sign.filter(|_| full).map(Sign::steps).unwrap_or_default();

        const EDGE: f32 = 6.0;
        const PAD: f32 = 12.0;
        let cap = vec2(key.size().x + 12.0, 18.0);
        let mut size = vec2((name.size().x + 8.0 + cap.x).max(how.size().x) + 2.0 * PAD, name.size().y + how.size().y + 16.0);
        let mut picture = Vec2::ZERO;
        if full {
            size.x = size.x.max(252.0);
            picture = vec2(size.x - 2.0 * EDGE, (size.x - 2.0 * EDGE) / MOVE_SHAPE);
            size.y += EDGE + picture.y;
        }
        const SIGN: f32 = 78.0;
        if !steps.is_empty() {
            size.y += SIGN + EDGE;
        }
        let x = (foot.x - size.x / 2.0).clamp(window.left() + 6.0, (window.right() - size.x - 6.0).max(window.left() + 6.0));
        let rect = Rect::from_min_size(pos2(x, foot.y - size.y), size);
        let round = if full { 13.0 } else { 10.0 };
        p.add(Shadow { offset: [0, 4], blur: 14, spread: 0, color: Color32::from_black_alpha(85) }.as_shape(rect, round));
        p.rect_filled(rect, round, TEXT);
        let mut y = rect.top();
        if full {
            let [across, down] = MOVE_GRID;
            let cell = vec2(1.0 / across as f32, 1.0 / down as f32);
            let uv = Rect::from_min_size(pos2((self.picture % across) as f32 * cell.x, (self.picture / across) as f32 * cell.y), cell);
            // A hair in from its edges, where the next picture would show.
            let at = Rect::from_min_size(rect.min + Vec2::splat(EDGE), picture);
            p.add(egui::epaint::RectShape::filled(at, 8.0, Color32::WHITE).with_texture(art.moves, uv.shrink(0.001)));
            y = at.bottom();
        }
        let (name_h, how_h) = (name.size().y, how.size().y);
        let line = pos2(rect.left() + PAD, y + 7.0);
        let at = Rect::from_min_size(pos2(rect.right() - PAD - cap.x, line.y + (name_h - cap.y) / 2.0), cap);
        p.rect_filled(at, 5.0, PAPER);
        p.galley(at.center() - key.size() / 2.0, key, soft);
        p.galley(line, name, GRAPHITE);
        p.galley(line + vec2(0.0, name_h), how, GRAPHITE);
        if !steps.is_empty() {
            let at = Rect::from_min_size(pos2(rect.left() + EDGE, line.y + name_h + how_h + 9.0), vec2(size.x - 2.0 * EDGE, SIGN));
            p.rect_filled(at, 8.0, PAPER);
            guide::draw(&p, &steps, at.shrink2(vec2(10.0, 8.0)), guide::Ink { hand: GRAPHITE, paper: PAPER, mark: self.color });
        }
    }
}

/// Behind the drawings and keys on a light note.
const PAPER: Color32 = rgb(226, 229, 235);

/// The tiles of one kind, each with what a click on it asks for.
type Tiles<'a> = Vec<(Tile<'a>, Ask)>;

/// The tiles for the vanish moves and the hand powers.
fn tiles<'a>(view: &'a View, options: &Options) -> (Tiles<'a>, Tiles<'a>) {
    let camera = view.picture.is_some();
    let (current, gone) = match view.stage {
        Stage::Shown => (None, false),
        Stage::Busy(kind) => (Some(kind), false),
        Stage::Gone(kind) => (Some(kind), true),
    };
    let busy = matches!(view.stage, Stage::Busy(_));
    let moves = Kind::ALL
        .into_iter()
        .zip(KEYS)
        .zip(0..)
        .map(|((kind, key), i)| {
            let running = current == Some(kind);
            let how = match sign_for(kind).filter(|_| options.signs.on) {
                _ if running && gone => "Click to come back",
                Some(how) => how,
                None => effect_line(kind),
            };
            let tile = Tile {
                name: kind.name(),
                how,
                key: key.name(),
                icon: icon_of(kind),
                color: RED,
                bright: RED_BRIGHT,
                running,
                chosen: current.is_none() && options.chosen == kind,
                free: camera && (!busy || running),
                off: false,
                held: view.sign.filter(|s| s.0 == kind).map(|s| s.1),
                picture: i,
                sign: (options.signs.on && sign_for(kind).is_some()).then_some(Sign::Effect(kind)),
            };
            (tile, Ask::Effect(kind))
        })
        .collect();
    let powers = Power::ALL
        .into_iter()
        .zip(POWER_KEYS)
        .zip(0..)
        .map(|((power, key), i)| {
            let off = !options.powers.on[i];
            let tile = Tile {
                name: power.name(),
                how: if off { "Gesture off" } else { power.how() },
                key: key.name(),
                icon: power_icon(power),
                color: BLUE,
                bright: CYAN,
                running: view.powers.going[i],
                chosen: false,
                free: camera && !off && current.is_none(),
                off,
                held: view.powers.arming.filter(|a| a.0 == power).map(|a| a.1),
                picture: Kind::ALL.len() + i,
                sign: (!off).then_some(Sign::Power(power)),
            };
            (tile, Ask::Power(power))
        })
        .collect();
    (moves, powers)
}

/// Splits `room` into columns as equal as can be, none narrower than its
/// `least`.
fn shared(room: f32, least: &[f32]) -> Vec<f32> {
    let mut even = room / least.len() as f32;
    loop {
        let wide: f32 = least.iter().filter(|&&w| w > even).sum();
        let others = least.iter().filter(|&&w| w <= even).count();
        let next = ((room - wide) / others.max(1) as f32).max(0.0);
        if others == 0 || next >= even - 0.01 {
            return least.iter().map(|&w| w.max(even)).collect();
        }
        even = next;
    }
}

/// The dock: every move in two rows, or the lesson while there is one.
fn dock(ui: &mut Ui, places: &Places, pal: Palette, view: &View, options: &mut Options, out: &mut Out) {
    let class = places.class;
    let rect = places.dock;
    let round = class.pick(18, 16, 0);
    ui.painter().rect_filled(rect, CornerRadius { nw: round, ne: round, sw: 0, se: 0 }, pal.dock);
    if view.lesson != teach::Status::Idle {
        lesson(ui, places, pal, view, out);
        return;
    }
    let settings = places.open > 0.0;
    let bare = class == Class::Compact || (class == Class::Small && settings);
    let pad = class.pick(vec2(16.0, 12.0), vec2(10.0, 9.0), vec2(9.0, 9.0));
    let inner = Rect::from_min_max(rect.min + pad, pos2(rect.right() - pad.x, rect.bottom()));
    let look = TileLook::of(places);
    let (moves, powers) = tiles(view, options);
    let between = class.pick(25.0, 13.0, 9.0);
    // All equal where there is room. A name takes at most two lines, so a
    // column is at least as wide as that needs, and the others share the rest.
    let wide = |words: &[&str]| ui.painter().layout_job(job(&words.join(" "), look.name, 600.0, narrow_face(), TEXT)).size().x + 2.0;
    let mut least = vec![0.0f32; COLUMNS[0] + COLUMNS[1]];
    for (tiles, from, columns) in [(&moves, 0, COLUMNS[0]), (&powers, COLUMNS[0], COLUMNS[1])] {
        for (i, (tile, _)) in tiles.iter().enumerate() {
            let column = &mut least[from + i % columns];
            *column = column.max(look.least(&tile.name(), wide));
        }
    }
    let widths = shared(inner.width() - between, &least);
    let first: f32 = widths[..COLUMNS[0]].iter().sum();

    // The headings.
    let head = if bare { 0.0 } else { class.pick(26.0, 22.0, 0.0) };
    let second = inner.left() + first + between;
    if !bare {
        let (size, small) = (class.pick(15.0, 14.0, 13.0), class.pick(14.0, 13.0, 12.0));
        let y = inner.top() + head / 2.0 - 3.0;
        let p = ui.painter();
        let vanish = write(p, pos2(inner.left() + 4.0, y), Align2::LEFT_CENTER, words("Vanish", size, 700.0, TEXT));
        let hand = write(p, pos2(second + 4.0, y), Align2::LEFT_CENTER, words("Hand powers", size, 700.0, TEXT));
        if !settings {
            let clip = p.with_clip_rect(Rect::from_min_max(inner.min, pos2(second - between, inner.bottom())));
            write(&clip, pos2(vanish.right() + 9.0, y), Align2::LEFT_CENTER, words("Click one, or press its key", small, 500.0, pal.soft));
            let at = pos2(hand.right() + 9.0, y);
            if options.powers.on.iter().all(|&on| on) {
                let line = if class == Class::Large { "Point at one to see its hand sign" } else { "Point to see the sign" };
                write(&p.with_clip_rect(inner), at, Align2::LEFT_CENTER, words(line, small, 500.0, pal.soft));
            } else {
                // A way to the settings, where they are turned back on.
                let full = "Some gestures are off. Turn them on in Settings.";
                let line = if class == Class::Large { full } else { "Some gestures are off" };
                let color = if matches!(view.stage, Stage::Gone(_)) { TEXT } else { AMBER };
                let mut job = words(line, small, 600.0, color);
                job.sections[0].format.underline = Stroke::new(1.0, color);
                let link = write(p, at, Align2::LEFT_CENTER, job);
                let response = ui.interact(link, Id::unique("gestures off"), Sense::click());
                response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, full));
                if response.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(full).clicked() {
                    options.settings = true;
                }
            }
        }
    }

    // The tiles, in key order along each row.
    let (high, gap) = look.row();
    let all = ROWS as f32 * (high + gap) - gap;
    let top = if bare { inner.top() + (rect.height() - 2.0 * pad.y - all).max(0.0) / 2.0 } else { inner.top() + head };
    let gone = matches!(view.stage, Stage::Gone(_));
    let lefts: Vec<f32> = widths.iter().scan(inner.left(), |x, w| Some(std::mem::replace(x, *x + w))).collect();
    for (tiles, from, columns, shift) in [(moves, 0, COLUMNS[0], 0.0), (powers, COLUMNS[0], COLUMNS[1], between)] {
        for (i, (tile, ask)) in tiles.into_iter().enumerate() {
            let column = from + i % columns;
            let at = pos2(lefts[column] + shift, top + (i / columns) as f32 * (high + gap));
            let cell = Rect::from_min_size(at, vec2(widths[column], high));
            if tile.show(ui, cell, &look, pal, gone, view.art).clicked() {
                out.asks.push(ask);
            }
        }
    }
    // The line between the two kinds.
    let x = second - between / 2.0;
    ui.painter().vline(x, inner.top()..=rect.bottom() - 12.0, Stroke::new(1.0, pal.line));
}

/// A rounded button with a word on it.
fn button(ui: &mut Ui, text: &str, primary: bool) -> Response {
    let galley = ui.painter().layout_job(words(text, 15.0, 700.0, TEXT));
    let (rect, response) = ui.allocate_exact_size(vec2(galley.size().x + 30.0, 34.0), Sense::click());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, text));
    let lit = response.hovered() || response.has_focus();
    let fill = match (primary, lit) {
        (true, false) => RED,
        (true, true) => RED_HOVER,
        (false, false) => PLAIN,
        (false, true) => PLAIN_HOVER,
    };
    ui.painter().rect_filled(rect, 11.0, fill);
    ui.painter().galley(rect.center() - galley.size() / 2.0, galley, TEXT);
    response.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// A line of wrapping text in a card or the sheet.
fn say(ui: &mut Ui, text: &str, size: f32, weight: f32, color: Color32) {
    ui.add(egui::Label::new(words(text, size, weight, color)).wrap());
}

fn pose_icon(step: usize) -> Icon {
    [Icon::Hand, Icon::Fist, Icon::HandUp, Icon::HandDown, Icon::Pointing][step.min(4)]
}

/// What each pose is called in the scores.
const SCORE_NAMES: [&str; 5] = ["Open palm", "Fist", "Palm up", "Palm down", "Anything else"];

/// How often each pose was told right, in words.
fn told(scores: [Option<f32>; 5]) -> String {
    let parts: Vec<String> = SCORE_NAMES.iter().zip(scores).filter_map(|(name, score)| Some(format!("{name} {:.0}%", score? * 100.0))).collect();
    format!("{}.", parts.join(", "))
}

/// Teaching the hands, in the dock's place.
fn lesson(ui: &mut Ui, places: &Places, pal: Palette, view: &View, out: &mut Out) {
    let class = places.class;
    let compact = class == Class::Compact;
    let rect = places.dock;
    let inner = rect.shrink2(class.pick(vec2(22.0, 10.0), vec2(12.0, 8.0), vec2(8.0, 4.0)));
    let title_size = class.pick(22.0, 18.0, 13.0);

    // The buttons, on the right.
    let buttons: &[(&str, teach::Ask, bool)] = match view.lesson {
        teach::Status::Step { .. } => &[("Cancel", teach::Ask::Close, false)],
        teach::Status::Learned => &[("Close", teach::Ask::Close, true), ("Teach again", teach::Ask::Start, false)],
        _ => &[("Teach again", teach::Ask::Start, true), ("Close", teach::Ask::Close, false)],
    };
    let buttons = if compact { &buttons[..1] } else { buttons };
    let high = buttons.len() as f32 * 34.0 + (buttons.len() - 1) as f32 * 7.0;
    let column = Rect::from_min_size(pos2(inner.right() - 108.0, inner.center().y - high.min(inner.height()) / 2.0), vec2(108.0, high));
    ui.scope_builder(UiBuilder::new().max_rect(column).layout(Layout::top_down(Align::Max)), |ui| {
        ui.spacing_mut().item_spacing.y = 7.0;
        for &(text, ask, primary) in buttons {
            if button(ui, text, primary).clicked() {
                out.asks.push(Ask::Teach(ask));
            }
        }
    });
    let mut body = Rect::from_min_max(inner.min, pos2(column.left() - 16.0, inner.bottom()));

    if view.lesson == teach::Status::Learned {
        let scores = view.learned.unwrap_or_default();
        let p = ui.painter();
        write(p, body.left_top() + vec2(0.0, 4.0), Align2::LEFT_TOP, words("It knows your hands now", title_size, 800.0, TEXT));
        if compact {
            return;
        }
        let gap = class.pick(16.0, 10.0, 6.0);
        let width = (body.width() - 4.0 * gap) / 5.0;
        let y = body.top() + class.pick(38.0, 30.0, 24.0);
        for (i, (name, score)) in SCORE_NAMES.iter().zip(scores).enumerate() {
            let score = score.unwrap_or(0.0);
            let color = if score < 0.8 { AMBER } else { TEXT };
            let x = body.left() + i as f32 * (width + gap);
            let number = write(p, pos2(x, y), Align2::LEFT_TOP, words(&format!("{:.0}%", score * 100.0), class.pick(17.0, 16.0, 13.0), 700.0, color));
            let at = if class == Class::Large { pos2(number.right() + 6.0, number.center().y) } else { pos2(x, number.bottom() + 6.0) };
            write(p, at, Align2::LEFT_CENTER, words(name, class.pick(14.0, 12.0, 11.0), 500.0, color));
            let track = Rect::from_min_size(pos2(x, y + class.pick(24.0, 33.0, 28.0)), vec2(width, 7.0));
            p.rect_filled(track, 3.5, pal.line);
            let mut done = track;
            done.set_width(width * score.clamp(0.0, 1.0));
            p.rect_filled(done, 3.5, if score < 0.8 { AMBER } else { CYAN });
            // The mark below which a pose may be misread.
            p.vline(x + width * 0.8, track.y_range().expand(2.0), Stroke::new(2.0, Color32::WHITE));
        }
        if scores.iter().flatten().any(|&v| v < 0.8) {
            let tip = "Under 80% may be misread: teach again, holding each pose clearly.";
            let galley = wrapped(p, words(tip, class.pick(14.0, 12.0, 11.0), 500.0, pal.soft), body.width(), false);
            p.galley(pos2(body.left(), y + class.pick(38.0, 45.0, 40.0)), galley, pal.soft);
        }
        return;
    }

    let step = match view.lesson {
        teach::Status::Step { step, .. } => Some(step),
        _ => None,
    };
    if !compact {
        let big = class.pick(84.0, 72.0, 36.0);
        let square = Rect::from_min_size(pos2(body.left(), body.center().y - big / 2.0), Vec2::splat(big));
        ui.painter().rect_filled(square, class.pick(24.0, 20.0, 10.0), BLUE);
        paint_icon(ui, view.art, step.map_or(Icon::Hand, pose_icon), square.center(), big * 0.62, Color32::WHITE);
        body.min.x = square.right() + class.pick(22.0, 14.0, 8.0);
    }
    let (title, how, status) = match view.lesson {
        teach::Status::Step { step, ready, done, hand } => {
            let (_, name, how) = teach::STEPS[step];
            let status = if ready > 0 {
                format!("Starting in {ready}\u{2026}")
            } else if hand {
                format!("Keep going\u{2026} {:.0}%", done * 100.0)
            } else {
                "Show one hand to the camera".into()
            };
            (format!("{} of {}: {name}", step + 1, teach::STEPS.len()), how, status)
        }
        _ => ("No hand seen for a while".into(), "Nothing was changed.", String::new()),
    };
    let p = ui.painter().with_clip_rect(body);
    if compact {
        write(&p, pos2(body.left(), body.top() + 2.0), Align2::LEFT_TOP, words(&title, title_size, 800.0, TEXT));
        write(&p, pos2(body.left(), body.bottom() - 2.0), Align2::LEFT_BOTTOM, words(if status.is_empty() { how } else { &status }, 12.0, 500.0, pal.soft));
        return;
    }
    let mut y = body.top() + class.pick(8.0, 4.0, 2.0);
    y = write(&p, pos2(body.left(), y), Align2::LEFT_TOP, words(&title, title_size, 800.0, TEXT)).bottom() + 2.0;
    y = write(&p, pos2(body.left(), y), Align2::LEFT_TOP, words(how, class.pick(15.0, 14.0, 12.0), 500.0, TEXT)).bottom() + class.pick(9.0, 7.0, 4.0);
    if let teach::Status::Step { step, done, .. } = view.lesson {
        // One part for each pose, the one under way filling.
        let gap = 6.0;
        let width = (body.width() - 4.0 * gap) / 5.0;
        for i in 0..teach::STEPS.len() {
            let track = Rect::from_min_size(pos2(body.left() + i as f32 * (width + gap), y), vec2(width, 8.0));
            p.rect_filled(track, 4.0, pal.line);
            let filled = match i.cmp(&step) {
                std::cmp::Ordering::Less => 1.0,
                std::cmp::Ordering::Equal => done.clamp(0.0, 1.0),
                std::cmp::Ordering::Greater => 0.0,
            };
            if filled > 0.0 {
                let mut part = track;
                part.set_width(width * filled);
                p.rect_filled(part, 4.0, CYAN);
            }
        }
        write(&p, pos2(body.left(), y + 14.0), Align2::LEFT_TOP, words(&status, class.pick(15.0, 13.0, 12.0), 500.0, pal.soft));
    }
}

/// A row with a switch at its end.
fn switch(ui: &mut Ui, on: &mut bool, text: &str) {
    let width = ui.available_width();
    let galley = wrapped(ui.painter(), words(text, 15.0, 500.0, TEXT), width - 48.0, false);
    let (rect, mut response) = ui.allocate_exact_size(vec2(width, galley.size().y.max(21.0) + 4.0), Sense::click());
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }
    response.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, true, *on, text));
    let p = ui.painter();
    p.galley(pos2(rect.left(), rect.center().y - galley.size().y / 2.0), galley, TEXT);
    knob(ui, rect, response, *on);
}

/// The switch at the end of a row, and the row's own response.
fn knob(ui: &Ui, rect: Rect, response: Response, on: bool) {
    let p = ui.painter();
    let track = Rect::from_min_size(pos2(rect.right() - 36.0, rect.center().y - 10.5), vec2(36.0, 21.0));
    let t = ui.ctx().animate_bool_with_time(response.id, on, 0.12);
    p.rect_filled(track, 10.5, OFF_SWITCH.lerp_to_gamma(RED, t));
    p.circle_filled(pos2(track.left() + 10.5 + 15.0 * t, track.center().y), 7.5, Color32::WHITE);
    if response.has_focus() {
        p.rect_stroke(track, 10.5, Stroke::new(2.0, CYAN), StrokeKind::Outside);
    }
    response.on_hover_cursor(egui::CursorIcon::PointingHand);
}

/// A power's switch: its icon as in the dock, its name, and its gesture.
fn power_switch(ui: &mut Ui, on: &mut bool, power: Power, art: Art) {
    const CHIP: f32 = 34.0;
    let width = ui.available_width();
    let name = ui.painter().layout_job(words(power.name(), 15.0, 600.0, TEXT));
    let how = wrapped(ui.painter(), words(power.how(), 13.0, 500.0, MUTED), width - CHIP - 10.0 - 44.0, false);
    let high = name.size().y + how.size().y;
    let (rect, mut response) = ui.allocate_exact_size(vec2(width, high.max(CHIP) + 4.0), Sense::click());
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }
    response.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, true, *on, format!("{}. {}", power.name(), power.how())));
    let chip = Rect::from_center_size(pos2(rect.left() + CHIP / 2.0, rect.center().y), Vec2::splat(CHIP));
    let p = ui.painter();
    p.rect_filled(chip, 10.0, if *on { BLUE } else { PLAIN });
    let at = pos2(chip.right() + 10.0, rect.center().y - high / 2.0);
    let below = at + vec2(0.0, name.size().y);
    p.galley(at, name, TEXT);
    p.galley(below, how, MUTED);
    paint_icon(ui, art, power_icon(power), chip.center(), 21.0, if *on { Color32::WHITE } else { MUTED });
    knob(ui, rect, response, *on);
}

/// A part of the sheet: a line, a name and what it is for.
fn section(ui: &mut Ui, title: &str, under: &str) {
    ui.add_space(3.0);
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 1.0), Sense::hover());
    ui.painter().rect_filled(rect, 0.0, SHEET_LINE);
    ui.add_space(2.0);
    ui.spacing_mut().item_spacing.y = 0.0;
    say(ui, title, 15.0, 700.0, TEXT);
    say(ui, under, 14.0, 500.0, MUTED);
    ui.spacing_mut().item_spacing.y = 6.0;
    ui.add_space(3.0);
}

/// The settings, at the right.
fn sheet(ui: &mut Ui, places: &Places, view: &View, options: &mut Options, out: &mut Out) {
    let class = places.class;
    ui.painter().rect_filled(places.sheet, 0.0, SHEET);
    let inner = places.sheet.shrink2(class.pick(vec2(20.0, 14.0), vec2(16.0, 12.0), vec2(16.0, 12.0)));
    ui.scope_builder(UiBuilder::new().max_rect(inner), |ui| {
        ui.set_clip_rect(places.sheet.intersect(places.window));
        ui.horizontal(|ui| {
            say(ui, "Settings", 22.0, 800.0, TEXT);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if button(ui, "Back to moves", false).clicked() {
                    options.settings = false;
                }
            });
        });
        ui.add_space(4.0);
        egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            ui.set_width(inner.width() - 6.0);
            section(ui, "Picture", "What you see here");
            switch(ui, &mut options.mirror, "Mirror my preview");
            say(ui, "Calls always get the picture the right way round.", 14.0, 500.0, MUTED);

            section(ui, "Room photo", "What shows when you vanish");
            let taken = matches!(view.photo, PhotoStatus::Taken { .. } | PhotoStatus::GaveUp { kept: true });
            let under_way = matches!(view.photo, PhotoStatus::Waiting(_) | PhotoStatus::Clear);
            ui.horizontal(|ui| {
                if button(ui, if taken { "Retake photo" } else { "Take photo" }, false).clicked() {
                    out.asks.push(Ask::Photo(PhotoAsk::Take));
                }
                if (taken || under_way) && button(ui, if taken { "Forget photo" } else { "Cancel" }, false).clicked() {
                    out.asks.push(Ask::Photo(PhotoAsk::Forget));
                }
            });

            section(ui, "Hand signs", "Signs that vanish you");
            switch(ui, &mut options.signs.on, "Use hand signs");
            ui.add_enabled_ui(options.signs.on, |ui| {
                ui.horizontal(|ui| {
                    say(ui, "Hold for", 15.0, 500.0, TEXT);
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| say(ui, &format!("{:.1} s", options.signs.hold), 15.0, 700.0, TEXT));
                });
                ui.spacing_mut().slider_width = ui.available_width() - 4.0;
                ui.add(egui::Slider::new(&mut options.signs.hold, 0.3..=2.0).step_by(0.1).show_value(false));
            });

            section(ui, "Sound", "Only you hear it, not the call");
            switch(ui, &mut options.signs.sound, "Instant Transmission sound");
            if let Some(file) = crate::sound::file().filter(|f| !f.is_file()) {
                say(ui, &format!("For a sound, save one as {}", file.display()), 14.0, 500.0, MUTED);
            }

            section(ui, "Hand powers", "Which gestures can start one");
            for (on, power) in options.powers.on.iter_mut().zip(Power::ALL) {
                power_switch(ui, on, power, view.art);
            }

            section(ui, "Tracking", "Check what the camera sees of your hands");
            switch(ui, &mut options.landmarks, "Show hands and face on the preview");
            match view.learned {
                Some(scores) => say(ui, &format!("Learned yours. {}", told(scores)), 14.0, 500.0, MUTED),
                None => say(ui, "If it misreads your hands, show it how yours look. About half a minute.", 14.0, 500.0, MUTED),
            }
            ui.horizontal(|ui| {
                if button(ui, if view.learned.is_some() { "Teach again" } else { "Teach my hands" }, false).clicked() {
                    out.asks.push(Ask::Teach(teach::Ask::Start));
                }
                if view.learned.is_some() && button(ui, "Forget", false).clicked() {
                    out.asks.push(Ask::Teach(teach::Ask::Forget));
                }
            });

            ui.add_space(6.0);
            egui::CollapsingHeader::new(words("For testing", 15.0, 700.0, TEXT)).show(ui, |ui| {
                switch(ui, &mut options.mask, "Show person mask");
                for text in [&view.status, &view.virtual_camera, &view.sign_seen, &view.summary] {
                    if !text.is_empty() {
                        ui.label(RichText::new(text).monospace().size(10.0).color(MUTED));
                    }
                }
            });
        });
    });
}

/// How other apps get the picture, or the steps to set that up.
fn calls_body(ui: &mut Ui, status: &str) {
    // The camera's name, from: Virtual camera: on, as "NAME"
    if let Some(name) = status.strip_prefix("Virtual camera: on, as ").map(|n| n.trim_matches('"')) {
        let apps = if cfg!(windows) { "Zoom, Meet or Discord" } else { "Zoom, Meet, Teams or FaceTime" };
        say(ui, &format!("Other apps can see you. In {apps}, pick the camera called \u{201c}{name}\u{201d}."), 15.0, 500.0, TEXT);
        return;
    }
    if cfg!(windows) {
        say(ui, "The Kawarimi Camera is missing or in use. Run the Kawarimi installer again, or close any other copy of Kawarimi.", 15.0, 500.0, TEXT);
        return;
    }
    let steps = if kawarimi_virtualcam::carries_camera() {
        ["Keep Kawarimi in the Applications folder.", "In System Settings, open General, then Login Items & Extensions.", "Scroll down to Kawarimi, press the round \u{201c}i\u{201d} button beside it, and turn on its extension."]
    } else {
        ["Install OBS Studio, from obsproject.com.", "Open it, press Start Virtual Camera once, then quit it.", "Allow the camera extension if macOS asks."]
    };
    for (i, step) in steps.into_iter().enumerate() {
        ui.horizontal_top(|ui| {
            let (number, _) = ui.allocate_exact_size(Vec2::splat(20.0), Sense::hover());
            ui.painter().rect_filled(number, 7.0, PLAIN);
            write(ui.painter(), number.center(), Align2::CENTER_CENTER, words(&(i + 1).to_string(), 12.0, 700.0, TEXT));
            say(ui, step, 15.0, 500.0, TEXT);
        });
    }
    say(ui, "Kawarimi connects on its own.", 15.0, 500.0, TEXT);
}

/// A card over the picture.
fn card(ui: &mut Ui, id: &str, at: Pos2, width: f32, content: impl FnOnce(&mut Ui)) {
    let area = Rect::from_min_size(at, vec2(width, 600.0));
    ui.scope_builder(UiBuilder::new().id_salt(id).max_rect(area), |ui| {
        Frame::new()
            .fill(GRAPHITE)
            .corner_radius(18)
            .shadow(Shadow { offset: [0, 10], blur: 30, spread: 0, color: Color32::from_black_alpha(135) })
            .inner_margin(Margin { left: 20, right: 20, top: 18, bottom: 20 })
            .show(ui, |ui| {
                ui.set_width(width - 40.0);
                content(ui);
            });
    });
}

/// Which of the two steps of the first run is done.
fn dots(ui: &mut Ui, done: usize) {
    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
        let (rect, _) = ui.allocate_exact_size(vec2(41.0, 5.0), Sense::hover());
        for i in 0..2 {
            let at = Rect::from_min_size(rect.min + vec2(i as f32 * 23.0, 0.0), vec2(18.0, 5.0));
            ui.painter().rect_filled(at, 2.5, if i < done { RED_BRIGHT } else { PLAIN });
        }
    });
}

/// The help on calls, and the two steps of the first run.
fn cards(ui: &mut Ui, places: &Places, view: &View, options: &mut Options, out: &mut Out) {
    let class = places.class;
    let calls = view.virtual_camera.starts_with("Virtual camera: on");
    let window = places.window;
    if options.calls_open && class != Class::Compact {
        let width = class.pick(340.0, 310.0, 300.0);
        let right = window.right() - 14.0 - places.open * places.sheet.width();
        card(ui, "calls", pos2(right - width, window.top() + 64.0), width, |ui| {
            say(ui, if calls { "Calls are connected" } else { "Set up once for calls" }, class.pick(22.0, 18.0, 15.0), 800.0, TEXT);
            calls_body(ui, &view.virtual_camera);
            ui.add_space(6.0);
            if button(ui, "Close", false).clicked() {
                options.calls_open = false;
            }
        });
        return;
    }

    let quiet = view.stage == Stage::Shown && view.lesson == teach::Status::Idle && places.open == 0.0 && view.picture.is_some();
    let under_way = matches!(view.photo, PhotoStatus::Waiting(_) | PhotoStatus::Clear);
    if !quiet || under_way {
        return;
    }
    let width = class.pick(330.0, 300.0, 270.0);
    let at = pos2(window.left() + class.pick(14.0, 14.0, 8.0), window.top() + class.pick(68.0, 64.0, 42.0));
    let title = class.pick(22.0, 18.0, 15.0);
    let photo_step = view.photo == PhotoStatus::None && !options.tip_done;
    if photo_step {
        card(ui, "photo tip", at, width, |ui| {
            say(ui, "First, a photo of your empty room", title, 800.0, TEXT);
            if class != Class::Compact {
                say(ui, "It is what people see when you vanish.", 15.0, 500.0, MUTED);
            }
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if button(ui, "Take photo", true).clicked() {
                    out.asks.push(Ask::Photo(PhotoAsk::Take));
                    options.tip_done = true;
                }
                if button(ui, "Not now", false).clicked() {
                    options.tip_done = true;
                }
                if !calls {
                    dots(ui, 1);
                }
            });
        });
    } else if !calls && !options.calls_tip_done && !view.virtual_camera.contains("starting") && class != Class::Compact {
        card(ui, "calls tip", at, width, |ui| {
            say(ui, "Set up once for calls", title, 800.0, TEXT);
            calls_body(ui, &view.virtual_camera);
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if button(ui, "Got it", true).clicked() {
                    options.calls_tip_done = true;
                }
                dots(ui, 2);
            });
        });
    }
}

/// A view with nothing going on, for the sheet and the tests.
fn plain(picture: Option<TextureId>, art: Art) -> View {
    View {
        picture,
        own: picture,
        art,
        status: "Camera: FaceTime HD Camera".into(),
        virtual_camera: format!("Virtual camera: on, as \"{}\"", kawarimi_virtualcam::CAMERA_NAME),
        summary: String::new(),
        stage: Stage::Shown,
        returning: false,
        photo: PhotoStatus::Taken { changed: false },
        seen: Some(0.62),
        guessing: true,
        sign: None,
        sign_seen: String::new(),
        powers: powers::Status::default(),
        lesson: teach::Status::Idle,
        learned: None,
        still: true,
    }
}

/// Draws the window in a few states into BMP files in `dir`, with nothing on
/// the screen and no camera; `picture` stands in for the camera's.
pub fn sheet_of_states(device: &eframe::wgpu::Device, queue: &eframe::wgpu::Queue, dir: &std::path::Path, picture: &eframe::wgpu::TextureView) -> std::io::Result<()> {
    use eframe::{egui_wgpu, wgpu};
    let format = wgpu::TextureFormat::Bgra8Unorm;
    const LARGE: (u32, u32) = (1280, 800);
    const SMALL: (u32, u32) = (760, 520);
    let states: [(&str, (u32, u32), Option<Key>); 32] = [
        ("start", LARGE, None),
        ("first", LARGE, None),
        ("first-calls", LARGE, None),
        ("ready", LARGE, None),
        ("sign", LARGE, None),
        ("gone", LARGE, None),
        ("photo", LARGE, None),
        ("charge", LARGE, None),
        ("calls", LARGE, None),
        ("settings", LARGE, None),
        ("teach", LARGE, None),
        ("learned", LARGE, None),
        ("lost", SMALL, None),
        ("small", SMALL, None),
        ("small-gone", SMALL, None),
        ("small-settings", SMALL, None),
        ("compact", (360, 254), None),
        ("compact-gone", (360, 254), None),
        // The note over a move, by its key.
        ("prompt", SMALL, None),
        ("tip-rasengan", LARGE, Some(Key::Q)),
        ("tip-chidori", LARGE, Some(Key::W)),
        ("tip-wave", LARGE, Some(Key::E)),
        ("tip-aura", LARGE, Some(Key::R)),
        ("tip-purple", LARGE, Some(Key::T)),
        ("tip-gun", LARGE, Some(Key::Y)),
        ("tip-shield", LARGE, Some(Key::U)),
        ("tip-hearts", LARGE, Some(Key::I)),
        ("tip-crows", LARGE, Some(Key::Num1)),
        ("tip-sweep", LARGE, Some(Key::Num3)),
        ("small-tip", SMALL, Some(Key::T)),
        ("compact-tip", (360, 254), Some(Key::Y)),
        ("wide", (1720, 960), Some(Key::A)),
    ];
    for (name, (w, h), at) in states {
        let ctx = egui::Context::default();
        style(&ctx);
        let (art, _handles) = art(&ctx);
        let mut renderer = egui_wgpu::Renderer::new(device, format, egui_wgpu::RendererOptions::default());
        let texture = renderer.register_native_texture(device, picture, wgpu::FilterMode::Linear);
        let mut view = plain(Some(texture), art);
        let mut options = Options { tip_done: true, calls_tip_done: true, ..Options::default() };
        match name {
            "start" => {
                view.picture = None;
                view.status = "Opening the camera\u{2026}".into();
                view.virtual_camera = "Virtual camera: starting\u{2026}".into();
                view.photo = PhotoStatus::None;
            }
            "first" | "first-calls" => {
                view.virtual_camera = "Virtual camera: off \u{2014} not installed".into();
                if name == "first" {
                    view.photo = PhotoStatus::None;
                    options.tip_done = false;
                }
                options.calls_tip_done = false;
            }
            "sign" => view.sign = Some((Kind::Sweep, 0.65, [0.56, 0.3])),
            "gone" | "small-gone" | "compact-gone" => view.stage = Stage::Gone(Kind::Sweep),
            "photo" => view.photo = PhotoStatus::Waiting(8),
            "charge" => {
                view.powers.going[2] = true;
                view.powers.charge = 0.7;
                view.powers.next = Some("Push toward the camera");
                options.powers.on[1] = false;
            }
            "prompt" => {
                view.powers.going[4] = true;
                view.powers.next = Some("Bring your hands together");
            }
            "calls" => options.calls_open = true,
            "settings" | "small-settings" => options.settings = true,
            "teach" => view.lesson = teach::Status::Step { step: 2, ready: 0, done: 0.4, hand: true },
            "learned" => {
                view.lesson = teach::Status::Learned;
                view.learned = Some([Some(1.0), Some(0.98), Some(0.93), Some(0.74), Some(0.9)]);
            }
            "lost" => view.lesson = teach::Status::GaveUp,
            _ => {}
        }
        let scale = 2.0;
        let mut meshes = Vec::new();
        // A few times, as panels settle on their sizes in the first.
        for _ in 0..4 {
            let over = at.and_then(|key| ctx.read_response(Id::unique(("tile", key.name())))).map(|tile| egui::Event::PointerMoved(tile.rect.center()));
            let input = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(w as f32, h as f32))), events: over.into_iter().collect(), ..Default::default() };
            ctx.set_pixels_per_point(scale);
            let full = ctx.run_ui(input, |ui| { window(ui, &view, &mut options); });
            for (id, deltas) in &full.textures_delta.set {
                for delta in deltas {
                    renderer.update_texture(device, queue, *id, delta);
                }
            }
            meshes = ctx.tessellate(full.shapes, full.pixels_per_point);
        }
        let screen = egui_wgpu::ScreenDescriptor { size_in_pixels: [w * 2, h * 2], pixels_per_point: scale };
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("window"),
            size: wgpu::Extent3d { width: w * 2, height: h * 2, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let stride = (w * 8).next_multiple_of(256);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor { label: Some("window"), size: u64::from(stride * h * 2), usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        let mut encoder = device.create_command_encoder(&Default::default());
        let more = renderer.update_buffers(device, queue, &mut encoder, &meshes, &screen);
        {
            let view = target.create_view(&Default::default());
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("window"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                    ..Default::default()
                })
                .forget_lifetime();
            renderer.render(&mut pass, &meshes, &screen);
        }
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(stride), rows_per_image: Some(h * 2) } },
            target.size(),
        );
        queue.submit(more.into_iter().chain([encoder.finish()]));
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| ());
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let bytes = buffer.slice(..).get_mapped_range().map_err(|e| std::io::Error::other(e.to_string()))?.to_vec();
        std::fs::write(dir.join(format!("ui-{name}.bmp")), crate::pipeline::bmp(&bytes, stride as usize, w * 2, h * 2))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn press(key: Key, modifiers: egui::Modifiers, small: bool, stage: Stage) -> Vec<Ask> {
        let ctx = egui::Context::default();
        style(&ctx);
        let view = View { stage, ..plain(None, Art::default()) };
        let size = if small { SMALLEST } else { vec2(1280.0, 800.0) };
        let events = vec![egui::Event::ModifiersChanged(modifiers), egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers }];
        let input = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)), events, ..Default::default() };
        let mut asks = Vec::new();
        let mut full = ctx.run_ui(input, |ui| asks.extend(window(ui, &view, &mut Options::default()).asks));
        full.textures_delta.clear();
        asks
    }

    #[test]
    fn keys_work_whatever_the_window_size() {
        let none = egui::Modifiers::NONE;
        for small in [false, true] {
            for (kind, key) in Kind::ALL.into_iter().zip(KEYS) {
                assert_eq!(press(key, none, small, Stage::Shown), [Ask::Effect(kind)]);
                assert_eq!(press(key, egui::Modifiers::COMMAND, small, Stage::Shown), []);
            }
            for (power, key) in Power::ALL.into_iter().zip(POWER_KEYS) {
                assert_eq!(press(key, none, small, Stage::Shown), [Ask::Power(power)]);
            }
            assert_eq!(press(PHOTO_KEY, none, small, Stage::Shown), [Ask::Photo(PhotoAsk::Take)]);
            // Space uses the chosen effect, and brings back whichever took them.
            assert_eq!(press(Key::Space, none, small, Stage::Shown), [Ask::Effect(Kind::Sweep)]);
            assert_eq!(press(Key::Space, none, small, Stage::Gone(Kind::Burn)), [Ask::Effect(Kind::Burn)]);
        }
    }

    /// Clicks along the dock's rows of icons ask for every move, in key order.
    #[test]
    fn the_dock_is_in_key_order_at_every_size() {
        for size in [vec2(1920.0, 1080.0), vec2(ROOMY, 900.0), vec2(ROOMY - 1.0, 900.0), vec2(1280.0, 800.0), vec2(1120.0, 700.0), SMALLEST, COMPACT] {
            let ctx = egui::Context::default();
            style(&ctx);
            let view = plain(Some(TextureId::default()), Art::default());
            let mut options = Options { tip_done: true, calls_tip_done: true, ..Options::default() };
            let mut run = |events: Vec<egui::Event>| {
                let input = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)), events, ..Default::default() };
                let mut asks = Vec::new();
                let mut full = ctx.run_ui(input, |ui| asks.extend(window(ui, &view, &mut options).asks));
                full.textures_delta.clear();
                asks
            };
            run(Vec::new());
            let places = Places::new(Rect::from_min_size(Pos2::ZERO, size), 0.0);
            let (high, gap) = TileLook::of(&places).row();
            let mut found: Vec<Ask> = Vec::new();
            for row in (0..ROWS).rev() {
                let y = size.y - if size.x < 600.0 { 24.0 } else { 40.0 } - row as f32 * (high + gap);
                let mut x = 2.0;
                while x < size.x {
                    let at = pos2(x, y);
                    let button = |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE };
                    run(vec![egui::Event::PointerMoved(at)]);
                    run(vec![button(true)]);
                    for ask in run(vec![button(false)]) {
                        if found.last() != Some(&ask) {
                            found.push(ask);
                        }
                    }
                    x += 9.0;
                }
            }
            let row = |r: usize| Kind::ALL.into_iter().skip(r * COLUMNS[0]).take(COLUMNS[0]).map(Ask::Effect).chain(Power::ALL.into_iter().skip(r * COLUMNS[1]).take(COLUMNS[1]).map(Ask::Power));
            assert_eq!(found, row(0).chain(row(1)).collect::<Vec<_>>(), "at {size:?}");
        }
    }

    /// The note on a move is all in the window, and none of the moves is
    /// under it.
    #[test]
    fn a_note_hides_no_move() {
        for size in [vec2(1920.0, 1080.0), vec2(1280.0, 800.0), SMALLEST, COMPACT] {
            for key in KEYS {
                let ctx = egui::Context::default();
                style(&ctx);
                let view = plain(Some(TextureId::default()), Art::default());
                let mut options = Options { tip_done: true, calls_tip_done: true, ..Options::default() };
                let mut run = |events: Vec<egui::Event>| {
                    let input = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)), events, ..Default::default() };
                    ctx.run_ui(input, |ui| drop(window(ui, &view, &mut options))).shapes
                };
                run(Vec::new());
                let tile = ctx.read_response(Id::unique(("tile", key.name()))).expect("it is there").rect;
                let before = run(Vec::new()).len();
                let shapes = run(vec![egui::Event::PointerMoved(tile.center())]);
                assert!(shapes.len() > before, "no note for {key:?} at {size:?}");
                let note = shapes.iter().filter_map(|s| match &s.shape {
                    Shape::Rect(r) if r.fill == TEXT && r.rect.width() > 100.0 => Some(r.rect),
                    _ => None,
                }).next_back().expect("a light note");
                let dock = Places::new(Rect::from_min_size(Pos2::ZERO, size), 0.0).dock;
                assert!(Rect::from_min_size(Pos2::ZERO, size).contains_rect(note) && note.bottom() <= dock.top(), "{key:?} at {size:?}: {note:?}");
            }
        }
    }

    #[test]
    fn columns_are_equal_until_a_name_needs_more() {
        assert_eq!(shared(90.0, &[10.0, 20.0, 30.0]), [30.0, 30.0, 30.0]);
        assert_eq!(shared(90.0, &[10.0, 50.0, 10.0]), [20.0, 50.0, 20.0]);
    }

    #[test]
    fn choices_are_kept() {
        let mut o = Options { mirror: false, chosen: Kind::Rift, tip_done: true, calls_tip_done: true, compact: true, ..Options::default() };
        o.signs.hold = 1.2;
        o.powers.on = [true, false, true, false, true, true, false, true];
        assert_eq!(Options::load(&o.save()), o);
        assert_eq!(Options::load("nonsense"), Options::default());
    }

    #[test]
    fn the_icon_is_there() {
        let icon = icon();
        assert_eq!((icon.width, icon.height), (512, 512));
        assert_eq!(icon.rgba[3], 0, "its corners are clear");
    }
}
