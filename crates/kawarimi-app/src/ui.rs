//! What the window looks like. It is drawn from a [`View`], plain data, so
//! `--offline DIR --scenes ui` can draw it with no camera and no window: see
//! `sheet`.
//!
//! Light paper and ink, so the camera picture is the darkest, loudest thing
//! on screen. Orange starts a vanish and blue is a hand power. Every move
//! says how to do it, beside a picture of the hand.

use std::sync::Arc;

use eframe::egui::{
    self, Align, Align2, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Frame, Key, Layout, Margin, Painter, Pos2, Rect, Response, RichText, Sense, Shape, Stroke, StrokeKind, TextureId, Ui, Vec2, pos2,
    epaint::text::VariationCoords,
    text::{LayoutJob, TextFormat},
    vec2,
};

use crate::effects::{Kind, Stage};
use crate::pipeline::{PhotoAsk, PhotoStatus};
use crate::poses::{self, Pose};
use crate::powers::{self, Power};
use crate::teach;

const PAPER: Color32 = Color32::from_rgb(244, 245, 248);
const WHITE: Color32 = Color32::WHITE;
const INK: Color32 = Color32::from_rgb(22, 24, 31);
const MUTED: Color32 = Color32::from_rgb(92, 98, 112);
const LINE: Color32 = Color32::from_rgb(221, 224, 232);
const ORANGE: Color32 = Color32::from_rgb(228, 84, 4);
const ORANGE_PALE: Color32 = Color32::from_rgb(255, 236, 224);
const BLUE: Color32 = Color32::from_rgb(31, 82, 230);
const BLUE_PALE: Color32 = Color32::from_rgb(228, 235, 255);
const GREEN: Color32 = Color32::from_rgb(20, 150, 90);
const AMBER: Color32 = Color32::from_rgb(196, 122, 0);
/// Behind the camera picture.
const SCREEN: Color32 = Color32::from_rgb(19, 21, 28);

/// Keys that start or reverse each effect, in `Kind::ALL` order.
const KEYS: [Key; Kind::ALL.len()] = [Key::Num1, Key::Num2, Key::Num3, Key::Num4, Key::Num5, Key::Num6, Key::Num7];
/// Keys that show each hand power, in `Power::ALL` order.
const POWER_KEYS: [Key; 4] = [Key::Q, Key::W, Key::E, Key::R];
/// The key that takes the background photo.
const PHOTO_KEY: Key = Key::B;

const SIDE_WIDTH: f32 = 326.0;
const ROW_HEIGHT: f32 = 46.0;
/// The room under the picture for the big button and the gap above it.
const UNDER: f32 = 74.0;

/// What the window shows.
pub struct View {
    pub picture: Option<TextureId>,
    /// The camera's own picture, for while an effect has taken the person
    /// out of `picture`.
    pub own: Option<TextureId>,
    pub logo: TextureId,
    pub status: String,
    pub virtual_camera: String,
    pub summary: String,
    pub stage: Stage,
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
    /// The user has put off the photo tip.
    pub tip_done: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self { mirror: true, mask: false, landmarks: false, settings: false, signs: Default::default(), powers: Default::default(), chosen: Kind::Sweep, tip_done: false }
    }
}

impl Options {
    /// The choices worth keeping between runs, as text.
    pub fn save(&self) -> String {
        let on: String = self.powers.on.iter().map(|&b| if b { '1' } else { '0' }).collect();
        format!(
            "mirror={}\nsigns={}\nsign_hold={}\nsound={}\npowers={on}\nchosen={}\ntip={}",
            u8::from(self.mirror),
            u8::from(self.signs.on),
            self.signs.hold,
            u8::from(self.signs.sound),
            self.chosen.word(),
            u8::from(self.tip_done)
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

/// The bold, rounded face used for names and headings.
fn round() -> FontFamily {
    FontFamily::Name("round".into())
}

/// The system's fonts, where there are any, with the built-in ones behind.
fn fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let fallback = fonts.families.get(&FontFamily::Proportional).cloned().unwrap_or_default();
    fonts.families.insert(round(), fallback);
    for (name, path, family) in [("system", "/System/Library/Fonts/SFNS.ttf", FontFamily::Proportional), ("system round", "/System/Library/Fonts/SFNSRounded.ttf", round())] {
        if let Ok(bytes) = std::fs::read(path) {
            fonts.font_data.insert(name.into(), Arc::new(FontData::from_owned(bytes)));
            fonts.families.entry(family).or_default().insert(0, name.into());
        }
    }
    ctx.set_fonts(fonts);
}

/// Sets the window's fonts, colours and shapes.
pub fn style(ctx: &egui::Context) {
    fonts(ctx);
    ctx.set_theme(egui::Theme::Light);
    let mut v = egui::Visuals::light();
    v.panel_fill = PAPER;
    v.window_fill = WHITE;
    v.override_text_color = Some(INK);
    v.hyperlink_color = BLUE;
    v.selection.bg_fill = ORANGE.gamma_multiply(0.85);
    v.selection.stroke = Stroke::new(1.5, WHITE);
    let corner = CornerRadius::same(9);
    for (w, fill, edge) in [(&mut v.widgets.inactive, WHITE, LINE), (&mut v.widgets.hovered, PAPER, INK), (&mut v.widgets.active, LINE, INK), (&mut v.widgets.open, PAPER, LINE)] {
        w.bg_fill = fill;
        w.weak_bg_fill = fill;
        w.bg_stroke = Stroke::new(1.0, edge);
        w.corner_radius = corner;
        w.expansion = 0.0;
    }
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, LINE);
    v.slider_trailing_fill = true;
    ctx.set_visuals_of(egui::Theme::Light, v);
    ctx.global_style_mut(|s| {
        s.spacing.button_padding = vec2(14.0, 8.0);
        s.spacing.item_spacing = vec2(8.0, 8.0);
        s.spacing.interact_size.y = 24.0;
    });
}

/// The app's icon, as eframe and the window want it.
pub fn icon() -> egui::IconData {
    eframe::icon_data::from_png_bytes(include_bytes!("../../../assets/icon.png")).unwrap_or_default()
}

pub fn logo(ctx: &egui::Context) -> egui::TextureHandle {
    let icon = icon();
    let image = egui::ColorImage::from_rgba_unmultiplied([icon.width as usize, icon.height as usize], &icon.rgba);
    ctx.load_texture("logo", image, egui::TextureOptions { mipmap_mode: Some(egui::TextureFilter::Linear), ..egui::TextureOptions::LINEAR })
}

/// A line of text in one weight and colour.
fn job(text: &str, size: f32, weight: f32, family: FontFamily, color: Color32) -> LayoutJob {
    let format = TextFormat { font_id: FontId::new(size, family), color, coords: VariationCoords::new([(b"wght", weight)]), ..TextFormat::default() };
    LayoutJob::single_section(text.to_owned(), format)
}

/// Paints a line of text, shrunk to `room` if it is wider.
#[allow(clippy::too_many_arguments)]
fn write(p: &Painter, at: Pos2, anchor: Align2, text: &str, size: f32, weight: f32, family: FontFamily, color: Color32, room: f32) -> Rect {
    let mut galley = p.layout_job(job(text, size, weight, family.clone(), color));
    if galley.size().x > room {
        galley = p.layout_job(job(text, size * room / galley.size().x, weight, family, color));
    }
    let rect = anchor.anchor_size(at, galley.size());
    p.galley(rect.min, galley, color);
    rect
}

pub fn window(ui: &mut Ui, view: &View, options: &mut Options) -> Out {
    let mut out = Out::default();
    // Keys are read apart from the buttons, so they work whatever is on show;
    // taken, so that Space does not also press a button that has the focus.
    // Not while a number is being typed.
    let typing = ui.ctx().text_edit_focused();
    ui.input_mut(|input| {
        if input.modifiers.any() || typing {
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
    });

    let bar = |x, y| Frame::new().fill(PAPER).inner_margin(Margin::symmetric(x, y));
    egui::Panel::top("top").frame(bar(18, 10)).show_separator_line(false).show(ui, |ui| top(ui, view, options, &mut out));
    let side = SIDE_WIDTH.min(ui.available_width() * 0.45);
    egui::Panel::right("moves").frame(Frame::new().fill(WHITE).inner_margin(Margin::symmetric(12, 0))).resizable(false).exact_size(side).show_separator_line(false).show(ui, |ui| {
        egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            ui.add_space(12.0);
            if options.settings {
                settings(ui, view, options, &mut out);
            } else {
                moves(ui, view, options, &mut out);
            }
            ui.add_space(12.0);
        });
    });
    egui::CentralPanel::default().frame(Frame::new().fill(PAPER).inner_margin(Margin { left: 18, right: 18, top: 4, bottom: 14 })).show(ui, |ui| {
        // The picture and the button under it, together, in the middle.
        let space = ui.available_rect_before_wrap();
        ui.allocate_rect(space, Sense::hover());
        let frame = vec2(crate::WIDTH as f32, crate::HEIGHT as f32);
        let size = frame * (space.width() / frame.x).min((space.height() - UNDER) / frame.y).max(0.01);
        let top = space.top() + (space.height() - size.y - UNDER).max(0.0) / 2.0;
        let rect = Rect::from_min_size(pos2(space.center().x - size.x / 2.0, top), size);
        picture(ui, rect, view, options, &mut out);
        let under = Rect::from_min_max(pos2(rect.left(), rect.bottom() + 16.0), pos2(rect.right(), rect.bottom() + UNDER));
        ui.scope_builder(egui::UiBuilder::new().max_rect(under), |ui| controls(ui, view, options, &mut out));
    });
    // Whatever was last used is what the big button does next.
    if let Some(&Ask::Effect(kind)) = out.asks.iter().find(|a| matches!(a, Ask::Effect(_))) {
        options.chosen = kind;
    }
    out
}

/// The effect the big button is about: the one under way, or the one chosen.
fn shown_effect(view: &View, options: &Options) -> Kind {
    match view.stage {
        Stage::Busy(kind) | Stage::Gone(kind) => kind,
        Stage::Shown => options.chosen,
    }
}

fn top(ui: &mut Ui, view: &View, options: &mut Options, out: &mut Out) {
    ui.horizontal(|ui| {
        ui.add(egui::Image::from_texture((view.logo, vec2(30.0, 30.0))).alt_text("Kawarimi"));
        ui.label(job("Kawarimi", 21.0, 700.0, round(), INK));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let label = if options.settings { "Back to moves" } else { "Settings" };
            if ui.button(label).clicked() {
                options.settings = !options.settings;
            }
            ui.add_space(6.0);
            let narrow = ui.available_width() < 430.0;

            let calls = view.virtual_camera.starts_with("Virtual camera: on");
            let chip_calls = chip(ui, if calls { GREEN } else { AMBER }, if calls { "In calls" } else { "Not in calls" });
            egui::Popup::menu(&chip_calls).width(300.0).show(|ui| calls_help(ui, view, calls));

            let (color, word) = match view.photo {
                PhotoStatus::Waiting(_) | PhotoStatus::Clear => (BLUE, "Taking photo\u{2026}"),
                PhotoStatus::Taken { changed: true } => (AMBER, "Retake room photo"),
                PhotoStatus::Taken { .. } | PhotoStatus::GaveUp { kept: true } => (GREEN, "Room photo"),
                _ => (AMBER, "No room photo"),
            };
            if !narrow && chip(ui, color, word).on_hover_text("Take a photo of your empty room for effects to show (B)").clicked() {
                out.asks.push(Ask::Photo(PhotoAsk::Take));
            }
            let camera = view.picture.is_some();
            if !narrow {
                chip(ui, if camera { GREEN } else { AMBER }, if camera { "Camera" } else { "No camera" }).on_hover_text(&view.status);
            }
        });
    });
}

/// A dot and a word in a rounded box, which can be pressed.
fn chip(ui: &mut Ui, dot: Color32, word: &str) -> Response {
    let galley = ui.painter().layout_job(job(word, 13.0, 500.0, FontFamily::Proportional, INK));
    let (rect, response) = ui.allocate_exact_size(vec2(galley.size().x + 36.0, 30.0), Sense::click());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, word));
    let p = ui.painter();
    let edge = if response.hovered() || response.has_focus() { INK } else { LINE };
    p.rect(rect, 15.0, WHITE, Stroke::new(1.0, edge), StrokeKind::Inside);
    p.circle_filled(pos2(rect.left() + 15.0, rect.center().y), 4.5, dot);
    p.galley(pos2(rect.left() + 26.0, rect.center().y - galley.size().y / 2.0), galley, INK);
    response.on_hover_cursor(egui::CursorIcon::PointingHand)
}

fn calls_help(ui: &mut Ui, view: &View, on: bool) {
    if on {
        ui.label(job("Other apps can see you", 15.0, 700.0, round(), INK));
        ui.label("In Zoom, Meet, Teams or FaceTime, pick the camera called \u{201c}OBS Virtual Camera\u{201d}.");
        return;
    }
    ui.label(job("Set up once for calls", 15.0, 700.0, round(), INK));
    ui.label("1. Install OBS Studio, from obsproject.com.");
    ui.label("2. Open it, press Start Virtual Camera once, then quit it.");
    ui.label("3. Allow the camera extension if macOS asks. Kawarimi connects on its own.");
    ui.add_space(4.0);
    ui.label(RichText::new(&view.virtual_camera).size(12.0).color(MUTED));
}

/// The list of moves: each with its hand, how to do it, and its key.
fn moves(ui: &mut Ui, view: &View, options: &mut Options, out: &mut Out) {
    let (current, gone) = match view.stage {
        Stage::Shown => (None, false),
        Stage::Busy(kind) => (Some(kind), false),
        Stage::Gone(kind) => (Some(kind), true),
    };
    ui.spacing_mut().item_spacing.y = 4.0;
    heading(ui, "Vanish", "Click, press the key, or make the sign");
    // The ones with hand signs first.
    let mut kinds: Vec<(Kind, Key)> = Kind::ALL.into_iter().zip(KEYS).collect();
    kinds.sort_by_key(|&(kind, _)| sign_for(kind).is_none());
    for (kind, key) in kinds {
        let sign = sign_for(kind).filter(|_| options.signs.on);
        let how = match (current == Some(kind), gone, sign) {
            (true, true, _) => "Click to come back",
            (true, false, _) => "Vanishing\u{2026}",
            (_, _, Some(how)) => how,
            _ => effect_line(kind),
        };
        let free = current.is_none() || gone;
        let held = view.sign.filter(|s| s.0 == kind).map(|s| s.1);
        let row = Row { name: kind.name(), how, key: key.name(), color: ORANGE, pale: ORANGE_PALE, lit: current == Some(kind), chosen: current.is_none() && options.chosen == kind, free, held };
        let response = row.show(ui, |p, r, color| if sign_for(kind).is_some() { sign_picture(p, r, color, kind) } else { effect_icon(p, r, color, kind) });
        if response.clicked() {
            out.asks.push(Ask::Effect(kind));
        }
    }

    ui.add_space(10.0);
    heading(ui, "Hand powers", "They follow your hands. Click to preview");
    for ((power, key), i) in Power::ALL.into_iter().zip(POWER_KEYS).zip(0..) {
        let on = options.powers.on[i];
        let held = view.powers.arming.filter(|a| a.0 == power).map(|a| a.1);
        let how = if on { power.how() } else { "Gesture off" };
        let row = Row { name: power.name(), how, key: key.name(), color: BLUE, pale: BLUE_PALE, lit: view.powers.going[i], chosen: false, free: current.is_none(), held };
        let response = row.show(ui, |p, r, color| power_picture(p, r, color, power));
        if response.clicked() {
            out.asks.push(Ask::Power(power));
        }
    }
    if options.powers.on.iter().any(|&on| !on) || !options.signs.on {
        ui.add_space(4.0);
        ui.label(RichText::new("Some gestures are off. Turn them on in Settings.").size(12.0).color(MUTED));
    }
}

fn heading(ui: &mut Ui, title: &str, under: &str) {
    ui.label(job(title, 16.0, 700.0, round(), INK));
    ui.label(RichText::new(under).size(12.0).color(MUTED));
    ui.add_space(2.0);
}

/// One move in the list.
struct Row<'a> {
    name: &'a str,
    how: &'a str,
    key: &'a str,
    color: Color32,
    pale: Color32,
    /// Going now.
    lit: bool,
    /// What the big button does.
    chosen: bool,
    free: bool,
    /// How far its sign has been held.
    held: Option<f32>,
}

impl Row<'_> {
    fn show(&self, ui: &mut Ui, picture: impl FnOnce(&Painter, Rect, Color32)) -> Response {
        let width = ui.available_width();
        let (rect, response) = ui.allocate_exact_size(vec2(width, ROW_HEIGHT), if self.free { Sense::click() } else { Sense::hover() });
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, self.free, format!("{}: {}", self.name, self.how)));
        let over = self.free && (response.hovered() || response.has_focus());
        let p = ui.painter();
        let fill = if self.lit { self.color } else if over { self.pale } else { WHITE };
        let edge = if self.chosen { self.color } else { Color32::TRANSPARENT };
        p.rect(rect, 11.0, fill, Stroke::new(1.5, edge), StrokeKind::Inside);
        if let Some(held) = self.held {
            let mut part = rect;
            part.set_width(rect.width() * held.clamp(0.0, 1.0));
            p.rect_filled(part, 11.0, self.color.gamma_multiply(0.22));
        }
        let tile = Rect::from_center_size(pos2(rect.left() + 26.0, rect.center().y), Vec2::splat(40.0));
        let (tile_fill, ink) = if self.lit { (WHITE, self.color) } else { (self.pale, self.color) };
        p.rect_filled(tile, 10.0, tile_fill);
        picture(p, tile.shrink(4.0), ink);
        let (name, how) = if self.lit { (WHITE, WHITE) } else { (INK, MUTED) };
        let fade = |c: Color32| if self.free || self.lit { c } else { c.gamma_multiply(0.5) };
        let left = rect.left() + 56.0;
        let room = rect.right() - 34.0 - left;
        write(p, pos2(left, rect.center().y - 8.5), Align2::LEFT_CENTER, self.name, 14.5, 650.0, round(), fade(name), room);
        write(p, pos2(left, rect.center().y + 9.5), Align2::LEFT_CENTER, self.how, 12.0, 400.0, FontFamily::Proportional, fade(how), room);
        keycap(p, pos2(rect.right() - 19.0, rect.center().y), self.key, self.lit);
        response.on_hover_cursor(if self.free { egui::CursorIcon::PointingHand } else { egui::CursorIcon::Default })
    }
}

fn keycap(p: &Painter, centre: Pos2, key: &str, on_colour: bool) {
    let rect = Rect::from_center_size(centre, vec2(22.0, 22.0));
    let (edge, text) = if on_colour { (WHITE.gamma_multiply(0.7), WHITE) } else { (LINE, MUTED) };
    p.rect_stroke(rect, 6.0, Stroke::new(1.0, edge), StrokeKind::Inside);
    write(p, centre, Align2::CENTER_CENTER, key, 12.0, 600.0, round(), text, 20.0);
}

/// Under the picture: the big button, the photo, and what to do now.
fn controls(ui: &mut Ui, view: &View, options: &mut Options, out: &mut Out) {
    ui.horizontal(|ui| {
        let kind = shown_effect(view, options);
        let (text, sub, free) = match view.stage {
            Stage::Shown => ("Vanish".to_owned(), format!("with {}", kind.name()), true),
            Stage::Busy(_) => ("\u{2026}".to_owned(), kind.name().to_owned(), false),
            Stage::Gone(_) => ("Come back".to_owned(), format!("from {}", kind.name()), true),
        };
        let width = (ui.available_width() * 0.6).min(250.0);
        let (rect, response) = ui.allocate_exact_size(vec2(width, 58.0), if free { Sense::click() } else { Sense::hover() });
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, free, format!("{text} {sub}")));
        let p = ui.painter();
        let back = matches!(view.stage, Stage::Gone(_));
        let base = if back { INK } else { ORANGE };
        let fill = if !free { base.gamma_multiply(0.45) } else if response.hovered() || response.has_focus() { base.lerp_to_gamma(Color32::BLACK, 0.14) } else { base };
        p.rect_filled(rect, 14.0, fill);
        // The key, where there is room for it beside the words.
        let keyed = rect.width() > 200.0;
        let words = rect.width() - if keyed { 90.0 } else { 28.0 };
        let left = rect.left() + if keyed { 20.0 } else { 14.0 };
        write(p, pos2(left, rect.center().y - 9.0), Align2::LEFT_CENTER, &text, 20.0, 750.0, round(), WHITE, words);
        write(p, pos2(left, rect.center().y + 13.0), Align2::LEFT_CENTER, &sub, 12.5, 500.0, FontFamily::Proportional, WHITE, words);
        if keyed {
            let cap = Rect::from_center_size(pos2(rect.right() - 36.0, rect.center().y), vec2(48.0, 24.0));
            p.rect_stroke(cap, 6.0, Stroke::new(1.0, WHITE.gamma_multiply(0.7)), StrokeKind::Inside);
            write(p, cap.center(), Align2::CENTER_CENTER, "Space", 11.5, 600.0, round(), WHITE, 44.0);
        }
        if response.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
            out.asks.push(Ask::Effect(kind));
        }

        ui.add_space(10.0);
        ui.vertical(|ui| {
            ui.add_space(5.0);
            ui.add(egui::Label::new(RichText::new(hint(view, options)).size(13.5).color(MUTED)).wrap());
        });
    });
}

/// What the user should know or do next.
fn hint(view: &View, options: &Options) -> String {
    // The status is already in the empty picture.
    if view.picture.is_none() {
        return String::new();
    }
    match (view.stage, view.photo) {
        (_, PhotoStatus::Waiting(_) | PhotoStatus::Clear) => "Stay out of the picture until the photo is taken.".into(),
        (Stage::Gone(kind), _) => match sign_for(kind).filter(|_| options.signs.on) {
            Some(_) => "Others can't see you. Make the sign again to come back.".into(),
            None => "Others can't see you.".into(),
        },
        (Stage::Busy(_), _) => String::new(),
        (_, PhotoStatus::Taken { changed: true }) => "Your view has changed since the room photo. Press B to retake it.".into(),
        (_, PhotoStatus::GaveUp { kept: false }) => "No photo taken, as you stayed in view. Press B to try again.".into(),
        (_, PhotoStatus::GaveUp { kept: true }) => "No new photo, as you stayed in view. The earlier one is still used.".into(),
        (_, PhotoStatus::Taken { .. }) => "Ready. Calls see the picture unmirrored.".into(),
        _ => match view.seen {
            Some(seen) if seen < 0.9 => format!("Without a room photo, only {:.0}% of what is behind you is known{}.", seen * 100.0, if view.guessing { ", and the rest is guessed" } else { "" }),
            _ => "A photo of your empty room makes vanishing look clean.".into(),
        },
    }
}

fn settings(ui: &mut Ui, view: &View, options: &mut Options, out: &mut Out) {
    let quiet = |text: &str| RichText::new(text).size(12.5).color(MUTED);
    heading(ui, "Picture", "What you see here");
    ui.checkbox(&mut options.mirror, "Mirror my preview");
    ui.label(quiet("Calls always get the picture the right way round."));

    ui.add_space(14.0);
    heading(ui, "Room photo", "What shows when you vanish");
    let taken = matches!(view.photo, PhotoStatus::Taken { .. } | PhotoStatus::GaveUp { kept: true });
    let under_way = matches!(view.photo, PhotoStatus::Waiting(_) | PhotoStatus::Clear);
    ui.horizontal(|ui| {
        if ui.button(if taken { "Retake photo" } else { "Take photo" }).clicked() {
            out.asks.push(Ask::Photo(PhotoAsk::Take));
        }
        if (taken || under_way) && ui.button(if taken { "Forget photo" } else { "Cancel" }).clicked() {
            out.asks.push(Ask::Photo(PhotoAsk::Forget));
        }
    });

    ui.add_space(14.0);
    heading(ui, "Hand signs", "Signs that vanish you");
    ui.checkbox(&mut options.signs.on, "Use hand signs");
    ui.add_enabled_ui(options.signs.on, |ui| {
        ui.horizontal(|ui| {
            ui.label("Hold for");
            ui.add(egui::Slider::new(&mut options.signs.hold, 0.3..=2.0).step_by(0.1).suffix(" s"));
        });
    });

    ui.add_space(14.0);
    heading(ui, "Sound", "Only you hear it, not the call");
    ui.checkbox(&mut options.signs.sound, "Instant Transmission sound");
    if let Some(file) = crate::sound::file().filter(|f| !f.is_file()) {
        ui.label(quiet(&format!("For a sound, save one as {}", file.display())));
    }

    ui.add_space(14.0);
    heading(ui, "Hand powers", "Which gestures can start one");
    for (on, power) in options.powers.on.iter_mut().zip(Power::ALL) {
        ui.checkbox(on, format!("{}: {}", power.name(), power.how().to_lowercase()));
    }

    ui.add_space(14.0);
    heading(ui, "Tracking", "Check what the camera sees of your hands");
    ui.checkbox(&mut options.landmarks, "Show hands and face on the preview");
    ui.add_space(6.0);
    ui.label(quiet("If it misreads your hands, show it how yours look. About half a minute."));
    ui.horizontal(|ui| {
        if ui.button(if view.learned.is_some() { "Teach again" } else { "Teach my hands" }).clicked() {
            out.asks.push(Ask::Teach(teach::Ask::Start));
        }
        if view.learned.is_some() && ui.button("Forget").clicked() {
            out.asks.push(Ask::Teach(teach::Ask::Forget));
        }
    });
    if let Some(scores) = view.learned {
        ui.label(quiet(&format!("Learned yours. {}", told(scores))));
    }

    ui.add_space(14.0);
    egui::CollapsingHeader::new("For testing").show(ui, |ui| {
        ui.checkbox(&mut options.mask, "Show person mask");
        for text in [&view.status, &view.virtual_camera, &view.sign_seen, &view.summary] {
            if !text.is_empty() {
                ui.label(RichText::new(text).monospace().size(10.0).color(MUTED));
            }
        }
    });
}

/// Draws an image with its corners rounded, mirrored if asked.
fn image(ui: &Ui, texture: TextureId, rect: Rect, mirror: bool, corner: f32) {
    let uv = if mirror { Rect::from_min_max(pos2(1.0, 0.0), pos2(0.0, 1.0)) } else { Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)) };
    egui::Image::from_texture((texture, rect.size())).uv(uv).corner_radius(corner).paint_at(ui, rect);
}

/// The camera picture in `rect`, with anything to tell the user over it.
fn picture(ui: &mut Ui, rect: Rect, view: &View, options: &mut Options, out: &mut Out) {
    let Some(texture) = view.picture else {
        ui.painter().rect_filled(rect, 16.0, SCREEN);
        let logo = Rect::from_center_size(rect.center() - vec2(0.0, 30.0), Vec2::splat(76.0));
        egui::Image::from_texture((view.logo, logo.size())).paint_at(ui, logo);
        write(ui.painter(), rect.center() + vec2(0.0, 34.0), Align2::CENTER_CENTER, &view.status, 15.0, 500.0, FontFamily::Proportional, WHITE, rect.width() - 30.0);
        return;
    };
    image(ui, texture, rect, options.mirror, 16.0);
    out.picture = Some(rect);
    // Where something in the picture is, on screen.
    let on_screen = |[x, y]: [f32; 2], inside: Rect| pos2(inside.left() + if options.mirror { 1.0 - x } else { x } * inside.width(), inside.top() + y * inside.height());

    // While they are gone, their own picture in a corner, to sign by.
    let gone = matches!(view.stage, Stage::Gone(_));
    let mut hands_in = rect;
    if let (true, Some(own)) = (gone, view.own) {
        let small = vec2(rect.width() * 0.3, rect.width() * 0.3 * 9.0 / 16.0);
        let inset = Rect::from_min_size(rect.right_bottom() - small - vec2(12.0, 12.0), small);
        image(ui, own, inset, options.mirror, 10.0);
        let p = ui.painter();
        p.rect_stroke(inset, 10.0, Stroke::new(2.0, WHITE), StrokeKind::Outside);
        tag(p, inset.left_top() + vec2(8.0, 8.0), Align2::LEFT_TOP, "Only you see this", 11.5, INK);
        hands_in = inset;
        out.own = Some(inset);
    }

    lesson(ui, rect, view, out);
    let p = ui.painter();
    if let Some((kind, held, at)) = view.sign {
        ring(p, on_screen(at, hands_in), held, ORANGE, kind.name(), rect);
    } else if let Some((power, held, at)) = view.powers.arming {
        ring(p, on_screen(at, hands_in), held, BLUE, power.name(), rect);
    }
    if view.powers.charge > 0.0 {
        let text = if view.powers.charge > 0.25 { "Push toward the camera" } else { "Gathering\u{2026}" };
        tag(p, pos2(rect.center().x, rect.bottom() - 16.0), Align2::CENTER_BOTTOM, text, 16.0, BLUE);
    }

    match view.photo {
        PhotoStatus::Waiting(left) => {
            p.circle_filled(rect.center(), 74.0, SCREEN.gamma_multiply(0.82));
            write(p, rect.center() - vec2(0.0, 6.0), Align2::CENTER_CENTER, &left.to_string(), 68.0, 750.0, round(), WHITE, 120.0);
            tag(p, rect.center() + vec2(0.0, 92.0), Align2::CENTER_TOP, "Step out of the picture", 18.0, INK);
        }
        PhotoStatus::Clear => tag(p, rect.center(), Align2::CENTER_CENTER, "Stay out: taking the photo\u{2026}", 18.0, INK),
        _ => {}
    }
    if gone {
        tag(p, pos2(rect.center().x, rect.top() + 14.0), Align2::CENTER_TOP, "Others can't see you", 15.0, INK);
    }

    // Until there is a photo, or the tip is put off.
    if view.stage == Stage::Shown && view.photo == PhotoStatus::None && !options.tip_done && view.lesson == teach::Status::Idle {
        let width = (rect.width() - 32.0).min(470.0);
        let card = Rect::from_min_size(pos2(rect.center().x - width / 2.0, rect.bottom() - 132.0), vec2(width, 118.0));
        ui.painter().rect_filled(card, 14.0, WHITE);
        ui.scope_builder(egui::UiBuilder::new().max_rect(card.shrink2(vec2(16.0, 12.0))), |ui| {
            ui.label(job("First, a photo of your empty room", 15.5, 700.0, round(), INK));
            ui.label(RichText::new("It is what people see when you vanish.").size(12.5).color(MUTED));
            ui.horizontal(|ui| {
                if ui.add(egui::Button::new(job("Take photo", 13.5, 650.0, round(), WHITE)).fill(INK)).clicked() {
                    out.asks.push(Ask::Photo(PhotoAsk::Take));
                    options.tip_done = true;
                }
                if ui.button("Not now").clicked() {
                    options.tip_done = true;
                }
            });
        });
    }
}

/// How often each pose was told right, in words.
fn told(scores: [Option<f32>; 5]) -> String {
    let parts: Vec<String> = teach::STEPS.iter().zip(scores).filter_map(|((shape, ..), score)| Some(format!("{} {:.0}%", shape.name(), score? * 100.0))).collect();
    format!("Told apart: {}.", parts.join(", "))
}

/// The card over the picture while the hands are being taught.
fn lesson(ui: &mut Ui, rect: Rect, view: &View, out: &mut Out) {
    let (title, under, done) = match view.lesson {
        teach::Status::Idle => return,
        teach::Status::Step { step, ready, done, hand } => {
            let (_, name, how) = teach::STEPS[step];
            let under = if ready > 0 {
                format!("{how}. Starting in {ready}\u{2026}")
            } else if hand {
                format!("{how}. Keep going\u{2026}")
            } else {
                "Show one hand to the camera".into()
            };
            (format!("{} of {}: {name}", step + 1, teach::STEPS.len()), under, Some(done))
        }
        teach::Status::Learned => {
            let weak = view.learned.is_some_and(|s| s.iter().flatten().any(|&v| v < 0.8));
            let tip = if weak { " Under 80% may be misread: teach again, holding each pose clearly." } else { "" };
            ("It knows your hands now".into(), format!("{}{tip}", view.learned.map(told).unwrap_or_default()), None)
        }
        teach::Status::GaveUp => ("No hand seen for a while".into(), "Nothing was changed.".into(), None),
    };
    let width = (rect.width() - 32.0).min(500.0);
    // At the top, clear of the hands being shown.
    let card = Rect::from_min_size(pos2(rect.center().x - width / 2.0, rect.top() + 10.0), vec2(width, 130.0));
    ui.painter().rect_filled(card, 14.0, WHITE);
    ui.scope_builder(egui::UiBuilder::new().max_rect(card.shrink2(vec2(16.0, 12.0))), |ui| {
        ui.label(job(&title, 15.5, 700.0, round(), INK));
        ui.label(RichText::new(under).size(12.5).color(MUTED));
        if let Some(done) = done {
            ui.add(egui::ProgressBar::new(done).desired_height(8.0).fill(BLUE));
        }
        if ui.button(if done.is_some() { "Cancel" } else { "Close" }).clicked() {
            out.asks.push(Ask::Teach(teach::Ask::Close));
        }
    });
}

/// Words on a white pill over the picture.
fn tag(p: &Painter, at: Pos2, anchor: Align2, text: &str, size: f32, color: Color32) {
    let galley = p.layout_job(job(text, size, 650.0, round(), color));
    let rect = anchor.anchor_size(at, galley.size() + vec2(size * 1.6, size * 0.7));
    p.rect_filled(rect, rect.height() / 2.0, WHITE.gamma_multiply(0.94));
    p.galley(rect.center() - galley.size() / 2.0, galley, color);
}

/// A ring round the hand that fills as its pose is held.
fn ring(p: &Painter, at: Pos2, held: f32, color: Color32, name: &str, inside: Rect) {
    let radius = (inside.width() * 0.045).clamp(14.0, 34.0);
    p.circle_stroke(at, radius, Stroke::new(5.0, WHITE.gamma_multiply(0.55)));
    let arc = curve(40, |t| {
        let (s, k) = (t * held.clamp(0.0, 1.0) * std::f32::consts::TAU).sin_cos();
        at + vec2(s, -k) * radius
    });
    p.line(arc, Stroke::new(5.0, color));
    if inside.width() > 300.0 {
        let above = at.y - radius - 20.0 > inside.top();
        let y = if above { at.y - radius - 8.0 } else { at.y + radius + 8.0 };
        tag(p, pos2(at.x.clamp(inside.left() + 80.0, inside.right() - 80.0), y), if above { Align2::CENTER_BOTTOM } else { Align2::CENTER_TOP }, name, 13.0, color);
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

/// What an effect with no sign does.
fn effect_line(kind: Kind) -> &'static str {
    match kind {
        Kind::Crows => "Break into a flock of crows",
        Kind::Smoke => "Swap with a log in a puff of smoke",
        Kind::Sweep => "Gone in one cut, with speed lines",
        Kind::Petals => "Blow away on a gust of blossom",
        Kind::Burn => "Burn away like paper",
        Kind::Lightning => "Gone in one flash",
        Kind::Rift => "Twist into your own eye",
    }
}

/// Points along a curve through `at(0..=1)`.
fn curve(n: usize, at: impl Fn(f32) -> Pos2) -> Vec<Pos2> {
    (0..=n).map(|i| at(i as f32 / n as f32)).collect()
}

/// A hand in a pose, drawn solid in `color`, in `rect`: wrist at `wrist`
/// (0..1 in the rect), a palm `size` of the rect high, turned `turn`
/// radians, and flattened `squash` up and down.
#[allow(clippy::too_many_arguments)]
fn hand_picture(p: &Painter, rect: Rect, color: Color32, pose: Pose, wrist: [f32; 2], size: f32, turn: f32, flipped: bool, squash: f32) {
    let long = rect.height() * size;
    let (s, c) = turn.sin_cos();
    let start = rect.lerp_inside(vec2(wrist[0], wrist[1]));
    let points = poses::points(pose).map(|[x, y, _]| {
        let x = if flipped { -x } else { x };
        start + vec2(c * x - s * y, (s * x + c * y) * squash) * long
    });
    let thick = (long * 0.3).max(1.6);
    // The palm, then each finger as a row of rounded strokes.
    let palm = [0, 1, 5, 9, 13, 17].map(|i| points[i]).to_vec();
    p.add(Shape::convex_polygon(palm, color, Stroke::new(thick * 0.8, color)));
    for chain in [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]] {
        for pair in chain.windows(2).skip(1) {
            p.line_segment([points[pair[0]], points[pair[1]]], Stroke::new(thick, color));
            p.circle_filled(points[pair[0]], thick / 2.0, color);
            p.circle_filled(points[pair[1]], thick / 2.0, color);
        }
    }
}

/// The picture of an effect's hand sign.
fn sign_picture(p: &Painter, r: Rect, color: Color32, kind: Kind) {
    match kind {
        Kind::Sweep => {
            // A head, with two fingers to its forehead.
            p.circle_stroke(r.lerp_inside(vec2(0.36, 0.52)), r.width() * 0.3, Stroke::new(2.0, color));
            hand_picture(p, r, color, Pose::TwoUp, [0.9, 0.93], 0.3, -0.62, true, 1.0);
        }
        _ => {
            for (side, flipped) in [(-1.0, false), (1.0, true)] {
                hand_picture(p, r, color, Pose::TwoUp, [0.5 + side * 0.19, 0.96], 0.4, 0.0, flipped, 1.0);
            }
        }
    }
}

/// The picture of a hand power's pose.
fn power_picture(p: &Painter, r: Rect, color: Color32, power: Power) {
    match power {
        Power::Sphere => {
            p.circle_filled(r.lerp_inside(vec2(0.5, 0.25)), r.width() * 0.23, color);
            hand_picture(p, r, color, Pose::Open, [0.04, 0.82], 0.42, std::f32::consts::FRAC_PI_2, false, 0.4);
        }
        Power::Thunder => {
            hand_picture(p, r, color, Pose::Open, [0.3, 0.04], 0.3, std::f32::consts::PI, false, 1.0);
            let zig = [(0.86, 0.1), (0.68, 0.48), (0.86, 0.48), (0.7, 0.94)].map(|(x, y)| r.lerp_inside(vec2(x, y)));
            p.line(zig.to_vec(), Stroke::new(2.0, color));
        }
        Power::Wave => {
            for (side, flipped) in [(-1.0, false), (1.0, true)] {
                hand_picture(p, r, color, Pose::Cup, [0.5 + side * 0.09, 0.96], 0.3, side * 0.85, flipped, 1.0);
            }
            p.circle_filled(r.lerp_inside(vec2(0.5, 0.32)), r.width() * 0.15, color);
        }
        Power::Aura => {
            for (x, flipped) in [(0.2, false), (0.8, true)] {
                hand_picture(p, r, color, Pose::Fist, [x, 0.98], 0.36, 0.0, flipped, 1.0);
            }
            for (x, top) in [(0.14, 0.2), (0.32, 0.02), (0.5, 0.18), (0.68, 0.02), (0.86, 0.2)] {
                p.line_segment([r.lerp_inside(vec2(x, 0.42)), r.lerp_inside(vec2(x, top))], Stroke::new(2.0, color));
            }
        }
    }
}

fn effect_icon(p: &Painter, r: Rect, c: Color32, kind: Kind) {
    let at = |x: f32, y: f32| r.lerp_inside(vec2(x, y));
    let line = Stroke::new(2.0, c);
    match kind {
        Kind::Crows => {
            // Birds as a pen draws them: two wings that meet.
            for (x, y, w) in [(0.42, 0.86, 0.42), (0.78, 0.42, 0.22), (0.24, 0.3, 0.17)] {
                let bird = curve(24, |t| {
                    let out = (2.0 * t - 1.0).abs();
                    at(x + w * (2.0 * t - 1.0), y - w * 0.62 * (out.powf(0.8) * 2.5).sin())
                });
                p.line(bird, Stroke::new(1.3 + 3.2 * w, c));
            }
        }
        Kind::Smoke => {
            for (x, y, s) in [(0.3, 0.62, 0.22), (0.7, 0.62, 0.22), (0.5, 0.42, 0.27), (0.5, 0.68, 0.2)] {
                p.circle_filled(at(x, y), s * r.width(), c);
            }
        }
        Kind::Sweep => {
            // Upright speed lines.
            for (i, (top, bottom)) in [(0.3, 0.74), (0.04, 0.6), (0.36, 0.98), (0.12, 0.84), (0.46, 0.9), (0.08, 0.56)].into_iter().enumerate() {
                let x = 0.1 + 0.16 * i as f32;
                p.line_segment([at(x, top), at(x, bottom)], line);
            }
        }
        Kind::Petals => {
            for i in 0..5 {
                let a = i as f32 / 5.0 * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
                let (s, k) = a.sin_cos();
                let petal = curve(16, |t| {
                    let (x, y) = (t * std::f32::consts::TAU).sin_cos();
                    let (along, across) = (0.29 + 0.18 * y, 0.125 * x);
                    at(0.5 + k * along - s * across, 0.5 + s * along + k * across)
                });
                p.add(Shape::convex_polygon(petal, c, Stroke::NONE));
            }
        }
        Kind::Burn => {
            // A tongue of flame: up its left side to the tip, and down
            // its right with a lick to the side.
            let side = |p0: (f32, f32), p1: (f32, f32), p2: (f32, f32), p3: (f32, f32)| {
                curve(12, move |t| {
                    let u = 1.0 - t;
                    let mix = |a: f32, b: f32, c: f32, d: f32| u * u * u * a + 3.0 * u * u * t * b + 3.0 * u * t * t * c + t * t * t * d;
                    at(mix(p0.0, p1.0, p2.0, p3.0), mix(p0.1, p1.1, p2.1, p3.1))
                })
            };
            let mut outer = side((0.5, 0.98), (0.0, 0.98), (0.08, 0.5), (0.3, 0.36));
            outer.extend(side((0.3, 0.36), (0.44, 0.26), (0.48, 0.14), (0.46, 0.0)));
            outer.extend(side((0.46, 0.0), (0.68, 0.12), (0.7, 0.28), (0.68, 0.42)));
            outer.extend(side((0.68, 0.42), (0.74, 0.4), (0.78, 0.34), (0.78, 0.28)));
            outer.extend(side((0.78, 0.28), (1.0, 0.56), (0.94, 0.98), (0.5, 0.98)));
            p.add(Shape::closed_line(outer, line));
            let mut inner = side((0.5, 0.88), (0.3, 0.88), (0.32, 0.68), (0.5, 0.54));
            inner.extend(side((0.5, 0.54), (0.7, 0.7), (0.68, 0.88), (0.5, 0.88)));
            p.add(Shape::convex_polygon(inner, c, Stroke::NONE));
        }
        Kind::Lightning => {
            p.line(vec![at(0.62, 0.02), at(0.28, 0.54), at(0.52, 0.54), at(0.38, 0.98), at(0.76, 0.4), at(0.52, 0.4), at(0.62, 0.02)], line);
        }
        Kind::Rift => {
            p.line(curve(60, |t| { let (s, k) = (t * 15.5).sin_cos(); at(0.5 + 0.48 * t * k, 0.5 + 0.48 * t * s) }), line);
        }
    }
}

/// A view with nothing going on, for the sheet and the tests.
fn plain(picture: Option<TextureId>, logo: TextureId) -> View {
    View {
        picture,
        own: picture,
        logo,
        status: "Camera: FaceTime HD Camera".into(),
        virtual_camera: "Virtual camera: on, as \"OBS Virtual Camera\"".into(),
        summary: String::new(),
        stage: Stage::Shown,
        photo: PhotoStatus::Taken { changed: false },
        seen: Some(0.62),
        guessing: true,
        sign: None,
        sign_seen: String::new(),
        powers: powers::Status::default(),
        lesson: teach::Status::Idle,
        learned: None,
    }
}

/// Draws the window in a few states into BMP files in `dir`, with nothing on
/// the screen and no camera; `picture` stands in for the camera's.
pub fn sheet(device: &eframe::wgpu::Device, queue: &eframe::wgpu::Queue, dir: &std::path::Path, picture: &eframe::wgpu::TextureView) -> std::io::Result<()> {
    use eframe::{egui_wgpu, wgpu};
    let format = wgpu::TextureFormat::Bgra8Unorm;
    let states: [(&str, (u32, u32), bool); 10] =
        [("start", (1280, 800), false), ("first", (1280, 800), false), ("ready", (1280, 800), false), ("sign", (1280, 800), false), ("gone", (1280, 800), false), ("photo", (1280, 800), false), ("settings", (1280, 800), true), ("small", (760, 520), false), ("teach", (760, 520), true), ("learned", (1280, 800), true)];
    for (name, (w, h), settings) in states {
        let ctx = egui::Context::default();
        style(&ctx);
        let logo = logo(&ctx);
        let mut renderer = egui_wgpu::Renderer::new(device, format, egui_wgpu::RendererOptions::default());
        let texture = renderer.register_native_texture(device, picture, wgpu::FilterMode::Linear);
        let mut view = plain(Some(texture), logo.id());
        match name {
            "start" => {
                view.picture = None;
                view.status = "Opening the camera\u{2026}".into();
                view.virtual_camera = "Virtual camera: starting\u{2026}".into();
                view.photo = PhotoStatus::None;
            }
            "first" => {
                view.photo = PhotoStatus::None;
                view.virtual_camera = "Virtual camera: off \u{2014} not installed".into();
            }
            "sign" => view.sign = Some((Kind::Sweep, 0.65, [0.56, 0.24])),
            "gone" => view.stage = Stage::Gone(Kind::Sweep),
            "photo" => view.photo = PhotoStatus::Waiting(8),
            "teach" => view.lesson = teach::Status::Step { step: 2, ready: 0, done: 0.4, hand: true },
            "learned" => {
                view.lesson = teach::Status::Learned;
                view.learned = Some([Some(1.0), Some(0.98), Some(0.93), Some(0.74), Some(0.9)]);
            }
            "small" => {
                view.powers.going[2] = true;
                view.powers.charge = 0.7;
            }
            _ => {}
        }
        let mut options = Options { settings, ..Options::default() };
        let scale = 2.0;
        let mut meshes = Vec::new();
        // A few times, as panels settle on their sizes in the first.
        for _ in 0..3 {
            let input = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(w as f32, h as f32))), ..Default::default() };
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
        let view = View { stage, ..plain(None, TextureId::default()) };
        let size = if small { vec2(760.0, 520.0) } else { vec2(1280.0, 800.0) };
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

    #[test]
    fn choices_are_kept() {
        let mut o = Options { mirror: false, chosen: Kind::Rift, tip_done: true, ..Options::default() };
        o.signs.hold = 1.2;
        o.powers.on = [true, false, true, false];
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
