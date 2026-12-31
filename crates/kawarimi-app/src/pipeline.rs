//! Moves frames from the camera through vision to the compositor.
//!
//! ```text
//! camera ──frame──► vision thread ──results──┐                ┌──► window
//!    └─────frame──► output thread ◄──────────┘──► compositor ─┤
//!                                                             └──► virtual camera
//! ```
//!
//! The output thread draws each camera frame as soon as vision has finished
//! with it, or, if vision runs late, with the results it already has. A slow
//! vision frame costs a slightly stale mask, never a dropped frame.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use eframe::egui;
use kawarimi_camera::{Camera, Frame};
use kawarimi_vision::model::ModelOptions;
use kawarimi_vision::{Accelerator, FaceDetection, FaceDetector, FaceSmoother, Hand, HandOptions, HandTracker, HeadBox, HeadFinder, ImageView, MaskModel, MaskSmoother, ModelPaths, PalmDetector, PersonMask, PersonSegmenter, PixelFormat, Region, Sides, Taught, search_part};

use crate::compositor::{Compositor, Look};
use crate::backdrop::Backdrop;
use crate::effects::{Command, Effects, Kind, Moment, Stage};
use crate::powers::{Power, Powers};
use crate::teach::{Ask, Lesson, Outcome, Status};
use crate::fill::{Fill, Filler};
use crate::record::{Entry, Recorder};
use crate::photo::{Capture, Step, View};
use crate::stats::{Stats, spread};
use crate::virtual_out::VirtualOut;

/// How long after a frame arrives the output thread waits for its vision
/// results before drawing it with older ones. Vision takes about 10 ms, and
/// 25 ms at the 95th percentile.
const VISION_BUDGET: Duration = Duration::from_millis(28);

/// Fresh-mask frames the plate learns from before its first background guess.
const GUESS_AFTER: u32 = 30;
/// Least time between background guesses. A guess keeps two cores busy for
/// about two seconds.
const GUESS_EVERY: Duration = Duration::from_secs(8);
/// Change in how much of the background behind the person has been seen,
/// as a share of it, that is worth a new guess: they have moved.
const GUESS_MOVED: f32 = 0.02;
/// Change in the light around the guess since it was made, as a share,
/// that is worth a new guess: brightening the old one matches the light
/// around it, but not how the light falls across it.
const GUESS_DRIFT: f32 = 0.03;
/// Time after which to guess again anyway, as the light changes.
const GUESS_ANYWAY: Duration = Duration::from_secs(60);
/// Share of the background behind the person that must be seen for the
/// plate to do without a guess.
const ALL_SEEN: f32 = 0.97;
/// Fresh-mask frames in a row with that much seen before the guess goes.
const DROP_GUESS_AFTER: u32 = 60;
/// The share of the view around the person that may look unlike the
/// background photo, beyond the light, before the window says the view has
/// changed: as when the camera is moved. A tenth may when the light changes
/// unevenly.
const PHOTO_CHANGED: f32 = 0.15;

/// What the window asks of the background photo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PhotoAsk {
    /// Take one once the person has stepped out of view, or take it again.
    Take,
    Forget,
}

/// Where the background photo is, for the window to show.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum PhotoStatus {
    #[default]
    None,
    /// Waiting for the person to step out of view, with this many seconds
    /// left.
    Waiting(u32),
    /// Nobody in view: taking it in a moment.
    Clear,
    /// In use. `changed` if much of the view around the person no longer
    /// looks like it.
    Taken { changed: bool },
    /// They did not step out in time. `kept` if a photo taken before still
    /// stands in.
    GaveUp { kept: bool },
}

/// Locks a mutex, carrying on if another thread panicked while holding it.
pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Holds the newest value only. Putting a new value replaces one that was
/// never taken.
pub struct Latest<T> {
    value: Mutex<Option<T>>,
    ready: Condvar,
    replaced: AtomicU64,
}

impl<T> Latest<T> {
    pub fn new() -> Self {
        Self { value: Mutex::new(None), ready: Condvar::new(), replaced: AtomicU64::new(0) }
    }

    pub fn put(&self, value: T) {
        if lock(&self.value).replace(value).is_some() {
            self.replaced.fetch_add(1, Ordering::Relaxed);
        }
        self.ready.notify_one();
    }

    /// Takes the value, waiting up to `timeout` for one.
    pub fn take(&self, timeout: Duration) -> Option<T> {
        let guard = lock(&self.value);
        let (mut guard, _) = self.ready.wait_timeout_while(guard, timeout, |v| v.is_none()).unwrap_or_else(|e| e.into_inner());
        guard.take()
    }

    /// How many values were replaced before anyone took them.
    pub fn replaced(&self) -> u64 {
        self.replaced.load(Ordering::Relaxed)
    }
}

/// What vision found in one frame.
#[derive(Default)]
pub struct Vision {
    /// The frame these results are for.
    pub seq: u64,
    /// When that frame was taken, by the camera's clock.
    pub time: f64,
    pub hands: Vec<Hand>,
    pub faces: Vec<FaceDetection>,
    pub mask: Option<PersonMask>,
    /// Time spent on this frame, in milliseconds.
    pub ms: f32,
}

/// Puts what the hands were taught into use.
fn learn(shared: &Shared, taught: Taught) {
    *lock(&shared.learned) = (!taught.is_empty()).then(|| taught.check());
    *lock(&shared.taught) = Arc::new(taught);
}

/// Carries the lesson on by one frame, and does what the window asked of it.
fn teach(shared: &Shared, lesson: &mut Option<Lesson>, vision: Option<&Vision>, fresh: bool, now: f64) {
    for ask in std::mem::take(&mut *lock(&shared.teach_asks)) {
        match ask {
            Ask::Start => *lesson = Some(Lesson::default()),
            Ask::Close => {
                *lesson = None;
                *lock(&shared.lesson) = Status::Idle;
            }
            Ask::Forget => {
                if let Err(e) = crate::teach::forget() {
                    eprintln!("hands: {e}");
                }
                learn(shared, Taught::default());
            }
        }
    }
    let Some(going) = lesson else { return };
    let hands = vision.map_or(&[][..], |v| &v.hands[..]);
    let status = match going.see(hands, fresh, now) {
        Outcome::Going(status) => status,
        Outcome::GaveUp => {
            println!("hands: gave up, no hand seen");
            *lesson = None;
            Status::GaveUp
        }
        Outcome::Learned(taught) => {
            if let Err(e) = crate::teach::keep(&taught) {
                eprintln!("hands: could not keep what was learned: {e}");
            }
            learn(shared, taught);
            println!("hands: learned, told right {:?}", lock(&shared.learned).unwrap_or_default());
            *lesson = None;
            Status::Learned
        }
    };
    *lock(&shared.lesson) = status;
}

/// The newest vision results, with a way to wait for a given frame's.
struct Board {
    latest: Mutex<Option<Arc<Vision>>>,
    ready: Condvar,
}

impl Board {
    fn publish(&self, vision: Arc<Vision>) {
        *lock(&self.latest) = Some(vision);
        self.ready.notify_all();
    }

    fn latest(&self) -> Option<Arc<Vision>> {
        lock(&self.latest).clone()
    }

    /// Waits until results for frame `seq` (or a later one) are in, or
    /// `deadline` passes, and returns the newest results.
    fn wait_for(&self, seq: u64, deadline: Instant) -> Option<Arc<Vision>> {
        let timeout = deadline.saturating_duration_since(Instant::now());
        let guard = lock(&self.latest);
        let (guard, _) = self
            .ready
            .wait_timeout_while(guard, timeout, |v| v.as_ref().is_none_or(|v| v.seq < seq))
            .unwrap_or_else(|e| e.into_inner());
        guard.clone()
    }
}

/// The frame the window should show now.
#[derive(Clone)]
pub struct Shown {
    /// Which compositor output texture holds it.
    pub slot: usize,
    pub size: (u32, u32),
    /// The vision results it was drawn with.
    pub vision: Option<Arc<Vision>>,
}

/// State the pipeline threads share with the window.
pub struct Shared {
    pub shown: Mutex<Option<Shown>>,
    /// What the app is doing, or what went wrong, for the window to show.
    pub status: Mutex<String>,
    /// Whether other apps are getting our video, or why not.
    pub virtual_camera: Mutex<String>,
    /// The last few seconds of timing, as text.
    pub summary: Mutex<String>,
    pub look: Mutex<Look>,
    /// Effect commands from the window, for the output thread.
    pub commands: Mutex<Vec<Command>>,
    /// What the effects are doing, for the window to show.
    pub effect: Mutex<String>,
    pub stage: Mutex<Stage>,
    /// Whether the transition under way brings the person back.
    pub returning: AtomicBool,
    /// Hand signs: what the user has set, and the one being held.
    pub sign_settings: Mutex<crate::signs::Settings>,
    pub sign: Mutex<crate::signs::Held>,
    /// What the signs are told from, as text.
    pub sign_seen: Mutex<String>,
    /// Hand powers: which the user has on, presses to show one, and what is
    /// going on.
    pub power_settings: Mutex<crate::powers::Settings>,
    pub power_asks: Mutex<Vec<Power>>,
    pub powers: Mutex<crate::powers::Status>,
    /// Teaching the user's hands: asks from the window, where the lesson is,
    /// what has been learned and how well each pose of it is told.
    pub teach_asks: Mutex<Vec<crate::teach::Ask>>,
    pub lesson: Mutex<crate::teach::Status>,
    pub taught: Mutex<Arc<Taught>>,
    pub learned: Mutex<Option<[Option<f32>; 5]>>,
    /// How much of the background behind the person has been seen, 0..1,
    /// or None with no one in view.
    pub backdrop: Mutex<Option<f32>>,
    /// Whether a guess stands in for background not seen yet.
    pub guessing: AtomicBool,
    /// Background photo asks from the window, for the output thread.
    pub photo_asks: Mutex<Vec<PhotoAsk>>,
    pub photo: Mutex<PhotoStatus>,
    stop: AtomicBool,
    vision_ready: AtomicBool,
}

pub struct Pipeline {
    pub shared: Arc<Shared>,
    camera: Arc<Mutex<Option<Camera>>>,
    threads: Vec<JoinHandle<()>>,
}

impl Pipeline {
    /// Starts the threads. With `dump`, program frames drawn while an effect
    /// runs are written there as BMP files, for checking how effects look.
    pub fn start(compositor: Compositor, ctx: egui::Context, models: PathBuf, dump: Option<PathBuf>, record: Option<PathBuf>, still: Option<PathBuf>) -> Self {
        let shared = Arc::new(Shared {
            shown: Mutex::new(None),
            status: Mutex::new("Opening the camera…".into()),
            virtual_camera: Mutex::new(String::new()),
            summary: Mutex::new(String::new()),
            look: Mutex::new(Look::default()),
            commands: Mutex::new(Vec::new()),
            effect: Mutex::new("Visible".into()),
            stage: Mutex::new(Stage::Shown),
            returning: AtomicBool::new(false),
            sign_settings: Mutex::default(),
            sign: Mutex::new(None),
            sign_seen: Mutex::default(),
            power_settings: Mutex::default(),
            power_asks: Mutex::new(Vec::new()),
            powers: Mutex::default(),
            teach_asks: Mutex::new(Vec::new()),
            lesson: Mutex::default(),
            taught: Mutex::default(),
            learned: Mutex::default(),
            backdrop: Mutex::new(None),
            guessing: AtomicBool::new(false),
            photo_asks: Mutex::new(Vec::new()),
            photo: Mutex::new(PhotoStatus::None),
            stop: AtomicBool::new(false),
            vision_ready: AtomicBool::new(false),
        });
        learn(&shared, crate::teach::load());
        let vision_in = Arc::new(Latest::<Arc<Frame>>::new());
        // Each frame with when it arrived and how old it was then, in ms.
        let output_in = Arc::new(Latest::<(Arc<Frame>, Instant, f32)>::new());
        let board = Arc::new(Board { latest: Mutex::new(None), ready: Condvar::new() });
        let camera = Arc::new(Mutex::new(None));

        let mut threads = Vec::new();
        let filler = Filler::start(models.clone());
        threads.push(spawn("kawarimi-vision", {
            let (shared, vision_in, board) = (shared.clone(), vision_in.clone(), board.clone());
            move || vision_thread(&shared, &vision_in, &board, models)
        }));
        threads.push(spawn("kawarimi-output", {
            let (shared, vision_in, output_in, board) = (shared.clone(), vision_in.clone(), output_in.clone(), board.clone());
            // A test picture must never reach a call, unless a test of the
            // camera itself asks for that.
            let live = still.is_none() || std::env::var_os("KAWARIMI_STILL_TO_CAMERA").is_some();
            move || output_thread(&shared, compositor, filler, &vision_in, &output_in, &board, &ctx, dump, record, live)
        }));
        // Opening the camera may wait for the user to answer the permission
        // prompt, so it gets its own thread.
        threads.push(spawn("kawarimi-camera-open", {
            let (shared, camera) = (shared.clone(), camera.clone());
            move || {
                let on_frame = move |frame: Arc<Frame>| {
                    let age = (kawarimi_camera::now() - frame.time) as f32 * 1000.0;
                    vision_in.put(frame.clone());
                    output_in.put((frame, Instant::now(), age));
                };
                if let Some(path) = still {
                    feed_still(&shared, &path, on_frame);
                    return;
                }
                match Camera::open(kawarimi_camera::Config::default(), on_frame) {
                    Ok(cam) => {
                        println!("camera: {}", cam.name());
                        let mut status = lock(&shared.status);
                        if status.starts_with("Opening") {
                            *status = format!("Camera: {}", cam.name());
                        }
                        drop(status);
                        if shared.stop.load(Ordering::Relaxed) {
                            return; // the app closed while the camera opened
                        }
                        *lock(&camera) = Some(cam);
                    }
                    Err(e) => {
                        eprintln!("camera: {e}");
                        *lock(&shared.status) = format!("Camera: {e}");
                    }
                }
            }
        }));
        Self { shared, camera, threads }
    }

    /// Stops the camera and waits for the pipeline threads to finish.
    pub fn stop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        lock(&self.camera).take();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        self.stop();
    }
}

fn spawn(name: &str, f: impl FnOnce() + Send + 'static) -> JoinHandle<()> {
    std::thread::Builder::new().name(name.into()).spawn(f).expect("spawn thread")
}

fn frame_view(frame: &Frame) -> Option<ImageView<'_>> {
    ImageView::packed(&frame.data, frame.width, frame.height, PixelFormat::Bgra8).ok()
}

/// The size of the blank frame models warm up on.
const WARM_UP: (u32, u32) = (crate::WIDTH, crate::HEIGHT);

/// A model on its own thread: send it frames, then collect its results in
/// the same order.
/// The person model for this computer, and what steadies its masks.
/// For testing: KAWARIMI_MASK=fine|small|light picks the model.
pub(crate) fn mask_maker(paths: &ModelPaths, opts: &ModelOptions) -> kawarimi_vision::Result<(PersonSegmenter, MaskSmoother)> {
    let made = match mask_asked() {
        Some(model) => PersonSegmenter::with(paths, opts, model)?,
        None => PersonSegmenter::new(paths, opts)?,
    };
    println!("person mask: {:?}", made.model());
    Ok((made, MaskSmoother::default()))
}

pub(crate) fn mask_asked() -> Option<MaskModel> {
    match std::env::var("KAWARIMI_MASK").as_deref() {
        Ok("fine") => Some(MaskModel::Fine),
        Ok("small") => Some(MaskModel::Small),
        Ok("light") => Some(MaskModel::Light),
        _ => None,
    }
}

struct Worker<T> {
    frames: Option<mpsc::Sender<Arc<Frame>>>,
    results: mpsc::Receiver<(T, f32)>,
    loaded: mpsc::Receiver<Result<(), String>>,
    thread: Option<JoinHandle<()>>,
}

impl<T: Send + 'static> Worker<T> {
    /// Starts a thread that loads a model with `load`, then runs `run` on
    /// each frame it is sent. Returns at once; see [`Self::wait_loaded`].
    fn start<M>(
        name: &str,
        load: impl FnOnce() -> kawarimi_vision::Result<M> + Send + 'static,
        mut run: impl FnMut(&mut M, &ImageView<'_>) -> T + Send + 'static,
    ) -> Self {
        let (frames, frames_rx) = mpsc::channel::<Arc<Frame>>();
        let (results_tx, results) = mpsc::channel();
        let (loaded_tx, loaded) = mpsc::channel();
        let thread = spawn(name, move || {
            crate::platform::set_urgency(crate::platform::Urgency::Now);
            let mut model = match load() {
                Ok(mut m) => {
                    // The first runs of a model are slow while it is set up;
                    // do them now, not on live frames.
                    let blank = vec![0u8; WARM_UP.0 as usize * WARM_UP.1 as usize * 4];
                    if let Ok(img) = ImageView::packed(&blank, WARM_UP.0, WARM_UP.1, PixelFormat::Bgra8) {
                        for _ in 0..2 {
                            run(&mut m, &img);
                        }
                    }
                    let _ = loaded_tx.send(Ok(()));
                    m
                }
                Err(e) => {
                    let _ = loaded_tx.send(Err(e.to_string()));
                    return;
                }
            };
            for frame in frames_rx {
                let Some(img) = frame_view(&frame) else { continue };
                let t = Instant::now();
                let out = run(&mut model, &img);
                if results_tx.send((out, t.elapsed().as_secs_f32() * 1000.0)).is_err() {
                    break;
                }
            }
        });
        Self { frames: Some(frames), results, loaded, thread: Some(thread) }
    }

    fn wait_loaded(&self) -> Result<(), String> {
        self.loaded.recv().unwrap_or_else(|_| Err("its thread stopped".into()))
    }

    fn send(&self, frame: Arc<Frame>) {
        if let Some(frames) = &self.frames {
            let _ = frames.send(frame);
        }
    }

    /// The next result and the ms it took, waiting for it.
    fn recv(&self) -> Option<(T, f32)> {
        self.results.recv().ok()
    }

    /// The next result if it is ready.
    fn try_recv(&self) -> Option<(T, f32)> {
        self.results.try_recv().ok()
    }
}

impl<T> Drop for Worker<T> {
    fn drop(&mut self) {
        self.frames.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn log_err<T: Default>(what: &str, r: kawarimi_vision::Result<T>) -> T {
    r.unwrap_or_else(|e| {
        eprintln!("{what}: {e}");
        T::default()
    })
}

fn vision_thread(shared: &Shared, frames: &Latest<Arc<Frame>>, board: &Board, models: PathBuf) {
    crate::platform::set_urgency(crate::platform::Urgency::Now);
    let paths = ModelPaths::in_dir(&models);
    let mut opts = ModelOptions::default();
    // For testing: KAWARIMI_ACCEL=cpu|coreml|auto picks where models run.
    match std::env::var("KAWARIMI_ACCEL").as_deref() {
        Ok("cpu") => opts.accelerator = Accelerator::Cpu,
        Ok("coreml") => opts.accelerator = Accelerator::CoreMl,
        _ => {}
    }
    println!("models: {:?}", opts.accelerator);
    let started = Instant::now();
    *lock(&shared.status) = "Loading models…".into();

    // Each model runs on its own thread so they work side by side. Palm
    // detection, the slowest, only looks for new hands: the tracker uses its
    // results a frame or two later, so no frame waits for it.
    let masks = Worker::start("kawarimi-mask", { let (p, o) = (paths.clone(), opts.clone()); move || mask_maker(&p, &o) }, |(m, steady), img| {
        let mut mask = m.segment(img).map_err(|e| eprintln!("segmentation: {e}")).ok()?;
        steady.smooth(&mut mask);
        Some(mask)
    });
    let faces = Worker::start("kawarimi-face", { let (p, o) = (paths.clone(), opts.clone()); move || FaceDetector::new(&p, &o) }, |m, img| {
        log_err("face detection", m.detect(img))
    });
    // The part of the frame the next palm search looks at; all of it if none.
    let zoom: Arc<Mutex<Option<Region>>> = Arc::default();
    let palms = Worker::start("kawarimi-palms", { let (p, o) = (paths.clone(), opts.clone()); move || PalmDetector::new(&p, &o) }, {
        let zoom = zoom.clone();
        move |m, img| {
            let part = *lock(&zoom);
            log_err("palm detection", match part {
                Some(part) => m.detect_in(img, part),
                None => m.detect(img),
            })
        }
    });
    let tracker = HandTracker::without_palms(&paths, &opts, HandOptions::default()).map_err(|e| e.to_string());
    let loaded = [("person mask", masks.wait_loaded()), ("face", faces.wait_loaded()), ("palm", palms.wait_loaded())];
    let mut tracker = match tracker {
        Ok(t) => t,
        Err(e) => return fail(shared, &format!("Could not load the hand model from {}: {e}", models.display())),
    };
    {
        let blank = vec![0u8; WARM_UP.0 as usize * WARM_UP.1 as usize * 4];
        if let Ok(img) = ImageView::packed(&blank, WARM_UP.0, WARM_UP.1, PixelFormat::Bgra8) {
            let roi = kawarimi_vision::RotatedRect { cx: WARM_UP.0 as f32 / 2.0, cy: WARM_UP.1 as f32 / 2.0, width: 300.0, height: 300.0, angle: 0.0 };
            for _ in 0..2 {
                let _ = tracker.landmarks_in(&img, &roi);
            }
        }
    }
    if let Some((what, Err(e))) = loaded.iter().find(|(_, r)| r.is_err()) {
        return fail(shared, &format!("Could not load the {what} model from {}: {e}", models.display()));
    }
    println!("models loaded in {:.2} s", started.elapsed().as_secs_f64());
    {
        let mut status = lock(&shared.status);
        if status.starts_with("Loading") {
            *status = "Ready".into();
        }
    }
    shared.vision_ready.store(true, Ordering::Release);

    // Per-part timings, printed every few seconds.
    let mut parts: [Vec<f32>; 8] = Default::default();
    let mut parts_since = Instant::now();
    let mut outcomes_before = tracker.palm_outcomes();
    let mut palms_busy = false;
    let mut finder = HeadFinder::default();
    let mut head: Option<HeadBox> = None;
    let mut search = 0u32;
    let mut steady = FaceSmoother::default();
    let mut sides = Sides::default();
    while !shared.stop.load(Ordering::Relaxed) {
        let Some(frame) = frames.take(Duration::from_millis(200)) else { continue };
        let Some(img) = frame_view(&frame) else { continue };
        let age = (kawarimi_camera::now() - frame.time) as f32 * 1000.0;
        let t = Instant::now();
        masks.send(frame.clone());
        faces.send(frame.clone());

        let mut found_palms = Vec::new();
        if palms_busy && let Some((found, ms)) = palms.try_recv() {
            parts[6].push(found.len() as f32);
            found_palms = found;
            palms_busy = false;
            parts[5].push(ms);
        }
        if !palms_busy && tracker.take_palm_turn() {
            // Every other search looks closer, where small hands show large
            // enough to be found.
            let size = (frame.width, frame.height);
            *lock(&zoom) = search_part(search, size, head.and_then(|h| h.around(size)));
            search = search.wrapping_add(1);
            palms.send(frame.clone());
            palms_busy = true;
        }
        let mut hands = log_err("hand tracking", tracker.track_with(&img, frame.time, &found_palms));
        let hands_ms = t.elapsed().as_secs_f32() * 1000.0;

        let (Some((mask, mask_ms)), Some((mut faces_found, face_ms))) = (masks.recv(), faces.recv()) else {
            return fail(shared, "A vision thread stopped.");
        };
        let ms = t.elapsed().as_secs_f32() * 1000.0;
        steady.smooth(&mut faces_found, frame.time);
        sides.settle(&mut hands, &faces_found);
        // After the sides, which the way a palm faces is told from.
        let taught = lock(&shared.taught).clone();
        if !taught.is_empty() {
            for hand in &mut hands {
                hand.taught = taught.read(&kawarimi_vision::Look::of(hand));
            }
        }
        head = finder.find(&faces_found, mask.as_ref(), (frame.width, frame.height), frame.time);
        parts[7].push(hands.len() as f32);
        board.publish(Arc::new(Vision { seq: frame.seq, time: frame.time, hands, faces: faces_found, mask, ms }));

        for (v, x) in parts.iter_mut().zip([age, hands_ms, mask_ms, face_ms, ms]) {
            v.push(x);
        }
        if parts_since.elapsed() >= Duration::from_secs(5) {
            let [age, h, m, f, all, p, found, count] = &parts;
            let tracked = count.iter().filter(|&&c| c > 0.0).count();
            let outcomes = tracker.palm_outcomes();
            let (known, accepted, rejected) = (
                outcomes.known - outcomes_before.known,
                outcomes.accepted - outcomes_before.accepted,
                outcomes.rejected - outcomes_before.rejected,
            );
            outcomes_before = outcomes;
            println!(
                "   vision parts ms: frame age at start {} | hands {} | mask {} | face {} | all {} | palms (off frame) {}\n   \
                 hands tracked in {tracked} of {} frames (most {}) | palm searches {}, palms found {} \
                 ({known} already tracked, {accepted} new hands, {rejected} not hands)",
                spread(age),
                spread(h),
                spread(m),
                spread(f),
                spread(all),
                spread(p),
                count.len(),
                count.iter().fold(0.0f32, |a, &b| a.max(b)),
                found.len(),
                found.iter().sum::<f32>()
            );
            parts = Default::default();
            parts_since = Instant::now();
        }
    }
}

fn fail(shared: &Shared, message: &str) {
    eprintln!("{message}");
    *lock(&shared.status) = message.into();
}

#[allow(clippy::too_many_arguments)]
fn output_thread(
    shared: &Shared,
    mut compositor: Compositor,
    mut filler: Filler,
    vision_in: &Latest<Arc<Frame>>,
    frames: &Latest<(Arc<Frame>, Instant, f32)>,
    board: &Board,
    ctx: &egui::Context,
    dump: Option<PathBuf>,
    record: Option<PathBuf>,
    live: bool,
) {
    crate::platform::set_urgency(crate::platform::Urgency::Now);
    let mut stats = Stats::new();
    let mut out = VirtualOut::new(crate::WIDTH, crate::HEIGHT);
    let mut effects = Effects::new();
    let mut signs = crate::signs::Signs::default();
    let mut powers = Powers::default();
    let mut lesson: Option<Lesson> = None;
    let mut backdrop = Backdrop::new();
    let mut guess = Guessing::default();
    let mut dumper = dump.map(Dumper::start);
    let mut recorder = record.map(|path| match Recorder::start(&path, false) {
        Ok(r) => {
            println!("recording to {}", std::path::absolute(&path).unwrap_or(path).display());
            r
        }
        // Going on would look like recording.
        Err(e) => {
            eprintln!("could not record to {}: {e}", path.display());
            std::process::exit(1);
        }
    });
    let mut checked_program = false;
    let started = Instant::now();
    while !shared.stop.load(Ordering::Relaxed) {
        if let Some(status) = out.take_status() {
            *lock(&shared.virtual_camera) = status;
        }
        let Some((frame, arrived, arrival_age)) = frames.take(Duration::from_millis(200)) else { continue };
        let vision = if shared.vision_ready.load(Ordering::Acquire) { board.wait_for(frame.seq, arrived + VISION_BUDGET) } else { board.latest() };
        let fresh = vision.as_ref().is_some_and(|v| v.seq == frame.seq);
        let mask = vision.as_ref().and_then(|v| v.mask.as_ref());
        let aspect = crate::WIDTH as f32 / crate::HEIGHT as f32;

        // Effects run on the camera's clock, so they move by exactly one
        // frame's time each frame, however late the frame is drawn.
        let mut commands = std::mem::take(&mut *lock(&shared.commands));
        let set = *lock(&shared.sign_settings);
        teach(shared, &mut lesson, vision.as_deref(), fresh, frame.time);
        // Hands held up for a lesson are not signs or powers.
        let teaching = lesson.is_some();
        let sign = match &vision {
            Some(v) if set.on && !teaching => {
                let seen = v.mask.as_ref().map(|m| (m, (frame.width, frame.height)));
                signs.see(&v.hands, &v.faces, seen, frame.time, set.hold)
            }
            _ => None,
        };
        // A sign held while an effect runs is spent, not kept for after it.
        if let Some(kind) = sign.filter(|_| !effects.is_busy()) {
            println!("effect: hand sign for {}", kind.name());
            commands.push(Command::Toggle(kind));
        }
        if let Some(v) = &vision {
            *lock(&shared.sign_seen) = signs.describe(&v.hands);
        }
        let held = if set.on && !effects.is_busy() { signs.held(frame.time, set.hold) } else { None };
        *lock(&shared.sign) = held;
        for &command in &commands {
            let faces = vision.as_ref().map_or(&[][..], |v| &v.faces[..]);
            let moment = Moment { mask, faces, frame_size: (frame.width, frame.height), aspect };
            let inside = mask.map_or(0, |m| m.data.iter().filter(|&&v| v > 0.5).count());
            let seen = mask.and_then(|m| backdrop.seen_behind(m)).map_or("-".into(), |s| format!("{:.0}%", s * 100.0));
            let [r, g, b] = compositor.fill_gain();
            println!(
                "effect: {command:?} at {:.2} s: person covers {inside} mask pixels, {} face(s), background behind seen {seen} ({} dark frame(s) skipped), guess gain {r:.2},{g:.2},{b:.2}, {:.0}% of the wall around changed",
                started.elapsed().as_secs_f64(),
                faces.len(),
                compositor.dark_frames(),
                compositor.fill_odd() * 100.0
            );
            if command == Command::Toggle(Kind::Sweep) && set.sound && !effects.is_busy() {
                crate::sound::teleport();
            }
            effects.command(command, frame.time, &moment);
        }
        // Effects that follow the person keep up with them.
        if effects.is_busy() {
            let faces = vision.as_ref().map_or(&[][..], |v| &v.faces[..]);
            effects.follow(&Moment { mask, faces, frame_size: (frame.width, frame.height), aspect });
        }
        let mut scene = effects.scene(frame.time);
        let shown = effects.stage() == Stage::Shown;
        for power in std::mem::take(&mut *lock(&shared.power_asks)) {
            if shown {
                println!("power: showing {} at {:.2} s", power.name(), started.elapsed().as_secs_f64());
                powers.demo(power, frame.time);
            }
        }
        // Where the hands are in this frame, as what is drawn on them must be.
        let hands: Vec<Hand> = vision.iter().flat_map(|v| v.hands.iter().map(|h| h.caught_up((frame.time - v.time) as f32))).collect();
        let power_set = *lock(&shared.power_settings);
        if let Some(v) = vision.as_ref().filter(|v| !v.faces.is_empty()) {
            powers.face(v.time);
        }
        // A hand making a sign is not starting a power.
        let drawn = powers.update(&hands, mask, frame.time, power_set, (frame.width, frame.height), aspect, !shown || held.is_some() || teaching);
        scene.sprites.extend(drawn.sprites);
        scene.fingers = drawn.fingers;
        scene.aura = drawn.aura;
        scene.flash = scene.flash.max(drawn.flash);
        if drawn.view != Default::default() {
            scene.view = drawn.view;
        }
        let status = powers.status();
        if status.going != lock(&shared.powers).going {
            let going: Vec<&str> = Power::ALL.into_iter().zip(status.going).filter(|&(_, on)| on).map(|(p, _)| p.name()).collect();
            println!("power: {} at {:.2} s", if going.is_empty() { "none".into() } else { going.join(", ") }, started.elapsed().as_secs_f64());
        }
        *lock(&shared.powers) = status;
        let status = effects.status();
        if *lock(&shared.effect) != status {
            println!("effect: {status} at {:.2} s", started.elapsed().as_secs_f64());
            *lock(&shared.effect) = status;
        }

        *lock(&shared.stage) = effects.stage();
        shared.returning.store(effects.is_returning(), Ordering::Relaxed);
        let mut look = *lock(&shared.look);
        look.time = Look::clock(started.elapsed().as_secs_f64());
        look.self_view = effects.shows_background();
        let wants = live && out.wants_frame();
        let powering = powers.status().going.contains(&true);
        let dumping = dumper.as_mut().is_some_and(|d| d.wants(effects.is_busy(), effects.shows_background()) | d.wants_power(powering));
        let capture = wants || dumping || recorder.is_some();
        let mut program = Vec::new();
        let slot = compositor.render(&frame, mask, fresh, look, &scene, capture);
        let latency = (kawarimi_camera::now() - frame.time) * 1000.0;
        *lock(&shared.shown) = Some(Shown { slot, size: (frame.width, frame.height), vision: vision.clone() });
        ctx.request_repaint();

        // The window is updated; now wait for the GPU and hand the frame on.
        if capture {
            let t = Instant::now();
            let sent = compositor.read_program(|bgra, stride| {
                // With no effect on, the program should be the camera frame.
                if mask.is_some() && !checked_program && scene.dissolve.is_none() && scene.sweep.is_none() && scene.sprites.is_empty() && scene.aura == 0.0 {
                    checked_program = true;
                    check_program(&frame, bgra, stride);
                }
                if recorder.is_some() {
                    program = crate::record::sample(bgra, stride, crate::WIDTH as usize, crate::HEIGHT as usize);
                }
                if wants {
                    out.send(bgra, stride);
                }
                if dumping && let Some(d) = &mut dumper {
                    d.write(bgra, stride, frame.width, frame.height, &effects.status());
                }
            });
            if wants {
                match sent {
                    Some(()) => out.sent_in(t.elapsed().as_secs_f32() * 1000.0),
                    None => out.lost_frame(),
                }
            }
        }

        let counters = (vision_in.replaced(), frames.replaced());
        stats.frame(Instant::now(), arrival_age, latency as f32, vision.as_ref().filter(|_| fresh).map(|v| v.ms), fresh, counters);
        if let Some(mut line) = stats.report(counters) {
            line += &out.report();
            if guess.shown {
                let [r, g, b] = compositor.fill_gain();
                line += &format!(" | guess gain {r:.2},{g:.2},{b:.2}, {:.0}% changed", compositor.fill_odd() * 100.0);
            }
            println!("{line}");
            *lock(&shared.summary) = line;
        }

        // Off the frame's path: it has been handed on and timed already.
        // Counted as the plate learned, so a black frame is skipped by both.
        if compositor.started_over() {
            println!("background: started over at {:.2} s, the picture is much brighter ({:.0} of 255)", started.elapsed().as_secs_f64(), compositor.brightness());
            backdrop = Backdrop::new();
            guess.start_over();
        }
        if compositor.learned() && let Some(mask) = mask {
            backdrop.learn(mask, aspect);
            let seen = backdrop.seen_behind(mask);
            *lock(&shared.backdrop) = seen;
            guess.see(seen);
        }
        let view = View {
            learned: compositor.learned(),
            person: mask.map_or(0.0, |m| m.data.iter().filter(|&&v| v > 0.5).count() as f32 / m.data.len().max(1) as f32),
            faces: vision.as_ref().map_or(0, |v| v.faces.len()),
            brightness: compositor.brightness(),
        };
        let asks = std::mem::take(&mut *lock(&shared.photo_asks));
        let on_show = effects.shows_background();
        guess.step(&mut compositor, &mut filler, on_show, started, frame.time, view, &asks, dumper.as_mut());
        if let Some(r) = &mut recorder {
            r.push(Entry {
                frame: frame.clone(),
                mask: mask.map(|m| PersonMask { width: m.width, height: m.height, data: m.data.clone() }),
                faces: vision.as_ref().map_or_else(Vec::new, |v| v.faces.clone()),
                fresh,
                commands,
                asks,
                program,
            });
        }
        shared.guessing.store(guess.shown && guess.photo == Photo::None, Ordering::Relaxed);
        let status = guess.status;
        let mut shown_status = lock(&shared.photo);
        if *shown_status != status {
            *shown_status = status;
            drop(shown_status);
            ctx.request_repaint();
        }
    }
    let total = out.counts();
    println!("{} | vcam sent {} dropped {}", stats.total((vision_in.replaced(), frames.replaced())), total.sent, total.dropped);
}

/// Gives out the picture in `path` as camera frames, 30 a second, until the
/// app closes (testing only).
fn feed_still(shared: &Shared, path: &std::path::Path, on_frame: impl Fn(Arc<Frame>)) {
    let data = match crate::offline::still(path) {
        Ok(data) => data,
        Err(e) => {
            eprintln!("still: {e}");
            *lock(&shared.status) = format!("Camera: {e}");
            return;
        }
    };
    *lock(&shared.status) = "Camera: a still picture".into();
    for seq in 0.. {
        if shared.stop.load(Ordering::Relaxed) {
            return;
        }
        on_frame(Arc::new(Frame::new(crate::WIDTH, crate::HEIGHT, data.clone(), kawarimi_camera::now(), seq)));
        std::thread::sleep(Duration::from_millis(33));
    }
}

/// What a plate copy is for.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Copying {
    Guess,
    Photo,
}

/// Where the background photo is.
#[derive(Clone, Debug, Default, PartialEq)]
enum Photo {
    #[default]
    None,
    /// Waiting for the person to leave and the plate to learn the view;
    /// `again` if a photo taken before stands in meanwhile.
    Capturing { capture: Capture, again: bool },
    /// The plate is to be copied for it; `again` as for `Capturing`.
    Taking { again: bool },
    /// It stands in for the background, or will once the effect showing
    /// the background ends: guesses are not needed.
    Taken,
}

/// When to guess the background no one has seen, and when to show the guess
/// or the background photo.
#[derive(Default)]
pub(crate) struct Guessing {
    /// Fresh-mask frames the plate has learned from.
    learned: u32,
    /// Share of the background behind the person seen, if anyone is there.
    seen: Option<f32>,
    /// Fresh-mask frames in a row with all of it seen, or nobody there.
    all_seen: u32,
    /// When the last guess was asked for, and how much had been seen then.
    asked: Option<(Instant, f32)>,
    /// A guess or photo waiting for the effect showing the background to end.
    held: Option<Fill>,
    /// Whether a guess or photo is shown.
    shown: bool,
    failed: bool,
    /// What the plate copy asked for and not yet taken is for.
    copying: Option<Copying>,
    photo: Photo,
    pub(crate) status: PhotoStatus,
    /// How much of the view around the person has looked unlike the
    /// photo lately, beyond the light.
    changed: f32,
    /// When the last capture was given up, on the camera's clock.
    gave_up_at: Option<f64>,
}

impl Photo {
    /// Whether a photo taken before stands in.
    fn again(&self) -> bool {
        matches!(self, Photo::Taken | Photo::Capturing { again: true, .. } | Photo::Taking { again: true })
    }
}

/// Seconds the window says a capture was given up.
const SAY_GAVE_UP: f64 = 10.0;

impl Guessing {
    /// Notes that the plate has forgotten what it had learned: the next guess
    /// is due as soon as it has learned enough again.
    fn start_over(&mut self) {
        self.learned = 0;
        self.all_seen = 0;
        self.asked = None;
    }

    /// Notes what the plate has seen after a fresh mask.
    fn see(&mut self, seen: Option<f32>) {
        self.learned += 1;
        self.seen = seen;
        self.all_seen = if seen.is_some_and(|s| s < ALL_SEEN) { 0 } else { self.all_seen + 1 };
    }

    /// Does what is due after a frame drawn at `now` on the camera's clock.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step(&mut self, compositor: &mut Compositor, filler: &mut Filler, on_show: bool, started: Instant, now: f64, view: View, asks: &[PhotoAsk], mut dumper: Option<&mut Dumper>) {
        let at = started.elapsed().as_secs_f64();
        for ask in asks {
            match ask {
                PhotoAsk::Take => {
                    println!("background photo: asked for at {at:.2} s");
                    let again = self.photo.again();
                    self.photo = Photo::Capturing { capture: Capture::new(now), again };
                }
                PhotoAsk::Forget => {
                    println!("background photo: forgotten at {at:.2} s");
                    if self.photo.again() {
                        self.held = None;
                        if self.shown {
                            compositor.clear_fill();
                            self.shown = false;
                        }
                    }
                    self.photo = Photo::None;
                    self.status = PhotoStatus::None;
                    self.asked = None;
                }
            }
        }

        if let Some(plate) = compositor.take_plate() {
            match (self.copying.take(), &self.photo) {
                (Some(Copying::Photo), Photo::Taking { .. }) => {
                    let photo = crate::fill::photo(&plate);
                    println!("background photo: taken at {at:.2} s, {:.1}% of it not seen", photo.guessed * 100.0);
                    if let Some(d) = dumper.as_deref_mut() {
                        let bgra: Vec<u8> = photo.rgba.as_chunks::<4>().0.iter().flat_map(|c| [c[2], c[1], c[0], 255]).collect();
                        d.write_named("photo", &bgra, photo.width as usize * 4, photo.width, photo.height);
                    }
                    self.held = Some(photo);
                    self.photo = Photo::Taken;
                    self.changed = 0.0;
                }
                (Some(Copying::Guess), Photo::None) => filler.send(plate),
                // Asked for before a photo was, or forgotten.
                _ => self.asked = None,
            }
        } else if self.copying.is_some() && !compositor.copying_plate() {
            eprintln!("plate copy for the {:?} failed", self.copying);
            self.copying = None;
        }
        match filler.take() {
            Some(Ok(Some(_))) if !matches!(self.photo, Photo::None | Photo::Capturing { again: false, .. }) => {
                self.asked = None;
                println!("background guess: not used, the background photo stands in");
            }
            Some(Ok(Some(fill))) => {
                let [r, g, b] = fill.pin.light().map(crate::fill::srgb_byte);
                let [mr, mg, mb] = fill.matched;
                println!("background guess: {:.1}% of the picture guessed in {:.0} ms, made when the background averaged {r},{g},{b}, its colours matched to the edge by {mr:.3},{mg:.3},{mb:.3}", fill.guessed * 100.0, fill.ms);
                if let Some(d) = dumper {
                    let bgra: Vec<u8> = fill.rgba.as_chunks::<4>().0.iter().flat_map(|c| [c[2], c[1], c[0], 255]).collect();
                    d.write_named("guess", &bgra, fill.width as usize * 4, fill.width, fill.height);
                    let alpha: Vec<u8> = fill.rgba.as_chunks::<4>().0.iter().flat_map(|c| [c[3], c[3], c[3], 255]).collect();
                    d.write_named("guess-alpha", &alpha, fill.width as usize * 4, fill.width, fill.height);
                    let plate: Vec<u8> = fill.plate.as_chunks::<3>().0.iter().flat_map(|c| [c[2], c[1], c[0], 255]).collect();
                    d.write_named("guess-plate", &plate, fill.width as usize * 4, fill.width, fill.height);
                }
                self.held = Some(fill);
            }
            Some(Ok(None)) | None => {}
            Some(Err(e)) => {
                eprintln!("background guess: {e}");
                self.failed = true;
            }
        }

        if let Photo::Capturing { capture, again } = &mut self.photo {
            let again = *again;
            let step = capture.see(now, view);
            // Read before the report starts the next second's count.
            let summary = capture.summary();
            if let Some(line) = capture.report(now) {
                println!("background photo: at {at:.2} s, {line}");
            }
            match step {
                Step::Waiting { left } => self.status = PhotoStatus::Waiting(left.ceil() as u32),
                Step::Clear => self.status = PhotoStatus::Clear,
                Step::Take => {
                    println!("background photo: nobody in view, taking it at {at:.2} s");
                    self.photo = Photo::Taking { again };
                }
                Step::GiveUp => {
                    println!("background photo: nobody stepped out of view, given up at {at:.2} s: {summary}");
                    self.gave_up_at = Some(now);
                    // Any photo taken before still stands in.
                    self.photo = if again { Photo::Taken } else { Photo::None };
                    self.status = PhotoStatus::GaveUp { kept: again };
                }
            }
        }
        if matches!(self.photo, Photo::Taking { .. }) && self.copying.is_none() {
            compositor.copy_plate();
            self.copying = Some(Copying::Photo);
        }
        if self.gave_up_at.is_some_and(|t| now - t >= SAY_GAVE_UP) {
            self.gave_up_at = None;
            if matches!(self.status, PhotoStatus::GaveUp { .. }) {
                self.status = PhotoStatus::None;
            }
        }
        if self.photo == Photo::Taken {
            self.changed += (compositor.fill_odd() - self.changed) * 0.05;
            let changed = self.changed > PHOTO_CHANGED;
            // A retake given up on says so for a while, or until the view
            // changes.
            if !matches!(self.status, PhotoStatus::GaveUp { .. }) || changed {
                self.status = PhotoStatus::Taken { changed };
            }
        }

        // Once the plate has seen it all, it knows better than the guess;
        // never better than the photo, though, which also knows the light.
        if self.all_seen >= DROP_GUESS_AFTER && !on_show && self.photo == Photo::None {
            if self.shown {
                compositor.clear_fill();
                self.shown = false;
            }
            self.held = None;
            self.asked = None;
        }
        // Swapping guesses while the background shows in the person's place
        // would jump; the first guess is better than none, though.
        if (!on_show || !self.shown)
            && let Some(fill) = self.held.take()
        {
            compositor.set_fill(&fill);
            self.shown = true;
        }
        if self.photo != Photo::None {
            return;
        }
        let Some(seen) = self.seen.filter(|&s| s < ALL_SEEN) else {
            return;
        };
        let drifted = self.shown && compositor.fill_gain().iter().any(|g| (g - 1.0).abs() >= GUESS_DRIFT);
        let due = self.asked.is_none_or(|(at, seen_then)| {
            let age = at.elapsed();
            age >= GUESS_ANYWAY || (age >= GUESS_EVERY && ((seen - seen_then).abs() >= GUESS_MOVED || drifted))
        });
        if !self.failed && self.learned >= GUESS_AFTER && due && !filler.busy() && self.held.is_none() && self.copying.is_none() {
            let [r, g, b] = compositor.fill_gain();
            println!("background guess: asked for at {at:.2} s, the last one's gain {r:.2},{g:.2},{b:.2}");
            compositor.copy_plate();
            self.copying = Some(Copying::Guess);
            self.asked = Some((Instant::now(), seen));
        }
    }
}

/// A BMP file of a BGRA picture with `stride` bytes between rows.
pub fn bmp(bgra: &[u8], stride: usize, width: u32, height: u32) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let row = (w * 3).div_ceil(4) * 4;
    let mut out = Vec::with_capacity(54 + row * h);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&((54 + row * h) as u32).to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(w as i32).to_le_bytes());
    out.extend_from_slice(&(h as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&[0; 24]);
    // Rows go bottom up, each padded to 4 bytes.
    for y in (0..h).rev() {
        for px in bgra[y * stride..][..w * 4].as_chunks::<4>().0 {
            out.extend_from_slice(&px[..3]);
        }
        out.resize(out.len() + row - w * 3, 0);
    }
    out
}

/// Writes program frames to a folder as BMP files on its own thread, for
/// checking how effects look (testing only).
pub(crate) struct Dumper {
    dir: PathBuf,
    count: u32,
    tx: mpsc::Sender<(PathBuf, Vec<u8>)>,
    /// One frame after an effect ends, to see it settle.
    was_busy: bool,
    /// When the last frame was written while the person is gone: one a
    /// second then.
    gone_at: Option<Instant>,
    /// When the last frame was written while a hand power goes.
    power_at: Option<Instant>,
}

impl Dumper {
    fn start(dir: PathBuf) -> Self {
        let _ = std::fs::create_dir_all(&dir);
        let (tx, rx) = mpsc::channel::<(PathBuf, Vec<u8>)>();
        spawn("kawarimi-dump", move || {
            for (path, bytes) in rx {
                if let Err(e) = std::fs::write(&path, bytes) {
                    eprintln!("dump {}: {e}", path.display());
                }
            }
        });
        Self { dir, count: 0, tx, was_busy: false, gone_at: None, power_at: None }
    }

    /// Whether to write this frame: every one while an effect moves, and
    /// one a second while the background shows in the person's place.
    fn wants(&mut self, busy: bool, on_show: bool) -> bool {
        let mut wants = busy || self.was_busy;
        self.was_busy = busy;
        if on_show && !busy && self.gone_at.is_none_or(|at| at.elapsed() >= Duration::from_secs(1)) {
            wants = true;
        }
        if wants && on_show {
            self.gone_at = Some(Instant::now());
        }
        if !on_show {
            self.gone_at = None;
        }
        wants
    }

    /// Whether to write this frame for a hand power: two a second.
    fn wants_power(&mut self, going: bool) -> bool {
        let wants = going && self.power_at.is_none_or(|at| at.elapsed() >= Duration::from_millis(500));
        if wants {
            self.power_at = Some(Instant::now());
        }
        wants
    }

    /// Writes a picture that is not a program frame, numbered in with them.
    fn write_named(&mut self, name: &str, bgra: &[u8], stride: usize, width: u32, height: u32) {
        let path = self.dir.join(format!("{:04}-{name}.bmp", self.count));
        self.count += 1;
        let _ = self.tx.send((path, bmp(bgra, stride, width, height)));
    }

    fn write(&mut self, bgra: &[u8], stride: usize, width: u32, height: u32, status: &str) {
        let bmp = bmp(bgra, stride, width, height);
        let tag: String = status.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' }).collect();
        let path = self.dir.join(format!("{:04}-{}.bmp", self.count, tag.trim_matches('-')));
        self.count += 1;
        let _ = self.tx.send((path, bmp));
    }
}

/// Prints how far the program picture is from the camera frame it came from.
/// With no effects on they should match to within rounding.
fn check_program(frame: &Frame, bgra: &[u8], stride: usize) {
    if (frame.width, frame.height) != (crate::WIDTH, crate::HEIGHT) {
        println!("program check skipped: camera is {}x{}", frame.width, frame.height);
        return;
    }
    let row = frame.width as usize * 4;
    let mut worst = 0u8;
    for y in 0..frame.height as usize {
        let ours = &bgra[y * stride..][..row];
        let theirs = &frame.data[y * frame.stride()..][..row];
        for (a, b) in ours.iter().zip(theirs) {
            worst = worst.max(a.abs_diff(*b));
        }
    }
    println!("program check: largest difference from the camera frame is {worst} of 255");
}
