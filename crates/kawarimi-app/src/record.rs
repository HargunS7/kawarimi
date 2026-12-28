//! Recording what every frame was drawn from, and drawing it again (testing
//! only): `--record FILE` with the camera or with `--offline`, then
//! `--replay FILE DIR`.
//!
//! A recording holds, for each frame drawn, the camera picture, the mask and
//! faces used (the last ones again if vision was late), and what was asked
//! for, plus a sparse sample of the program picture. The replay draws the
//! frames through the real compositor and effects with the seam correction
//! on and off, so the two can be compared on one sitting, and first says how
//! close it came to the sample: if it is not close, the rest means nothing.
//!
//! Background guesses are not replayed, as they come when the model is done:
//! only recordings with a background photo, or neither, replay faithfully.

use std::error::Error;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::Instant;

use kawarimi_camera::Frame;
use kawarimi_vision::model::ModelOptions;
use kawarimi_vision::{FaceDetection, ImageView, ModelPaths, PersonMask, PixelFormat, Point};

use crate::compositor::{Compositor, Look};
use crate::effects::{Command, Effects, Kind, Moment};
use crate::offline::{contact, half};
use crate::photo::View;
use crate::pipeline::{Guessing, PhotoAsk};
use crate::replay::{GROW, Gpu, edge_step, grown, region, smoothstep};
use crate::{HEIGHT, WIDTH};

const MAGIC: &[u8; 8] = b"KAWAREC1";

/// Every how many pixels, across and down, the program picture is sampled.
const SAMPLE: usize = 8;

/// Frames waiting to be written before more are dropped: a second's worth,
/// about 110 MB.
const WAITING: usize = 30;

/// One frame as it was drawn.
pub struct Entry {
    pub frame: Arc<Frame>,
    pub mask: Option<PersonMask>,
    pub faces: Vec<FaceDetection>,
    /// Whether the mask was made from this very frame.
    pub fresh: bool,
    pub commands: Vec<Command>,
    pub asks: Vec<PhotoAsk>,
    /// The program picture's [`sample`], if it was read back.
    pub program: Vec<u8>,
}

/// Every `SAMPLE`th pixel of a BGRA picture, as BGR.
pub fn sample(bgra: &[u8], stride: usize, width: usize, height: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(width.div_ceil(SAMPLE) * height.div_ceil(SAMPLE) * 3);
    for y in (0..height).step_by(SAMPLE) {
        for x in (0..width).step_by(SAMPLE) {
            out.extend_from_slice(&bgra[y * stride + x * 4..][..3]);
        }
    }
    out
}

/// Writes frames to a file on its own thread.
pub struct Recorder {
    tx: Option<mpsc::SyncSender<Entry>>,
    thread: Option<JoinHandle<std::io::Result<u64>>>,
    /// Whether to wait for the disk rather than drop frames.
    patient: bool,
    dropped: u64,
}

impl Recorder {
    pub fn start(path: &Path, patient: bool) -> std::io::Result<Self> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut file = BufWriter::with_capacity(1 << 20, File::create(path)?);
        file.write_all(MAGIC)?;
        let (tx, rx) = mpsc::sync_channel::<Entry>(WAITING);
        let thread = std::thread::Builder::new().name("kawarimi-record".into()).spawn(move || {
            let mut count = 0;
            let mut bgr = Vec::new();
            for entry in rx {
                write_entry(&mut file, &entry, &mut bgr)?;
                count += 1;
            }
            file.flush()?;
            Ok(count)
        })?;
        Ok(Self { tx: Some(tx), thread: Some(thread), patient, dropped: 0 })
    }

    pub fn push(&mut self, entry: Entry) {
        let Some(tx) = &self.tx else { return };
        let sent = if self.patient { tx.send(entry).is_ok() } else { tx.try_send(entry).is_ok() };
        self.dropped += u64::from(!sent);
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        // Closes the channel, for the thread to finish what is waiting.
        self.tx = None;
        match self.thread.take().map(JoinHandle::join) {
            Some(Ok(Ok(count))) => println!("recording: {count} frames written, {} dropped", self.dropped),
            Some(Ok(Err(e))) => eprintln!("recording: {e}"),
            _ => eprintln!("recording: the writer stopped"),
        }
    }
}

fn write_entry(out: &mut impl Write, e: &Entry, bgr: &mut Vec<u8>) -> std::io::Result<()> {
    let f = &e.frame;
    out.write_all(&f.time.to_le_bytes())?;
    out.write_all(&f.seq.to_le_bytes())?;
    let (mw, mh) = e.mask.as_ref().map_or((0, 0), |m| (m.width as u32, m.height as u32));
    for v in [f.width, f.height, u32::from(e.fresh), mw, mh, e.faces.len() as u32, e.commands.len() as u32, e.asks.len() as u32, e.program.len() as u32] {
        out.write_all(&v.to_le_bytes())?;
    }
    for Command::Toggle(kind) in &e.commands {
        out.write_all(&[Kind::ALL.iter().position(|k| k == kind).unwrap_or(0) as u8])?;
    }
    for ask in &e.asks {
        out.write_all(&[u8::from(*ask == PhotoAsk::Forget)])?;
    }
    for d in &e.faces {
        for v in [d.score, d.xmin, d.ymin, d.width, d.height] {
            out.write_all(&v.to_le_bytes())?;
        }
        for p in [&d.right_eye, &d.left_eye, &d.nose, &d.mouth, &d.right_ear, &d.left_ear] {
            out.write_all(&p.x.to_le_bytes())?;
            out.write_all(&p.y.to_le_bytes())?;
        }
    }
    if let Some(m) = &e.mask {
        for v in &m.data {
            out.write_all(&v.to_le_bytes())?;
        }
    }
    out.write_all(&e.program)?;
    bgr.clear();
    bgr.extend(f.data.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]));
    out.write_all(bgr)
}

pub(crate) struct Reader {
    file: BufReader<File>,
}

impl Reader {
    pub(crate) fn open(path: &Path) -> Result<Self, Box<dyn Error>> {
        let mut file = BufReader::with_capacity(1 << 20, File::open(path)?);
        let mut magic = [0; 8];
        file.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err("not a recording".into());
        }
        Ok(Self { file })
    }

    fn floats(&mut self, n: usize) -> std::io::Result<Vec<f32>> {
        let mut bytes = vec![0; n * 4];
        self.file.read_exact(&mut bytes)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }

    /// The next frame, or None at the end; without `pixels` its picture is
    /// black.
    pub(crate) fn next(&mut self, pixels: bool) -> Result<Option<Entry>, Box<dyn Error>> {
        let mut eight = [0; 8];
        match self.file.read_exact(&mut eight) {
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
            other => other?,
        }
        let time = f64::from_le_bytes(eight);
        self.file.read_exact(&mut eight)?;
        let seq = u64::from_le_bytes(eight);
        let mut head = [0u32; 9];
        for v in &mut head {
            let mut four = [0; 4];
            self.file.read_exact(&mut four)?;
            *v = u32::from_le_bytes(four);
        }
        let [width, height, fresh, mw, mh, faces, commands, asks, program] = head;
        if (width, height) != (WIDTH, HEIGHT) || mw.max(mh) > 4096 || faces.max(commands).max(asks) > 1000 || program > WIDTH * HEIGHT * 3 {
            return Err(format!("frame {seq}: not a {WIDTH}x{HEIGHT} frame, or the file is damaged").into());
        }
        let mut bytes = vec![0; (commands + asks) as usize];
        self.file.read_exact(&mut bytes)?;
        let (c, a) = bytes.split_at(commands as usize);
        let commands = c.iter().map(|&k| Kind::ALL.get(usize::from(k)).map(|&k| Command::Toggle(k)).ok_or("unknown effect")).collect::<Result<_, _>>()?;
        let asks = a.iter().map(|&a| if a == 1 { PhotoAsk::Forget } else { PhotoAsk::Take }).collect();
        let faces = self
            .floats(faces as usize * 17)?
            .as_chunks::<17>()
            .0
            .iter()
            .map(|v| {
                let p = |i: usize| Point { x: v[5 + i * 2], y: v[6 + i * 2] };
                FaceDetection { score: v[0], xmin: v[1], ymin: v[2], width: v[3], height: v[4], right_eye: p(0), left_eye: p(1), nose: p(2), mouth: p(3), right_ear: p(4), left_ear: p(5) }
            })
            .collect();
        let (mw, mh) = (mw as usize, mh as usize);
        let mask = if mw * mh > 0 { Some(PersonMask { width: mw, height: mh, data: self.floats(mw * mh)? }) } else { None };
        let mut sampled = vec![0; program as usize];
        self.file.read_exact(&mut sampled)?;
        let n = (width * height) as usize;
        let data = if pixels {
            let mut bgr = vec![0; n * 3];
            self.file.read_exact(&mut bgr)?;
            bgr.as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect()
        } else {
            self.file.seek(SeekFrom::Current(n as i64 * 3))?;
            vec![0; n * 4]
        };
        let frame = Arc::new(Frame::new(width, height, data, time, seq));
        Ok(Some(Entry { frame, mask, faces, fresh: fresh != 0, commands, asks, program: sampled }))
    }
}

/// What the effects are doing in a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Visible,
    Leaving,
    Gone,
    Returning,
}

const PHASES: [Phase; 4] = [Phase::Visible, Phase::Leaving, Phase::Gone, Phase::Returning];

fn phase(effects: &Effects, before: Phase) -> Phase {
    match (effects.shows_background(), effects.is_busy()) {
        (false, _) => Phase::Visible,
        (true, false) => Phase::Gone,
        (true, true) if matches!(before, Phase::Visible | Phase::Leaving) => Phase::Leaving,
        (true, true) => Phase::Returning,
    }
}

/// The effect to play instead of the one recorded, if any, and the frames to
/// ask for it at if none was asked for while recording.
struct Script {
    instead: Option<Kind>,
    at: Vec<u64>,
}

/// When an effect is asked for in a recording without any, in seconds.
const ASKED: [f64; 2] = [2.0, 6.0];

impl Script {
    fn of(path: &Path, instead: Option<Kind>) -> Result<Self, Box<dyn Error>> {
        let mut reader = Reader::open(path)?;
        let (mut at, mut first) = (Vec::new(), None);
        while let Some(entry) = reader.next(false)? {
            if !entry.commands.is_empty() {
                return Ok(Self { instead, at: Vec::new() });
            }
            let time = entry.frame.time - *first.get_or_insert(entry.frame.time);
            if ASKED.get(at.len()).is_some_and(|&t| time >= t) {
                at.push(entry.frame.seq);
            }
        }
        Ok(Self { instead, at })
    }
}

/// Gives the effects the frame's commands.
fn command(effects: &mut Effects, entry: &Entry, script: &Script) {
    let moment = Moment { mask: entry.mask.as_ref(), faces: &entry.faces, frame_size: (WIDTH, HEIGHT), aspect: WIDTH as f32 / HEIGHT as f32 };
    for &Command::Toggle(kind) in &entry.commands {
        effects.command(Command::Toggle(script.instead.unwrap_or(kind)), entry.frame.time, &moment);
    }
    if let Some(kind) = script.instead.filter(|_| script.at.contains(&entry.frame.seq)) {
        effects.command(Command::Toggle(kind), entry.frame.time, &moment);
    }
}

/// Each frame's phase, from the times and commands alone.
fn phases(path: &Path, script: &Script) -> Result<Vec<Phase>, Box<dyn Error>> {
    let mut reader = Reader::open(path)?;
    let mut effects = Effects::new();
    let mut out: Vec<Phase> = Vec::new();
    while let Some(entry) = reader.next(false)? {
        command(&mut effects, &entry, script);
        effects.scene(entry.frame.time);
        out.push(phase(&effects, out.last().copied().unwrap_or(Phase::Visible)));
    }
    Ok(out)
}

/// The frames worth a look, around each time the person goes and comes
/// back: numbered from 0 in the recording.
fn moments(phases: &[Phase]) -> Vec<usize> {
    let mut picks = Vec::new();
    let mut from = 0;
    for run in phases.chunk_by(|a, b| a == b) {
        let at = |k: f32| from + ((run.len() - 1) as f32 * k) as usize;
        match run[0] {
            Phase::Visible if from > 0 => picks.push(from),
            Phase::Visible => {}
            Phase::Leaving => picks.extend([0.5, 0.65, 0.8, 0.95].map(at)),
            Phase::Gone => picks.extend([0.0, 0.5, 1.0].map(at)),
            Phase::Returning => picks.extend([0.1, 0.5, 0.75, 0.9, 1.0].map(at)),
        }
        from += run.len();
    }
    picks.dedup();
    picks
}

/// Mean and largest difference, added up over frames.
#[derive(Clone, Copy, Default)]
struct Diff {
    sum: f64,
    n: u64,
    worst: u8,
}

impl Diff {
    fn add(&mut self, a: u8, b: u8) {
        let d = a.abs_diff(b);
        self.sum += f64::from(d);
        self.n += 1;
        self.worst = self.worst.max(d);
    }

    fn mean(&self) -> f64 {
        self.sum / self.n.max(1) as f64
    }
}

/// Draws the recording once and scores it, keeping the pictures `picks`.
#[allow(clippy::too_many_arguments)]
fn draw(path: &Path, script: &Script, models: &Path, gpu: &Gpu, seam: bool, phases: &[Phase], picks: &[usize], report: &mut String) -> Result<Vec<Vec<u8>>, Box<dyn Error>> {
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let aspect = WIDTH as f32 / HEIGHT as f32;
    let mut reader = Reader::open(path)?;
    let mut compositor = Compositor::new(&gpu.device, &gpu.queue, WIDTH, HEIGHT);
    compositor.measure_seam = seam;
    let mut effects = Effects::new();
    let mut guessing = Guessing::default();
    let mut filler = crate::fill::Filler::start(std::path::PathBuf::new());
    let started = Instant::now();
    let mut against = [Diff::default(); 4];
    let mut steps = Vec::new();
    // In the person's place: change since the last frame, of the program
    // and of the camera there.
    let mut flicker = Diff::default();
    let mut last: Option<(Vec<u8>, Arc<Frame>)> = None;
    let mut kept = Vec::new();
    let mut i = 0;
    let mut masks = crate::pipeline::mask_asked().map(|_| crate::pipeline::mask_maker(&ModelPaths::in_dir(models), &ModelOptions::default())).transpose()?;
    while let Some(mut entry) = reader.next(true)? {
        if let Some((model, steady)) = &mut masks {
            let mut mask = model.segment(&ImageView::packed(&entry.frame.data, WIDTH, HEIGHT, PixelFormat::Bgra8)?)?;
            steady.smooth(&mut mask);
            (entry.mask, entry.fresh) = (Some(mask), true);
        }
        command(&mut effects, &entry, script);
        let scene = effects.scene(entry.frame.time);
        let now = phases[i];
        compositor.render(&entry.frame, entry.mask.as_ref(), entry.fresh, Look { time: Look::clock(entry.frame.time), ..Default::default() }, &scene, true);
        // For copies of the plate to come back at the same frame each time.
        let _ = gpu.device.poll(eframe::wgpu::PollType::wait_indefinitely());
        let person = entry.mask.as_ref().map_or(0.0, |m| m.data.iter().filter(|&&v| v > 0.5).count() as f32 / m.data.len().max(1) as f32);
        let view = View { learned: compositor.learned(), person, faces: entry.faces.len(), brightness: compositor.brightness() };
        guessing.step(&mut compositor, &mut filler, effects.shows_background(), started, entry.frame.time, view, &entry.asks, None);
        let shown = compositor.read_program(|bgra, stride| (0..h).flat_map(|y| &bgra[y * stride..][..w * 4]).copied().collect::<Vec<u8>>()).ok_or("the picture did not come back")?;

        if !entry.program.is_empty() {
            for (a, b) in sample(&shown, w * 4, w, h).iter().zip(&entry.program) {
                against[PHASES.iter().position(|&p| p == now).unwrap_or(0)].add(*a, *b);
            }
        }
        let was = if i > 0 { phases[i - 1] } else { now };
        let handover = (was == Phase::Visible) != (now == Phase::Visible);
        if let (Some((before, camera_before)), Some(mask)) = (&last, &entry.mask)
            && (handover || (now == Phase::Gone && was == Phase::Gone))
        {
            let (mut ours, mut camera) = (Diff::default(), Diff::default());
            for y in (2..h).step_by(4) {
                for x in (2..w).step_by(4) {
                    let (u, v) = ((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
                    if smoothstep(0.08, 0.4, grown(mask, u, v, GROW, aspect)) < 0.5 {
                        continue;
                    }
                    let at = (y * w + x) * 4;
                    for k in 0..3 {
                        ours.add(shown[at + k], before[at + k]);
                        camera.add(entry.frame.data[at + k], camera_before.data[at + k]);
                    }
                }
            }
            if handover {
                writeln!(report, "  frame {i}, {was:?} to {now:?}: where the person is, the picture changed by {:.2}, the camera by {:.2}", ours.mean(), camera.mean())?;
            } else {
                flicker.sum += ours.sum;
                flicker.n += ours.n;
            }
        }
        // The step at the edge of the place filled in, twice a second.
        if now == Phase::Gone && (was != Phase::Gone || i % 15 == 0)
            && let Some(mask) = &entry.mask
        {
            let linear: Vec<[f32; 3]> = shown.as_chunks::<4>().0.iter().map(|&[b, g, r, _]| [r, g, b].map(crate::fill::linear)).collect();
            let (left, right) = edge_step(&linear, &region(mask, w, h, GROW, 0.0), w, h);
            steps.push((left, right));
            writeln!(report, "  frame {i}, gone: edge step left {left:.1}, right {right:.1}")?;
        }
        if picks.contains(&i) {
            kept.push(half(&shown, w * 4));
        }
        last = Some((shown, entry.frame));
        i += 1;
    }
    let n = steps.len().max(1) as f32;
    let (left, right) = steps.iter().fold((0.0, 0.0), |a, s| (a.0 + s.0 / n, a.1 + s.1 / n));
    writeln!(report, "  gone, over {} looks: edge step left {left:.1}, right {right:.1}; change from frame to frame {:.2}", steps.len(), flicker.mean())?;
    for (p, d) in PHASES.iter().zip(against).filter(|(_, d)| d.n > 0) {
        writeln!(report, "  against what was shown when recorded, {p:?}: mean {:.2}, worst {}", d.mean(), d.worst)?;
    }
    Ok(kept)
}

/// Draws a recording with the seam correction and without, and writes the
/// scores to `replay.txt` and the frames worth a look to `moments.bmp`:
/// without on the left, with on the right. They are the same with a
/// background photo, which is shown as it is. `instead` plays another effect
/// than the one recorded. With KAWARIMI_MASK set the masks are made again.
pub fn run(path: &Path, dir: &Path, models: &Path, instead: Option<Kind>) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(dir)?;
    let script = Script::of(path, instead)?;
    let phases = phases(path, &script)?;
    let picks = moments(&phases);
    // The two are apart from each other, so they are drawn at once.
    let pass = |seam: bool| -> Result<(String, Vec<Vec<u8>>), String> {
        let mut report = format!("seam {}\n", if seam { "on" } else { "off" });
        let gpu = Gpu::new().map_err(|e| e.to_string())?;
        let kept = draw(path, &script, models, &gpu, seam, &phases, &picks, &mut report).map_err(|e| e.to_string())?;
        Ok((report, kept))
    };
    let (off, on) = std::thread::scope(|s| {
        let off = s.spawn(|| pass(false));
        let on = pass(true);
        (off.join().unwrap_or_else(|_| Err("the pass without the seam stopped".into())), on)
    });
    let ((off_report, off), (on_report, on)) = (off?, on?);
    let names: Vec<String> = picks.iter().map(|&i| format!("{i} {:?}", phases[i])).collect();
    let report = format!("{} frames\n{on_report}{off_report}moments, top to bottom: {}\n", phases.len(), names.join(", "));
    print!("{report}");
    std::fs::write(dir.join("replay.txt"), report)?;
    let sheet: Vec<Vec<u8>> = off.into_iter().zip(on).flat_map(|(a, b)| [a, b]).collect();
    if !sheet.is_empty() {
        std::fs::write(dir.join("moments.bmp"), contact(&sheet))?;
    }
    Ok(())
}
