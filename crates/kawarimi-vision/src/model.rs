//! Loading ONNX models with the best available accelerator.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel};

use crate::{Error, Result};

/// Where inference runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Accelerator {
    /// The best device for each model. On an Apple M5, face detection and
    /// segmentation run on Core ML set up as below, and the hand models
    /// wherever ONNX Runtime finds most efficient (also Core ML, set up its
    /// own way, which runs hand landmarks about six times as fast).
    #[default]
    Auto,
    /// The CPU only.
    Cpu,
    /// Apple Neural Engine or GPU through Core ML.
    CoreMl,
}

/// How to load each model.
#[derive(Clone, Debug)]
pub struct ModelOptions {
    pub accelerator: Accelerator,
    /// CPU threads per model. These models are small: one thread was as fast
    /// as two or four and steadier. Run models side by side for parallelism.
    pub threads: usize,
    /// Where Core ML caches compiled models. Without a cache every launch
    /// spends about three seconds compiling.
    pub cache_dir: Option<PathBuf>,
}

impl Default for ModelOptions {
    fn default() -> Self {
        Self { accelerator: Accelerator::Auto, threads: 1, cache_dir: default_cache_dir() }
    }
}

fn default_cache_dir() -> Option<PathBuf> {
    if cfg!(target_os = "macos") {
        std::env::var_os("HOME").map(|home| PathBuf::from(home).join("Library/Caches/kawarimi/coreml"))
    } else {
        None
    }
}

/// Where `Accelerator::Auto` puts a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AutoPlacement {
    /// On the accelerator as `Accelerator::CoreMl` sets it up.
    Accelerator,
    /// Wherever ONNX Runtime finds most efficient.
    Efficient,
}

/// Paths to the model files.
#[derive(Clone, Debug)]
pub struct ModelPaths {
    pub palm_detection: PathBuf,
    pub hand_landmarks: PathBuf,
    pub face_detection: PathBuf,
    /// The three person masks, best first: see [`crate::MaskModel`].
    pub person_matting: PathBuf,
    pub person_matting_small: PathBuf,
    pub person_segmentation: PathBuf,
    pub inpainting: PathBuf,
}

impl ModelPaths {
    /// The standard file names inside `dir`.
    pub fn in_dir(dir: impl AsRef<Path>) -> Self {
        let dir = dir.as_ref();
        Self {
            palm_detection: dir.join("palm_detection.onnx"),
            hand_landmarks: dir.join("hand_landmarks.onnx"),
            face_detection: dir.join("face_detection.onnx"),
            person_matting: dir.join("person_matting.onnx"),
            person_matting_small: dir.join("person_matting_small.onnx"),
            person_segmentation: dir.join("person_segmentation.onnx"),
            inpainting: dir.join("inpainting.onnx"),
        }
    }
}

/// ONNX Runtime allows one environment per process; every model shares it.
fn environment() -> Result<Environment> {
    static ENV: Mutex<Option<Environment>> = Mutex::new(None);
    let mut env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = env.as_ref() {
        return Ok(e.clone());
    }
    let e = ort::init().with_name("kawarimi").with_telemetry(false).build()?;
    *env = Some(e.clone());
    Ok(e)
}

/// Loads one model. Two copies loaded at once for the first time get in each
/// other's way in the Core ML cache, so a failure is tried again once.
pub(crate) fn load(name: &'static str, path: &Path, opts: &ModelOptions, auto: AutoPlacement) -> Result<Session> {
    let first = load_once(name, path, opts, auto);
    if first.is_ok() || !cfg!(target_os = "macos") || opts.accelerator == Accelerator::Cpu || !path.exists() {
        return first;
    }
    std::thread::sleep(std::time::Duration::from_secs(1));
    load_once(name, path, opts, auto)
}

fn load_once(name: &'static str, path: &Path, opts: &ModelOptions, auto: AutoPlacement) -> Result<Session> {
    let env = environment()?;
    let mut builder = Session::builder(&env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(opts.threads)?;

    #[allow(unused_mut)]
    let mut providers = Vec::new();
    // Without providers, ort asks ONNX Runtime for the most efficient device,
    // which on a Mac quietly compiles the model for Core ML.
    let mut policy = AutoDevicePolicy::MaxEfficiency;
    match opts.accelerator {
        Accelerator::Cpu => policy = AutoDevicePolicy::PreferCPU,
        Accelerator::Auto if auto == AutoPlacement::Efficient => {}
        #[cfg(target_os = "macos")]
        Accelerator::Auto | Accelerator::CoreMl => {
            use ort::ep::coreml::{ComputeUnits, ModelFormat};
            let mut ep = ort::ep::CoreML::default()
                .with_model_format(ModelFormat::MLProgram)
                .with_compute_units(ComputeUnits::All)
                .with_static_input_shapes(true);
            if let Some(dir) = &opts.cache_dir
                && std::fs::create_dir_all(dir).is_ok()
            {
                ep = ep.with_model_cache_dir(dir.display());
            }
            providers.push(ep.build());
        }
        #[allow(unreachable_patterns)]
        _ => {}
    }
    if providers.is_empty() {
        builder = builder.with_auto_device(policy)?;
    } else {
        builder = builder.with_execution_providers(providers)?;
    }

    builder
        .commit_from_file(path)
        .map_err(|e| Error::Model { model: name, message: format!("{}: {e}", path.display()) })
}

/// Checks a session's input and output names so a wrong or re-converted model
/// fails at load time with a clear message.
pub(crate) fn expect_io(name: &'static str, session: &Session, inputs: &[&str], outputs: &[&str]) -> Result<()> {
    let have_in: Vec<&str> = session.inputs().iter().map(|o| o.name()).collect();
    let have_out: Vec<&str> = session.outputs().iter().map(|o| o.name()).collect();
    for want in inputs {
        if !have_in.contains(want) {
            return Err(Error::Model { model: name, message: format!("no input {want:?}; inputs are {have_in:?}") });
        }
    }
    for want in outputs {
        if !have_out.contains(want) {
            return Err(Error::Model { model: name, message: format!("no output {want:?}; outputs are {have_out:?}") });
        }
    }
    Ok(())
}
