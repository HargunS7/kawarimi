//! Camera capture through Media Foundation.
//!
//! Every call runs on a thread of this module's own, which sets up COM for
//! itself: the thread that asks may already have set it up another way.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};

use windows::Win32::Foundation::E_ACCESSDENIED;
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx, CoTaskMemFree, CoUninitialize};
use windows::core::{GUID, Interface, PWSTR};

use crate::{Config, Device, Error, Frame, Pool, Result, fill};

const VIDEO: u32 = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;

/// COM and Media Foundation, for as long as this lives, on this thread.
struct Com;

impl Com {
    fn begin() -> windows::core::Result<Com> {
        // SAFETY: called once on a thread that has not set up COM; undone by
        // dropping the value on the same thread.
        unsafe {
            CoInitializeEx(None, COINIT_MULTITHREADED).ok()?;
            if let Err(e) = MFStartup(MF_VERSION, MFSTARTUP_LITE) {
                CoUninitialize();
                return Err(e);
            }
        }
        Ok(Com)
    }
}

impl Drop for Com {
    fn drop(&mut self) {
        // SAFETY: pairs with `begin`, on the same thread.
        unsafe {
            let _ = MFShutdown();
            CoUninitialize();
        }
    }
}

fn error(e: windows::core::Error) -> Error {
    if e.code() == E_ACCESSDENIED { Error::Denied } else { Error::Open(e.message()) }
}

/// The cameras, as things that can open them.
fn activates() -> windows::core::Result<Vec<IMFActivate>> {
    // SAFETY: the list Media Foundation returns is `count` entries, each
    // owned by us; we move them out and free the list itself.
    unsafe {
        let mut attributes = None;
        MFCreateAttributes(&mut attributes, 1)?;
        let Some(attributes) = attributes else { return Ok(Vec::new()) };
        attributes.SetGUID(&MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID)?;
        let mut list: *mut Option<IMFActivate> = std::ptr::null_mut();
        let mut count = 0;
        MFEnumDeviceSources(&attributes, &mut list, &mut count)?;
        if list.is_null() {
            return Ok(Vec::new());
        }
        let found = (0..count as usize).filter_map(|i| std::ptr::read(list.add(i))).collect();
        CoTaskMemFree(Some(list as *const _));
        Ok(found)
    }
}

fn string(activate: &IMFActivate, key: &GUID) -> String {
    // SAFETY: on success the string is ours to free.
    unsafe {
        let mut text = PWSTR::null();
        let mut length = 0;
        if activate.GetAllocatedString(key, &mut text, &mut length).is_err() || text.is_null() {
            return String::new();
        }
        let out = text.to_string().unwrap_or_default();
        CoTaskMemFree(Some(text.0 as *const _));
        out
    }
}

fn device(activate: &IMFActivate) -> Device {
    let name = string(activate, &MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME);
    let id = string(activate, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK);
    // Media Foundation does not say which cameras are made by software; those
    // that show up here say so in their names.
    let lower = name.to_lowercase();
    let is_virtual = ["virtual", "kawarimi"].iter().any(|word| lower.contains(word));
    Device { id, name, is_virtual }
}

pub(crate) fn devices() -> Vec<Device> {
    std::thread::spawn(|| {
        let Ok(_com) = Com::begin() else { return Vec::new() };
        activates().map(|found| found.iter().map(device).collect()).unwrap_or_default()
    })
    .join()
    .unwrap_or_default()
}

pub(crate) struct Capture {
    stop: Arc<AtomicBool>,
}

impl Capture {
    pub(crate) fn open(config: Config, on_frame: Box<dyn Fn(Arc<Frame>) + Send + Sync>) -> Result<(Capture, String)> {
        let stop = Arc::new(AtomicBool::new(false));
        let (opened, result) = mpsc::channel();
        let stopped = stop.clone();
        std::thread::Builder::new()
            .name("camera".into())
            .spawn(move || {
                let _com = match Com::begin() {
                    Ok(com) => com,
                    Err(e) => return drop(opened.send(Err(error(e)))),
                };
                let (source, reader, name) = match start(&config) {
                    Ok(started) => started,
                    Err(e) => return drop(opened.send(Err(e))),
                };
                let _ = opened.send(Ok(name));
                if let Err(e) = run(&reader, &config, &*on_frame, &stopped) {
                    eprintln!("camera: stopped: {}", e.message());
                }
                drop(reader);
                // SAFETY: the source is not used again.
                let _ = unsafe { source.Shutdown() };
            })
            .map_err(|e| Error::Open(e.to_string()))?;
        let name = result.recv().map_err(|_| Error::Open("the camera thread stopped".into()))??;
        Ok((Capture { stop }, name))
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        // The thread leaves at its next frame.
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// Opens the camera asked for, or the first real one.
fn start(config: &Config) -> Result<(IMFMediaSource, IMFSourceReader, String)> {
    let found: Vec<(IMFActivate, Device)> = activates().map_err(error)?.into_iter().map(|a| (a.clone(), device(&a))).collect();
    let (activate, chosen) = match &config.device {
        Some(wanted) => found.iter().find(|(_, d)| &d.id == wanted || &d.name == wanted),
        None => found.iter().find(|(_, d)| !d.is_virtual),
    }
    .ok_or(Error::NoCamera)?;
    // SAFETY: plain COM calls on objects that are alive.
    unsafe {
        let source: IMFMediaSource = activate.ActivateObject().map_err(error)?;
        let reader = MFCreateSourceReaderFromMediaSource(&source, &reader_attributes().map_err(error)?).map_err(error)?;
        choose(&reader, config).map_err(error)?;
        Ok((source, reader, chosen.name.clone()))
    }
}

/// Lets the reader unpack and convert whatever the camera sends.
fn reader_attributes() -> windows::core::Result<IMFAttributes> {
    // SAFETY: plain COM calls.
    unsafe {
        let mut attributes = None;
        MFCreateAttributes(&mut attributes, 1)?;
        let attributes = attributes.ok_or_else(windows::core::Error::from_thread)?;
        attributes.SetUINT32(&MF_SOURCE_READER_ENABLE_ADVANCED_VIDEO_PROCESSING, 1)?;
        Ok(attributes)
    }
}

/// How well a camera mode suits us; lower is better. Smooth comes first, then
/// enough pixels, then as few beyond that as can be.
fn score(width: u32, height: u32, rate: f64, config: &Config) -> (u8, u8, u64, u32) {
    let wanted = u64::from(config.width) * u64::from(config.height);
    let pixels = u64::from(width) * u64::from(height);
    let slow = u8::from(rate < 24.0);
    let small = u8::from(width < config.width || height < config.height);
    (slow, small, pixels.abs_diff(wanted), (rate - 30.0).abs() as u32)
}

/// Picks the camera's mode, and asks for BGRA out of it.
fn choose(reader: &IMFSourceReader, config: &Config) -> windows::core::Result<()> {
    // SAFETY: plain COM calls; the indexes run until the reader says no.
    unsafe {
        let mut best = None;
        for index in 0.. {
            let Ok(mode) = reader.GetNativeMediaType(VIDEO, index) else { break };
            let (Ok(size), Ok(rate)) = (mode.GetUINT64(&MF_MT_FRAME_SIZE), mode.GetUINT64(&MF_MT_FRAME_RATE)) else { continue };
            let rate = (rate >> 32) as f64 / f64::from((rate as u32).max(1));
            let score = score((size >> 32) as u32, size as u32, rate, config);
            if best.as_ref().is_none_or(|(s, _)| score < *s) {
                best = Some((score, mode));
            }
        }
        if let Some((_, mode)) = best {
            reader.SetCurrentMediaType(VIDEO, None, &mode)?;
        }
        let out = MFCreateMediaType()?;
        out.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
        out.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_RGB32)?;
        reader.SetCurrentMediaType(VIDEO, None, &out)?;
    }
    Ok(())
}

/// The size of the frames coming out, and the bytes from one row to the next
/// down the picture, negative if the rows are stored bottom first.
fn layout(reader: &IMFSourceReader) -> windows::core::Result<(usize, usize, isize)> {
    // SAFETY: plain COM calls.
    unsafe {
        let now = reader.GetCurrentMediaType(VIDEO)?;
        let size = now.GetUINT64(&MF_MT_FRAME_SIZE)?;
        let (width, height) = ((size >> 32) as usize, size as u32 as usize);
        let stride = now.GetUINT32(&MF_MT_DEFAULT_STRIDE).map_or(width as isize * 4, |s| s as i32 as isize);
        Ok((width, height, stride))
    }
}

/// Copies one sample into `out` as packed BGRA, top row first.
fn unpack(sample: &IMFSample, (width, height, stride): (usize, usize, isize), out: &mut Vec<u8>) -> windows::core::Result<()> {
    let row = width * 4;
    out.clear();
    out.resize(row * height, 0);
    // SAFETY: a locked buffer holds `height` rows, `pitch` bytes apart, each
    // at least `row` bytes; the linear case is checked against its length.
    unsafe {
        let buffer = sample.ConvertToContiguousBuffer()?;
        if let Ok(flat) = buffer.cast::<IMF2DBuffer>() {
            let mut first = std::ptr::null_mut();
            let mut pitch = 0;
            flat.Lock2D(&mut first, &mut pitch)?;
            for y in 0..height {
                let from = first.offset(y as isize * pitch as isize);
                std::ptr::copy_nonoverlapping(from, out[y * row..].as_mut_ptr(), row);
            }
            flat.Unlock2D()?;
        } else {
            let mut start = std::ptr::null_mut();
            let mut length = 0;
            buffer.Lock(&mut start, None, Some(&mut length))?;
            let step = stride.unsigned_abs();
            if step >= row && length as usize >= step * height {
                for y in 0..height {
                    let line = if stride < 0 { height - 1 - y } else { y };
                    std::ptr::copy_nonoverlapping(start.add(line * step), out[y * row..].as_mut_ptr(), row);
                }
            }
            buffer.Unlock()?;
        }
    }
    // The fourth byte means nothing to the camera; we read it as opacity.
    for pixel in out.as_chunks_mut::<4>().0 {
        pixel[3] = 255;
    }
    Ok(())
}

/// Reads frames until told to stop, or until there are no more.
fn run(reader: &IMFSourceReader, config: &Config, on_frame: &(dyn Fn(Arc<Frame>) + Send + Sync), stop: &AtomicBool) -> windows::core::Result<()> {
    let pool = Arc::new(Pool::default());
    let mut own = layout(reader)?;
    let mut unpacked = Vec::new();
    let mut seq = 0;
    while !stop.load(Ordering::Relaxed) {
        let mut flags = 0;
        let mut sample = None;
        // SAFETY: waits for the next sample; both outputs are ours.
        unsafe { reader.ReadSample(VIDEO, 0, None, Some(&mut flags), None, Some(&mut sample))? };
        if flags & (MF_SOURCE_READERF_ERROR.0 | MF_SOURCE_READERF_ENDOFSTREAM.0) as u32 != 0 {
            break;
        }
        if flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED.0 as u32 != 0 {
            own = layout(reader)?;
        }
        let Some(sample) = sample else { continue };
        let time = crate::now();
        unpack(&sample, own, &mut unpacked)?;
        let (width, height) = if config.width == 0 || config.height == 0 { (own.0, own.1) } else { (config.width as usize, config.height as usize) };
        let mut data = pool.take(width * height * 4);
        data.resize(width * height * 4, 0);
        fill(&unpacked, (own.0, own.1), &mut data, (width, height));
        on_frame(Arc::new(Frame { width: width as u32, height: height as u32, data, time, seq, pool: Arc::downgrade(&pool) }));
        seq += 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reads a video file the way a camera is read, to check the conversion
    /// and which way up it comes out. `KAWARIMI_TEST_VIDEO` names a video
    /// whose top half is red and bottom half blue.
    #[test]
    fn a_video_comes_out_as_bgra_the_right_way_up() {
        let Ok(path) = std::env::var("KAWARIMI_TEST_VIDEO") else {
            eprintln!("skipped: KAWARIMI_TEST_VIDEO is not set");
            return;
        };
        let _com = Com::begin().unwrap();
        let path = windows::core::HSTRING::from(path);
        let config = Config::default();
        // SAFETY: plain COM calls.
        let reader = unsafe { MFCreateSourceReaderFromURL(&path, &reader_attributes().unwrap()) }.unwrap();
        choose(&reader, &config).unwrap();
        let frames = Arc::new(std::sync::Mutex::new(Vec::new()));
        let kept = frames.clone();
        run(&reader, &config, &move |frame| kept.lock().unwrap().push(frame), &AtomicBool::new(false)).unwrap();
        let frames = frames.lock().unwrap();
        assert!(!frames.is_empty(), "no frames");
        let frame = &frames[frames.len() / 2];
        assert_eq!((frame.width, frame.height), (1280, 720));
        let at = |x: usize, y: usize| &frame.data[y * frame.stride() + x * 4..][..4];
        let (top, bottom) = (at(640, 100), at(640, 620));
        assert!(top[2] > 180 && top[0] < 80 && top[3] == 255, "top should be red: {top:?}");
        assert!(bottom[0] > 180 && bottom[2] < 80, "bottom should be blue: {bottom:?}");
    }
}
