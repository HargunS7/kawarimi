//! AVFoundation capture.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};

use block2::RcBlock;
use dispatch2::{DispatchQoS, DispatchQueue, DispatchRetained, GlobalQueueIdentifier};
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, Bool, ProtocolObject};
use objc2::{AnyThread, DefinedClass, define_class, msg_send};
use objc2_av_foundation::{
    AVAuthorizationStatus, AVCaptureConnection, AVCaptureDevice, AVCaptureDeviceInput, AVCaptureOutput, AVCaptureSession,
    AVCaptureSessionPreset640x480, AVCaptureSessionPreset1280x720, AVCaptureSessionPreset1920x1080,
    AVCaptureVideoDataOutput, AVCaptureVideoDataOutputSampleBufferDelegate, AVMediaType, AVMediaTypeVideo,
};
use objc2_core_foundation::CFString;
use objc2_core_media::CMSampleBuffer;
use objc2_core_video::{
    CVPixelBufferGetBaseAddress, CVPixelBufferGetBytesPerRow, CVPixelBufferGetHeight, CVPixelBufferGetPixelFormatType,
    CVPixelBufferGetWidth, CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress,
    kCVPixelBufferHeightKey, kCVPixelBufferPixelFormatTypeKey, kCVPixelBufferWidthKey, kCVPixelFormatType_32BGRA, kCVReturnSuccess,
};
use objc2_foundation::{NSDictionary, NSNumber, NSObject, NSObjectProtocol, NSString};

use crate::{Config, Device, Error, Frame, Permission, Pool, Result};

/// The transport type virtual cameras report ('virt').
const TRANSPORT_VIRTUAL: i32 = i32::from_be_bytes(*b"virt");

fn all_devices(media: &AVMediaType) -> Vec<Retained<AVCaptureDevice>> {
    // SAFETY: a plain class method. The discovery session that replaces it
    // needs a list of device types that changes between macOS versions.
    #[allow(deprecated)]
    unsafe {
        AVCaptureDevice::devicesWithMediaType(media).to_vec()
    }
}

fn is_virtual(device: &AVCaptureDevice) -> bool {
    // SAFETY: a plain property read.
    unsafe { device.transportType() == TRANSPORT_VIRTUAL }
}

pub(crate) fn devices() -> Vec<Device> {
    let Some(media) = video() else { return Vec::new() };
    all_devices(media)
        .iter()
        .map(|d| Device {
            // SAFETY: plain property reads.
            id: unsafe { d.uniqueID() }.to_string(),
            name: unsafe { d.localizedName() }.to_string(),
            is_virtual: is_virtual(d),
        })
        .collect()
}

/// The device `wanted` names, or the default camera if it is a real one, or
/// else the first real camera.
fn pick(media: &AVMediaType, wanted: Option<&str>) -> Result<Retained<AVCaptureDevice>> {
    let all = all_devices(media);
    // SAFETY: plain property reads and a class method.
    unsafe {
        if let Some(wanted) = wanted {
            return all
                .into_iter()
                .find(|d| d.uniqueID().to_string() == wanted || d.localizedName().to_string() == wanted)
                .ok_or(Error::NoCamera);
        }
        if let Some(device) = AVCaptureDevice::defaultDeviceWithMediaType(media)
            && !is_virtual(&device)
        {
            return Ok(device);
        }
    }
    all.into_iter().find(|d| !is_virtual(d)).ok_or(Error::NoCamera)
}

fn video() -> Option<&'static AVMediaType> {
    // SAFETY: a constant AVFoundation exports.
    unsafe { AVMediaTypeVideo }
}

pub(crate) fn permission() -> Permission {
    let Some(media) = video() else { return Permission::Denied };
    // SAFETY: AVMediaTypeVideo is one of the two media types this accepts.
    match unsafe { AVCaptureDevice::authorizationStatusForMediaType(media) } {
        AVAuthorizationStatus::Authorized => Permission::Granted,
        AVAuthorizationStatus::NotDetermined => Permission::NotAsked,
        _ => Permission::Denied,
    }
}

pub(crate) fn request_permission() -> bool {
    match permission() {
        Permission::Granted => return true,
        Permission::Denied => return false,
        Permission::NotAsked => {}
    }
    let Some(media) = video() else { return false };
    let (tx, rx) = mpsc::channel();
    let handler = RcBlock::new(move |granted: Bool| {
        let _ = tx.send(granted.as_bool());
    });
    // SAFETY: the handler may run on any queue; it only sends on a channel.
    unsafe { AVCaptureDevice::requestAccessForMediaType_completionHandler(media, &handler) };
    rx.recv().unwrap_or(false)
}

pub(crate) struct Receiver {
    on_frame: Box<dyn Fn(Arc<Frame>) + Send + Sync>,
    pool: Arc<Pool>,
    seq: AtomicU64,
}

define_class!(
    // SAFETY: NSObject has no subclassing requirements and FrameReceiver does
    // not implement Drop.
    #[unsafe(super(NSObject))]
    #[name = "KawarimiFrameReceiver"]
    #[ivars = Receiver]
    struct FrameReceiver;

    unsafe impl NSObjectProtocol for FrameReceiver {}

    unsafe impl AVCaptureVideoDataOutputSampleBufferDelegate for FrameReceiver {
        #[unsafe(method(captureOutput:didOutputSampleBuffer:fromConnection:))]
        fn did_output(&self, _output: &AVCaptureOutput, sample: &CMSampleBuffer, _connection: &AVCaptureConnection) {
            // A panic must not unwind into AVFoundation's frames.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.receive(sample)));
        }
    }
);

impl FrameReceiver {
    fn new(receiver: Receiver) -> Retained<Self> {
        let this = Self::alloc().set_ivars(receiver);
        // SAFETY: NSObject's init.
        unsafe { msg_send![super(this), init] }
    }

    fn receive(&self, sample: &CMSampleBuffer) {
        // SAFETY: the sample buffer is valid for the duration of the callback.
        let Some(pixels) = (unsafe { sample.image_buffer() }) else { return };
        let time = unsafe { sample.presentation_time_stamp().seconds() };
        if CVPixelBufferGetPixelFormatType(&pixels) != kCVPixelFormatType_32BGRA {
            return;
        }
        // SAFETY: lock before reading the base address; unlocked below.
        if unsafe { CVPixelBufferLockBaseAddress(&pixels, CVPixelBufferLockFlags::ReadOnly) } != kCVReturnSuccess {
            return;
        }
        let (w, h) = (CVPixelBufferGetWidth(&pixels), CVPixelBufferGetHeight(&pixels));
        let stride = CVPixelBufferGetBytesPerRow(&pixels);
        let base = CVPixelBufferGetBaseAddress(&pixels) as *const u8;
        let ivars = self.ivars();
        let mut data = ivars.pool.take(w * h * 4);
        if !base.is_null() && stride >= w * 4 {
            for row in 0..h {
                // SAFETY: the locked buffer holds `h` rows of `stride` bytes.
                data.extend_from_slice(unsafe { std::slice::from_raw_parts(base.add(row * stride), w * 4) });
            }
        }
        unsafe { CVPixelBufferUnlockBaseAddress(&pixels, CVPixelBufferLockFlags::ReadOnly) };
        if data.len() != w * h * 4 {
            return;
        }
        let frame = Frame {
            width: w as u32,
            height: h as u32,
            data,
            time,
            seq: ivars.seq.fetch_add(1, Ordering::Relaxed),
            pool: Arc::downgrade(&ivars.pool),
        };
        (ivars.on_frame)(Arc::new(frame));
    }
}

pub(crate) struct Capture {
    session: Retained<AVCaptureSession>,
    output: Retained<AVCaptureVideoDataOutput>,
    _receiver: Retained<FrameReceiver>,
    _queue: DispatchRetained<DispatchQueue>,
}

// SAFETY: after `open` returns, the only use of these objects is `Drop`, which
// calls `stopRunning` and `setSampleBufferDelegate:queue:`. Apple documents
// both as callable from any thread (AVCaptureSession is meant to be started and
// stopped off the main thread), and dispatch queues and our receiver (whose
// state is Send + Sync) are thread-safe.
unsafe impl Send for Capture {}

impl Capture {
    pub(crate) fn open(config: Config, on_frame: Box<dyn Fn(Arc<Frame>) + Send + Sync>) -> Result<(Capture, String)> {
        if !request_permission() {
            return Err(Error::Denied);
        }
        let media = video().ok_or(Error::NoCamera)?;
        // SAFETY: plain AVFoundation calls on objects we own. Every call that
        // can throw (addInput, addOutput, setSessionPreset) is checked first.
        unsafe {
            let device = pick(media, config.device.as_deref())?;
            let name = device.localizedName().to_string();
            let input = AVCaptureDeviceInput::deviceInputWithDevice_error(&device)
                .map_err(|e| Error::Open(e.localizedDescription().to_string()))?;

            let session = AVCaptureSession::new();
            session.beginConfiguration();
            if !session.canAddInput(&input) {
                return Err(Error::Open("the camera is in use by another app".into()));
            }
            session.addInput(&input);
            // Presets only apply once the camera is attached.
            let presets = [
                (1920, AVCaptureSessionPreset1920x1080),
                (1280, AVCaptureSessionPreset1280x720),
                (640, AVCaptureSessionPreset640x480),
            ];
            let native = config.width == 0 || config.height == 0;
            let widest = if native { u32::MAX } else { config.width.max(640) };
            if let Some((_, preset)) =
                presets.iter().filter(|(w, _)| *w <= widest).find(|(_, p)| session.canSetSessionPreset(p))
            {
                session.setSessionPreset(preset);
            }

            let output = AVCaptureVideoDataOutput::new();
            // Some cameras ignore the preset; the output scales to this size.
            let key = |k: &CFString| -> &NSString { &*(k as *const CFString as *const NSString) };
            let (format, width, height) = (
                NSNumber::new_u32(kCVPixelFormatType_32BGRA),
                NSNumber::new_u32(config.width),
                NSNumber::new_u32(config.height),
            );
            let values: [&AnyObject; 3] = [&format, &width, &height];
            let keys = [key(kCVPixelBufferPixelFormatTypeKey), key(kCVPixelBufferWidthKey), key(kCVPixelBufferHeightKey)];
            let used = if native { 1 } else { 3 };
            let settings = NSDictionary::from_slices(&keys[..used], &values[..used]);
            output.setVideoSettings(Some(&settings));
            output.setAlwaysDiscardsLateVideoFrames(true);

            // Frames are handed on at user-interactive priority, so a busy
            // machine does not leave them waiting in the queue.
            let interactive = DispatchQueue::global_queue(GlobalQueueIdentifier::QualityOfService(DispatchQoS::UserInteractive));
            let queue = DispatchQueue::new_with_target("dev.kawarimi.camera", None, Some(&interactive));
            let receiver = FrameReceiver::new(Receiver { on_frame, pool: Arc::new(Pool::default()), seq: AtomicU64::new(0) });
            output.setSampleBufferDelegate_queue(Some(ProtocolObject::from_ref(&*receiver)), Some(&queue));
            if !session.canAddOutput(&output) {
                return Err(Error::Open("could not attach a video output".into()));
            }
            session.addOutput(&output);
            session.commitConfiguration();
            session.startRunning();
            if !session.isRunning() {
                return Err(Error::Open("capture did not start".into()));
            }
            Ok((Capture { session, output, _receiver: receiver, _queue: queue }, name))
        }
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        // SAFETY: stopping and detaching our own session and output.
        unsafe {
            self.session.stopRunning();
            self.output.setSampleBufferDelegate_queue(None, None);
        }
    }
}
