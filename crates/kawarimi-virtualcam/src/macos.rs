//! Feeds the OBS Studio camera extension through its sink stream.
//!
//! The extension exposes a device with two streams: the camera other apps read,
//! and a sink that a client writes sample buffers into. We find the device by
//! its fixed UID, take the sink's buffer queue and enqueue one sample buffer
//! per frame. The extension shows each buffer as it arrives.

use std::ffi::c_void;
use std::ptr::{self, NonNull};
use std::sync::atomic::Ordering;

use objc2_core_foundation::{CFDictionary, CFNumber, CFRetained, CFString, CFType};
use objc2_core_media::{
    CMClock, CMSampleBuffer, CMSampleTimingInfo, CMSimpleQueue, CMTime, CMVideoFormatDescription,
    CMVideoFormatDescriptionCreateForImageBuffer, kCMTimeInvalid,
};
use objc2_core_media_io::{
    CMIODeviceStartStream, CMIODeviceStopStream, CMIOObjectGetPropertyData, CMIOObjectGetPropertyDataSize,
    CMIOObjectID, CMIOObjectPropertyAddress, CMIOStreamCopyBufferQueue, CMIOStreamID, kCMIODevicePropertyDeviceUID,
    kCMIODevicePropertyStreams, kCMIOHardwarePropertyDevices, kCMIOObjectPropertyElementMain, kCMIOObjectPropertyName,
    kCMIOObjectPropertyScopeGlobal, kCMIOObjectSystemObject,
};
use objc2_core_video::{
    CVPixelBuffer, CVPixelBufferGetBaseAddress, CVPixelBufferGetBytesPerRow, CVPixelBufferLockBaseAddress,
    CVPixelBufferLockFlags, CVPixelBufferPool,
    CVPixelBufferUnlockBaseAddress, kCVPixelBufferHeightKey, kCVPixelBufferIOSurfacePropertiesKey,
    kCVPixelBufferPixelFormatTypeKey, kCVPixelBufferWidthKey, kCVPixelFormatType_32BGRA, kCVReturnSuccess,
};

use crate::{Error, Result};

/// The UID of Kawarimi's own camera (mac/camera/main.swift), used when the
/// app's signed build has installed it.
const OWN_DEVICE_UID: &str = "215FB0E5-BD36-484D-A774-CEC58D7CF99E";

/// The UID OBS Studio's camera extension gives its device.
const OBS_DEVICE_UID: &str = "7626645E-4425-469E-9D8B-97E0FA59AC75";

fn address(selector: u32) -> CMIOObjectPropertyAddress {
    CMIOObjectPropertyAddress {
        mSelector: selector,
        mScope: kCMIOObjectPropertyScopeGlobal,
        mElement: kCMIOObjectPropertyElementMain,
    }
}

/// Reads a property holding an array of object ids.
fn ids(object: CMIOObjectID, selector: u32) -> Vec<CMIOObjectID> {
    let addr = address(selector);
    let mut size = 0u32;
    // SAFETY: valid address and out-pointer; no qualifier.
    if unsafe { CMIOObjectGetPropertyDataSize(object, &addr, 0, ptr::null(), &mut size) } != 0 {
        return Vec::new();
    }
    let mut out = vec![0 as CMIOObjectID; size as usize / size_of::<CMIOObjectID>()];
    let mut used = 0u32;
    let bytes = (out.len() * size_of::<CMIOObjectID>()) as u32;
    // SAFETY: `out` has room for `bytes` bytes.
    let status =
        unsafe { CMIOObjectGetPropertyData(object, &addr, 0, ptr::null(), bytes, &mut used, out.as_mut_ptr().cast()) };
    if status != 0 {
        return Vec::new();
    }
    out.truncate(used as usize / size_of::<CMIOObjectID>());
    out
}

/// Reads a property holding a CFString, which the caller owns.
fn string(object: CMIOObjectID, selector: u32) -> Option<String> {
    let addr = address(selector);
    let mut value: *mut CFString = ptr::null_mut();
    let mut used = 0u32;
    let bytes = size_of::<*mut CFString>() as u32;
    // SAFETY: the property is a single CFStringRef, which fits in `value`.
    let status = unsafe {
        CMIOObjectGetPropertyData(object, &addr, 0, ptr::null(), bytes, &mut used, (&raw mut value).cast())
    };
    if status != 0 {
        return None;
    }
    // SAFETY: CoreMediaIO hands back a +1 reference that we now own.
    let value = unsafe { CFRetained::from_raw(NonNull::new(value)?) };
    Some(value.to_string())
}

/// The device with this UID, if macOS lists it to this program.
fn find(uid: &str) -> Option<CMIOObjectID> {
    ids(kCMIOObjectSystemObject, kCMIOHardwarePropertyDevices)
        .into_iter()
        .find(|&d| string(d, kCMIODevicePropertyDeviceUID).as_deref() == Some(uid))
}

/// Why the camera is not there.
fn missing() -> Error {
    if !crate::carries_camera() {
        Error::NotInstalled
    } else if crate::INSTALLED.load(Ordering::Relaxed) {
        Error::Reopen
    } else {
        Error::NotAllowed
    }
}

/// Why the camera `uid` did not start, for a copy of Kawarimi that `carries`
/// its own camera or does not.
fn would_not_start(uid: &str, carries: bool, status: i32) -> Error {
    match uid {
        OWN_DEVICE_UID if !carries => Error::OtherCopy,
        OBS_DEVICE_UID => Error::ObsStart(status),
        _ => Error::Start(status),
    }
}

/// After this many frames in a row that the camera did not take, about two
/// seconds, check that it is still there.
const STALLED: u32 = 60;

unsafe extern "C-unwind" fn queue_altered(_stream: CMIOStreamID, _token: *mut c_void, _refcon: *mut c_void) {}

pub(crate) struct Sink {
    device: CMIOObjectID,
    uid: String,
    /// Frames in a row that the camera has not taken.
    stalled: u32,
    stream: CMIOStreamID,
    queue: CFRetained<CMSimpleQueue>,
    pool: CFRetained<CVPixelBufferPool>,
    format: Option<CFRetained<CMVideoFormatDescription>>,
    clock: CFRetained<CMClock>,
    height: usize,
    row: usize,
}

// SAFETY: the queue, pool, format and clock are CoreFoundation objects that
// are safe to use from any thread, and `Sink` is only used by one at a time.
unsafe impl Send for Sink {}

impl Sink {
    pub(crate) fn open(width: u32, height: u32) -> Result<(Sink, String)> {
        // For testing: KAWARIMI_VIRTUAL_CAMERA_UID names another device.
        let wanted = match std::env::var("KAWARIMI_VIRTUAL_CAMERA_UID") {
            Ok(uid) => vec![uid],
            // Not OBS's while the user has yet to allow our own: the app
            // would stay on it afterwards.
            Err(_) if crate::carries_camera() => vec![OWN_DEVICE_UID.into()],
            Err(_) => vec![OWN_DEVICE_UID.into(), OBS_DEVICE_UID.into()],
        };
        let mut failed = None;
        for uid in wanted {
            let Some(device) = find(&uid) else { continue };
            match Self::start(device, uid, width, height) {
                Ok(opened) => return Ok(opened),
                // Our own camera, installed by the signed app, turns this
                // copy away: OBS's may still be there.
                Err(e) => failed = Some(e),
            }
        }
        Err(failed.unwrap_or_else(missing))
    }

    /// Starts sending to `device`, whose UID is `uid`.
    fn start(device: CMIOObjectID, uid: String, width: u32, height: u32) -> Result<(Sink, String)> {
        let name = string(device, kCMIOObjectPropertyName).unwrap_or_else(|| "virtual camera".into());
        // The first stream is the camera apps read; the second is the sink.
        let streams = ids(device, kCMIODevicePropertyStreams);
        let &[_, stream] = streams.as_slice() else { return Err(Error::NotInstalled) };

        let mut queue: *mut CMSimpleQueue = ptr::null_mut();
        // SAFETY: valid stream id and out-pointer. The queue comes back +1.
        let status = unsafe { CMIOStreamCopyBufferQueue(stream, Some(queue_altered), ptr::null_mut(), &mut queue) };
        let queue = match NonNull::new(queue) {
            // SAFETY: we own the +1 reference.
            Some(queue) if status == 0 => unsafe { CFRetained::from_raw(queue) },
            _ => return Err(Error::Os { call: "CMIOStreamCopyBufferQueue", status }),
        };

        let pool = pixel_pool(width, height)?;
        // SAFETY: plain calls; the host clock is a shared singleton.
        let clock = unsafe { CMClock::host_time_clock() };
        // SAFETY: the stream belongs to the device.
        let status = unsafe { CMIODeviceStartStream(device, stream) };
        if status != 0 {
            return Err(would_not_start(&uid, crate::carries_camera(), status));
        }
        let sink = Sink { device, uid, stalled: 0, stream, queue, pool, format: None, clock, height: height as usize, row: width as usize * 4 };
        Ok((sink, name))
    }

    pub(crate) fn send(&mut self, bgra: &[u8], stride: usize) -> Result<bool> {
        // The extension takes buffers off the queue at three times the frame
        // rate. If the last one is still there, drop this one: queuing more
        // would only add delay.
        // SAFETY: plain queries on our queue.
        let (count, capacity) = unsafe { (self.queue.count(), self.queue.capacity()) };
        if count >= capacity {
            self.stalled += 1;
            if self.stalled.is_multiple_of(STALLED) && find(&self.uid) != Some(self.device) {
                return Err(missing());
            }
            return Ok(false);
        }
        self.stalled = 0;

        let pixels = self.fill(bgra, stride)?;
        if self.format.is_none() {
            let mut format: *const CMVideoFormatDescription = ptr::null();
            // SAFETY: valid image buffer and out-pointer; the result is +1.
            let status =
                unsafe { CMVideoFormatDescriptionCreateForImageBuffer(None, &pixels, NonNull::from(&mut format)) };
            match NonNull::new(format.cast_mut()) {
                // SAFETY: we own the +1 reference.
                Some(format) if status == 0 => self.format = Some(unsafe { CFRetained::from_raw(format) }),
                _ => return Err(Error::Os { call: "CMVideoFormatDescriptionCreateForImageBuffer", status }),
            }
        }
        let format = self.format.as_deref().expect("set above");

        // The extension stamps the frame it shows with this time, so it must
        // be the host clock now.
        // SAFETY: plain CoreMedia time calls.
        let mut timing = unsafe {
            CMSampleTimingInfo {
                duration: CMTime::new(1, 30),
                presentationTimeStamp: self.clock.time(),
                decodeTimeStamp: kCMTimeInvalid,
            }
        };
        let mut sample: *mut CMSampleBuffer = ptr::null_mut();
        // SAFETY: valid image buffer, format made from a pool buffer of the
        // same kind, and out-pointers. The sample comes back +1.
        let status = unsafe {
            CMSampleBuffer::create_for_image_buffer(
                None,
                &pixels,
                true,
                None,
                ptr::null_mut(),
                format,
                NonNull::from(&mut timing),
                NonNull::from(&mut sample),
            )
        };
        let Some(sample) = NonNull::new(sample).filter(|_| status == 0) else {
            return Err(Error::Os { call: "CMSampleBufferCreateForImageBuffer", status });
        };
        // SAFETY: on success the queue takes over our +1 reference and the
        // reader releases it. On failure it is still ours to release.
        let status = unsafe { self.queue.enqueue(sample.cast()) };
        if status != 0 {
            drop(unsafe { CFRetained::from_raw(sample) });
            return Ok(false);
        }
        Ok(true)
    }

    /// Copies the frame into a fresh pool buffer, row by row since the
    /// buffer's rows may be padded.
    fn fill(&self, bgra: &[u8], stride: usize) -> Result<CFRetained<CVPixelBuffer>> {
        let mut pixels: *mut CVPixelBuffer = ptr::null_mut();
        // SAFETY: valid pool and out-pointer; the buffer comes back +1.
        let status = unsafe { CVPixelBufferPool::create_pixel_buffer(None, &self.pool, NonNull::from(&mut pixels)) };
        let pixels = match NonNull::new(pixels) {
            // SAFETY: we own the +1 reference.
            Some(p) if status == kCVReturnSuccess => unsafe { CFRetained::from_raw(p) },
            _ => return Err(Error::Os { call: "CVPixelBufferPoolCreatePixelBuffer", status }),
        };
        // SAFETY: lock before writing through the base address; unlocked below.
        let status = unsafe { CVPixelBufferLockBaseAddress(&pixels, CVPixelBufferLockFlags::empty()) };
        if status != kCVReturnSuccess {
            return Err(Error::Os { call: "CVPixelBufferLockBaseAddress", status });
        }
        let base = CVPixelBufferGetBaseAddress(&pixels) as *mut u8;
        let dst_stride = CVPixelBufferGetBytesPerRow(&pixels);
        if !base.is_null() && dst_stride >= self.row {
            for y in 0..self.height {
                let src = &bgra[y * stride..y * stride + self.row];
                // SAFETY: the locked buffer holds `height` rows of `dst_stride`
                // bytes, and `src` is one row.
                unsafe { ptr::copy_nonoverlapping(src.as_ptr(), base.add(y * dst_stride), self.row) };
            }
        }
        // SAFETY: matches the lock above.
        unsafe { CVPixelBufferUnlockBaseAddress(&pixels, CVPixelBufferLockFlags::empty()) };
        Ok(pixels)
    }
}

impl Drop for Sink {
    fn drop(&mut self) {
        // SAFETY: stops the stream we started.
        unsafe { CMIODeviceStopStream(self.device, self.stream) };
    }
}

/// A pool of BGRA buffers backed by IOSurface, so the extension in another
/// process can read them without a copy.
fn pixel_pool(width: u32, height: u32) -> Result<CFRetained<CVPixelBufferPool>> {
    let format = CFNumber::new_i32(kCVPixelFormatType_32BGRA as i32);
    let (w, h) = (CFNumber::new_i32(width as i32), CFNumber::new_i32(height as i32));
    let surface = CFDictionary::<CFString, CFType>::empty();
    // SAFETY: CoreVideo's exported key constants.
    let keys: [&CFString; 4] = unsafe {
        [kCVPixelBufferPixelFormatTypeKey, kCVPixelBufferWidthKey, kCVPixelBufferHeightKey, kCVPixelBufferIOSurfacePropertiesKey]
    };
    let values: [&CFType; 4] = [format.as_ref(), w.as_ref(), h.as_ref(), surface.as_ref()];
    let attributes = CFDictionary::<CFString, CFType>::from_slices(&keys, &values);
    let mut pool: *mut CVPixelBufferPool = ptr::null_mut();
    // SAFETY: valid attribute dictionary and out-pointer; the pool comes back +1.
    let status = unsafe { CVPixelBufferPool::create(None, None, Some(attributes.as_opaque()), NonNull::from(&mut pool)) };
    match NonNull::new(pool) {
        // SAFETY: we own the +1 reference.
        Some(pool) if status == kCVReturnSuccess => Ok(unsafe { CFRetained::from_raw(pool) }),
        _ => Err(Error::Os { call: "CVPixelBufferPoolCreate", status }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn says_which_camera_would_not_start() {
        assert!(matches!(would_not_start(OWN_DEVICE_UID, false, -4), Error::OtherCopy));
        assert!(matches!(would_not_start(OWN_DEVICE_UID, true, -4), Error::Start(-4)));
        assert!(matches!(would_not_start(OBS_DEVICE_UID, false, -4), Error::ObsStart(-4)));
    }
}
