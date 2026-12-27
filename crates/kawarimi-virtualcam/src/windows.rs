//! Kawarimi's own camera on Windows: a DirectShow filter built from Softcam
//! (https://github.com/tshino/softcam, MIT), which the installer registers.
//! The filter runs inside the video-call app; this side hands it frames
//! through the few functions its DLL exports.

use std::ffi::c_void;
use std::os::windows::ffi::OsStringExt;
use std::path::PathBuf;

use windows_sys::Win32::Foundation::{FreeLibrary, HMODULE};
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows_sys::Win32::System::Registry::{HKEY_CLASSES_ROOT, RRF_RT_REG_SZ, RegGetValueW};

use crate::{Error, Result};

/// The camera's class, as tools/build_windows_camera.py builds it in.
const CLASS: &str = "{3CBC0904-D12C-4D5C-940D-75178E8F1A1B}";

type Create = unsafe extern "C" fn(i32, i32, f32) -> *mut c_void;
type Delete = unsafe extern "C" fn(*mut c_void);
type Send_ = unsafe extern "C" fn(*mut c_void, *const c_void);

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

/// Where the installed camera's DLL is, from where Windows was told of it.
fn registered() -> Option<PathBuf> {
    let key = wide(&format!("CLSID\\{CLASS}\\InprocServer32"));
    let mut text = [0u16; 1024];
    let mut bytes = size_of_val(&text) as u32;
    // SAFETY: the key is a terminated string, and `bytes` is the room in
    // `text`.
    let status = unsafe { RegGetValueW(HKEY_CLASSES_ROOT, key.as_ptr(), std::ptr::null(), RRF_RT_REG_SZ, std::ptr::null_mut(), text.as_mut_ptr().cast(), &mut bytes) };
    if status != 0 {
        return None;
    }
    let length = text.iter().position(|&c| c == 0).unwrap_or(text.len());
    Some(PathBuf::from(std::ffi::OsString::from_wide(&text[..length]))).filter(|path| path.is_file())
}

/// The camera's library, loaded.
struct Library(HMODULE);

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: loaded by us, and nothing from it is used after this.
        unsafe { FreeLibrary(self.0) };
    }
}

pub(crate) struct Sink {
    camera: *mut c_void,
    delete: Delete,
    send: Send_,
    /// The frame as the camera takes it: BGR, top row first.
    bgr: Vec<u8>,
    width: usize,
    height: usize,
    _library: Library,
}

// SAFETY: the camera is used by one thread at a time, and the library's
// functions do not care which.
unsafe impl std::marker::Send for Sink {}

impl Sink {
    pub(crate) fn open(width: u32, height: u32) -> Result<(Sink, String)> {
        let path = registered().ok_or(Error::NotInstalled)?;
        let path = wide(&path.to_string_lossy());
        // SAFETY: the path is terminated; the exports have these types in
        // softcam.h.
        unsafe {
            let module = LoadLibraryW(path.as_ptr());
            if module.is_null() {
                return Err(Error::NotInstalled);
            }
            let library = Library(module);
            let (Some(create), Some(delete), Some(send)) =
                (GetProcAddress(module, c"scCreateCamera".as_ptr().cast()), GetProcAddress(module, c"scDeleteCamera".as_ptr().cast()), GetProcAddress(module, c"scSendFrame".as_ptr().cast()))
            else {
                return Err(Error::NotInstalled);
            };
            let create: Create = std::mem::transmute(create);
            let delete: Delete = std::mem::transmute(delete);
            let send: Send_ = std::mem::transmute(send);
            // A frame rate of 0: each frame goes as soon as it is sent.
            let camera = create(width as i32, height as i32, 0.0);
            if camera.is_null() {
                return Err(Error::InUse);
            }
            let (width, height) = (width as usize, height as usize);
            let sink = Sink { camera, delete, send, bgr: vec![0; width * height * 3], width, height, _library: library };
            Ok((sink, crate::CAMERA_NAME.into()))
        }
    }

    pub(crate) fn send(&mut self, bgra: &[u8], stride: usize) -> Result<bool> {
        let row = self.width * 4;
        for (y, out) in self.bgr.chunks_exact_mut(self.width * 3).take(self.height).enumerate() {
            for (to, from) in out.as_chunks_mut::<3>().0.iter_mut().zip(bgra[y * stride..][..row].as_chunks::<4>().0) {
                to.copy_from_slice(&from[..3]);
            }
        }
        // SAFETY: `bgr` is a whole frame of the size the camera was made with.
        unsafe { (self.send)(self.camera, self.bgr.as_ptr().cast()) };
        Ok(true)
    }
}

impl Drop for Sink {
    fn drop(&mut self) {
        // SAFETY: made by `create` and not used again. Runs before the
        // library is let go.
        unsafe { (self.delete)(self.camera) };
    }
}
