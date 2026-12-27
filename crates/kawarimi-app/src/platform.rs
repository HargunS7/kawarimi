//! Small OS-specific pieces.

use std::path::PathBuf;

/// Where the app keeps the user's own files.
pub fn data_dir() -> Option<PathBuf> {
    let (base, under) = if cfg!(target_os = "macos") {
        ("HOME", "Library/Application Support/Kawarimi")
    } else if cfg!(windows) {
        ("APPDATA", "Kawarimi")
    } else {
        ("HOME", ".local/share/kawarimi")
    };
    Some(PathBuf::from(std::env::var_os(base)?).join(under))
}

/// How soon a thread should be run.
#[derive(Clone, Copy)]
pub enum Urgency {
    /// It feeds what the user sees.
    Now,
    /// It can wait for everything else.
    Later,
}

/// Tells the OS how soon to run the calling thread.
pub fn set_urgency(urgency: Urgency) {
    #[cfg(target_os = "macos")]
    {
        const USER_INTERACTIVE: u32 = 0x21;
        const UTILITY: u32 = 0x11;
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        let class = match urgency {
            Urgency::Now => USER_INTERACTIVE,
            Urgency::Later => UTILITY,
        };
        // SAFETY: changes only the calling thread's scheduling class.
        unsafe { pthread_set_qos_class_self_np(class, 0) };
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_BELOW_NORMAL};
        let priority = match urgency {
            Urgency::Now => THREAD_PRIORITY_ABOVE_NORMAL,
            Urgency::Later => THREAD_PRIORITY_BELOW_NORMAL,
        };
        // SAFETY: changes only the calling thread's priority.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    let _ = urgency;
}

/// While alive, tells the OS that the app does latency-critical work for
/// the user (live video), so it should not slow the app down to save power,
/// for example with App Nap or timer coalescing.
pub struct Responsive {
    #[cfg(target_os = "macos")]
    activity: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_foundation::NSObjectProtocol>>,
}

impl Responsive {
    pub fn begin() -> Self {
        #[cfg(target_os = "macos")]
        {
            use objc2_foundation::{NSActivityOptions, NSProcessInfo, NSString};
            let reason = NSString::from_str("Processing live camera video");
            let options = NSActivityOptions::UserInitiatedAllowingIdleSystemSleep | NSActivityOptions::LatencyCritical;
            let activity = NSProcessInfo::processInfo().beginActivityWithOptions_reason(options, &reason);
            Self { activity }
        }
        #[cfg(windows)]
        {
            // Windows 11 slows programs it thinks no one is looking at, which
            // this one is, through the call, when its window is hidden.
            use windows_sys::Win32::System::Threading::{
                GetCurrentProcess, PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_STATE, ProcessPowerThrottling, SetProcessInformation,
            };
            let state = PROCESS_POWER_THROTTLING_STATE { Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION, ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED, StateMask: 0 };
            // SAFETY: the structure is the one this class of information takes,
            // with its size.
            unsafe { SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, (&raw const state).cast(), size_of_val(&state) as u32) };
            Self {}
        }
        #[cfg(not(any(target_os = "macos", windows)))]
        Self {}
    }
}

impl Drop for Responsive {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        // SAFETY: `activity` came from beginActivityWithOptions:reason:.
        unsafe {
            objc2_foundation::NSProcessInfo::processInfo().endActivity(&self.activity)
        };
    }
}

/// Whether the system asks apps for less movement (Reduce Motion).
pub fn reduce_motion() -> bool {
    #[cfg(target_os = "macos")]
    {
        use objc2::runtime::AnyObject;
        use objc2::{class, msg_send};
        // SAFETY: NSWorkspace's shared instance answers this with a BOOL; the
        // app is linked with AppKit by its window library.
        unsafe {
            let workspace: *mut AnyObject = msg_send![class!(NSWorkspace), sharedWorkspace];
            !workspace.is_null() && msg_send![workspace, accessibilityDisplayShouldReduceMotion]
        }
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::UI::WindowsAndMessaging::{SPI_GETCLIENTAREAANIMATION, SystemParametersInfoW};
        let mut animate: i32 = 1;
        // SAFETY: this setting is read as one BOOL.
        let read = unsafe { SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, (&raw mut animate).cast(), 0) };
        read != 0 && animate == 0
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    false
}
