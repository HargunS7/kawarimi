//! Small OS-specific pieces.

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
        #[cfg(not(target_os = "macos"))]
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
