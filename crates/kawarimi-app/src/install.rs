//! Asks macOS to install the camera that comes inside the app. It does nothing
//! in builds without one, such as those not signed with an Apple developer
//! certificate. macOS asks the user to allow it the first time, and replaces
//! an older one with this app's.

#[cfg(target_os = "macos")]
pub fn camera() {
    use objc2_foundation::NSBundle;

    const ID: &str = "io.github.hargunS7.kawarimi.camera";
    let inside = NSBundle::mainBundle().bundlePath().to_string();
    if std::path::Path::new(&inside).join(format!("Contents/Library/SystemExtensions/{ID}.systemextension")).is_dir() {
        macos::activate(ID);
    }
}

#[cfg(not(target_os = "macos"))]
pub fn camera() {}

#[cfg(target_os = "macos")]
mod macos {
    use dispatch2::DispatchQueue;
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2::{AnyThread, define_class, msg_send};
    use objc2_foundation::{NSError, NSObject, NSObjectProtocol, NSString};
    use objc2_system_extensions::{
        OSSystemExtensionManager, OSSystemExtensionProperties, OSSystemExtensionReplacementAction, OSSystemExtensionRequest, OSSystemExtensionRequestDelegate, OSSystemExtensionRequestResult,
    };

    define_class!(
        // SAFETY: NSObject has no rules for subclasses, and this has no Drop.
        #[unsafe(super(NSObject))]
        #[name = "KawarimiCameraInstall"]
        struct Delegate;

        unsafe impl NSObjectProtocol for Delegate {}

        unsafe impl OSSystemExtensionRequestDelegate for Delegate {
            #[unsafe(method(request:actionForReplacingExtension:withExtension:))]
            fn replacing(&self, _request: &OSSystemExtensionRequest, _old: &OSSystemExtensionProperties, _new: &OSSystemExtensionProperties) -> OSSystemExtensionReplacementAction {
                OSSystemExtensionReplacementAction::Replace
            }

            #[unsafe(method(requestNeedsUserApproval:))]
            fn needs_approval(&self, _request: &OSSystemExtensionRequest) {
                println!("camera install: waiting for the user to allow it in System Settings");
            }

            #[unsafe(method(request:didFinishWithResult:))]
            fn finished(&self, _request: &OSSystemExtensionRequest, result: OSSystemExtensionRequestResult) {
                println!("camera install: done ({})", result.0);
            }

            #[unsafe(method(request:didFailWithError:))]
            fn failed(&self, _request: &OSSystemExtensionRequest, error: &NSError) {
                eprintln!("camera install: {}", error.localizedDescription());
            }
        }
    );

    pub(super) fn activate(id: &str) {
        // SAFETY: the initialiser of NSObject.
        let delegate: Retained<Delegate> = unsafe { msg_send![Delegate::alloc(), init] };
        // SAFETY: plain calls; the answers come on the main queue, and the
        // request and its delegate are kept for as long as the app runs.
        unsafe {
            let request = OSSystemExtensionRequest::activationRequestForExtension_queue(&NSString::from_str(id), DispatchQueue::main());
            request.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
            OSSystemExtensionManager::sharedManager().submitRequest(&request);
            std::mem::forget((request, delegate));
        }
    }
}
