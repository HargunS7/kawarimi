//! Puts the icon into the Windows program.

fn main() {
    println!("cargo:rerun-if-changed=../../assets/icon.ico");
    println!("cargo:rerun-if-changed=build.rs");
    let windows = std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "windows");
    // Only Windows has the tool that does it.
    if windows && cfg!(windows) {
        let mut resource = winresource::WindowsResource::new();
        resource.set_icon("../../assets/icon.ico").set("ProductName", "Kawarimi").set("FileDescription", "Kawarimi");
        if let Err(e) = resource.compile() {
            println!("cargo:warning=no icon: {e}");
        }
    }
}
