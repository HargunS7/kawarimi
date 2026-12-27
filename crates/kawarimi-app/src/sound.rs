//! The sound of Instant Transmission, from the user's own file if they have one.
//!
//! Kawarimi comes without one: it plays the file at [`file`], if there is one.
//! Only this computer hears it, as other apps get the picture and no sound.

use std::path::PathBuf;

/// Where the sound is looked for.
pub fn file() -> Option<PathBuf> {
    Some(PathBuf::from(std::env::var_os("HOME")?).join("Library/Application Support/Kawarimi/teleport.mp3"))
}

/// Plays it, without waiting for it to end.
pub fn teleport() {
    // KAWARIMI_MUTE keeps test runs quiet.
    if !cfg!(target_os = "macos") || std::env::var_os("KAWARIMI_MUTE").is_some() {
        return;
    }
    let Some(path) = file().filter(|p| p.is_file()) else { return };
    println!("sound: playing {}", path.display());
    std::thread::spawn(move || {
        if let Err(e) = std::process::Command::new("/usr/bin/afplay").arg(path).status() {
            eprintln!("sound: {e}");
        }
    });
}
