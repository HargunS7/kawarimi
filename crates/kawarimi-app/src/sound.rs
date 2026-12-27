//! The sound of Instant Transmission, from the user's own file if they have one.
//!
//! Kawarimi comes without one: it plays the file at [`file`], if there is one.
//! Only this computer hears it, as other apps get the picture and no sound.

use std::path::PathBuf;

/// Where the sound is looked for.
pub fn file() -> Option<PathBuf> {
    Some(crate::platform::data_dir()?.join("teleport.mp3"))
}

/// Plays it, without waiting for it to end.
pub fn teleport() {
    // KAWARIMI_MUTE keeps test runs quiet.
    if std::env::var_os("KAWARIMI_MUTE").is_some() {
        return;
    }
    let Some(path) = file().filter(|p| p.is_file()) else { return };
    println!("sound: playing {}", path.display());
    std::thread::spawn(move || play(&path));
}

/// Plays a file to its end.
#[cfg(not(windows))]
fn play(path: &std::path::Path) {
    if cfg!(target_os = "macos")
        && let Err(e) = std::process::Command::new("/usr/bin/afplay").arg(path).status()
    {
        eprintln!("sound: {e}");
    }
}

/// Plays a file to its end, through Windows' media control interface, which
/// reads MP3 and belongs to the thread that opens it.
#[cfg(windows)]
fn play(path: &std::path::Path) {
    use windows_sys::Win32::Media::Multimedia::mciSendStringW;

    // Each sound has its own name, so one can start while another plays.
    let name = format!("kawarimi{:?}", std::thread::current().id()).replace(['(', ')'], "");
    let send = |command: String| {
        let command: Vec<u16> = command.encode_utf16().chain([0]).collect();
        // SAFETY: a terminated string, and no reply asked for.
        let error = unsafe { mciSendStringW(command.as_ptr(), std::ptr::null_mut(), 0, std::ptr::null_mut()) };
        if error != 0 {
            eprintln!("sound: error {error}");
        }
        error == 0
    };
    if send(format!("open \"{}\" type mpegvideo alias {name}", path.display())) {
        send(format!("play {name} wait"));
        send(format!("close {name}"));
    }
}
