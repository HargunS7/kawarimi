# Kawarimi

Anime-style camera effects that work in your video calls. Kawarimi tracks
your body, hands and face on your own computer and draws effects over your
camera, such as scattering into a flock of crows and reappearing. Video call
apps pick up the result as a camera.

**Status: early.** It runs on Windows and macOS. iPhone and Android come next,
as apps that record clips with effects.

## Download

### Windows

For 64-bit Windows 11, or Windows 10 version 1809 or newer.

1. Get the `.exe` from
   [Kawarimi 1.0.0](https://github.com/HargunS7/kawarimi/releases/tag/v1.0.0)
   and open it.
2. Windows will probably warn you, because the installer is not signed. To go
   on, choose **More info**, then **Run anyway**.
3. Press **Yes** when Windows asks for permission: the installer adds the
   Kawarimi Camera, which calls use.

It has been tried on one Windows 11 laptop so far. Hand signs, sound and real
video calls have not been tested on Windows yet.

### Mac

For Macs with Apple silicon (M1 or later), on macOS 13.4 or newer.

1. Get the `.dmg` from
   [Kawarimi 0.1.0](https://github.com/HargunS7/kawarimi/releases/tag/v0.1.0),
   open it and drag Kawarimi to Applications.
2. Open Kawarimi. macOS will refuse, because the app is not signed with an
   Apple developer certificate or checked by Apple. To allow it, open **System
   Settings → Privacy & Security**, scroll down, press **Open Anyway**, and
   open it again.
3. Allow the camera when macOS asks.

Nothing leaves your computer: every model runs on your own machine.

## The window

Your camera picture fills it. The moves sit in a row along the bottom, with a
button for the one you used last above them. Top right shows whether the
camera, the room photo and calls are ready, and opens Settings. While others
cannot see you, the row turns red and a red frame goes round the window. The
compact button shrinks the window to sit beside a call.

## Vanishing

Press an effect's key, or click it, to vanish. Press **Space**, or any
effect's key, to come back.

| Key | Effect | |
|---|---|---|
| 1 | Crow Clone | You break up into a flock of crows |
| 2 | Substitution Jutsu | Smoke hides you, and leaves a log |
| 3 | Instant Transmission | One sharp cut with upright speed lines, over in a quarter second |
| 4 | Senbonzakura | A gust of blossom blows you away |
| 5 | Ember Burn | The picture burns away like paper |
| 6 | Flying Thunder God | A bolt, one bright flash, and you are gone |
| 7 | Kamui | The picture twists into your own eye |

Two also have a hand sign. Hold it for a moment to vanish, let go, and hold it
again to come back. Settings has a switch for them, and how long to hold.

- **Instant Transmission:** index and middle fingers together on your forehead,
  held for a second.
- **Crow Clone:** the Ram seal. Hands together and upright at your chest,
  index and middle fingers of both up, the rest folded, left thumb on top.

Instant Transmission can make a sound. Kawarimi comes without one: save it as
`teleport.mp3` in Kawarimi's folder, which is `%APPDATA%\Kawarimi` on Windows
and `~/Library/Application Support/Kawarimi` on a Mac. Only you hear it, not
the call. Settings has a switch.

While you are gone, a small picture in the corner of the preview shows you
what the camera still sees. Only you see it.

Choose **Take photo** or press **B** first, and step out of view: Kawarimi
takes a photo of your empty room, which the effects show while you are gone.
Without it, Kawarimi guesses what is behind you, and can leave smudges. Flying Thunder God turns the
whole picture white for a moment, once each way: leave it out in calls with
anyone sensitive to flashes.

## Hand powers

These stay on your hands as you move them. Hold a pose for a moment to start
one, or press its key to see it without the pose.

| Key | Power | Pose |
|---|---|---|
| Q | Rasengan | One hand flat, palm up, as if holding a ball |
| W | Chidori | One hand pointing down, fingers spread |
| E | Kamehameha | Hands cupped with wrists together; then push them at the camera |
| R | Power Aura | Both fists clenched, held apart |

For a flat hand, keep your right hand on your right and your left on your left:
Kawarimi goes by that to tell whether the palm is up or down.

The wave ends in a bright blast over the middle of the picture. Settings turns
each pose on or off, and can draw what the camera sees of your hands, which
helps when a pose will not take. Each hand is then labelled with what it is
read as: among others a fist, an open palm, the back of a hand, or a flat hand
with its palm up or down.

If it misreads your hands, choose **Teach my hands** in Settings and hold each
pose it asks for. It takes about half a minute, stays on your computer, in
`hands.txt` in Kawarimi's folder, and **Forget** removes it.

## Calls

**Windows:** keep Kawarimi open, and pick the camera called "Kawarimi Camera"
in Zoom, Meet or Discord. It needs nothing else.

**Mac:** Kawarimi uses [OBS Studio](https://obsproject.com) (tested with 33.0.1),
opened once with **Start Virtual Camera** clicked so that macOS
installs its camera. Kawarimi sends its picture to that camera, which apps
list as "OBS Virtual Camera". Kawarimi will get a camera of its own later.

## Build

To build it from source you need [Rust](https://rustup.rs). The tracking models are in `models/`;
`tools/convert_models.py` is how they were made.

```sh
cargo build --release
./target/release/kawarimi
```

The Windows version is on the
[`windows` branch](https://github.com/HargunS7/kawarimi/tree/windows). There,
`tools/windows/build_here.ps1` builds its installer, and installs what the
build needs.

On a Mac, run it from Terminal: macOS asks for camera access the first time. Or
`tools/make_app.sh` builds `target/Kawarimi.app`, to open like any other app.

The background model (`models/inpainting.onnx`, 99 MB) is too big for the
repository. Without it, parts of the room that Kawarimi has never seen are
blurred instead of guessed. To build it you need Python 3.12 and
[uv](https://docs.astral.sh/uv/); it downloads the original 208 MB model:

```sh
uv venv --python 3.12 tools/.venv
VIRTUAL_ENV=tools/.venv uv pip install -r tools/requirements.txt
tools/.venv/bin/python -I tools/convert_inpainting.py
```

## Names

Several effects are named after moves from anime and manga. Kawarimi is an
unofficial fan project: it is not affiliated with or endorsed by the owners of
those works, and uses none of their art or sounds.

## Licence

Kawarimi is free software under the GNU General Public License, version 3 or
later; see [LICENSE](LICENSE). The models and libraries it includes keep
their own licences; see [NOTICE](NOTICE).
