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
   [Kawarimi 1.0.0 for Windows](https://github.com/HargunS7/kawarimi/releases/tag/v1.0.0)
   and open it.
2. Windows will probably warn you, because the installer is not signed. To go
   on, choose **More info**, then **Run anyway**.
3. Press **Yes** when Windows asks for permission: the installer adds the
   Kawarimi Camera, which calls use.

This is an older version than the Mac's, with the first seven effects and the
first four hand powers below. The others have not been tried on Windows yet.

It has been tried on one Windows 11 laptop so far. Hand signs, sound and real
video calls have not been tested on Windows yet.

### Mac

For Macs with Apple silicon (M1 or later), on macOS 13.4 or newer. It has been
tried on one Mac so far, with macOS 27.

1. Get the `.dmg` from
   [Kawarimi 1.2.0 for Mac](https://github.com/HargunS7/kawarimi/releases/tag/v1.2.0-mac),
   open it and drag Kawarimi to Applications.
2. Open Kawarimi from Applications. Apple has checked it, so macOS only asks
   whether you want to open an app from the internet.
3. Allow the camera when macOS asks.
4. Allow the Kawarimi Camera, which calls use. Open **System Settings → General
   → Login Items & Extensions**, scroll down to Kawarimi, press the round **i**
   button beside it, and turn on its extension. The names differ a little
   between versions of macOS.
5. Close Kawarimi and open it again. Do the same with any call app that was
   already open: macOS shows a new camera only to apps opened after it.

After an update, Kawarimi asks to be closed and opened again once, for the same
reason.

Zoom, Meet, Discord and FaceTime have not been tested on a Mac yet.

Nothing leaves your computer: every model runs on your own machine.

## The window

Your camera picture fills it. The moves sit in two rows along the bottom, with
a button for the one you used last above them. Top right shows whether the
camera, the room photo and calls are ready, and opens Settings. While others
cannot see you, the rows turn red and a red frame goes round the window. The
compact button shrinks the window to sit beside a call.

Point at a move for a picture of it, how to do it, and a drawing of its hand
sign. While you hold one that has another step, such as dropping the thumb of
the Spirit Gun, the window tells you what comes next.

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
| 8 | Infinite Void | Space swallows the room, and you with it |
| A | Shadow Exchange | You turn to shadow and sink into the floor |
| S | Cleave | Unseen cuts cross the picture, and you fall apart along them |
| D | Decay | You crumble to dust, which the wind takes |
| F | Flash Step | Gone to the side, with only afterimages left |
| G | Kyoka Suigetsu | The picture was a mirror, and it breaks |
| H | Hydrification | You turn to clear water, and fall |
| J | Portal | A ring of sparks opens, and takes you |
| K | Glitch | You drop out a block at a time, like a bad signal |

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
| T | Hollow Purple | An OK sign with each hand, blue and red, held apart; then bring them together and let it go by itself |
| Y | Spirit Gun | A finger gun with the thumb up; it grows as you hold it. Drop the thumb or kick the hand up to fire |
| U | Mystic Shield | Index and little finger up, the others folded |
| I | Heart Hands | A heart made with both hands |

For a flat hand, keep your right hand on your right and your left on your left:
Kawarimi goes by that to tell whether the palm is up or down.

Kamehameha and Hollow Purple each end in one bright blast over the middle of
the picture, Hollow Purple after a moment of darkness. Settings turns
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

**Mac:** the same, once you have allowed the Kawarimi Camera (see
[Download](#mac)). Open Kawarimi before the call app. It no longer needs OBS
Studio.

## Build

To build it from source you need [Rust](https://rustup.rs). The tracking models are in `models/`;
`tools/convert_models.py` is how they were made.

```sh
cargo build --release
./target/release/kawarimi
```

On Windows, `tools/windows/build_here.ps1` builds the installer, and installs
what the build needs. It builds the newest code on the
[`windows` branch](https://github.com/HargunS7/kawarimi/tree/windows), not your
own copy.

On a Mac, run it from Terminal: macOS asks for camera access the first time. Or
`tools/make_app.sh` builds `target/Kawarimi.app`, to open like any other app.

Built that way, it has no camera of its own, and calls need
[OBS Studio](https://obsproject.com), whose virtual camera it then uses. Apple
allows a camera only from a paid developer team: with one signed in to Xcode,
`KAWARIMI_TEAM=ID tools/make_app.sh` builds it in.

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
