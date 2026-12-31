# Installs the built installer on a build machine and tries what can be tried
# without a real camera: the Kawarimi Camera (send a test picture, read it back
# the way a call app would) and the installed app on a still picture, up to the
# camera. Pictures and logs are left in shots\.
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force shots | Out-Null

# The newest: a folder built in before also holds older versions.
$setup = Get-ChildItem target\windows\Kawarimi-*-setup.exe | Sort-Object LastWriteTime | Select-Object -Last 1
$install = Start-Process $setup -ArgumentList '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/LOG=shots\install.log' -Wait -PassThru
if ($install.ExitCode -ne 0) { throw "the installer failed with $($install.ExitCode)" }
$app = "$env:ProgramFiles\Kawarimi"

$devices = cmd /c "ffmpeg -hide_banner -list_devices true -f dshow -i dummy 2>&1"
$devices | Set-Content shots\devices.txt
if (-not ($devices -match 'Kawarimi Camera')) { throw 'the Kawarimi Camera is not listed' }

function Read-Camera($name) {
    ffmpeg -hide_banner -loglevel error -y -f dshow -video_size 1280x720 -i video="Kawarimi Camera" -frames:v 1 -update 1 "shots\$name"
    if ($LASTEXITCODE -ne 0) { throw "could not read the camera for $name" }
}

$pattern = Start-Process target\release\examples\pattern.exe -ArgumentList '20' -PassThru -RedirectStandardOutput shots\pattern.log -RedirectStandardError shots\pattern.err
Start-Sleep 4
Read-Camera 'camera-pattern.png'
# `python` on a fresh Windows PC may only be a link to the Store.
$python = if (Get-Command py -ErrorAction SilentlyContinue) { 'py' } else { 'python' }
& $python tools\windows\check_pattern.py shots\camera-pattern.png
if ($LASTEXITCODE -ne 0) { throw 'the picture did not come through the camera as sent' }
$pattern.WaitForExit()

# The installed app, drawing its window states with no window or camera.
$offline = Start-Process "$app\kawarimi.exe" -ArgumentList '--offline', 'shots', '--scenes', 'ui' -PassThru -Wait -RedirectStandardOutput shots\offline.log -RedirectStandardError shots\offline.err
if ($offline.ExitCode -ne 0) { throw "drawing the window failed with $($offline.ExitCode)" }

# And running, on a still picture, feeding the camera.
ffmpeg -hide_banner -loglevel error -y -i crates\kawarimi-vision\tests\data\victory.jpg -vf 'scale=1280:720' -pix_fmt bgr24 shots\still.bmp
$env:KAWARIMI_MUTE = '1'
$env:KAWARIMI_STILL_TO_CAMERA = '1'
$run = Start-Process "$app\kawarimi.exe" -ArgumentList '--still', 'shots\still.bmp', '--trigger-at', '14', '--quit-after', '22' -PassThru -RedirectStandardOutput shots\run.log -RedirectStandardError shots\run.err
# Without its handle, Windows PowerShell forgets the exit code.
$null = $run.Handle
Start-Sleep 11
Read-Camera 'camera-app.png'
Start-Sleep 6
Read-Camera 'camera-app-gone.png'
if (-not $run.WaitForExit(60000)) { $run.Kill(); throw 'the app did not quit' }
Get-Content shots\run.log
if ($run.ExitCode -ne 0) { throw "the app failed with $($run.ExitCode)" }
