# Builds Kawarimi's Windows installer on this PC, installs it and tries it,
# the real webcam included. Run it in an administrator PowerShell:
#
#   powershell -ExecutionPolicy Bypass -File build_here.ps1
#
# It installs what the build needs with winget (Git, Rust, Visual Studio's C++
# build tools, Python, Inno Setup, FFmpeg): several GB, the first time. On the
# Desktop it leaves the installer and kawarimi-report.zip, which holds the log
# and pictures taken by the tests. The pictures named camera-real show what
# your webcam saw.

#Requires -RunAsAdministrator
$ErrorActionPreference = 'Stop'
# How the lines given to cmd below are quoted, in PowerShell 7 too.
$PSNativeCommandArgumentPassing = 'Legacy'
$ProgressPreference = 'SilentlyContinue'

$work = Join-Path $env:USERPROFILE 'kawarimi-build'
$repo = Join-Path $work 'kawarimi'
$log = Join-Path $work 'build.log'
$desktop = [Environment]::GetFolderPath('Desktop')
New-Item -ItemType Directory -Force $work | Out-Null
Set-Content $log "Kawarimi build, $(Get-Date)"

function Say($text) {
    Write-Host "`n== $text" -ForegroundColor Cyan
    Add-Content $log "`n== $text"
}

# Runs a command line, showing and logging everything, and stops if it fails.
function Run($line) {
    Add-Content $log "> $line"
    cmd /c "$line 2>&1" | ForEach-Object { Write-Host $_; Add-Content $log $_ }
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $line" }
}

# Picks up the PATH that installers have just changed.
function Update-Path {
    $env:Path = @([Environment]::GetEnvironmentVariable('Path', 'Machine'),
        [Environment]::GetEnvironmentVariable('Path', 'User'),
        "$env:USERPROFILE\.cargo\bin") -join ';'
}

function Install($id, $extra) {
    Say "Checking $id"
    # winget fails when the package is already there, so what matters is
    # whether the tool is found afterwards.
    cmd /c "winget install --id $id --exact --source winget --silent --accept-package-agreements --accept-source-agreements $extra 2>&1" |
        ForEach-Object { Add-Content $log $_ }
    Update-Path
}

function Need($command) {
    if (-not (Get-Command $command -ErrorAction SilentlyContinue)) {
        throw "$command is still not found. Close this window, open a new administrator PowerShell, and run the script again."
    }
}

try {
    if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64') { throw "this needs a 64-bit Intel or AMD PC, not $env:PROCESSOR_ARCHITECTURE" }
    $free = (Get-PSDrive ($env:SystemDrive[0])).Free / 1GB
    Say ("Free disk space: {0:N0} GB" -f $free)
    Write-Host 'Do not click inside this window: that pauses it. If its title says "Select", press Esc.' -ForegroundColor Yellow
    if ($free -lt 20) { throw 'at least 20 GB of free disk space is needed' }
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        throw 'winget is missing: install "App Installer" from the Microsoft Store, then run this again'
    }

    Install 'Git.Git' ''
    Install 'Rustlang.Rustup' ''
    Install 'Python.Python.3.12' ''
    Install 'JRSoftware.InnoSetup' ''
    # For the whole PC: winget will not install it for one user from an
    # administrator window.
    if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) { Install 'Gyan.FFmpeg' '--scope machine' }
    Install 'Microsoft.VisualStudio.2022.BuildTools' '--override "--wait --quiet --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"'
    foreach ($tool in 'git', 'rustup', 'cargo', 'py', 'ffmpeg') { Need $tool }

    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $msbuild = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -find 'MSBuild\**\Bin\MSBuild.exe' | Select-Object -First 1
    if (-not $msbuild) {
        throw 'Visual Studio has no C++ build tools. Open "Visual Studio Installer", add "Desktop development with C++", and run this again.'
    }
    $env:Path = "$(Split-Path $msbuild);$env:Path"
    $iscc = @("${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe") |
        Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $iscc) { throw 'Inno Setup was not found' }

    Say 'Getting the source'
    if (Test-Path "$repo\.git") {
        Run "git -C `"$repo`" fetch --quiet origin windows"
        Run "git -C `"$repo`" reset --quiet --hard origin/windows"
    } else {
        Run "git clone --quiet --branch windows https://github.com/HargunS7/kawarimi.git `"$repo`""
    }
    Set-Location $repo

    if (-not (Test-Path 'models\inpainting.onnx')) {
        Say 'Making the background model (downloads about 200 MB)'
        Run 'py -3.12 -m venv .venv-model'
        Run '.venv-model\Scripts\python.exe -m pip install --quiet numpy==2.5.5 onnx==1.23.2 onnxruntime==1.32.0 onnxsim==0.8.1'
        Run '.venv-model\Scripts\python.exe tools\convert_inpainting.py'
    }

    Say 'Building and testing (the first time takes a while)'
    Run 'rustup default stable'
    Run 'ffmpeg -hide_banner -loglevel error -y -f lavfi -i color=red:s=1280x360 -f lavfi -i color=blue:s=1280x360 -filter_complex vstack -t 2 -r 30 -c:v libx264 -pix_fmt yuv420p target-halves.mp4'
    $env:KAWARIMI_TEST_VIDEO = Join-Path $repo 'target-halves.mp4'
    Run 'cargo test --release --workspace -- --test-threads=2 --nocapture'
    Remove-Item Env:KAWARIMI_TEST_VIDEO
    Run 'cargo build --release -p kawarimi-app'
    Run 'cargo build --release -p kawarimi-virtualcam --example pattern'

    Say 'Packaging'
    Get-Process kawarimi -ErrorAction SilentlyContinue | Stop-Process
    Run 'py -3.12 tools\package_windows.py'
    New-Item -ItemType Directory -Force target\windows\redist | Out-Null
    foreach ($arch in 'x64', 'x86') {
        Invoke-WebRequest "https://aka.ms/vs/17/release/vc_redist.$arch.exe" -OutFile "target\windows\redist\vc_redist.$arch.exe" -UseBasicParsing
    }
    $version = (Select-String -Path Cargo.toml -Pattern '^version = "(.+)"').Matches[0].Groups[1].Value
    & $iscc /Q "/DVersion=$version" tools\windows\kawarimi.iss
    if ($LASTEXITCODE -ne 0) { throw 'the installer did not build' }
    Copy-Item "target\windows\Kawarimi-$version-windows-x64-setup.exe" $desktop -Force
    Say "The installer is on your Desktop: Kawarimi-$version-windows-x64-setup.exe"

    Say 'Installing and testing it'
    if (Test-Path shots) { Remove-Item -Recurse -Force shots }
    Run 'powershell -NoProfile -ExecutionPolicy Bypass -File tools\windows\test_installed.ps1'

    Say 'Trying your webcam for 20 seconds. Sit in front of it.'
    $env:KAWARIMI_MUTE = '1'
    $run = Start-Process "$env:ProgramFiles\Kawarimi\kawarimi.exe" -ArgumentList '--trigger-at', '12', '--quit-after', '22' -PassThru -RedirectStandardOutput shots\real-run.log -RedirectStandardError shots\real-run.err
    Start-Sleep 9
    Run 'ffmpeg -hide_banner -loglevel error -y -f dshow -video_size 1280x720 -i video="Kawarimi Camera" -frames:v 1 -update 1 shots\camera-real.png'
    Start-Sleep 6
    Run 'ffmpeg -hide_banner -loglevel error -y -f dshow -video_size 1280x720 -i video="Kawarimi Camera" -frames:v 1 -update 1 shots\camera-real-gone.png'
    if (-not $run.WaitForExit(60000)) { $run.Kill(); throw 'the app did not quit' }
    Get-Content shots\real-run.log, shots\real-run.err | ForEach-Object { Write-Host $_; Add-Content $log $_ }
    if (-not (Select-String -Path shots\real-run.log -Pattern '^camera: ' -Quiet)) { throw 'the app did not open your webcam' }

    Say 'Everything passed'
} catch {
    Say "STOPPED: $_"
} finally {
    Remove-Item Env:KAWARIMI_MUTE -ErrorAction SilentlyContinue
    $report = @($log)
    if (Test-Path "$repo\shots") { $report += "$repo\shots" }
    Compress-Archive -Path $report -DestinationPath "$desktop\kawarimi-report.zip" -Force
    Write-Host "`nThe report is on your Desktop: kawarimi-report.zip"
}
