; The Windows installer, built by Inno Setup from target/windows:
;   iscc /DVersion=0.1.0 tools\windows\kawarimi.iss
; It puts the app in Program Files and adds the Kawarimi Camera, which is why
; it asks to run as administrator.

#ifndef Version
  #define Version "0.1.0"
#endif
#define Built "..\..\target\windows"

[Setup]
AppId={{3664BF27-A855-474E-845B-53D05272EC65}
AppName=Kawarimi
AppVersion={#Version}
AppPublisherURL=https://github.com/HargunS7/kawarimi
DefaultDirName={autopf}\Kawarimi
DisableProgramGroupPage=yes
PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
Compression=lzma2
SolidCompression=yes
OutputDir={#Built}
OutputBaseFilename=Kawarimi-{#Version}-windows-x64-setup
SetupIconFile=..\..\assets\icon.ico
UninstallDisplayIcon={app}\kawarimi.exe
CloseApplications=yes

[Tasks]
Name: "desktopicon"; Description: "Add a desktop icon"; Flags: unchecked

[Files]
Source: "{#Built}\app\*"; DestDir: "{app}"; Excludes: "camera\*"; Flags: recursesubdirs ignoreversion
Source: "{#Built}\app\camera\KawarimiCamera64.dll"; DestDir: "{app}\camera"; Flags: ignoreversion 64bit regserver restartreplace uninsrestartdelete
Source: "{#Built}\app\camera\KawarimiCamera32.dll"; DestDir: "{app}\camera"; Flags: ignoreversion 32bit regserver restartreplace uninsrestartdelete
; Microsoft's C++ libraries, which the app and the camera use.
Source: "{#Built}\redist\vc_redist.x64.exe"; DestDir: "{tmp}"; Flags: deleteafterinstall
Source: "{#Built}\redist\vc_redist.x86.exe"; DestDir: "{tmp}"; Flags: deleteafterinstall

[Icons]
Name: "{autoprograms}\Kawarimi"; Filename: "{app}\kawarimi.exe"
Name: "{autodesktop}\Kawarimi"; Filename: "{app}\kawarimi.exe"; Tasks: desktopicon

[Run]
Filename: "{tmp}\vc_redist.x64.exe"; Parameters: "/install /quiet /norestart"; StatusMsg: "Installing Microsoft C++ libraries..."
Filename: "{tmp}\vc_redist.x86.exe"; Parameters: "/install /quiet /norestart"; StatusMsg: "Installing Microsoft C++ libraries..."
Filename: "{app}\kawarimi.exe"; Description: "Open Kawarimi"; Flags: postinstall nowait skipifsilent runasoriginaluser
