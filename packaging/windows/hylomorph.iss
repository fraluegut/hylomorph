; Hylomorph Studio's installer for Windows (Inno Setup 6): the launcher
; (packaging/launcher) installed for the current user, no administrator
; needed, with Start menu and desktop shortcuts and an uninstaller in
; Settings > Apps. The launcher installs the application itself at its
; first start (a few GB, in %LOCALAPPDATA%\Hylomorph).
;
;   iscc /DAppVersion=0.1.0b1 /DLauncher=..\..\dist\hylomorph-launcher-windows.exe ^
;        /O..\..\dist packaging\windows\hylomorph.iss
;
; Gives dist\Hylomorph-Setup-<version>.exe. The application updates
; itself by running a newer one with /SILENT (ui/updates_ui.py): it
; replaces the launcher and opens Hylomorph again.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef Launcher
  #define Launcher "..\..\dist\hylomorph-launcher-windows.exe"
#endif
#define AppName "Hylomorph Studio"
#define AppExe "Hylomorph.exe"

[Setup]
; Never change the AppId: it is how a newer setup finds the installed one.
AppId={{6F3C2A9E-8B1D-4E57-A0C4-3D9B7E52F1A8}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Hylomorph
AppPublisherURL=https://github.com/fraluegut/hylomorph-releases
AppUpdatesURL=https://github.com/fraluegut/hylomorph-releases/releases
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
DisableDirPage=auto
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputBaseFilename=Hylomorph-Setup-{#AppVersion}
SetupIconFile=..\..\src\hylomorph\resources\branding\hylomorph.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
WizardStyle=modern
; the launcher is compressed already
Compression=lzma2/fast
SolidCompression=no
CloseApplications=yes

[Languages]
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#Launcher}"; DestDir: "{app}"; DestName: "{#AppExe}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
; Not skipped when silent: an update opens Hylomorph again.
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall

[UninstallDelete]
; What the launcher installed (Python, the AI, COLMAP: a few GB). The
; projects are wherever the user saved them, never here.
Type: filesandordirs; Name: "{localappdata}\Hylomorph"
