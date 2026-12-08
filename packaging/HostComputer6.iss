; EV1 睡眠监测上位机 —— Windows 10/11 64-bit 安装包
; 编译：ISCC.exe packaging/HostComputer6.iss
; 依赖 PyInstaller onedir 产物 dist/HostComputer6/（自带 Python 与全部第三方库）
; 安装到用户目录而非 Program Files：普通办公电脑无管理员权限时，
; logs/ 与 records/ 仍需可写（main.py 的 ROOT = exe 所在目录）。

#define MyAppName "燃元 EV1 睡眠监测上位机"
#define MyAppVersion "1.0"
#define MyAppPublisher "燃元科技"
#define MyExeName "HostComputer6.exe"
#define MySourceDir "..\dist\HostComputer6"

[Setup]
AppId={{8B3F0C1E-4A2D-4F6B-9C11-7E5D2A0B6F31}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\HostComputer6
DefaultGroupName={#MyAppName}
OutputDir=..\output\installer
OutputBaseFilename=EV1_HostComputer6_Windows_x64_setup
SetupIconFile=
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
DirExistsWarning=no
UninstallDisplayIcon={app}\{#MyExeName}
UninstallDisplayName={#MyAppName} {#MyAppVersion}
DisableProgramGroupPage=yes

[Languages]
; winget 安装的 Inno Setup 用户版不含 ChineseSimplified.isl，
; 这里只用随编译器自带的默认英文向导（程序界面本身是中文）。
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; GroupDescription: "附加任务:"
Name: "quicklaunchicon"; Description: "创建快速启动栏快捷方式"; GroupDescription: "附加任务:"; Flags: unchecked

[Files]
; 整个 onedir 目录（含 exe、_internal 依赖、config/ 全部配置），不加 SkipIfSourceDoesntExist：
; 缺任何一项都是打包失败，宁可编译报错也不要发出跑不起来的安装包。
Source: "{#MySourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyExeName}"; WorkingDir: "{app}"
Name: "{group}\卸载 {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyExeName}"; Description: "立即启动上位机"; Flags: nowait postinstall skipifsilent

; 运行期生成的 records/ logs/ capture/ 不由卸载器删除，避免误删实测记录。
