# -*- mode: python ; coding: utf-8 -*-
"""EV1 上位机打包配置（ev1/ 分层目录结构）。

结构变更说明（2026-11-20）：
  ev1/ 按职责分为 algorithm/protocol/source/storage/sync/transport/ui 七个子目录，
  模块仍以平级名 import，靠各入口把子目录加进 sys.path。本文件的 SOURCE_DIRS
  与 ev1_paths.ev1_dirs() 保持一致（spec 不能 import 项目模块，故内联）。
  旧的 --old 入口与遗留单通道工具已删除，不再需要排除项。

打包：pyinstaller packaging/HostComputer6.spec --noconfirm
"""

from pathlib import Path

PROJECT_ROOT = Path(SPECPATH).parent

APP_NAME = "HostComputer6"
ENTRY_SCRIPT = PROJECT_ROOT / "main.py"
EV1_DIR = PROJECT_ROOT / "ev1"

SOURCE_DIRS = [PROJECT_ROOT]
# 与 ev1_paths.ev1_dirs() 保持一致：源码树有 ev1/ 才展开子目录。
if EV1_DIR.is_dir():
    SOURCE_DIRS.append(EV1_DIR)
    SOURCE_DIRS += sorted(p for p in EV1_DIR.iterdir() if p.is_dir() and not p.name.startswith("__"))

datas = []
# 只分发默认配置，不把本机的 device_ids.json 带到其它测试电脑。
# 目标路径与冻结后的 config_loader.CONFIG_DIR（exe/ev1/config）一致。
for _source, _destination in (
    (PROJECT_ROOT / "config" / "run.json", "config"),
    (PROJECT_ROOT / "ev1" / "config" / "fnirs_calibration.json", "ev1/config"),
    (PROJECT_ROOT / "ev1" / "config" / "probe_coordinates.json", "ev1/config"),
):
    if not _source.is_file():
        raise FileNotFoundError(_source)
    datas.append((str(_source), _destination))

# 平级模块由 main.py 在运行时拼 sys.path，静态分析看不到，必须显式声明。
# SOURCE_DIRS 已覆盖 ev1/ 各子目录；额外的根模块与第三方依赖在此列全。
hiddenimports = sorted({p.stem for folder in SOURCE_DIRS[1:]
                        for p in folder.glob("*.py") if p.name != "__init__.py"}) + [
    # 项目根模块的路径引导（main.py 顶层 import，静态可见，这里显式保底）
    "ev1_paths",
    # Qt
    "PyQt5.QtCore",
    "PyQt5.QtGui",
    "PyQt5.QtWidgets",
    "PyQt5.sip",
    # 链路：ESP8285 WiFi 走 socket（标准库），Type-C 走 pyserial
    "serial",
    "serial.tools",
    "serial.tools.list_ports",
    "psutil",                 # UDP 模式识别与 ESP 同网段的无线网卡
    # 其它运行依赖
    "sounddevice",
    "scipy.fft",
    "scipy.integrate",
    "scipy.signal",
    "pandas",
    "openpyxl",
    "yaml",
    "h5py",
    "pyedflib",
    "pyxdf",
    "pylsl",
    "matplotlib",
    "matplotlib.backends.backend_qt5agg",
    "pyqtgraph",
]

a = Analysis(
    [str(ENTRY_SCRIPT)],
    pathex=[str(p) for p in SOURCE_DIRS],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "PyQt6",
        "PySide2",
        "PySide6",
        "tkinter",
        "pytest",
        "tests",
        "design",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    contents_directory=".",
)

coll = COLLECT(
    exe, a.binaries, a.datas,
    strip=False, upx=True, upx_exclude=[], name=APP_NAME,
)
