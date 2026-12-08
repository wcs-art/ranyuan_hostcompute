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
# 运行参数（数据源 / 协议 / 端口 / 增益），main.py 从 config/run.json 读；
# 光学配置（DPF / 消光系数 / 滤波窗）由 config_loader 从 ev1/config/ 读。
# 两处都按目录整体打包，新增配置文件不会再漏。
for _rel in (("config", "config"), ("ev1/config", "ev1/config")):
    _src = PROJECT_ROOT / _rel[0]
    if _src.exists():
        datas.append((str(_src), _rel[1]))

# 平级模块由 main.py 在运行时拼 sys.path，静态分析看不到，必须显式声明。
# 单一事实源：直接扫描 ev1/ 下所有 .py，新增模块不用改 spec（手写列表曾漏掉
# config_loader/text_source/fnirs_reference/sync_audit，打包后运行才报 ModuleNotFoundError）。
hiddenimports = sorted(
    p.stem for p in EV1_DIR.rglob("*.py")
    if p.is_file() and not p.name.startswith("_")
) if EV1_DIR.is_dir() else []
hiddenimports += [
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
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name=APP_NAME,
)

# PyInstaller 6 把 datas 统一放进 _internal/，但 main.py 的 ROOT 与
# config_loader.CONFIG_DIR 都指向 exe 旁的 config/（现场要能直接改配置）。
# 打包末尾把两份配置同步到 exe 旁，避免新增配置文件后只在 _internal 里有一份、
# 运行才报"光学配置缺失"。这个坑由打包后导出子进程实测暴露。
import shutil as _shutil
_exe_cfg = PROJECT_ROOT / "dist" / APP_NAME / "config"
_exe_cfg.mkdir(parents=True, exist_ok=True)
for _src_dir in (PROJECT_ROOT / "config", EV1_DIR / "config"):
    if _src_dir.is_dir():
        for _f in sorted(_src_dir.glob("*.json")):
            _shutil.copy2(_f, _exe_cfg / _f.name)
