"""多通道实时波形：EEG(N 路由配置) + 10 通道 fNIRS，可缩放、暂停、导出。"""
from __future__ import annotations
import sys, os, time, math, numpy as np
from collections import deque
from typing import Optional
from PyQt5 import QtWidgets, QtCore, QtGui
import pyqtgraph as pg

import contract   # _rec_row 依赖它; 缺失时 NameError 会被 _tick 的 except 吞掉,
                  # 表现为"点开始记录后一行都写不出来, 界面却毫无提示"。
import config_loader  # 光学系数唯一配置入口(读写); 界面只收集数值, 不复制系数
import derive         # reload_params: 界面保存后当前进程立即生效
from derive import default_params as _derive_default_params  # 光学系数唯一出处

#: 通道数只有一个来源：contract（E5: 由 config/run.json 的 eeg_channels 决定）。
#: 这里绝不能再写 `N_EEG = 4` —— 那份副本会让"改配置切 64 通道"在界面上不生效，
#: 而 CSV/帧解析已经跟着变了，现场表现是"界面 4 路、文件 64 列"。
N_EEG = contract.N_EEG
N_FNIRS = contract.N_FNIRS
_RUN_CFG = contract.load_run_config()
DEFAULT_EEG_RATE = float(_RUN_CFG.get("eeg_rate_hz") or 1000.0)
DEFAULT_FNIRS_RATE = float(_RUN_CFG.get("fnirs_rate_hz") or 100.0)
BASELINE_SEC = 2.0
#: 默认一屏 4 路、2×2 铺满；其余通道分页，滚轮/左右滑动/按钮翻页。
PAGE_SIZE = 4
PAGE_COLS = 2


def records_dir():
    """录制输出目录。唯一入口，调用方不要自己拼路径。

    2026-12-11：路径原先写死在 _toggle_record 里，用 __file__ 算绝对路径，
    测试的 monkeypatch.chdir() 对绝对路径无效 —— 单元测试的假帧（eeg 恒 10.0、
    raw 恒 1000.0）直接落进生产目录 ev1/records/，与真机录制同名混放，
    事后只能靠内容分辨。现在允许 EV1_RECORDS_DIR 覆盖，由 tests/conftest.py
    指到临时目录；真机不设这个变量，落盘位置与以前完全一致。

    优先级：环境变量 > 打包后 exe 同级 records/ > 源码目录 records/。
    不用相对路径：从开始菜单快捷方式启动时工作目录可能是 system32，
    录完就找不着文件了。
    """
    from pathlib import Path

    override = os.environ.get("EV1_RECORDS_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "records"
    return Path(__file__).resolve().parent.parent / "records"

#: 自动量程用的分位点。不能用 max/min 定量程: 现场一个半包毛刺就能把量程撑到
#: 上万倍, 真实信号被压成一条直线。实测例子: 数据在 -112666 附近波动 ±40,
#: 窗口里混进 1 个 -127968 的毛刺, 按 max-min 得量程 21933 -> 起伏只占 0.8%
#: 屏高, 界面上看起来"一条曲线都没有"; VOFA 同一段数据也是被撑成 283 倍。
AUTO_Q_LO = 0.5
AUTO_Q_HI = 99.5
#: 极端值超过鲁棒半幅的这么多倍才判为毛刺, 否则照样算进量程
#: (真实的大幅波动如眨眼/运动不该被裁掉)
AUTO_GLITCH_X = 4.0
#: 自动量程在峰值上再留的余量。1.05 = 曲线几乎贴着上下边框,
#: 这是"看得出浮动"的关键: 留太多就是一条压扁的线(现场原话: 太紧凑)。
AUTO_PAD = 1.05
#: 量程下限, 防止纯噪声被放大成满屏（那不是"浮动", 是没有信号）
AUTO_MIN_SCALE = 10.0
#: 单张图最多画的点数。网格页每张图通常只有约 600 px 宽，900 点约等于
#: 每像素 1.5 组 min/max，再密只是在同一像素里反复画线。抽稀只影响绘制，
#: 缓冲/记录/质量仍用全量；大图同样保留峰谷，不丢单点毛刺。
#: 30s 窗下每拍要画 4 张图，点数直接决定 drawPath 耗时（实测 16 次
#: drawPath/拍），4000→900 是这一项的主要来源。
MAX_DRAW = 900
#: 时间轴最小可视宽度（秒）。滚轮/双击"放到最大"时不许再窄下去：
#: 窄到一个采样点以内就只剩 1~2 个点，屏幕上看不出波形（现场当成"数据没了"）。
MIN_SPAN_S = 0.2
#: 量程回差: 变化不到 ±15% 就不改档, 否则每帧跟着噪声跳
AUTO_HYST = 1.15
#: 算分位用的最大样本数（等间隔抽稀到这么多再 np.percentile）。
#: 30 s×1000 SPS 的段有 3 万点，全量算分位每拍 14 路要 2 ms 级；抽稀后量程结论不变。
_ROBUST_MAX = 512
#: EEG 固定幅度档(µV)。下拉框文本与 _set_eeg_scale 的量程**必须同源**：
#: 以前是 addItems 里写一份、_set_eeg_scale 里再写一份 (100,200,500)，
#: 加档位时漏改一处就会出现"选了 ±1000 却按 ±200 画"。
#: 2026-12-10 用户要求多加档：从 3 档扩到 8 档，覆盖小信号(25/50 µV 看
#: 低幅脑电与噪声底)到饱和(2000/5000 µV 看电极脱落/运动伪迹不削顶)。
EEG_SCALE_CHOICES: tuple[float, ...] = (25.0, 50.0, 100.0, 200.0, 500.0,
                                        1000.0, 2000.0, 5000.0)
#: 丢包率观察窗口(帧)。累计丢包看历史均值，启动期几个 seq 缺口会长期抬高它；
#: 判断“此刻传输是否正常”必须看窗口值。按帧不按秒，避免帧率变化时窗口长度漂移。
LOSS_WINDOW_FRAMES = 500
#: 单帧最多补多少个丢帧缺口进 EEG 缓冲。补 NaN 只为让横轴按设备时间连续；
#: 上限防止一次 seq 大跳变把 30 s 缓冲整块搬空。超出部分只计数，不补。
_GAP_FILL_MAX = 200
#: 记录按钮三态。文字/样式只由 _set_record_state() 改，禁止散落在别处 setText：
#: 现场曾因为 toggle 里各写一次文字，出现按钮和 lbl_store 状态对不上。
REC_IDLE = "idle"           # ● 开始记录
REC_RUNNING = "recording"   # ● 记录中（再点一次=结束记录）
REC_DONE = "done"           # ✓ 已结束记录（短暂确认后回到 idle）
REC_DONE_MS = 1800


def _current_uv_per_lsb() -> Optional[float]:
    """当前生效的电极端 µV/LSB（单一事实源：device_frame）。

    质量判据要拿满量程码值折算成 µV 才能比，不能在界面里另算一份增益。
    device_frame 导入失败时返回 None = 不判饱和（宁可漏报也不误杀全部通道）。
    """
    try:
        import device_frame
        v = float(device_frame.EEG_GAIN_UV_PER_LSB)
        return v if v > 0 else None
    except Exception:  # noqa: BLE001
        return None


def _current_frame_len() -> Optional[int]:
    """当前帧长（字节），用于把队列溢出的字节数折算成丢帧数。"""
    try:
        import device_frame
        v = int(device_frame.get_layout().frame_len)
        return v if v > 0 else None
    except Exception:  # noqa: BLE001
        return None


class _MinZoomViewBox(pg.ViewBox):
    """滚轮只缩放 X 轴时间；上滚/下滚每格都生效，不再有最小窗拦截。

    pyqtgraph 默认以鼠标为中心缩放：0~10 s 上滚一格就变成 1~9 s，
    左端离开 0，看着像时间轴被拖走了。左端贴 0 时改用 0 作锚点，
    缩放只改右边界。min_x_span 仅保留历史签名，不再吞掉滚轮事件。
    """
    #: 滚轮缩放后的新窗宽(秒)。和 sigRangeChangedManually 分开：
    #: 滚轮=改窗宽但继续跟随最新；拖拽=冻结看历史。两者语义不同。
    sigWheelZoom = QtCore.pyqtSignal(float)

    def __init__(self, *args, min_x_span: float = 10.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.min_x_span = float(min_x_span)

    def wheelEvent(self, ev, axis=None):
        """只缩放时间轴；左端贴 0 时锁 0 缩放，保证下滚N次+上滚N次回到原位。

        旧版以鼠标为中心缩放：从 0~10 下滚三次后左端变负，被夹回 0，
        再上滚三次时就停到 7~17，回不到 0~10。左端贴 0 时改用 0 作锚点，
        缩放只改右边界，正反操作严格互逆。上滚不受最小窗限制，可一直缩。

        缩放后发 sigWheelZoom(新窗宽)，由主窗口写回 win_s 并保持跟随；
        不再发 sigRangeChangedManually（那条路径会冻结横轴）。
        """
        try:
            dy = int(ev.angleDelta().y())
        except Exception:  # noqa: BLE001 - 极旧 Qt 可能没有 angleDelta
            dy = int(ev.delta()) if hasattr(ev, "delta") else 0
        if dy == 0:
            ev.ignore()
            return

        lo, hi = self.viewRange()[0]
        s = 1.02 ** (dy * self.state["wheelScaleFactor"])
        if lo <= 1e-6:
            # 左端已在 0：锚在 0，下滚扩展右边界，上滚收回来，次数相同必回原位。
            center = pg.Point(0.0, 0.0)
        else:
            center = pg.Point(
                pg.functions.invertQTransform(self.childGroup.transform()).map(ev.pos()))
        self._resetTarget()
        self.scaleBy((s, None), center)
        ev.accept()
        new_lo, new_hi = self.viewRange()[0]
        new_span = new_hi - new_lo
        if new_span > 0:
            self.sigWheelZoom.emit(float(new_span))


#: 全程历史归档：实时环形缓冲只留最近 CAP 个样本用于高频绘制，写满的旧块
#: 依次压进这里，回看任意时间段时再取出。分块 append，写入 O(1)，不做 np.roll，
#: 因此长时间运行不会因为搬移越来越大的缓冲而卡死。块大小 = 环形缓冲容量。
class HistoryArchive:
    """按绝对样本序号归档已满的历史块，支持跨块读取 [i0, i0+cnt)。

    - 每块是 (ch, CAP) 的 float32 数组（比 float64 省一半内存，波形精度足够）。
    - push_full(buf)：把一份写满的环形缓冲按时间顺序拷成一块；顺序由
      ``cursor``（下一个写入列）决定：cursor..末尾是较旧段，0..cursor-1 是较新段。
    - read(i0, cnt)：返回按时间顺序排列的 (绝对序号 ndarray, 数据 (ch,n))；
      请求区间跨过的块自动拼接。归档从绝对序号 0 开始、块连续。
    """

    def __init__(self, cap: int, dtype=np.float32):
        self.cap = int(cap)
        self.dtype = dtype
        self.blocks = []          # list[np.ndarray (ch, cap)]
        self.n_ch = None

    def clear(self):
        self.blocks.clear()

    @property
    def n_samples(self):
        return len(self.blocks) * self.cap

    def push_full(self, buf, cursor: int):
        """buf 已写满且按环形顺序存放：cursor 列是最旧的，cursor-1 列是最新的。"""
        arr = buf if isinstance(buf, np.ndarray) else np.asarray(buf)
        if self.n_ch is None:
            self.n_ch = arr.shape[0]
        c = int(cursor) % self.cap
        # 按时间顺序：旧段 buf[c:] + 新段 buf[:c]
        block = np.concatenate((arr[:, c:], arr[:, :c]), axis=1).astype(self.dtype, copy=False)
        self.blocks.append(block)

    def read(self, i0: int, cnt: int):
        """读绝对区间 [i0, i0+cnt)，返回 (ids 绝对序号, seg (ch,n)) 或 (None,None)。"""
        if cnt < 2 or not self.blocks:
            return None, None
        i0 = max(0, int(i0))
        i1 = min(self.n_samples, i0 + int(cnt))
        if i1 - i0 < 2:
            return None, None
        parts = []
        for idx in range(i0 // self.cap, (i1 - 1) // self.cap + 1):
            if idx >= len(self.blocks):
                break
            b0 = idx * self.cap
            c0 = max(0, i0 - b0)
            c1 = min(self.cap, i1 - b0)
            if c1 > c0:
                parts.append((np.arange(b0 + c0, b0 + c1), self.blocks[idx][:, c0:c1]))
        if not parts:
            return None, None
        ids = np.concatenate([p[0] for p in parts])
        seg = np.concatenate([p[1] for p in parts], axis=1)
        return ids, seg


class _RawValueAxis(pg.AxisItem):
    """纵轴刻度永远写收到的原值，不让 pyqtgraph 乘 SI 系数。

    光靠 `enableAutoSIPrefix(False)` 不够：它自己仍会按当前量程算
    `autoSIPrefixScale`（六位数 -> 0.001），而 `tickStrings` 无条件用这个系数，
    结果 -161437 被画成 -161.4。这里把系数钉成 1，不管内部状态怎么变。
    """

    def tickStrings(self, values, scale, spacing):
        return super().tickStrings(values, 1.0, spacing)


class _IntegerTimeAxis(pg.AxisItem):
    """横轴时间刻度只写整数秒，不出现小数点。

    pyqtgraph 默认按 view 宽度自动选 spacing（0.2/0.5/1.5…），tickStrings 再按
    spacing 算小数位，于是 1.5、0.2 这类刻度满屏。这里在 tickValues 里把刻度
    钉在整数秒上；窗口窄到不足 1 s 时没有整数可标，返回空表——宁可不写刻度，
    也不显示小数（现场更在意"整数秒读得懂"，细看靠放大波形本身）。
    """

    def tickValues(self, minVal, maxVal, size):
        lo, hi = sorted((float(minVal), float(maxVal)))
        first = int(math.ceil(lo))
        last = int(math.floor(hi))
        if first > last:
            return []                      # 窗宽 <1s：无整数秒，隐藏刻度
        # 刻度密度：至少隔 ~110 px 才写一个数。原来按 60 px 算，30 s 窗在
        # 600 px 宽的格子里会摆 15 个标签，每拍 16 根轴重放刻度图元约 10 ms；
        # 拉开到 110 px 后同样是 30 s 窗只写 5~6 个，读数够用而绘制量降一半。
        step = max(1, int(math.ceil((hi - lo) / max(1, size / 110))))
        vals = list(range(first, last + 1, step))
        return [(step, vals)]

    def tickStrings(self, values, scale, spacing):
        return ["%d" % int(round(v * scale)) for v in values]

    def generateDrawSpecs(self, p):
        """把被 pyqtgraph 裁掉的两端刻度文字夹回轴内，尤其是初始的 "0"。

        `AxisItem.generateDrawSpecs` 末尾有 `if not br.contains(rect): continue`
        （pyqtgraph AxisItem.py:1242-1244）：标签矩形只要有一角超出轴自身范围，
        整块就不画。X 轴视图从 0 起时，"0" 的矩形左边界是 `0 - 字宽/2`
        （同文件 :1236），右端最后一个刻度同理越界 —— 两端必然被裁，
        于是初始 0~10 s 上永远看不到 0 和右端那个数。刻度数据在 tickValues
        里一直有，字是在绘制阶段被扔掉的。

        这里只补"档位第一/最后一个值恰好落在视图端点、但文字没画出来"的那两个：
        矩形贴到轴内 0 像素、文字相应左/右对齐，两端数字因此完整可见。
        刻度位置、滚轮倍率、整数秒档位一律不动。
        """
        axisSpec, tickSpecs, textSpecs = super().generateDrawSpecs(p)
        try:
            if self.orientation != 'bottom' or not textSpecs:
                return axisSpec, tickSpecs, textSpecs
            v0, v1 = float(self.range[0]), float(self.range[1])
            if not (v1 > v0):
                return axisSpec, tickSpecs, textSpecs
            br = self.boundingRect()
            w_axis = float(br.width())
            if w_axis <= 1.0:
                return axisSpec, tickSpecs, textSpecs
            levels = self.tickValues(v0, v1, w_axis)
            if not levels:
                return axisSpec, tickSpecs, textSpecs
            spacing, vals = levels[0]
            vals = [float(v) for v in vals]
            if not vals:
                return axisSpec, tickSpecs, textSpecs
            drawn = {str(s).strip() for _r, _f, s in textSpecs}
            ref = textSpecs[0][0]          # 借用同轴其它标签的行高/基线
            tol = 1e-9 * max(1.0, v1 - v0, abs(v0), abs(v1))
            cand = []
            if abs(vals[0] - v0) <= tol:        # 第一个刻度就在左端点上
                cand.append((vals[0], 'left'))
            if abs(vals[-1] - v1) <= tol:       # 最后一个刻度就在右端点上
                cand.append((vals[-1], 'right'))
            for val, side in cand:
                txt = self.tickStrings([val],
                                       self.autoSIPrefixScale * self.scale,
                                       spacing)[0]
                if not txt or txt.strip() in drawn:
                    continue               # 已经画出来了（端点在视图内部时）
                tw = float(p.boundingRect(QtCore.QRectF(0, 0, 100, 100),
                                          QtCore.Qt.AlignmentFlag.AlignCenter,
                                          txt).width())
                if side == 'left':
                    rect = QtCore.QRectF(0.0, ref.top(), tw, ref.height())
                    flags = (QtCore.Qt.AlignmentFlag.AlignLeft
                             | QtCore.Qt.AlignmentFlag.AlignTop
                             | QtCore.Qt.TextFlag.TextDontClip)
                else:
                    rect = QtCore.QRectF(w_axis - tw, ref.top(), tw, ref.height())
                    flags = (QtCore.Qt.AlignmentFlag.AlignRight
                             | QtCore.Qt.AlignmentFlag.AlignTop
                             | QtCore.Qt.TextFlag.TextDontClip)
                if not br.contains(rect):
                    continue
                textSpecs.append((rect, flags, txt))
                drawn.add(txt.strip())
        except Exception as e:  # noqa: BLE001
            # 补画失败最多少一两个数字，不能拖垮整条轴；但不能静默
            self._edge_label_errors = getattr(self, '_edge_label_errors', 0) + 1
            print(f"[axis] 补画端点刻度失败 x{self._edge_label_errors}: "
                  f"{type(e).__name__}: {e}", file=sys.stderr)
        return axisSpec, tickSpecs, textSpecs


def export_record_files(csv_path, out_dir, only, fs_eeg):
    """从已记录 CSV 导出通用格式；纯文件操作，不碰 QWidget，可在后台线程调用。

    返回 (汇总文本, 是否全部选中格式都成功)。单个格式失败不向下抛异常，
    而是写进汇总文本并让 ok=False：现场必须看到"哪个格式没导出来"。
    """
    from pathlib import Path
    from exporters import (export_edf, export_bdf, export_snirf,
                           export_xdf_from_csv, processed_columns_summary)

    csv_path = Path(csv_path)
    if out_dir:
        # 目录创建也放在后台线程：现场若选到网络盘，mkdir 本身就可能卡 UI。
        Path(out_dir).mkdir(parents=True, exist_ok=True)
    base = str((Path(out_dir) / csv_path.stem) if out_dir else csv_path.with_suffix(""))
    want = set(only) if only else {"EDF", "SNIRF", "XDF"}

    # S2 截图(2026-12-02)：通用格式也要带 ΔOD/ΔHbO/ΔHbR。
    # 界面上明确显示实际带了几路，没带就写 0，不让用户误以为已经导全。
    cnt = processed_columns_summary(csv_path)
    note = (f"+{sum(cnt.values())}结果列(dOD{cnt['dOD']}/HbO{cnt['HbO']}/HbR{cnt['HbR']})"
            if sum(cnt.values()) else "+0结果列(CSV无有效OD/Hb列)")
    parts = [f"{csv_path.name}(CSV已有)"]
    ok = True
    # 顺序与导出对话框一致：EDF/BDF/SNIRF/XDF。
    # SNIRF 的几何：probe_coordinates.json 里 allow_unverified_export=true 时，
    # 即便 confirmed=false（例如 Y 仍是占位 0）也允许导出，但结果里必须写明，
    # 不能让人以为拿到了验收布局。
    _geom_tag = ""
    try:
        from config_loader import allow_unverified_probe_export, probe_geometry_status
        _snirf_kw = ({"allow_unverified_probe": True}
                     if allow_unverified_probe_export() else {})
        _g = probe_geometry_status()
        if _g and _g != "confirmed":
            _geom_tag = f"(几何未验证: {_g})"
    except Exception as e:
        _snirf_kw = {}
        _geom_tag = f"(几何状态读取失败: {type(e).__name__})"
    jobs = (
        ("EDF", ".edf", export_edf),
        ("BDF", ".bdf", export_bdf),
        ("SNIRF", ".snirf", export_snirf),
        # 必须从已记录的 CSV 导出：旧代码拿界面缓冲的最后 2000 点，
        # 导出的 XDF 与这份 CSV 不是同一段数据，甲方对不上。
        ("XDF", ".xdf", export_xdf_from_csv),
    )
    for fmt, ext, fn in jobs:
        if fmt not in want:
            continue
        try:
            kw = _snirf_kw if fmt == "SNIRF" else {}
            fn(csv_path, base + ext, fs_eeg=fs_eeg, **kw)
            tag = _geom_tag if fmt == "SNIRF" else ""
            parts.append(f"{fmt}[OK{note}]{tag}")
        except Exception as e:
            ok = False
            parts.append(f"{fmt}跳过({e})")
    return " ".join(parts), ok


class Monitor14(QtWidgets.QMainWindow):
    #: 记录三态同步给外层主窗口（主窗口也有一个记录按钮，不能各说各话）
    recordStateChanged = QtCore.pyqtSignal(str)
    recordStatusChanged = QtCore.pyqtSignal(str)
    #: 事件标记按钮 -> 主窗口命令链路。本窗口只有显示/记录，不知道串口在哪，
    #: 由主窗口把发送函数塞进 self.marker_sender；没塞就明说没发出去。
    softMarkerRequested = QtCore.pyqtSignal(int)

    def __init__(self, eeg_names=None, sim=False):
        super().__init__()
        # sim 仅为兼容旧调用保留，界面不造数：没有数据就是平线
        self.sim = bool(sim)
        self._receiver = None
        #: 设备编号取自帧头 device_id，不能写死
        self._device_id = 1
        #: 事件标记的发送回调，由主窗口注入：callable(event_code) -> 状态串。
        #: None 表示这个窗口没接命令链路（离线回放/自检窗口），点按钮必须说清没发。
        self.marker_sender = None
        self.eeg_names = eeg_names or [f"EEG{i+1}" for i in range(N_EEG)]
        self.n_eeg = len(self.eeg_names)
        self.n_total = self.n_eeg + N_FNIRS
        self.setWindowTitle(f"{self.n_total}通道同步显示 (统一时间轴)")
        self.paused = False; self.show_hbo = True
        # 现场测试视图：复用提交 dc9909c 的旧路径 —— 两列原始字段直接写进
        # hbo/hbr 缓冲，下拉框切成"原始码·波长1/波长2"。默认仍按 S1 显示浓度。
        self.wave_view = False
        # 当前固件每个 EEG 帧都带一组 fNIRS 占位字段，绘图缓存也每帧写一次。
        # fs_fnirs 在此表示绘图点率，而不是未来光学板的物理采样率。
        self.win_s = 30.0  # 默认时间窗 30s（2026-12-11 用户要求）
        self.fs_eeg = DEFAULT_EEG_RATE
        # fs_fnirs 是"每 EEG 帧持有最近一次光学值的绘图点率"，不是物理光采样率。
        self.fs_fnirs = DEFAULT_EEG_RATE
        # 采样率初值，接上设备后由实测帧率覆盖
        self.fs_measured = 0.0
        self._fs_snapped = False
        # 物理 fNIRS 更新率：只按 flags bit0 的新光学帧计，初值取配置，接上设备后实测。
        self.fnirs_rate = DEFAULT_FNIRS_RATE
        self._fnirs_new_count = 0
        self._fnirs_new_t0 = None
        self._metrics_last_t = 0.0
        # 光强换算系数与标定状态都只从 derive.FnirsOpticalParams 取一次。
        # lux_per_lsb 未标定时是显示占位，不能据此把 raw 当 lux 写进 CSV。
        _optical = _derive_default_params()
        self.lux_per_lsb = float(_optical.lux_per_lsb)
        self.optical_calibrated = bool(_optical.optical_calibrated)
        self._last_od = None     # 最近一帧的 20 路 ΔOD, 有则写入 CSV 的 OD 列
        self._last_mask = None   # 最近一帧的 10 路质控有效位, 异常通道 CSV 写空
        # 前 n_baseline 个"新光学帧"建基线 I0，之后逐帧做 MBLL。
        # 帧数按 config 的 fNIRS 速率 × 2s 推导，不再写死 200@100Hz。
        self.n_baseline = max(1, int(round(DEFAULT_FNIRS_RATE * BASELINE_SEC)))
        self._base_buf = []            # 基线期收集的原始行
        self._base_rows = None         # 建好的 I0, 形状 (20,)
        self.n_mbll_singular = 0       # 矩阵奇异被置 NaN 的次数(现场坏道计数)
        self.n_mbll_masked = 0         # 质控判异常、按文档 §1.5 不参与反解的次数
        # 文档 §3.4/§3.5：因果三点中值 + 因果滑动平均 + 后向差分运动提示。
        # 参数唯一事实源是 config 的 filter 段；占位帧(bit0=0)不推进滤波器状态。
        self._od_filter = derive.CausalOdFilter()
        self.n_motion = 0              # 运动疑似帧数(可见计数, 不改浓度)
        self._last_motion = None       # 最近一帧 10 槽运动位
        self.n_rawpair_invalid = 0     # 用户指定直算时, 双波长非正/NaN 被拒的帧数(可见失败)
        self.n_all_zero_raw = 0        # 直算口径下整帧双波长字段全 0 的帧数(现场无信号可见化)
        self.extra_cols = False  # 是否写 S8 姿态/S9 指标扩展列(默认不写)
        self.eeg_scale = 100.0
        # 文档 §1/§3.6: ΔHbO2/ΔHbR 显示单位是 µM。MBLL 内部先解出 mM，
        # 在 _derive_fnirs 唯一出口 ×1000；纵轴默认 ±500 µM。
        self.fnirs_scale = 500.0
        # 轴单位: 二进制链路是折算后的 μV / µM; 文本链路的单位还没确认, 只能标"原始值"
        self.eeg_unit = "μV"
        self.fnirs_unit = "µM"
        self.fnirs_version = 0  # fw100: 1=暗场，2=十槽，3=三板七槽
        self._fw_fnirs_latest = np.full((N_FNIRS, len(contract.FNIRS_WLS)), np.nan)
        self._light_valid = None  # 本帧双波长是否全为正(合法 PD 光强), push_frame 每帧刷新
        # 本帧哪些槽真带双波长字段 / 哪些是固件"没有新光学采样"的全零占位。
        # 二者必须与 _ch_ok 分开：_ch_ok 是"这条链路收到过该通道"（粘住），
        # 本帧掩码只描述这一帧，CSV 按它写空串而不是写占位 0。
        self._slot_real_now = None
        self._slot_placeholder = None
        # 占位帧没有新采样，显示侧保持上一份真实解算结果（零阶保持）。
        self._hold_hbo = [float("nan")] * N_FNIRS
        self._hold_hbr = [float("nan")] * N_FNIRS
        # 自动改范围(时间轴滚动+量程)的开关。用户一旦手动缩放就关掉,
        # 否则每 40ms 被 setXRange/setYRange 抢回去, "支持缩放"等于没有。
        self._follow = True
        # 时间轴两种画法:
        #   累计(默认) —— 横轴从 0 起一路加: 0~10、12~22、…，刻度能读出"采了多久"；
        #   固定窗口  —— 永远是 0~win，只是波形往左滚，刻度恒定不动。
        # 之前只有固定窗口: 缓冲区正好一个窗长，每帧挤掉最早一帧再从 0 重排，
        # 所以现场看到"时间一直是 0 到 10"，怀疑程序没在走。
        self._abs_clock = True
        self._x_left = 0.0            # 当前窗口左边界(秒)；累计模式下随样本数增长
        # 平滑滚动的右边界(秒)与上次挂钟：轴按 1×实时匀速前进，用渐进纠偏
        # 对齐最新样本，而不是跟着数据包一步步跳（2026-12-11 用户要求流畅滚动）。
        self._x_right = None
        self._x_wall = None
        self._zoom_src = 0            # 用户最近缩放的那张图(0~13，-1=单通道大图)
        self._n_eeg = 0               # 本次数据源累计收到的 EEG 样本数(绝对时间 = 它/fs)
        self._n_fn = 0                # fNIRS 侧计数(解耦后各走各的)
        self.ch_enable = [True]*self.n_total
        # 每个通道是否真的收到过数据。文本链路只有 1 列时, 其余通道是补 0 的,
        # 若照画就会得到一条贴 0 的假平线, 现场会当成"信号一直是 0"。
        self._ch_ok = [False]*self.n_total
        self._t_rx = None            # 最近一次收到帧的时刻, 用于判断"停发"
        # CSV 的 timestamp_s 必须是**采样时刻**，不是写盘挂钟。
        # 40 ms 定时器一拍取多帧时, 写盘时刻会挤在 1 ms 内, 采样率反推错 2~4.5 倍。
        # 优先用设备时间戳；没有设备时间就用"帧序号 / 当前采样率"合成等间隔时间。
        self._t_synth = 0.0
        self._t_axis_synth = False   # True = 当前横轴是按帧数推算的, 不是设备时间戳
        self._t_sampling = 0.0
        self._t_sampling0 = None     # 本次记录的第 1 帧采样时刻, 写 CSV 时归零
        cw = QtWidgets.QWidget(); self.setCentralWidget(cw); lay = QtWidgets.QVBoxLayout(cw)
        bar = QtWidgets.QHBoxLayout()
        self.btn_pause = QtWidgets.QPushButton("暂停显示"); self.btn_pause.setCheckable(True)
        self.btn_pause.toggled.connect(lambda v: setattr(self, "paused", v))
        self.cmb_fnirs = QtWidgets.QComboBox(); self.cmb_fnirs.addItems(["ΔHbO2", "ΔHbR"])
        self._set_fnirs_combo_items()
        self.cmb_fnirs.currentIndexChanged.connect(self._set_fnirs_metric)
        # 两个图谱共用 hbo/hbr 一对缓冲，不另造波长缓冲：
        #   ΔHbO2/ΔHbR = 上位机 MBLL 解出的浓度（µM）
        #   波长1/波长2 = 提交 8a3a42e/dc9909c 的旧路径，两列原始字段直接画图（ADC码）
        self.btn_wave_view = QtWidgets.QPushButton("图谱: ΔHbO2/ΔHbR")
        self.btn_wave_view.setCheckable(True)
        self.btn_wave_view.setToolTip(
            "切换图谱：ΔHbO2/ΔHbR（上位机解算，µM）↔ 波长1/波长2（两列原始字段，ADC码）。\n"
            "波长1/波长2 是最开始的显示方式，下拉框和图内标题都会跟着切。\n"
            "两种口径不能混在一张图上，切换会清空历史重新采样。")
        self.btn_wave_view.toggled.connect(self._set_wave_view)
        # 时间窗口档位：上限 30s 与环形缓冲容量一致（buf_eeg/fs_eeg = 30）。
        # 再大的档横轴会画出来但波形已被覆盖成空白，现场会当成没数据。
        self.WIN_CHOICES = (1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0)
        self.cmb_win = QtWidgets.QComboBox()
        self.cmb_win.addItems([f"{v:g}s" for v in self.WIN_CHOICES])
        self.cmb_win.setCurrentIndex(self.WIN_CHOICES.index(self.win_s))
        self.cmb_win.currentIndexChanged.connect(self._set_win)
        # 默认自动量程：真机增益未知时固定量程会把波形画到框外
        self.eeg_scale_auto = True
        self.cmb_scale = QtWidgets.QComboBox()
        self.cmb_scale.addItems(
            ["幅度: EEG 自动(按实测峰值)"]
            + [f"幅度: EEG±{v:g}μV" for v in EEG_SCALE_CHOICES])
        self.cmb_scale.setToolTip(
            "只调整 EEG 波形显示的纵轴量程，不改采集数据或 CSV；"
            "固定档是绝对 ±量程，切档后强制重绘一次。")
        self.cmb_scale.setCurrentIndex(0)
        self.cmb_scale.currentIndexChanged.connect(self._set_eeg_scale)
        # fNIRS 幅度档位（2026-12-05 用户明确要求加，与 EEG 的 cmb_scale 并列）。
        # 0=自动：沿用原逻辑（固件帧按鲁棒分位贴合，文本帧固定 ±500）；
        # 1~5=固定 ±50/±100/±500/±1000/±2000。只改显示量程，
        # 不改原始码/ΔOD/浓度数值，也不改采集与 CSV。档位不写 µM：
        # dod_direct 口径下纵轴数值不是真实 µM，写单位会冒充定量结果。
        self.fnirs_scale_auto = True
        self.cmb_fnirs_scale = QtWidgets.QComboBox()
        self.cmb_fnirs_scale.addItems([
            "幅度: fNIRS 自动", "幅度: fNIRS±50", "幅度: fNIRS±100",
            "幅度: fNIRS±500", "幅度: fNIRS±1000", "幅度: fNIRS±2000"])
        self.cmb_fnirs_scale.setCurrentIndex(0)   # 默认自动：保持加按钮前的显示行为不变
        self.cmb_fnirs_scale.setToolTip(
            "只调整 fNIRS 波形显示的纵轴量程，不改采集数据或 CSV。\n"
            "「自动」按实测峰值贴合；固定档是绝对 ±量程，信号漂移时不跟随。\n"
            "dod_direct 口径下纵轴数值不是经标定的 µM 浓度，档位故不写单位。")
        self.cmb_fnirs_scale.currentIndexChanged.connect(self._set_fnirs_scale)
        # 缩放后必须能停在当前视野: 否则 40ms 一次的重绘会把手动缩放抢回去
        self.btn_follow = QtWidgets.QPushButton("跟随最新")
        self.btn_follow.setCheckable(True); self.btn_follow.setChecked(True)
        self.btn_follow.setToolTip("取消勾选后不再自动改时间轴与量程，方便放大看细节")
        self.btn_follow.toggled.connect(self._set_follow)
        # 14 图并排时每张只有几十像素高，波形看起来是一条平线。单通道放大是主路径，
        # 双击子图也能触发；这个按钮是给"不知道能双击"的人留的入口。
        self.btn_solo = QtWidgets.QPushButton("⤢ 单通道放大")
        self.btn_solo.setToolTip("放大当前点中的子图（也可直接双击子图，Esc 还原）")
        self.btn_solo.clicked.connect(self._toggle_solo)
        # 时间轴模式：默认累计（刻度会涨），可切回固定窗口对照合同里的 0~win
        self.btn_clock = QtWidgets.QPushButton("时间轴: 累计")
        self.btn_clock.setCheckable(True); self.btn_clock.setChecked(True)
        self.btn_clock.setToolTip(
            "勾选：横轴累加（0~10、12~22…），能看出已经采了多久；\n"
            "取消：固定 0~时间窗，刻度恒为 0~10，只有波形滚动")
        self.btn_clock.toggled.connect(self._set_clock)
        self.lbl = QtWidgets.QLabel(
            "累计帧 0 | 丢包率 0.0% | 电量 --%")
        self.lbl.setToolTip(
            "累计帧 = 解出的帧数，不是底层收包次数；一次串口读取/UDP 包可含多帧。\n"
            "丢包率 = 本次连接以来 seq 跳号的历史平均值；启动期缺口会长期影响它，\n"
            "后续无缺口帧会把它慢慢拉低，这是统计特性，不代表丢掉的帧已补回。\n"
            "底层收包次数见左下角链路行的“链路包”。")
        # S3: 各通道信号质量的实时显示(此前只在内存里算, 从没画到界面上)
        self.lbl_quality = QtWidgets.QLabel("通道质量 --")
        self.lbl_quality.setStyleSheet("color:#888")
        # 换行保留（窄窗口不裁字），高度完全按内容自适应：
        # 相对波动行与 tooltip 原始数都已去掉，只剩 EEG / fNIRS 两行，
        # 不设 minimumHeight，避免两行文字下方留空白（2026-12-11 用户要求贴紧）。
        self.lbl_quality.setWordWrap(True)
        self.lbl_quality.setTextFormat(QtCore.Qt.RichText)
        self.lbl_quality.setSizePolicy(QtWidgets.QSizePolicy.Preferred,
                                       QtWidgets.QSizePolicy.Minimum)
        self.btn_verify = QtWidgets.QPushButton("离线自检")
        self.btn_verify.clicked.connect(self._open_verify)
        for w in (self.btn_pause, self.cmb_fnirs, self.btn_wave_view,
                  self.cmb_win, self.cmb_scale, self.cmb_fnirs_scale,
                  self.btn_follow, self.btn_clock, self.btn_solo,
                  self.btn_verify, self.lbl):
            bar.addWidget(w)
        lay.addLayout(bar)
        # 主界面顶部信息区：第一项沿用 14 宫格，第二项显示同轴叠加波形。
        view_row = QtWidgets.QHBoxLayout()
        self.view_tabs = QtWidgets.QTabBar()
        self.view_tabs.addTab(f"{self.n_total} 通道分图")
        self.view_tabs.addTab("多通道叠加")
        self.view_tabs.setExpanding(False)
        view_row.addWidget(self.view_tabs)
        self.btn_overlay_zoom = QtWidgets.QPushButton("Zoom · 适配当前波形")
        self.btn_overlay_zoom.setToolTip("按当前时间窗内已勾选的曲线调整左右纵轴；调整后保持固定")
        self.btn_overlay_zoom.clicked.connect(self._zoom_overlay)
        self.btn_overlay_reset = QtWidgets.QPushButton("恢复默认比例")
        self.btn_overlay_reset.clicked.connect(self._reset_overlay_scale)
        view_row.addWidget(self.btn_overlay_zoom)
        view_row.addWidget(self.btn_overlay_reset)
        view_row.addStretch(1)
        lay.addLayout(view_row)
        self.btn_overlay_zoom.hide()
        self.btn_overlay_reset.hide()
        qrow = QtWidgets.QHBoxLayout()
        qrow.addWidget(self.lbl_quality, 1)
        lay.addLayout(qrow)
        # fNIRS 图例常驻界面：现场不用翻文档就能看懂切换的是什么。
        # Δ 是相对基线变化量、单位 µM —— 这两点最容易现场误读成电压/绝对值。
        _mode_txt = ("用户指定：原始码当ΔOD直算(非文档光强口径)"
                     if _derive_default_params().input_mode == "dod_direct"
                     else "760/850nm 双波长光强解算")
        self.lbl_fnirs_legend = QtWidgets.QLabel(
            "fNIRS: ΔHbO2=带氧血红蛋白(脑活动↑) | ΔHbR=脱氧血红蛋白(脑活动↓) "
            f"| {_mode_txt} | Δ=相对基线变化量, 单位 µM")
        self.lbl_fnirs_legend.setStyleSheet("color:#666")
        self.lbl_fnirs_legend.setToolTip(
            "ΔHbO2 与 ΔHbR 由两路字段经 MBLL 联立方程解出，两者相加是 ΔHbT。\n"
            + ("当前为用户指定直算：ΔOD≈(I0-I)/|I0|，允许负值、不取 log10；\n"
               "非文档 §1.1 光强口径，只作趋势显示，不用于定量结论。\n"
               if _derive_default_params().input_mode == "dod_direct" else
               "当前为文档口径：照明下 760/850nm 光强 → log10(I0/I) → MBLL。\n")
            + "切换下拉框时整条历史曲线一起换。")
        lay.addWidget(self.lbl_fnirs_legend)
        self._fnirs_legend_base = self.lbl_fnirs_legend.text()
        rec = QtWidgets.QHBoxLayout()
        self.btn_record = QtWidgets.QPushButton("● 开始记录"); self.btn_record.setCheckable(True)
        self.btn_record.toggled.connect(self._toggle_record)
        # 合同 F2/F8：三类事件（SYNC IN / 外部触发 / 软件标记）统一经帧内 event_type 进数据流。
        # 原先只有主窗口侧边栏里一个软标记按钮，而那组按钮是 hide() 的 —— 现场等于没有。
        # 这里放一个能看见的：只发命令，标记本身由设备回写在下一帧的 event_type 里，
        # 上位机不往缓冲里塞"本地造的标记"。
        self.btn_marker = QtWidgets.QPushButton("⚑ 事件标记")
        self.btn_marker.setToolTip(
            "向设备下发 SOFT_MARKER（事件类型 3=软件标记）。\n"
            "设备会在随后帧的 event_type 字段里回写该事件，录制时随 CSV 落盘，\n"
            "导出 XDF 时转成一条 Aidsleep_Markers_1 标记流。")
        self.btn_marker.clicked.connect(self._mark_event)
        # 默认不可点：没有命令链路时点下去只会"看着像发了"。主窗口注入
        # marker_sender 后才 setEnabled(True)。
        self.btn_marker.setEnabled(False)
        self.btn_export = QtWidgets.QPushButton("导出EDF/SNIRF/XDF"); self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export_all)
        # S2② OD/ΔHbO/ΔHbR 是可选列：录制前勾选才写，录制中锁定避免表头/行错位。
        self.chk_optional_cols = QtWidgets.QCheckBox("存 OD/ΔHbO/ΔHbR")
        self.chk_optional_cols.setChecked(True)
        self.chk_optional_cols.setToolTip("录制 CSV 时写入 20 列 OD + 10 列 ΔHbO + 10 列 ΔHbR；取消则不写这些列")
        self._optional_cols_recording = True
        # S1/S2：DPF 与消光系数在系统内填写；数值只写入光学配置，不写死在代码里。
        self.btn_optical_cfg = QtWidgets.QPushButton("光学系数设置")
        self.btn_optical_cfg.setToolTip(
            "填写 DPF、消光系数、源检距与定标系数；保存后写入系统配置并立即生效。\n"
            "取值需写入协议/软件文档并经甲方确认。")
        self.btn_optical_cfg.clicked.connect(self._open_optical_config)
        self.lbl_store = QtWidgets.QLabel("未记录")
        for w in (self.btn_record, self.btn_marker, self.chk_optional_cols, self.btn_export,
                  self.btn_optical_cfg, self.lbl_store): rec.addWidget(w)
        lay.addLayout(rec)
        # 保存路径单独占一行，直接显示绝对路径（可选中复制）。
        # 状态栏里那行空间不够，只能放相对路径，现场经常出现"记录完了找不到文件"；
        # 完整路径放在这里，一眼能看到落在哪个盘哪个目录。
        self.lbl_path = QtWidgets.QLabel("")
        self.lbl_path.setStyleSheet("color:#888888; font-size:11px;")
        self.lbl_path.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.lbl_path.setWordWrap(True)
        lay.addWidget(self.lbl_path)
        # S1 通道开关
        self.chk = []
        ch_labels = self.eeg_names + [f"fNIRS{i+1}" for i in range(N_FNIRS)]
        scroll = QtWidgets.QScrollArea(); scroll.setWidgetResizable(True)
        sw_inner = QtWidgets.QWidget(); sw_box = QtWidgets.QHBoxLayout(sw_inner)
        sw_box.addWidget(QtWidgets.QLabel("通道开关:"))
        for i, lab in enumerate(ch_labels):
            c = QtWidgets.QCheckBox(lab); c.setChecked(True)
            c.toggled.connect(lambda v, k=i: self._toggle_ch(k, v))
            self.chk.append(c); sw_box.addWidget(c)
        scroll.setWidget(sw_inner); scroll.setMaximumHeight(60)
        lay.addWidget(scroll)
        self.ch_scroll = scroll  # S1: 主界面嵌入时隐藏内嵌通道条, 只留外部通道开关
        self.plots = []; self.curves = []
        self._tips = []          # 空子图上的灰字提示(等待数据/本链路未发送该通道)
        self._ytick_cache = {}   # 网格小图"上下限两个读数"的上次文本，避免每帧重画
        self._ylbl_hi = []       # 网格图里"纵轴上限"的读数
        self._ylbl_lo = []       # 网格图里"纵轴下限"的读数
        names = ch_labels
        self._names = names
        # 兼容旧测试/外部脚本：网格永远 2 列，但每页只有 4 路。
        self._ncols = PAGE_COLS
        self._nrows = 2
        #: 单通道放大看的是哪一路；None = 回到分页网格
        self._solo = None
        #: 最近一次点到的子图，供工具栏按钮"放大当前"用
        self._focus_idx = 0
        # 网格页内部再分 4 张一页：默认 EEG1~EEG4 铺满一屏，剩下 fNIRS 翻页看。
        # 单通道放大仍在最外层 QStackedWidget：放大/缩小只切页，不动任何子图布局。
        self._stack = QtWidgets.QStackedWidget()
        lay.addWidget(self._stack, 1)
        self._grid_page = QtWidgets.QWidget()
        gp = QtWidgets.QVBoxLayout(self._grid_page)
        gp.setContentsMargins(0, 0, 0, 0); gp.setSpacing(2)
        nav = QtWidgets.QHBoxLayout()
        self._btn_prev_page = QtWidgets.QPushButton("◀ 上一页")
        self._lbl_page = QtWidgets.QLabel("第 1/1 页")
        self._lbl_page.setAlignment(QtCore.Qt.AlignHCenter)
        self._btn_next_page = QtWidgets.QPushButton("下一页 ▶")
        tip = "滚轮 / 左右滑 / ←→ 翻页；Ctrl+滚轮缩放时间轴"
        self._btn_prev_page.setToolTip(tip); self._btn_next_page.setToolTip(tip)
        self._btn_prev_page.clicked.connect(lambda: self._turn_page(-1))
        self._btn_next_page.clicked.connect(lambda: self._turn_page(1))
        for w in (self._btn_prev_page, self._lbl_page, self._btn_next_page):
            nav.addWidget(w)
        # 提示做成和顶部「跟随最新」一样的普通 QPushButton（不设自定义样式，
        # 继承全局按钮风格）；上一版用 QLabel+addStretch 推到右下角根本看不见。
        # 纯视觉提示：不接 clicked，点了不做任何事；真正的放大靠双击子图。
        self._lbl_page_hint = QtWidgets.QPushButton("双击图像可以放大")
        self._lbl_page_hint.setToolTip("双击任意子图可放大（本按钮仅作提示）")
        nav.addWidget(self._lbl_page_hint)
        nav.addStretch(1)
        gp.addLayout(nav)
        self._page_stack = QtWidgets.QStackedWidget()
        gp.addWidget(self._page_stack, 1)
        self._pages = []
        self._page_layouts = []
        n_pages = (len(names) + PAGE_SIZE - 1) // PAGE_SIZE
        for pi in range(n_pages):
            page = QtWidgets.QWidget()
            gl = QtWidgets.QGridLayout(page)
            gl.setContentsMargins(0, 0, 0, 0)
            gl.setHorizontalSpacing(2); gl.setVerticalSpacing(2)
            cnt = min(PAGE_SIZE, len(names) - pi * PAGE_SIZE)
            gl.setRowStretch(0, 1)
            gl.setRowStretch(1, 1 if cnt > PAGE_COLS else 0)
            gl.setColumnStretch(0, 1); gl.setColumnStretch(1, 1)
            self._page_stack.addWidget(page)
            self._pages.append(page)
            self._page_layouts.append(gl)
        self._gl = self._page_layouts[0] if self._page_layouts else None
        self._page = 0
        self._plot_viewboxes = []
        self._drag_start = None
        self._drag_obj = None
        self._stack.addWidget(self._grid_page)
        # 网格小图纵轴必须自己画刻度数字：原来 showValues=False 让整条轴一个数字都没有，
        # 现场就是"放大以前纵坐标没有数据"。7pt + 轴宽 42px，刚好放下 6 位原值刻度
        # （-104300 约 42px），绘图区尽量靠左。
        grid_tick_font = QtGui.QFont()
        grid_tick_font.setPointSize(7)
        for r, n in enumerate(names):
            p = pg.PlotWidget(title=n, axisItems={
                'left': _RawValueAxis('left'), 'bottom': _IntegerTimeAxis('bottom')},
                viewBox=_MinZoomViewBox(min_x_span=self.win_s))
            p.showGrid(x=True, y=True)
            # 只让鼠标改横轴：纵轴永远由程序按可见数据贴合（自动档）或按标尺固定档。
            # 之前 x/y 都开放，滚轮一下就把 Y 也缩了/拖了，数据跑出窗口后屏幕上什么都没有，
            # 现场以为是"放大以后数据消失了"。横轴缩放才是这里真正需要的操作。
            p.setMouseEnabled(x=True, y=False)
            # 合同 S1 要求「时间轴统一」: 横轴必须是同一个绝对量(秒), 不能各图各的
            p.setLabel('bottom', '时间', units='s')
            self._set_left_label(p, r, short=True)
            # 纵轴刻度必须可见：原来只设 showValues=False，靠左上/左下两个 QLabel 写上下限，
            # 但标签在离屏/窄窗口常被裁，现场看到的就是"纵轴没有数字"。现在让坐标轴自己画刻度。
            # 轴宽 42px：够放六位原值（_RawValueAxis 不缩 SI），绘图区尽量靠左。
            # 只设 tickTextWidth 不够，AxisItem 实际宽度仍停在默认 35px，文字会被压成 0 宽。
            ax_l = p.getAxis('left')
            ax_l.setStyle(showValues=True, tickTextWidth=42, tickFont=grid_tick_font)
            ax_l.setWidth(42)
            p.setXRange(0, self.win_s, padding=0)
            # 带上序号: 之后要按"用户缩的是哪一张"取数据并统一到 14 张图
            p.getViewBox().sigRangeChangedManually.connect(
                lambda *_, k=r: self._on_manual_zoom(k))
            p.getViewBox().sigWheelZoom.connect(self._on_wheel_zoom)
            c = self._fast_curve(p.plot(pen="y"))
            # 空着的子图不能只是一片黑: 现场分不清"这条链路没送这个通道"和"程序没跑"
            tip = pg.TextItem("等待数据…", color="#909090", anchor=(0.5, 0.5))
            tip.setPos(self.win_s / 2.0, 0.0); tip.hide()
            p.addItem(tip); self._tips.append(tip)
            # 纵轴上下限读数：用 QLabel 贴在小图里。
            # 坐标轴画不了（轴宽 35px、六位字要 45px，会被整段裁掉）；TextItem 也放不下
            # （格子只有三十几像素高，文字锚点贴边就被裁）。QLabel 叠在绘图区上方，稳定可见。
            for top in (True, False):
                lb = QtWidgets.QLabel("", p)
                lb.setFixedSize(58, 13)
                lb.setStyleSheet("color:#c8c8c8; font-size:7pt; background:rgba(0,0,0,110);")
                lb.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
                lb.hide(); lb.raise_()
                (self._ylbl_hi if top else self._ylbl_lo).append(lb)
            # 14 图并排时每张只有几十像素高，起伏看不出来。双击任何一张 -> 单独放大
            p.scene().sigMouseClicked.connect(lambda ev, k=r: self._on_plot_click(ev, k))
            pi, k = divmod(r, PAGE_SIZE)
            li, lj = divmod(k, PAGE_COLS)
            self._page_layouts[pi].addWidget(p, li, lj)
            self.plots.append(p); self.curves.append(c)
            self._plot_viewboxes.append(p.getViewBox())
            p.installEventFilter(self)
            try:
                p.getViewBox().installEventFilter(self)
                p.getViewBox().grabGesture(QtCore.Qt.SwipeGesture)
            except Exception:  # noqa: BLE001 - 某些 Qt 构建没有手势支持
                pass

        self._show_page(0)

        # ---- 单通道大图页 ----
        # 独立的一张 PlotWidget, 不搬动网格里的子图: 放大/缩小只是切页, 几何状态零副作用
        self._solo_page = QtWidgets.QWidget()
        sl = QtWidgets.QVBoxLayout(self._solo_page); sl.setContentsMargins(0, 0, 0, 0)
        head = QtWidgets.QHBoxLayout()
        self._lbl_solo = QtWidgets.QLabel("单通道放大")
        self._lbl_solo.setStyleSheet("font-weight:bold")
        self._btn_back = QtWidgets.QPushButton("← 返回 4 图")
        self._btn_back.clicked.connect(self._restore_grid)
        head.addWidget(self._lbl_solo, 1); head.addWidget(self._btn_back)
        sl.addLayout(head)
        self._big = pg.PlotWidget(axisItems={
            'left': _RawValueAxis('left'), 'bottom': _IntegerTimeAxis('bottom')},
            viewBox=_MinZoomViewBox(min_x_span=self.win_s))
        self._big.showGrid(x=True, y=True)
        self._big.setMouseEnabled(x=True, y=False)   # 纵轴恒由数据贴合，见网格页注释
        self._big.setLabel('bottom', '时间', units='s')
        self._big.setXRange(0, self.win_s, padding=0)
        self._big.getViewBox().sigRangeChangedManually.connect(
            lambda *_: self._on_manual_zoom(-1))
        self._big.getViewBox().sigWheelZoom.connect(self._on_wheel_zoom)
        big_font = QtGui.QFont(); big_font.setPointSize(10)
        for ax in ('bottom', 'left'):
            self._big.getAxis(ax).setStyle(tickFont=big_font)
        # 六位刻度（-104300）在默认宽度里会被裁掉首尾，放大页专门留够空间、写全原文数字
        self._big.getAxis('left').setStyle(tickTextWidth=86)
        self._big.getAxis('left').setStyle(showValues=True)
        self._style_axes(self._big)
        self._big_curve = self._fast_curve(self._big.plot(pen="y"))
        self._big_tip = pg.TextItem("等待数据…", color="#909090", anchor=(0.5, 0.5))
        self._big_tip.setPos(self.win_s / 2.0, 0.0); self._big_tip.hide()
        self._big.addItem(self._big_tip)
        self._big.scene().sigMouseClicked.connect(
            lambda ev: self._on_plot_click(ev, 0 if self._solo is None else self._solo))
        sl.addWidget(self._big, 1)
        self._stack.addWidget(self._solo_page)

        # 叠加页：左轴只承载 EEG，右轴单独承载 fNIRS，横轴由两个 ViewBox 共享。
        self._overlay_page = QtWidgets.QWidget()
        ol = QtWidgets.QVBoxLayout(self._overlay_page)
        ol.setContentsMargins(0, 0, 0, 0)
        self._overlay = pg.PlotWidget(axisItems={
            'left': _RawValueAxis('left'), 'right': _RawValueAxis('right'),
            'bottom': _IntegerTimeAxis('bottom')},
            viewBox=_MinZoomViewBox(min_x_span=self.win_s))
        self._overlay.showGrid(x=True, y=True)
        self._overlay.setMouseEnabled(x=True, y=False)
        self._overlay.setLabel('bottom', '时间', units='s')
        self._overlay.setLabel('left', 'EEG', units=self.eeg_unit)
        self._overlay.setLabel('right', 'fNIRS ΔHbO2', units=self.fnirs_unit)
        self._style_axes(self._overlay)
        right_axis = self._overlay.getAxis('right')
        right_axis.enableAutoSIPrefix(False)
        right_axis.autoSIPrefixScale = 1.0
        right_axis.setPen(pg.mkPen('#c8c8c8'))
        right_axis.setTextPen(pg.mkPen('#e6e6e6'))
        self._overlay.setXRange(0, self.win_s, padding=0)
        self._overlay.getViewBox().sigRangeChangedManually.connect(
            lambda *_: self._on_manual_zoom(-2))
        self._overlay.getViewBox().sigWheelZoom.connect(self._on_wheel_zoom)
        self._overlay.showAxis('right')
        self._overlay_fnirs_vb = pg.ViewBox(enableMenu=False)
        self._overlay.scene().addItem(self._overlay_fnirs_vb)
        self._overlay.getAxis('right').linkToView(self._overlay_fnirs_vb)
        self._overlay_fnirs_vb.setXLink(self._overlay.getViewBox())
        self._overlay_fnirs_vb.setMouseEnabled(x=False, y=False)
        self._overlay.getViewBox().sigResized.connect(self._sync_overlay_viewbox)
        self._overlay_eeg_range = (-100.0, 100.0)
        self._overlay_fnirs_range = (-0.5, 0.5)
        self._overlay.getViewBox().enableAutoRange(axis=pg.ViewBox.YAxis, enable=False)
        self._overlay_fnirs_vb.enableAutoRange(axis=pg.ViewBox.YAxis, enable=False)
        self._apply_overlay_scale()
        self._sync_overlay_viewbox()
        self._overlay_legend = self._overlay.addLegend(
            offset=(12, 12), colCount=7, labelTextSize='8pt',
            labelTextColor='#e6e6e6', brush=pg.mkBrush(0, 0, 0, 160),
            pen=pg.mkPen('#606060'))
        colors = (
            '#f5d442', '#40c9ff', '#ff6b87', '#a4e05e',
            '#c47bff', '#ff9f43', '#66e0c2', '#ff73ca', '#8aa5ff',
            '#e8c76a', '#6ad5ff', '#c8e86b', '#ff7a65', '#a9a0ff',
        )
        self._overlay_curves = []
        for i, name in enumerate(names):
            # E5: 64 通道时调色板必然不够用，取模循环而不是 IndexError。
            # 分图页每格一条曲线，颜色重复不会看混；叠加页靠图例区分。
            curve = self._fast_curve(pg.PlotDataItem(pen=pg.mkPen(colors[i % len(colors)], width=1.5)))
            if i < self.n_eeg:
                self._overlay.addItem(curve)
            else:
                self._overlay_fnirs_vb.addItem(curve)
            self._overlay_legend.addItem(curve, name)
            self._overlay_curves.append(curve)
        self._overlay_tip = pg.TextItem("等待数据…", color="#b0b0b0", anchor=(0.5, 0.5))
        self._overlay_tip.setPos(self.win_s / 2.0, 0.0)
        self._overlay.addItem(self._overlay_tip)
        ol.addWidget(self._overlay, 1)
        self._stack.addWidget(self._overlay_page)
        self._stack.setCurrentWidget(self._grid_page)
        self.view_tabs.currentChanged.connect(self._set_view_tab)

        # 键盘 Esc 还原 —— 仅用于「本窗口独立 show」的调试路径。
        # 主界面(ClassicMainWindow)只嵌 centralWidget, 本窗口从不 show,
        # 挂在这里的快捷键不在活动窗口链里; 真正接收按键的那层由主窗口自己装
        # (见 main_window.py 构造末尾), 不要在这里用 WidgetWithChildrenShortcut
        # 假装覆盖嵌入式场景 —— 实测不触发, 界面却写着"按 Esc 返回"。
        # 用 WindowShortcut: 独立 show 时 self 就是顶层窗口, 能触发。
        try:
            sc = QtWidgets.QShortcut(QtGui.QKeySequence("Esc"), self)
            sc.setContext(QtCore.Qt.WindowShortcut)
            sc.activated.connect(self._restore_grid)
            self._esc = sc
        except Exception:  # noqa: BLE001
            self._esc = None
        self.t0 = time.time()
        # EEG 缓冲用 float32：列布局不变（col -1 最新），但每帧整块左移
        # (4×30000) 的搬移量减半。实测 float64 每次 244 µs、float32 59 µs，
        # 1000 SPS 下每拍差约 7 ms。EEG 量级(µV/24bit 码)远在 float32
        # 精确整数范围内，绘图和 CSV 精度不受影响。
        self.buf_eeg = np.zeros((self.n_eeg, int(self.fs_eeg*30)), dtype=np.float32)
        # ΔHbO2/ΔHbR 各存一份：切换时整条历史曲线跟着换，不用等新帧慢慢覆盖。
        # 旧版只有 buf_fn 一份，写入时选当时指标，切完历史段还是旧的那条。
        # push_frame 每帧都写浓度曲线，容量必须与 EEG 一样覆盖完整 30 秒。
        # 否则 3000 点按 500 帧/秒写入只剩 6 秒，10 秒窗左侧会空白。
        # 两条浓度缓存按样本序号环形写入，避免高采样率时每帧搬移整段历史。
        self.buf_hbo = np.zeros((N_FNIRS, int(self.fs_eeg*30)))
        self.buf_hbr = np.zeros((N_FNIRS, int(self.fs_eeg*30)))
        # 原始光强只用于最近 50 帧质控。旧版用 20×3000 数组每帧 np.roll，
        # 1000 SPS 下等于每秒白搬更多浮点数，UI 线程被占住会拖慢队列排空；
        # 这里改成只留 50 帧的 deque，语义不变但每帧只做 O(1) 追加。
        self.raw_tail = deque(maxlen=50)
        # 全程历史归档：环形缓冲写满的旧块压进来，回看任意时间段时取用。
        # 容量与环形缓冲一致（self.buf_eeg.shape[1]），一块 = 30s。
        self._hist_eeg = HistoryArchive(self.buf_eeg.shape[1])
        self._hist_hbo = HistoryArchive(self.buf_hbo.shape[1])
        self._hist_hbr = HistoryArchive(self.buf_hbr.shape[1])
        self.battery_pct = -1.0
        self.battery_raw = ""            # 固件回包原文(格式未确认, 用于现场诊断)
        self.eeg_quality = ["--"]*self.n_eeg; self.fnirs_quality = ["--"]*10
        self._fnirs_quality_detail = ["--"]*10   # 仅显示用的逐通道质量(不参与 mask)
        self._fnirs_levels = []          # S3: 每通道(最小,中位,最大)光强，暗噪声基线显示用
        self._fnirs_raw_levels = []      # 每通道(最小,中位,最大,相对峰峰)，未定标时显示
        self._quality_error = ""         # 计算失败必须可见，不许静默 pass
        self.timer = QtCore.QTimer(); self.timer.timeout.connect(self._tick); self.timer.start(40)
        # 曲线与 X 轴共用这一个 25Hz 节拍，由 _tick 在同一拍更新数据和视口。
        # 旧版另有 50Hz _x_smooth 定时器：30s 窗下 setData/setXRange 各触发一轮
        # paint，两套重绘在同一 UI 线程抢时间，曲线开始持续滚轴后就会卡。
        self._seq_last = -1; self._lost = 0; self._recv = 0; self._sim_seq = 0
        self._dups = 0; self._seq_resets = 0
        self._ui_max_batch = 0          # 一拍最多推进多少帧（卡顿诊断，只读）
        # (seq, 该帧新增的丢帧数)。只为窗口丢包率服务，最多留 LOSS_WINDOW_FRAMES 项。
        self._loss_window = deque(maxlen=LOSS_WINDOW_FRAMES)
        self._loss_window_lost = 0
        self._gap_filled = 0           # 已补进缓冲的丢帧缺口点数（时间轴连续性）
        self._gap_truncated = 0       # 超过 _GAP_FILL_MAX 未补的缺口点数（失败必须可见）
        self._GAP_FILL_MAX = _GAP_FILL_MAX
        #: 接收队列溢出折算出的丢帧数。队列丢的整包不进解析器，seq 看不到缺口，
        #: 不并进丢包率就会把"成片丢数据"报成 0.0%（2026-12-08 现场实测）。
        self._queue_dropped_frames = 0
        self._queue_dropped_bytes_seen = 0
        self._queue_dropped_window = 0    # 窗口内的溢出丢帧数（随窗口滚动）
        self._queue_dropped_pending = 0   # 还没并入窗口的溢出丢帧数
        self._writer = None; self._csv_path = None; self._n_saved = 0
        #: 本次录制里**设备回写**的事件帧数（event_type≠0）。按下「事件标记」后
        #: 看到这个数动了，才证明下行真的到了板子；一直是 0 就是没通，别自己骗自己。
        self._n_events = 0
        self._t0 = time.time()
        self._rec_state = REC_IDLE
        self._rec_pad_n = 0
        self._rec_status_error = False
        self._rec_status_timer = QtCore.QTimer()
        self._rec_status_timer.timeout.connect(self._refresh_record_status)
        self._rec_status_timer.start(1000)
        self._q_tick = 0
        self._st_tick = 0
        # 提前建默认值：push_frame 会读它，建晚了首帧就抛 AttributeError
        # 值一律 None = "还没算出来"。不许写 50.0 之类的占位值：它会被当成
        # 真实读数画到面板上、写进 CSV 的 S9 列。
        self._metrics = {"brain_active": None, "brain_relax": None,
                         "focus": None, "hr_bpm": None}

    @property
    def buf_fn(self):
        """当前显示的 fNIRS 缓冲：随 ΔHbO2/ΔHbR 切换指向对应那份。

        保留这个只读属性是为兼容外部读取（测试、diag_zoom）。写入必须走
        push_frame 的两份 roll，清零走 _clear_buffers，不要对这个属性做
        np.roll 后回写 —— 那样只会动其中一份，另一份不同步。
        """
        return self.buf_hbo if self.show_hbo else self.buf_hbr

    def _set_fnirs_combo_items(self):
        """下拉框文字/提示只在这里定义，随图谱切换；不复制第二份常量。"""
        if self.wave_view:
            items = ("原始码·波长1", "原始码·波长2")
            tip = ("最初的两路显示：波长1/波长2 是下位机两列原始字段，单位 ADC码。\n"
                   "两项来回切换，图内纵轴标题和叠加图右轴同步显示当前波长。")
        else:
            items = ("ΔHbO2", "ΔHbR")
            tip = ("ΔHbO2=带氧血红蛋白(脑活动↑)，ΔHbR=脱氧血红蛋白(脑活动↓)。\n"
                   "两者是两束光(760/850nm)经 MBLL 解出的浓度变化量，单位 µM，\n"
                   "Δ 表示相对基线的变化；切换时整条历史曲线一起换。")
        self.cmb_fnirs.setItemText(0, items[0])
        self.cmb_fnirs.setItemText(1, items[1])
        self.cmb_fnirs.setToolTip(tip)

    def _set_wave_view(self, enabled: bool):
        """S1 浓度图 ↔ 最初的波长1/波长2图（复用旧代码路径）。

        两种口径写进同一对缓冲，不能混在同一张图上：切换时清空历史重新采样，
        并把下拉框文字在 ΔHbO2/ΔHbR 与 原始码·波长1/波长2 之间改回去。
        """
        v = bool(enabled)
        if v == self.wave_view:
            return
        self.wave_view = v
        self.fnirs_unit = "ADC码" if v else "µM"
        self._set_fnirs_combo_items()
        self.btn_wave_view.setText("图谱: 波长1/波长2" if v else "图谱: ΔHbO2/ΔHbR")
        self.buf_hbo[:] = np.nan
        self.buf_hbr[:] = np.nan
        self._hist_hbo.clear(); self._hist_hbr.clear()
        self._base_buf = []; self._base_rows = None
        self._od_filter.reset(); self.n_motion = 0; self._last_motion = None
        self._fw_fnirs_latest[:] = np.nan
        self._slot_real_now = None
        self._slot_placeholder = None
        self._hold_hbo = [float("nan")] * N_FNIRS
        self._hold_hbr = [float("nan")] * N_FNIRS
        self._ch_ok[self.n_eeg:] = [False] * N_FNIRS
        self._apply_axis_labels()
        self._refresh_fnirs_legend()
        self._tick(repaint_only=True)

    def _refresh_fnirs_legend(self):
        base = getattr(self, "_fnirs_legend_base", "")
        if self.wave_view:
            self.lbl_fnirs_legend.setText(
                "fNIRS: 原始码·波长1 / 原始码·波长2（最初的两路显示） "
                "| 下位机两列原值，单位 ADC码，非 Hb 浓度 | "
                "下拉框来回切两路；取消勾选恢复 ΔHbO2/ΔHbR")
        else:
            self.lbl_fnirs_legend.setText(base)

    def _set_fnirs_metric(self, i: int):
        """切换 ΔHbO2/ΔHbR：整条历史曲线立即换成另一份缓冲，不等新帧覆盖。"""
        if self.cmb_fnirs.currentIndex() != i:
            self.cmb_fnirs.blockSignals(True)
            self.cmb_fnirs.setCurrentIndex(i)
            self.cmb_fnirs.blockSignals(False)
        show_hbo = i == 0
        if self.show_hbo == show_hbo:
            return
        self.show_hbo = show_hbo
        self._apply_axis_labels()
        # 切指标是"换显示的数据源", 只重绘已有缓冲, 不取新帧、也不因停流>2s
        # 把历史曲线清成"等待数据…"(用户正是要对着那段对比 HbO2/HbR)。
        self._tick(repaint_only=True)

    def _toggle_ch(self, k: int, v: bool):
        self.ch_enable[k] = v
        self.plots[k].setVisible(v)
        self._overlay_curves[k].setVisible(v)
        if self._stack.currentWidget() is self._overlay_page:
            self._tick(force=True)

    # ---- 4 路一页的分页导航 ----
    def _page_title(self, idx: int) -> str:
        a = idx * PAGE_SIZE
        b = min(a + PAGE_SIZE, self.n_total)
        return f"第 {idx + 1}/{len(self._pages)} 页 · {self._names[a]}~{self._names[b - 1]}"

    def _show_page(self, idx: int):
        """切到指定页。页内 2×2 布局永不重排，放大还原才可逆。"""
        if not self._pages:
            return
        self._page = max(0, min(int(idx), len(self._pages) - 1))
        self._page_stack.setCurrentIndex(self._page)
        self._btn_prev_page.setEnabled(self._page > 0)
        self._btn_next_page.setEnabled(self._page < len(self._pages) - 1)
        self._lbl_page.setText(self._page_title(self._page))
        # 工具栏"放大当前"应对准本页第一路，而不是已翻走那一页的旧焦点。
        self._focus_idx = min(self._page * PAGE_SIZE, len(self.plots) - 1)

    def _turn_page(self, step: int):
        """滚轮 / 左右滑 / 按钮翻页；单通道放大态不改页。"""
        if getattr(self, "_solo", None) is not None:
            return
        self._show_page(self._page + int(step))

    def eventFilter(self, obj, ev):
        """网格页滚轮缩放时间轴；翻页只用按钮/左右拖拽/滑动手势。

        旧版把普通滚轮吞掉做翻页（Ctrl+滚轮才缩放），现场直接滚滚轮时
        时间轴不动、通道却翻页，看着像"上滑下滑都在放大"。滚轮是缩放
        时间轴的第一入口，必须放行给 ViewBox.wheelEvent（上滑放大、
        下滑缩小）；翻页交给工具栏按钮和左右拖拽，不再抢滚轮。
        """
        watch = obj in self.plots or obj in getattr(self, "_plot_viewboxes", [])
        if getattr(self, "_solo", None) is not None or not watch:
            return super().eventFilter(obj, ev)
        t = ev.type()
        # 滚轮不在此拦截：放行到 ViewBox.wheelEvent 做时间轴缩放。
        # 翻页保留：左右拖拽(MouseButtonPress/Release)与手势(QEvent.Gesture)。
        if t == QtCore.QEvent.MouseButtonPress and ev.button() == QtCore.Qt.LeftButton:
            self._drag_start = ev.pos()
            self._drag_obj = obj
        elif t == QtCore.QEvent.MouseButtonRelease and self._drag_start is not None \
                and obj is self._drag_obj:
            dx = ev.pos().x() - self._drag_start.x()
            dy = ev.pos().y() - self._drag_start.y()
            self._drag_start = None
            self._drag_obj = None
            if abs(dx) > 70 and abs(dx) > abs(dy) * 1.5:
                self._turn_page(1 if dx < 0 else -1)
                ev.accept()
                return True
        elif t == QtCore.QEvent.Gesture:
            try:
                g = ev.gesture(QtCore.Qt.SwipeGesture)
                if g is not None:
                    self._turn_page(1 if g.direction() == QtCore.Qt.SwipeLeft else -1)
                    ev.accept()
                    return True
            except Exception:  # noqa: BLE001 - 无触摸/无手势支持的构建直接忽略
                pass
        return super().eventFilter(obj, ev)

    def _set_view_tab(self, index: int):
        """切换分图/叠加图，保留当前时间范围和采集、暂停状态。"""
        if self._solo is not None:
            self._restore_grid()
        source = (self._overlay if self._stack.currentWidget() is self._overlay_page
                  else self.plots[self._page * PAGE_SIZE])
        lo, hi = self._view_bounds(source)
        overlay = index == 1
        if overlay:
            self._overlay.setXRange(lo, hi, padding=0)
            self._stack.setCurrentWidget(self._overlay_page)
            self._zoom_src = -2
        else:
            for plot in self.plots:
                plot.setXRange(lo, hi, padding=0)
            self._stack.setCurrentWidget(self._grid_page)
            self._zoom_src = 0
        self.btn_solo.setEnabled(not overlay)
        self.btn_overlay_zoom.setVisible(overlay)
        self.btn_overlay_reset.setVisible(overlay)
        if self._follow:
            self._recalc_x_left()
            self._reset_x_range()
        self._tick(force=True)

    def _sync_overlay_viewbox(self):
        left = self._overlay.getViewBox()
        # 两个 ViewBox 的 boundingRect 都额外扩 0.5px，直接用 sceneBoundingRect
        # 会让右侧宽 1px，时间轴末端产生几个毫秒的偏差。
        self._overlay_fnirs_vb.setGeometry(left.geometry())
        self._overlay_fnirs_vb.linkedViewChanged(left, self._overlay_fnirs_vb.XAxis)

    def _apply_overlay_scale(self):
        """仅在初始化或用户点 Zoom/重置时修改双纵轴，实时刷新不自动缩放。"""
        self._overlay.setYRange(*self._overlay_eeg_range, padding=0)
        self._overlay_fnirs_vb.setYRange(*self._overlay_fnirs_range, padding=0)

    def _reset_overlay_scale(self):
        self._overlay_eeg_range = (-100.0, 100.0)
        self._overlay_fnirs_range = (-0.5, 0.5)
        self._apply_overlay_scale()

    @staticmethod
    def _fit_overlay_range(values, minimum_span: float):
        data = np.asarray(values, dtype=float).reshape(-1)
        data = data[np.isfinite(data)]
        if data.size == 0:
            return None
        low, high = np.percentile(data, (1.0, 99.0))
        mid = float((low + high) / 2.0)
        half = max(float((high - low) * 0.55), minimum_span / 2.0)
        return (mid - half, mid + half)

    def _zoom_overlay(self):
        """一次性适配当前可见时间窗内的曲线，之后固定左右 Y 范围。"""
        if self._recv < 2:
            return
        lo, hi = self._view_bounds(self._overlay)
        for buf, fs, start, end, minimum, attr in (
            (self.buf_eeg, self.fs_eeg, 0, self.n_eeg, 20.0, '_overlay_eeg_range'),
            (self.buf_fn, self.fs_fnirs, self.n_eeg, self.n_total, 0.02,
             '_overlay_fnirs_range'),
        ):
            first = max(0, int(math.floor(lo * fs)))
            count = max(2, int(math.ceil((hi - lo) * fs)) + 2)
            _, segment = self._take(buf, first, count, fs, int(self._recv))
            if segment is None:
                continue
            rows = [segment[i - start] for i in range(start, end)
                    if self.ch_enable[i] and self._ch_ok[i]]
            if rows:
                fitted = self._fit_overlay_range(np.concatenate(rows), minimum)
                if fitted is not None:
                    setattr(self, attr, fitted)
        self._apply_overlay_scale()

    def _paint_overlay(self, xe, seg_e, xf, seg_f, why=None):
        visible = 0
        for i, curve in enumerate(self._overlay_curves):
            if not (self.ch_enable[i] and self._ch_ok[i]):
                curve.setData([], [])
            elif i < self.n_eeg and seg_e is not None:
                curve.setData(xe, seg_e[i])
                visible += 1
            elif i >= self.n_eeg and seg_f is not None:
                curve.setData(xf, seg_f[i - self.n_eeg])
                visible += 1
            else:
                curve.setData([], [])
        if visible:
            self._overlay_tip.hide()
        else:
            self._overlay_tip.setText(
                why or ('等待数据…' if self._recv == 0 else '当前时间窗无可见通道'))
            lo, hi = self._view_bounds(self._overlay)
            self._overlay_tip.setPos((lo + hi) / 2.0, 0.0)
            self._overlay_tip.show()
    # ---- 单通道放大 / 还原 ----
    def _title_of(self, i: int) -> str:
        return self._names[i] if i < len(self._names) else f"CH{i+1}"

    def _solo_header(self, i: int) -> str:
        """放大页标题必须写单位和指标：波长视图要能看出当前是波长1还是波长2。"""
        if i < self.n_eeg:
            unit = self.eeg_unit
        elif self.wave_view:
            unit = f"ADC码·波长{1 if self.show_hbo else 2}"
        else:
            unit = self.fnirs_unit
        return (f"{self._title_of(i)}　单通道放大 · 纵轴单位：{unit}"
                "（双击波形 / 按 Esc / 点右上角返回）")

    def _set_left_label(self, plot, i: int, short: bool = False):
        """纵轴单位跟着通道与链路走：fNIRS 是 µM，文本链路的 EEG 是"单位待定"。

        short=True 给 14 图网格用：格子只有二三十像素高，长的旋转标题会被裁成
        "单位."这种半截字，刻度数字也没地方放。网格里只写通道类型，完整单位在放大页看。
        """
        if i < self.n_eeg:
            # 网格页也要带 µV：现场看的是纵轴刻度数值，没单位就不知道量纲。
            # 文本链路 unit_unknown 时 eeg_unit 写"原始值·单位待定"，短标签放不下
            # 那么长的括号，仍只写 EEG，完整单位去放大页看。
            unit = None if (short and getattr(self, 'unit_unknown', False)) else self.eeg_unit
            plot.setLabel('left', 'EEG', units=unit)
        else:
            # S1: 默认按 ΔHbO2/ΔHbR 标注, 量纲 µM, 由上位机 MBLL 解算。
            # 最初的两路显示：图内也写当前是波长1还是波长2，单位 ADC码。
            # 不许把原始码冒充 µM，也不许只写"原始码"让现场分不清是哪一路。
            if self.wave_view:
                wave = 1 if self.show_hbo else 2
                plot.setLabel('left', f'原始码 波长{wave}' if short
                              else f'fNIRS 原始码 波长{wave}', units=self.fnirs_unit)
            else:
                plot.setLabel('left',
                              'ΔHbO2·ΔHbR' if short else 'ΔHbO2/ΔHbR',
                              units=self.fnirs_unit)
        self._style_axes(plot)

    @staticmethod
    def _style_axes(plot):
        """轴颜色 + 关掉 pyqtgraph 的 SI 前缀缩写。

        颜色：默认前景色是配置项 'd'（解析成 #969696 深灰），黑底上对比度很低。
        显式给浅灰，不依赖 pyqtgraph 的全局配置。

        注意：离屏渲染（QT_QPA_PLATFORM=offscreen，本机无字体）下 drawText 一个
        像素都不出，连按钮文字都看不见 —— 所以"截图里轴上没有数字"不能当作
        轴没画刻度的证据，验证刻度只能读 tickStrings / viewRange。

        SI 前缀：默认 autoSIPrefix=True 时，纵轴 -120300 会被画成 "-120"（内部乘
        0.001），而"(x1000)"这个乘数只在 labelUnits 为空时才拼进轴标签；我们给轴
        设了"原始值·单位待定"，于是乘数被静默丢掉 —— 现场看到的 -120 与终端里的
        -120362.52 差 1000 倍，直接判成"数据不对"。宁可刻度长一点，也不能改写数值。
        """
        for name in ('left', 'bottom'):
            try:
                ax = plot.getAxis(name)
                ax.enableAutoSIPrefix(False)
                # 关键：pyqtgraph 的 enableAutoSIPrefix(False) 只是把标志置 False，
                # 它自己仍会调 updateAutoSIPrefix()。若此刻 Y 量程已经是 -161437
                # 这种六位数，内部 autoSIPrefixScale 会被写成 0.001；之后
                # generateDrawSpecs 一律按 `值 × scale` 生成刻度文字，
                # 于是一放大就显示 -161.5 —— 正是现场"数字被藏了几位"。
                # 标志关了不等于系数是 1，必须一起按回去。
                ax.autoSIPrefixScale = 1.0
                ax.labelUnitPrefix = ''
                ax._updateLabel()       # 标签里的"(k原始值)"也要一并去掉
                # 轴线和刻度文字分开设：setPen 只管轴线/刻度，不保证管文字
                ax.setPen(pg.mkPen('#c8c8c8'))
                ax.setTextPen(pg.mkPen('#e6e6e6'))
            except Exception:  # noqa: BLE001
                pass

    def _on_plot_click(self, ev, i: int):
        """点一下记住"当前是哪一路"，双击则放大/还原。"""
        self._focus_idx = i
        if not ev.double():
            return
        if self._solo == i:
            self._restore_grid()
        else:
            self._solo_plot(i)

    def _toggle_solo(self):
        if self._solo is None:
            self._solo_plot(self._focus_idx)
        else:
            self._restore_grid()

    def _solo_plot(self, i: int):
        """放大第 i 路：切成大图页，保留原时间视野，只按这一路重新算量程。"""
        if not (0 <= i < len(self.plots)):
            return
        self._solo = i
        self._zoom_src = i if i < self.n_total else -1
        self._lbl_solo.setText(self._solo_header(i))
        self._set_left_label(self._big, i)
        self._big.setTitle("")
        # 放大只换页，不跳时间：网格里缩到哪一段，放大后就看哪一段。
        # 旧写法强制 follow=True + _reset_x_range()，把用户刚缩好的视野丢了，
        # 暂停后再放大就直接跳到最新一段（现场："暂停只显示一段时间"）。
        lo, hi = self._view_bounds(self.plots[i])
        self._big.setXRange(lo, hi, padding=0)
        self._stack.setCurrentWidget(self._solo_page)
        self.btn_solo.setText("⤢ 返回 4 图")
        # _follow / btn_follow 原样保留：手动缩放过就继续停在那一段
        self._tick(force=True)            # 立刻重画，不要等下一个 40ms 节拍

    def _restore_grid(self):
        """回到默认 4 图一页。时间视野与跟随状态都原样带回来。"""
        if self._solo is None:
            return
        lo, hi = self._view_bounds(self._big)
        self._zoom_src = self._solo if 0 <= self._solo < self.n_total else 0
        self._solo = None
        for p in self.plots:
            p.setXRange(lo, hi, padding=0)
        self._stack.setCurrentWidget(self._grid_page)
        self.btn_solo.setText("⤢ 单通道放大")
        self._tick(force=True)
    def _set_eeg_scale(self, i: int):
        """幅度标尺: 0=自动, 1..N=固定 EEG_SCALE_CHOICES[i-1] µV。

        档位表只有 EEG_SCALE_CHOICES 一份；切固定档后立刻重绘，否则要等
        下一个 40ms tick 才生效，现场会以为按钮没反应。
        """
        self.eeg_scale_auto = (i == 0)
        if not self.eeg_scale_auto:
            self.eeg_scale = EEG_SCALE_CHOICES[max(0, min(i - 1, len(EEG_SCALE_CHOICES) - 1))]
            self._tick(force=True)

    def _set_fnirs_scale(self, i: int):
        """fNIRS 幅度标尺: 0=自动, 1~5=固定 ±50/±100/±500/±1000/±2000。

        只改显示量程：原始码、ΔOD、MBLL 浓度与 CSV 一律不动。
        切档后强制重绘一次，否则要等下一个 40ms tick 才生效，现场以为按钮没用。
        """
        choices = (50.0, 100.0, 500.0, 1000.0, 2000.0)
        self.fnirs_scale_auto = (i == 0)
        if not self.fnirs_scale_auto:
            self.fnirs_scale = choices[max(0, min(i - 1, len(choices) - 1))]
            self._tick(force=True)
        elif self.fnirs_version:
            # 从固定档回自动：立刻回到按实测峰值贴合，不等下一帧数据。
            self._tick(force=True)
    # ---- 时间轴 / 跟随 ----
    def _set_win(self, i: int):
        """时间窗切换后立刻重设横轴，不然要等下一次重绘才对齐。"""
        if i < 0 or i >= len(self.WIN_CHOICES):
            return
        if self.cmb_win.currentIndex() != i:
            self.cmb_win.blockSignals(True)
            self.cmb_win.setCurrentIndex(i)
            self.cmb_win.blockSignals(False)
        self.win_s = self.WIN_CHOICES[i]
        for vb in self._plot_viewboxes + [self._big.getViewBox(), self._overlay.getViewBox()]:
            if isinstance(vb, _MinZoomViewBox):
                vb.min_x_span = self.win_s
        self._recalc_x_left()
        self._reset_x_range()
        self._tick(force=True)
    def _set_clock(self, v: bool):
        """切换「累计时间 / 固定窗口」。切换后立刻重画，避免要等下一帧才对齐。"""
        self._abs_clock = bool(v)
        self.btn_clock.setText("时间轴: 累计" if self._abs_clock else "时间轴: 固定窗口")
        self._recalc_x_left()
        self._reset_x_range()
        self._tick(force=True)
    def _recalc_x_left(self, snap: bool = True):
        """算出当前窗口左边界(秒)。累计模式下随最新样本+提前量滚动；固定窗口恒为 0。

        为什么不取 time.time()-t0 而当"样本数 / 采样率"：文件回放会把 10 s 数据
        在 0.1 s 内灌完，用挂钟会把横轴算成 0.1 s，整段波形挤在左边缘。样本序号
        在实机与回放里都等于"第几个采样点"，两种链路都自洽。

        流畅滚动（2026-12-11 用户要求"x轴不要顿"）：串口/UDP 是突发到包，
        右边界若直接取最新样本，轴就一步一停。改为按挂钟 1×实时匀速前进，
        再按剩余误差温和纠偏（落后追 35%/拍、超前收 8%/拍），数据只当"锚"。
        snap=True(用户动作/换源/暂停重绘) 直接对齐目标，不做平滑。
        右边界超前最新数据窗长的 25%：笔尖追不上右边缘，提前开始滚。
        只改显示范围，数据坐标仍是绝对秒，量程/记录不受影响。
        """
        if not self._abs_clock:
            self._x_left = 0.0
            return
        fe = max(self.fs_eeg, 1e-6)
        lead = self.win_s * 0.25
        target = self._n_eeg / fe + lead
        now = time.monotonic()          # 单调钟：NTP 对时不会让 dt 倒跳
        if snap or self._x_right is None or not (
                isinstance(self._x_right, float) and math.isfinite(self._x_right)):
            self._x_right = target
        else:
            # 挂钟匀速推进；dt 上限 0.25s，防界面卡顿/系统睡眠后猛跳一段
            dt = max(0.0, min(now - (self._x_wall or now), 0.25))
            self._x_right += dt
            err = target - self._x_right
            if err >= 0:
                self._x_right += err * 0.35    # 落后于数据：温和追赶，不成阶跃
            else:
                self._x_right += err * 0.08    # 超前于数据(停发)：慢慢收回空白
            # 硬边界：空白最多再超前一个 lead；笔尖前至少留 0.2×lead，永远撞不到边
            self._x_right = min(self._x_right, target + lead)
            self._x_right = max(self._x_right, target - lead * 0.2)
        self._x_wall = now
        self._x_left = max(0.0, self._x_right - self.win_s)

    def _x_smooth_tick(self):
        """在 25Hz 主绘制节拍里推进横轴，与曲线更新共用一次 Qt 重绘。

        暂停/手动缩放/无数据/停发时不动轴。不要再挂独立定时器：两次
        setXRange/setData 会各自引发 paint，30s 窗下会形成重复绘制。
        """
        if not self._abs_clock or not self._follow or self.paused:
            return
        if self._recv == 0:
            return
        if self._t_rx is None or (time.time() - self._t_rx) > 2.0:
            return                      # 停发超过 2s：不再往空白里滚
        self._recalc_x_left(snap=False)
        self._reset_x_range()
    def _reset_x_range(self):
        """所有图（含大图）统一横轴：左边界 ~ 左边界+窗长，右端是最新一帧。

        「统一」是合同 S1 的硬要求：14 张图必须是同一把尺，不能各画各的。
        只刷当前可见的那一页（性能，2026-12-11）：隐藏页/隐藏大图的 setXRange
        每 40ms 白算一次还压着帧率；切页后下一拍(40ms)自然补上，肉眼无感。
        构造早期 _stack 可能还没建（btn_follow 初始化路径），getattr 防御。
        """
        lo = float(self._x_left); hi = lo + self.win_s
        cur = getattr(self, "_stack", None)
        cur = cur.currentWidget() if cur is not None else None
        if cur is self._grid_page or cur is None:
            page = getattr(self, "_page", 0)
            plots = getattr(self, "plots", None) or []
            tips = getattr(self, "_tips", None) or []
            a = page * PAGE_SIZE
            b = min(a + PAGE_SIZE, len(plots))
            for i in range(a, b):
                plots[i].setXRange(lo, hi, padding=0)
                if i < len(tips):
                    tips[i].setPos((lo + hi) / 2.0, 0.0)
        elif cur is getattr(self, "_solo_page", None):
            self._big.setXRange(lo, hi, padding=0)
            self._big_tip.setPos((lo + hi) / 2.0, 0.0)
        elif cur is getattr(self, "_overlay_page", None):
            self._overlay.setXRange(lo, hi, padding=0)
            self._overlay_tip.setPos((lo + hi) / 2.0, 0.0)
    def _set_follow(self, v: bool):
        self._follow = bool(v)
        if self._follow:
            self._reset_x_range()
    def _on_wheel_zoom(self, span: float):
        """滚轮缩放：只改窗宽，横轴继续跟随最新数据滚动（不冻结）。

        和 _on_manual_zoom（拖拽->冻结看历史）分开：
          - 滚轮：改"看多长"，仍要看最新那一段 -> 写回 win_s，保持 _follow。
          - 拖拽：改"看哪段"，要停在用户拖到的历史位置 -> 关 _follow。
        旧代码把两者都走 _on_manual_zoom，所以一放大横轴就定格，
        用户得再点「跟随最新」才继续滚——这就是"放大后 X 轴不动"的根因。
        """
        try:
            span = float(span)
        except (TypeError, ValueError):
            return
        if not math.isfinite(span) or span <= 0:
            return
        # 滚轮可任意缩放，但要守住最小窗（<0.2s 只剩个点）和下拉最大档。
        span = max(MIN_SPAN_S, min(span, self.WIN_CHOICES[-1]))
        if abs(span - self.win_s) < 1e-6:
            return
        self.win_s = span
        # 下拉框只做显示同步：命中预设就选中，否则显示最近的档但不改 win_s。
        nearest = min(range(len(self.WIN_CHOICES)),
                      key=lambda i: abs(self.WIN_CHOICES[i] - span))
        if self.cmb_win.currentIndex() != nearest:
            self.cmb_win.blockSignals(True)
            self.cmb_win.setCurrentIndex(nearest)
            self.cmb_win.blockSignals(False)
        for vb in self._plot_viewboxes + [self._big.getViewBox(), self._overlay.getViewBox()]:
            if isinstance(vb, _MinZoomViewBox):
                vb.min_x_span = span
        # 关键：保持 _follow=True。下一帧 _tick 会按新 win_s 取最近一窗，
        # _reset_x_range 也用新 win_s 重铺横轴——于是放大后继续滚动。
        if not self._follow:
            self._follow = True
            self.btn_follow.setChecked(True)
        self._recalc_x_left()
        self._reset_x_range()
        self._tick(force=True)

    def _on_manual_zoom(self, src=None):
        """用户拖动横轴就停止自动跟随，停在他拖到的历史位置看那段。

        滚轮不走这里（走 _on_wheel_zoom：改窗宽但继续跟随）；只有拖拽平移
        才是"看过去某一段"，才需要冻结，否则每 40ms 被 setXRange 抢回去。

        src 是用户拖的那张图（0~13，-1=单通道大图）。记住它，之后按它的范围取数据，
        并把所有图统一到同一段，否则缩 A 图、B 图还在老位置，看着像数据对不上。
        时间轴是累计秒数，左边界不许为负；pyqtgraph 的 ViewBox 自己会把视图拖出 0 以前。
        """
        if isinstance(src, int):
            self._zoom_src = src
        if self._follow:
            self._follow = False
            self.btn_follow.setChecked(False)
            self.lbl.setText("已手动缩放：不再自动跟随，点「跟随最新」恢复")
        self._unify_time_axis(src)

    def _unify_time_axis(self, src=None):
        """把用户刚改的那张图的横轴夹到非负，再同步给全部子图和大图。

        空屏（_recv==0）时 _tick 提前 return，原来只有拿到数据时才做同步，
        于是等待数据状态下拖一张图，四张图横轴各走各的 —— 现场截图里
        -6~17 / -20~70 / 1~9 / 8.8~9.8 就是这条路径漏掉的结果。
        """
        big = getattr(self, "_big", None)
        overlay = getattr(self, "_overlay", None)
        targets = list(self.plots) + ([big] if big is not None else [])
        if overlay is not None:
            targets.append(overlay)
        if not targets:
            return
        if src == -1 and big is not None:
            ref = big
        elif src == -2 and overlay is not None:
            ref = overlay
        elif isinstance(src, int) and 0 <= src < len(self.plots):
            ref = self.plots[src]
        else:
            ref = (big if (self._solo is not None and big is not None) else
                   overlay if (overlay is not None and
                               self._stack.currentWidget() is self._overlay_page) else
                   self.plots[self._page * PAGE_SIZE])
        v0, v1 = self._view_bounds(ref)
        # 有数据时一次夹进"还有数据"的区间：和 _tick 用同一个 _clamp_to_data。
        # 旧写法 v0<0 就 v1-=v0 右移保窗宽，滚轮往回缩时 pyqtgraph 先把 v0
        # 拉得很负，右移后 v1 暴涨；下一帧 _tick 的 clamp 又把它拽回 30s，
        # 两处每帧对拉 -> 横轴反复横跳。这里提前夹好，_tick 再夹就是同一段。
        recv = int(getattr(self, "_recv", 0))
        fe = max(self.fs_eeg, 1e-6)
        if recv > 0:
            # 自由平移/缩放：保留用户选的区间，只把下界夹到 0（能一路拉到 0 停住），
            # 上界夹到当前累计时长。不钉死左端——用户要能看任意一段。
            # 两处（滚轮事件、每帧 _tick）都调同一个 _clamp_to_data，口径一致防横跳。
            v0, v1 = self._clamp_to_data(v0, v1, 0.0, recv / fe,
                                        max(MIN_SPAN_S, 2.0 / fe))
        elif v0 < 0.0:
            v1 -= v0                       # 空屏无区间可夹，仅右移守住非负
            v0 = 0.0
        for p in targets:
            a, b = self._view_bounds(p)
            if abs(a - v0) > 1e-6 or abs(b - v1) > 1e-6:
                p.setXRange(v0, v1, padding=0)
    def _apply_axis_labels(self):
        """单位随链路变：二进制是折算后的 μV，文本是未换算的原始值。

        网格用短标题（格子太矮，长标题会被裁成半截），放大页用完整单位。
        """
        for i, p in enumerate(self.plots):
            self._set_left_label(p, i, short=True)
        if self._solo is not None:
            self._set_left_label(self._big, self._solo)
            self._lbl_solo.setText(self._solo_header(self._solo))
        self._overlay.setLabel('left', 'EEG', units=self.eeg_unit)
        # S1: 无论链路是 fw100 还是文本, fNIRS 都按 ΔHbO2/ΔHbR 显示, 由上位机解算。
        if self.wave_view:
            self._overlay.setLabel(
                'right',
                f'fNIRS 0{self.fnirs_version} 原始码 波长{1 if self.show_hbo else 2}',
                units=self.fnirs_unit)
        else:
            self._overlay.setLabel('right',
                                   ('fNIRS ΔHbO2' if self.show_hbo else 'fNIRS ΔHbR'),
                                   units=self.fnirs_unit)
    @staticmethod
    def _fast_curve(item):
        """曲线渲染配置：抽稀在 _take 层做，pyqtgraph 侧不再 auto 下采样。

        关键（2026-12-11 实测 30 s 窗口卡顿根因）：autoDownsample=True 时，
        pyqtgraph 每次 setXRange 都会作废缓存、对全量数组重算峰值抽稀
        （PlotDataItem._getDisplayDataset：xViewRangeWasChanged and autoDownsample）。
        轴平滑定时器 50 Hz 推范围 × 4 张可见图 × 2 万点 = 每秒数百万点的
        重复抽稀 + (n,2) 临时数组分配，10 s 窗扛得住、30 s 窗就掉帧。
        改成 auto=False 后滚动只复用缓存路径（零重算），数据抽稀由
        _take 的 min/max 一次性完成（25 Hz setData 时）。不开 setClipToView
        —— 它会让视口外曲线 getData() 返回 None（2026-12-11 自测发现）。
        """
        try:
            item.setDownsampling(auto=False, mode="peak")
        except Exception:  # noqa: BLE001 - 老版本 pyqtgraph 没有这些接口就跳过，不崩界面
            pass
        return item

    @staticmethod
    def _robust_span(row):
        """一段样本 -> (中心, 半幅)，用分位数定量程，单个毛刺不参与。

        返回 None 表示这段没有可用起伏（常数行 / 点数太少），调用方自己兜底。
        """
        try:
            a = np.asarray(row, dtype=float).reshape(-1)
            a = a[np.isfinite(a)]
            if a.size < 8:
                return None
            # 分位数不必在全量上算：30 s×1000 SPS 有 3 万点，每拍 14 路各算一次
            # np.percentile 就是 2 ms 级开销，而分位值对等间隔抽稀几乎不敏感
            # （波形显示本身也按 MAX_DRAW 抽稀）。抽到 ≤2048 点，量程结论不变。
            if a.size > _ROBUST_MAX:
                a = a[:: int(np.ceil(a.size / _ROBUST_MAX))]
            lo, hi = np.percentile(a, [AUTO_Q_LO, AUTO_Q_HI])
            if not (hi > lo):
                return None                 # 常数通道 = 没有数据
            mid = (lo + hi) / 2.0
            half = (hi - lo) / 2.0
            # 极端值离中心不算太远就并进来：真实的大幅波动(眨眼/体动)不能被裁掉
            art = max(abs(float(a.min()) - mid), abs(float(a.max()) - mid))
            if art <= half * AUTO_GLITCH_X:
                half = art
            return mid, half
        except Exception:  # noqa: BLE001
            return None

    def _scale_of(self, seg) -> float:
        """这一段数据需要的半幅量程（贴峰、抗毛刺、有下限）。取不到返回 0。

        三处必须注意：
        1) 用 (max-min)/2 而不是 max(|x|)：真实信号带直流偏置时（如原始码值在
           -8700 附近），按绝对值定量程会得到 20000 却把波形压在框边。
        2) 跳过最大值等于最小值的通道：单列文本模式下只有 CH1 有数据，其余通道
           全是 0 补位，混进来会把峰峰值从 3000 拉到 12000，量程直接锁死在最高档。
        3) 量程要抗毛刺（走 _robust_span 的分位数），否则一个坏帧就把整屏压平。
        """
        try:
            spans = []
            for row in np.atleast_2d(seg):
                rs = self._robust_span(row)
                if rs is not None:
                    spans.append(rs[1] * 2.0)     # 半幅 -> 峰峰
            peak = max(spans) / 2.0 if spans else 0.0
        except Exception:  # noqa: BLE001
            return 0.0
        if not np.isfinite(peak) or peak <= 0:
            return 0.0
        # 量程直接贴合峰值，不再按 1/2/5 取整：
        # 取整会让 126 的峰峰落到 100 档（只占 63%）甚至 200 档（31%），
        # 现场的原话就是"太紧凑，看不出波形浮动"。VOFA 的 Auto 也是贴极值。
        return max(peak * AUTO_PAD, AUTO_MIN_SCALE)

    def _auto_eeg_scale(self, base_seg, view_seg=None):
        """定纵轴半幅量程。base_seg = 基准段（最近一窗），view_seg = 当前视图段。

        为什么要分成两段：纵轴是测量读数，横轴缩放只该改"看哪段时间"。
        旧写法只拿可见段定量程 —— 从 5 s 放大到 0.2 s，可见段的峰峰值小 25 倍，
        纵轴读数就跟着从 -122081~-118623 变成 -121654~-119770，同一条曲线在两种
        缩放下列出两组数，现场会认为测量值本身在变（实测量程 3459 -> 1884）。

        现在基准恒定取"最近一窗"，缩放不影响；只有当视图里的数据确实比基准大一截
        （缩出去看更早的、幅度更大的历史）才抬高量程，避免削顶。只抬不压，
        缩回来时基准接管，读数自动回到原值。
        """
        want = self._scale_of(base_seg)
        if view_seg is not None:
            need = self._scale_of(view_seg)
            if need > want:
                want = need
        if want <= 0:
            return
        # 回差收到 ±15%：贴合得紧，但不会每一帧都跟着噪声跳档
        if want > self.eeg_scale * AUTO_HYST or want < self.eeg_scale / AUTO_HYST:
            self.eeg_scale = want
    def _open_verify(self):
        from verify_center import VerifyCenter
        dlg = VerifyCenter(self); dlg.exec_()
    def set_battery(self, pct: float, raw: str = ""):
        """H6: 电量百分比 + 固件回包原文(格式未确认, 原文用于现场诊断)."""
        self.battery_pct = float(pct)
        self.battery_raw = str(raw or "")
    def _set_record_state(self, state: str):
        """记录按钮三态的唯一入口：文字、颜色、提示、可选列锁定一起改。

        历史上 toggle 的 if/else 各写一次 setText，状态散在两处，容易出现
        "按钮说开始、标签说记录中"。这里统一成一处，状态变量也是唯一事实源。
        """
        self._rec_state = state
        b = self.btn_record
        b.blockSignals(True)   # setChecked 可能回发 toggled，导致重复开/停
        try:
            if state == REC_RUNNING:
                b.setText("● 记录中")
                b.setChecked(True)
                b.setToolTip("正在记录；再次点击 = 结束记录并保存 CSV")
                b.setStyleSheet(
                    "QPushButton{color:#ffffff;background:#c62828;"
                    "border:1px solid #8e0000;border-radius:3px;"
                    "padding:3px 8px;font-weight:bold;}")
            elif state == REC_DONE:
                b.setText("✓ 已结束记录")
                b.setChecked(False)
                b.setToolTip("记录已结束并保存；可再次点击开始新记录")
                b.setStyleSheet(
                    "QPushButton{color:#ffffff;background:#2e7d32;"
                    "border:1px solid #1b5e20;border-radius:3px;"
                    "padding:3px 8px;font-weight:bold;}")
            else:
                b.setText("● 开始记录")
                b.setChecked(False)
                b.setToolTip("点击开始记录；开始到停止的整段时间都会写进文件")
                b.setStyleSheet("")
        finally:
            b.blockSignals(False)
        self.chk_optional_cols.setEnabled(state != REC_RUNNING)
        self.recordStateChanged.emit(state)
        self._refresh_record_status()

    def _csv_display_path(self):
        """状态栏显示相对项目根的路径，解决现场“只看到文件名、找不到文件”的问题。

        只影响显示文案，绝不改动 _csv_path 本身或 CSV 写入位置。
        返回 (短路径用于状态栏, 绝对路径用于 tooltip/日志)。
        """
        from pathlib import Path
        p = getattr(self, "_csv_path", None)
        if p is None:
            return "-", ""
        full = str(Path(p).resolve())
        try:
            root = Path(__file__).resolve().parent.parent
            shown = str(Path(p).resolve().relative_to(root))
        except Exception:
            shown = full
        return shown, full

    def _show_save_path(self, full: str):
        """把本次录制的绝对路径写到状态栏下面那行（可选中复制）。

        full 为空表示这次没有可交付的文件（例如空记录已丢弃），此时清空，
        不能留着上一次的路径让人以为文件还在。
        """
        lbl = getattr(self, "lbl_path", None)
        if lbl is None:
            return
        lbl.setText(f"保存位置: {full}" if full else "")

    def _refresh_record_status(self):
        """记录中的标签每 1s 刷新，显示真实墙钟时长、已写行数和保存路径。"""
        if getattr(self, "_rec_status_error", False):
            return   # 异常提示优先，不能被定时刷新冲掉
        if self._rec_state == REC_RUNNING:
            el = max(0.0, time.time() - self._t0)
            h, rem = divmod(int(el), 3600)
            m, s = divmod(rem, 60)
            shown, full = self._csv_display_path()
            ev = f" · {self._n_events} 事件" if self._n_events else ""
            self.lbl_store.setText(
                f"● 记录中 {h:02d}:{m:02d}:{s:02d} · {self._n_saved} 行{ev} → {shown}"
                "（再次点击结束记录）")
            if full:
                self.lbl_store.setToolTip(full)
            self._show_save_path(full)
        elif self._rec_state == REC_DONE:
            note = f" +{self._rec_pad_n}占位行(非实测)" if self._rec_pad_n else ""
            shown, full = self._csv_display_path()
            ev = f" · {self._n_events} 事件" if self._n_events else ""
            self.lbl_store.setText(
                f"✓ 已结束记录 · {self._n_saved} 行{note}{ev} → {shown}")
            if full:
                self.lbl_store.setToolTip(full)
            self._show_save_path(full)
        else:
            return   # idle 时保留上一次的汇总文字，不覆盖
        self.recordStatusChanged.emit(self.lbl_store.text())

    def _rec_done_to_idle(self):
        """短暂确认后回到可点击状态；期间若已重新开录则不能回退。"""
        if self._rec_state == REC_DONE:
            self._set_record_state(REC_IDLE)

    def _mark_event(self, code: int = 3):
        """事件标记：只下发命令，等设备在帧内回写 event_type。

        为什么不在本地缓冲里插一条标记：CSV 的 event_type 列是设备回的，
        XDF 的 Markers 流又是从 CSV 转出来的；本地插一条就成了"上位机自己
        写的事件"，与设备侧对不上，事后无法证明触发真的送到了板子。
        code 默认 3 = EV_SOFT（上位机软件标记），取值域见 core_events。
        """
        if self.marker_sender is None:
            msg = "事件标记未发送：本窗口未接设备命令链路（离线/自检窗口）"
            self.statusBar().showMessage(msg, 6000)
            return msg
        try:
            info = self.marker_sender(int(code))
        except Exception as e:  # noqa: BLE001 - 按钮回调抛异常会被 Qt 吞掉
            msg = f"事件标记发送失败: {type(e).__name__}: {e}"
            self.statusBar().showMessage(msg, 8000)
            return msg
        msg = (f"事件标记已下发 type={int(code)}；等设备回写 event_type 后"
               f"记录状态里的「事件」计数会 +1。{info or ''}").strip()
        self.statusBar().showMessage(msg, 8000)
        return msg

    def _toggle_record(self, on: bool):
        import datetime
        if on:
            # 录制中锁定可选列开关，防止表头按旧值写、行按新值写导致错位。
            self._optional_cols_recording = bool(self.chk_optional_cols.isChecked())
            self.chk_optional_cols.setEnabled(False)
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            # 目录解析统一走 records_dir()：EV1_RECORDS_DIR 可覆盖（测试隔离），
            # 真机不设该变量时仍落在程序目录的 records/ 下。
            rec_dir = records_dir()
            rec_dir.mkdir(parents=True, exist_ok=True)
            self._csv_path = rec_dir / f"sleep_record_{ts}.csv"
            from exporters import CsvWriter
            import contract
            # 表头按契约三组列: 必需(含20路原始码值+20路光强) + 可选(OD/HbO/HbR) [+ 扩展]
            # v04 分组会话才追加 group_id/opt_dt_us/slot_mask 三列（交接 §4.5）。
            # 旧定长串口协议表头一列不变：甲方按旧列名读 CSV 的脚本不会错位。
            # 判断来源两个：连接时由 main_window 按 source.v04 写入的 trace_v04；
            # 或已经收到过 v04 帧（先记录后连接的情况）。
            trace_v04 = (bool(getattr(self, "trace_v04", False))
                         or hasattr(self, "_v04_group_id"))
            self._trace_cols_recording = trace_v04
            self._writer = CsvWriter(
                self._csv_path,
                header=contract.csv_header(optional=self._optional_cols_recording,
                                           extra=self.extra_cols,
                                           trace=trace_v04),
            )
            self._n_saved = 0; self._t0 = time.time(); self._t_sampling0 = None
            self._n_events = 0
            self._rec_pad_n = 0
            self._rec_status_error = False
            # S2③：本次记录生效的换算系数写旁车文件，甲方凭它+原始码列独立复算。
            # 失败必须可见：写不出来就在状态栏和控制台报，不能静默交付一个没法复算的 CSV。
            self._rec_sidecar_path = None
            try:
                from exporters import write_coefficients_sidecar
                self._rec_sidecar_path = write_coefficients_sidecar(
                    self._csv_path, baseline_samples=getattr(self, "n_baseline", None),
                    # I0 通常在录制之前就建好了，CSV 里没有这段基线样本；
                    # 不随快照交付，甲方光凭系数无法逐格复算 od/hbo/hbr。
                    baseline_i0=getattr(self, "_base_rows", None))
            except Exception as e:
                self._rec_status_error = True
                self.lbl_store.setText(f"● 系数快照写入失败: {type(e).__name__}: {e}")
                print(f"[记录] 系数快照写入失败: {type(e).__name__}: {e}")
            self.btn_export.setEnabled(False)
            self._set_record_state(REC_RUNNING)
        else:
            # 表头要先留一份: writer.close() 之后不再可靠。补占位行必须列数完全一致。
            header = list(getattr(self._writer, "header", [])) if self._writer else None
            if self._writer: self._writer.close(); self._writer = None
            el = time.time()-self._t0
            # 文件时长 = 点开始到点停止的墙钟时长。设备停发(充电锁/链路断)时
            # 没有帧就没有行, 原本文件会在最后一帧处截断; 这里按实测采样率把
            # 空缺段补成空值行(测量列留空、seq=-1, 绝不写 0 冒充实测)。
            pad_n = 0
            if self._n_saved > 0 and self._csv_path is not None:
                try:
                    from exporters import pad_csv_to_wall
                    pad_n, _ = pad_csv_to_wall(
                        self._csv_path, el, max(1.0, self.fs_eeg),
                        header=header, device_id=self._device_id)
                except Exception as e:
                    # 失败必须可见: 文件时长会短于墙钟, 明确报出来而不是静默
                    self._rec_status_error = True
                    self.lbl_store.setText(f"● 补占位行失败: {type(e).__name__}: {e}")
                    print(f"[记录] 补占位行失败: {type(e).__name__}: {e}")
            self._rec_pad_n = pad_n
            if self._n_saved <= 0 and self._csv_path is not None:
                try: self._csv_path.unlink(missing_ok=True)
                except Exception: pass
                # 空记录丢弃时旁车系数文件一起删，不留孤立快照
                if getattr(self, "_rec_sidecar_path", None):
                    try: self._rec_sidecar_path.unlink(missing_ok=True)
                    except Exception: pass
                self._csv_path = None
                self._rec_sidecar_path = None
                self.btn_export.setEnabled(False)
                self._rec_status_error = True
                self.lbl_store.setText("空记录已丢弃, 未生成文件")
                self._show_save_path("")   # 文件已删，不能留着路径
                self._set_record_state(REC_DONE)
                QtCore.QTimer.singleShot(REC_DONE_MS, self._rec_done_to_idle)
                return
            self.btn_export.setEnabled(self._n_saved > 0)
            self._set_record_state(REC_DONE)
            QtCore.QTimer.singleShot(REC_DONE_MS, self._rec_done_to_idle)
    # ---- 光学系数配置接口（S1：DPF/消光系数写入软件并经甲方确认）----
    def _optical_config_dialog(self):
        """构造填写对话框；拆出来让测试能填值，不必真的弹出模态窗口。"""
        cfg = config_loader.load_fnirs_calibration()
        opt, mb = cfg["optical"], cfg["mbll"]
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("光学系数设置（DPF / 消光系数 / 定标）")
        vbox = QtWidgets.QVBoxLayout(dlg)
        note = QtWidgets.QLabel(
            "S1 要求：DPF 与消光系数取值写入协议/软件文档并经甲方确认。\n"
            f"当前状态：定标={opt.get('status')}；MBLL={mb.get('status')}。\n"
            "留空表示未定标；勾选只由填写人按甲方确认结果负责，程序不代填数值。")
        note.setWordWrap(True)
        vbox.addWidget(note)

        # 逐通道定标表（十槽×两波长）只读展示：20 个数字逐格手抄是本环节最容易
        # 抄错的地方，所以界面不给输入框，只给状态 + 唯一写入口。
        try:
            pc = config_loader.load_per_channel()
            def _cnt(table):
                return 0 if table is None else len(table) * len(table[0])
            if pc["status"] == "recorded":
                pc_tail = (f"实测 {pc['measured_at'] or '时间未填'}；"
                           f"仪器 {pc['instrument'] or '未填'}；操作 {pc['operator'] or '未填'}")
            else:
                pc_tail = "当前为空：运行期回退到下面两个统一暗电流标量"
            pc_lbl = QtWidgets.QLabel(
                f"逐通道定标表：dark {_cnt(pc['dark'])}/20 个、k {_cnt(pc['k'])}/20 个"
                f"（状态 {pc['status']}）。\n{pc_tail}。\n"
                "20 个实测值不在此逐格手填（手抄一遍最容易错）：由 tools/fnirs_cal.py "
                "取回原文后经 config_loader.save_per_channel() 写入，写表不等于定标通过。")
            pc_lbl.setObjectName("per_channel_status")
            pc_lbl.setWordWrap(True)
            vbox.addWidget(pc_lbl)
        except Exception as e:  # noqa: BLE001 - 配置坏了要显示出来，不许静默
            err_pc = QtWidgets.QLabel(f"逐通道定标表读取失败：{e}")
            err_pc.setObjectName("per_channel_error")
            err_pc.setWordWrap(True)
            vbox.addWidget(err_pc)

        form = QtWidgets.QFormLayout()
        fields = {}

        def add(key, label, value, tip):
            le = QtWidgets.QLineEdit("" if value is None else str(value))
            le.setToolTip(tip)
            form.addRow(label, le)
            fields[key] = le

        add("lux_per_lsb", "lux_per_lsb (lux/LSB)", opt.get("lux_per_lsb"),
            "原始码值→绝对光强/光功率密度定标系数；留空=未定标。CSV intensity 列按 §3.1 写暗修正 ADC，不用此系数")
        add("dark_760", "暗电流 Dark760 (ADC)", opt["dark_760"],
            "文档 §3.1：遮光测得的 760nm 暗电流；当前默认是调试值 0")
        add("dark_850", "暗电流 Dark850 (ADC)", opt["dark_850"],
            "文档 §3.1：遮光测得的 850nm 暗电流；当前默认是调试值 0")
        add("e_hbo_760", "ε HbO₂ @760nm (mM⁻¹cm⁻¹)", mb["e_hbo_760"], "消光系数")
        add("e_hbr_760", "ε HbR  @760nm (mM⁻¹cm⁻¹)", mb["e_hbr_760"], "消光系数")
        add("e_hbo_850", "ε HbO₂ @850nm (mM⁻¹cm⁻¹)", mb["e_hbo_850"], "消光系数")
        add("e_hbr_850", "ε HbR  @850nm (mM⁻¹cm⁻¹)", mb["e_hbr_850"], "消光系数")
        add("dpf_760", "DPF @760nm", mb["dpf_760"], "微分路径因子，无量纲")
        add("dpf_850", "DPF @850nm", mb["dpf_850"], "微分路径因子，无量纲")
        add("src_det_cm", "源检距 L (cm)", mb["src_det_cm"], "光源到探测器距离")
        vbox.addLayout(form)

        # DPF 经验公式（配置 dpf_model 段）必须在这个界面里看得见。
        # 关键：下面这些控件**不进 fields** —— _save_optical_config 会把 fields
        # 里每个 QLineEdit 当数值提交给 save_coefficients，混进文本会写坏配置。
        dlg._dpf_formula_trace = None
        dlg.setMinimumWidth(460)
        try:
            model = config_loader.load_dpf_model()
        except Exception as e:  # noqa: BLE001 - 读取失败要显示, 不许静默
            model = None
            err_lbl = QtWidgets.QLabel(f"DPF 公式配置读取失败：{e}")
            err_lbl.setObjectName("dpf_model_error")
            err_lbl.setWordWrap(True)
            vbox.addWidget(err_lbl)
        if model is not None:
            # 与顶部说明标签同级、不套 QGroupBox：嵌套布局离屏实测会把多行
            # 文字和年龄输入框压成重叠。这里用一个 wordWrap QLabel 承载全部。
            # 公式文本与系数全部来自配置，界面里不抄任何数字。
            c = model["coefficients"]
            age_txt = ("年龄未录入（age_years=null）" if model["age_years"] is None
                       else f"年龄 A={model['age_years']:g} 岁")
            f = model["formula"]
            cut = f.find(" - ", 40)
            f_display = (f[:cut] + "\n         " + f[cut + 1:]) if cut > 0 else f
            src = model["source"]
            src_short = src if len(src) <= 60 else src[:60] + "…"
            info = QtWidgets.QLabel()
            info.setObjectName("dpf_model_info")
            info.setWordWrap(True)
            # QLabel 多行在 QVBoxLayout 里的 heightForWidth 会少算一行，离屏
            # 实测末行被下面的年龄输入框盖住；给足最小高度兜底。
            info.setMinimumHeight(9 * info.fontMetrics().lineSpacing() + 12)
            info.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            info.setText(
                "DPF 经验公式（dpf_model 段 · 离线标定 · 运行期不启用）\n"
                + f_display + "\n"
                + "系数：{c0:g}, {age_coeff:g}, {age_exp:g}, {lambda3:g}, "
                  "{lambda2:g}, {lambda1:g}\n".format(**c)
                + "出处：" + src_short + "\n"
                + f"状态：{'已启用' if model['active'] else '未启用（active=false）'}"
                  f" · {age_txt}；运行期只用上方两个 DPF 固定值，不求解此公式。")
            info.setToolTip(
                "完整出处：" + src + "\n适用：" + model["applies_to"]
                + f"\nλ 范围 {model['wavelength_nm_range']} nm；"
                  f"A 范围 {model['age_years_range']} 岁")
            vbox.addWidget(info)

        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("受试者年龄 A (岁)"))
        age_edit = QtWidgets.QLineEdit(
            "" if model is None or model["age_years"] is None
            else str(model["age_years"]))
        age_edit.setObjectName("dpf_age_edit")
        age_edit.setPlaceholderText("留空=未录入")
        row.addWidget(age_edit)
        btn_formula = QtWidgets.QPushButton("按公式填入 DPF")
        btn_formula.setObjectName("dpf_apply_formula_btn")
        row.addWidget(btn_formula)
        vbox.addLayout(row)
        result_lbl = QtWidgets.QLabel("")
        result_lbl.setObjectName("dpf_formula_result")
        result_lbl.setWordWrap(True)
        vbox.addWidget(result_lbl)

        def _fill_dpf_from_formula():
            try:
                if model is None:
                    raise ValueError("DPF 公式配置不可用，见上方错误")
                raw = age_edit.text().strip()
                if not raw:
                    raise ValueError("未填受试者年龄 A；年龄是个体参数，程序不代填默认值")
                age = float(raw)
                import dpf_calibration
                # 波长从字段名 dpf_<nm> 解析，不在这里复制 760/850 常量。
                dpf_keys = [k for k in fields
                            if k.startswith("dpf_") and k[4:].isdigit()]
                wls = [float(k[4:]) for k in dpf_keys]
                if len(wls) != 2:
                    raise ValueError(f"DPF 字段解析异常：{dpf_keys}")
                vals = dpf_calibration.calibrate_dpf(age, wls)
                for k in dpf_keys:
                    fields[k].setText(f"{vals[float(k[4:])]:.4f}")
                dlg._dpf_formula_trace = {
                    "age_years": age,
                    "wavelengths_nm": sorted(wls),
                    "formula": model["formula"],
                }
                # 公式值不等于甲方确认值：自动取消该勾选，若甲方确实确认过
                # 该方法与取值，必须由填写人重新勾选，不能沿用旧勾选冒充。
                cks["mbll"].setChecked(False)
                result_lbl.setText(
                    f"已按 A={age:g} 岁填入 DPF（尚未保存，点 OK 才写入配置）；"
                    "年龄只作为公式留痕写入 mbll.dpf_age_years，不写入 dpf_model.age_years。"
                    "公式值已自动取消「甲方确认」勾选，若甲方确认过该方法与取值请重新勾选。")
            except Exception as e:  # noqa: BLE001 - 失败必须可见
                dlg._dpf_formula_trace = None
                result_lbl.setText(f"计算失败：{e}")
                QtWidgets.QMessageBox.warning(dlg, "DPF 公式计算失败", str(e))

        btn_formula.clicked.connect(_fill_dpf_from_formula)

        cks = {
            "optical": QtWidgets.QCheckBox("lux_per_lsb 已经甲方定标确认"),
            "mbll": QtWidgets.QCheckBox("DPF / 消光系数取值已经甲方确认"),
        }
        cks["optical"].setChecked(opt.get("status") == "confirmed_by_partner")
        cks["mbll"].setChecked(mb.get("status") == "confirmed_by_partner")
        for c in cks.values():
            vbox.addWidget(c)
        bb = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        vbox.addWidget(bb)
        return dlg, fields, cks

    def _save_optical_config(self, fields, cks, formula_trace=None):
        """保存字段 → 唯一配置 JSON → 重载默认系数；异常由调用方显示。

        formula_trace：仅当用户显式点过「按公式算并填入」才有值；此时给 mbll
        加来源留痕，但状态仍由填写人勾选决定，程序不擅自标成甲方确认。
        """
        values = {k: le.text().strip() for k, le in fields.items()}
        values["optical_confirmed"] = cks["optical"].isChecked()
        values["mbll_confirmed"] = cks["mbll"].isChecked()
        cfg = config_loader.save_coefficients(values)
        if formula_trace:
            from datetime import datetime
            mb = cfg["mbll"]
            mb["dpf_source"] = "Scholkmann & Wolf 2013: " + formula_trace["formula"]
            mb["dpf_age_years"] = float(formula_trace["age_years"])
            mb["dpf_wavelengths_nm"] = list(formula_trace["wavelengths_nm"])
            mb["dpf_calibrated_at"] = datetime.now().isoformat(timespec="seconds")
            config_loader.save_fnirs_calibration(cfg)
        p = derive.reload_params()
        self.lux_per_lsb = float(p.lux_per_lsb)
        self.optical_calibrated = bool(p.optical_calibrated)
        self.statusBar().showMessage(
            f"光学系数已保存并生效：{config_loader.CALIBRATION_FILE.name}", 8000)
        return cfg

    def _open_optical_config(self):
        try:
            dlg, fields, cks = self._optical_config_dialog()
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "光学配置读取失败", str(e))
            return
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        try:
            self._save_optical_config(
                fields, cks, getattr(dlg, "_dpf_formula_trace", None))
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "光学系数保存失败", str(e))

    def _set_export_status(self, text):
        """导出状态单一入口：内层标签和外层主窗口状态栏都跟这条信号走。"""
        self.lbl_store.setText(text)
        self.recordStatusChanged.emit(text)

    def _export_all(self, only=None, out_dir=None, _checked=False):
        from pathlib import Path
        if self._csv_path is None:
            self._set_export_status("请先记录CSV再导出")
            return "请先记录CSV再导出"
        # S2: 无预设时弹窗让用户勾选格式+选择保存目录
        if only is None and out_dir is None:
            dlg = QtWidgets.QDialog(self)
            dlg.setWindowTitle("导出 (S2): 选择格式+保存位置")
            fl = QtWidgets.QVBoxLayout(dlg)
            fl.addWidget(QtWidgets.QLabel(f"源: {Path(self._csv_path).name}"))
            cks = {}
            for fmt, tip in [("EDF", "EDFbrowser可读"), ("BDF", "24bit欧洲格式"),
                             ("SNIRF", "Homer3可读"), ("XDF", "pyxdf/MoBI可读")]:
                c = QtWidgets.QCheckBox(f"{fmt} ({tip})")
                c.setChecked(True)
                cks[fmt] = c
                fl.addWidget(c)
            row = QtWidgets.QHBoxLayout()
            le_dir = QtWidgets.QLineEdit(str(Path(self._csv_path).resolve().parent))
            btn_dir = QtWidgets.QPushButton("选择保存位置…")
            btn_dir.clicked.connect(lambda: le_dir.setText(
                QtWidgets.QFileDialog.getExistingDirectory(self, "选择保存位置", le_dir.text())
                or le_dir.text()))
            row.addWidget(le_dir)
            row.addWidget(btn_dir)
            fl.addLayout(row)
            bb = QtWidgets.QDialogButtonBox(
                QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
            bb.accepted.connect(dlg.accept)
            bb.rejected.connect(dlg.reject)
            fl.addWidget(bb)
            if dlg.exec_() != QtWidgets.QDialog.Accepted:
                return ""
            only = [k for k, c in cks.items() if c.isChecked()]
            if not only:
                self._set_export_status("未勾选任何格式，已取消")
                return "未勾选任何格式，已取消"
            out_dir = le_dir.text() or "."
        status, _ok = export_record_files(
            self._csv_path, out_dir, only, self.fs_eeg)
        self._set_export_status(status)
        return status
    def _rec_row(self, seq, eeg_uv, hbo, hbr, acc_xyz=None, gyro_xyz=None,
                 raw=None, battery=-1.0, ts_abs_ms=0, event_type=0, event_ts=0,
                 device_id=None, t_sample=None):
        """写一行 CSV：先组装成 Frame 再交给契约转行，表头和行同源，不会错位。"""
        if self._writer is None: return
        # timestamp_s = 采样时刻（相对本次记录起点）。绝不用 time.time()：
        # 批量取帧时一批帧的写盘时刻相同，导出 EDF 会把采样率算成几千 Hz。
        if self._t_sampling0 is None:
            self._t_sampling0 = self._t_sampling if t_sample is None else t_sample
        t = (time.time() - self._t0 if t_sample is None
             else max(0.0, t_sample - self._t_sampling0))
        n_inten = contract.N_FNIRS*len(contract.FNIRS_WLS)
        raw20 = [float(v) for v in (raw or [])][:n_inten]
        # 帧里没给的槽位写 NaN(CSV 空串)，不能补 0 —— 0 是合法码值，
        # 补进去就成了"这一路测到 0"，看着像真数据。
        raw20 += [float("nan")] * (n_inten-len(raw20))
        # 只写本帧真实有双波长字段的槽位；无效槽写 NaN，不能补 0。
        # 这里必须用**本帧**掩码而不是粘住的 _ch_ok：占位帧(bit0=0)整帧字段是 0，
        # 若按 _ch_ok 写就会把固件的 0 占位当成"这一路测到 0"写进 CSV。
        real_now = getattr(self, "_slot_real_now", None)
        for channel in range(contract.N_FNIRS):
            if real_now is not None:
                ok = bool(real_now[channel])
            else:
                ok = bool(self._ch_ok[self.n_eeg + channel])
            if not ok:
                raw20[2*channel:2*channel+2] = [float("nan")] * 2

        def _by_ch(vals):
            """定长 10 路; 质控判异常的通道写 None -> CSV 空串(不写 0 冒充结果)。"""
            if vals is None:
                return [None] * contract.N_FNIRS
            v = [float(x) for x in (vals or [])][:contract.N_FNIRS]
            v += [float("nan")]*(contract.N_FNIRS-len(v))
            # 占位帧这一路没有新采样：显示侧做了零阶保持，CSV 不能跟着写保持值，
            # 否则文件里会出现"这一帧测到的浓度"，而实际这一帧根本没测。
            if real_now is not None:
                v = [x if bool(real_now[k]) else None for k, x in enumerate(v)]
            m = getattr(self, "_last_mask", None)
            if m is None or len(m) < contract.N_FNIRS:
                return v
            return [x if ok else None for ok, x in zip(m, v)]

        # 文档 fnirs_760_850_HbO_HbR.docx §3.1：I = Raw - Dark，单位仍是 ADC。
        # 验收标准 S2① 的"换算光强"按这条口径落盘；lux_per_lsb 属于绝对
        # 光功率密度定标，系数未交付，不参与这一列，也不把 ADC 冒充 mW/cm²。
        # §3.1 同时要求修正后 <=0 的点无效：占位帧/非正/NaN/Inf 写 None。
        intensity = derive.dark_correct(np.asarray(raw20, dtype=float))
        intensity_ok = np.isfinite(intensity) & (intensity > 0)
        if real_now is not None:
            intensity_ok &= np.repeat(np.asarray(real_now, dtype=bool), 2)
        intensity_out = [round(float(v), 4) if ok else None
                         for v, ok in zip(intensity, intensity_ok)]

        def _od_by_slot():
            """ΔOD 也按"本帧是否有真实光学采样"逐槽过滤。

            真机约 90% 的帧是 bit0=0 的全零占位帧，`_last_od` 会一直保持上一份
            解算值（显示侧需要它做零阶保持）。但 CSV 不能跟着写保持值：那样
            19s 的记录里 od 列每行都有数、raw/intensity/hbo 只有 1/10 行有数，
            离线分析会把这串重复值当成 1000 Hz 实测 ΔOD 去做滤波/谱估计。
            口径必须与 intensity、hbo/hbr 一致：没有本帧采样就留空。
            """
            od = list(getattr(self, "_last_od", None) or [])
            if not od:
                return None
            if real_now is None:
                return od                      # 文本链路没有占位概念，照写
            rep = np.repeat(np.asarray(real_now, dtype=bool), 2)  # 每通道 760/850
            if len(rep) != len(od):
                return od
            ok = rep
            # §9.5：暗修正后光强非正的点，ΔOD 与 ΔHbO/ΔHbR 必须一起置空。
            # 原来只按"本帧有无新采样"过滤，od 会把滤波带出的历史值写进 CSV，
            # 而同一行的 hbo 已被 _last_mask 置空 —— 两列口径不一致，
            # 甲方拿系数复算时对不上（2026-12-11 用真机 CSV 复算出 57.8%）。
            m = getattr(self, "_last_mask", None)
            if m is not None and len(m) * 2 == len(od):
                ok = rep & np.repeat(np.asarray(m, dtype=bool), 2)
            return [x if yes else None for x, yes in zip(od, ok)]

        fr = contract.Frame(
            # 合同 F2 要求"支持上位机区分 ≥8 台设备同时在线" —— 必须写帧头里的真实编号,
            # 不能写死 1: 两台设备同时录制会混成一份无法分辨的记录。
            device_id=int(self._device_id if device_id is None else device_id),
            seq=int(seq), t_device_ms=int(round(t*1000)),
            t_host_s=t, t_abs_ms=int(ts_abs_ms or 0),
            eeg_uv=[float(v) for v in (eeg_uv or [])],
            fnirs_raw=contract.unnest_raw(raw20),
            fnirs_intensity=intensity_out,
            od=_od_by_slot(),   # 只在本帧真有光学采样的通道上写，占位帧留空
            hbo=_by_ch(hbo),
            hbr=_by_ch(hbr),
            acc_xyz=list(acc_xyz) if acc_xyz is not None else None,
            gyro_xyz=list(gyro_xyz) if gyro_xyz is not None else None,
            battery_pct=float(battery),
            event_type=int(event_type), event_ts=int(event_ts),
        )
        row = contract.frame_to_row(
            fr,
            optional=getattr(self, "_optional_cols_recording", True),
            extra=self.extra_cols,
            metrics=getattr(self, "_metrics", None),
            # 必须与建表头时的 trace 一致，否则行列表数≠表头列数，整份记录停写。
            trace=getattr(self, "_trace_cols_recording", False),
        )
        expect = len(getattr(self._writer, "header", None) or row)
        if len(row) != expect:
            # 宁可不写这一行, 也不写出一份列错位、看起来正常的 CSV
            self._csv_shape_bad = getattr(self, "_csv_shape_bad", 0)+1
            if self._csv_shape_bad == 1:
                self._rec_status_error = True
                try: self.lbl_store.setText(f"● 记录异常: 行{len(row)}列≠表头{expect}列, 已停写")
                except Exception: pass
            return
        self._writer.write_row(row); self._n_saved += 1
        if int(event_type or 0):
            # 设备回写了事件帧 —— 这是"标记真的走通了"的唯一证据，只记不造。
            self._n_events = getattr(self, "_n_events", 0) + 1
        if self._n_saved % 100 == 0:
            self._refresh_record_status()
    def _derive_fnirs(self, raw, light_valid=None, new_sample: bool = True):
        """契约路数码值 -> (ΔHbO/ΔHbR µM, ΔOD)；基线未建完返回 None。

        计算全部在上位机做：暗电流修正 -> 光强 -> log10 差分光密度 -> MBLL
        解 mM -> 唯一出口 ×1000 转 µM（文档 §3.1/§3.3/§3.6）。
        固件只送 760/850 双波长原始码，不送浓度（见文档 §1、§3.6）。

        用户 2026-12-04 指定：optical.input_mode=dod_direct 时，把下位机
        两路波长字段用 ΔOD≈(I0-I)/|I0| 线性近似（不取 log10、不要求正值）。
        这是非文档口径，界面状态栏/图例显式标注"原始码当 ΔOD 直算"，
        只做趋势显示，不声称光强合规或定量准确。

        仍保留数值下限：NaN/Inf 的通道按 §1.5 排除，MBLL 输出 NaN
        （不画、CSV 留空），不补 0 冒充浓度。"未标定"/"--" 表示没有质控
        结论，不能当成异常通道排除；只有明确的"正常"以外的判定才做排除。

        2026-12-05 按用户决定接入文档 §3.4/§3.5：ΔOD 先过因果三点中值和因果
        滑动平均，再进 MBLL；返回的 OD 是**滤波后**的 ΔOD（与甲方 C 参考实现
        输出口径一致）。导数只用于运动提示，不改浓度。占位帧(new_sample=False)
        不推进滤波器，避免 1000Hz 的 EEG 帧把 ~100Hz 的光学样本重复喂进去。
        """
        self._last_mask = None
        if raw is None:
            return None
        try:
            r = np.asarray(raw, dtype=float).reshape(-1)
            if r.size != N_FNIRS * len(contract.FNIRS_WLS):
                return None
            from derive import (dark_correct, raw_to_lux, od_delta,
                                od_delta_direct, mbll_batch, default_params)
            # 文档 §3.1：暗电流修正必须在基线之前；基线不是拿未修正的 raw 建的。
            corrected = dark_correct(r)
            mode = default_params().input_mode
            if self._base_rows is None:
                # 基线只收 flags bit0 的新光学帧；非新帧携带的是同一份最近值，
                # 收进去会把 1000 SPS 的 EEG 帧当成 fNIRS 样本，基线窗缩水 10 倍。
                if not new_sample:
                    return None
                if mode == "dod_direct":
                    self._base_buf.append(corrected)
                else:
                    # 文档 §3.1/§3.2 + 甲方 C:314-331：只有暗修正后 >0 的样本
                    # 才能进基线。非正列记 NaN，建基线时按有效点求均值；
                    # 一路长期非正 → 该列 I0=NaN，这一通道不解算，而不是
                    # 把负值平均进 I0 让 log10 口径整路报废。
                    self._base_buf.append(np.where(corrected > 0, corrected, np.nan))
                if len(self._base_buf) < self.n_baseline:
                    return None
                stack = np.vstack(self._base_buf)
                if mode == "dod_direct":
                    self._base_rows = stack.mean(axis=0)
                else:
                    import warnings
                    with warnings.catch_warnings():
                        # 全 NaN 列 = 基线窗口里这一路从来没有有效光强。
                        warnings.simplefilter("ignore", RuntimeWarning)
                        self._base_rows = np.nanmean(stack, axis=0)
                    self.n_baseline_invalid_cols = int(
                        np.count_nonzero(~np.isfinite(self._base_rows)))
                self._base_buf = []
                # 基线刚建完：滤波器历史里没有可用的前值，一并作废。
                self._od_filter.reset()
            if mode == "dod_direct":
                # 用户 2026-12-04 指定：ΔOD≈(I0-I)/|I0| 线性近似。
                # 不做 log10、不要求正值；界面/状态栏必须标注非文档口径。
                od = od_delta_direct(corrected, self._base_rows)
            else:
                lux = raw_to_lux(r)                  # 暗修正码值 -> 光强
                od = od_delta(lux, self._base_rows)  # §3.3 ΔOD = log10(I0/I)
            # 文档 §3.4/§3.5：因果中值 + 因果滑动平均 + 后向差分运动提示。
            # t_s 用本帧采样时刻(设备时钟优先，见 push_frame 的 t_sample)。
            fres = self._od_filter.push(od, getattr(self, "_t_sampling", None),
                                        advance=bool(new_sample))
            od = fres.od
            if fres.advanced:
                mot = np.asarray(fres.motion, dtype=bool).reshape(-1, 2).any(axis=1)
                self._last_motion = [bool(v) for v in mot]
                self.n_motion += int(np.count_nonzero(mot))
            valid = None
            q = getattr(self, "fnirs_quality", None)
            if q is not None and len(q) == contract.N_FNIRS:
                from quality import mask_from_flags
                # "未标定"/"--"/"无数据" 是没有判定, 不是判定为坏道。固件帧此前被
                # fnirs_quality=["未标定"]*10 全量 mask 掉, 导致永远不进 MBLL。
                no_info = np.array([str(f) in ("--", "未标定", "", "无数据")
                                    for f in q], dtype=bool)
                valid = mask_from_flags(q) | no_info
            # 数值合法性(暗修正后必须 >0) 与 质控 取交集。
            if light_valid is not None:
                lv = np.asarray(light_valid, dtype=bool)
                valid = lv if valid is None else (valid & lv)
            # od 末维按「帧内波位」成对：第 1 个字段当 760nm、第 2 个当 850nm。
            # 这是全仓唯一把 760/850 绑到波位的地方。下位机文档写明 TX2=wave1、
            # TX1=wave2，但 760/850 与 wave1/wave2 的物理对应**尚未实物确认**；
            # 一旦确认相反，这两支互换会让 ΔHbO/ΔHbR 整体对调且不报任何错，
            # 所以改这一行之前必须先拿到确认，不能靠猜。
            res = mbll_batch(od[0::2], od[1::2], valid=valid)
            self.n_mbll_singular += int(res.n_singular)
            self.n_mbll_masked += int(res.n_masked)
            if valid is not None:
                self._last_mask = [bool(v) for v in valid]
            # MBLL 内部按 mM 解算；文档 §3.6/§1 要求界面与导出统一显示 µM，
            # 在唯一出口 ×1000。保留 NaN：解不出的通道不画、CSV 留空。
            return ((res.hbo_mM * 1000.0).tolist(),
                    (res.hbr_mM * 1000.0).tolist(), od.tolist())
        except Exception:
            # 失败必须可见：静默返回 None 会让界面看起来正常、数据却是错的。
            self.n_derive_error = getattr(self, "n_derive_error", 0) + 1
            return None

    def fnirs_state(self) -> str:
        """状态栏用的 fNIRS 计算状态, 用于区分"没数据""非光强"和"没算完"。"""
        total = 7 if self.fnirs_version == 3 else contract.N_FNIRS
        if self.wave_view:
            valid = sum(self._ch_ok[self.n_eeg:self.n_eeg + total])
            ch = self.cmb_fnirs.currentText()
            kind = "三板七槽试验 " if self.fnirs_version == 3 else ""
            return (f"{kind}原始码 {ch}: 字段 {valid}/{total} "
                    "（两路波长原值，ADC码，非 Hb 浓度）")
        if self.fnirs_version:
            valid = sum(self._ch_ok[self.n_eeg:self.n_eeg + total])
            kind = ("单板暗场" if self.fnirs_version == 1 else
                    "三板七槽试验" if self.fnirs_version == 3 else "十槽光学")
            lv = getattr(self, "_light_valid", None)
            mode = _derive_default_params().input_mode
            tag = "原始码当ΔOD直算" if mode == "dod_direct" else "双波长光强直算"
            # 占位帧(bit0=0)整帧没有新采样，_light_valid 全 False 是正常的，
            # 不能据此报"无有效值"——那会让状态栏按帧在两段文字间来回跳。
            # 只有真带了字段却解不出，才算"无有效值"。
            ph = getattr(self, "_slot_placeholder", None)
            all_placeholder = bool(ph is not None and ph.all())
            if (lv is not None and not any(lv) and not all_placeholder
                    and self.n_rawpair_invalid > 0):
                # 文档 §7：非正/NaN/Inf 要报具体原因，不能只说"无有效值"。
                reason = ("信号非正" if getattr(self, "n_signal_nonpositive", 0) > 0
                          else "无有效值")
                return (f"0{self.fnirs_version} {kind} 原始码 {valid}/{total}"
                        f"（{tag}：{reason}，未解算×{self.n_rawpair_invalid}）")
            if self.n_all_zero_raw > 0:
                return (f"0{self.fnirs_version} {kind} 原始码 {valid}/"
                        f"{total}"
                        f"（{tag}：全零字段×{self.n_all_zero_raw}，无有效光强变化）")
            if self._base_rows is None:
                return (f"0{self.fnirs_version} {kind} {tag} 基线 "
                        f"{len(self._base_buf)}/{self.n_baseline}")
        if self._base_rows is None:
            return f"基线 {len(self._base_buf)}/{self.n_baseline}"
        bits = []
        if self.fnirs_version:
            bits.append("原始码当ΔOD直算"
                        if _derive_default_params().input_mode == "dod_direct"
                        else "双波长光强直算")
        if self.n_mbll_singular > 0:
            bits.append(f"奇异{self.n_mbll_singular}")
        if self.n_mbll_masked > 0:
            bits.append(f"质控排除{self.n_mbll_masked}")
        if getattr(self, "n_motion", 0) > 0:
            bits.append(f"运动疑似{self.n_motion}")
        if getattr(self, "n_signal_nonpositive", 0) > 0:
            bits.append(f"信号非正×{self.n_signal_nonpositive}")
        if getattr(self, "n_derive_error", 0) > 0:
            bits.append(f"解算异常{self.n_derive_error}")
        state = f"正常({'、'.join(bits)})" if bits else "正常"
        return f"{self.fnirs_version:02d} 三板七槽试验 {state}" if self.fnirs_version == 3 else state

    def push_frame(self, seq, eeg_uv, hbo, hbr, raw=None, battery=-1.0, acc_xyz=None, gyro_xyz=None,
                   ts_abs_ms=0, event_type=0, event_ts=0, device_id=1, eeg_n=None, t_dev_ms=None,
                   fnirs_version=0, fnirs_new=False, v04=False, group_id=0, opt_dt_us=0,
                   slot_mask=None):
        self._t_rx = time.time()
        # v04 分组帧版本恒为 04；它和定长帧的 01/02/03 是两套切帧格式。
        firmware_fnirs = fnirs_version in (1, 2, 3, 4)
        v04_mode = bool(v04) or int(fnirs_version) == 4
        if v04_mode:
            self._v04_group_id = int(group_id or 0)
            self._v04_opt_dt_us = int(opt_dt_us or 0)
            if not hasattr(self, "_v04_slot_last_t"):
                self._v04_slot_last_t = [0.0] * N_FNIRS
            for s in (slot_mask or ()):
                if 0 <= int(s) < N_FNIRS:
                    self._v04_slot_last_t[int(s)] = self._t_rx
        if firmware_fnirs and self.fnirs_version != fnirs_version:
            self.fnirs_version = fnirs_version
            # 默认 S1：ΔHbO2/ΔHbR，浓度由上位机 MBLL 解出，单位 µM。
            # 下拉框文字由图谱按钮决定：波长视图下恢复最初的
            # "原始码·波长1/原始码·波长2"两项，浓度视图下才是 Hb 两项。
            self.fnirs_unit = "ADC码" if self.wave_view else "µM"
            self._fw_fnirs_latest[:] = np.nan
            self.buf_hbo[:] = np.nan
            self.buf_hbr[:] = np.nan
            self._ch_ok[self.n_eeg:] = [False] * N_FNIRS
            self._slot_real_now = None
            self._slot_placeholder = None
            self._hold_hbo = [float("nan")] * N_FNIRS
            self._hold_hbr = [float("nan")] * N_FNIRS
            self._base_buf = []
            self._base_rows = None
            self._od_filter.reset(); self.n_motion = 0; self._last_motion = None
            self._last_od = None
            self._last_hbt = None
            self._last_sto2 = None
            self._last_mask = None
            self.n_all_zero_raw = 0
            self._set_fnirs_combo_items()
            self._apply_axis_labels()
        if fnirs_new:
            # 物理 fNIRS 更新率只按 bit0 的新光学帧统计，不拿 EEG 帧率冒充。
            now = time.time()
            if self._fnirs_new_t0 is None:
                self._fnirs_new_t0 = now
            self._fnirs_new_count += 1
            span = now - self._fnirs_new_t0
            if span >= 1.0:
                self.fnirs_rate = self._fnirs_new_count / span
                self._fnirs_new_count = 0
                self._fnirs_new_t0 = now
        # 固件原始码按槽位存好(给状态栏/CSV 追溯用), 但不再直接写入 hbo/hbr。
        # 浓度一律走下面的 _derive_fnirs —— 计算在上位机, 固件不送浓度。
        # 有效槽位按本帧真实字段判定：760/850 两项都有限且非 0 才算一路有采样。
        # 版本 03 只允许槽 1..7；版本 01/02 仍按实际字段判定有效槽。
        self._light_valid = None
        self._slot_real_now = None
        self._slot_placeholder = None
        if firmware_fnirs and raw is None and not fnirs_new:
            # 无新光学样本的 EEG 帧保留上一份波形；CSV 本帧不写光学采样。
            self._slot_real_now = np.zeros(N_FNIRS, dtype=bool)
            self._slot_placeholder = np.ones(N_FNIRS, dtype=bool)
        # 2026-12-08 折中：intensity 口径也不再丢非新帧的 raw。现场板子 ~90%
        # 帧 bit0=0，旧逻辑把 raw 置 None 导致界面无曲线；基线和因果滤波的推进
        # 仍由下面 new_sample=(fnirs_new) 门控，重复值不会污染状态。
        # bit0=0 且 20 个字段全 0 的占位帧占真机约 90%：这类帧的结论是恒定的
        # （整帧占位、没有真实槽、没有有效光强），不必每帧都走
        # asarray→isfinite→比较→dark_correct 一串 numpy。先用 C 级 any() 判定
        # 走快路，实测每拍省 2~4 ms，且不改变任何状态语义。
        zero_placeholder = (firmware_fnirs and raw is not None and not fnirs_new
                            and not any(raw))
        if zero_placeholder:
            self._slot_real_now = np.zeros(N_FNIRS, dtype=bool)
            self._slot_placeholder = np.ones(N_FNIRS, dtype=bool)
            self._light_valid = np.zeros(N_FNIRS, dtype=bool)
        elif firmware_fnirs and raw is not None:
            values = np.asarray(raw, dtype=float).reshape(contract.N_FNIRS, len(contract.FNIRS_WLS))
            if v04_mode:
                # 交接 §3/§4：哪些槽更新只看 group_id 掩码，绝不用 "值 != 0"
                # 判断。真实 ADC 码 0 是合法样本；缺席槽由 contract 写成 NaN，
                # 屏幕可保留上次点，但缓冲/CSV 不得把保持值写成新测量。
                real_pair = np.zeros(N_FNIRS, dtype=bool)
                for s in (slot_mask or ()):
                    if 0 <= int(s) < N_FNIRS:
                        real_pair[int(s)] = np.all(np.isfinite(values[int(s)]))
                placeholder = ~real_pair
            else:
                real_pair = np.all(np.isfinite(values) & (values != 0.0), axis=1)
                placeholder = np.all(values == 0.0, axis=1)
            if fnirs_version == 3:
                real_pair[7:] = False
                placeholder[7:] = True
            # E3 2026-12-05 真机抓帧（COM3@3M，8098 帧/8s）：
            #   flags=3(bit0 新光学帧) 807 帧 -> 槽6 有非零字段 802 帧
            #   flags=2(bit0=0)      7291 帧 -> 20 个字段全是 0 占位
            # 也就是说固件只在 bit0 帧填真实读数，其余 ~90% 的帧整帧是 0 占位。
            # 旧实现每帧都用 real_pair 覆盖 _ch_ok，占位帧一来就把槽6 判成"无数据"，
            # 40ms 重绘时曲线和"无数据"提示来回跳 —— 现场表现就是 fNIRS6 一闪一闪。
            # 修法：_ch_ok 只能由"真实字段"置真，占位帧不得把它清掉。
            # 占位 = 有限且全 0（固件没送新采样）；NaN/Inf 不算占位，那是坏数据，要计数。
            # v04 的占位判据是组掩码（见上），不看字段是否为 0。
            self._slot_real_now = real_pair
            self._slot_placeholder = placeholder
            if real_pair.any():
                self._fw_fnirs_latest[real_pair] = values[real_pair]
                prev_ok = np.asarray(self._ch_ok[self.n_eeg:], dtype=bool)
                self._ch_ok[self.n_eeg:] = (prev_ok | real_pair).tolist()
            raw_pair = values
            # 文档 §3.1：先减暗电流，判据与 _derive_fnirs 共用同一口径。
            corrected_pair = derive.dark_correct(raw_pair)
            # 只让本帧真实有双波长字段的槽位参与基线/MBLL；全零占位槽不进。
            ch_mask = real_pair
            if derive.default_params().input_mode == "dod_direct":
                # 用户指定口径：负值也是合法 ΔOD 差值，只拒绝 NaN/Inf。
                active_pair = corrected_pair[ch_mask]
                if active_pair.size and not np.any(active_pair):
                    self.n_all_zero_raw += 1
                self._light_valid = np.isfinite(corrected_pair).all(axis=1) & ch_mask
            else:
                # 文档 §3.1：暗修正后两路都必须 >0，<=0 当前点无效不能取对数；
                # §7 状态码"信号非正、NaN、Inf 或溢出"。非正帧不画、CSV 留空，
                # 计数只用于状态栏说明原因，绝不钳制成合法值。
                self._light_valid = np.all(corrected_pair > 0, axis=1) & ch_mask
                n_nonpos = int(np.count_nonzero(
                    (~np.all(corrected_pair > 0, axis=1)) & ch_mask))
                if n_nonpos:
                    self.n_signal_nonpositive = (
                        getattr(self, "n_signal_nonpositive", 0) + n_nonpos)
            # 失败必须可见，但"没送新采样"不是失败：整帧全零占位（bit0=0）不计数，
            # 否则 ~90% 的帧都会给 n_rawpair_invalid +1，状态栏在"无有效值"和
            # "正常"之间按帧来回跳 —— 这本身就是闪烁的一部分。
            # 只有真带了字段却解不出（NaN/Inf/非正光强）才算一次失败。
            if not placeholder.all() and not self._light_valid.any():
                self.n_rawpair_invalid += 1
            active = values[ch_mask]
            finite = active[np.isfinite(active)]
            # 量程纯属显示：1000 SPS 下每帧都 fit+setYRange 会每次重排 overlay，
            # 实测每拍吃掉约 14 ms（30s 窗占整拍四分之一）。改为 ~5Hz 节流，
            # 且范围没变就不碰 ViewBox —— setYRange 自身会触发一次重绘。
            now_v = time.monotonic()
            if now_v - getattr(self, "_overlay_fit_t", 0.0) >= 0.2:
                fitted = self._fit_overlay_range(finite, 20.0) if finite.size else None
                if fitted is not None and tuple(fitted) != tuple(self._overlay_fnirs_range):
                    self._overlay_fnirs_range = fitted
                    self._overlay_fnirs_vb.setYRange(*fitted, padding=0)
                self._overlay_fit_t = now_v
        # 采样时刻：设备单调毫秒 > 设备绝对毫秒 > 本地等间隔合成。
        # 设备复位会让单调毫秒跳变，回退到合成时间，绝不在 CSV 里留下倒退的时间轴。
        self._t_synth += 1.0 / max(1.0, float(self.fs_eeg))
        # t_dev_ms=0 是合法的设备上电第 0 ms，不能用真值判断当作"没提供"
        device_time = (t_dev_ms is not None) or bool(ts_abs_ms and ts_abs_ms > 0)
        t_sample = (float(t_dev_ms) / 1000.0 if t_dev_ms is not None else
                    (float(ts_abs_ms) / 1000.0 if ts_abs_ms and ts_abs_ms > 0
                     else self._t_synth))
        if t_sample + 1.0 < getattr(self, "_t_sampling_prev", -1e18):
            t_sample = self._t_synth
            device_time = False
        # 横轴时刻来自设备还是本地按帧数推算，状态栏要标出来 ——
        # 文本链路没有设备时间戳，那一列是推算的，不能当成实测时间。
        self._t_axis_synth = not device_time
        self._t_sampling_prev = t_sample
        self._t_sampling = t_sample
        # eeg_n 是"本帧实际带了几路 EEG"。文本链路每行只有 1 个数时传 1,
        # 其余 3 路是补 0 的占位, 不能当数据画出来。
        n_ok = self.n_eeg if eeg_n is None else max(0, min(int(eeg_n), self.n_eeg))
        for i in range(n_ok):
            self._ch_ok[i] = True
        if raw is not None and not firmware_fnirs:
            for i in range(N_FNIRS):
                self._ch_ok[self.n_eeg + i] = True
        if device_id is not None:
            self._device_id = int(device_id)
        lost_delta = 0
        if self._seq_last >= 0:
            # seq 是 uint32，按 32 位回绕差值判丢包，不直接比较大小
            delta = (int(seq) - int(self._seq_last)) & 0xFFFFFFFF
            if delta == 0:
                self._dups += 1                                   # 重复帧，不计丢包
            elif delta < 0x80000000:
                lost_delta = delta - 1
                self._lost += lost_delta                          # 正常前进（含 32 位回绕）
            else:
                self._seq_resets += 1                             # 回落=复位/大乱序
                # 序号段断了，窗口里的旧缺口不再代表当前链路，整体作废
                self._loss_window.clear()
                self._loss_window_lost = 0
                self._queue_dropped_window = 0
        self._seq_last = seq; self._recv += 1
        # 队列溢出攒下的丢帧数在这一帧并入窗口，之后随窗口滚出去 ——
        # 丢包率是"最近 500 帧"的瞬时口径，累计值留在 cumulative_loss_text()。
        q_pending = int(getattr(self, "_queue_dropped_pending", 0))
        if q_pending:
            self._queue_dropped_pending = 0
            self._queue_dropped_window = (
                int(getattr(self, "_queue_dropped_window", 0)) + q_pending)
        if len(self._loss_window) == self._loss_window.maxlen:
            self._loss_window_lost -= self._loss_window[0][1]
            self._queue_dropped_window -= int(self._loss_window[0][2])
        self._loss_window.append((int(seq), lost_delta, q_pending))
        self._loss_window_lost += lost_delta
        # 样本计数只增不减(缓冲区是滚动的)，横轴的绝对秒数由它推出。
        # 丢帧时必须把缺口补进缓冲：横轴是 ids/fs，丢 N 帧却只推进 1 个点，
        # 波形会在丢包处被横向压缩 —— 现场看到的就是"时间轴一卡一卡"。
        # 缺口写 NaN（不画线），不补 0 冒充实测值。
        self._n_eeg += 1
        self._n_fn += 1
        if battery >= 0: self.battery_pct = float(battery)
        # 全程历史：环形缓冲写满前，把当前这块按时间顺序压进归档（O(1) 追加，
        # 不 np.roll 整段历史）。n>B 且刚跨过一块边界时归档，cursor=0：
        # EEG 是 roll 语义（列0最旧），hbo/hbr 此刻下一写入列也是 0。
        B_eeg = self.buf_eeg.shape[1]
        # 原地左移，不用 np.roll：roll 每帧新分配一份 4×15000 的数组，
        # 高采样率下这是每秒数百 MB 垃圾，GC 一来界面就抖。
        gap = min(int(lost_delta), self._GAP_FILL_MAX)
        if gap > 0:
            # 一次左移 gap+1 列：前面 gap 列写 NaN 缺口，最后一列写本帧实测值。
            # 用切片搬移而不是循环，避免丢包突发时逐帧重复搬整块缓冲。
            self.buf_eeg[:, :-(gap + 1)] = self.buf_eeg[:, gap:-1]
            self.buf_eeg[:, -(gap + 1):-1] = np.nan
            self._n_eeg += gap
            self._gap_filled += gap
            if gap < int(lost_delta):
                self._gap_truncated += int(lost_delta) - gap
            # 缺口可能跨越环形块边界：补齐后再按当前列号补一次归档检查。
            if self._n_eeg > B_eeg and self._n_eeg % B_eeg == 0:
                self._hist_eeg.push_full(self.buf_eeg, 0)
        else:
            if self._n_eeg > B_eeg and (self._n_eeg - 1) % B_eeg == 0:
                self._hist_eeg.push_full(self.buf_eeg, 0)
            self.buf_eeg[:, :-1] = self.buf_eeg[:, 1:]
        self.buf_eeg[:, -1] = eeg_uv
        if self.wave_view and firmware_fnirs:
            # dc9909c 旧路径（现场测试视图）：两列原始字段直接进 hbo/hbr 缓冲，
            # 下拉框显示"原始码·波长1/波长2"，单位 ADC码。不写 CSV 浓度列。
            # _fw_fnirs_latest 只在真实字段帧更新，占位帧自然保持上一份真实读数。
            latest = self._fw_fnirs_latest
            hbo = latest[:, 0].tolist()
            hbr = latest[:, 1].tolist()
            self._last_od = None
        else:
            # 计算在上位机(文档 §1/§3.6)：固件帧与文本帧都走同一条 MBLL 链。
            # 算不出来(基线未建完/坏道/非光强)时 hbo/hbr 保留 NaN，不画、CSV 留空。
            # 2026-12-10 提速：占位帧(bit0=0)的 raw 是重复的全零字段，解出来立刻被
            # 下面的零阶保持覆盖，但 _derive_fnirs 要跑暗修正+滤波+MBLL 一遍。
            # 1000 SPS 里这是 90% 的帧，白烧约 8% 单核 —— 直接用上一份真实解算值。
            # CSV 不受影响：_rec_row 按本帧 _slot_real_now 掩码，占位帧本来就写 NaN。
            if (firmware_fnirs and not fnirs_new and raw is not None
                    and self._hold_hbo[0] == self._hold_hbo[0]):   # NaN 也算"没有上一份"
                hbo, hbr = self._hold_hbo, self._hold_hbr
            else:
                _d = self._derive_fnirs(raw, light_valid=getattr(self, "_light_valid", None),
                                        new_sample=(fnirs_new or not firmware_fnirs))
                if _d is not None:
                    hbo, hbr, self._last_od = _d
        # 占位槽零阶保持：E3 2026-12-05 实测 ~90% 的帧是 bit0=0 的全零占位，
        # 物理 fNIRS 只有约 100 Hz。若占位帧照写 NaN，1000 Hz 的缓冲里就有 90% 的
        # 断点，重绘时曲线被切成一截一截 —— 现场看到的"一闪一闪"。
        # 保持的是上一份**真实**解算值，不凭空造数；CSV 仍按本帧掩码留空。
        if firmware_fnirs and self._slot_placeholder is not None:
            ph = self._slot_placeholder
            hbo = [self._hold_hbo[k] if ph[k] else hbo[k] for k in range(N_FNIRS)]
            hbr = [self._hold_hbr[k] if ph[k] else hbr[k] for k in range(N_FNIRS)]
        # 零阶保持只接受有限值：本帧解算出 NaN(非正光强/坏道)的通道不更新 hold，
        # 保留上一份有效浓度。否则 intensity(log10) 口径下约 16% 的非正采样点会
        # 把 hold 拉成 NaN，之后占位帧跟着 hold 出 NaN，曲线成片断点(2026-12-11
        # 现场 fNIRS7/8/9/10 断点根因)。CSV 由 _rec_row 按掩码留空，不受这里影响。
        self._hold_hbo = [float(v) if np.isfinite(v) else self._hold_hbo[k]
                          for k, v in enumerate(hbo)]
        self._hold_hbr = [float(v) if np.isfinite(v) else self._hold_hbr[k]
                          for k, v in enumerate(hbr)]
        # 两份浓度缓存都按绝对样本序号环形写入，切换指标时历史立刻可用。
        # 丢帧缺口必须和 EEG 同步补 NaN：两条缓冲共用同一条时间轴，
        # 只补 EEG 会让浓度曲线相对 EEG 平移。
        B_fn = self.buf_hbo.shape[1]
        if self._n_fn > B_fn and (self._n_fn - 1) % B_fn == 0:
            # 写指针即将回到 0：当前缓冲最旧列是 1（第 0 列已被上一轮覆盖前先归档）。
            # 归档用 cursor=fn_col 保证时间顺序正确。
            fn_col = (self._n_fn - 1) % B_fn
            self._hist_hbo.push_full(self.buf_hbo, fn_col)
            self._hist_hbr.push_full(self.buf_hbr, fn_col)
        fn_col = (self._n_fn - 1) % B_fn
        for _ in range(gap):
            # 缺口写 NaN，_n_fn 与 EEG 同步前进，列号按"已写样本数-1"算。
            self.buf_hbo[:, fn_col] = np.nan
            self.buf_hbr[:, fn_col] = np.nan
            self._n_fn += 1
            fn_col = (self._n_fn - 1) % B_fn
        # 绘图缓冲对 NaN 做零阶保持(用刚更新的 hold)：无效点不画断口，保持到
        # 下一份有效解算。丢帧缺口仍写 NaN(真断)。CSV 走 csv_hbo，不读这里。
        hbo_draw = [float(h) if np.isfinite(h) else self._hold_hbo[k]
                    for k, h in enumerate(hbo)]
        hbr_draw = [float(h) if np.isfinite(h) else self._hold_hbr[k]
                    for k, h in enumerate(hbr)]
        self.buf_hbo[:, fn_col] = hbo_draw
        self.buf_hbr[:, fn_col] = hbr_draw
        if raw is not None and (not firmware_fnirs or fnirs_new):
            # 只保留质控需要的最近 50 帧，避免每帧搬移 20×3000 的整块数组。
            #
            # 2026-12-11 修复（真机 bin 复现）：固件帧里约 90% 是 flags bit0=0
            # 的全零占位帧，raw 全 0 但重复携带"最近一次真实值"。原先每帧都
            # append，50 帧窗口被零填满 → 中位数 0 → 十路全判"暗噪声/差"、
            # 相对波动全是横线，而曲线本身在动（零阶保持），现场自相矛盾。
            # 只收新光学帧(raw 真实值)，占位帧不进质量窗口。文本链路没有
            # 新帧标志，仍按每帧收（firmware_fnirs=False）。
            self.raw_tail.append(list(raw))
        if acc_xyz is not None or gyro_xyz is not None:
            if not hasattr(self, "buf_imu"):
                self.buf_imu = np.full((6, int(100.0*30)), np.nan)
            self.buf_imu = np.roll(self.buf_imu, -1, axis=1)
            # 缺哪一路就写 NaN。旧实现补 (0,0,1g)/(0,0,0)，姿态算法会把它
            # 当成"静止"，等于凭空造出一个运动学结论。
            ax = list(acc_xyz) if acc_xyz is not None else [np.nan] * 3
            gx = list(gyro_xyz) if gyro_xyz is not None else [np.nan] * 3
            self.buf_imu[:, -1] = ax + gx
            # 没有加速度就没有姿态可算，不推面板（面板会一直显示"等待姿态数据"）
            if hasattr(self, "motion_panel") and acc_xyz is not None:
                try:
                    self.motion_panel.push(np.array(ax, dtype=float),
                                           None if gyro_xyz is None else np.array(gx, dtype=float))
                except Exception: pass
        # 浓度由上位机解算(固件帧也一样)，算出的 ΔHbO/ΔHbR 正常写入 CSV；
        # 解不出的通道是 NaN，_rec_row 会留空，不冒充 0。
        # 原始码视图下 buf_hbo/buf_hbr 装的是波长1/波长2 的 ADC 码，不是浓度；
        # 这两个缓冲照常驱动波形显示，但绝不能进 CSV 的 hbo_/hbr_ 列 ——
        # 否则文件里"浓度"列全是原始码，看着像真解算结果(文档 §1/§3.6)。
        csv_hbo = None if (self.wave_view and firmware_fnirs) else hbo
        csv_hbr = None if (self.wave_view and firmware_fnirs) else hbr
        self._rec_row(seq, eeg_uv, csv_hbo, csv_hbr, acc_xyz, gyro_xyz,
                      raw=raw, battery=battery,
                      ts_abs_ms=ts_abs_ms, event_type=event_type, event_ts=event_ts,
                      t_sample=t_sample)
        # S9: 按挂钟约 1 Hz 刷新，不再用"每25帧≈1Hz"——1000 SPS 下那是 40 Hz。
        metrics_due = (time.monotonic() - self._metrics_last_t) >= 1.0
        if metrics_due:
            self._metrics_last_t = time.monotonic()
        try:
            if not hasattr(self, "_sm"):
                from band_power import StateMetrics
                self._sm = StateMetrics(fs_eeg=self.fs_eeg, fs_fnirs=self.fnirs_rate)
                self._metrics = {"brain_active": None, "brain_relax": None,
                                 "focus": None, "hr_bpm": None}
                self.buf_met = np.full((4, 600), np.nan)   # NaN=未算出, 不是 0
            # 实测/配置速率可能变化，状态对象跟着更新，不能锁死在构造时的 500。
            self._sm.fs_eeg = self.fs_eeg
            self._sm.fs_fnirs = self.fnirs_rate
            import numpy as _np
            # 没有真实原始光强就没有 PPG；非 bit0 新帧携带的是同一份最近值，
            # 重复入队会把物理 ~100 Hz 的光学更新当成 1000 Hz 来算心率。
            has_new_optics = fnirs_new or not firmware_fnirs
            ppg = (float(_np.mean(raw))
                   if raw is not None and has_new_optics else float("nan"))
            if not getattr(self, "unit_unknown", False):
                self._sm.push(float(list(eeg_uv)[0]), float(_np.mean(hbo)),
                              float(_np.mean(hbr)), ppg)
        except Exception:
            pass
        if metrics_due:
            try:
                self._metrics.update(self._sm.compute())
                self.buf_met = _np.roll(self.buf_met, -1, axis=1)
                keys = ("brain_active", "brain_relax", "focus", "hr_bpm")
                self.buf_met[:, -1] = [_np.nan if self._metrics[k] is None
                                       else float(self._metrics[k]) for k in keys]
                if hasattr(self, "metrics_panel"):
                    try:
                        m = self._metrics
                        hr = m["hr_bpm"]
                        self.metrics_panel.push(m["brain_active"], m["brain_relax"],
                                                m["focus"],
                                                None if hr is None else hr / 220 * 100,
                                                hr)
                    except Exception:
                        pass
            except Exception:
                pass
        if metrics_due:
            from quality import (eeg_contact, fnirs_flags, fnirs_levels,
                                 fnirs_flags_raw, fnirs_raw_levels,
                                 fnirs_grade_raw, fnirs_grade_from_flags)
            try:
                # 只拿真实采到的样本算接触质量：缓冲区开头的 0 是没数据时的填充，
                # 把它们算进 RMS 会把"还没采到"误判成"接触差"（假阴性）。
                n_real = int(min(max(0, self._recv), 500))
                if n_real <= 0:
                    self.eeg_quality = ["--"] * self.n_eeg
                else:
                    # 饱和判据要满量程 µV 阈值：只有做过增益折算的链路才有，
                    # 文本链路(原始值/单位未定)传 None，不判饱和。
                    uv_lsb = (None if getattr(self, "unit_unknown", False)
                              else _current_uv_per_lsb())
                    q = eeg_contact(self.buf_eeg[:, -n_real:], uv_per_lsb=uv_lsb)
                    # 本帧没带这一路 EEG（文本链路只传 1 路）就写 "--"，
                    # 不能拿补 0 的通道去判质量。
                    self.eeg_quality = [q[i] if self._ch_ok[i] else "--"
                                        for i in range(self.n_eeg)]
                if not self.raw_tail:
                    self.fnirs_quality = ["--"] * N_FNIRS      # 没有原始光强就不判
                    self._fnirs_quality_detail = ["--"] * N_FNIRS
                    self._fnirs_levels = []
                    self._fnirs_raw_levels = []
                else:
                    # 分两套状态，避免"看得见"反过来改变解算行为：
                    #   fnirs_quality        参与 MBLL mask，口径保持原样
                    #                        (固件=未标定→放行，文本=按判定)
                    #   _fnirs_quality_detail 只用于界面逐通道显示
                    # 质控按十个通道计算，两个波长先取均值。
                    # 只用真实采到的样本，**不补 0**：补零会把中位数拉到 0，
                    # 十路全判"暗噪声"—— 刷新周期第一次触发时 raw_tail 可能只有
                    # 1 个样本，补齐后 49/50 列都是 0，现场看到的就是全线告警。
                    vals = np.asarray(self.raw_tail, dtype=float).T
                    n_wl = len(contract.FNIRS_WLS)
                    r = None
                    if vals.ndim == 2 and vals.shape[0] == contract.N_FNIRS * n_wl \
                            and vals.shape[1] > 0:
                        r = vals.reshape(contract.N_FNIRS, n_wl, -1).mean(axis=1)
                    if r is None:
                        self.fnirs_quality = ["--"] * N_FNIRS
                        self._fnirs_quality_detail = ["--"] * N_FNIRS
                        self._fnirs_levels = []
                        self._fnirs_raw_levels = []
                    else:
                        if firmware_fnirs:
                            # mask 依赖"未标定=放行"，这条不能动，否则会把现场
                            # 本来能解算的通道一起判掉(表现就是 ΔHbO/ΔHbR 全空)。
                            self.fnirs_quality = ["未标定"] * N_FNIRS
                        else:
                            self.fnirs_quality = fnirs_flags(r)
                        # 每通道评级(仅显示)：现场只要"好/中/差"，细状态放 tooltip。
                        # 已定标走文档 §5 的 lux 口径再折算；未定标按 ADC 码直接评。
                        if getattr(self, "optical_calibrated", False):
                            self._fnirs_quality_detail = fnirs_grade_from_flags(fnirs_flags(r))
                        else:
                            self._fnirs_quality_detail = fnirs_grade_raw(r)
                        self._fnirs_levels = fnirs_levels(r)
                        self._fnirs_raw_levels = fnirs_raw_levels(r)
                self._quality_error = ""
            except Exception as e:
                self._quality_err_n = getattr(self, "_quality_err_n", 0) + 1
                self._quality_error = (f"质量计算异常 x{self._quality_err_n}: "
                                       f"{type(e).__name__}: {e}")
            self._refresh_status()

    def _window_loss_rate(self):
        """最近 LOSS_WINDOW_FRAMES 帧的丢包率；窗口还没填满也按已有帧算。

        口径必须含队列溢出：被丢的包根本不进解析器，seq 序列看不到缺口，
        只按 seq 算会把"正在成片丢数据"报成 0.0%（2026-12-08 现场实测：
        3177 包只解出 43 帧、溢出 2126 包，丢包率仍显示 0.0%）。

        溢出必须按**窗口增量**并入，不能用累计值：累计值除进 500 帧窗口
        会让分子远大于分母（1993/(1993+500)=79.9%），而且永远降不下来。
        """
        n = len(self._loss_window)
        q = int(getattr(self, "_queue_dropped_window", 0))
        if n == 0 and q == 0:
            return None
        lost = self._loss_window_lost + q
        return lost / (lost + n)

    def note_queue_dropped(self, dropped_bytes: int) -> None:
        """把接收队列溢出的累计字节数折算成丢帧数，并入丢包口径。

        dropped_bytes 是接收器的**累计**值（只增不减），这里自己记增量，
        重复调用不会重复累加。队列溢出丢的是整包，包里可能含多帧；
        按帧长向下取整折算，是保守估计（宁可少报，不虚报）。
        帧长取不到就不折算，只留日志计数。

        折算出的帧数先进 pending，push_frame 时才计入窗口 —— 丢包率是
        "最近 500 帧"的瞬时口径，累计值只能进累计文案。
        """
        try:
            total = int(dropped_bytes or 0)
        except (TypeError, ValueError):
            return
        seen = int(getattr(self, "_queue_dropped_bytes_seen", 0))
        if total <= seen:          # 首次为 0；换源后计数器归零也走这里
            self._queue_dropped_bytes_seen = total
            return
        self._queue_dropped_bytes_seen = total
        fl = _current_frame_len()
        if not fl:
            return
        frames = (total - seen) // fl
        if frames <= 0:
            return
        self._queue_dropped_frames = (
            int(getattr(self, "_queue_dropped_frames", 0)) + frames)
        self._queue_dropped_pending = (
            int(getattr(self, "_queue_dropped_pending", 0)) + frames)

    def loss_text(self) -> str:
        """丢包率文案唯一出处：只显示最近 LOSS_WINDOW_FRAMES 帧的瞬时缺口率。

        2026-12-07 用户反馈"丢包率太高"：原来这里显示开机以来累计平均，一次
        启动抖动就能让数值长期挂着高位，现场没法判断"现在还在不在丢"。
        累计值移到悬停/tooltip（cumulative_loss_text），状态栏只看当下链路。

        2026-12-08 起并入队列溢出（note_queue_dropped），否则溢出丢的包
        不产生 seq 缺口，"0.0%" 会骗人。
        """
        w = self._window_loss_rate()
        base = "丢包率 --" if w is None else f"丢包率 {w:.1%}"
        # 只在窗口内真有溢出时才标注。瞬时已回 0 还挂着历史累计数，
        # 现场会误以为"此刻还在丢"；历史账目在 cumulative_loss_text() 里。
        q = int(getattr(self, "_queue_dropped_window", 0))
        return f"{base}（窗口内队列溢出 {q} 帧）" if q else base

    def cumulative_loss_text(self) -> str:
        """开机以来累计丢包率：只用于悬停诊断，不进状态栏主行。

        分子含队列溢出折算的帧数；两个来源分开列出，现场能分清是链路丢的
        还是本机队列丢的（后者要关导出/减界面卡顿，不是换 WiFi）。
        """
        q = int(getattr(self, "_queue_dropped_frames", 0))
        total_lost = self._lost + q
        cumulative = total_lost / max(1, total_lost + self._recv)
        return (f"累计丢包 {cumulative:.1%}（seq 缺口丢 {self._lost} / 收 {self._recv}"
                f"；队列溢出折算 {q} 帧）")

    def recent_loss_text(self) -> str:
        """瞬时丢帧率：最近 LOSS_WINDOW_FRAMES 帧的 seq 缺口率，时长按实测帧率换算。

        必须和 loss_text() 的累计平均分开看：累计值一旦被一次启动抖动污染，
        之后几十秒都会挂着那个数，现场没法判断"现在还在不在丢"。这个窗口值
        只反映最近 1 秒，为 0 就说明当下链路是干净的。
        """
        w = self._window_loss_rate()
        return "瞬时丢包 --" if w is None else f"瞬时丢包 {w:.1%}"

    def _refresh_status(self):
        """状态栏：累计帧、丢包率、fNIRS 状态、电量。"""
        loss_s = self.loss_text()
        bat = f"{self.battery_pct:.0f}%" if self.battery_pct >= 0 else "--%"
        # 解析不出时把固件回包原文带上：现场一眼分清"没回包"和"回了但格式不认识"。
        if self.battery_pct < 0:
            raw = str(getattr(self, "battery_raw", "") or "").strip()
            bat += f" [{contract.battery_status_text(raw, limit=80)}]"
        idle = 0.0 if self._t_rx is None else (time.time() - self._t_rx)
        if self._recv == 0:
            head = "等待数据"
        elif idle > 2.0:
            # 停发后不要继续显示旧帧率, 否则看起来像还在采
            head = f"无新数据 {idle:.0f}s | 累计帧 {self._recv} | 板子已停发"
        else:
            fps_s = f"{self.fs_measured:.1f}Hz" if self.fs_measured else "--Hz"
            # 文本链路没做过折算, 标 μV 就是假信息
            unit = "原始值" if getattr(self, "unit_unknown", False) else "μV"
            head = (f"帧率 {fps_s} | 累计帧 {self._recv} | {loss_s}"
                    f" | 量程±{self.eeg_scale:.0f}{unit}")
            if self._gap_truncated:
                # 失败必须可见：超上限没补的缺口要报出来，不能悄悄丢。
                head += f" | 缺口未补 {self._gap_truncated}点"
        self.lbl.setText(f"{head} | fNIRS {self.fnirs_state()} | 电量 {bat}")
        # 横轴时刻是推算的就说清楚：文本链路没有设备时间戳，不能让人当成实测时间
        if getattr(self, "_t_axis_synth", False):
            self.lbl.setText(self.lbl.text() + " | 时间轴 本机推算(无设备时间戳)")
        self._refresh_quality()

    _Q_COLOR = {"好": "#2e7d32", "接触差": "#e08a00", "坏道": "#c62828",
                "正常": "#2e7d32", "饱和": "#e08a00", "暗噪声": "#1565c0",
                "异常": "#c62828", "无数据": "#757575",
                "中": "#e08a00", "差": "#c62828"}

    def _refresh_quality(self):
        """把各通道信号质量显示出来（EEG 坏道、fNIRS 暗噪声/饱和）。"""
        if not hasattr(self, "lbl_quality"):
            return
        if self._recv == 0:
            self.lbl_quality.setText("通道质量 -- (无数据)")
            return
        c = self._Q_COLOR

        def seg(name, st):
            return f'<span style="color:{c.get(st, "#555")}">{name} {st}</span>'

        eeg = " ".join(seg(self.eeg_names[i] if i < len(self.eeg_names) else f"EEG{i+1}", s)
                       for i, s in enumerate(self.eeg_quality))
        # 每通道都点名。只报异常时，"全部正常"与"某几路根本没数据"在界面上
        # 长得一样，现场无法定位是哪一路不进 MBLL —— 这正是要补的可观测性。
        # 显示用 detail：固件链路的 fnirs_quality 恒为"未标定"(为了 mask 放行)，
        # 拿它渲染等于永远一行"未判定"。
        qd = getattr(self, "_fnirs_quality_detail", None) or self.fnirs_quality
        if set(qd) <= {"--", "未标定", "无数据"}:
            # 全是"--/未标定"就是还没有判据结果，不能说成"正常 0/10"
            fs = seg("未判定", qd[0] if qd else "--")
        else:
            parts = [seg(f"CH{i+1}", s) for i, s in enumerate(qd)]
            fs = " ".join(parts)          # 十路一行，省掉一行高度
        # EEG 与 fNIRS 分行：十路放一行后共 2 行，不再为质量区让出整块波形。
        line = f"<b>EEG</b> {eeg}<br><b>fNIRS</b> {fs}"
        if self._quality_error:
            self.lbl_quality.setText(line + f"<br><span style='color:#c62828'>{self._quality_error}</span>")
            return
        # S3: 暗噪声基线（每通道中位光强）。未标定时显示原始码值；
        # CSV intensity 按文档 §3.1 写暗修正 ADC，不乘 lux_per_lsb。
        # 只保留三档判据说明；逐通道原始数值（中位/最小/最大/峰峰/相对）
        # 界面与 tooltip 都不再显示（2026-12-11 用户要求）。
        tip = ("fNIRS 三档判据（未定标，按 ADC 码，相对峰峰=峰峰/中位）\n"
               "差 = 无数据 / 坏值 / 无光 / 饱和 / 相对峰峰>200%\n"
               "中 = 几乎不动(<0.2%) 或 跳得偏大(50%~200%)，查探头接触\n"
               "好 = 其余（默认档，正常起伏不降级）\n")
        self.lbl_quality.setToolTip(tip)
        self.lbl_quality.setText(line)

    def reset_buffers(self):
        """换数据源前清空波形与分析状态，避免上一条链路的旧数据混进新曲线。"""
        self._x_right = None            # 平滑滚动锚点作废，下拍直接对齐新数据
        self.buf_eeg[:] = 0.0
        self.buf_hbo[:] = 0.0
        self.buf_hbr[:] = 0.0
        self.raw_tail.clear()
        self._hist_eeg.clear()
        self._hist_hbo.clear()
        self._hist_hbr.clear()
        self.fnirs_version = 0
        self.fnirs_rate = DEFAULT_FNIRS_RATE
        self._fnirs_new_count = 0
        self._fnirs_new_t0 = None
        self._metrics_last_t = 0.0
        self.fnirs_unit = "ADC码" if self.wave_view else "µM"
        self._fw_fnirs_latest[:] = np.nan
        self._light_valid = None
        self._slot_real_now = None
        self._slot_placeholder = None
        self._hold_hbo = [float("nan")] * N_FNIRS
        self._hold_hbr = [float("nan")] * N_FNIRS
        if hasattr(self, "_od_filter"):
            # 换源后滤波历史必须作废：上一条链路的窗口/前值不能带进新数据。
            self._od_filter.reset()
        self.n_motion = 0
        self._last_motion = None
        self._set_fnirs_combo_items()
        for curve in self._overlay_curves:
            curve.setData([], [])
        self._reset_overlay_scale()
        self._seq_last = -1
        self._lost = 0
        self._recv = 0
        self._dups = 0
        self._seq_resets = 0
        self._loss_window.clear()
        self._loss_window_lost = 0
        self._gap_filled = 0
        self._gap_truncated = 0
        self._queue_dropped_frames = 0   # 换源后队列溢出计数归零，不带上一条链路的账
        self._queue_dropped_bytes_seen = 0
        self._queue_dropped_window = 0
        self._queue_dropped_pending = 0
        self._ui_max_batch = 0
        self._n_eeg = 0               # 换源后绝对时间从 0 重新算
        self._n_fn = 0
        self._x_left = 0.0
        self._sim_seq = 0
        self.fs_measured = 0.0
        self._fs_snapped = False      # 换源后重新按实测帧率校准
        self.eeg_scale = 100.0
        self._ch_ok = [False]*self.n_total     # 换源后重新判定哪些通道有数据
        self._t_rx = None
        self.eeg_quality = ["--"] * self.n_eeg
        self.fnirs_quality = ["--"] * N_FNIRS
        self._fnirs_quality_detail = ["--"] * N_FNIRS
        self._fnirs_levels = []
        self._fnirs_raw_levels = []
        self._t_axis_synth = False
        # 换源后指标一并清空: 上一台设备/上一段数据的 50 分不能留在面板上
        self._metrics = {"brain_active": None, "brain_relax": None,
                         "focus": None, "hr_bpm": None}
        if hasattr(self, "_sm"):
            del self._sm
        if hasattr(self, "buf_met"):
            self.buf_met[:] = np.nan

    def detach_receiver(self):
        """断开数据源：之后不再产生任何数据（不造数）。"""
        self._receiver = None
        self.sim = False
        self.unit_unknown = False

    def attach_receiver(self, receiver):
        """接实机：receiver 需提供 poll_frames()，调用后界面改为读设备数据。"""
        self.reset_buffers()
        self._receiver = receiver
        self.sim = False
        # 文本链路给的是未换算的原始值（单位未确认）。它的值域和 μV 差上千倍，
        # 直接喂指标算法会把 brain_relax 算成常数并触发 exp 溢出。这里整段不参与，
        # 指标保持默认值，比显示一个错的数好。
        self.unit_unknown = getattr(receiver, "kind", "") in ("text", "text-file")
        # 轴单位跟着链路走: 文本链路没折算过, 标 μV 就是假信息
        self.eeg_unit = "原始值·单位待定" if self.unit_unknown else "μV"
        self._apply_axis_labels()

    def _update_rate(self):
        """用实测帧率校正显示采样率。

        两点必须排除，否则时间轴直接错：
        1) 文件回放是"瞬间读完一个文件"，实测出来的 fps 是回放速度，不是采样率。
           拿它当 fs，500 SPS 的波形会被按 8000 SPS 画，横向压成一小段。
        2) 样本太少时首末时间差太小，fps 抖动极大。攒够帧数再校准。
        """
        kind = getattr(self._receiver, "kind", "")
        if kind in ("text-file", "dry"):
            return
        if self._recv < 50:
            return
        try:
            fs = float(self._receiver.measured_fps())
        except Exception:
            return
        if fs < 1.0:
            return
        self.fs_measured = fs
        if not self._fs_snapped:
            self.fs_eeg = self.fs_fnirs = fs      # 首次直接采用, 不用平滑
            self._fs_snapped = True
        else:
            self.fs_eeg = self.fs_eeg * 0.9 + fs * 0.1
            self.fs_fnirs = self.fs_eeg

    def _take_frames(self):
        """暂停显示时仍把链路抽干，避免串口/队列积压后一次性涌进来。

        只取帧、进缓冲，不重画；paused 一解除就能看到暂停期间的真实数据，
        且时间轴不跳（旧实现暂停时完全不取，恢复瞬间会猛跳一段）。
        """
        if self._receiver is None:
            return
        try:
            batch = self._receiver.poll_frames()
            for fr in batch:
                self.push_frame(*fr) if isinstance(fr, tuple) else self.push_frame(**fr)
            if len(batch) > self._ui_max_batch:
                self._ui_max_batch = len(batch)
        except Exception as e:
            self._tick_errors = getattr(self, "_tick_errors", 0) + 1
            if self._tick_errors in (1, 100, 1000):
                self.lbl.setText(f"⚠ 帧处理异常 x{self._tick_errors}: "
                                 f"{type(e).__name__}: {e}")

    def _tick(self, force: bool = False, repaint_only: bool = False):
        # force=True 只表示"用户动作要立刻重画"，不表示"暂停期间继续收数据"。
        # 旧写法把两件事绑在一起：暂停后双击放大(force)会偷偷取走串口缓冲里的帧，
        # 时间轴跟着往前跳 —— 现场就是"暂停了还在动 / 只剩最后一段"。
        # repaint_only 是用户主动换显示(HbO2/HbR), 暂停时也必须重画已有缓冲,
        # 不能被 paused 挡在门外 —— 否则切指标后画面停留在旧那一路。
        if self.paused and not force and not repaint_only:
            # 暂停只是不重画：链路必须继续抽干，否则恢复时串口缓冲一次性涌入，
            # 时间轴会跳、还会触发溢出丢包。
            if getattr(self._receiver, "kind", "") == "real":
                self._take_frames()
            return
        frozen = self.paused
        # repaint_only: 只把已有缓冲按当前显示选项重画一遍。
        # 用于切换 ΔHbO2/ΔHbR 这类"换数据源"的动作：此刻就算板子已停发超过 2 s，
        # 也不能把历史曲线清成"等待数据…"—— 用户正是要对着已有的那段看两种指标。
        if repaint_only:
            frozen = True
        # 唯一数据入口: _receiver。没有 receiver 就不产生任何数据(不造数)。
        if not frozen and self._receiver is not None:
            self._take_frames()
            self._update_rate()
        # 曲线与横轴只在主节拍里一起更新，Qt 会合并成一次重绘。
        # 这里必须位于取帧之后：横轴目标用最新样本数，避免先动轴再追数据。
        if not frozen:
            self._x_smooth_tick()
        # 状态栏独立刷新: 一帧没到也要显示"等待数据", 不能等 push_frame 才更新
        self._st_tick += 1
        if self._st_tick % 5 == 0 and not frozen:
            self._refresh_status()
        # 只画真数据：一帧都没收到，或板子已停发超过 2 s，就把曲线清空。
        # 暂停时不能用挂钟判"停发"：用户停了 10 s 再看，缓冲区里的波形仍是他要分析的，
        # 一按放大就被判 stale 清成"等待数据…"，等于暂停功能失效。
        stale = False if frozen else (
            self._t_rx is None or (time.time() - self._t_rx) > 2.0)
        if self._recv == 0 or stale:
            for c in self.curves:
                c.setData([], [])
            for tip in self._tips:
                tip.setText("等待数据…"); tip.show()
            # 读数跟着一起收起来：曲线清空后视图范围还是上一帧的，
            # 空图上留着一组六位数字，现场会当成"当前值"。
            for i in range(self.n_total):
                self._hide_ylabels(i)
            self._big_curve.setData([], [])
            self._big_tip.setText("等待数据…"); self._big_tip.show()
            # 空屏也要守住"四图同一把尺 + 时间不为负"。上面这段提前 return，
            # 旧代码只有拿到数据才同步，等待连接时拖一下就会出现四种横轴。
            if not self._follow:
                self._unify_time_axis()
            self._paint_overlay(None, None, None, None, '等待数据…')
            return
        # 画哪一段样本：跟随时取最近一窗；手动缩放过就按当前视图范围取。
        # 以前固定只取 win*fs 点，缩出去只能看到"一段 10 秒的短线"，
        # 前面几十秒明明还在缓冲里，却是一片空白（现场当成"前面的数据没了"）。
        fe = max(self.fs_eeg, 1e-6); ff = max(self.fs_fnirs, 1e-6)
        recv = int(self._recv)
        ref = (self._big if self._solo is not None else
               self._overlay if self._stack.currentWidget() is self._overlay_page else
               self.plots[self._zoom_src if 0 <= self._zoom_src < self.n_total else 0])
        if self._follow:
            c_e = min(recv, int(self.win_s*fe)); i0_e = recv - c_e
            c_f = min(recv, int(self.win_s*ff)); i0_f = recv - c_f
        else:
            v0, v1 = self._view_bounds(ref)
            # 与滚轮事件同一个夹取：自由区间，下界 0（能拉到 0）、上界累计时长。
            # 两处同口径防对拉。
            v0, v1 = self._clamp_to_data(v0, v1, 0.0, recv / fe,
                                        max(MIN_SPAN_S, 2.0 / fe))
            # 14 张图统一到这一段（合同 S1「时间轴统一」）：缩一张，其余跟着走，
            # 否则别的子图还停在旧窗口，同一时刻看的是不同时间段的数据。
            for p in self.plots + [self._big, self._overlay]:
                a, b = self._view_bounds(p)
                if abs(a - v0) > 1e-6 or abs(b - v1) > 1e-6:
                    p.setXRange(v0, v1, padding=0)
            i0_e = max(0, int(round(v0*fe))); c_e = max(2, int(round((v1-v0)*fe)))
            i0_f = max(0, int(round(v0*ff))); c_f = max(2, int(round((v1-v0)*ff)))
            # 视图可能拉到采集开始之前 / 缓冲已被覆盖，夹到实际还有的范围
            c_e = max(0, min(c_e, recv - i0_e))
            c_f = max(0, min(c_f, recv - i0_f))
            # 窗口贴着最新点又极窄时可能只剩 1 个点，退两个样本出来，保证画得出来
            if c_e < 2 and recv >= 2:
                i0_e, c_e = recv - 2, 2
            if c_f < 2 and recv >= 2:
                i0_f, c_f = recv - 2, 2
        xe, seg_e = self._take(self.buf_eeg, i0_e, c_e, fe, recv)
        xf, seg_f = self._take(self.buf_fn, i0_f, c_f, ff, recv)
        if self.eeg_scale_auto and self._stack.currentWidget() is not self._overlay_page:
            # 量程基准固定取"最近一窗"，不看横轴缩放到哪里（详见 _auto_eeg_scale）。
            # 单通道放大时只按这一路算：放大就是要看它自己的细节，拿 14 路里最大的
            # 那一路定档，小信号会被压成一条线（这正是上一版的问题）。
            cw = min(recv, max(2, int(self.win_s * fe)))
            _, seg_base = self._take(self.buf_eeg, recv - cw, cw, fe, recv)
            if seg_base is None:
                seg_base = seg_e
            if seg_base is not None:
                view = seg_e
                if self._solo is not None and self._solo < self.n_eeg:
                    seg_base = seg_base[self._solo:self._solo + 1]
                    view = None if view is None else view[self._solo:self._solo + 1]
                self._auto_eeg_scale(seg_base, view)
        if seg_e is None and seg_f is None:
            if self._stack.currentWidget() is self._overlay_page:
                self._paint_overlay(None, None, None, None, '超出缓冲范围')
                return
            # 两端都取不到才整屏清空。旧写法是"一边取不到就全清"：fNIRS 缓冲只
            # 3000 点（500 Hz 下 6 s），缩到 6 s 以前那段时 seg_f 为 None，
            # 于是 CH1 明明有 30 s 数据也被一起抹掉 —— 现场就是"放大以后数据没了"。
            why = "超出缓冲（仅存最近 %.0f s）" % (self.buf_eeg.shape[1] / fe)
            for i in range(self.n_total):
                self._paint_missing(self.plots[i], self.curves[i], self._tips[i], i, why)
            if self._solo is not None:
                self._paint_missing(self._big, self._big_curve, self._big_tip,
                                    self._solo, why)
            return
        # 横轴已在本拍取帧后由 _x_smooth_tick 推进；这里只提交曲线数据，
        # 不再重复 setXRange，避免同一拍引发第二轮 paint。
        if self._stack.currentWidget() is self._overlay_page:
            self._paint_overlay(xe, seg_e, xf, seg_f)
            return
        # 网格页的 14 张图。EEG / fNIRS 各画各的：一边的缓冲覆盖不到，只清这一边，
        # 另一边的曲线照画（这就是上面说的"整屏消失"的修法）。
        # 只画当前可见页（性能，2026-12-11）：隐藏页 setData 每 40ms 白算 10 次，
        # 实测 setData 是 _tick 最大热点(~47%)。切页后下一拍(40ms)自然补画新页，
        # 肉眼无感；手动缩放路径 _unify_time_axis 的全图同步不受影响。
        why_fn = "超出缓冲（仅存最近 %.0f s）" % (self.buf_fn.shape[1] / ff)
        vis_lo = self._page * PAGE_SIZE
        vis_hi = min(vis_lo + PAGE_SIZE, self.n_total)
        for i in range(vis_lo, vis_hi):
            if i < self.n_eeg:
                if seg_e is None:
                    self._paint_missing(self.plots[i], self.curves[i], self._tips[i], i,
                                        "超出缓冲（仅存最近 %.0f s）"
                                        % (self.buf_eeg.shape[1] / fe))
                else:
                    self._paint(self.plots[i], self.curves[i], self._tips[i], i, xe, seg_e[i])
            elif seg_f is None:
                self._paint_missing(self.plots[i], self.curves[i], self._tips[i], i, why_fn)
            else:
                self._paint(self.plots[i], self.curves[i], self._tips[i], i, xf,
                            seg_f[i - self.n_eeg])
        # 大图页：同一份数据再画一次，量程只按这一路算
        if self._solo is not None:
            i = self._solo
            if i < self.n_eeg:
                if seg_e is None:
                    self._paint_missing(self._big, self._big_curve, self._big_tip, i,
                                        "超出缓冲（仅存最近 %.0f s）"
                                        % (self.buf_eeg.shape[1] / fe))
                else:
                    self._paint(self._big, self._big_curve, self._big_tip, i, xe, seg_e[i])
            elif seg_f is None:
                self._paint_missing(self._big, self._big_curve, self._big_tip, i, why_fn)
            else:
                self._paint(self._big, self._big_curve, self._big_tip, i, xf,
                            seg_f[i - self.n_eeg])

    def _view_bounds(self, plot):
        """当前视图的横轴范围(秒)，取不到就给窗口默认值。"""
        try:
            lo, hi = plot.getViewBox().viewRange()[0]
            return float(lo), float(hi)
        except Exception:  # noqa: BLE001
            return 0.0, self.win_s

    @staticmethod
    def _clamp_to_data(v0: float, v1: float, lo_ok: float, hi_ok: float,
                       min_span: float = 0.0):
        """把视图夹进 [lo_ok, hi_ok]（还有数据的区间）。

        不夹的话，缩出去/拖出去就会在曲线两端留下空白 —— 现场看到的是
        "时间轴 210~255，曲线只有 240~250 一段"，会以为前面的数据丢了。
        宽度本身比可用区间还大时也压到可用区间，保证整轴都有数据。
        min_span: 最小宽度（放最大时至少留 2 个采样），太窄会连一个点都取不到。
        """
        span = v1 - v0
        if not (span > 0) or not (hi_ok > lo_ok):
            return v0, v1
        span = min(span, hi_ok - lo_ok)
        span = max(span, min(min_span, hi_ok - lo_ok))
        # 宽度定下来之后，用右边界做锚点整体平移进区间。
        # （旧写法只在"越界"分支里改 v0/v1，宽度被 min_span 撑大时改不动，
        #   于是"放到最大"仍然只剩 0.005 s、屏幕上只有两个点。）
        v0 = v1 - span
        if v0 < lo_ok:
            v0 = lo_ok
        v1 = v0 + span
        if v1 > hi_ok:
            v1 = hi_ok
            v0 = v1 - span
        return v0, v1

    def _archive_for(self, buf):
        """buffer -> 对应的全程归档（按对象身份，buf_fn 属性指向 hbo/hbr 本体）。"""
        if buf is self.buf_hbo:
            return self._hist_hbo
        if buf is self.buf_hbr:
            return self._hist_hbr
        if buf is self.buf_eeg:
            return self._hist_eeg
        return None

    def _take(self, buf, i0: int, cnt: int, fs: float, recv: int,
              max_pts: Optional[int] = None):
        """取绝对样本区间 [i0, i0+cnt) 的 (x 秒, 二维切片)，支持回看全程历史。

        环形缓冲只有最近 B 个样本；更早的按块压进 HistoryArchive。这里先把
        环形能给的区间算出来，缺口从归档补，再按绝对序号拼接成连续一段。
        整段都取不到才返回 (None, None) 让调用方清屏。
        点数超过 MAX_DRAW 时 min/max 保峰谷抽稀（丢掉的是密度不是峰谷），
        避免 30 s 窗口 3 万点 × 每拍 setData 拖垮节拍。
        """
        if cnt < 2:
            return None, None
        B = buf.shape[1]
        i1 = i0 + cnt
        hist = self._archive_for(buf)
        arch_n = hist.n_samples if hist is not None else 0

        parts = []  # [(ids ndarray绝对序号, seg (ch,n))]
        # 1) 归档段：[i0, min(i1, arch_n))
        if hist is not None and i0 < arch_n:
            ids, seg = hist.read(i0, min(i1, arch_n) - i0)
            if ids is not None:
                parts.append((ids, seg))
        # 2) 环形段：从 max(i0, arch_n) 到 i1，且不超过 recv
        ring_from = max(i0, arch_n)
        if buf is self.buf_hbo or buf is self.buf_hbr:
            first = max(0, ring_from, recv - B)
            last = min(recv, i1)
            if last - first >= 2:
                ids = np.arange(first, last)
                parts.append((ids, buf[:, ids % B]))
        else:
            off = recv - B
            c0 = max(0, ring_from - off); c1 = min(B, i1 - off)
            if c1 - c0 >= 2:
                ids = off + np.arange(c0, c1)
                parts.append((ids, buf[:, c0:c1]))

        if not parts:
            return None, None
        ids = np.concatenate([p[0] for p in parts])
        seg = np.concatenate([p[1] for p in parts], axis=1)
        x = ids / fs
        cap = int(max_pts) if max_pts else MAX_DRAW
        if seg.shape[1] > cap:
            # 峰谷保留抽稀：每 step 点输出 (max, min) 两点。纯等间隔抽稀在
            # 30 s 窗口（step≈8）会漏掉单点伪迹；min/max 与 pyqtgraph 的
            # peak 模式同口径，但在这里只做一次（setData 25Hz），
            # 而不是让 pyqtgraph 在每次 setXRange(50Hz 滚动) 时重算。
            n = seg.shape[1]
            step = int(np.ceil(2.0 * n / cap))
            nb = n // step
            if nb >= 1:
                use = nb * step
                yb = seg[:, :use].reshape(seg.shape[0], nb, step)
                y2 = np.empty((seg.shape[0], nb * 2), dtype=seg.dtype)
                y2[:, 0::2] = yb.max(axis=2)
                y2[:, 1::2] = yb.min(axis=2)
                x2 = np.empty(nb * 2, dtype=x.dtype)
                xm = x[:use].reshape(nb, step)[:, step // 2]
                x2[0::2] = xm
                x2[1::2] = xm
                x, seg = x2, y2
            else:
                x = x[::step]; seg = seg[:, ::step]
        return x, seg

    def _paint(self, plot, curve, tip, i: int, x, y):
        """把第 i 路画到指定的图上；14 图小图与单通道大图共用这一份逻辑。

        两条规则不变：
        1) ch_enable 是用户手动勾选，_ch_ok 是"这条链路确实收到过该通道"，
           两者都成立才画 —— 文本链路每行只发 1 列时，其余 3 路是补 0 占位，
           画出来就是一条贴 0 的假平线，现场会误判成"信号一直是 0"。
        2) 自动量程走分位数，单个毛刺不参与，否则一个坏帧就把整屏压平。
        """
        if i < self.n_eeg:
            if not (self.ch_enable[i] and self._ch_ok[i]):
                curve.setData([], [])
                tip.setText("无数据（本链路未发送该通道）"); tip.show()
                plot.setYRange(-1.0, 1.0, padding=0)
                self._hide_ylabels(i)
                return
            tip.hide()
            curve.setData(x, y)
            # 纵轴一律按"屏幕上这段数据"定：Y 轴已不接受鼠标缩放（setMouseEnabled(y=False)），
            # 所以不存在抢用户视野的问题。旧做法是手动缩放后冻结 Y，结果拖到直流漂移的
            # 另一段时曲线整段画在框外，屏幕上什么都没有 —— 现场当成"数据没了"。
            self._fit_y(plot, i, y)
            return
        if not (self.ch_enable[i] and self._ch_ok[i]):
            curve.setData([], [])
            tip.setText("无数据（本链路未发送该通道）"); tip.show()
            plot.setYRange(-0.01, 0.01, padding=0)
            self._hide_ylabels(i)
            return
        tip.hide()
        curve.setData(x, y)
        self._fit_y(plot, i, y)

    def _paint_missing(self, plot, curve, tip, i: int, why: str):
        """这一路当前取不到数据：清线、写明原因、收起旧读数。

        必须同时收起纵轴读数：曲线清空后视图范围还是上一帧的值，
        图上就有"两个六位数字 + 一片空白"，现场读到的是一组对不上的数
        （放大以后纵轴数值不对，就是这么来的）。
        """
        curve.setData([], [])
        if not (self.ch_enable[i] and self._ch_ok[i]):
            tip.setText("无数据（本链路未发送该通道）")
        else:
            tip.setText(why)
        tip.show()
        plot.setYRange(-1.0, 1.0, padding=0)
        self._hide_ylabels(i)

    def _hide_ylabels(self, i: int):
        """没有数据的通道不显示纵轴读数，否则旧数字会留在空图上。"""
        for arr in (self._ylbl_hi, self._ylbl_lo):
            if 0 <= i < len(arr):
                arr[i].hide()

    def _set_y_range(self, plot, lo: float, hi: float) -> bool:
        """Y 范围只在真的变了才设。返回是否设过。

        每拍对 14 张图各调一次 setYRange，即使范围一模一样，pyqtgraph 也会走
        ViewBox.setRange -> 一串信号 emit（实测每拍 30 次 setRange、占 _tick 的
        五分之一）。fNIRS 平整时上下限常常连续几拍不动，这里先比一次再决定调不调。
        门限按量程的 0.1%：小于一个像素的差别不重设，视觉上看不出来。
        """
        try:
            cur_lo, cur_hi = plot.getViewBox().viewRange()[1]
        except Exception:  # noqa: BLE001 - 还没布局时读不到范围，直接设
            plot.setYRange(lo, hi, padding=0)
            return True
        span = max(abs(hi - lo), 1e-12)
        if abs(cur_lo - lo) <= span * 1e-3 and abs(cur_hi - hi) <= span * 1e-3:
            return False
        plot.setYRange(lo, hi, padding=0)
        return True

    def _fit_y(self, plot, i: int, y):
        """按这一路可见数据的鲁棒中心/半幅设 Y 范围（与横轴是否手动缩放无关）。"""
        changed = True
        if i < self.n_eeg:
            if self.eeg_scale_auto and y.size:
                rs = self._robust_span(y)
                mid = rs[0] if rs is not None else float(np.median(y))
                if np.isfinite(mid):
                    # padding=0: pyqtgraph 默认再给 2% 边距，叠上自己的余量就更扁了
                    changed = self._set_y_range(plot, mid - self.eeg_scale,
                                                mid + self.eeg_scale)
                else:
                    changed = self._set_y_range(plot, -self.eeg_scale, self.eeg_scale)
            else:
                # 手动档: 保持 ±量程 的绝对语义, 不跟随信号漂移
                changed = self._set_y_range(plot, -self.eeg_scale, self.eeg_scale)
        else:
            # 自动档：固件帧按鲁棒分位贴合（历史行为），文本帧固定 ±500。
            # 固定档：绝对 ±量程，不随信号漂移，与 EEG 固定档语义一致。
            if self.fnirs_scale_auto and self.fnirs_version:
                rs = self._robust_span(y)
                finite = np.asarray(y)[np.isfinite(y)]
                mid = rs[0] if rs is not None else (float(np.median(finite)) if finite.size else 0.0)
                half = max(rs[1] * 1.1 if rs is not None else 0.0, 10.0)
                changed = self._set_y_range(plot, mid - half, mid + half)
            else:
                changed = self._set_y_range(plot, -self.fnirs_scale, self.fnirs_scale)
        # 上下限读数只在范围真变了才重写：每拍刷 28 个 QLabel 的 setText 也是开销，
        # 而且字号/位置不变时纯属重复。
        if changed:
            self._mark_grid_ticks(plot)

    def _mark_grid_ticks(self, plot):
        """网格小图在图内左上/左下写出纵轴上下限（六位原值，7pt）。

        为什么不交给坐标轴：14 图并排时轴只有三十几像素宽，六位数字会被整段裁掉
        —— 实测轴宽 35px、字宽 45px 时一个数字都看不见，现场就说"放大以前纵坐标没有数据"。
        用 QLabel 叠在绘图区上方：不受轴宽限制，也不挤占曲线；放大页仍是完整刻度。
        """
        if plot is getattr(self, "_big", None):
            return
        try:
            i = self.plots.index(plot)
        except ValueError:
            return
        if i >= len(self._ylbl_hi):
            return
        try:
            lo, hi = plot.getViewBox().viewRange()[1]
            lo = float(lo); hi = float(hi)
            if not (hi > lo):
                return
            big = max(abs(lo), abs(hi))
            fmt = "{:.0f}" if big >= 10 else "{:.3f}"
            key = (fmt.format(lo), fmt.format(hi))
            if self._ytick_cache.get(id(plot)) != key:
                self._ytick_cache[id(plot)] = key
                self._ylbl_hi[i].setText(key[1])
                self._ylbl_lo[i].setText(key[0])
            axw = int(plot.getAxis('left').width()) + 3
            # 两行读数都放在左上角（第一行=上限、第二行=下限）：
            # 放到图底会被 x 轴刻度区盖住，放到图内底部又会压住曲线。
            self._ylbl_hi[i].move(axw, 1)
            self._ylbl_lo[i].move(axw, 15)
            self._ylbl_hi[i].show(); self._ylbl_lo[i].show()
            self._ylbl_hi[i].raise_(); self._ylbl_lo[i].raise_()
        except Exception:  # noqa: BLE001
            return


def main():
    app = QtWidgets.QApplication(sys.argv)
    w = Monitor14(); w.resize(1200, 800); w.show()
    sys.exit(app.exec_())

if __name__ == "__main__": main()
