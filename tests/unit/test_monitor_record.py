"""S1/S3 界面回归: 记录真的写出 CSV、通道质量真的算在 10 个通道上.

为什么需要这一层: 之前 monitor_14ch 的 _rec_row 里用了 contract 却没 import,
每帧抛 NameError, 被 _tick 的 except 吞掉 —— 单测全绿, 界面上却"点开始记录,
一行都写不出来"。这类"链路断了但没人报错"的问题只有跑一遍真实路径才能暴露。
"""
from __future__ import annotations

import csv
import math
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtWidgets = pytest.importorskip("PyQt5.QtWidgets")
pytest.importorskip("pyqtgraph")

import contract  # noqa: E402
import monitor_14ch  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _monitor(app):
    import monitor_14ch
    return monitor_14ch.Monitor14()


# 1 -----------------------------------------------------------------------
def test_recording_writes_rows_with_full_columns(app, tmp_path, monkeypatch):
    """[规格, S2] 点开始记录后必须真的落盘, 且行宽等于表头(列数从契约推导)。"""
    # 落盘目录由 tests/conftest.py 的 _isolate_records_dir 统一钉到临时目录
    # (EV1_RECORDS_DIR)。不要在这里 chdir：录制路径是绝对路径，chdir 拦不住，
    # 旧写法让本用例把假帧写进了真实 ev1/records/。
    w = _monitor(app)
    w.btn_record.setChecked(True)
    for i in range(30):
        w.push_frame(i, [10.0] * 4, [0.0] * 10, [0.0] * 10,
                     raw=[1000.0 + c for c in range(20)])
    w.btn_record.setChecked(False)

    path = w._csv_path
    assert path is not None and path.exists(), "记录没有产生文件"
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    # 停止时 pad_csv_to_wall 会按墙钟时长补 seq=-1 的占位行，文件行数不等于
    # 实测行数。断言要只看实测行，否则这台机器跑得快慢都会让数字飘。
    assert w._n_saved == 30, f"30 帧应写 30 行实测, 实得 {w._n_saved}"
    measured = [r for r in rows if str(r.get("seq")) not in ("-1", "")]
    assert len(measured) == 30, f"实测行应 30, 实得 {len(measured)}"
    header = contract.csv_header(optional=True)
    assert len(measured[0]) == len(header)
    # CSV 只保留合同列; ΔHbT/占比是项目扩展, 2026-11-25 起不落盘
    assert not [c for c in header if c.startswith("hbt_")]
    assert not [c for c in header if c.startswith("sto2_delta_")]


# 2 -----------------------------------------------------------------------
def test_quality_is_per_fnirs_channel_not_per_wavelength(app):
    """[规格, S3] 质量判定按 10 个 fNIRS 通道, 不是 20 个波长列。

    原始光强有 20 列(10 通道 × 2 波长)。直接喂进 fnirs_flags 会得到 20 个状态,
    界面上的通道号就对不上实物, 甲方按 CH7 去找会找到别的地方。
    """
    w = _monitor(app)
    bad = [1000.0] * 20
    bad[4] = bad[5] = 90000.0               # CH3 两波长饱和
    bad[12] = bad[13] = 0.0                 # CH7 两波长无光
    for i in range(100):
        raw = bad if i >= 50 else [1000.0] * 20
        w.push_frame(i, [10.0] * 4, [0.0] * 10, [0.0] * 10, raw=raw)
    # 质量/指标现在按挂钟约 1 Hz 刷新；单测连续推帧不会跨秒，强制触发一次。
    w._metrics_last_t = 0.0
    w.push_frame(100, [10.0] * 4, [0.0] * 10, [0.0] * 10, raw=bad)

    assert len(w.fnirs_quality) == contract.N_FNIRS == 10
    assert w.fnirs_quality[2] == "饱和"
    assert w.fnirs_quality[6] == "暗噪声"
    # 质控只留最近 50 帧；旧实现每帧搬 20×3000 数组，拖慢高采样率下的队列排空。
    assert len(w.raw_tail) == 50
    assert not hasattr(w, "buf_raw")


# 3 -----------------------------------------------------------------------
def test_display_has_14_curves(app):
    """[规格, S1] 同一界面 4 路 EEG + 10 通道 fNIRS = 14 条曲线。"""
    w = _monitor(app)
    assert len(w.curves) == 14
    assert len(w.chk) == 14


# 4 -----------------------------------------------------------------------
def test_od_columns_filled_after_baseline(app, tmp_path, monkeypatch):
    """[规格, S2 可选列] 基线建好后 OD 列写真实值, 不再留空。

    OD = -ln(I/I0) 是无量纲比值, 与 lux 标定系数无关, 因此不需要等光学标定就能算。
    """
    w = _monitor(app)
    w.btn_record.setChecked(True)
    for i in range(w.n_baseline + 20):
        raw = [1000.0 + 50 * math.sin(i / 20.0 + c) for c in range(20)]
        w.push_frame(i, [10.0] * 4, [0.0] * 10, [0.0] * 10, raw=raw)
    w.btn_record.setChecked(False)

    rows = list(csv.DictReader(open(w._csv_path, encoding="utf-8-sig")))
    od_cols = [k for k in rows[0] if k.endswith("_od")]
    assert len(od_cols) == 20
    last = rows[-1]
    assert any(last[c] not in ("", None) for c in od_cols), "基线已建好, OD 却是空的"


# 5 -----------------------------------------------------------------------
def test_seq_wrap_counts_no_loss(app):
    """[规格, 协议 §1.3] seq 是 uint32, 回绕后从 0 继续; 按差值判丢包, 不按大小.

    旧实现用 `seq <= 上一条` 判复位, 0xFFFFFFFF -> 0 这一下会被当成复位静默放过,
    回绕前后的丢包就永远统计不出来。
    """
    w = _monitor(app)
    w._seq_last = -1
    for s in (0xFFFFFFFD, 0xFFFFFFFE, 0xFFFFFFFF, 0, 1, 2):
        w.push_frame(s, [0.0] * 4, [0.0] * 10, [0.0] * 10, raw=[1000.0] * 20)
    assert w._lost == 0, f"回绕被误判成丢包 {w._lost}"


def test_seq_jump_forward_counts_loss(app):
    """[规格] 中间缺 3 帧就是丢 3 帧, 不含端点。"""
    w = _monitor(app)
    w._seq_last = -1
    for s in (10, 14):
        w.push_frame(s, [0.0] * 4, [0.0] * 10, [0.0] * 10, raw=[1000.0] * 20)
    assert w._lost == 3


def test_seq_backward_is_reset_not_mass_loss(app):
    """[规格] 设备复位(seq 回落)不能算成"丢了几百万帧"。

    按 32 位差值算, 1000 -> 3 的差值是 0xFFFFF003, 大于 2^31, 判为复位。
    """
    w = _monitor(app)
    w._seq_last = -1
    for s in (1000, 3):
        w.push_frame(s, [0.0] * 4, [0.0] * 10, [0.0] * 10, raw=[1000.0] * 20)
    assert w._lost == 0, f"复位被算成丢包 {w._lost}"
    assert w._seq_resets == 1


# 6 -----------------------------------------------------------------------
def test_csv_timestamp_is_sampling_time_even_when_pushed_in_a_burst(app, tmp_path, monkeypatch):
    """[规格, 台账 M1/P13] 批量取帧时 timestamp_s 必须等间隔，不能挤在同一毫秒。

    旧写法 t = time.time()-_t0：300 帧在 tight loop 里 60 ms 写完，
    导出 _fs_from_time 算出 3642 Hz，EDF/SNIRF 时间轴全错。
    """
    w = _monitor(app)
    w.btn_record.setChecked(True)
    for i in range(300):
        w.push_frame(i + 1, [10.0] * 4, [0.0] * 10, [0.0] * 10,
                     raw=[1000.0] * 20)
    w.btn_record.setChecked(False)
    rows = list(csv.DictReader(open(w._csv_path, encoding="utf-8-sig")))
    t = [float(r["timestamp_s"]) for r in rows]
    dt = [b - a for a, b in zip(t, t[1:])]
    assert len(set(round(d, 6) for d in dt)) == 1, f"时间戳不是等间隔: {dt[:6]}"
    assert dt[0] == pytest.approx(1.0 / w.fs_eeg, rel=1e-3)

    # 设备给了单调毫秒时优先用它，不受界面 fs 估计影响
    w2 = _monitor(app)
    w2.btn_record.setChecked(True)
    for i in range(100):
        w2.push_frame(i + 1, [10.0] * 4, [0.0] * 10, [0.0] * 10,
                      raw=[1000.0] * 20, t_dev_ms=i * 4)
    w2.btn_record.setChecked(False)
    t2 = [float(r["timestamp_s"]) for r in
          csv.DictReader(open(w2._csv_path, encoding="utf-8-sig"))]
    assert t2[1] - t2[0] == pytest.approx(0.004, abs=1e-6)


def test_quality_panel_shows_dark_noise_baseline(app):
    """[规格, S3] 每通道质量显示成 好/中/差，并附相对波动做判级依据。

    现场要的是一眼能看的结论，不要"正常/暗噪声/饱和"这套排障术语；
    细状态与原始数收进 tooltip。
    """
    w = _monitor(app)
    for i in range(100):
        w.push_frame(i + 1, [10.0] * 4, [0.0] * 10, [0.0] * 10,
                     raw=[1000.0 + i % 5 for _ in range(20)])
    assert len(w._fnirs_levels) == 10
    text = w.lbl_quality.text()
    assert "CH10" in text, f"十路都要显示: {text[:200]}"
    # 2026-12-11 用户要求：相对波动不在界面、也不在 tooltip 显示
    assert "相对波动" not in text, f"相对波动行应已去掉: {text[:200]}"
    # 十路幅度完全相同(p2p=0)，只能落在"中"，不可能判"好"
    assert w._fnirs_quality_detail[:10] == ["中"] * 10, w._fnirs_quality_detail
    assert "暗噪声" not in text, "界面不该再露排障术语"
    assert "CH1:" not in w.lbl_quality.toolTip(), "逐通道原始数不应再在 tooltip 里"


def test_fnirs_three_grade_defaults_to_good():
    """[规格, 现场反馈 2026-12-11] 三档以"好"为默认，降级要有明确理由。

    现场十路相对峰峰常见 0.7%~38.5%（真机 bin 离线复算）。旧阈值
    0.5%/20% 把七路判"中"，操作员看不出哪路真有问题。放宽后三级递进：
      正常起伏(含 38.5%) -> 好
      死线(p2p=0) / 偏大(50%~200%) -> 中
      离谱(>200%) / 无光 / NaN / 饱和 -> 差
    """
    import quality

    def rel(a, pct):
        """造一组中位数为 a、相对峰峰为 pct 的有限样本。"""
        half = a * pct / 200.0        # 峰峰 = a*pct/100，单边 = 一半
        return [a - half, a, a + half]

    good = [rel(1000.0, p) for p in (0.7, 2.6, 9.4, 38.5)]
    mid = [rel(1000.0, 50.1), [1000.0] * 3]

    assert quality.fnirs_grade_raw(good) == ["好"] * 4
    assert quality.fnirs_grade_raw(mid) == ["中"] * 2
    assert quality.fnirs_grade_raw([rel(1000.0, 200.1)]) == ["差"]
    assert quality.fnirs_grade_raw([[0.0] * 3, [float("nan")] * 3,
                                    [70000.0] * 3]) == ["差"] * 3


def test_lux_coefficient_has_single_source(app):
    """[工程约束] 光学系数只在 derive.FnirsOpticalParams 定义一次。"""
    from pathlib import Path

    from derive import default_params

    w = _monitor(app)
    assert w.lux_per_lsb == default_params().lux_per_lsb
    src = Path(monitor_14ch.__file__).read_text(encoding="utf-8")
    assert "lux_per_lsb = 1.0" not in src, "monitor_14ch 里又写了一份系数"


def test_quality_window_ignores_firmware_placeholder_frames(app):
    """[回归, S3] 固件占位帧不得进质量窗口（2026-12-11 真机 bin 复现）。

    现场现象：曲线在动、质量却十路全"差"、相对波动全是横线。
    根因：固件约 90% 的帧是 flags bit0=0 的全零占位帧，旧代码每帧都
    塞进 raw_tail，50 帧窗口被零填满 → 中位数 0 → 全判暗噪声。
    这里用"1 个真实帧 + 49 个占位帧"钉住：真实帧必须留下、质量不得全差。
    """
    w = _monitor(app)
    real = [1000.0 + c for c in range(20)]
    zero = [0.0] * 20
    w.push_frame(1, [10.0] * 4, [0.0] * 10, [0.0] * 10,
                 raw=real, fnirs_version=2, fnirs_new=True)
    for i in range(2, 51):
        w.push_frame(i, [10.0] * 4, [0.0] * 10, [0.0] * 10,
                     raw=zero, fnirs_version=2, fnirs_new=False)
    assert len(w.raw_tail) == 1, f"占位帧进了质量窗口: {len(w.raw_tail)}"
    assert all(v == real[j] for j, v in enumerate(w.raw_tail[0]))

    # 强制触发质量刷新（按挂钟 1Hz，单测连续推帧不跨秒）
    w._last_quality_t = 0.0
    w._tick()
    text = w.lbl_quality.text()
    assert "差" not in text, f"真实帧有值，不该判差: {text[:200]}"
    assert "相对波动" not in text, "相对波动行已按用户要求去掉"


def test_quality_window_ignores_firmware_placeholder_frames(app):
    """[回归, S3] 固件占位帧不得进质量窗口（2026-12-11 真机 bin 复现）。

    现场现象：曲线在动、质量却十路全"差"、相对波动全是横线。
    根因：固件约 90% 的帧是 flags bit0=0 的全零占位帧，旧代码每帧都
    塞进 raw_tail，50 帧窗口被零填满 → 中位数 0 → 全判暗噪声。
    这里用"1 个真实帧 + 49 个占位帧"钉住：真实帧必须留下、质量不得全差。
    """
    w = _monitor(app)
    real = [1000.0 + c for c in range(20)]
    zero = [0.0] * 20
    w.push_frame(1, [10.0] * 4, [0.0] * 10, [0.0] * 10,
                 raw=real, fnirs_version=2, fnirs_new=True)
    for i in range(2, 51):
        w.push_frame(i, [10.0] * 4, [0.0] * 10, [0.0] * 10,
                     raw=zero, fnirs_version=2, fnirs_new=False)
    assert len(w.raw_tail) == 1, f"占位帧进了质量窗口: {len(w.raw_tail)}"
    assert all(v == real[j] for j, v in enumerate(w.raw_tail[0]))

    # 强制触发质量刷新（按挂钟 1Hz，单测连续推帧不跨秒）
    w._last_quality_t = 0.0
    w._tick()
    text = w.lbl_quality.text()
    assert "差" not in text, f"真实帧有值，不该判差: {text[:200]}"
    assert "相对波动" not in text, "相对波动行已按用户要求去掉"
