"""H4/A2 验收核算的守卫测试（E1，自造数据）。

重点守卫**结论纪律**：分辨率不足时必须报"不可判定"，不能报"达标"；
A2 切换频率不能从解复用后的光学帧率反推。
"""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ev1_paths import install as _ev1_install  # noqa: E402

_ev1_install()

import sync_audit as S  # noqa: E402


# --------------------------------------------------------------------------
# 时间戳抖动
# --------------------------------------------------------------------------
def test_ideal_1ms_clock_is_not_judged_as_passing():
    """[规格] 1 ms 量化下抖动不可判定，不能因为偏差为 0 就说达标。"""
    t = list(range(0, 1000))          # 严格 1 ms 步长
    seq = list(range(1000))
    r = S.measure_jitter(t, seq)
    assert r.n == 999
    assert r.quantum_ms == 1.0
    assert r.jitter_resolvable is False
    assert "不可判定" in r.verdict
    assert "达标" not in r.verdict


def test_lost_frames_are_excluded_from_jitter():
    """[规格] seq 缺口不是抖动，单独计数；否则一次 142 帧缺口会算成 142 ms 抖动。"""
    t = list(range(0, 100))
    seq = list(range(100))
    seq[50] = seq[49] + 143           # 一次丢 142 帧
    t[50] = t[49] + 143
    r = S.measure_jitter(t, seq)
    # 缺口那一帧(seq 跳变)与它后面那一帧(间隔 143 ms)都不代表抖动，都要排除
    assert r.n_gaps == 2
    assert r.n == 97
    assert r.dev_max_us == 0.0


def test_clock_going_backwards_is_counted_not_treated_as_jitter():
    """[规格] 设备时钟倒退是异常，必须计数可见，不能混进抖动统计。"""
    t = [0, 1, 2, 1, 3, 4]
    seq = [0, 1, 2, 3, 4, 5]
    r = S.measure_jitter(t, seq)
    assert r.n_gaps == 1
    assert all(d >= 0 for d in [r.dev_p50_us, r.dev_p95_us, r.dev_max_us])


def test_fine_resolution_clock_can_be_judged():
    """[规格] 若时间戳分辨率足够（步长 ≤100 µs），必须能给出是否超阈值的结论。"""
    # 入参单位是 ms：0.1 ms 步长（=100 µs），中途一次跳 0.3 ms
    t = [i * 0.1 for i in range(200)]
    t[100] += 0.3
    seq = list(range(200))
    r = S.measure_jitter(t, seq)
    assert r.quantum_ms == pytest.approx(0.1)
    assert r.jitter_resolvable is True
    assert "超阈值" in r.verdict


def test_too_few_samples_reports_insufficient():
    r = S.measure_jitter([0, 1], [0, 1])
    assert "无法核算" in r.verdict


def test_length_mismatch_is_rejected():
    r = S.measure_jitter([0, 1, 2], [0, 1])
    assert "无法核算" in r.verdict


# --------------------------------------------------------------------------
# 跨设备对齐
# --------------------------------------------------------------------------
def test_single_device_cannot_judge_alignment():
    r = S.measure_alignment([1000] * 50, [1] * 50, list(range(50)))
    assert "单设备" in r.verdict


def test_unsynced_record_cannot_judge_alignment():
    """[规格] time_abs_ms 全空=未对时，不能给对齐结论。"""
    r = S.measure_alignment([0] * 50, [1, 2] * 25, list(range(50)))
    assert "未对时" in r.verdict


def test_alignment_over_threshold_is_reported():
    t = [1000 + i for i in range(50)] + [1005 + i for i in range(50)]
    dev = [1] * 50 + [2] * 50
    seq = list(range(50)) * 2
    r = S.measure_alignment(t, dev, seq)
    assert r.n_pairs == 50
    assert r.offset_max_abs_ms == 5.0
    assert "超阈值" in r.verdict


def test_alignment_within_threshold_never_claims_pass():
    """[规格] 1 ms 量化与 1 ms 阈值同量级，只能说"未见超阈值"，不许说达标。"""
    t = [1000 + i for i in range(50)] + [1000 + i for i in range(50)]
    dev = [1] * 50 + [2] * 50
    seq = list(range(50)) * 2
    r = S.measure_alignment(t, dev, seq)
    assert r.offset_max_abs_ms == 0.0
    assert r.align_resolvable is False
    assert "未见超阈值" in r.verdict
    assert "不能声称达标" in r.verdict


# --------------------------------------------------------------------------
# A2 光学帧率 vs 切换频率
# --------------------------------------------------------------------------
def test_optical_rate_never_claims_switch_frequency():
    """[规格] 解复用后的光学帧率不是 LED 切换频率，结论必须写明口径边界。"""
    ts = [i * 0.001 for i in range(1000)]
    opt = [i % 10 == 0 for i in range(1000)]      # 约 100 Hz 光学帧
    r = S.measure_switch_rate(ts, opt)
    assert r.n_optical == 100
    assert 95 < r.switch_hz < 105
    assert "不是 A2 的 LED 切换频率" in r.verdict
    assert "不满足" not in r.verdict              # 不能拿它判 A2 不达标


def test_placeholder_frames_do_not_inflate_optical_rate():
    """[规格] 占位帧不参与，否则 1000 SPS 的 EEG 帧会把频率算成 1000 Hz。"""
    ts = [i * 0.001 for i in range(1000)]
    opt = [i % 10 == 0 for i in range(1000)]
    r = S.measure_switch_rate(ts, opt)
    assert r.switch_hz < 200


def test_too_few_optical_frames_reports_insufficient():
    ts = [i * 0.001 for i in range(2)]
    r = S.measure_switch_rate(ts, [True] * 2)
    assert "不足" in r.verdict


# --------------------------------------------------------------------------
# A2 频率规划核算（切换频率由下位机提供）
# --------------------------------------------------------------------------
def test_plan_below_100hz_fails():
    r = S.audit_switch_plan(80.0)
    assert r.meets_min_hz is False
    assert "不满足" in r.verdict
    assert "≤ 100" in r.verdict


def test_plan_above_100hz_without_harmonic_in_band_passes():
    r = S.audit_switch_plan(500.0, nominal_sps=1000.0)
    assert r.meets_min_hz is True
    assert r.in_band == []
    assert "满足" in r.verdict


def test_plan_flags_harmonic_falling_into_eeg_band():
    """[规格] 切换频率本身 >100 Hz，但谐波/混叠镜像落进 0~50 Hz 必须判不满足。"""
    # 120 Hz 的 500 SPS 混叠镜像 = |500-120| = 380 → 折叠到 [0,250] 内是 380-500=-120→120
    # 这里用一个确定落进频带的例子：f0=450 Hz 在 500 SPS 下镜像 50 Hz 边界
    r = S.audit_switch_plan(450.0, nominal_sps=500.0)
    assert r.meets_min_hz is True
    assert r.in_band, r.verdict
    assert "不满足" in r.verdict


def test_plan_rejects_non_positive_frequency():
    r = S.audit_switch_plan(0.0)
    assert "无法核算" in r.verdict


def test_harmonic_detection_covers_aliasing():
    hits = S.harmonic_in_eeg_band(450.0, nominal_sps=500.0)
    freqs = [f for f, _ in hits]
    assert any(0 < f <= 50 for f in freqs), hits


def test_harmonic_detection_ignores_base_in_band_for_high_f0():
    assert S.harmonic_in_eeg_band(1000.0, nominal_sps=2000.0) == []


# --------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------
def test_report_contains_all_three_sections():
    j = S.measure_jitter(list(range(100)), list(range(100)))
    a = S.measure_alignment([0] * 10, [1] * 10, list(range(10)))
    s = S.measure_switch_rate([i * 0.001 for i in range(100)],
                              [i % 10 == 0 for i in range(100)])
    text = S.format_report(j, a, s)
    for key in ("H4 时间戳抖动", "H4 跨设备对齐", "A2 双波长切换"):
        assert key in text


def test_thresholds_are_single_source():
    """[规格] 合同阈值只在 sync_audit 定义一次。"""
    assert S.JITTER_LIMIT_US == 100.0
    assert S.ALIGN_LIMIT_MS == 1.0
    assert S.SWITCH_MIN_HZ == 100.0
    assert S.EEG_BAND_HZ == (0.0, 50.0)
    assert S.ALIAS_SPS == 500.0
