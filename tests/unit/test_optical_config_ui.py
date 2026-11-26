"""S1/S2 光学系数配置接口：界面填值 → 唯一 JSON → 进程内生效。

[E1 本机自测] 下面所有数值都是自造的，只验证"填了能写、写了能生效、非法值报错"
这条机制；不代表甲方已确认这些系数。真机与甲方确认状态不在本测试范围。
"""
from __future__ import annotations

import json
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtWidgets = pytest.importorskip("PyQt5.QtWidgets")
pytest.importorskip("pyqtgraph")

import config_loader  # noqa: E402
import derive  # noqa: E402
import monitor_14ch  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def isolated_cfg(tmp_path, monkeypatch):
    """把配置指向临时副本，测试后恢复仓库配置与 derive 全局参数。"""
    import copy
    original_path = config_loader.CALIBRATION_FILE
    cfg = copy.deepcopy(config_loader.load_fnirs_calibration())
    target = tmp_path / "fnirs_calibration.json"
    target.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(config_loader, "CALIBRATION_FILE", target)
    try:
        yield target
    finally:
        monkeypatch.setattr(config_loader, "CALIBRATION_FILE", original_path)
        derive.reload_params()  # 恢复本进程默认系数，避免污染其他测试


def _fields(fields, cks):
    """用自造数值填写界面字段（不是甲方确认值）。"""
    values = {
        "lux_per_lsb": "2.5",
        "e_hbo_760": "1.7",
        "e_hbr_760": "3.9",
        "e_hbo_850": "2.6",
        "e_hbr_850": "1.8",
        "dpf_760": "7.25",
        "dpf_850": "6.5",
        "src_det_cm": "3.2",
    }
    for k, v in values.items():
        fields[k].setText(v)
    cks["optical"].setChecked(True)
    cks["mbll"].setChecked(True)
    return values


def test_ui_has_optical_config_entry(app, isolated_cfg):
    """[规格 S1] 系统里必须能填写 DPF/消光系数，而不是改代码。"""
    w = monitor_14ch.Monitor14()
    assert hasattr(w, "btn_optical_cfg") and w.btn_optical_cfg.isVisibleTo(w)
    dlg, fields, cks = w._optical_config_dialog()
    # 从配置单一事实源派生期望字段：MBLL 里新增任何系数而界面没接上，这里立刻 FAIL。
    assert set(fields) == set(config_loader.MBLL_KEYS) | {"lux_per_lsb"}
    cfg = config_loader.load_fnirs_calibration()
    assert float(fields["dpf_760"].text()) == cfg["mbll"]["dpf_760"]
    dlg.close()


def test_saved_coefficients_take_effect_in_process(app, isolated_cfg):
    """[规格 S1/S2] 保存后 JSON 与进程内默认系数同时更新，不需重启。"""
    w = monitor_14ch.Monitor14()
    _, fields, cks = w._optical_config_dialog()
    values = _fields(fields, cks)
    cfg = w._save_optical_config(fields, cks)

    for k, v in values.items():
        if k == "lux_per_lsb":
            assert cfg["optical"][k] == float(v)
        else:
            assert float(cfg["mbll"][k]) == float(v)
    assert cfg["mbll"]["dpf_760"] == 7.25
    assert cfg["mbll"]["status"] == "confirmed_by_partner"
    assert cfg["optical"]["status"] == "confirmed_by_partner"

    on_disk = json.loads(isolated_cfg.read_text(encoding="utf-8"))
    assert on_disk == cfg, "界面保存的结果与磁盘配置不一致"

    p = derive.default_params()
    assert p.dpf_760 == 7.25 and p.e_hbo_760 == 1.7
    assert w.lux_per_lsb == 2.5 and w.optical_calibrated is True


def test_blank_lux_stays_uncalibrated(app, isolated_cfg):
    """未填写定标系数就是未标定，不能用占位值冒充已确认。"""
    w = monitor_14ch.Monitor14()
    _, fields, cks = w._optical_config_dialog()
    _fields(fields, cks)
    fields["lux_per_lsb"].setText("")
    cfg = w._save_optical_config(fields, cks)
    assert cfg["optical"]["lux_per_lsb"] is None
    assert cfg["optical"]["calibrated"] is False
    assert cfg["optical"]["status"] == "pending_partner_confirmation"
    assert w.optical_calibrated is False
    assert derive.default_params().optical_calibrated is False


def test_invalid_coefficient_is_visible_not_silently_dropped(app, isolated_cfg):
    """失败必须可见：非正数/非数字直接抛错，不写配置。"""
    w = monitor_14ch.Monitor14()
    _, fields, cks = w._optical_config_dialog()
    _fields(fields, cks)
    before = isolated_cfg.read_text(encoding="utf-8")
    fields["dpf_760"].setText("0")
    with pytest.raises(ValueError, match="dpf_760"):
        w._save_optical_config(fields, cks)
    assert isolated_cfg.read_text(encoding="utf-8") == before, "非法值不得落盘"
