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
    assert set(fields) == set(config_loader.MBLL_KEYS) | set(config_loader.DARK_KEYS) | {"lux_per_lsb"}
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
    # 没有完整逐通道 dark/k 表时，不勾选甲方确认。
    cks["optical"].setChecked(False)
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


def test_dialog_shows_dpf_formula_from_config(app, isolated_cfg):
    """[规格] 用户打开「光学系数设置」必须能看到公式、系数、出处与启用状态。"""
    w = monitor_14ch.Monitor14()
    dlg, fields, cks = w._optical_config_dialog()
    cfg = config_loader.load_fnirs_calibration()
    info = dlg.findChild(QtWidgets.QLabel, "dpf_model_info")
    assert info is not None, "界面里没有 DPF 公式信息区"
    text = info.text()
    # 界面把公式在运算符处折成两行以便排版；还原后必须与配置里的公式逐字一致。
    assert cfg["dpf_model"]["formula"] in text.replace("\n         ", " ")
    for token in ("223.3", "A^0.8493", "5.723e-7", "0.001245", "0.9025"):
        assert token in text
    assert "0.8493" in text and "出处：" in text
    assert "未启用" in text and "年龄未录入" in text
    assert cfg["dpf_model"]["source"] in info.toolTip(), "完整出处要能悬停查看"
    # 展示控件不许混进 fields：保存时会把 fields 里的文本当数值写坏配置。
    assert set(fields) == set(config_loader.MBLL_KEYS) | set(config_loader.DARK_KEYS) | {"lux_per_lsb"}
    dlg.close()


def test_formula_button_fills_dpf_and_leaves_trace(app, isolated_cfg):
    """[E2 离屏] 显式填年龄→按公式填入 DPF→点 OK 才落盘，且留来源痕迹。"""
    w = monitor_14ch.Monitor14()
    dlg, fields, cks = w._optical_config_dialog()
    age = dlg.findChild(QtWidgets.QLineEdit, "dpf_age_edit")
    btn = dlg.findChild(QtWidgets.QPushButton, "dpf_apply_formula_btn")
    assert age is not None and btn is not None
    age.setText("25")
    btn.click()
    assert float(fields["dpf_760"].text()) == pytest.approx(6.1516, abs=1e-3)
    assert float(fields["dpf_850"].text()) == pytest.approx(5.0894, abs=1e-3)
    trace = dlg._dpf_formula_trace
    assert trace["age_years"] == 25.0
    assert trace["wavelengths_nm"] == [760.0, 850.0]

    cfg = w._save_optical_config(fields, cks, trace)
    mb = cfg["mbll"]
    assert mb["dpf_760"] == pytest.approx(6.1516, abs=1e-3)
    assert "Scholkmann" in mb["dpf_source"]
    assert mb["dpf_age_years"] == 25.0
    assert mb["dpf_wavelengths_nm"] == [760.0, 850.0]
    assert mb["status"] != "confirmed_by_partner", "公式标定不等于甲方确认"
    # 年龄是受试者个体参数，绝不写进设备级配置。
    assert cfg["dpf_model"]["age_years"] is None
    assert derive.default_params().dpf_760 == pytest.approx(6.1516, abs=1e-3)
    on_disk = json.loads(isolated_cfg.read_text(encoding="utf-8"))
    assert on_disk["mbll"]["dpf_source"] == mb["dpf_source"]
    dlg.close()


def test_formula_button_without_age_shows_error(app, isolated_cfg, monkeypatch):
    """[规格] 缺年龄必须可见报错，不改 DPF 输入框、不产生留痕。"""
    w = monitor_14ch.Monitor14()
    dlg, fields, cks = w._optical_config_dialog()
    before = (fields["dpf_760"].text(), fields["dpf_850"].text())
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *a, **k: warnings.append(a[2] if len(a) > 2 else ""))
    dlg.findChild(QtWidgets.QLineEdit, "dpf_age_edit").setText("")
    dlg.findChild(QtWidgets.QPushButton, "dpf_apply_formula_btn").click()
    assert warnings, "缺年龄必须弹出可见错误"
    assert (fields["dpf_760"].text(), fields["dpf_850"].text()) == before
    assert dlg._dpf_formula_trace is None
    res = dlg.findChild(QtWidgets.QLabel, "dpf_formula_result")
    assert "计算失败" in res.text()
    dlg.close()


def test_missing_dpf_model_is_shown_not_silent(app, isolated_cfg):
    """[规格] 公式段读不到要显示原因，不能让整个配置对话框静默退化。"""
    cfg = json.loads(isolated_cfg.read_text(encoding="utf-8"))
    cfg.pop("dpf_model")
    isolated_cfg.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    w = monitor_14ch.Monitor14()
    dlg, fields, cks = w._optical_config_dialog()   # 不许抛异常
    err = dlg.findChild(QtWidgets.QLabel, "dpf_model_error")
    assert err is not None and "dpf_model" in err.text()
    dlg.close()
