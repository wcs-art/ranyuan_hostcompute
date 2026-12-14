"""S4「界面显示 10 个 fNIRS 通道与光源/探测器位置的映射图」回归。

合同原文（V00R05 §2.5.1 S4）：界面显示 10 个 fNIRS 通道与光源/探测器位置的
映射图（甲方提供布局坐标表）。

甲方坐标表（Q8）目前还没给，所以这里测两件事：
  1. 没坐标时**不许画假布局**，只显示"待甲方坐标"并把 CHi=源1-探i 的口径列出来；
  2. 坐标给了以后能真的画出 1 光源 + 10 探测器 + 10 条源-探连线，并算出距离。
第 2 条用临时坐标文件驱动真实渲染路径（不是同义反复：坐标是外部输入）。
"""
from __future__ import annotations

import json
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtWidgets = pytest.importorskip("PyQt5.QtWidgets")
pytest.importorskip("pyqtgraph")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def panel(app):
    from panels import FnirsMapPanel
    w = FnirsMapPanel()
    yield w
    w.close()


def _write_probe(path, confirmed=True, source=(0.0, 0.0, 12.0), dets=None):
    dets = dets or [[x * 30.0, y * 30.0, 0.0] for y in range(2) for x in range(5)]
    data = {
        "_说明": ["临时测试坐标"],
        "schema_version": 1,
        "probe": {
            "confirmed": confirmed,
            "status": "confirmed" if confirmed else "pending_s4_layout",
            "source": "单元测试临时坐标",
            "coordinate_system": "mm",
            "sourcePos3D": [list(source)],
            "detectorPos3D": [list(d) for d in dets],
        },
    }
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def test_without_formal_coordinates_it_draws_preview_marked_not_for_acceptance(panel, monkeypatch):
    """[规格] 正式坐标未冻结时，用甲方示意图 XZ 估算布局，但必须标"非验收"。

    2026-12-11 语义变更（依据：用户要求"界面显示 10 通道与源探位置映射图，
    甲方提供布局坐标表"可做）；旧测试钉的是"一律不画"，现改为：
    画可以，但只能用甲方图估读且显著标注，不能冒充验收坐标/3D 距离。
    """
    import pathlib
    import tempfile
    import config_loader

    tmp = _write_probe(pathlib.Path(tempfile.mkdtemp()) / "probe.json", confirmed=False)
    monkeypatch.setattr(config_loader, "PROBE_FILE", pathlib.Path(tmp))

    panel.refresh()
    assert "示意布局" in panel.lbl_state.text()
    assert "非甲方冻结坐标" in panel.lbl_state.text()
    assert "不可用于核硬件" in panel.lbl_state.text()
    # 4 光源 + 4 探测器 + 10 配对连线 = 18 个图元（文字标注不计入）
    assert len(panel.plot.listDataItems()) == 18
    assert panel.tbl.rowCount() == 10
    # 配对表按甲方时序图，不是旧的 S1-D1..D10
    assert [panel.tbl.item(0, c).text() for c in range(3)] == ["CH1", "S1", "D1"]
    assert [panel.tbl.item(9, c).text() for c in range(3)] == ["CH10", "S4", "D4"]
    assert panel.tbl.item(0, 3).text() != "—", "示意布局要给出 X-Z 投影距离"


def test_without_any_layout_file_it_refuses_to_draw(panel, monkeypatch):
    """[规格] 正式坐标和示意布局都没有时，仍不画任何假布局。"""
    import pathlib
    import tempfile
    import config_loader

    d = pathlib.Path(tempfile.mkdtemp())
    tmp = _write_probe(d / "probe.json", confirmed=False)
    monkeypatch.setattr(config_loader, "PROBE_FILE", pathlib.Path(tmp))
    monkeypatch.setattr(config_loader, "PREVIEW_FILE", d / "no_preview.json")

    panel.refresh()
    assert "待甲方 S4 布局坐标表" in panel.lbl_state.text()
    assert len(panel.plot.listDataItems()) == 0
    assert panel.tbl.item(0, 3).text() == "—"


def test_confirmed_coordinates_draw_one_source_ten_detectors(panel, monkeypatch):
    """[规格] 有坐标就画真布局：1 光源 + 10 探测器 + 10 条源-探连线。"""
    import pathlib
    import tempfile
    import config_loader

    tmp = _write_probe(pathlib.Path(tempfile.mkdtemp()) / "probe.json")
    monkeypatch.setattr(config_loader, "PROBE_FILE", pathlib.Path(tmp))

    panel.refresh()
    # 10 条虚线 + 10 个探测器 + 1 个光源 = 21 个图元
    assert len(panel.plot.listDataItems()) == 21
    assert panel.tbl.item(0, 3).text() == "12.0", "光源在 (0,0,12)，探测器 CH1 在 (0,0,0)"
    assert panel.tbl.rowCount() == 10
    assert "共 1 光源 + 10 探测器" in panel.lbl_state.text()


def test_invalid_coordinates_are_reported_not_drawn(panel, monkeypatch):
    """[规格] 坐标填错（全零）要报错并保留现场能看懂的原文。"""
    import pathlib
    import tempfile
    import config_loader

    tmp = _write_probe(pathlib.Path(tempfile.mkdtemp()) / "probe.json",
                       source=(0.0, 0.0, 0.0),
                       dets=[[0.0, 0.0, 0.0] for _ in range(10)])
    monkeypatch.setattr(config_loader, "PROBE_FILE", pathlib.Path(tmp))

    panel.refresh()
    assert "坐标表填写有误" in panel.lbl_state.text()
    assert len(panel.plot.listDataItems()) == 0


def test_quality_column_follows_monitor(panel, monkeypatch):
    """[规格] 映射图要能同时看出"这对源探是哪个通道"和"它现在好不好"。"""
    import pathlib
    import tempfile
    import config_loader

    tmp = _write_probe(pathlib.Path(tempfile.mkdtemp()) / "probe.json")
    monkeypatch.setattr(config_loader, "PROBE_FILE", pathlib.Path(tmp))
    panel.refresh()

    panel.set_quality(["正常"] * 9 + ["饱和"])
    assert panel.tbl.item(9, 4).text() == "饱和"
    assert panel.tbl.item(0, 4).text() == "正常"
