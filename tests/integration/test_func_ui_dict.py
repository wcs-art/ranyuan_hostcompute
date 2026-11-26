"""界面字典结构测试（frame_to_ui_dict 的输出形状）"""
import pytest

import contract


# --- S1-03 · ui_dict 血氧列表 ---
@pytest.mark.blackbox
def test_ui_dict_exposes_ten_channel_hemoglobin_lists():
    # S1-03：10 个 fNIRS 通道各一条曲线，血氧必须逐通道 10 个值，压成 1 个均值就画不出 10 条
    frame = contract.Frame(
        device_id=1,
        seq=1,
        t_device_ms=0,
        t_host_s=0.0,
        eeg_uv=[1.0, 2.0, 3.0, 4.0],
        hbo=[1.0] * 10,
        hbr=[2.0] * 10,
    )

    d = contract.frame_to_ui_dict(frame)

    assert len(d["hbo"]) == 10
    assert len(d["hbr"]) == 10
    assert d["hbo"] != d["hbr"]  # 两个独立字段，不能写成同一个列表
