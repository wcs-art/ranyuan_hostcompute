"""CSV 导出的数据形状测试"""
import pytest

import contract


@pytest.mark.blackbox
def test_csv_header_has_four_eeg_channels():
    # S1：EV1 有4路 EEG，EV2 有6路 EEG
    # TODO(EV2): 期望值 4->6，函数名 four->six
    header = contract.csv_header()
    eeg_cols = [c for c in header if c.startswith("eeg") and c.endswith("_uv")]

    assert len(eeg_cols) == 4


@pytest.mark.blackbox
@pytest.mark.parametrize("channel", range(1, 11))
@pytest.mark.parametrize("wavelength", (760, 850))
def test_csv_header_has_raw_column_for_each_wavelength(channel, wavelength):
    # S1：10 个 fNIRS 通道，每个都要有 760/850 两个波长的字段列
    assert f"fnirs{channel}_{wavelength}_raw" in contract.csv_header()


@pytest.mark.greybox
def test_unset_intensity_is_empty_string():
    # S2：未标定量写空字符串而不写 0->区分出空和零
    header = contract.csv_header()
    frame = contract.Frame(device_id=1, seq=1, t_device_ms=0, t_host_s=0.0, eeg_uv=[1.0, 2.0, 3.0, 4.0])

    row = contract.frame_to_row(frame)

    assert len(row) == len(header)
    assert row[header.index("fnirs1_760_intensity")] == ""
    assert row[header.index("fnirs10_850_intensity")] == ""
    assert row[header.index("eeg1_uv")] == 1.0
