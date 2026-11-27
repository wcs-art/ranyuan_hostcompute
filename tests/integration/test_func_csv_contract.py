"""CSV 导出的数据形状测试"""
import pytest

import contract


# --- S1-01 · 4 路脑电通道 ---
@pytest.mark.blackbox
def test_csv_header_has_four_eeg_channels():
    # S1-01：EV1 有 4 路 EEG，EV2 有 6 路
    # TODO(EV2): 期望值 4->6，函数名 four->six
    header = contract.csv_header()
    eeg_cols = [c for c in header if c.startswith("eeg") and c.endswith("_uv")]
    nums = sorted(int(c[3:-3]) for c in eeg_cols)

    assert len(eeg_cols) == 4
    assert nums == [1, 2, 3, 4]


# --- S1-02 · 20 列原始码值 ---
@pytest.mark.blackbox
@pytest.mark.parametrize("channel", range(1, 11))
@pytest.mark.parametrize("wavelength", (760, 850))
def test_csv_header_has_raw_column_for_each_wavelength(channel, wavelength):
    # S1-02：10 通道 × 760/850 双波长，20 个列名逐个在表头里
    assert f"fnirs{channel}_{wavelength}_raw" in contract.csv_header()


@pytest.mark.blackbox
def test_csv_header_has_exactly_twenty_raw_columns():
    # S1-02：恰好 20 列且不重复
    header = contract.csv_header()
    raw_cols = [c for c in header if c.startswith("fnirs") and c.endswith("_raw")]

    assert len(raw_cols) == 20
    assert len(set(raw_cols)) == 20


# --- S2-01 · 未标定值留空 ---
@pytest.mark.greybox
def test_unset_intensity_is_empty_string():
    # S2-01：未标定量写空串不写 0，且EEG列值不受其影响
    header = contract.csv_header()
    frame = contract.Frame(device_id=1, seq=1, t_device_ms=0, t_host_s=0.0, eeg_uv=[1.0, 2.0, 3.0, 4.0])
    intensity_idx = [header.index(f"fnirs{c}_{w}_intensity") for c in range(1, 11) for w in (760, 850)]

    row = contract.frame_to_row(frame)

    assert len(row) == len(header)
    assert {row[i] for i in intensity_idx} == {""}
    assert [row[header.index(f"eeg{i}_uv")] for i in range(1, 5)] == [1.0, 2.0, 3.0, 4.0]



