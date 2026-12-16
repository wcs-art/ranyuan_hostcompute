from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ev1_paths import ev1_dirs

for directory in ev1_dirs():
    sys.path.insert(0, str(directory))

from power_calibration import fit_power_density_coefficients
import config_loader


def _rows():
    rows = []
    for slot in range(1, 11):
        for wave in (1, 2):
            dark = -slot * 3 - wave
            k = slot * 0.0001 + wave * 0.00003
            for corrected in (100, 250, 500, 1000):
                rows.append({"slot": slot, "wave": wave,
                             "raw": dark + corrected, "dark": dark,
                             "power_density_mw_cm2": corrected * k})
    return rows


def test_fit_recovers_all_20_known_slopes_and_dark_values():
    result = fit_power_density_coefficients(_rows())
    for slot in range(1, 11):
        for wave in (1, 2):
            assert result["k"][slot - 1][wave - 1] == pytest.approx(
                slot * 0.0001 + wave * 0.00003)
            assert result["dark"][slot - 1][wave - 1] == -slot * 3 - wave
    assert all(d["r2"] == pytest.approx(1.0) for d in result["diagnostics"])
    assert result["k_unit"] == "mW/cm^2/ADC_code"


def test_fit_rejects_missing_channel_and_insufficient_light_levels():
    with pytest.raises(ValueError, match="缺少 1 路"):
        fit_power_density_coefficients(_rows()[:-4])
    rows = _rows()
    rows = [r for r in rows if not (r["slot"] == 2 and r["wave"] == 1)]
    for corrected in (100, 200):
        dark = -7
        rows.append({"slot": 2, "wave": 1, "raw": dark + corrected,
                     "dark": dark, "power_density_mw_cm2": corrected * 0.00023})
    with pytest.raises(ValueError, match="至少要有 3 个不同"):
        fit_power_density_coefficients(rows)


@pytest.mark.parametrize("field,value,match", [
    ("raw", float("nan"), "NaN/Inf"),
    ("raw", -1000, "raw-dark 必须 > 0"),
    ("power_density_mw_cm2", 0, "功率密度必须 > 0"),
])
def test_fit_rejects_invalid_rows(field, value, match):
    rows = _rows()
    rows[0][field] = value
    with pytest.raises(ValueError, match=match):
        fit_power_density_coefficients(rows)


def test_partner_confirmation_can_enable_complete_per_channel_table(tmp_path, monkeypatch):
    import shutil

    cfg_path = tmp_path / "fnirs_calibration.json"
    shutil.copy(config_loader.CALIBRATION_FILE, cfg_path)
    monkeypatch.setattr(config_loader, "CALIBRATION_FILE", cfg_path)
    result = fit_power_density_coefficients(_rows())
    config_loader.save_per_channel(dark=result["dark"], k=result["k"],
                                   instrument="calibrated meter", operator="tester")
    cfg = config_loader.load_fnirs_calibration()
    values = {key: str(cfg["mbll"][key]) for key in config_loader.MBLL_KEYS}
    values.update({key: str(cfg["optical"][key]) for key in config_loader.DARK_KEYS})
    values.update(lux_per_lsb="", optical_confirmed=True, mbll_confirmed=False)
    saved = config_loader.save_coefficients(values)
    assert saved["optical"]["calibrated"] is True
    assert saved["optical"]["lux_per_lsb"] is None


def test_partner_confirmation_cannot_enable_missing_coefficient_table(tmp_path, monkeypatch):
    import shutil

    cfg_path = tmp_path / "fnirs_calibration.json"
    shutil.copy(config_loader.CALIBRATION_FILE, cfg_path)
    monkeypatch.setattr(config_loader, "CALIBRATION_FILE", cfg_path)
    cfg = config_loader.load_fnirs_calibration()
    values = {key: str(cfg["mbll"][key]) for key in config_loader.MBLL_KEYS}
    values.update({key: str(cfg["optical"][key]) for key in config_loader.DARK_KEYS})
    values.update(lux_per_lsb="", optical_confirmed=True, mbll_confirmed=False)
    with pytest.raises(ValueError, match="缺少完整的逐通道 dark/k 表"):
        config_loader.save_coefficients(values)
