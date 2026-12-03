# -*- coding: utf-8 -*-
"""MBLL 矩阵预计算：数值等价、缓存生效、缓存不被外部改动污染。

期望值来源：
  [规格] 修正 Beer-Lambert 的 Cramer 解，测试里用**独立手写公式**复算，
         不调用被测实现生成期望值（避免同义反复）。
  [现状] 缓存命中数等工程行为，记录当前实现的事实。
证据等级：E1（本机纯函数自测，自造 OD 数据），非真机。
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import derive


def _hand_mbll(p, od760, od850):
    """独立手写 Cramer 解；不调用 mbll_batch / build_mbll_matrix。"""
    E = np.array([[p.e_hbo_760, p.e_hbr_760],
                  [p.e_hbo_850, p.e_hbr_850]], dtype=float)
    b0 = od760 / (p.dpf_760 * p.src_det_cm)
    b1 = od850 / (p.dpf_850 * p.src_det_cm)
    det = E[0, 0] * E[1, 1] - E[0, 1] * E[1, 0]
    hbo = (E[1, 1] * b0 - E[0, 1] * b1) / det
    hbr = (-E[1, 0] * b0 + E[0, 0] * b1) / det
    return hbo, hbr


def test_precomputed_matches_hand_cramer():
    """[规格] 预计算后的结果必须与逐帧 Cramer 解一致（含负 OD / 零 OD）。"""
    p = derive.default_params()
    od760 = np.array([0.01, 0.02, -0.03, 0.0, 0.15])
    od850 = np.array([0.02, -0.01, 0.05, 0.0, 0.07])
    res = derive.mbll_batch(od760, od850, p)
    hbo, hbr = _hand_mbll(p, od760, od850)
    assert np.allclose(res.hbo_mM, hbo, rtol=1e-12, atol=1e-15)
    assert np.allclose(res.hbr_mM, hbr, rtol=1e-12, atol=1e-15)
    assert res.n_singular == 0


def test_matrix_built_once_per_coeff_set():
    """[现状] 同一组系数复用同一份预计算矩阵，不重建。"""
    p = derive.default_params()
    derive._matrix_for.cache_clear()
    M1 = derive._matrix_for(p)
    M2 = derive._matrix_for(p)
    assert M1 is M2
    info = derive._matrix_for.cache_info()
    assert info.hits == 1 and info.misses == 1


def test_frame_loop_does_not_rebuild_matrix():
    """[规格] 运行期每帧调用 mbll_batch，E/dp/det 只构建一次。"""
    p = derive.default_params()
    derive._matrix_for.cache_clear()
    od760 = np.linspace(0.0, 0.1, 10)
    od850 = np.linspace(0.05, 0.15, 10)
    for i in range(50):
        derive.mbll_batch(od760 + i * 1e-4, od850 + i * 1e-4, p)
    info = derive._matrix_for.cache_info()
    assert info.misses == 1, f"50 帧内重建了 {info.misses} 次矩阵"
    assert info.hits == 49


def test_changed_coeffs_rebuild_matrix():
    """[规格] 配置改了 DPF 必须生成新矩阵，不能拿旧缓存算错值。"""
    p = derive.default_params()
    derive._matrix_for.cache_clear()
    M1 = derive._matrix_for(p)
    p2 = replace(p, dpf_850=4.0)
    M2 = derive._matrix_for(p2)
    assert M1 is not M2
    assert M1.path_cm[1] != pytest.approx(M2.path_cm[1])
    res = derive.mbll_batch(np.array([0.01]), np.array([0.02]), p2)
    hbo, hbr = _hand_mbll(p2, np.array([0.01]), np.array([0.02]))
    assert res.hbo_mM[0] == pytest.approx(hbo[0], rel=1e-12)
    assert res.hbr_mM[0] == pytest.approx(hbr[0], rel=1e-12)


def test_singular_matrix_returns_nan_via_precompute():
    """[规格] 两波长消光行相同 -> 奇异标记 + 全 NaN + 计数，不抛异常。"""
    p = derive.default_params()
    bad = replace(p, e_hbo_850=p.e_hbo_760, e_hbr_850=p.e_hbr_760)
    assert derive._matrix_for(bad).singular is True
    res = derive.mbll_batch(np.array([0.01, 0.02]),
                            np.array([0.02, 0.03]), bad)
    assert np.all(np.isnan(res.hbo_mM)) and np.all(np.isnan(res.hbr_mM))
    assert res.n_singular == 2 and res.n_total == 2


def test_extinction_matrix_returns_copy_not_cache():
    """[现状] 对外返回副本；调用方改动不能污染预计算缓存。"""
    p = derive.default_params()
    a = derive.extinction_matrix(p)
    original = a.copy()
    a[0, 0] = 999.0
    assert np.allclose(derive.extinction_matrix(p), original)
    assert derive.extinction_matrix(p).flags.writeable


def test_mbll_matrix_fields_consistent():
    """[规格] 预计算对象里的 E / dp / det 与公开查询函数同源。"""
    p = derive.default_params()
    M = derive.build_mbll_matrix(p)
    assert np.allclose(M.extinction, derive.extinction_matrix(p))
    assert np.allclose(M.path_cm, derive.differential_path_cm(p))
    assert M.det == pytest.approx(float(np.linalg.det(M.extinction)))
    assert M.singular is False
