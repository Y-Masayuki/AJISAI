"""Pure regression tests for calibration, imaging and visibility weights."""
from __future__ import annotations

import math

import numpy as np
import pytest

from ajisai import AJISAI, AJISAIConfig, GainCalConfig
from ajisai import core, solint as so
from tests.test_spw_modes import simulate, _stage1


# Acceptance with nonfinite uncertainty

def test_stage1_with_a_non_finite_sigma_is_not_applied_and_says_so():
    for bad in (float("nan"), float("inf"), float("-inf")):
        d = so.acceptance(1, 0.5, bad)
        assert d["accept"] is False and d["sigma_unusable"] is True
        assert "no usable sigma" in d["reason"]
    d = so.acceptance(1, -0.1, 0.0)           # a finite sigma (even 0) keeps the -2 sigma rule
    assert d["accept"] is False and d["sigma_unusable"] is False
    assert so.acceptance(1, 0.0, 0.0)["accept"] is True
    assert so.acceptance(1, -1.0, 1.0)["accept"] is True and so.acceptance(1, -2.5, 1.0)["accept"] is False


def test_later_stage_with_a_non_finite_sigma_is_recorded_as_unusable():
    d = so.acceptance(2, 0.5, float("nan"))
    assert d["accept"] is False and d["sigma_unusable"] is True
    assert so.acceptance(2, 0.5, 0.01)["accept"] is True


# Stage record schema

def test_stage_record_has_no_spw_combine_block_but_has_sigma_unusable():
    vs, _ = simulate(seed=3)
    geom = so.geometry(vs)
    s_rows = so._s_rows(vs, so.noise_scale(vs, geom))
    eb, d1, vs1 = _stage1(vs, geom, s_rows)
    chain = [so.StageSolve(1, eb, vs, s_rows, 0.0, combine_spw="spw")]
    rec = so.evaluate_stage(2, vs1, chain, geom, combine_spw="all", spw_modes=("bb", "spw"))
    assert "spw_combine" not in rec
    assert rec["sigma_unusable"] is False


# Removal records

def test_safe_rmtree_path_records_path_size_and_reason(tmp_path):
    d = tmp_path / "work" / "stage.tmp.ms"
    d.mkdir(parents=True)
    (d / "a").write_bytes(b"x" * 1000)
    (d / "sub").mkdir()
    (d / "sub" / "b").write_bytes(b"y" * 234)
    f = tmp_path / "work" / "t.tab"
    f.write_bytes(b"z" * 7)
    n0 = len(core._DELETIONS)
    core._safe_rmtree_path(d, "applycal receptacle")
    core._safe_rmtree_path(f)
    core._safe_rmtree_path(tmp_path / "work" / "does_not_exist")       # nothing removed, nothing recorded
    new = core._DELETIONS[n0:]
    assert not d.exists() and not f.exists()
    assert [e["path"] for e in new] == [str(d.resolve()), str(f.resolve())]
    assert new[0]["bytes"] == 1234 and new[0]["reason"] == "applycal receptacle"
    assert new[1]["bytes"] == 7 and new[1]["reason"] == core._DEFAULT_DELETE_REASON


# Plotting and visibility weights

def test_refant_distance_is_three_dimensional():
    # ALMA latitude -23.02, longitude -67.76: unit vectors east, north, up in ITRF
    lat, lon = math.radians(-23.0229), math.radians(-67.7552)
    e = np.array([-math.sin(lon), math.cos(lon), 0.0])
    n = np.array([-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)])
    centre0 = np.array([2225061.0, -5440057.0, -2481681.0])
    pos = np.array([centre0, centre0 + 2000.0 * n, centre0 - 2000.0 * n, centre0 + 1000.0 * e, centre0 - 1000.0 * e])
    c, d = core.refant_geometry(pos)
    assert np.allclose(c, centre0)
    # 2 km due north was 0.78 km in the ITRF X-Y plane; it is 2 km now
    assert d[1] == pytest.approx(2000.0) and d[2] == pytest.approx(2000.0) and d[3] == pytest.approx(1000.0)
    assert int(np.argmin(d)) == 0 and d[1] > d[3]


def test_refant_centre_ignores_antennas_without_data():
    pos = np.array([[0.0, 0, 0], [10.0, 0, 0], [20.0, 0, 0], [1000.0, 0, 0]])
    c_all, _ = core.refant_geometry(pos)
    c, d = core.refant_geometry(pos, present=[True, True, True, False])
    assert c_all[0] == pytest.approx(257.5) and c[0] == pytest.approx(10.0)
    assert int(np.argmin(d[:3])) == 1
    c_none, _ = core.refant_geometry(pos, present=[False] * 4)      # no antenna with data: all of them
    assert c_none[0] == pytest.approx(257.5)


def test_select_refant_uses_the_centroid_of_the_antennas_with_data(monkeypatch):
    pos = {"A": np.array([0.0, 0, 0]), "B": np.array([10.0, 0, 0]), "C": np.array([20.0, 0, 0]),
           "D": np.array([1000.0, 0, 0])}
    monkeypatch.setattr(core, "_require_casa", lambda: None)
    monkeypatch.setattr(core, "get_antenna_rows", lambda vis: (list(pos), list("PQRS"), list(pos.values())))
    monkeypatch.setattr(core, "get_antenna_ids_with_rows", lambda vis: {0, 1, 2})
    r = core.select_refant("x.ms", strategy="geometric_center")
    assert r["refant"] == "B" and r["antenna_has_data"] == [True, True, True, False]
    assert r["antenna_dist_from_center"][3] is None and r["center_xyz"][0] == pytest.approx(10.0)
    monkeypatch.setattr(core, "get_antenna_flag_counts", lambda vis, field=None: [(2, 0), (2, 1), (2, 0), (0, 0)])
    r = core.select_refant("x.ms", strategy="hybrid")
    assert r["refant_id"] == r["chosen_index"] == 0
    assert r["antenna_names"] == list("ABCD")
    assert r["antenna_flag_frac"] == [0., .5, 0., 1.]
    assert r["antenna_dist_from_center"] == [10., 0., 10., None]
    assert r["refant"] in ("A", "C")                   # B is flagged; D has no data and is never chosen


# Imaging and calibration configuration

class _Tasks:
    def __init__(self):
        self.calls = []

    def applycal(self, **kw):
        self.calls.append(kw)


def test_per_spw_table_is_applied_with_the_identity_map_not_the_configured_one(monkeypatch, tmp_path):
    vis = tmp_path / "i.ms"
    vis.mkdir()
    aj = AJISAI(AJISAIConfig(vis=str(vis), gaincal=GainCalConfig(spwmap=(0, 0, 0, 0)), verbose=False))
    tasks = _Tasks()
    monkeypatch.setattr(core, "casatasks", tasks)
    aj._applycal_tables("x.ms", [("t1", None), ("t2", {"global": [0, 0, 2, 2], "per_observation": {}})])
    assert tasks.calls[0]["spwmap"] == [[], [0, 0, 2, 2]]
    tasks.calls.clear()
    aj._applycal_tables("x.ms", [("t1", None), ("t2", {"global": None, "per_observation": {0: [0, 0, 2, 2]}})])
    assert tasks.calls[0]["spwmap"] == [[], [0, 0, 2, 2]]
