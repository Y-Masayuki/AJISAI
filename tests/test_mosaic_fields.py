"""Mosaic field selection, pointings, combined gain solutions, image centre and per-field G1, without CASA."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from ajisai import core
from ajisai import solint as so
from ajisai.core import AJISAI, AJISAIConfig, GainCalConfig, ImagingConfig, SelfcalStep

ARC = math.pi / 180.0 / 3600.0
RA0, DEC0 = 4.18879, -0.523599


def _dir(dx_arcsec):
    return (RA0 + dx_arcsec * ARC / math.cos(DEC0), DEC0)


@pytest.fixture
def vis(tmp_path):
    p = tmp_path / "fake.ms"
    p.mkdir()
    return str(p)


class FakeTable:
    """casatools.table on a fake MS: FIELD NAME / PHASE_DIR and the main table's FIELD_ID."""

    def __init__(self, names, dirs, field_ids):
        self.names, self.dirs, self.field_ids = names, dirs, field_ids
        self.path = ""

    def __call__(self):
        return self

    def open(self, path, nomodify=True):
        self.path = path

    def close(self):
        pass

    def getcol(self, name):
        if self.path.endswith("/FIELD"):
            if name == "NAME":
                return np.array(self.names)
            if name == "PHASE_DIR":
                d = np.asarray(self.dirs, float).T          # (2, n)
                return d[:, None, :]                        # (2, 1, n)
        if name == "FIELD_ID":
            return np.asarray(self.field_ids)
        raise KeyError(name)

    def getcell(self, name, row):
        if self.path.endswith("/FIELD") and name == "PHASE_DIR":
            return np.asarray(self.dirs[row], float)[:, None]     # (2, 1)
        raise KeyError(name)


def _run(vis, monkeypatch, n_fields, offsets, field="*", gridder="mosaic", phase_shift=False):
    names = ["M"] * n_fields
    dirs = [_dir(o) for o in offsets]
    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=FakeTable(names, dirs, list(range(n_fields)) * 3)))
    cfg = AJISAIConfig(vis=vis, field=field, imaging=ImagingConfig(gridder=gridder), phase_shift=phase_shift,
                       verbose=False)
    aj = AJISAI(cfg)
    aj._validate_field()
    return aj


def test_the_pointings_are_grouped_by_position():
    assert core.mosaic_pointing_groups([_dir(0.0), _dir(0.5), _dir(12.0), _dir(24.0), _dir(12.9)]) == \
        [[0, 1], [2, 4], [3]]
    assert core.mosaic_pointing_groups([_dir(0.0), _dir(1.5)], 1.0) == [[0], [1]]
    assert core.mosaic_pointing_groups([]) == []
    assert core.MOSAIC_FIELDS == "*" and core.MOSAIC_POINTING_TOL_ARCSEC == 1.0
    assert core._is_mosaic_fields("*") and core._is_mosaic_fields(" * ")
    assert not core._is_mosaic_fields(None) and not core._is_mosaic_fields("0") and not core._is_mosaic_fields("M")


def test_star_selects_every_field_of_a_mosaic(vis, monkeypatch):
    aj = _run(vis, monkeypatch, 3, (0.0, 12.0, 24.0))
    assert aj._field_sel() == "" and aj._field_opt() is None and aj._field_int() is None
    assert aj._derived["resolved_field_ids"] == ["0", "1", "2"] and aj._several_fields()
    m = aj.justification["derived"]["mosaic"]
    assert m["fields"] == [0, 1, 2] and m["pointings"] == 3 and m["pointing_fields"] == [[0], [1], [2]]
    assert aj._combine_for_fields("scan") == "scan,field" and aj._combine_for_fields("") == "field"
    assert aj._combine_for_fields("scan,field") == "scan,field"
    # two fields at one position (a concat that kept them apart) need no mosaic gridder
    aj2 = _run(vis, monkeypatch, 2, (0.0, 0.3), gridder="standard")
    assert aj2._derived["mosaic"]["pointings"] == 1 and aj2._combine_for_fields("scan") == "scan,field"


def test_several_pointings_need_a_primary_beam_gridder_and_no_phase_shift(vis, monkeypatch):
    with pytest.raises(ValueError, match="gridder"):
        _run(vis, monkeypatch, 3, (0.0, 12.0, 24.0), gridder="standard")
    with pytest.raises(ValueError, match="phase shift"):
        _run(vis, monkeypatch, 2, (0.0, 0.3), gridder="standard", phase_shift=True)


def test_one_field_is_unchanged(vis, monkeypatch):
    """"*" on an MS of one field and an explicit field: the single-field path, nothing combined, nothing recorded."""
    for field in ("*", "0", None):
        aj = _run(vis, monkeypatch, 1, (0.0,), field=field, gridder="standard")
        assert aj._derived["resolved_field_id"] == "0" and aj._field_sel() == "0" and aj._field_int() == 0
        assert aj._derived["resolved_field_ids"] is None and not aj._several_fields()
        assert aj._combine_for_fields("scan") == "scan" and "mosaic" not in aj.justification["derived"]


def test_tclean_takes_the_image_centre_and_every_field(vis, monkeypatch):
    calls = []
    monkeypatch.setattr(core, "casatasks", SimpleNamespace(tclean=lambda **kw: calls.append(kw)))
    for centre in (None, "ICRS 16h00m00.0s -30d00m00.0s"):
        aj = AJISAI(AJISAIConfig(vis=vis, field="*", imaging=ImagingConfig(gridder="mosaic", phasecenter=centre)))
        aj._derived.update(imsize=[64, 64], cell="0.1arcsec", resolved_field_id="", scales=None)
        aj._tclean(vis, "img", niter=0, threshold_jy=0.0, dirty=True, check=False)
    assert "phasecenter" not in calls[0] and calls[1]["phasecenter"] == "ICRS 16h00m00.0s -30d00m00.0s"
    assert calls[1]["field"] == "" and calls[1]["gridder"] == "mosaic"
    assert ImagingConfig().phasecenter is None


def test_gaincal_combines_the_fields(vis, monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(core, "casatasks", SimpleNamespace(gaincal=lambda **kw: calls.append(kw)))
    step = SelfcalStep(label="p1", calmode="p", solint="inf")
    for ids, want in ((["0", "1", "2"], "scan,field"), (None, "scan")):
        aj = AJISAI(AJISAIConfig(vis=vis, field="*", gaincal=GainCalConfig(combine="scan")))
        aj._derived.update(resolved_field_ids=ids, antenna_names=["DA41"], refant_id=0)
        n, ok = aj._run_gaincal(vis, str(tmp_path / "none.g"), "inf", step, "", "DA41")
        assert (n, ok) == (0, False) and calls[-1]["combine"] == want and calls[-1]["field"] == ""


def _summary(n_int, fields, P_by_field):
    """A VisSummary of 4 antennas, one spw, ``n_int`` integrations of 6 s in one scan; integration k is on field
    fields[k]; every row's P is that of its field."""
    ants = [(a, b) for a in range(4) for b in range(a + 1, 4)]
    rows = [(k, a, b) for k in range(n_int) for a, b in ants]
    t = np.array([6.0 * k for k, _, _ in rows])
    f = np.array([fields[k] for k, _, _ in rows])
    P = np.array([P_by_field[fields[k]] for k, _, _ in rows])
    n = len(rows)
    return so.VisSummary(time=t, obs=np.zeros(n), scan=np.ones(n), spw=np.zeros(n), a1=[a for _, a, _ in rows],
                         a2=[b for _, _, b in rows], y=P.astype(complex), P=P, antenna_names=[f"A{i}" for i in range(4)],
                         field=f)


def _units_per_integration(vs):
    t = np.unique(vs.time)
    of_row = np.searchsorted(t, vs.time)
    return so.Units(of_row=of_row, time=t, obs=np.zeros(t.size, int), group=np.full(t.size, -1),
                    n_times=np.ones(t.size, int))


def test_g1_holds_for_every_field():
    """A pointing without emission fails G1 on its own intervals; intervals that combine every pointing pass."""
    vs = _summary(6, [0, 1, 2, 0, 1, 2], {0: 400.0, 1: 400.0, 2: 1.0})
    units = _units_per_integration(vs)
    snr = so.unit_snr(vs, units, np.ones(vs.n_rows))
    g = so.g1_gate(snr)
    pf = so.g1_per_field(vs, units, snr)
    assert g["pass"] and not pf["pass"] and pf["failing_fields"] == ["2"]
    assert pf["per_field"]["0"]["pass"] and pf["per_field"]["2"]["snr_median"] < so.G1_SNR_MIN
    assert "field(s) 2" in pf["reason"]
    one = so.Units(of_row=np.zeros(vs.n_rows, int), time=np.array([15.0]), obs=np.zeros(1, int),
                   group=np.full(1, -1), n_times=np.array([6]))
    pf1 = so.g1_per_field(vs, one, so.unit_snr(vs, one, np.ones(vs.n_rows)))
    assert pf1["pass"] and all(v["n_units"] == 1 for v in pf1["per_field"].values())
    # one field, or no field array: nothing per field
    vs1 = _summary(4, [0, 0, 0, 0], {0: 400.0})
    assert so.g1_per_field(vs1, _units_per_integration(vs1), np.ones((4, 4))) is None
    vs1.field = None
    assert so.g1_per_field(vs1, _units_per_integration(vs1), np.ones((4, 4))) is None
    with pytest.raises(ValueError):
        so.VisSummary(time=[0.0], obs=[0], scan=[1], spw=[0], a1=[0], a2=[1], y=[1.0], P=[1.0],
                      antenna_names=["A0", "A1"], field=[0, 1])


@pytest.mark.parametrize("requested,expected", [(None, "1"), ("second", "2"), ("*", "")])
def test_resolved_continuum_selection_reaches_tclean(vis, monkeypatch, requested, expected):
    """An empty FIELD row must not become the default target of the concat check."""
    import warnings
    calls = []
    table = FakeTable(["empty", "first", "second"], [(1., 0.), (1., 0.), (1., 0.)], [2, 1, 2])
    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=table))
    monkeypatch.setattr(core, "casatasks", SimpleNamespace(tclean=lambda **kw: calls.append(kw)))
    aj = AJISAI(AJISAIConfig(vis=vis, field=requested, verbose=False))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Multiple fields")
        aj._validate_field()
    aj._derived.update(imsize=[64, 64], cell="0.1arcsec", scales=None)
    aj._tclean(vis, "image", niter=0, threshold_jy=0., dirty=True, check=False)
    assert aj._field_sel() == expected == calls[0]["field"]
    assert calls[0].get("spw", "") == calls[0].get("observation", "") == ""
