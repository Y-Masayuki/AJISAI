"""
gaincal rows of a solution over short scans spread over an hour. Marked ``casa``.

The source is fainter on the baselines of the later scans, in the data and in the model, so gaincal weights those scans
down and writes the solution far from the mean time of the data. The row must still reach its predicted solution, for the G1 gate and for the table
of the maximum-likelihood solver.
"""
from __future__ import annotations

import types
import warnings

import numpy as np
import pytest

from tests.test_casa_mlphase import _copy_model, _gaincal

pytestmark = pytest.mark.casa

INT_S = 6.0


@pytest.fixture(scope="module")
def scattered(tmp_path_factory):
    import casatools
    from ajisai import solint as so
    from ajisai.ms_utils import read_vis_summary
    from tests.casa_sim import simulate_ms

    work = tmp_path_factory.mktemp("ajisai_time_match")
    kw = dict(nchan=(8, 8), chan_mhz=(62.5, 62.5), freq_ghz=(230.0, 245.0), scans=11, scan_s=30.0, int_s=INT_S,
              gap_s=330.0, seed=4, shared_scans=True)
    true_ms = simulate_ms(str(work / "true.ms"), noise="1e-6Jy", phase_rms_deg=0.0, **kw)
    ms = simulate_ms(str(work / "obs.ms"), noise="10mJy", phase_rms_deg=5.0, **kw)
    _copy_model(true_ms, ms)
    tb = casatools.table()
    tb.open(ms, nomodify=False)
    try:
        t = tb.getcol("TIME")
        for col in ("DATA", "MODEL_DATA"):
            tb.putcol(col, tb.getcol(col) * np.where(t > t.min() + 1500.0, 0.25, 1.0))
    finally:
        tb.close()
    vs = read_vis_summary(ms, None, band_halves=True)
    geom = so.geometry(vs)
    cand = next(c for c in so.geometry_candidates(geom) if c["kind"] == "eb")
    return {"work": work, "ms": ms, "vs": vs, "geom": geom, "cand": cand,
            "s_rows": so._s_rows(vs, so.noise_scale(vs, geom))}


def _columns(tab):
    import casatools
    tb = casatools.table()
    tb.open(tab)
    try:
        return [tb.getcol(c) for c in ("TIME", "OBSERVATION_ID", "SPECTRAL_WINDOW_ID", "ANTENNA1")]
    finally:
        tb.close()


def test_the_rows_of_a_long_solution_are_matched(scattered):
    from ajisai import mlphase as ml
    from ajisai import solint as so
    s = scattered
    vs, geom = s["vs"], s["geom"]
    tab = _gaincal(s["ms"], str(s["work"] / "eb.T"), s["cand"], vs.antenna_names[0], vs)
    t, o, w, a = _columns(tab)
    units = so.solution_units(vs, geom, s["cand"], "all")
    assert units.time.size == 1
    _, ok, dt = ml.match_rows(units, geom.int_time, t, o, w, a, vs.n_ant)
    assert dt.max() > 0.5 * INT_S * units.n_times[0] and not ok.all()      # the nearest time alone loses the rows
    j, ok, _ = ml.match_rows(units, geom.int_time, t, o, w, a, vs.n_ant, spws_of_unit=ml.unit_spws(vs, units),
                             coverage=ml.unit_coverage(vs, units)[:2])
    assert ok.all() and not j.any()
    res = so.caltable_gate(so.gate_table(vs, geom, s["cand"], s["s_rows"], "all"), t, o, w, a)
    assert res["unmatched"] == 0


def test_the_ml_table_of_a_long_solution_passes_its_checks(scattered):
    from ajisai import core
    from ajisai import mlphase as ml
    s = scattered
    vs = s["vs"]
    sol = ml.solve_candidate(vs, s["geom"], s["cand"], "all", s["s_rows"], 0, 4)
    tab = _gaincal(s["ms"], str(s["work"] / "ml.T"), s["cand"], vs.antenna_names[0], vs)
    chk = core.write_ml_caltable(tab, vs, sol, "all", s["geom"].int_time, 0)
    assert chk["unmatched_rows"] == 0 and chk["units_without_row"] == 0
    assert chk["pass"], chk


def test_the_gate_warns_about_rows_it_cannot_judge(scattered):
    """A table of another time: G1 is not applied, and the user is told which observation and how many rows."""
    import casatools
    from ajisai import core
    s = scattered
    vs = s["vs"]
    aj = types.SimpleNamespace(_sc={"combine_spw": "all", "geom": s["geom"]},
                               cfg=types.SimpleNamespace(gaincal=types.SimpleNamespace(applymode="calonly")))
    tab = _gaincal(s["ms"], str(s["work"] / "gate.T"), s["cand"], vs.antenna_names[0], vs)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rec = core.AJISAI._gate_caltable(aj, tab, vs, s["cand"], s["s_rows"])
    assert rec["unmatched"] == 0 and rec["unmatched_per_observation"] == {}
    tb = casatools.table()
    tb.open(tab, nomodify=False)
    try:
        tb.putcol("TIME", tb.getcol("TIME") + 7200.0)
        n = tb.nrows()
        kept = int((~tb.getcol("FLAG").all(axis=(0, 1))).sum())
    finally:
        tb.close()
    with pytest.warns(UserWarning, match=rf"{n} of {n} rows .*observation 0: {n}\)\..* {kept} hold an unflagged"):
        rec = core.AJISAI._gate_caltable(aj, tab, vs, s["cand"], s["s_rows"])
    assert rec["unmatched"] == n and rec["unmatched_per_observation"] == {"0": n} and rec["n_flagged"] == 0
