"""read_vis_summary assembles its columns one at a time without changing a value.

The summary of a simulated MS is rebuilt here directly from whole columns
(one reduction per data description, rows kept and ordered as documented)
and must agree bit for bit, with the documented dtypes.
"""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.casa


@pytest.fixture(scope="module")
def ms(tmp_path_factory):
    import casatasks
    import casatools
    from tests.casa_sim import simulate_ms

    work = tmp_path_factory.mktemp("ajisai_read_summary")
    kw = dict(nchan=(4, 6), chan_mhz=(250.0, 125.0), scans=2, scan_s=60.0, int_s=6.0, seed=6)
    true_ms = simulate_ms(str(work / "true.ms"), noise="1e-6Jy", phase_rms_deg=0.0, **kw)
    obs_ms = simulate_ms(str(work / "obs.ms"), noise="10mJy", phase_rms_deg=60.0, **kw)
    casatasks.clearcal(vis=obs_ms, addmodel=True)
    # The two spectral windows differ in channel count, so columns are read and written per data description.
    tb, tt = casatools.table(), casatools.table()
    rng = np.random.default_rng(2)
    tb.open(true_ms)
    tt.open(obs_ms, nomodify=False)
    try:
        for dd in sorted(set(tt.getcol("DATA_DESC_ID").tolist())):
            src, dst = tb.query(f"DATA_DESC_ID=={dd}"), tt.query(f"DATA_DESC_ID=={dd}")
            try:
                dst.putcol("MODEL_DATA", src.getcol("DATA"))
                f = dst.getcol("FLAG")
                f |= rng.random(f.shape) < 0.05
                if dd == 0:
                    f[..., :3] = True         # rows without a valid sample are dropped
                dst.putcol("FLAG", f)
            finally:
                src.close()
                dst.close()
    finally:
        tb.close()
        tt.close()
    return obs_ms


def _direct(vis, halves):
    """The summary from whole columns: one reduction per data description, kept rows, documented order."""
    import casatools
    from ajisai.ms_utils import weight_column_queries
    from ajisai.solint import reduce_visibilities

    tb = casatools.table()
    tb.open(vis + "/DATA_DESCRIPTION")
    dd_spw, dd_pol = tb.getcol("SPECTRAL_WINDOW_ID"), tb.getcol("POLARIZATION_ID")
    tb.close()
    tb.open(vis + "/POLARIZATION")
    corr = [np.asarray(tb.getcell("CORR_TYPE", i)).ravel() for i in range(tb.nrows())]
    tb.close()
    cols = {k: [] for k in ("time", "obs", "scan", "spw", "a1", "a2", "y", "P", "S", "uv", "iv", "w", "field",
                            "yh", "Ph")}
    tb.open(vis)
    try:
        names = tb.colnames()
        for dd in range(len(dd_spw)):
            for query, wcol in weight_column_queries(names, f"DATA_DESC_ID=={dd} && ANTENNA1!=ANTENNA2"):
                sub = tb.query(query)
                try:
                    if sub.nrows() == 0:
                        continue
                    red = reduce_visibilities(sub.getcol("DATA"), sub.getcol("MODEL_DATA"), sub.getcol("FLAG"),
                                              sub.getcol(wcol), sub.getcol("FLAG_ROW"), corr[int(dd_pol[dd])],
                                              halves=halves)
                    keep = red["n_valid"] > 0
                    uvw = sub.getcol("UVW")
                    for k, c in (("time", "TIME"), ("obs", "OBSERVATION_ID"), ("scan", "SCAN_NUMBER"),
                                 ("a1", "ANTENNA1"), ("a2", "ANTENNA2"), ("iv", "INTERVAL"), ("field", "FIELD_ID")):
                        cols[k].append(sub.getcol(c)[keep])
                    cols["spw"].append(np.full(int(keep.sum()), int(dd_spw[dd])))
                    for k, r in (("y", "y"), ("P", "P"), ("S", "S"), ("w", "W")):
                        cols[k].append(red[r][keep])
                    cols["uv"].append(np.hypot(uvw[0], uvw[1])[keep])
                    if halves:
                        cols["yh"].append(red["y_half"][:, keep])
                        cols["Ph"].append(red["P_half"][:, keep])
                finally:
                    sub.close()
    finally:
        tb.close()
    cat = {k: np.concatenate(v, axis=-1) for k, v in cols.items() if v}
    order = np.lexsort((cat["time"], cat["a2"], cat["a1"], cat["spw"], cat["obs"]))
    return {k: v[..., order] for k, v in cat.items()}


@pytest.mark.parametrize("halves", [True, False])
def test_sums_per_hand_add_up_to_the_row_sums(ms, halves):
    from ajisai.ms_utils import read_vis_summary

    plain, vs = (read_vis_summary(ms, None, band_halves=halves, per_hand=p) for p in (False, True))
    assert plain.S_hand is None and plain.y_hand is None and plain.y_half_hand is None
    assert vs.S_hand.shape == vs.y_hand.shape == (2, vs.n_rows)
    np.testing.assert_allclose(vs.S_hand.sum(axis=0), vs.S, rtol=1e-5, atol=1e-5 * np.abs(vs.S).max())
    np.testing.assert_allclose(vs.y_hand.sum(axis=0), vs.y, rtol=1e-9)
    if halves:
        np.testing.assert_allclose(vs.y_half_hand.sum(axis=1), vs.y_half, rtol=1e-9)
    else:
        assert vs.y_half_hand is None
    for attr in ("time", "obs", "scan", "spw", "a1", "a2", "y", "P", "S", "w", "y_half", "P_half"):
        a, b = getattr(plain, attr), getattr(vs, attr)
        assert (a is None and b is None) or a.tobytes() == b.tobytes(), attr


@pytest.mark.parametrize("halves", [True, False])
def test_summary_matches_direct_reduction(ms, halves):
    from ajisai.ms_utils import read_vis_summary

    vs = read_vis_summary(ms, None, band_halves=halves)
    ref = _direct(ms, halves)
    pairs = {"time": "time", "obs": "obs", "scan": "scan", "spw": "spw", "a1": "a1", "a2": "a2", "y": "y",
             "P": "P", "S": "S", "uvdist_m": "uv", "interval": "iv", "w": "w", "field": "field"}
    if halves:
        pairs.update(y_half="yh", P_half="Ph")
    else:
        assert vs.y_half is None and vs.P_half is None
    for attr, k in pairs.items():
        got = getattr(vs, attr)
        assert got.shape == ref[k].shape, attr
        assert np.array_equal(got, ref[k]), attr
        assert got.tobytes() == ref[k].astype(got.dtype).tobytes(), attr
    for attr in ("obs", "scan", "spw", "a1", "a2", "field"):
        assert getattr(vs, attr).dtype == np.int64, attr
    assert vs.time.dtype == np.float64 and vs.y.dtype == np.complex128 and vs.S.dtype == ref["S"].dtype
    assert vs.n_rows > 0
