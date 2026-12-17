"""The expanded application of a combined-spw phase table (GainCalConfig.phase_apply="expanded").
Applied with 'linear' and the identity map, it gives at every row time the shortest-arc linear
interpolation of the scaled solution phases wrap(nu_s / nu_ref * phi) (nu_s the spw centre), the same on every CASA
version; 'linearPD' gives the scaled linear phase where the phases do not wander near +-pi. Run under CASA 6.5.6 and
6.7.4."""
from __future__ import annotations

import shutil

import numpy as np
import pytest

pytestmark = pytest.mark.casa

NU = (215.0e9, 245.0e9)
NU_REF = 230.0e9


def _wrap(x):
    return np.angle(np.exp(1j * np.asarray(x, float)))


@pytest.fixture()
def setup(tmp_path):
    import casatasks
    import casatools
    from tests.casa_sim import simulate_ms
    ms = simulate_ms(str(tmp_path / "pa.ms"), nant=6, freq_ghz=(NU[0] / 1e9, NU[1] / 1e9), nchan=(2, 2),
                     chan_mhz=(500.0, 500.0), scans=2, scan_s=120.0, int_s=6.0, phase_rms_deg=5.0,
                     shared_scans=True)
    cal = str(tmp_path / "pa.pcal")
    casatasks.gaincal(vis=ms, caltable=cal, solint="30s", combine="spw", calmode="p", gaintype="T", refant="0",
                      minsnr=0.0)
    tb = casatools.table()
    tb.open(cal, nomodify=False)
    t = tb.getcol("TIME")
    ant = tb.getcol("ANTENNA1")
    cp = tb.getcol("CPARAM")
    k = np.searchsorted(np.unique(t), t)
    phi = np.zeros(t.size)
    phi[ant == 1] = np.where(k[ant == 1] % 2 == 0, 3.0, -3.0)          # wanders across +-pi
    phi[ant == 2] = 0.4 * np.sin(0.7 * k[ant == 2])                     # smooth
    phi[ant >= 3] = 0.2
    cp[:, :, :] = np.exp(1j * phi)[None, None, :]
    tb.putcol("CPARAM", cp)
    tb.putcol("FLAG", np.zeros(cp.shape, bool))
    tb.close()
    tb.open(cal + "/SPECTRAL_WINDOW", nomodify=False)
    cf = tb.getcell("CHAN_FREQ", 0)
    tb.putcell("CHAN_FREQ", 0, np.full_like(cf, NU_REF))
    tb.close()
    return ms, cal, t, ant, phi


def _amplitude(ms):
    import casatools
    tb = casatools.table()
    tb.open(ms)
    q = tb.query("ANTENNA1 == 0 && ANTENNA2 IN [1, 2]")
    r = np.abs(q.getcol("CORRECTED_DATA")[0, 0] / q.getcol("DATA")[0, 0])
    q.close()
    tb.close()
    return r


def _applied(ms):
    import casatools
    tb = casatools.table()
    tb.open(ms + "/DATA_DESCRIPTION")
    dd_spw = tb.getcol("SPECTRAL_WINDOW_ID")
    tb.close()
    tb.open(ms)
    q = tb.query("ANTENNA1 == 0 && ANTENNA2 IN [1, 2]")
    d = q.getcol("DATA")[0, 0]
    c = q.getcol("CORRECTED_DATA")[0, 0]
    t = q.getcol("TIME")
    a2 = q.getcol("ANTENNA2")
    spw = dd_spw[q.getcol("DATA_DESC_ID")]
    q.close()
    tb.close()
    return t, a2, spw, np.angle(c / d)


def _model(t_sol, phi_sol, t, f, shortest_arc_of_scaled=True):
    """'linear' on the expanded table: the shortest-arc linear interpolation of the scaled phases wrap(f phi);
    'linearPD' on smooth phases: f times the linear phase."""
    ts = np.unique(t_sol)
    order = np.argsort(t_sol)
    ph = phi_sol[order]
    k = np.clip(np.searchsorted(ts, t) - 1, 0, ts.size - 2)
    fr = (t - ts[k]) / (ts[k + 1] - ts[k])
    if shortest_arc_of_scaled:
        lo, hi = _wrap(f * ph[k]), _wrap(f * ph[k + 1])
        return lo + fr * _wrap(hi - lo)
    return f * (ph[k] + fr * _wrap(ph[k + 1] - ph[k]))


def test_expanded_application_is_the_shortest_arc_of_the_scaled_phases(setup, tmp_path):
    import casatasks
    from ajisai import core
    ms, cal, t_sol, ant_sol, phi = setup
    a, b = str(tmp_path / "A.ms"), str(tmp_path / "B.ms")
    shutil.copytree(ms, a)
    shutil.copytree(ms, b)
    casatasks.applycal(vis=a, gaintable=[cal], spwmap=[[0, 0]], interp=["linearPD"], calwt=[False],
                       applymode="calonly")
    rec = core.expand_combined_phase_table(cal, cal + ".expanded", b, {"global": [0, 0], "per_observation": None})
    assert rec["rows_out"] == 2 * rec["rows_in"]
    casatasks.applycal(vis=b, gaintable=[rec["table"]], interp=["linear"], calwt=[False], applymode="calonly")
    import casatools
    tbs = casatools.table()
    tbs.open(ms + "/SPECTRAL_WINDOW")
    nu_c = [float(np.mean(tbs.getcell("CHAN_FREQ", i))) for i in range(tbs.nrows())]   # applycal's spw centre
    tbs.close()
    ts = np.unique(t_sol)
    amp = {n: float(np.max(np.abs(_amplitude(v) - 1.0))) for n, v in (("expanded", b), ("linearPD", a))}
    print("max |amplitude - 1| of the applied correction:", amp)
    assert amp["linearPD"] < 1e-5
    for name, vis in (("expanded", b), ("linearPD", a)):
        t, a2, spw, arg = _applied(vis)
        inside = (t > ts[0]) & (t < ts[-1])
        for j in (1, 2):
            for s in (0, 1):
                m = inside & (a2 == j) & (spw == s)
                f = nu_c[s] / NU_REF
                sel = ant_sol == j
                if name == "expanded":
                    err = _wrap(arg[m] - _model(t_sol[sel], phi[sel], t[m], f))
                    assert np.max(np.abs(err)) < 1e-4, (name, j, s, float(np.max(np.abs(err))))
                elif j == 2:                     # smooth phases: linearPD is the scaled linear interpolation
                    err = _wrap(arg[m] - _model(t_sol[sel], phi[sel], t[m], f, shortest_arc_of_scaled=False))
                    # CASA 6.7.4 scales by the spw centre (< 1e-4 here); 6.5.6 by the channel's own frequency
                    # (channel 0 here: 4e-4 rad at phase 0.4), another version difference that "expanded" removes
                    print(f"linearPD, antenna {j}, spw {s}: max |applied - centre-scaled model| "
                          f"{float(np.max(np.abs(err))):.2e} rad")
                    assert np.max(np.abs(err)) < 1e-3, (name, j, s, float(np.max(np.abs(err))))


def test_expansion_copies_an_optional_column_whose_cells_differ_in_shape(setup, tmp_path):
    """An optional array column defined on some rows only, with two shapes, is copied cell by cell (a whole-column
    read of such cells returns the first cell's shape for every row); the undefined cells stay undefined."""
    import casatools
    from ajisai import core
    ms, cal, *_ = setup
    odd = str(tmp_path / "odd.pcal")
    shutil.copytree(cal, odd)
    tb = casatools.table()
    tb.open(odd, nomodify=False)
    tb.putcell("WEIGHT", 0, np.full((1, 1), 2.0))
    tb.putcell("WEIGHT", 1, np.full((1, 2), 3.0))
    tb.close()
    expanded_rows = {}
    rec = core.expand_combined_phase_table(odd, odd + ".expanded", ms, {"global": [0, 0], "per_observation": None},
                                           expanded_rows)
    src = np.asarray(expanded_rows[odd]["rows"])
    tb.open(rec["table"])
    try:
        for j, r in enumerate(src.tolist()):
            if r == 0:
                assert np.array_equal(tb.getcell("WEIGHT", j), np.full((1, 1), 2.0))
            elif r == 1:
                assert np.array_equal(tb.getcell("WEIGHT", j), np.full((1, 2), 3.0))
            else:
                assert not tb.iscelldefined("WEIGHT", j)
    finally:
        tb.close()
