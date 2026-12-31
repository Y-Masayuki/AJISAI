"""The common phase of the solutions (``ajisai.commonphase``): the rule, its use in the held-out tests and in the tables."""
from __future__ import annotations

import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ajisai import commonphase as cp
from ajisai import perant as pa
from ajisai import solint as so
from tests.test_perant import _setup


def _wrap(x):
    return np.angle(np.exp(1j * np.asarray(x, float)))


def test_the_mean_phase_of_the_corrected_antennas_is_zero():
    rng = np.random.default_rng(1)
    ph = rng.normal(0.0, 0.6, (7, 10)) + rng.uniform(-3, 3, (7, 1))
    use = rng.uniform(size=ph.shape) > 0.3
    use[3] = False
    new = cp.centered(ph, use)
    assert np.allclose(cp.common_phase(new, use), 0.0, atol=1e-12)
    np.testing.assert_allclose(_wrap(new - new[:, :1] - ph + ph[:, :1]), 0.0, atol=1e-12)       # differences kept
    np.testing.assert_allclose(_wrap(new[3] - ph[3]), 0.0, atol=1e-12)                 # nothing to refer to
    # the choice of the reference antenna no longer matters
    np.testing.assert_allclose(_wrap(cp.centered(ph - ph[:, 4:5], use)[:3] - new[:3]), 0.0, atol=1e-12)


def test_an_uncorrected_antenna_no_longer_sees_the_error_of_one_reference():
    """The baselines of an uncorrected antenna: the phase error of one reference antenna stays with the reference at 0,
    its average over the antennas with the mean at 0."""
    rng = np.random.default_rng(2)
    err = rng.normal(0.0, 0.8, (4000, 25))
    use = np.ones(err.shape, bool)
    left = {"reference": err - (err - err[:, :1]), "mean": err - cp.centered(err, use)}
    coh = {k: abs(np.exp(1j * _wrap(v)).mean()) for k, v in left.items()}
    assert coh["reference"] == pytest.approx(np.exp(-0.32), abs=0.02)
    assert coh["mean"] > 0.97


def test_the_antennas_of_a_stage_with_several_tables():
    n = 6
    fine, coarse = np.zeros((4, n), bool), np.zeros((2, n), bool)
    fine[:, :3] = True
    fine[1:, 2] = False                    # below half in its table
    coarse[:, 3:5] = True
    coarse[1, 4] = False
    keys = [np.zeros(4, int), np.zeros(2, int)]
    times = [np.array([5.0, 15.0, 25.0, 35.0]), np.array([10.0, 30.0])]
    a, b = cp.stage_antennas(keys, times, [fine, coarse])
    assert [list(np.flatnonzero(x)) for x in a] == [[0, 1, 3, 4]] * 4
    assert [list(np.flatnonzero(x)) for x in b] == [[0, 1, 3, 4]] * 2
    # An observation missing from one table is still a group of its own.
    a, b = cp.stage_antennas([keys[0], np.array([0, 7])], times, [fine, coarse])
    assert list(np.flatnonzero(a[3])) == [0, 1, 3, 4] and list(np.flatnonzero(b[1])) == [3]
    a, = cp.stage_antennas([np.array([0, 0, 0, -1])], [np.array([5.0, 15.0, 25.0, np.nan])], [fine])
    assert np.array_equal(a, fine)


def test_stage_uses_the_most_frequent_if_none_reach_half():
    times = [np.arange(3), np.arange(6)]
    used = [np.zeros((len(t), 4), bool) for t in times]
    used[0][0, 0] = True
    used[1][:2, 1] = True
    used[1][0, 2] = True
    for mask in cp.stage_antennas([t * 0 for t in times], times, used):
        assert mask[:, :2].all() and not mask[:, 2:].any()
    for mask in cp.stage_antennas([t * 0 for t in times], times, [u & False for u in used]):
        assert not mask.any()


@pytest.mark.parametrize("same_time", [True, False])
@pytest.mark.parametrize("missing", [True, False])
def test_constant_offsets_do_not_change_a_baseline_between_tables(same_time, missing):
    times = [np.array([1.]), np.array([1.]) if same_time else np.arange(3.)]
    phases = [np.tile([0., 0.8], (len(t), 1)) for t in times]
    used = [np.array([[True, False]]), np.column_stack((times[1] < 0, times[1] == 1))]
    valid = [u.copy() if missing else np.ones_like(u) for u in used]
    a, b = cp.centered_stage([t * 0 for t in times], times, phases, valid, used)
    assert b[len(b) // 2, 1] - a[0, 0] == pytest.approx(.8, abs=1e-12)


def test_fit_uses_known_but_unused_solutions_and_keeps_each_tables_time_variation():
    # The two rows of the second table move in opposite directions. Each table
    # knows the other antenna. Its time-independent offset must be removed first.
    times = [np.array([1.]), np.array([0., 2.])]
    phases = [np.array([[0., .8]]), np.array([[0., .4], [0., 1.2]])]
    used = [np.array([[True, False]]), np.array([[False, True], [False, True]])]
    valid = [np.ones_like(u) for u in used]
    a, b = cp.centered_stage([t * 0 for t in times], times, phases, valid, used)
    np.testing.assert_allclose(a, [[-.4, .4]], atol=1e-12)
    np.testing.assert_allclose(b, [[-.2, .2], [-.6, .6]], atol=1e-12)


def test_matching_times_and_contributors_keep_each_tables_original_mean():
    # The contributing set varies in time, but is identical between the tables.
    t = np.arange(3.)
    phases = [np.array([[0., .8], [0., .5], [0., 1.]]), np.array([[0., .3], [0., .6], [0., .2]])]
    used = [np.array([[True, False], [True, False], [False, False]]),
            np.array([[False, True], [False, False], [False, True]])]
    valid = [np.ones_like(u) for u in used]
    result = cp.centered_stage([t * 0, t * 0], [t, t], phases, valid, used)
    for ph, corrected in zip(phases, result):
        assert corrected.tobytes() == cp.centered(ph, used[0] | used[1]).tobytes()


def test_offsets_are_shared_across_scans_only_within_one_observation_and_window_group():
    vs = SimpleNamespace(spw=np.array([0, 1]), scan=np.arange(5))
    units = SimpleNamespace(time=np.array([1., 2., 3., 4., np.nan]), obs=np.array([0, 0, 0, 1, 1]),
                            group=np.array([0, 0, 1, 0, 0]), of_row=np.arange(5))
    a, b, c, d, missing = cp.unit_keys(vs, units)
    assert a == b and len({a, c, d}) == 3 and missing == -1


def test_cancelling_offsets_have_zero_phase():
    times = [np.arange(1), np.arange(2)]
    phases = [np.tile([0., np.pi], (len(t), 1)) for t in times]
    used = [np.tile(np.arange(2) == i, (len(t), 1)) for i, t in enumerate(times)]
    result = cp.centered_stage([t * 0 for t in times], times, phases, used, used)
    for p, q in zip(phases, result):
        np.testing.assert_allclose(_wrap(p - q), 0., atol=1e-12)


def _mixed(vs):
    s = np.zeros(vs.n_ant, int)
    s[5:8] = 1
    s[8:10] = 2
    s[10] = -1
    return s


def test_the_two_held_out_forms_of_a_stage_apply_the_same_phases():
    """The pair test on the time split and the re-solve of the stage in the reference chain, G1 gate only."""
    vs, geom, cands = _setup()
    s_rows = np.ones(vs.n_rows)
    split = so.make_splits(vs, geom, "time")[0]
    base = np.zeros(vs.n_rows)
    gp = pa.G2Pair(vs, geom, [split], [base], s_rows, cands, 0, 4)
    one = gp.row_phase(np.full(vs.n_ant, 2), 0, "antenna", "B")
    d, _ = so._train_solution(vs, geom, cands[2], "all", split, base, s_rows, 0, 4)
    np.testing.assert_allclose(_wrap(one - d), 0.0, atol=1e-12)
    s = _mixed(vs)
    two = gp.row_phase(s, 0, "antenna", "B")
    d = so._train_solution_per_antenna(vs, geom, [None if k < 0 else cands[k] for k in s], "all", split, base, s_rows, 0, 4)
    np.testing.assert_allclose(_wrap(two - d), 0.0, atol=1e-12)
    assert np.max(np.abs(two)) > 0.05


def test_the_band_split_removes_the_common_phase_of_the_assignment():
    vs, geom, cands = _setup(n_spw=2)
    b = pa.spw_heldout(vs, geom, cands, np.ones(vs.n_rows), 0, 4)["banks"][0]
    r = np.arange(b["a1"].size)
    s = _mixed(vs) + 1
    for state in (np.zeros(vs.n_ant, int), np.ones(vs.n_ant, int), s):
        both = b["ok1"][state[b["a1"]], r] & b["ok2"][state[b["a2"]], r] & (state[b["a1"]] == state[b["a2"]])
        old = b["th1"][state[b["a1"]], r] - b["th2"][state[b["a2"]], r]
        new = b["terms"](state)
        # one table on both ends (this simulation has no spw frequencies, so no scaling): the common phase cancels
        np.testing.assert_allclose(_wrap(new - old)[both], 0.0, atol=1e-12)
        one = b["ok1"][state[b["a1"]], r] ^ b["ok2"][state[b["a2"]], r]
        assert not state.any() or np.max(np.abs(_wrap(new - old)[one])) > 1e-3


# ----------------------------------------------------------------------------- tables

@pytest.fixture
def tabs(monkeypatch):
    tables = {}

    class Table:
        def open(self, name, nomodify=True):
            self.c = tables[name]

        def nrows(self):
            return self.c["TIME"].size

        def getcol(self, k):
            return self.c[k].copy()

        def putcol(self, k, v):
            self.c[k] = v.copy()

        def flush(self):
            pass

        close = flush

    monkeypatch.setitem(sys.modules, "casatools", SimpleNamespace(table=Table))
    return tables


@pytest.mark.parametrize("label", [0, 1])
def test_combined_windows_are_one_group_whatever_their_label(tabs, label):
    """gaincal labels a combined solution with the lowest window that has rows in its interval: 1 where window 0 has
    none, although the other table of the stage holds label 0 for the same time."""
    phase = np.deg2rad([0.0, 0.0, 0.0, 60.0, 60.0, 60.0])
    own = np.arange(6) < 3
    for name, times, labels, mask in (("short", (0.0, 12.0), (label, 0), own), ("long", (6.0,), (0,), ~own)):
        n = len(times)
        tabs[name] = {"OBSERVATION_ID": np.zeros(6 * n, int), "SCAN_NUMBER": np.ones(6 * n, int),
                      "SPECTRAL_WINDOW_ID": np.repeat(labels, 6), "TIME": np.repeat(times, 6),
                      "ANTENNA1": np.tile(np.arange(6), n), "SNR": np.full((1, 1, 6 * n), 9.0),
                      "FLAG": np.tile(~mask, n)[None, None], "CPARAM": np.exp(1j * np.tile(phase, n))[None, None]}
    cp.remove_common_phase(list(tabs), combined_spw=True)
    for i in range(2):                                          # antenna 3 (long table) against antenna 0 (short table)
        step = np.angle(tabs["long"]["CPARAM"][0, 0, 3] / tabs["short"]["CPARAM"][0, 0, 6 * i])
        assert step == pytest.approx(np.deg2rad(60.0))


@pytest.mark.parametrize("cross", [False, True])
def test_disjoint_known_antennas_in_two_hands(tabs, cross):
    phases = np.array([[0., .8], [0., .4]])
    z = np.exp(1j * phases)
    for i in range(2):
        flag = np.broadcast_to(np.arange(2) != i, (2, 1, 2))
        tabs[str(i)] = dict(OBSERVATION_ID=np.zeros(2, int), SPECTRAL_WINDOW_ID=np.zeros(2, int),
                            TIME=np.ones(2), ANTENNA1=np.arange(2), FLAG=flag, SNR=np.where(flag, 0., 20.),
                            CPARAM=np.where(flag, 1., z[:, None, :]))
    cp.remove_common_phase(list(tabs), cross_hands=cross)
    expected = phases - np.angle(z.sum(axis=None if cross else 1, keepdims=True))
    for i in range(2):
        gains = tabs[str(i)]["CPARAM"][:, 0]
        np.testing.assert_allclose(np.angle(gains[:, i]), expected[:, i], atol=1e-12)
        assert (gains[:, 1 - i] == 1.).all()


def test_record_includes_the_wrapped_rotation_and_intervals_with_only_the_constant(tabs):
    # The first antenna contributes twice. At the last time only the second
    # antenna is known, and its share (one third) excludes it from the fit.
    tabs["empty"] = dict(TIME=np.empty(0))
    tabs["live"] = dict(OBSERVATION_ID=np.zeros(3, int), SPECTRAL_WINDOW_ID=np.zeros(3, int),
                        TIME=np.arange(3.), ANTENNA1=np.array([0, 0, 1]), FLAG=np.zeros((1, 1, 3), bool),
                        SNR=np.full((1, 1, 3), 20.), CPARAM=np.exp(1j * np.array([[[2.4, 3.4, 0.]]])))
    rec, = cp.remove_common_phase(list(tabs))["tables"]
    moved = _wrap([2.4, 3.4, 2.9])
    assert rec["n_intervals"] == 3 and rec["n_antennas_median"] == 1
    assert rec["moved_max_rad"] == pytest.approx(abs(moved).max())
    assert rec["moved_rms_rad"] == pytest.approx(np.sqrt(np.mean(moved ** 2)))
    assert rec["moved_rms_rad_per_observation"] == {"0": rec["moved_rms_rad"]}
    np.testing.assert_allclose(np.angle(tabs["live"]["CPARAM"]), [[[0., 0., -2.9]]], atol=1e-12)


def test_a_fit_that_stops_at_the_limit_is_recorded_and_warned_about(tabs, monkeypatch):
    rng = np.random.default_rng(4)
    raw = {}
    for i, n in enumerate((3, 9)):
        ant = np.tile(np.arange(6), n)
        raw[str(i)] = dict(OBSERVATION_ID=np.zeros(6 * n, int), SPECTRAL_WINDOW_ID=np.zeros(6 * n, int),
                           TIME=np.repeat(np.linspace(0., 90., n), 6), ANTENNA1=ant, FLAG=(ant % 2 != i)[None, None],
                           SNR=np.full((1, 1, 6 * n), 20.), CPARAM=np.exp(1j * rng.normal(0., .7, 6 * n))[None, None])
    tabs.update({k: dict(v) for k, v in raw.items()})
    fit = cp.remove_common_phase(list(tabs))["fit"]
    assert fit["converged"] and 2 < fit["passes"] < cp.FIT_MAX_PASSES and fit["largest_change_rad"] <= cp.FIT_TOLERANCE
    # Independent of the fit: with the antennas' own means taken off, every solution of the result has mean phase 0.
    ph = [np.angle(t["CPARAM"][0, 0]).reshape(-1, 6) for t in tabs.values()]
    m = np.angle(np.exp(1j * np.concatenate(ph)).sum(axis=0))
    for p in ph:
        np.testing.assert_allclose(np.angle(np.exp(1j * (p - m)).sum(axis=1)), 0., atol=1e-8)
    assert np.angle(np.exp(1j * m).sum()) == pytest.approx(0., abs=1e-8)
    tabs.update({k: dict(v) for k, v in raw.items()})
    monkeypatch.setattr(cp, "FIT_MAX_PASSES", 2)
    with pytest.warns(UserWarning, match="after 2 passes"):
        fit = cp.remove_common_phase(list(tabs))["fit"]
    assert not fit["converged"] and fit["passes"] == 2 and fit["largest_change_rad"] > cp.FIT_TOLERANCE
    one = cp.remove_common_phase(["0"])
    assert "fit" not in one


def _read(tab):
    import casatools
    tb = casatools.table()
    tb.open(tab)
    try:
        return {k: tb.getcol(k) for k in ("OBSERVATION_ID", "SPECTRAL_WINDOW_ID", "TIME", "ANTENNA1", "CPARAM", "FLAG",
                                          "SNR")}
    finally:
        tb.close()


def _put(tab, **cols):
    import casatools
    tb = casatools.table()
    tb.open(tab, nomodify=False)
    try:
        for k, v in cols.items():
            tb.putcol(k, v)
    finally:
        tb.close()


@pytest.fixture(scope="module")
def ms(tmp_path_factory):
    import casatasks
    from tests.casa_sim import simulate_ms
    work = tmp_path_factory.mktemp("ajisai_common_phase")
    out = simulate_ms(str(work / "a.ms"), nant=9, nchan=(2, 2), chan_mhz=(500.0, 500.0), scans=2, scan_s=60.0, int_s=6.0,
                      noise="1mJy", phase_rms_deg=40.0, seed=3)
    casatasks.clearcal(vis=out, addmodel=True)
    return out


def _table(ms, path, gaintype, solint, seed=0, combine=""):
    """A gaincal table with phases, amplitudes and flags of its own on the solutions."""
    import casatasks
    casatasks.gaincal(vis=ms, caltable=path, solint=solint, calmode="p", gaintype=gaintype, refant="0", minsnr=0.0,
                      minblperant=4, combine=combine)
    c = _read(path)
    rng = np.random.default_rng(seed)
    shape = c["CPARAM"].shape
    f = rng.uniform(size=shape) < 0.15
    f |= c["ANTENNA1"] == 7                                               # one antenna never corrected
    snr = np.where(rng.uniform(size=shape) < 0.5, 0.0, 9.0)
    snr = np.where(f, snr, 9.0)                                           # some flagged ones hold no solution
    g = rng.uniform(0.7, 1.3, shape) * np.exp(1j * rng.uniform(-3, 3, shape))
    _put(path, CPARAM=np.where(snr > 0, g, 1.0), FLAG=f, SNR=snr)
    return path


@pytest.mark.casa
@pytest.mark.parametrize("gaintype,cross", [("T", False), ("G", False), ("G", True)])
def test_a_table_keeps_everything_but_its_common_phase(ms, tmp_path, gaintype, cross):
    tab = _table(ms, str(tmp_path / "g.cal"), gaintype, "12s")
    a = _read(tab)
    rec = cp.remove_common_phase([tab], cross_hands=cross)
    b = _read(tab)
    for k in a:
        if k != "CPARAM":
            assert np.array_equal(a[k], b[k])
    np.testing.assert_allclose(np.abs(b["CPARAM"]), np.abs(a["CPARAM"]), rtol=1e-6)
    empty = a["SNR"] == 0
    assert empty.any() and np.array_equal(a["CPARAM"][empty], b["CPARAM"][empty])
    ids = np.stack([a["OBSERVATION_ID"], a["SPECTRAL_WINDOW_ID"], a["TIME"]])
    u = np.ravel(np.unique(ids, axis=1, return_inverse=True)[1])
    moved, n_pol = [], a["CPARAM"].shape[0]
    for i in range(u.max() + 1):
        z = np.angle(a["CPARAM"][:, 0, u == i] / b["CPARAM"][:, 0, u == i])
        ph, fl, have = b["CPARAM"][:, 0, u == i], b["FLAG"][:, 0, u == i], ~empty[:, 0, u == i]
        ph = np.where(fl, 0.0, ph / np.abs(ph))
        for p in range(n_pol):
            np.testing.assert_allclose(_wrap(z[p, have[p]] - z[p, have[p]][0]), 0.0, atol=2e-6)       # differences kept
            if not cross:
                assert abs(np.angle(ph[p].sum())) < 2e-6
        c = [z[p, have[p]][0] for p in range(n_pol)]
        if cross:                                                # the phase between the hands kept
            assert abs(_wrap(c[0] - c[1])) < 2e-6 and abs(np.angle(ph.sum())) < 2e-6
        moved.append(c)
    t, = rec["tables"]
    assert t["table"] == tab and t["n_intervals"] == u.max() + 1
    assert t["moved_rms_rad"] == pytest.approx(np.sqrt(np.mean(np.square(moved))), abs=1e-5)
    assert t["moved_rms_rad_per_observation"] == {"0": t["moved_rms_rad"]}
    again = cp.remove_common_phase([tab], cross_hands=cross)["tables"][0]
    assert again["moved_max_rad"] < 1e-6


@pytest.mark.casa
@pytest.mark.parametrize("combined", [False, True])
def test_the_tables_of_one_stage_share_their_antennas(ms, tmp_path, combined):
    """Each table knows only its own antennas. Both must lose the same constant
    even when gaincal labels the combined windows differently."""
    tabs = [_table(ms, str(tmp_path / f"{i}.cal"), "T", s, seed=i, combine="scan,spw" if combined else "")
            for i, s in enumerate(("6s", "30s"))]
    if combined:
        assert set(_read(tabs[1])["SPECTRAL_WINDOW_ID"]) == {0}
        _put(tabs[1], SPECTRAL_WINDOW_ID=np.ones_like(_read(tabs[1])["SPECTRAL_WINDOW_ID"]))
    own = np.arange(9) < 5
    phase = np.where(own, 0.0, 0.8)
    mean = np.angle(np.exp(1j * phase).sum())
    for t, m in zip(tabs, (own, ~own)):
        c = _read(t)
        use = np.broadcast_to(m[c["ANTENNA1"]], c["FLAG"].shape)
        g = np.where(use, np.exp(1j * phase[c["ANTENNA1"]]), 1.)
        _put(t, CPARAM=g, SNR=np.where(use, 9., 0.), FLAG=~use)
    cp.remove_common_phase(tabs, ms, combined_spw=combined)
    for t in tabs:
        c = _read(t)
        expected = np.where(c["FLAG"], 0., phase[c["ANTENNA1"]] - mean)
        np.testing.assert_allclose(np.angle(c["CPARAM"]), expected, atol=2e-6)


@pytest.mark.casa
def test_applycal_changes_only_baselines_with_one_corrected_end(ms, tmp_path):
    import casatasks
    import casatools
    tab = _table(ms, str(tmp_path / "g.cal"), "T", "12s")
    c = _read(tab)
    _put(tab, FLAG=np.broadcast_to(c["ANTENNA1"] == 7, c["FLAG"].shape).copy(), SNR=np.full(c["SNR"].shape, 9.0))
    out = []
    tb = casatools.table()
    for k in range(2):
        m = str(tmp_path / f"{k}.ms")
        shutil.copytree(ms, m)
        casatasks.applycal(vis=m, gaintable=[tab], interp=["nearest"], applymode="calonly", calwt=[False], flagbackup=False)
        tb.open(m)
        try:
            out.append(tb.getcol("CORRECTED_DATA"))
            one = (tb.getcol("ANTENNA1") == 7) ^ (tb.getcol("ANTENNA2") == 7)
        finally:
            tb.close()
        if k == 0:
            cp.remove_common_phase([tab], ms)
    scale = np.abs(out[0]).max()
    assert np.abs(out[1] - out[0])[..., ~one].max() < 2e-6 * scale
    assert np.abs(out[1] - out[0])[..., one].max() > 0.1 * scale


@pytest.mark.casa
def test_the_correlations_decide_whether_the_hands_share_one_phase(ms, tmp_path):
    import casatools
    m = str(tmp_path / "x.ms")
    shutil.copytree(ms, m)
    tb = casatools.table()
    for types, want in (([9, 12], False), ([9, 10, 11, 12], True), ([5, 6, 7, 8], True), ([5, 8], False)):
        tb.open(m + "/POLARIZATION", nomodify=False)
        try:
            for i in range(tb.nrows()):
                tb.putcell("CORR_TYPE", i, np.array(types))
        finally:
            tb.close()
        assert cp.has_cross_hands(m) is want
