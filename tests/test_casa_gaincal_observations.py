"""An execution block that shares its spw numbers but no antenna with the previous one keeps its gaincal solutions.

Small simulated EBs of a bright source at the same fixed frequencies (concat gives them the same spw numbers): two
12 m configurations without a common antenna, and the 7 m array. A constant phase per antenna is written into each EB.

* every solve of the run (phase per EB, 30 s, amplitude skeleton) keeps every solution: the rows of an EB that one
  call loses are those of a call for that EB, all other rows those of the one call, value by value;
* the phases of the recovered EB are the ones written in;
* with common antennas the table is that of a single gaincal call, value by value;
* an EB that is only too faint stays without a solution and is named in the record and in a warning.
"""
from __future__ import annotations

import os
import shutil
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.casa

EBS = {
    "a": dict(cfg="alma.cycle7.3.cfg", nant=10, date="2026/01/15/00:00:00", seed=1),
    "same": dict(cfg="alma.cycle7.3.cfg", nant=10, date="2026/01/17/00:00:00", seed=2),
    "far": dict(cfg="alma.cycle7.8.cfg", nant=None, date="2026/01/17/00:00:00", seed=3),
    "aca": dict(cfg="aca.cycle7.cfg", nant=None, date="2026/01/17/00:00:00", seed=4),
    "aca2": dict(cfg="aca.cycle7.cfg", nant=None, date="2026/01/19/00:00:00", seed=5),
    "late": dict(cfg="alma.cycle7.3.cfg", nant=10, date="2026/01/21/00:00:00", seed=7),
    "faint": dict(cfg="alma.cycle7.3.cfg", nant=10, date="2026/01/19/00:00:00", seed=6,
                  source=[(3e-5, 0., 0., 0.5, 0.5, 0.)]),
}


def _columns(path, *names):
    import casatools
    tb = casatools.table()
    tb.open(str(path))
    try:
        return [tb.getcol(n) for n in names]
    finally:
        tb.close()


def _phases(name, n):
    """The antenna phases (rad) written into an EB, by antenna name."""
    return np.radians(np.random.default_rng(100 + EBS[name]["seed"]).normal(0.0, 30.0, n))


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    import casatasks
    import casatools
    from tests.casa_sim import simulate_ms

    work = tmp_path_factory.mktemp("ajisai_gaincal_obs")
    truth = {}

    def eb(name):
        out = str(work / f"{name}.ms")
        if os.path.isdir(out):
            return out
        kw = dict(dict(source=[(0.3, 0., 0., 0.5, 0.5, 0.)]), **EBS[name])
        full = simulate_ms(str(work / f"{name}_all.ms"), freq_ghz=(230., 232.), nchan=(2, 2), chan_mhz=(500., 500.),
                           scans=2, scan_s=60., int_s=10., noise="10mJy", phase_rms_deg=0.0, shared_scans=True, **kw)
        ants = list(_columns(full + "/ANTENNA", "NAME")[0])
        if name == "far":      # the pads of the two 12 m configurations that are not in "a"
            other = set(_columns(eb("a") + "/ANTENNA", "NAME")[0])
            use = [x for x in ants if x not in other][:10]
            casatasks.split(vis=full, outputvis=out, antenna=",".join(use) + "&", datacolumn="data")
        else:
            shutil.move(full, out)
        ph = _phases(name, len(ants))
        truth[name] = dict(zip(ants, ph))
        tb = casatools.table()
        tb.open(out, nomodify=False)
        try:
            d, a1, a2 = (tb.getcol(c) for c in ("DATA", "ANTENNA1", "ANTENNA2"))
            tb.putcol("DATA", d * np.exp(1j * (ph[a1] - ph[a2]))[None, None, :])
        finally:
            tb.close()
        return out

    def concat(*names):
        out = str(work / ("_".join(names) + "_cat.ms"))
        if not os.path.isdir(out):
            casatasks.concat(vis=[eb(n) for n in names], concatvis=out, dirtol="0.01arcsec", copypointing=False)
            casatasks.clearcal(out, addmodel=True)
            ob, a1, a2 = _columns(out, "OBSERVATION_ID", "ANTENNA1", "ANTENNA2")
            assert len(_columns(out + "/SPECTRAL_WINDOW", "REF_FREQUENCY")[0]) == 2     # shared by all EBs
            sets = [set(a1[ob == o]) | set(a2[ob == o]) for o in range(len(names))]
            assert bool(sets[0] & sets[1]) == (names[1] in ("same", "faint"))
        return out

    return SimpleNamespace(work=work, concat=concat, truth=truth)


def _engine(ms, refant=1):
    from ajisai import core
    names = [str(x) for x in _columns(ms + "/ANTENNA", "NAME")[0]]
    aj = core.AJISAI(core.AJISAIConfig(vis=ms))
    aj._derived.update(antenna_names=names, refant_id=refant)
    aj._casa_references = []
    aj._check_antenna_rows = lambda path: None
    return aj, names


def _solve(ms, table, solint="inf", combine="scan", **kw):
    from ajisai import core
    aj, names = _engine(ms)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        n, ok = aj._run_gaincal(ms, str(table), solint, core.SelfcalStep("p", solint), "", names[1], combine=combine,
                                **kw)
    return n, aj._casa_references[-1], [str(x.message) for x in w if "gaincal" in str(x.message)]


def _rows(table):
    """Every column of a gain table: {name: values, the row axis last}."""
    import casatools
    tb = casatools.table()
    tb.open(str(table))
    try:
        return {c: tb.getcol(c) for c in tb.colnames() if tb.iscelldefined(c, 0)}
    finally:
        tb.close()


def _assert_same_rows(table, others):
    """The rows of each observation of ``table`` are those of ``others[observation]``, every column bit by bit."""
    got = _rows(table)
    ob = got["OBSERVATION_ID"]
    assert sorted(set(ob.tolist())) == sorted(others)
    for o, path in others.items():
        want = _rows(path)
        m, k = ob == o, want["OBSERVATION_ID"] == o
        assert set(got) == set(want) and m.sum() == k.sum() > 0
        for c in got:
            x, y = got[c][..., m], want[c][..., k]
            assert x.dtype == y.dtype and x.tobytes() == y.tobytes(), (o, c)


def _reference(ms, folder, names, lost, solint, combine, **kw):
    """{observation: gain table with the rows expected}: one gaincal call, and for each observation of ``lost`` the
    calls observation by observation into one table (a call for one observation numbers its rows as that table)."""
    import casatasks
    kw = dict(dict(vis=ms, spw="*", combine=combine, solint=solint, minblperant=4, minsnr=3.0, gaintype="T",
                   calmode="p"), **kw)
    one, each = str(folder / "ref_one.cal"), str(folder / "ref_each.cal")
    casatasks.gaincal(**dict(kw, caltable=one))
    for o in range(len(names)):
        casatasks.gaincal(**dict(kw, caltable=each, observation=str(o), append=o > 0))
    kept = _kept(ms, one)
    assert [o for o in range(len(names)) if kept[o][0] == 0] == list(lost), kept            # what is repaired
    return {o: each if o in lost else one for o in range(len(names))}


def _kept(ms, table):
    """Per observation (unflagged, all) rows of the antennas it has."""
    ob, a1, a2 = _columns(ms, "OBSERVATION_ID", "ANTENNA1", "ANTENNA2")
    f, o, a = _columns(table, "FLAG", "OBSERVATION_ID", "ANTENNA1")
    f = f.all(axis=(0, 1))
    out = []
    for x in sorted(set(ob)):
        m = (o == x) & np.isin(a, list(set(a1[ob == x]) | set(a2[ob == x])))
        out.append((int((~f[m]).sum()), int(m.sum())))
    return out


@pytest.mark.parametrize("names, lost", [(("a", "far"), (1,)), (("a", "aca"), (1,)), (("a", "aca", "aca2"), (1, 2)),
                                         (("a", "aca", "late"), (1,))])
@pytest.mark.parametrize("solint, combine, gaintype", [("inf", "scan", "T"), ("30s", "", "G")])
def test_every_observation_keeps_its_solutions(data, tmp_path, names, lost, solint, combine, gaintype):
    ms = data.concat(*names)
    _, rec, warned = _solve(ms, tmp_path / "t.cal", solint, combine, gaintype=gaintype)
    refant = [str(x) for x in _columns(ms + "/ANTENNA", "NAME")[0]][1]
    _assert_same_rows(tmp_path / "t.cal", _reference(ms, tmp_path, names, lost, solint, combine, refant=refant,
                                                     gaintype=gaintype))
    kept = _kept(ms, tmp_path / "t.cal")
    assert all(good == total > 0 for good, total in kept), kept
    solve, = rec["solves"]
    assert solve["table"] == "per observation" and solve["calls"] == 1 + len(lost)
    assert {p["observation"] for p in solve["recovered"]} == set(lost)
    assert solve["without_solution"] == [] and len(warned) == 1 and "2026-01-1" in warned[0]


@pytest.mark.parametrize("names", [("a", "far"), ("a", "aca")])
def test_the_recovered_phases_are_the_ones_written_in(data, tmp_path, names):
    ms = data.concat(*names)
    _solve(ms, tmp_path / "t.cal")
    ant = [str(x) for x in _columns(ms + "/ANTENNA", "NAME")[0]]
    g, f, snr, o, w, a, r = _columns(tmp_path / "t.cal", "CPARAM", "FLAG", "SNR", "OBSERVATION_ID",
                                     "SPECTRAL_WINDOW_ID", "ANTENNA1", "ANTENNA2")
    n = 0
    for spw in (0, 1):
        for pol in range(g.shape[0]):
            m = np.flatnonzero((o == 1) & (w == spw) & ~f[pol, 0])
            ref = int(r[m][0])
            assert (r[m] == ref).all() and ref in a[m]
            sig = 1.0 / snr[pol, 0]
            sig_ref = sig[m][a[m] == ref][0]
            for k in m[a[m] != ref]:
                want = data.truth[names[1]][ant[a[k]]] - data.truth[names[1]][ant[ref]]
                diff = np.angle(g[pol, 0, k] * np.exp(-1j * want))
                assert abs(diff) < 3.0 * np.hypot(sig[k], sig_ref), (spw, pol, ant[a[k]], np.degrees(diff))
                n += 1
    assert n >= 2 * 8


def test_the_amplitude_skeleton_keeps_every_observation(data, tmp_path):
    from ajisai import core
    from ajisai.ms_utils import get_antenna_rows
    ms = data.concat("a", "aca")
    names = [str(x) for x in _columns(ms + "/ANTENNA", "NAME")[0]]
    reference = {"refant": names[1], "refant_id": 1, "gaincal_refant": names[1]}
    table = str(tmp_path / "amp.cal")
    core._make_amplitude_skeleton(ms, table, None, "scan", SimpleNamespace(minblperant=4), get_antenna_rows(ms),
                                  reference)
    assert all(good == total > 0 for good, total in _kept(ms, table))
    _assert_same_rows(table, _reference(ms, tmp_path, ("a", "aca"), (1,), "inf", "scan", spw="", refant=names[1],
                                        minsnr=0.0, calmode="ap", solnorm=False))
    assert reference["casa_references"]["solves"][0]["table"] == "per observation"


def test_with_common_antennas_the_table_is_that_of_one_call(data, tmp_path):
    import casatasks
    ms = data.concat("a", "same")
    names = [str(x) for x in _columns(ms + "/ANTENNA", "NAME")[0]]
    _, rec, warned = _solve(ms, tmp_path / "t.cal", gaintype="G")
    casatasks.gaincal(vis=ms, caltable=str(tmp_path / "one.cal"), spw="*", combine="scan", solint="inf",
                      refant=names[1], minblperant=4, minsnr=3.0, gaintype="G", calmode="p")
    cols = ("TIME", "FIELD_ID", "SPECTRAL_WINDOW_ID", "ANTENNA1", "ANTENNA2", "INTERVAL", "SCAN_NUMBER",
            "OBSERVATION_ID", "CPARAM", "PARAMERR", "FLAG", "SNR")
    for c, x, y in zip(cols, _columns(tmp_path / "t.cal", *cols), _columns(tmp_path / "one.cal", *cols)):
        assert x.dtype == y.dtype and x.tobytes() == y.tobytes(), c
    assert rec["solves"][0]["calls"] == 1 and rec["solves"][0]["table"] == "one call" and not warned


def test_a_faint_observation_has_no_solution_and_is_named(data, tmp_path):
    ms = data.concat("a", "faint")
    _, rec, warned = _solve(ms, tmp_path / "t.cal", minsnr=8.0)
    (good, total), (none, n) = _kept(ms, tmp_path / "t.cal")
    solve, = rec["solves"]
    assert good == total and none == 0 < n and solve["table"] == "one call"
    assert [d["observation"] for d in solve["observations_without_solution"]] == [1]
    assert solve["observations_without_solution"][0]["start"].startswith("2026-01-1")
    assert len(warned) == 1 and "kept no solution of observation 1 (2026-01-1" in warned[0]
