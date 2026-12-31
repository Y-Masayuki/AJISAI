"""
Data without a row in the gain table keep the correction of the previous stage. Marked ``casa``.

applycal gives an observation that has no row in the table the solutions of another observation with the same spw
number and antennas. gaincal leaves such a gap for an execution block whose noise column is unusable, although its
data are unflagged and its WEIGHT is positive.

* every way of applying a table leaves the data without rows as they were and corrects the others as usual;
* a whole run: the stage is solved again from a new copy; when the rows are there, the results are those of a run
  without the damage; when they are missing again, the other data are corrected, and the record and one warning name
  the observation and its spws;
* data that are all flagged are no gap.
"""
from __future__ import annotations

import os
import shutil
import types

import numpy as np
import pytest

from tests.test_casa_empty_solve import CRTF, _empty, _minsnr, _pixels, _read, _run, _table, _tables

pytestmark = pytest.mark.casa

BASEBAND = {0: 1, 1: 1, 2: 2, 3: 2}
INTERPS = ("linear", "linearperobs", "linearPDperobs")


def _ids(ms):
    """Observation and spw of every row."""
    tb = _table(os.path.join(ms, "DATA_DESCRIPTION"))
    try:
        spw_of = tb.getcol("SPECTRAL_WINDOW_ID")
    finally:
        tb.close()
    tb = _table(ms)
    try:
        return tb.getcol("OBSERVATION_ID"), spw_of[tb.getcol("DATA_DESC_ID")]
    finally:
        tb.close()


def _set(ms, column, value, pairs):
    obs, spw = _ids(ms)
    rows = np.zeros(obs.size, bool)
    for o, w in pairs:
        rows |= (obs == o) & (spw == w)
    assert rows.any()
    tb = _table(ms, nomodify=False)
    try:
        x = tb.getcol(column)
        x[..., rows] = value
        tb.putcol(column, x)
    finally:
        tb.close()


def _by_pair(ms, columns=("DATA", "FLAG", "WEIGHT")):
    """{(observation, spw): {column: values}}, the rows in the order of time and antennas."""
    obs, spw = _ids(ms)
    tb = _table(ms)
    try:
        x = {c: tb.getcol(c) for c in columns}
        order = np.lexsort([tb.getcol(c) for c in ("ANTENNA2", "ANTENNA1", "TIME")])
    finally:
        tb.close()
    return {(o, w): {c: v[..., order[((obs == o) & (spw == w))[order]]] for c, v in x.items()}
            for o in (0, 1) for w in range(4)}


def _same(a, b):
    return all(a[c].shape == b[c].shape and a[c].tobytes() == b[c].tobytes() for c in b)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    import casatasks
    from tests.casa_sim import simulate_ms
    from tests.test_casa_spwmap import _name_basebands
    work = tmp_path_factory.mktemp("ajisai_missing")
    kw = dict(nant=10, freq_ghz=(230.0, 232.0, 244.0, 246.0), nchan=(2,) * 4, chan_mhz=(500.0,) * 4, scans=3,
              scan_s=120.0, int_s=6.0, noise="10mJy", phase_rms_deg=40.0, shared_scans=True,
              source=[(0.1, 0.0, 0.0, 0.5, 0.35, 0.0)])
    parts = [simulate_ms(str(work / f"eb{i}.ms"), date=f"2026/01/{day}/00:00:00", seed=11 + i, **kw)
             for i, day in enumerate((15, 17))]
    ms = str(work / "both.ms")
    casatasks.concat(vis=parts, concatvis=ms, dirtol="0.01arcsec", copypointing=False)
    _name_basebands(ms, BASEBAND)
    assert set(zip(*(x.tolist() for x in _ids(ms)))) == {(o, w) for o in (0, 1) for w in range(4)}
    (work / "region.crtf").write_text(CRTF)
    return types.SimpleNamespace(work=work, ms=ms, clean={})


# ---------------------------------------------------------------------------
# The three ways of applying a table
# ---------------------------------------------------------------------------
def _solve(ms, table, mode, **kw):
    import casatasks
    groups = {"spw": ["0~3"], "all": ["0~3"], "bb": ["0,1", "2,3"]}[mode]
    for spw in groups:
        casatasks.gaincal(vis=ms, caltable=table, spw=spw, append=os.path.isdir(table), solint="60s",
                          combine="" if mode == "spw" else "spw", refant="0", minblperant=4,
                          **dict(dict(calmode="p", gaintype="T", minsnr=3.0), **kw))


def _group(mode):
    return {"spw": lambda w: w, "all": lambda w: "all", "bb": BASEBAND.get}[mode]


def _serves(mode):
    return {"spw": lambda o, w: [w], "all": lambda o, w: None,
            "bb": lambda o, w: [x for x in BASEBAND if BASEBAND[x] == BASEBAND[w]]}[mode]


def _map(table, mode):
    """The spwmap record of a table: every spw to the label of its solutions in the same observation."""
    from ajisai import AJISAI, solint
    labels, spws = AJISAI._caltable_spw_labels(table), {o: list(range(4)) for o in (0, 1)}
    if mode == "spw":
        return None
    rec = (solint.spwmap_from_labels(labels, spws, 4) if mode == "all" else
           solint.spwmap_from_baseband_labels(labels, spws, BASEBAND, 4))
    return dict(rec, per_observation={str(o): m for o, m in rec["per_observation"].items()})


@pytest.mark.parametrize("mode, lost", [
    ("spw", [(1, 0), (1, 1), (1, 2), (1, 3)]), ("spw", [(1, 0)]), ("spw", [(0, 2), (0, 3)]),
    ("all", [(1, 0), (1, 1), (1, 2), (1, 3)]), ("all", [(0, 0), (0, 1), (0, 2), (0, 3)]),
    ("bb", [(1, 0), (1, 1), (1, 2), (1, 3)]), ("bb", [(1, 0), (1, 1)]), ("bb", [(0, 2), (0, 3)])])
def test_data_without_rows_are_not_corrected(data, tmp_path, mode, lost):
    from ajisai import AJISAI, AJISAIConfig, GainCalConfig, core
    good, bad = str(tmp_path / "good.ms"), str(tmp_path / "bad.ms")
    for ms in (good, bad):
        shutil.copytree(data.ms, ms)
    _set(bad, "SIGMA", 0.0, lost)
    aj = AJISAI(AJISAIConfig(vis=good, gaincal=GainCalConfig(combine="scan"), verbose=False))

    def apply(ms, table, how, interp, leave):
        rec = _map(table, mode)
        single = rec is None or rec["global"] is not None
        if how == "one":
            aj._applycal(ms, table, spwmap=[] if rec is None else rec["global"], interp=interp,
                         per_observation=None if single else {int(o): m for o, m in rec["per_observation"].items()},
                         leave=leave)
        elif how == "several":
            aj._applycal_tables(ms, [(table, rec)], interp=interp, leave=leave)
        else:
            core._apply_amplitude_table(ms, table, rec, leave=leave)

    before = _by_pair(good)
    for kind, ways in (("p", [(h, i) for h in ("one", "several") for i in INTERPS]), ("ap", [("amplitude", None)])):
        tables = [str(tmp_path / f"{n}.{kind}") for n in ("good", "bad")]
        for ms, table in zip((good, bad), tables):
            _solve(ms, table, mode, calmode=kind)
        full, missing = (core._missing_solutions(data.ms, [t], _serves(mode), _group(mode), "", 4) for t in tables)
        assert full == {} and missing == {p: True for p in lost}
        for how, interp in ways:
            out = {}
            for name, table, leave in (("full", tables[0], full), ("borrowed", tables[1], ()),
                                       ("left", tables[1], missing)):
                ms = str(tmp_path / f"{name}.ms")
                shutil.copytree(data.ms, ms)
                apply(ms, table, how, interp, leave)
                out[name] = _by_pair(ms, ("CORRECTED_DATA", "FLAG", "WEIGHT"))
                shutil.rmtree(ms)
            for p in before:
                assert not np.array_equal(out["full"][p]["CORRECTED_DATA"], before[p]["DATA"])
                if p in lost:
                    got = dict(out["left"][p], DATA=out["left"][p]["CORRECTED_DATA"])
                    assert _same(got, before[p]), (how, interp, p)
                else:
                    assert _same(out["left"][p], out["borrowed"][p]), (how, interp, p)
                    # without perobs the interpolation in time also uses the rows of the other observation; and
                    # gaincal's phase reference carries over from one observation to the next (rounding only)
                    x, y = (out[n][p]["CORRECTED_DATA"] for n in ("left", "full"))
                    assert np.abs(x - y).max() <= (1e-3 if interp == "linear" else 1e-6), (how, interp, p)
                    if interp != "linear" and lost[0][0] == 1:
                        assert _same(out["left"][p], out["full"][p]), (how, interp, p)
            if interp == "linear" or len(lost) == 4:          # what happens without the selection
                assert any(not np.array_equal(out["borrowed"][p]["CORRECTED_DATA"], before[p]["DATA"]) for p in lost)


def test_usable_data_decide_what_is_missing(data, tmp_path):
    from ajisai import core
    ms, table = str(tmp_path / "x.ms"), str(tmp_path / "x.cal")
    shutil.copytree(data.ms, ms)
    _set(ms, "SIGMA", 0.0, [(1, w) for w in range(4)])
    _solve(ms, table, "spw")

    def missing(minblperant=4, field=""):
        return core._missing_solutions(ms, [table], _serves("spw"), _group("spw"), field, minblperant)
    assert missing() == missing(field=0) == {(1, w): True for w in range(4)}
    assert missing(minblperant=10) == {(1, w): False for w in range(4)}       # ten antennas have nine baselines
    _set(ms, "FLAG", True, [(1, 0)])
    _set(ms, "WEIGHT", 0.0, [(1, 1)])
    assert missing() == {(1, 2): True, (1, 3): True}


def test_the_channel_weights_go_before_the_row_weights(data, tmp_path):
    import casatasks
    from ajisai import core
    ms, table = str(tmp_path / "x.ms"), str(tmp_path / "x.cal")
    shutil.copytree(data.ms, ms)
    _set(ms, "SIGMA", 0.0, [(1, w) for w in range(4)])
    _solve(ms, table, "spw")
    casatasks.initweights(vis=ms, wtmode="weight", dowtsp=True)
    _set(ms, "WEIGHT", 0.0, [(1, 0), (1, 1)])
    _set(ms, "WEIGHT_SPECTRUM", 0.0, [(1, 1), (1, 2)])
    assert core._missing_solutions(ms, [table], _serves("spw"), _group("spw"), "", 4) == {(1, 0): True, (1, 3): True}


def test_the_cross_hands_do_not_make_an_observation_solvable(data, tmp_path):
    from ajisai import core
    ms, table = str(tmp_path / "x.ms"), str(tmp_path / "x.cal")
    shutil.copytree(data.ms, ms)
    _set(ms, "SIGMA", 0.0, [(1, w) for w in range(4)])
    _solve(ms, table, "spw")
    types = _table(os.path.join(ms, "POLARIZATION"), nomodify=False)
    try:
        for i in range(types.nrows()):
            n = types.getcell("CORR_TYPE", i).size
            types.putcell("CORR_TYPE", i, np.array([10, 11][:n]))            # XY, YX
    finally:
        types.close()
    assert core._missing_solutions(ms, [table], _serves("spw"), _group("spw"), "", 4) == {
        (1, w): False for w in range(4)}


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------
def _force(mode):
    """Stage 2 is solved with one spw mode."""
    def evaluate(real):
        def call(stage, *args, **kw):
            if stage >= 2 and not kw.get("only_eb"):
                kw.update(combine_spw={"spw": False, "all": True, "bb": "bb"}[mode], spw_modes=None)
            return real(stage, *args, **kw)
        return call
    return evaluate


def _go(data, monkeypatch, name, mode, damage=None, ms=None, **config):
    return _run(data.work, ms or data.ms, name, monkeypatch, damage=damage, evaluate=_force(mode), **config)


def _clean(data, monkeypatch, mode, **config):
    key = (mode, str(sorted(config)))
    if key not in data.clean:
        data.clean[key] = _go(data, monkeypatch, f"clean_{mode}_{len(data.clean)}", mode, **config)
    return data.clean[key]


def _ms_of(run, stage):
    """The MS a stage left."""
    return run.aj._stage(stage)["stage_ms"]


@pytest.mark.parametrize("mode, lost", [("spw", [(1, 0)]), ("all", [(1, w) for w in range(4)]),
                                        ("bb", [(1, 2), (1, 3)])])
@pytest.mark.parametrize("stage", [1, 2])
def test_rows_that_come_back_give_the_run_without_the_damage(data, monkeypatch, stage, mode, lost):
    if stage == 1 and mode != "spw":
        lost = [(1, w) for w in range(4)]
    clean = _clean(data, monkeypatch, mode)
    run = _go(data, monkeypatch, f"back_{stage}_{mode}", mode,
              damage=lambda ms, k, n: _set(ms, "SIGMA", 0.0, lost) if (k, n) == (stage, 1) else None)
    assert run.copies.count(stage) == 2 and _empty(clean.aj, stage) is None
    rec = _empty(run.aj, stage)
    assert rec["outcome"] == "solved_again" and rec["attempts"][0]["comparison"]["columns"] == ["SIGMA"]
    assert [(p["observation"], p["spw"]) for p in rec["attempts"][0]["missing"]] == lost
    assert "missing_observations" not in run.aj._stage(stage)["selection"]
    assert len([w for w in run.warnings if "observation 1" in w]) == 1
    here, there = _tables(run.aj), _tables(clean.aj)
    assert list(here) == list(there) and 2 in here
    for k in there:
        a, b = _read(here[k]), _read(there[k])
        for c in b:
            assert np.array_equal(a[c], b[c], equal_nan=b[c].dtype.kind in "fc"), (k, c)
    for a, b in zip(run.aj.justification["stages"], clean.aj.justification["stages"]):
        assert a["status"] == b["status"]
        if b.get("image"):
            assert np.array_equal(_pixels(a["image"]), _pixels(b["image"]), equal_nan=True), b["stage"]


@pytest.mark.parametrize("solver", ["ml", "casa"])
@pytest.mark.parametrize("mode, lost", [
    ("spw", [(1, w) for w in range(4)]), ("spw", [(1, 0)]), ("all", [(1, w) for w in range(4)]),
    ("bb", [(1, w) for w in range(4)]), ("bb", [(1, 0), (1, 1)])])
def test_rows_missing_twice_leave_their_data_as_they_were(data, monkeypatch, mode, lost, solver):
    from ajisai import GainCalConfig
    cfg = dict(gaincal=GainCalConfig(phase_solver=solver))
    clean = _clean(data, monkeypatch, mode, **(cfg if solver == "casa" else {}))
    before = {}

    def damage(ms, k, n):
        if k != 2:
            return
        if n == 1:                                       # the source as well: both copies equal it
            source = os.path.join(os.path.dirname(ms), "selfcal_1.ms")
            before.update(_by_pair(source))
            _set(source, "SIGMA", 0.0, lost)
            _set(ms, "SIGMA", 0.0, lost)
    run = _go(data, monkeypatch, f"gone_{solver}_{mode}_{len(lost)}", mode, damage=damage, **cfg)
    assert run.copies.count(2) == 2
    solves = _minsnr(run.solves, 2)
    assert len(solves) % 2 == 0 and solves[:len(solves) // 2] == solves[len(solves) // 2:]
    sel = run.aj._stage(2)["selection"]
    rec, (entry,) = sel["empty_solve"], sel["missing_observations"]
    assert rec["outcome"] == "partial" and [a["comparison"]["same"] for a in rec["attempts"]] == [True, True]
    assert entry["observation"] == 1 and entry["spws"] == [w for _, w in lost] and entry["start"].startswith("2026-01-1")
    named = [w for w in run.warnings if "observation 1" in w and w.startswith("[AJISAI] stage 2")]
    assert len(named) == 1 and "spw " + ",".join(str(w) for _, w in lost) in named[0]
    assert run.aj.justification["selfcal"]["empty_solves"] == [{"stage": 2, "outcome": "partial"}]
    after, other = _by_pair(_ms_of(run, 2)), _by_pair(_ms_of(clean, 2))
    for p in after:
        assert _same(after[p], before[p] if p in lost else other[p]), p
        assert not np.array_equal(other[p]["DATA"], before[p]["DATA"])
    left = next(st.left for st in run.aj._sc["chain"] if st.stage == 2)
    assert left == tuple(lost)


def test_flagged_data_are_no_gap(data, tmp_path, monkeypatch):
    ms = str(tmp_path / "flagged.ms")
    shutil.copytree(data.ms, ms)
    _set(ms, "FLAG", True, [(1, 0), (1, 1)])
    run = _go(data, monkeypatch, "flagged", "bb", ms=ms)
    assert len(run.copies) == len(set(run.copies)) and 2 in _tables(run.aj)
    for s in run.aj.justification["stages"]:
        assert not {"empty_solve", "missing_observations"} & set(s.get("selection") or {})


def test_fixed_solution_intervals_leave_the_data_too(data, monkeypatch):
    """mode="fixed" solves once: the gap is recorded and warned about, and the data are left."""
    import ajisai
    from ajisai import AJISAI, AJISAIConfig, GainCalConfig, SelfcalSchedule, SelfcalStep

    def fixed(vis, **kw):
        return AJISAI(AJISAIConfig(
            vis=vis, caller="asebi", relabel_j2000_to_icrs=False, show_banner=False, verbose=False,
            gaincal=GainCalConfig(combine="scan", applycal_interp="linearperobs"),
            schedule=SelfcalSchedule(mode="fixed", steps=(SelfcalStep("p", "inf", label="inf"),)), **kw)).run()
    monkeypatch.setattr(ajisai, "selfcal_measurement", fixed)
    lost = [(1, 0), (1, 2)]
    runs = [_run(data.work, data.ms, f"fixed_{i}", monkeypatch, damage=d) for i, d in enumerate(
        (None, lambda ms, k, n: _set(ms, "SIGMA", 0.0, lost)))]
    assert runs[1].copies == [1]
    entry, = runs[1].aj._stage(1)["selection"]["missing_observations"]
    assert entry["observation"] == 1 and entry["spws"] == [0, 2]
    assert len([w for w in runs[1].warnings if "observation 1" in w and "iteration 1" in w]) == 1
    clean, here, first = _by_pair(_ms_of(runs[0], 1)), _by_pair(_ms_of(runs[1], 1)), _by_pair(data.ms)
    for p in here:
        assert _same(here[p], first[p] if p in lost else clean[p]), p
        assert not np.array_equal(clean[p]["DATA"], first[p]["DATA"])
