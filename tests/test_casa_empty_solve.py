"""
A phase stage for which gaincal returns no solution although the G1 gate predicts them. Marked ``casa``.

The solve reads a temporary copy of the last accepted MS. A copy whose noise column is empty makes gaincal return no
table and no error. The stage then compares the copy with its source, copies again and solves once more:

* the second copy is good: the run continues with the same tables and images as without the damage;
* the second copy differs from its source as well: the run stops;
* the copy equals its source: the stage is rejected with its own reason and the run continues.

A solve per baseband passes when any baseband has solutions, whatever the order of the basebands.
"""
from __future__ import annotations

import os
import shutil
import types
import warnings

import numpy as np
import pytest

pytestmark = pytest.mark.casa

CRTF = "#CRTFv0\ncircle[[16h00m00.0s, -30d00m00.0s], 3arcsec]\n"


def _table(path, nomodify=True):
    import casatools
    tb = casatools.table()
    tb.open(str(path), nomodify=nomodify)
    return tb


def _set_column(ms, column, value, rows=None):
    """Every value of a column (of the selected rows) set to one value."""
    tb = _table(ms, nomodify=False)
    try:
        x = tb.getcol(column)
        x[..., slice(None) if rows is None else rows] = value
        tb.putcol(column, x)
    finally:
        tb.close()


def _no_sigma(ms):
    _set_column(ms, "SIGMA", 0.0)


def _read(path, columns=None):
    """The columns of a calibration table, its rows in a fixed order."""
    tb = _table(path)
    try:
        out = {c: tb.getcol(c) for c in (columns or tb.colnames()) if tb.iscelldefined(c, 0)}
    finally:
        tb.close()
    order = np.lexsort([out[c] for c in ("ANTENNA1", "TIME", "SPECTRAL_WINDOW_ID", "OBSERVATION_ID")])
    return {c: v[..., order] for c, v in out.items()}


def _pixels(image):
    import casatools
    ia = casatools.image()
    ia.open(str(image))
    try:
        return ia.getchunk()
    finally:
        ia.close()


def _run(work, ms, name, monkeypatch, damage=None, after_gaincal=None, evaluate=None, groups=None, calls=None,
         **config):
    """One self-calibration; ``damage(copy, stage, n)`` acts on the n-th working copy of a stage, and
    ``after_gaincal(kwargs)`` after each gaincal. ``calls``: a dict that receives the copies and the solves also when
    the run raises."""
    from ajisai import AJISAI, ImagingConfig, core, selfcal_measurement
    out = work / name
    copies, solves = [], []
    if calls is not None:
        calls.update(copies=copies, solves=solves)
    copy, gaincal = core._copy_ms, core.casatasks.gaincal

    def copy_ms(src, dst):
        copy(src, dst)
        base = os.path.basename(str(dst))
        if base.endswith("_applycal.tmp.ms"):
            stage = int(base.split("_")[1])
            copies.append(stage)
            if damage is not None:
                damage(str(dst), stage, copies.count(stage))

    def solve(**kw):
        solves.append(dict(kw))
        result = gaincal(**kw)
        if after_gaincal is not None:
            after_gaincal(kw)
        return result

    with monkeypatch.context() as m:
        m.setattr(core, "_copy_ms", copy_ms)
        m.setattr(core.casatasks, "gaincal", solve)
        if evaluate is not None:
            m.setattr(core._solint, "evaluate_stage", evaluate(core._solint.evaluate_stage))
        if groups is not None:
            m.setattr(AJISAI, "_baseband_groups", groups(AJISAI._baseband_groups))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            aj = selfcal_measurement(
                ms, results_dir=str(out),
                imaging=ImagingConfig(mask_mode="user", user_mask=str(work / "region.crtf"), niter=1000,
                                      final_depth=()), **config)
    return types.SimpleNamespace(aj=aj, copies=copies, solves=solves,
                                 warnings=[str(w.message) for w in caught if "[AJISAI]" in str(w.message)])


def _tables(aj):
    """The solved table of each stage that has one."""
    return {s["stage"]: s["solve"]["table"] for s in aj.justification["stages"] if s.get("solve")}


def _minsnr(solves, stage):
    """The minsnr of the gaincal calls of a stage in their order (0: the table that the ML solution fills)."""
    return [kw["minsnr"] for kw in solves if os.path.basename(kw["caltable"]).startswith(f"sc{stage}.")]


def _empty(aj, stage):
    return (aj._stage(stage)["selection"] or {}).get("empty_solve")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    from tests.casa_sim import simulate_ms
    work = tmp_path_factory.mktemp("ajisai_empty_solve")
    ms = simulate_ms(str(work / "input.ms"), nchan=(2, 2), chan_mhz=(500.0, 500.0), scans=3, scan_s=120.0, int_s=6.0,
                     noise="10mJy", phase_rms_deg=40.0, seed=3)
    (work / "region.crtf").write_text(CRTF)
    patch = pytest.MonkeyPatch()
    try:
        clean = _run(work, ms, "clean", patch)
    finally:
        patch.undo()
    return types.SimpleNamespace(work=work, ms=ms, clean=clean)


# ---------------------------------------------------------------------------
# The comparison of a copy with its source
# ---------------------------------------------------------------------------
@pytest.fixture()
def pair(data, tmp_path):
    from ajisai import core
    src, dst = str(tmp_path / "a.ms"), str(tmp_path / "b.ms")
    core._copy_ms(data.ms, src)
    core._copy_ms(src, dst)
    return src, dst


def test_an_exact_copy_is_the_same(pair):
    from ajisai.core import compare_ms_copy
    rec = compare_ms_copy(*pair)
    assert rec["same"] is True and rec["columns"] == [] and rec["subtables"] == []


def test_the_changed_column_is_named(pair):
    from ajisai.core import compare_ms_copy
    _no_sigma(pair[1])
    rec = compare_ms_copy(*pair)
    assert rec["same"] is False and rec["columns"] == ["SIGMA"]


def test_equal_nans_are_the_same_values(pair):
    from ajisai.core import compare_ms_copy
    for ms in pair:
        _set_column(ms, "DATA", complex(np.nan, 0.0), rows=slice(0, 5))
    assert compare_ms_copy(*pair)["same"] is True


def test_a_model_written_into_the_copy_is_not_a_difference(pair):
    import casatasks
    from ajisai.core import compare_ms_copy
    casatasks.clearcal(vis=pair[1], addmodel=True)
    tb = _table(pair[1])
    try:
        assert "MODEL_DATA" in tb.colnames()
    finally:
        tb.close()
    assert compare_ms_copy(*pair, skip=("MODEL_DATA", "CORRECTED_DATA"))["same"] is True


def test_a_truncated_file_is_a_difference(pair):
    from ajisai.core import compare_ms_copy
    tb = _table(pair[1])
    try:
        n = next(v["SEQNR"] for v in tb.getdminfo().values() if "DATA" in v["COLUMNS"])
    finally:
        tb.close()
    name = max((f for f in os.listdir(pair[1]) if f.startswith(f"table.f{n}")),
               key=lambda f: os.path.getsize(os.path.join(pair[1], f)))
    os.truncate(os.path.join(pair[1], name), 0)
    rec = compare_ms_copy(*pair)
    assert rec["same"] is False and "DATA" in rec["columns"]


def test_a_changed_subtable_is_named(pair):
    from ajisai.core import compare_ms_copy
    _set_column(os.path.join(pair[1], "ANTENNA"), "POSITION", 0.0)
    rec = compare_ms_copy(*pair)
    assert rec["same"] is False and rec["columns"] == [] and rec["subtables"] == ["ANTENNA"]


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------
def test_a_normal_run_solves_each_stage_once_and_compares_nothing(data, monkeypatch):
    from ajisai import core

    def refuse(*args, **kw):
        raise AssertionError("a copy was compared in a run whose solves all have solutions")
    monkeypatch.setattr(core, "compare_ms_copy", refuse)
    run = _run(data.work, data.ms, "normal", monkeypatch)
    assert 2 in _tables(run.aj)
    assert len(run.copies) == len(set(run.copies)) == len(run.solves)
    assert all(_empty(run.aj, s["stage"]) is None for s in run.aj.justification["stages"] if s.get("selection"))


@pytest.mark.parametrize("stage", [1, 2])
def test_a_damaged_first_copy_changes_nothing_in_the_result(data, monkeypatch, stage):
    run = _run(data.work, data.ms, f"once{stage}", monkeypatch,
               damage=lambda ms, k, n: _no_sigma(ms) if (k, n) == (stage, 1) else None)
    assert run.copies.count(stage) == 2
    rec = _empty(run.aj, stage)
    assert rec["outcome"] == "solved_again" and len(rec["attempts"]) == 1
    first = rec["attempts"][0]
    assert first["comparison"]["same"] is False and first["comparison"]["columns"] == ["SIGMA"]
    assert first["copy"]["columns"]["SIGMA"]["zero"] == 1.0 and first["copy"]["columns"]["DATA"]["zero"] == 0.0
    assert first["copy"]["usable_rows"] > 0
    assert len([w for w in run.warnings if "solved again" in w]) == 1
    here, clean = _tables(run.aj), _tables(data.clean.aj)
    assert list(here) == list(clean)
    for k in clean:
        a, b = _read(here[k]), _read(clean[k])
        assert set(a) == set(b)
        for c in b:
            assert np.array_equal(a[c], b[c], equal_nan=b[c].dtype.kind in "fc"), (k, c)
    for a, b in zip(run.aj.justification["stages"], data.clean.aj.justification["stages"]):
        assert a["status"] == b["status"]
        if b.get("image"):
            assert np.array_equal(_pixels(a["image"]), _pixels(b["image"]), equal_nan=True), b["stage"]


def test_a_damaged_noise_spectrum_is_found(data, tmp_path, monkeypatch):
    """gaincal takes SIGMA_SPECTRUM where the MS has it; SIGMA is then unused and stays good."""
    import casatasks
    ms = str(tmp_path / "spectrum.ms")
    shutil.copytree(data.ms, ms)
    casatasks.initweights(vis=ms, wtmode="weight", dowtsp=True)
    tb = _table(ms, nomodify=False)
    try:
        if "SIGMA_SPECTRUM" not in tb.colnames():
            tb.addcols({"SIGMA_SPECTRUM": dict(tb.getcoldesc("WEIGHT_SPECTRUM"), dataManagerGroup="SigmaSpectrum",
                                               comment="sigma")})
        for i in range(tb.nrows()):
            tb.putcell("SIGMA_SPECTRUM", i, 1.0 / np.sqrt(tb.getcell("WEIGHT_SPECTRUM", i)))
    finally:
        tb.close()
    run = _run(data.work, ms, "spectrum", monkeypatch,
               damage=lambda x, k, n: _set_column(x, "SIGMA_SPECTRUM", 0.0) if (k, n) == (1, 1) else None)
    rec = _empty(run.aj, 1)
    assert run.copies.count(1) == 2 and rec["outcome"] == "solved_again"
    assert rec["attempts"][0]["comparison"]["columns"] == ["SIGMA_SPECTRUM"]
    assert rec["attempts"][0]["copy"]["columns"]["SIGMA_SPECTRUM"]["zero"] == 1.0
    assert rec["attempts"][0]["copy"]["columns"]["SIGMA"]["zero"] == 0.0


@pytest.mark.parametrize("stage", [1, 2])
def test_a_copy_that_differs_twice_stops_the_run(data, monkeypatch, stage):
    from ajisai import core
    calls = {}
    with pytest.raises(core.MSCopyError, match="SIGMA") as failure:
        _run(data.work, data.ms, f"always{stage}", monkeypatch, calls=calls,
             damage=lambda ms, k, n: _no_sigma(ms) if k == stage else None)
    assert core.is_io_failure(failure.value)
    assert calls["copies"].count(stage) == 2


@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize("value, share", [(0.0, 0.01), (100.0, 0.5)])
def test_a_damaged_second_copy_stops_the_run_before_it_is_used(data, monkeypatch, stage, value, share):
    """The first copy gives no solution. A few zero rows in the second would leave all solutions, but wrong ones; many
    strong ones would end the stage in its evaluation, without a solve."""
    from ajisai import core
    calls, before = {}, []

    def damage(ms, k, n):
        if (k, n) == (stage, 1):
            _no_sigma(ms)
        elif (k, n) == (stage, 2):
            tb = _table(ms)
            rows = tb.nrows()
            tb.close()
            _set_column(ms, "DATA", value, rows=slice(0, int(share * rows)))
            before.append(len(calls["solves"]))
    with pytest.raises(core.MSCopyError, match="DATA"):
        _run(data.work, data.ms, f"second{stage}_{value:g}", monkeypatch, calls=calls, damage=damage)
    assert calls["copies"].count(stage) == 2 and before == [len(calls["solves"])]


@pytest.mark.parametrize("solver, first, second", [
    ("casa", None, None), ("ml", None, None), ("ml", "SIGMA", None), ("ml", None, "SIGMA"), ("ml", "SIGMA", "WEIGHT")])
def test_two_empty_solves_are_decided_by_the_second_copy(data, monkeypatch, solver, first, second):
    """gaincal gives no table for stage 2 at all; ``first`` and ``second``: the column damaged in each copy."""
    from ajisai import GainCalConfig, core

    def drop(kw):
        if os.path.basename(kw["caltable"]).startswith("sc2."):
            shutil.rmtree(kw["caltable"], ignore_errors=True)

    def damage(ms, k, n):
        column = {1: first, 2: second}.get(n) if k == 2 else None
        if column:
            _set_column(ms, column, 0.0)
    calls, name = {}, f"dropped_{solver}_{first}_{second}"
    cfg = GainCalConfig(phase_solver=solver)
    kw = dict(damage=damage, after_gaincal=drop, calls=calls, gaincal=cfg)
    # with the ML solution every attempt solves the table to fill first, then falls back to gaincal's own minsnr
    each = [cfg.minsnr] if solver == "casa" else [0.0, cfg.minsnr]
    if second:
        with pytest.raises(core.MSCopyError, match=second) as failure:
            _run(data.work, data.ms, name, monkeypatch, **kw)
        assert core.is_io_failure(failure.value)
        assert calls["copies"].count(2) == 2 and _minsnr(calls["solves"], 2) == each       # the second is not solved
        return
    run = _run(data.work, data.ms, name, monkeypatch, **kw)
    assert run.copies.count(2) == 2 and _minsnr(run.solves, 2) == 2 * each
    st = run.aj._stage(2)
    rec = _empty(run.aj, 2)
    assert st["status"] == "rejected" and rec["outcome"] == "rejected"
    assert [a["comparison"]["same"] for a in rec["attempts"]] == [first is None, True]
    assert rec["attempts"][0]["comparison"]["columns"] == ([first] if first else [])
    assert "predicted" in st["reason"] and "no solution" in st["reason"]
    assert len([w for w in run.warnings if st["reason"] in w]) == 1
    # the run goes on to its end with stage 1, and says so where a calling pipeline looks
    best = run.aj.justification["best"]["iteration"]
    assert run.aj.metrics[best]["iteration"] == 1 and os.path.isdir(run.aj.final_ms)
    assert run.aj.justification["selfcal"]["empty_solves"] == [{"stage": 2, "outcome": "rejected"}]


def test_a_stage_rejected_by_its_data_or_image_is_no_empty_solve(data):
    others = [s for s in data.clean.aj.justification["stages"] if s["status"] == "rejected"]
    assert others and all("empty_solve" not in s["selection"] for s in others)
    assert not data.clean.aj.justification["selfcal"].get("empty_solves")


def test_a_minsnr_above_the_predicted_snr_is_not_an_empty_solve(data, monkeypatch):
    from ajisai import GainCalConfig
    run = _run(data.work, data.ms, "minsnr", monkeypatch, gaincal=GainCalConfig(phase_solver="casa", minsnr=1e8))
    assert run.copies.count(1) == 1 and _empty(run.aj, 1) is None
    assert "no usable solution" in run.aj._stage(1)["reason"]


# ---------------------------------------------------------------------------
# Solves per baseband
# ---------------------------------------------------------------------------
def _per_baseband(evaluate):
    def call(stage, *args, **kw):
        if stage >= 2 and not kw.get("only_eb"):
            kw.update(combine_spw="bb", spw_modes=None)
        return evaluate(stage, *args, **kw)
    return call


def _swapped(groups):
    def call(self, state):
        g = groups(self, state)
        return dict(zip(sorted(g), [g[k] for k in sorted(g, reverse=True)]))
    return call


@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize("keep", [0.5, 0.0])
def test_a_cut_copy_stops_before_the_solve(data, monkeypatch, stage, keep):
    """Half a data file gives fewer solutions and no error in gaincal: the copy itself must stop the run."""
    from ajisai import core
    copytree, cut = shutil.copytree, []

    def copy(src, dst, *args, **kwargs):
        out = copytree(src, dst, *args, **kwargs)
        if os.path.basename(str(dst)) == f"selfcal_{stage}_applycal.tmp.ms":
            name = max((f for f in os.listdir(dst) if os.path.isfile(os.path.join(dst, f))),
                       key=lambda f: os.path.getsize(os.path.join(dst, f)))
            size = os.path.getsize(os.path.join(dst, name))
            os.truncate(os.path.join(dst, name), int(keep * size))
            cut.append((name, size))
        return out

    monkeypatch.setattr(core.shutil, "copytree", copy)
    with pytest.raises(core.MSCopyError) as failure:
        _run(data.work, data.ms, f"cut{stage}_{keep:g}", monkeypatch)
    assert len(cut) == 1
    assert cut[0][0] in str(failure.value) and str(cut[0][1]) in str(failure.value)
    assert core.is_io_failure(failure.value)


@pytest.mark.parametrize("empty", [None, 1, 2])
def test_the_order_of_the_basebands_does_not_decide(tmp_path, monkeypatch, empty):
    """The baseband ``empty`` keeps three antennas, too few for gaincal: it writes no row for it."""
    from tests.casa_sim import simulate_ms
    from tests.test_casa_spwmap import _name_basebands
    spws = {None: [], 1: [0, 1], 2: [2, 3]}[empty]
    ms = simulate_ms(str(tmp_path / "input.ms"), freq_ghz=(230.0, 232.0, 244.0, 246.0), nchan=(2, 2, 2, 2),
                     chan_mhz=(500.0,) * 4, scans=3, scan_s=120.0, int_s=6.0, noise="10mJy", phase_rms_deg=40.0, seed=3)
    _name_basebands(ms, {0: 1, 1: 1, 2: 2, 3: 2})
    (tmp_path / "region.crtf").write_text(CRTF)
    tb = _table(ms)
    try:
        rows = np.isin(tb.getcol("DATA_DESC_ID"), spws) & ~((tb.getcol("ANTENNA1") < 3) & (tb.getcol("ANTENNA2") < 3))
    finally:
        tb.close()
    _set_column(ms, "FLAG", True, rows=rows)

    runs = [_run(tmp_path, ms, f"order{i}", monkeypatch, evaluate=_per_baseband, groups=g)
            for i, g in enumerate((None, _swapped))]
    for run in runs:
        st = run.aj._stage(2)
        assert len([kw for kw in run.solves if os.path.basename(kw["caltable"]) == "sc2.pcal"]) == 2
        assert st["status"] != "rejected", st.get("reason")
        assert run.copies.count(2) == 1 and _empty(run.aj, 2) is None
    a, b = (_read(_tables(run.aj)[2]) for run in runs)
    solved = set(np.unique(a["SPECTRAL_WINDOW_ID"]).tolist())
    assert solved and not solved & set(spws)
    for c in a:
        assert np.array_equal(a[c], b[c], equal_nan=a[c].dtype.kind in "fc"), c
