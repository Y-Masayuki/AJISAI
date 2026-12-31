"""
The last accepted phase stage solved once more against a later model, on real CASA tables.

Marked ``casa``. One simulated execution block with antenna phase errors in DATA; the noise-free simulations of the
same rows give the two models: ``old`` the central component alone (the model the stage was solved against),
``new`` the central and the offset component (the final model). The engine's stage is gaincal against the old model
(one solution per EB, per spw, per polarisation) with two solutions flagged afterwards (gates). The model prediction
is replaced by copying the noise-free columns, so ``core.phase_resolve`` runs everything else for real: the copy, both
reads, the comparison, gaincal again, the gate flags copied, the removal of the copy.

* the comparison is recorded with its four held-out values V = -ln C and a reason; the input MS does not change and the
  receiving copy is gone;
* when the decision is "apply", the table has the engine's rows and every gate of the engine, and its values are
  solved against the final model (they differ from the engine's);
* a stage gaincal cannot write again in one call (an ML-solved stage) gets no table even when the test favours it.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pytest

from tests.test_casa_ampstage import _model_from

pytestmark = pytest.mark.casa

SOLVE = {"solint": "inf", "combine": "scan", "refant": "", "gaintype": "G", "calmode": "p", "minsnr": 3.0,
         "minblperant": 4, "solnorm": False,
         "applycal": {"interp": "linearPDperobs", "applymode": "calonly", "calwt": False, "spwmap": []}}
SELECTION = {"chosen": "EB", "chosen_combine_spw": "spw", "chosen_interp": "linear",
             "phase_solver": {"solver": "casa"}}
GATED = ((0, 3), (1, 6))        # (spw, antenna) of the solutions the engine's gates flagged
HALF_GATED = (0, 8)             # (spw, antenna) whose first polarisation only the engine flagged


def _fingerprint(ms):
    import casatools
    tb = casatools.table()
    tb.open(ms)
    try:
        h = hashlib.sha1()
        for c in ("DATA", "FLAG", "WEIGHT", "UVW"):
            h.update(np.ascontiguousarray(tb.getcol(c)).tobytes())
        return h.hexdigest(), sorted(tb.colnames())
    finally:
        tb.close()


def _flags(path):
    import casatools
    tb = casatools.table()
    tb.open(path)
    try:
        spw, ant, fl = tb.getcol("SPECTRAL_WINDOW_ID"), tb.getcol("ANTENNA1"), np.asarray(tb.getcol("FLAG"), bool)
    finally:
        tb.close()
    return {(int(s), int(a)): fl[:, 0, k] for k, (s, a) in enumerate(zip(spw, ant))}


def _table(path):
    """(spw, antenna) -> (phase per polarisation, flagged) of a one-solution-per-EB phase table."""
    import casatools
    tb = casatools.table()
    tb.open(path)
    try:
        spw, ant = tb.getcol("SPECTRAL_WINDOW_ID"), tb.getcol("ANTENNA1")
        cp, fl = tb.getcol("CPARAM"), np.asarray(tb.getcol("FLAG"), bool)
    finally:
        tb.close()
    return {(int(s), int(a)): (np.angle(cp[:, 0, k]), bool(fl[:, :, k].all())) for k, (s, a) in enumerate(zip(spw, ant))}


@pytest.fixture(scope="module")
def stage(tmp_path_factory):
    import shutil

    import casatasks
    import casatools
    from tests.casa_sim import DEFAULT_SOURCE, simulate_ms

    work = tmp_path_factory.mktemp("ajisai_phase_resolve")
    kw = dict(nchan=(8, 8), chan_mhz=(62.5, 62.5), freq_ghz=(230.0, 232.0), scans=3, scan_s=120.0, int_s=6.0,
              shared_scans=True, seed=21)
    obs = simulate_ms(str(work / "obs.ms"), noise="2mJy", phase_rms_deg=40.0, **kw)
    models = {"old": simulate_ms(str(work / "old.ms"), noise="1e-7Jy", phase_rms_deg=0.0,
                                 source=DEFAULT_SOURCE[:1], **kw),
              "new": simulate_ms(str(work / "new.ms"), noise="1e-7Jy", phase_rms_deg=0.0, **kw)}
    eng_vis = str(work / "engine_solve.ms")
    shutil.copytree(obs, eng_vis)
    _model_from(models["old"], eng_vis)
    table = str(work / "sc1.pcal")
    casatasks.gaincal(vis=eng_vis, caltable=table, solint="inf", combine="scan", refant="", minblperant=4,
                      minsnr=3.0, gaintype="G", calmode="p", solnorm=False)
    tb = casatools.table()
    tb.open(table, nomodify=False)
    try:
        spw, ant = tb.getcol("SPECTRAL_WINDOW_ID"), tb.getcol("ANTENNA1")
        fl = np.asarray(tb.getcol("FLAG"), bool)
        for s, a in GATED:
            fl[:, :, (spw == s) & (ant == a)] = True
        fl[0, :, (spw == HALF_GATED[0]) & (ant == HALF_GATED[1])] = True
        tb.putcol("FLAG", fl)
    finally:
        tb.close()
    return {"in": obs, "models": models, "table": table, "work": work}


def _resolve(st, results_dir, monkeypatch, *, force_apply=False, selection=None):
    from ajisai import core
    from ajisai import solint as so

    def predict(vis, fid, images, nterms, reffreq, **kw):
        _model_from(st["models"][images[0]], vis)
        return {"method": "the noise-free simulation of the same rows", "model": images[0]}

    monkeypatch.setattr(core, "predict_model_column", predict)
    if force_apply:
        real = so.model_resolve_compare

        def forced(*a, **k):
            r = real(*a, **k)
            return dict(r, decision="apply", acceptance=dict(r["acceptance"], accept=True,
                                                             reason="forced in the test"))
        monkeypatch.setattr(core._solint, "model_resolve_compare", forced)
    return core.phase_resolve(st["in"], stage=1, solve=SOLVE, selection=selection or SELECTION,
                              engine_table=st["table"], model_images_old=["old"], model_images_new=["new"],
                              results_dir=str(results_dir))


def test_the_comparison_is_recorded_and_nothing_changes(stage, tmp_path, monkeypatch):
    before = _fingerprint(stage["in"])
    out = _resolve(stage, tmp_path / "res", monkeypatch)
    rec = out["record"]
    assert rec["decision"] in ("apply", "keep") and rec["reason"]
    v = rec["compare"]["V"]
    assert set(v) == {"old_solve_old_model", "old_solve_new_model", "new_solve_old_model", "new_solve_new_model"}
    assert all(x is not None and np.isfinite(x) for x in v.values())
    assert rec["compare"]["sigma"] is not None and rec["compare"]["n_jackknife"] > 2
    assert {m["model"] for m in out["model"].values()} == {"old", "new"}
    assert _fingerprint(stage["in"]) == before
    assert not os.path.exists(out["files"]["receiving"])
    if rec["decision"] == "keep":
        assert out["table"] is None and not os.path.exists(out["files"]["table"])


def test_an_applied_resolve_keeps_the_engines_gates_and_solves_the_values_again(stage, tmp_path, monkeypatch):
    before = _fingerprint(stage["in"])
    out = _resolve(stage, tmp_path / "res", monkeypatch, force_apply=True)
    assert out["table"] and os.path.exists(out["table"]), (out["record"]["reason"], out["record"].get("gate_rows"))
    assert out["applycal"] == SOLVE["applycal"]
    eng, res = _table(stage["table"]), _table(out["table"])
    assert set(eng) == set(res)
    for k in GATED:
        assert eng[k][1] and res[k][1]
    assert {k for k, x in eng.items() if x[1]} <= {k for k, x in res.items() if x[1]}
    gates = out["record"]["gate_rows"]
    assert gates["one_to_one"] and gates["n_problems"] == 0 and gates["max_time_shift_s"] < 30.0
    fe, fr = _flags(stage["table"]), _flags(out["table"])
    assert fe[HALF_GATED][0] and not fe[HALF_GATED][1]
    assert fr[HALF_GATED][0] and not fr[HALF_GATED][1]       # the engine's flag of one polarisation, copied alone
    assert all((fr[k] | ~fe[k]).all() for k in fe)            # every engine flag is in the new table
    d = np.concatenate([np.angle(np.exp(1j * (res[k][0] - eng[k][0]))) for k in eng
                        if not eng[k][1] and not res[k][1]])
    assert 1e-5 < np.max(np.abs(d)) < 0.5, d      # solved against another model: moved, but not wildly
    assert _fingerprint(stage["in"]) == before
    assert not os.path.exists(out["files"]["receiving"])


def test_a_stage_gaincal_cannot_write_again_gets_no_table(stage, tmp_path, monkeypatch):
    sel = dict(SELECTION, phase_solver={"solver": "ml"})
    out = _resolve(stage, tmp_path / "res", monkeypatch, force_apply=True, selection=sel)
    rec = out["record"]
    assert out["table"] is None and rec["decision"] == "keep"
    assert "ml" in rec["table_not_writable"] and "no table" in rec["reason"]
    assert not os.path.exists(out["files"]["table"])


def test_the_resolve_never_overwrites_its_inputs(stage, tmp_path, monkeypatch):
    from ajisai import core
    res = tmp_path / "res"
    res.mkdir()
    with pytest.raises(ValueError, match="own files"):
        core.phase_resolve(stage["table"], stage=1, solve=SOLVE, selection=SELECTION,
                           engine_table=str(res / core.PHASE_RESOLVE_FILES["table"]), model_images_old=["old"],
                           model_images_new=["new"], results_dir=str(res))


def test_a_name_on_two_rows_compares_with_its_first_row_and_gaincal_gets_the_name(stage, tmp_path, monkeypatch):
    """A stage recorded by name alone, the name on two ANTENNA rows (an antenna on another pad in another execution
    block of a concatenation): the comparison uses the first row and gaincal gets the name, as the stage's own solve."""
    import shutil
    import sys

    import casatools
    vis, table = str(tmp_path / "shared.ms"), str(tmp_path / "shared.pcal")
    shutil.copytree(stage["in"], vis)
    shutil.copytree(stage["table"], table)
    for path in (vis, table):
        tb = casatools.table()
        tb.open(path + "/ANTENNA", nomodify=False)
        try:
            names = list(tb.getcol("NAME"))
            tb.putcell("NAME", 5, names[2])
        finally:
            tb.close()
    monkeypatch.setattr(sys.modules[__name__], "SOLVE", dict(SOLVE, refant=names[2]))
    out = _resolve(dict(stage, table=table, **{"in": vis}), tmp_path / "res", monkeypatch, force_apply=True)
    rec = out["record"]
    assert rec["refant_id"] == 2 and rec["refant_rows"] == [2, 5] and rec["refant_id_from"] == "first row of the name"
    assert rec["gaincal_refant"] == names[2]
    assert out["table"] and os.path.exists(out["table"]), (rec["reason"], rec.get("gate_rows"))
    assert rec["gate_rows"]["one_to_one"]
