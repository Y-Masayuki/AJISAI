"""
The line re-solve of the amplitude stage, without CASA: the gates of
the engine's table copied, only the values solved again on the line data, normalised per EB and solved spw group; the
entry point ``core.amplitude_resolve`` with CASA stand-ins (copy, model, one read, the engine table's rows matched to
the units, gaincal skeleton, write, label spwmap, removal of the copy).
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from ajisai import ampstage as am
from ajisai import core
from ajisai import mlphase
from ajisai import solint as so
from tests import ampstage_sim as sim
from tests.test_selfcal_bookkeeping import Recorder


def _setup(**kw):
    vs, truth = sim.simulate(**kw)
    geom = so.geometry(vs)
    return vs, truth, geom, so._s_rows(vs, so.noise_scale(vs, geom))


def _rows(vs, keep):
    """The summary of the rows ``keep`` (every per-row array cut the same way)."""
    n = vs.time.size
    kw = {}
    for f in dataclasses.fields(vs):
        v = getattr(vs, f.name)
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n:
            kw[f.name] = v[keep]
        elif isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[1] == n:
            kw[f.name] = v[:, keep]
    return dataclasses.replace(vs, **kw)


def _engine(vs, geom, s_rows, sigma):
    """The engine's solution on the continuum (its gates)."""
    return am.solve_amplitudes(vs, geom, am.eb_candidate(geom), "all", {0: sigma}, s_rows)


def test_on_the_same_data_the_resolve_is_the_engines_solution():
    vs, truth, geom, s_rows = _setup(n_ant=12, n_scans=3, n_int=8, sigma_amp=0.03, r=200.0, seed=7)
    eng = _engine(vs, geom, s_rows, 0.03)
    assert eng["good"].sum() > 6
    res = am.resolve_amplitudes(vs, geom, am.eb_candidate(geom), "all", eng["good"], s_rows)
    np.testing.assert_allclose(res["amplitude"], eng["amplitude"], rtol=1e-12)
    assert np.array_equal(res["good"], eng["good"]) and not res["lost"].any()


def test_the_gates_are_copied_and_only_the_values_solved_again():
    vs, truth, geom, s_rows = _setup(n_ant=12, n_scans=3, n_int=8, sigma_amp=0.03, r=1e5, seed=11)
    eng = _engine(vs, geom, s_rows, 0.03)
    gates = eng["good"].copy()
    gates[0, 4] = False                       # a solution the engine did not apply (its gate, an outlier)
    # other data of the same observations (the lines: other channels, other noise), the same antenna errors
    rng = np.random.default_rng(3)
    line = dataclasses.replace(vs, y=vs.y * (1.0 + 1e-4 * rng.standard_normal(vs.y.size)))
    res = am.resolve_amplitudes(line, so.geometry(line), am.eb_candidate(geom), "all", gates)
    assert not res["good"][0, 4] and res["amplitude"][0, 4] == 1.0       # not applied: amplitude 1, not re-gated
    assert res["good"].sum() == gates.sum()
    # the values are solved again (they differ from the engine's) and normalised: W-weighted mean ln a = 0
    assert not np.allclose(res["amplitude"][res["good"]], eng["amplitude"][res["good"]], rtol=0, atol=1e-12)
    W, good = res["W"][0], res["good"][0]
    assert np.sum(W[good] * np.log(res["amplitude"][0][good])) / np.sum(W[good]) == pytest.approx(0.0, abs=1e-12)
    lna = truth["ln_a"][0][0, 0]
    ref = lna - np.sum(W[good] * lna[good]) / np.sum(W[good])
    np.testing.assert_allclose(np.log(res["amplitude"][0][good]), ref[good], atol=2e-3)
    m = res["normalisation"][(0, -1)]
    assert m["geometric_mean_after"] == pytest.approx(1.0, abs=1e-12)


def test_a_solution_the_line_data_cannot_give_is_lost_and_counted():
    vs, truth, geom, s_rows = _setup(n_ant=10, n_scans=2, n_int=6, sigma_amp=0.03, r=1e4, seed=13)
    eng = _engine(vs, geom, s_rows, 0.03)
    assert eng["good"][0, 2]
    line = _rows(vs, (vs.a1 != 2) & (vs.a2 != 2))        # antenna 2 has no line data (flagged, say)
    lg = so.geometry(line)
    units = so.solution_units(line, lg, am.eb_candidate(lg), "all")
    res = am.resolve_amplitudes(line, lg, am.eb_candidate(lg), "all", eng["good"], units=units)
    assert res["lost"][0, 2] and not res["good"][0, 2] and res["amplitude"][0, 2] == 1.0
    summ = am.resolve_summary(res, 0)
    assert summ["n_lost"] == 1 and summ["n_applied"] == int(eng["good"].sum()) - 1
    assert set(summ["normalisation"]["ln_c"]) == {"all spws"}
    with pytest.raises(ValueError, match="shape"):
        am.resolve_amplitudes(line, lg, am.eb_candidate(lg), "all", np.ones((3, 3), bool))


def test_engine_gate_mask_from_table_rows():
    j = np.array([0, 0, 1, 1, 0])
    ok = np.array([True, True, True, True, False])
    ant = np.array([0, 1, 0, 1, 2])
    flagged = np.array([False, True, False, False, False])
    good, rec = am.engine_gate_mask(j, ok, ant, flagged, 2, 3)
    assert good.tolist() == [[True, False, False], [True, True, False]]
    assert rec == {"n_rows": 5, "n_matched": 4, "n_applied_rows": 3, "n_applied_unmatched": 1}


class _Table:
    """casatools.table stand-in: the engine's amplitude table as columns."""

    def __init__(self, cols):
        self.cols = cols

    def open(self, path, nomodify=True):
        pass

    def getcol(self, name):
        return self.cols[name]

    def nrows(self):
        return len(self.cols["ANTENNA1"])

    def close(self):
        pass


def _engine_table_cols(vs, geom, sol):
    """A gaincal-like table of ``sol``: one row per unit and antenna, CPARAM the amplitude, FLAG not applied."""
    units = sol["units"]
    rows = [(u, a) for u in range(units.time.size) for a in range(vs.n_ant)]
    spw_of = mlphase.unit_spws(vs, units)
    t = np.array([units.time[u] for u, a in rows])
    obs = np.array([units.obs[u] for u, a in rows])
    spw = np.array([int(np.flatnonzero(spw_of[u])[0]) for u, a in rows])
    ant = np.array([a for u, a in rows])
    flag = np.array([not sol["good"][u, a] for u, a in rows])
    return {"TIME": t, "OBSERVATION_ID": obs, "SPECTRAL_WINDOW_ID": spw, "ANTENNA1": ant,
            "ANTENNA2": np.full_like(ant, -1), "FLAG": np.tile(flag[None, None, :], (2, 1, 1))}


def test_the_entry_point_writes_the_resolved_table_and_removes_its_copy(tmp_path, monkeypatch):
    vs, truth, geom, s_rows = _setup(n_ant=12, n_scans=3, n_int=8, sigma_amp=0.03, r=200.0, seed=7)
    eng = _engine(vs, geom, s_rows, 0.03)
    events, written = [], {}
    tasks = Recorder()
    monkeypatch.setattr(core, "casatasks", tasks)
    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=lambda: _Table(_engine_table_cols(vs, geom, eng))))
    monkeypatch.setattr(core, "get_antenna_rows", lambda path: (vs.antenna_names, [], []))
    monkeypatch.setattr(core, "_require_casa", lambda: None)
    monkeypatch.setattr(core, "_field_id_for", lambda vis, field: 0)
    monkeypatch.setattr(core, "_copy_ms", lambda src, dst: events.append(("copy", str(src), str(dst))))
    monkeypatch.setattr(core, "_safe_rmtree_path", lambda p, reason=None: events.append(("rm", str(p))))
    monkeypatch.setattr(core, "predict_model_column",
                        lambda vis, fid, models, nterms, reffreq, **kw: events.append(("model", str(vis), kw))
                        or {"method": "tclean" if kw.get("gridder") != "standard" else "ft"})
    monkeypatch.setattr(core, "model_column_problems", lambda vis, fid: [])
    monkeypatch.setattr(core, "read_vis_summary", lambda path, fid, band_halves=False: events.append(("read", path))
                        or vs)

    def write(table, state, sol, int_time):
        written["sol"] = sol
        return {"pass": True, "table": str(table)}
    monkeypatch.setattr(core, "write_amplitude_caltable", write)
    monkeypatch.setattr(core, "_amplitude_spwmap", lambda table, state, mode: None)
    out = core.amplitude_resolve("lines.ms", engine_table="amp.acal", candidate="EB", model_images=["m.tt0", "m.tt1"],
                                 results_dir=str(tmp_path / "res"), nterms=2, reffreq_hz=2.3e11, eb_names={0: "X1"},
                                 gridder="mosaic", cell=0.02, imsize=[512, 512], phasecenter="ICRS 1.0rad 0.5rad")
    recv = str(tmp_path / "res" / core.AMP_LINE_FILES["receiving"])
    kinds = [e[0] for e in events]
    assert kinds[:2] == ["rm", "rm"] and ("copy", "lines.ms", recv) in events and events[-1] == ("rm", recv)
    model = [e for e in events if e[0] == "model"][0]
    assert model[1] == recv and model[2]["gridder"] == "mosaic" and model[2]["imsize"] == [512, 512]
    gc, = tasks.named("gaincal")
    assert gc["vis"] == recv and gc["calmode"] == "ap" and gc["minsnr"] == 0.0 and gc["combine"] == "scan,spw"
    assert tasks.named("applycal") == [] and tasks.named("split") == []          # nothing applied here
    # the engine's gates through its table's rows, the values solved again on these data (the same data here)
    np.testing.assert_allclose(written["sol"]["amplitude"], eng["amplitude"], rtol=1e-12)
    assert out["table"] == str(tmp_path / "res" / core.AMP_LINE_FILES["table"])
    ap = out["applycal"]
    assert ap["interp"] == core.AMP_APPLYCAL_INTERP and ap["calwt"] is False and ap["applymode"] == "calonly"
    assert ap["spwmap"] == [] and ap["spw_mode"] == "all"
    rec = out["record"]
    audit = rec["reference"]["casa_references"]
    assert audit["unrecorded_count"] == int(eng["good"].sum()) > 0
    assert audit["counts_by_id"] == [0] * vs.n_ant and audit["fallbacks"] == []
    assert rec["candidate"] == "EB" and rec["gate_rows"]["n_applied_rows"] == int(eng["good"].sum())
    assert rec["per_eb"]["X1"]["n_applied"] == int(eng["good"].sum()) and rec["per_eb"]["X1"]["n_lost"] == 0
    with pytest.raises(ValueError, match="unknown candidate"):
        core.amplitude_resolve("lines.ms", engine_table="amp.acal", candidate="nope", model_images=["m"],
                               results_dir=str(tmp_path / "res2"))


def test_a_failed_write_gives_no_table(tmp_path, monkeypatch):
    vs, truth, geom, s_rows = _setup(n_ant=8, n_scans=2, n_int=6, sigma_amp=0.03, r=200.0, seed=17)
    eng = _engine(vs, geom, s_rows, 0.03)
    monkeypatch.setattr(core, "casatasks", Recorder())
    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=lambda: _Table(_engine_table_cols(vs, geom, eng))))
    monkeypatch.setattr(core, "get_antenna_rows", lambda path: (vs.antenna_names, [], []))
    monkeypatch.setattr(core, "_require_casa", lambda: None)
    monkeypatch.setattr(core, "_field_id_for", lambda vis, field: 0)
    monkeypatch.setattr(core, "_copy_ms", lambda src, dst: None)
    monkeypatch.setattr(core, "_safe_rmtree_path", lambda p, reason=None: None)
    monkeypatch.setattr(core, "predict_model_column", lambda *a, **k: {"method": "ft"})
    monkeypatch.setattr(core, "model_column_problems", lambda vis, fid: [])
    monkeypatch.setattr(core, "read_vis_summary", lambda path, fid, band_halves=False: vs)
    monkeypatch.setattr(core, "write_amplitude_caltable", lambda *a: {"pass": False, "reason": "flags differ"})
    out = core.amplitude_resolve("lines.ms", engine_table="amp.acal", candidate="EB", model_images=["m"],
                                 results_dir=str(tmp_path / "res"))
    assert out["table"] is None and out["applycal"] is None and out["write_check"]["pass"] is False
