"""
The line re-solve of the amplitude stage on real CASA tables.

Marked ``casa``. The fixture of ``test_casa_ampstage`` (two simulated EBs with static antenna amplitude errors, the
model in MODEL_DATA, an engine table with two solutions of the first EB not applied) is the engine's stage; its input
MS stands for the lines' re-solve data. The model prediction is the fixture's MODEL_DATA (the receiving copy carries
it), so ``core.amplitude_resolve`` runs everything else for real: the copy, the read, the units of the candidate "EB",
the engine table's rows matched to the units, the gaincal skeleton, the write and its checks, the label spwmap, the
removal of the copy.

* on the same data, the resolved table equals the engine's: the same flags (the gates copied, not re-gated) and the
  same amplitudes to the table's single precision;
* with a line's channels flagged (a cut-out), the gates are still the engine's, the values move by a fraction of the
  antenna errors, and the receiving copy is gone.
"""
from __future__ import annotations

import os
import shutil

import numpy as np
import pytest

from tests.test_casa_ampstage import stage  # noqa: F401  (the module fixture, used by name)

pytestmark = pytest.mark.casa


def _table(path):
    """(observation, antenna) -> (amplitude, flagged) of an amplitude table (one solution per EB)."""
    import casatools
    tb = casatools.table()
    tb.open(path)
    try:
        obs, ant = tb.getcol("OBSERVATION_ID"), tb.getcol("ANTENNA1")
        cp, fl = tb.getcol("CPARAM"), np.asarray(tb.getcol("FLAG"), bool)
    finally:
        tb.close()
    return {(int(o), int(a)): (float(np.abs(cp[0, 0, k])), bool(fl[:, :, k].all()))
            for k, (o, a) in enumerate(zip(obs, ant))}


def _resolve(vis, engine_table, results_dir, monkeypatch):
    from ajisai import core
    monkeypatch.setattr(core, "predict_model_column",
                        lambda vis, fid, models, nterms, reffreq, **kw: {"method": "the fixture's MODEL_DATA"})
    return core.amplitude_resolve(str(vis), engine_table=str(engine_table), candidate="EB", model_images=["unused"],
                                  results_dir=str(results_dir), eb_names={0: "EB0", 1: "EB1"})


def test_on_the_same_data_the_resolved_table_is_the_engines(stage, tmp_path, monkeypatch):  # noqa: F811
    out = _resolve(stage["in"], stage["table"], tmp_path / "res", monkeypatch)
    assert out["table"] and out["write_check"]["pass"], out["write_check"]
    assert out["applycal"]["applymode"] == "calonly" and out["applycal"]["calwt"] is False
    eng, res = _table(stage["table"]), _table(out["table"])
    assert set(eng) == set(res)
    assert {k for k, v in eng.items() if v[1]} == {k for k, v in res.items() if v[1]}     # the gates, copied
    for k in stage["dropped"]:
        assert res[(0, k)][1]
    d = np.array([np.log(res[k][0] / eng[k][0]) for k in eng if not eng[k][1]])
    assert np.max(np.abs(d)) < 1e-6, d          # the same data, the same solution (CPARAM is single precision)
    rec = out["record"]
    assert rec["gate_rows"]["n_applied_unmatched"] == 0
    assert rec["per_eb"]["EB0"]["n_lost"] == 0 and rec["per_eb"]["EB1"]["n_lost"] == 0
    assert not os.path.exists(out["files"]["receiving"])


def test_a_line_flagged_keeps_the_gates_and_moves_the_values_a_little(stage, tmp_path, monkeypatch):  # noqa: F811
    import casatasks
    vis = str(tmp_path / "lines.ms")
    shutil.copytree(stage["in"], vis)
    casatasks.flagdata(vis=vis, mode="manual", spw="0:2~5", flagbackup=False)       # a line's cut-out
    out = _resolve(vis, stage["table"], tmp_path / "res", monkeypatch)
    assert out["table"] and out["write_check"]["pass"], out["write_check"]
    eng, res = _table(stage["table"]), _table(out["table"])
    assert {k for k, v in eng.items() if v[1]} == {k for k, v in res.items() if v[1]}
    d = np.array([np.log(res[k][0] / eng[k][0]) for k in eng if not eng[k][1]])
    assert np.sqrt(np.mean(d ** 2)) < 0.1 * 0.03, d    # far below the 3 % antenna errors (first run: 1.2e-4 rms)
    assert not os.path.exists(out["files"]["receiving"])
