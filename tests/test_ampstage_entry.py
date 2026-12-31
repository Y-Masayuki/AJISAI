"""
The amplitude stage's entry point and its place in the data mode, without CASA.

CASA tasks are recorders, the MS reads return simulated summaries (``tests/ampstage_sim.py``) and the table I/O is a
stand-in, so the order of the operations (receiving copy, model, one read, decision, gaincal skeleton, write,
applycal, split, removal of the copy), the arguments of the CASA tasks and the records can be checked. The table
write, the applycal and the split themselves are pinned by ``tests/test_casa_ampstage.py`` (casa).
"""
from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest

from ajisai import SelfcalSchedule, core
from ajisai import ampstage as am
from tests import ampstage_sim as sim
from tests.test_selfcal_bookkeeping import Recorder, _pipeline


def _entry_fakes(monkeypatch, vs, events, write_pass=True):
    tasks = Recorder()
    monkeypatch.setattr(core, "get_antenna_rows", lambda path: (vs.antenna_names, [], []))
    cols = {"FLAG": np.zeros((1, 1, vs.n_ant), bool), "ANTENNA2": np.full(vs.n_ant, -1)}
    tb = SimpleNamespace(open=lambda path: None, close=lambda: None, nrows=lambda: vs.n_ant,
                         getcol=cols.__getitem__)
    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=lambda: tb))
    monkeypatch.setattr(core, "casatasks", tasks)
    monkeypatch.setattr(core, "_require_casa", lambda: None)
    monkeypatch.setattr(core, "_field_id_for", lambda vis, field: 0)
    monkeypatch.setattr(core, "_fields_with_rows", lambda vis: 1)
    monkeypatch.setattr(core, "_missing_solutions", lambda *args: {})
    monkeypatch.setattr(core, "_copy_ms", lambda src, dst: events.append(("copy", str(src), str(dst))))
    monkeypatch.setattr(core, "_prepare_corrected", lambda *args: None)  # no scratch columns in the task recorder
    monkeypatch.setattr(core, "_safe_rmtree_path", lambda p, reason=None: events.append(("rm", str(p))))
    monkeypatch.setattr(core, "_ft_model",
                        lambda vis, fid, models, nterms, reffreq: events.append(("ft", str(vis))) or {"method": "ft"})
    monkeypatch.setattr(core, "model_column_problems", lambda vis, fid: [])

    def read(path, fid, band_halves=False):
        events.append(("read", str(path)))
        return vs
    monkeypatch.setattr(core, "read_vis_summary", read)

    def write(table, state, sol, int_time, history=None, gaps=False):
        events.append(("write", str(table)))
        return {"pass": write_pass, "table": str(table)}
    monkeypatch.setattr(core, "write_amplitude_caltable", write)
    monkeypatch.setattr(core, "_amplitude_spwmap",
                        lambda table, state, mode, history=None: {"global": [0, 0], "per_observation": {0: [0, 0]},
                                                                  "relabel": {}})
    return tasks


def _run(tmp_path, monkeypatch, write_pass=True, **kw):
    sim_kw = dict(n_ant=24, n_scans=3, n_int=8, r=30.0, sigma_amp=0.02, seed=2)
    sim_kw.update(kw.pop("sim", {}))
    vs, _ = sim.simulate(**sim_kw)
    events = []
    tasks = _entry_fakes(monkeypatch, vs, events, write_pass)
    args = dict(model_images=["final.model"], results_dir=str(tmp_path / "amp"), field="0", refant="A00",
                peak_snr=1e4, eb_names={0: "X1"})
    args.update(kw)
    out = core.selfcal_amplitude("product.ms", **args)
    return out, tasks, events, str(tmp_path / "amp" / core.AMP_FILES["receiving"])


def test_entry_point_applies_a_measurable_stage(tmp_path, monkeypatch):
    out, tasks, events, recv = _run(tmp_path, monkeypatch)
    rec = out["record"]
    assert tuple(rec) == am.RECORD_KEYS and rec["decision"] == "apply" and rec["attempted"]
    # stale files of an earlier run are removed first; the product is only read: a receiving copy gets the model,
    # is read once, and is removed after the split
    k = events.index(("copy", "product.ms", recv))
    assert {e[0] for e in events[:k]} == {"rm"} and events[k + 1:k + 3] == [("ft", recv), ("read", recv)]
    assert events[-1] == ("rm", recv)
    g = tasks.named("gaincal")
    assert len(g) == 1 and g[0]["vis"] == recv
    assert (g[0]["calmode"], g[0]["gaintype"], g[0]["solint"], g[0]["minsnr"], g[0]["combine"], g[0]["refant"]) == \
        ("ap", "T", "inf", 0.0, "scan,spw", "A00")
    a = tasks.named("applycal")
    assert len(a) == 1 and a[0]["vis"] == recv and a[0]["gaintable"] == [out["table"]]
    assert (a[0]["interp"], a[0]["calwt"], a[0]["applymode"], a[0]["spwmap"]) == \
        (["linearperobs"], [False], "calonly", [[0, 0]])
    sp = tasks.named("split")
    assert len(sp) == 1 and (sp[0]["vis"], sp[0]["datacolumn"], sp[0]["outputvis"]) == (recv, "corrected",
                                                                                         out["stage_ms"])
    # the record: ASEBI's keys, the table and how it was applied, G3, the products
    t = rec["table"]
    assert (t["kind"], t["calmode_solved"], t["applied"], t["gaintype"], t["applymode"], t["calwt"], t["interp"]) == \
        ("antenna_amplitude", "ap", "amplitude only", "T", "calonly", False, "linearperobs")
    assert t["spwmap"] == [0, 0] and out["applycal"]["path"] == out["table"]
    assert rec["checks"]["g3"]["exceeds"] is False and rec["checks"]["closure_after"] is None
    assert rec["products"] == {"ms_before": "product.ms", "ms_after": out["stage_ms"], "final_image_before": None,
                               "final_image_after": None}
    assert rec["preconditions"]["peak_snr"] == 1e4 and rec["preconditions"]["dr_lim_coherent"] > 0
    assert rec["per_eb"]["X1"]["n_applied"] == 24 and rec["per_eb"]["X1"]["measurable"]
    assert out["engine"]["precondition_2"]["pass"] and out["engine"]["stage"]["decision"] == "apply"
    audit = out["engine"]["reference"]["casa_references"]
    assert audit["unrecorded_count"] == 24 and audit["counts_by_id"] == [0] * 24
    assert audit["fallbacks"] == [] and audit["requested_id"] == 0
    json.dumps(rec)
    # the closure check after the remake: the summary saved before the stage against the data after it
    cc = core.amplitude_closure_after("after.ms", results_dir=str(tmp_path / "amp"), eb_names={0: "X1"})
    assert cc["pass"] and cc["per_eb"]["X1"]["delta"] == pytest.approx(0.0, abs=1e-6)


def test_entry_point_without_measurable_scatter_is_not_attempted(tmp_path, monkeypatch):
    out, tasks, events, recv = _run(tmp_path, monkeypatch, sim={"sigma_amp": 0.0})
    rec = out["record"]
    assert rec["decision"] == "not_attempted" and not rec["attempted"] and "precondition 2" in rec["reason"]
    assert tasks.named("gaincal") == tasks.named("applycal") == tasks.named("split") == []
    assert events[-1] == ("rm", recv) and out["stage_ms"] is None and rec["per_eb"]["X1"]["measurable"] is False


def test_entry_point_preconditions(tmp_path, monkeypatch):
    # precondition 1 (the caller's) false: nothing is copied
    out, tasks, events, _ = _run(tmp_path, monkeypatch, depth_rule_met=False)
    assert out["record"]["decision"] == "not_attempted" and "precondition 1" in out["record"]["reason"]
    assert [e[0] for e in events] == ["rm", "rm", "rm"]        # stale files only; nothing copied or read
    # a peak SNR below the combined coherent limit: the amplitude errors do not limit the image
    out, tasks, _, _ = _run(tmp_path, monkeypatch, peak_snr=10.0)
    assert out["record"]["decision"] == "not_attempted" and "do not limit" in out["record"]["reason"]
    assert tasks.named("gaincal") == []


@pytest.mark.parametrize("mask", ["", None])
def test_entry_point_without_a_mask(tmp_path, monkeypatch, mask):
    monkeypatch.setattr(core, "_require_casa", lambda: None)
    monkeypatch.chdir(tmp_path)
    out = core.selfcal_amplitude("x.ms", model_images=["m.model"], results_dir="out", mask=mask,
                                 depth_rule_met=False)
    assert out["record"]["decision"] == "not_attempted"


def test_entry_point_held_out_rejection_and_the_same_data_ablation(tmp_path, monkeypatch):
    real = am.evaluate_stage

    def rejecting(*a, **k):
        r = real(*a, **k)
        r["decision"], r["reason"] = "reject", "held-out improvement below 2 sigma"
        return r
    monkeypatch.setattr(am, "evaluate_stage", rejecting)
    out, tasks, _, _ = _run(tmp_path, monkeypatch)
    assert out["record"]["decision"] == "reject" and tasks.named("gaincal") == [] and out["stage_ms"] is None
    out, tasks, _, _ = _run(tmp_path, monkeypatch, acceptance="same_data_snr")
    assert out["record"]["decision"] == "apply" and len(tasks.named("split")) == 1
    assert out["engine"]["acceptance"]["heldout_would_be"]["decision"] == "reject"
    assert "held-out acceptance off" in out["record"]["reason"]
    with pytest.raises(ValueError):
        core.selfcal_amplitude("product.ms", model_images=["m"], results_dir=str(tmp_path / "x"), acceptance="never")


def test_entry_point_g3_and_write_check_reject_before_applying(tmp_path, monkeypatch):
    monkeypatch.setattr(am, "g3_stage", lambda vs, sol, s_rows=None, eb_names=None: {
        "per_eb": {"X1": {"exceeds": True}}, "exceeds": True})
    out, tasks, _, _ = _run(tmp_path, monkeypatch)
    assert out["record"]["decision"] == "reject" and "G3" in out["record"]["reason"]
    assert tasks.named("gaincal") == [] and out["record"]["table"] is None
    monkeypatch.undo()
    out, tasks, events, _ = _run(tmp_path, monkeypatch, write_pass=False)
    assert out["record"]["decision"] == "reject" and "failed its checks" in out["record"]["reason"]
    assert len(tasks.named("gaincal")) == 1 and tasks.named("applycal") == [] and out["stage_ms"] is None


# ---------------------------------------------------------------------------
# schedule.amplitude = "conditional": the stage after the final image
# ---------------------------------------------------------------------------
def _standalone(tmp_path, monkeypatch, decision="apply", dr_after=1100.0, snr_after=1100.0, f_after=0.1002,
                closure_pass=True, acceptance="heldout", schedule="conditional"):
    aj, tasks, events, vis = _pipeline(tmp_path, monkeypatch)
    aj.cfg = dataclasses.replace(aj.cfg, schedule=SelfcalSchedule(amplitude=schedule), acceptance=acceptance)
    aj.justification["selfcal"] = {"stages": []}
    aj.final_ms = str(aj.workdir / "final_selfcal.ms")
    aj.final_image = "final_clean.image"
    before = {"made": True, "converged": True, "nterms": 1, "image": "final_clean.image",
              "products": {"model": "final_clean.model"}, "stats": {"snr": 1000.0, "dynamic_range": 1000.0},
              "steps": [{"f_corr_jy": 0.1000, "width_jy": 0.001}]}
    aj.justification["final_image"] = before
    stage_ms = str(aj.workdir / "amplitude" / core.AMP_FILES["stage_ms"])
    calls, remakes = [], []

    def entry(vis, **kw):
        calls.append((vis, kw))
        applied = decision == "apply"
        rec = am.stage_record(decision, "G2a: accepted" if applied else "G2a: below 2 sigma",
                              {"peak_snr": kw["peak_snr"]}, None, {"kind": "antenna_amplitude"} if applied else None,
                              {"g3": {"exceeds": False}, "closure_after": None},
                              {"ms_before": vis, "ms_after": stage_ms if applied else None})
        return {"record": rec, "stage_ms": stage_ms if applied else None, "table": None, "applycal": None,
                "engine": {"precondition_2": {"pass": True}}, "files": {}}
    monkeypatch.setattr(core, "selfcal_amplitude", entry)

    def remake(vis=None, base_name="final_clean", start_models=None, record_key="final_image"):
        remakes.append((vis, base_name, start_models, record_key))
        aj.justification[record_key] = {"made": True, "image": f"{base_name}.image", "fits": f"{base_name}.fits",
                                        "image_base": base_name, "nterms": 1,
                                        "stats": {"snr": snr_after, "dynamic_range": dr_after},
                                        "steps": [{"f_corr_jy": f_after, "width_jy": 0.001}]}
    aj._make_final_image = remake
    aj._predict_model = lambda v, base, nterms: events.append(("predict", str(v), str(base)))
    monkeypatch.setattr(core, "amplitude_closure_after",
                        lambda v, results_dir, field=None, eb_names=None: {"pass": closure_pass, "per_eb": {},
                                                                          "reason": "fake closure"})
    aj._amplitude_stage()
    return aj, tasks, events, calls, remakes, before, stage_ms


def test_conditional_stage_applied_after_its_checks(tmp_path, monkeypatch):
    aj, tasks, events, calls, remakes, before, stage_ms = _standalone(tmp_path, monkeypatch)
    vis, kw = calls[0]
    assert vis == str(aj.workdir / "final_selfcal.ms") and kw["model_images"] == ["final_clean.model"]
    assert (kw["peak_snr"], kw["depth_rule_met"], kw["field"], kw["refant"], kw["acceptance"]) == \
        (1000.0, True, "0", "DA42", "heldout")
    # the final image remade from the pre-stage final model on the stage's data
    assert remakes == [(stage_ms, "final_clean_amplitude", ["final_clean.model"], "final_image_amplitude")]
    assert ("predict", stage_ms, "final_clean_amplitude") in events
    rec = aj.justification["selfcal"]["amplitude_stage"]
    assert rec["decision"] == "apply" and tuple(rec) == am.RECORD_KEYS
    assert rec["checks"]["closure_after"]["pass"] and not rec["checks"]["dr_veto"]["veto"]
    assert rec["checks"]["f_corr"]["pass"] and rec["checks"]["flux_network"]["measured"] is False
    # the stage's DATA become the product and the remade image the final image; the earlier ones are recorded
    out = str(aj.workdir / "final_selfcal_amplitude.ms")
    assert tasks.named("split") == [{"vis": stage_ms, "outputvis": out, "datacolumn": "data"}]
    assert aj.final_ms == out and aj.final_image == "final_clean_amplitude.image"
    assert aj.justification["final_image_before_amplitude"] is before
    assert aj.justification["final_ms"]["before_amplitude"] == str(aj.workdir / "final_selfcal.ms")
    assert rec["products"]["final_image_before"] == "final_clean.image"
    assert rec["products"]["final_image_after"] == "final_clean_amplitude.image" and rec["products"]["ms_after"] == out
    assert aj.selfcal_summary()["final_ms"] == out


@pytest.mark.parametrize("kw, failed", [
    (dict(dr_after=900.0), "DR"),
    (dict(f_after=0.103), "F_corr"),
    (dict(closure_pass=False), "closure"),
    (dict(acceptance="same_data_snr", snr_after=999.0, dr_after=1100.0), "image S/N"),
])
def test_conditional_stage_reverted_when_a_check_fails(tmp_path, monkeypatch, kw, failed):
    aj, tasks, events, calls, remakes, before, stage_ms = _standalone(tmp_path, monkeypatch, **kw)
    rec = aj.justification["selfcal"]["amplitude_stage"]
    assert rec["decision"] == "reject" and failed in rec["reason"]
    # the product and the final image stay; the stage MS is removed, its image record stays to inspect
    assert aj.final_ms == str(aj.workdir / "final_selfcal.ms") and aj.final_image == "final_clean.image"
    assert aj.justification["final_image"] is before and "final_image_amplitude" in aj.justification
    assert ("rm", stage_ms) in events and tasks.named("split") == [] and rec["products"]["ms_after"] is None


def test_conditional_stage_not_applied_or_not_run(tmp_path, monkeypatch):
    for d in ("a", "b", "c"):
        (tmp_path / d).mkdir()
    aj, tasks, events, calls, remakes, before, _ = _standalone(tmp_path / "a", monkeypatch, decision="reject")
    assert aj.justification["selfcal"]["amplitude_stage"]["decision"] == "reject" and remakes == []
    assert aj.final_ms == str(aj.workdir / "final_selfcal.ms")
    aj, tasks, events, calls, remakes, before, _ = _standalone(tmp_path / "b", monkeypatch, schedule="never")
    assert calls == [] and "amplitude_stage" not in aj.justification["selfcal"]
    # with the same-data ablation a rise of the image S/N accepts
    aj = _standalone(tmp_path / "c", monkeypatch, acceptance="same_data_snr", snr_after=1001.0)[0]
    assert aj.justification["selfcal"]["amplitude_stage"]["decision"] == "apply"
    assert aj.justification["selfcal"]["amplitude_stage"]["checks"]["dr_veto"]["mode"] == "same_data_snr"


# ---------------------------------------------------------------------------
# The model prediction by the product's gridder (ft for standard, tclean otherwise)
# ---------------------------------------------------------------------------
def _predict_fakes(monkeypatch, events):
    tasks = Recorder()
    monkeypatch.setattr(core, "casatasks", tasks)
    monkeypatch.setattr(core, "_ft_model",
                        lambda vis, fid, models, nterms, reffreq: events.append(("ft", str(vis))) or {"method": "ft"})
    monkeypatch.setattr(core, "_safe_rmtree_glob", lambda parent, pat: events.append(("rmglob", str(parent), pat)))
    grids = []

    def grid(path):
        grids.append(str(path))
        return {"cell": "0.1arcsec", "imsize": [128, 128], "phasecenter": "J2000 1.0rad -0.5rad"}
    monkeypatch.setattr(core, "_model_image_grid", grid)
    return tasks, grids


def test_model_prediction_dispatch_by_gridder(tmp_path, monkeypatch):
    events = []
    tasks, grids = _predict_fakes(monkeypatch, events)
    rec = core.predict_model_column("copy.ms", 0, ["m.model"], 1, None, gridder="standard")
    assert rec["method"] == "ft" and events == [("ft", "copy.ms")] and tasks.named("tclean") == []
    # a mosaic: tclean's predict step (niter 0, calcres False) from the model as startmodel, on the product's grid
    rec = core.predict_model_column("copy.ms", None, ["m.model"], 1, None, gridder="mosaic", cell="0.05arcsec",
                                    imsize=[256, 256], phasecenter="J2000 10h00m00s -30d00m00s",
                                    workdir=str(tmp_path))
    t = tasks.named("tclean")
    assert len(t) == 1 and grids == [] and ("ft", "copy.ms") == events[0] and len(events) == 2
    kw = t[0]
    assert (kw["vis"], kw["gridder"], kw["niter"], kw["calcres"], kw["calcpsf"], kw["savemodel"]) == \
        ("copy.ms", "mosaic", 0, False, True, "modelcolumn")
    assert (kw["startmodel"], kw["cell"], kw["imsize"], kw["phasecenter"], kw["field"], kw["deconvolver"]) == \
        ("m.model", "0.05arcsec", [256, 256], "J2000 10h00m00s -30d00m00s", "", "hogbom")
    assert kw["imagename"] == str(tmp_path / core.AMP_FILES["predict"]) and kw["datacolumn"] == "data"
    assert events[1:] == [("rmglob", str(tmp_path), "amplitude_predict.*")]        # images of an earlier prediction
    assert rec["gridder"] == "mosaic" and rec["grid_from_model"] == []
    # two Taylor terms and no grid given: the model image's own grid, mtmfs with its reference frequency
    core.predict_model_column("copy.ms", 3, ["m.model.tt0", "m.model.tt1"], 2, 2.3e11, gridder="awproject")
    kw = tasks.named("tclean")[-1]
    assert grids == ["m.model.tt0"] and kw["startmodel"] == ["m.model.tt0", "m.model.tt1"]
    assert (kw["deconvolver"], kw["nterms"], kw["reffreq"], kw["cell"], kw["imsize"], kw["field"]) == \
        ("mtmfs", 2, "230000000000.0Hz", "0.1arcsec", [128, 128], "3")


def test_entry_point_predicts_a_mosaic_into_its_copy(tmp_path, monkeypatch):
    sim_vs, _ = sim.simulate(n_ant=24, n_scans=3, n_int=8, r=30.0, sigma_amp=0.02, seed=2)
    events = []
    tasks = _entry_fakes(monkeypatch, sim_vs, events)
    monkeypatch.setattr(core, "_field_id_for", lambda vis, field: None if field is None else 0)
    monkeypatch.setattr(core, "_fields_with_rows", lambda vis: 3)                # three pointings
    out = core.selfcal_amplitude("product.ms", model_images=["final.model"], results_dir=str(tmp_path / "amp"),
                                 field=None, peak_snr=1e4, gridder="mosaic", cell="0.05arcsec", imsize=[256, 256],
                                 phasecenter="J2000 10h00m00s -30d00m00s")
    recv = str(tmp_path / "amp" / core.AMP_FILES["receiving"])
    t = tasks.named("tclean")
    assert len(t) == 1 and t[0]["vis"] == recv and t[0]["vis"] != "product.ms" and t[0]["field"] == ""
    assert not any(e[0] == "ft" for e in events)
    assert out["engine"]["model"]["gridder"] == "mosaic" and out["record"]["decision"] == "apply"
    assert tasks.named("gaincal")[0]["field"] == ""                 # every pointing of the product
    # one solution across the pointings, as the phase stages solve (gaincal splits at every change of field
    # Combining fields ensures the correction reaches every integration.
    assert tasks.named("gaincal")[0]["combine"] == "scan,spw,field" == out["record"]["table"]["combine"]
    # the closure check can predict the remade model into its own copy (the stage MS is only read)
    events.clear()
    cc = core.amplitude_closure_after("stage.ms", results_dir=str(tmp_path / "amp"), model_images=["remade.model"],
                                      gridder="mosaic", cell="0.05arcsec", imsize=[256, 256],
                                      phasecenter="J2000 10h00m00s -30d00m00s")
    copy = str(tmp_path / "amp" / core.AMP_FILES["after_receiving"])
    assert ("copy", "stage.ms", copy) in events and ("read", copy) in events and events[-1] == ("rm", copy)
    assert tasks.named("tclean")[-1]["vis"] == copy and cc["model"]["gridder"] == "mosaic" and cc["pass"]


def test_amplitude_preserves_reference_row_even_at_zero():
    names = ["X", "X", "Y"]
    for i in (0, 1):
        info = core._amplitude_reference("input.ms", names, "X", i)
        assert info["refant_id"] == i and info["gaincal_refant"] == str(i)
    with pytest.raises(ValueError, match="reference row"):
        core._amplitude_reference("input.ms", names, "X", 2)


@pytest.mark.parametrize("column", [0, 1, 2])
def test_amplitude_checks_rows_before_editing_the_skeleton(monkeypatch, column):
    rows = (["A", "B"], ["P", "Q"], [[0., 1., 2.], [0., 2., 1.]])
    other = list(rows)
    other[column] = rows[column][::-1]
    monkeypatch.setattr(core, "get_antenna_rows", lambda path: other)
    with pytest.raises(ValueError, match="ANTENNA"):
        core._audit_amplitude_skeleton({"path": "new"}, rows, {"refant_id": 0})
