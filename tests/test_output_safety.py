"""A run never deletes its inputs, refuses settings it cannot carry out, delivers nothing it did not select, and records
why it stopped. None of these tests needs CASA."""
from __future__ import annotations

import json
import os
import textwrap
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.stats import sigma_clip

import ajisai
from ajisai import AJISAI, AJISAIConfig, GainCalConfig, ImagingConfig, SelfcalSchedule, SelfcalStep, core, solint
from tests import solint_sim as sim
from tests.test_data_mode import _data_run


def _ms(path) -> Path:
    path = Path(path)
    path.mkdir(parents=True)
    (path / "table.dat").write_bytes(b"12345678")
    return path


def _job(vis, **kw) -> AJISAI:
    return AJISAI(AJISAIConfig(str(vis), show_banner=False, verbose=False, **kw))


def _tree(root) -> list:
    return sorted(str(p.relative_to(root)) for p in Path(root).rglob("*"))


@pytest.fixture
def no_casa_calls(monkeypatch):
    calls = []

    def record(name):
        def task(**kw):
            calls.append((name, kw))
            if name == "split":
                Path(kw["outputvis"]).mkdir()
        return task
    monkeypatch.setattr(core, "casatasks", SimpleNamespace(**{n: record(n) for n in ("split", "applycal", "tclean")}))
    monkeypatch.setattr(core, "_HAS_CASA", True)
    return calls


# ---------------------------------------------------------------------------
# The inputs are never removed
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("where", [
    "out/final_selfcal.ms", "out/final_selfcal_amplitude.ms", "out/intermediate/selfcal_1.ms",
    "out/intermediate/other/deep.ms", "out/intermediate/input_icrs.ms", "out/amplitude/amplitude_stage.ms"])
@pytest.mark.parametrize("form", ["plain", "input is a link", "results_dir is a link", "relative", "trailing slash"])
def test_an_input_that_the_run_would_delete_is_refused_before_anything_is_written(tmp_path, monkeypatch, no_casa_calls,
                                                                                  where, form):
    monkeypatch.chdir(tmp_path)
    vis, out = _ms(tmp_path / where), tmp_path / "out"
    given: object = vis
    if form == "input is a link":
        given = tmp_path / "link.ms"
        given.symlink_to(vis)
    elif form == "results_dir is a link":
        (tmp_path / "alias").symlink_to(out)
        out = tmp_path / "alias"
    elif form == "relative":
        given, out = where, "out"
    elif form == "trailing slash":
        given = f"{vis}/"
    before, n_deleted = _tree(tmp_path), len(core._DELETIONS)
    with pytest.raises(ValueError, match="own files.*choose another results_dir"):
        _job(given, results_dir=str(out)).run()
    assert _tree(tmp_path) == before and len(core._DELETIONS) == n_deleted and no_casa_calls == []
    assert (vis / "table.dat").read_bytes() == b"12345678"


@pytest.mark.parametrize("name", ["final_selfcal.ms", "intermediate/selfcal_1.ms"])
def test_a_link_inside_results_dir_that_names_the_input_is_refused(tmp_path, name):
    """The input given through a link that lies among the products, and a product that is a link to the input."""
    vis = _ms(tmp_path / "data" / "a.ms")
    link = tmp_path / "out" / name
    link.parent.mkdir(parents=True)
    link.symlink_to(vis)
    for given in (link, vis) if name == "final_selfcal.ms" else (link,):
        with pytest.raises(ValueError, match="own files"):
            _job(given, results_dir=str(tmp_path / "out"))._validate_inputs()
    assert link.is_symlink() and (vis / "table.dat").exists()


@pytest.mark.parametrize("name", [core.SFG_MASK_NAME, "clean_sc1.mask", "sc1.pcal"])
def test_a_name_of_the_run_that_links_into_the_input_is_refused(tmp_path, name):
    ms = _ms(tmp_path / "in.ms")
    before = (ms / "table.dat").read_bytes()
    out = tmp_path / "out"
    (out / "intermediate").mkdir(parents=True)
    (out / "intermediate" / name).symlink_to(ms / "table.dat")
    with pytest.raises(ValueError, match="one of its own files"):
        _job(ms, results_dir=str(out)).run()
    assert (ms / "table.dat").read_bytes() == before and os.listdir(out) == ["intermediate"]


@pytest.mark.parametrize("sub", ["", "sub/results"])
def test_results_inside_the_input_are_refused(tmp_path, sub):
    vis = _ms(tmp_path / "a.ms")
    with pytest.raises(ValueError, match="own files"):
        _job(vis, results_dir=str(vis / sub)).run()
    assert _tree(vis) == ["table.dat"]


def test_an_input_beside_the_products_runs_and_is_split_once(tmp_path, no_casa_calls):
    """An MS that only shares the results directory is no product, and an earlier final MS is still replaced."""
    vis, old = _ms(tmp_path / "out" / "independent.ms"), _ms(tmp_path / "out" / "final_selfcal.ms")
    aj = _job(vis, results_dir=str(tmp_path / "out"))
    aj._validate_inputs()
    aj._setup_workdir()
    aj.metrics, aj.stages = [dict(iteration=0, dynamic_range=10.0)], [dict(stage=0, data_ms=str(vis))]
    aj._select_best()
    with core._inputs_kept([str(vis)]):
        aj._write_final_ms()
    assert [n for n, _ in no_casa_calls] == ["split"]
    assert not (old / "table.dat").exists() and (vis / "table.dat").exists()


def test_the_other_inputs_are_kept_too(tmp_path):
    """A start model, a mask and a candidate region under names the run uses are refused; other names are not."""
    vis, interm = _ms(tmp_path / "a.ms"), tmp_path / "out" / "intermediate"
    model, mask, own = _ms(interm / "clean_sc3.model"), interm / "clean_iter0.mask", interm / "mine.crtf"
    mask.mkdir()
    own.write_text("#CRTF\n")
    for kw in (dict(startmodel=(str(model),)), dict(mask_mode="user", user_mask=str(mask))):
        with pytest.raises(ValueError, match="own files"):
            _job(vis, results_dir=str(tmp_path / "out"), imaging=ImagingConfig(**kw))._validate_inputs()
    _job(vis, results_dir=str(tmp_path / "out"),
         imaging=ImagingConfig(mask_mode="user", user_mask=str(own)))._validate_inputs()


def test_nothing_removes_an_input_while_it_is_in_use(tmp_path):
    """The removal functions themselves refuse: the input, a part of it, a directory that holds it, a link to it."""
    vis, other = _ms(tmp_path / "w" / "a.ms"), _ms(tmp_path / "w" / "b.ms")
    link = tmp_path / "w" / "l.ms"
    link.symlink_to(vis)
    with core._inputs_kept([str(link)]):
        for target in (vis, vis / "table.dat", tmp_path / "w", link):
            with pytest.raises(RuntimeError, match="refused to remove"):
                core._safe_rmtree_path(target)
        with pytest.raises(RuntimeError, match="refused to remove"):
            core._safe_rmtree_glob(tmp_path / "w", "a.*")
        core._safe_rmtree_path(other)
    assert (vis / "table.dat").exists() and not other.exists()
    core._safe_rmtree_path(vis)                 # the block is over: nothing is held any more
    assert not vis.exists() and core._KEPT_INPUTS == []


def test_every_directory_removal_of_the_run_goes_through_the_guard():
    """No other place of core.py removes a tree."""
    text = Path(core.__file__).read_text()
    assert text.count("shutil.rmtree(") == 1
    assert "shutil.rmtree(p, ignore_errors=True)" in text[text.index("def _safe_rmtree_path("):]


def test_a_run_holds_its_inputs_and_lets_them_go(tmp_path, monkeypatch):
    vis, seen = _ms(tmp_path / "a.ms"), []
    aj = _job(vis, results_dir=str(tmp_path / "out"), imaging=ImagingConfig(startmodel=("m.model",)))

    def stop(self):
        seen.extend(core._KEPT_INPUTS)
        core._safe_rmtree_path(vis)
    monkeypatch.setattr(AJISAI, "_inspect_ms", stop)
    with pytest.raises(RuntimeError, match="refused to remove"):
        aj.run()
    assert seen == [str(vis), "m.model"] and core._KEPT_INPUTS == [] and vis.exists()


@pytest.mark.parametrize("call,own,kw", [
    (core.selfcal_amplitude, "amplitude_stage.ms", {}),
    (core.amplitude_closure_after, "amplitude_after_receiving.ms", {}),
    (core.amplitude_resolve, "amplitude_line_receiving.ms", dict(engine_table="t.acal", candidate="EB")),
    (core.phase_resolve, "phase_resolve_receiving.ms",
     dict(stage=1, solve={}, selection={}, engine_table="t.pcal", model_images_old=["m"]))])
def test_the_entries_of_a_calling_pipeline_refuse_their_own_files(tmp_path, call, own, kw):
    vis, good, model = _ms(tmp_path / own), _ms(tmp_path / "a.ms"), _ms(tmp_path / "other" / own)
    models = "model_images_new" if call is core.phase_resolve else "model_images"
    before = _tree(tmp_path)
    with pytest.raises(ValueError, match="own files"):
        call(str(vis), results_dir=str(tmp_path), **{models: ["m"]}, **kw)
    with pytest.raises(ValueError, match="own files"):
        call(str(good), results_dir=str(tmp_path / "other"), **{models: [str(model)]}, **kw)
    assert _tree(tmp_path) == before


@pytest.mark.parametrize("name,project", [
    ("source.ms", "source"), ("source.ms/", "source"), ("source", "source"), ("source.ms.extra.ms", "source.ms.extra"),
    ("source.extra.ms", "source.extra"), ("a.msx.ms", "a.msx")])
def test_only_the_ending_ms_leaves_the_automatic_name(name, project):
    assert _job(name)._output_paths()[0] == project
    assert _job(name, field="0")._output_paths()[1].name == f"ajisai_{project}_field0"


# ---------------------------------------------------------------------------
# A combined solution is applied with its phase scaled by frequency
# ---------------------------------------------------------------------------

FIXED = SelfcalSchedule(mode="fixed")


@pytest.mark.parametrize("interp", ["linear", "linearperobs", "linear,linearPD"])
@pytest.mark.parametrize("kw,schedule", [
    ({}, SelfcalSchedule()), (dict(spw_mode="all"), SelfcalSchedule()),
    (dict(spw_mode="spw", combine="scan,spw"), SelfcalSchedule()),
    (dict(spw_mode="spw", stage1_rule="common_first"), SelfcalSchedule()),
    (dict(phase_apply="expanded", stage1_rule="common_first"), SelfcalSchedule()),
    (dict(combine="scan, spw"), FIXED), (dict(combine="spw", phase_apply="expanded"), FIXED)])
def test_a_combined_solution_without_frequency_scaling_is_refused(tmp_path, monkeypatch, interp, kw, schedule):
    monkeypatch.chdir(tmp_path)
    vis = _ms(tmp_path / "a.ms")
    with pytest.raises(ValueError, match="linearPDperobs"):
        _job(vis, gaincal=GainCalConfig(applycal_interp=interp, **kw), schedule=schedule).run()
    assert _tree(tmp_path) == ["a.ms", "a.ms/table.dat"]


@pytest.mark.parametrize("kw,schedule", [
    ({}, SelfcalSchedule()), (dict(applycal_interp="linearPD"), SelfcalSchedule()),
    (dict(applycal_interp="linearperobs", spw_mode="spw"), SelfcalSchedule()),
    (dict(applycal_interp="linearperobs", phase_apply="expanded"), SelfcalSchedule()),
    (dict(applycal_interp="linear"), FIXED),
    (dict(applycal_interp="linear", combine="scan,spw"),
     SelfcalSchedule(mode="fixed", steps=(SelfcalStep("a", "inf", solnorm=True),)))])
def test_the_other_interpolations_pass(tmp_path, monkeypatch, kw, schedule):
    monkeypatch.chdir(tmp_path)
    _job(_ms(tmp_path / "a.ms"), gaincal=GainCalConfig(**kw), schedule=schedule)._validate_inputs()


@pytest.mark.parametrize("interp,refused", [("linearPDperobs", False), ("linearperobs", True)])
def test_a_combined_table_is_never_applied_without_frequency_scaling(tmp_path, monkeypatch, interp, refused):
    """The stage itself refuses too, before its applycal (the settings are not checked in this test)."""
    state, _ = sim.simulate(n_ant=16, n_scans=4, n_int=20, n_spw=2, r=3.0, tau0=200.0, beta=1.0, seed=3)
    state.spw_freq_hz = {0: 90e9, 1: 110e9}
    monkeypatch.setattr(AJISAI, "_single_channel_spw_rows", staticmethod(lambda *a: [0, 1]))
    monkeypatch.setattr(AJISAI, "_write_reference_frequencies", lambda *a, **k: {})
    monkeypatch.setattr(core, "remove_common_phase", lambda *a, **kw: {})
    applied = []
    monkeypatch.setattr(AJISAI, "_applycal", lambda self, *a, **k: applied.append(k.get("interp")))
    gc = GainCalConfig(phase_solver="casa", spw_mode="all", applycal_interp=interp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if refused:
            with pytest.raises(RuntimeError, match="linearPDperobs"):
                _data_run(tmp_path, monkeypatch, state, gaincal=gc)
        else:
            _data_run(tmp_path, monkeypatch, state, gaincal=gc)
    assert bool(applied) is not refused and all(x == interp for x in applied)


# ---------------------------------------------------------------------------
# Nothing is delivered that was not selected
# ---------------------------------------------------------------------------

def _fixed_run(tmp_path, values, steps=core.FIXED_SCHEDULE_STEPS):
    vis = _ms(tmp_path / "a.ms")
    aj = _job(vis, results_dir=str(tmp_path / "out"), schedule=SelfcalSchedule(mode="fixed", steps=steps),
              imaging=ImagingConfig(final_depth=()))
    aj._setup_workdir()
    for i, v in enumerate(values):
        img = _ms(tmp_path / f"{i}.image")
        fits.writeto(tmp_path / f"{i}.fits", np.full((2, 2), float(i)))
        aj.metrics.append(dict(iteration=i, dynamic_range=v, snr=v, image_path=str(img),
                               fits_path=str(tmp_path / f"{i}.fits")))
        aj.stages.append(dict(stage=i, data_ms=str(vis)))
    aj._select_best()
    aj._write_final_ms()
    aj._make_final_image()
    aj._copy_final()
    return aj, sorted(p.name for p in aj.workdir.glob("final*"))


def test_without_a_measured_dynamic_range_no_stage_is_delivered(tmp_path, no_casa_calls):
    with pytest.warns(UserWarning, match="no stage is selected"):
        aj, made = _fixed_run(tmp_path, [np.nan, None, np.nan])
    best = aj.justification["best"]
    assert made == [] and no_casa_calls == [] and best["iteration"] is None and "no iteration has a finite" in best["reason"]
    assert (aj.best_image, aj.final_ms, aj.final_image) == (None, None, None)
    assert aj.justification["final_ms"]["path"] is None and aj.justification["final_ms"]["reason"]
    assert aj.justification["final_image"]["made"] is False
    assert aj.selfcal_summary()["best_stage"] is None


def test_products_of_an_earlier_run_are_named_when_no_stage_is_delivered(tmp_path, no_casa_calls):
    _ms(tmp_path / "out" / "final_selfcal.ms")
    with pytest.warns(UserWarning, match="final_selfcal.ms in .* of an earlier run"):
        aj, _ = _fixed_run(tmp_path, [np.nan, np.nan])
    assert aj.justification["best"]["products_of_an_earlier_run"] == ["final_selfcal.ms"]


@pytest.mark.parametrize("values,steps,stage", [([np.nan, 5.0, np.nan], core.FIXED_SCHEDULE_STEPS, 1), ([np.nan], (), 0)])
def test_the_measured_stage_or_the_only_image_is_delivered(tmp_path, no_casa_calls, values, steps, stage):
    """One finite value selects its stage; imaging without self-calibration steps has nothing to compare."""
    aj, made = _fixed_run(tmp_path, values, steps)
    assert aj.justification["best"]["iteration"] == stage and "final.fits" in made and "final_selfcal.ms" in made
    assert float(fits.getdata(aj.workdir / "final.fits")[0, 0]) == stage


# ---------------------------------------------------------------------------
# The record of a run that stops
# ---------------------------------------------------------------------------

def test_an_error_before_the_run_writes_nothing_and_one_after_it_leaves_its_reason(tmp_path, monkeypatch):
    vis = _ms(tmp_path / "a.ms")
    for target, kw in ((tmp_path / "missing.ms", {}), (vis, dict(imaging=ImagingConfig(nterms=0)))):
        with pytest.raises((FileNotFoundError, ValueError)):
            _job(target, results_dir=str(tmp_path / "bad"), **kw).run()
        assert not (tmp_path / "bad").exists()

    def fail(self):
        raise OSError("the table could not be read")
    monkeypatch.setattr(AJISAI, "_inspect_ms", fail)
    with pytest.raises(OSError):
        _job(vis, results_dir=str(tmp_path / "out")).run()
    record = json.loads((tmp_path / "out" / "justification.json").read_text())
    assert record["error"] == {"type": "OSError", "message": "the table could not be read"}


def test_the_record_on_disk_holds_the_configuration(tmp_path):
    aj = _job(_ms(tmp_path / "a.ms"), results_dir=str(tmp_path / "out"), rms_sigma=3.5)
    aj._setup_workdir()
    aj._write_justification_json()
    record = json.loads((tmp_path / "out" / "justification.json").read_text())
    assert record["input_config"]["rms_sigma"] == 3.5 and record["input_config"]["vis"] == str(tmp_path / "a.ms")
    assert "error" not in record


# ---------------------------------------------------------------------------
# n_kept: the pixels behind the rms
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["sigma_clip", "sigma_clip_excl"])
def test_n_kept_counts_the_pixels_after_the_clipping(tmp_path, method):
    y, x = np.mgrid[:64, :64]
    d = np.where(x % 2, 1.0, -1.0)
    d[0, 0], d[1, 1] = 1000.0, np.nan
    header = fits.Header(dict(BMAJ=4 / 3600, BMIN=4 / 3600, CDELT1=-1 / 3600, CDELT2=1 / 3600, CRPIX1=33, CRPIX2=33))
    fits.writeto(tmp_path / "a.fits", d, header)
    use = np.isfinite(d) & (True if method == "sigma_clip" else (x - 32) ** 2 + (y - 32) ** 2 > 20 ** 2)
    out = ajisai.compute_rms(str(tmp_path / "a.fits"), method=method)
    assert out["n_kept"] == int(use.sum()) - 1 == sigma_clip(d[use], sigma=3, maxiters=5).count()
    assert out["n_total_finite"] == 64 * 64 - 1


# ---------------------------------------------------------------------------
# Rules that a changed line must not pass unseen
# ---------------------------------------------------------------------------

def test_the_two_band_halves_are_each_held_out_once():
    splits = solint.make_splits(SimpleNamespace(y_half=1, P_half=1, n_rows=2), None, "band")
    assert sorted((s.half_train, s.half_held) for s in splits) == [(0, 1), (1, 0)]


def test_the_dirty_image_writes_no_model_into_the_input(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(core, "casatasks", SimpleNamespace(tclean=lambda **kw: calls.append(kw)))
    aj = _job("a.ms")
    aj._derived.update(imsize=[16, 16], cell="1arcsec", resolved_field_id="0")
    aj._tclean("a.ms", str(tmp_path / "dirty"), niter=0, threshold_jy=0, dirty=True, check=False)
    assert [c["savemodel"] for c in calls] == ["none"]


# ---------------------------------------------------------------------------
# Settings that would have no effect or fail inside CASA
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kw", [
    dict(on_iter_anomaly="stop"), dict(imaging=ImagingConfig(stall_chunk_niter=0)),
    dict(schedule=SelfcalSchedule(mode="fixed", steps=(SelfcalStep("x", "inf"),)))])
def test_settings_without_effect_are_refused(tmp_path, kw):
    with pytest.raises(ValueError, match="must be"):
        _job(_ms(tmp_path / "a.ms"), **kw)._validate_inputs()


def test_the_fixed_schedule_example_of_the_configuration_guide_runs(tmp_path, monkeypatch):
    text = (Path(core.__file__).parents[1] / "docs" / "configuration.md").read_text()
    code = next(b.split("```")[0] for b in text.split("```python\n")[1:] if 'mode="fixed"' in b.split("```")[0])
    space: dict = {}
    exec(textwrap.dedent(code), space)           # the block alone, as a reader copies it
    schedule = next(v for v in space.values() if isinstance(v, SelfcalSchedule))
    assert len(schedule.steps) == 4
    monkeypatch.chdir(tmp_path)
    _job(_ms(tmp_path / "a.ms"), schedule=schedule)._validate_inputs()
