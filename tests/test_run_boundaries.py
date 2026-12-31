"""Small counterexamples at the MS, table and output boundaries. No CASA required."""
import errno
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ajisai import AJISAI, AJISAIConfig, core, ms_utils


def job(tmp_path):
    vis = tmp_path / "input.ms"
    vis.mkdir()
    return AJISAI(AJISAIConfig(vis=str(vis), results_dir=str(tmp_path / "out"),
                               verbose=False, show_banner=False))


@pytest.mark.parametrize("strategy", ["hybrid", "geometric_center"])
def test_centroid_and_fallback_are_field_local(monkeypatch, strategy):
    xyz = np.zeros((4, 3))
    xyz[:, 0] = [0, 10, 20, 1000]
    monkeypatch.setattr(core, "_require_casa", lambda: None)
    monkeypatch.setattr(core, "get_antenna_rows", lambda v: (list("ABCD"), list("abcd"), xyz))
    monkeypatch.setattr(core, "get_antenna_ids_with_rows",
                        lambda v, field=None: set(range(4 if field is None else 3)))
    for bad in (0, 1):
        monkeypatch.setattr(core, "get_antenna_flag_counts", lambda v, field: [(2, bad)] * 3 + [(0, 0)])
        rec = core.select_refant("m", strategy=strategy, field="3")
        assert rec["refant"] == "B"
        assert rec["center_xyz"][0] == 10
        assert not rec["antenna_has_data"][3]


def test_auto_field_resolved_before_refant(tmp_path, monkeypatch):
    aj = job(tmp_path)
    aj._validate_field = lambda: aj._derived.update(resolved_field_id="3")
    seen = []
    monkeypatch.setattr(core, "select_refant", lambda **kw: seen.append(kw["field"]) or {})
    with pytest.raises(ValueError, match="refant_id"):
        aj._inspect_ms()
    assert seen == ["3"]


class Table:
    def __init__(self, **cols):
        self.cols = cols

    def open(self, *args, **kw):
        pass

    def close(self):
        pass

    def colnames(self):
        return list(self.cols)

    def nrows(self):
        return max(c.shape[-1] for c in self.cols.values())

    def isscalarcol(self, col):
        return self.cols[col].ndim == 1

    def getcolshapestring(self, col, *args):
        return [str(list(self.cols[col].shape[:-1]))]

    def getcol(self, col, start=0, n=None):
        return self.cols[col][..., start:None if n is None else start+n].copy()

    def putcol(self, col, values, start=0, n=None):
        self.cols[col][..., start:None if n is None else start+n] = values

    def getcell(self, col, row):
        return self.cols[col][..., row]

    def query(self, query, **kw):
        if "!FLAG_ROW" in query:
            return Table(**{c: x[..., ~self.cols["FLAG_ROW"]] for c, x in self.cols.items()
                            if x.shape[-1] == self.nrows()})
        return self


@pytest.mark.parametrize("kind", ["phase", "several", "amplitude", "missing"])
def test_corrections_stay_on_selected_data(tmp_path, monkeypatch, kind):
    aj = job(tmp_path)
    aj._derived.update(resolved_field_id="3")
    original = np.array([[[2., 4., 8.]]])
    tb = Table(DATA=original.copy(), CORRECTED_DATA=original + 100)
    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=lambda: tb))
    monkeypatch.setattr(core, "_data_pairs", lambda *a: {(0, 0), (1, 0)})
    seen = []

    def applycal(field="", observation="", **kw):
        seen.append((field, observation))
        take = np.ones(3, bool)
        if field:
            take &= np.array([3, 4, 3]) == int(field)
        if observation:
            take &= np.array([0, 0, 1]) == int(observation)
        tb.cols["CORRECTED_DATA"][..., take] = -original[..., take]

    monkeypatch.setattr(core, "casatasks", SimpleNamespace(applycal=applycal))
    leave = {(1, 0)}
    if kind == "phase":
        aj._applycal("m", "t", leave=leave)
    elif kind == "several":
        aj._applycal_tables("m", [("t", None)], leave=leave)
    elif kind == "missing":
        aj._derived["resolved_field_id"] = ""
        aj._applycal("m", "t", leave=leave)
    else:
        # The public amplitude entry point supplies its resolved field.
        from tests.test_ampstage_entry import _run
        _, tasks, _, _ = _run(tmp_path, monkeypatch)
        assert tasks.named("applycal")[0].get("field") == "0"
        return
    assert seen == [("" if kind == "missing" else "3", "0")]
    np.testing.assert_array_equal(tb.cols["CORRECTED_DATA"], [[[-2., -4. if kind == "missing" else 4., 8.]]])
    np.testing.assert_array_equal(tb.cols["DATA"], original)


def test_fully_flagged_nan_weight_is_absent(monkeypatch):
    tb = Table(CORR_TYPE=np.array([[9, 9]]), FLAG=np.array([[[False, True], [False, True]]]),
               WEIGHT=np.array([[3., np.nan]]), FLAG_ROW=np.zeros(2, bool))
    monkeypatch.setattr(ms_utils, "_require_casa", lambda: None)
    monkeypatch.setattr(ms_utils, "_casa_column_reader", lambda *a: np.array([0]))
    monkeypatch.setattr(ms_utils, "casatools", SimpleNamespace(table=lambda: tb))
    result = ms_utils.stokes_i_weight_sum("m")
    assert result["expected_sumwt"] == 6
    assert core.sumwt_problems(6, result["expected_sumwt"]) == []


@pytest.mark.parametrize("model", [[1., 0.], [0., 1.]])
def test_model_test_ignores_row_flags(monkeypatch, model):
    tb = Table(SPECTRAL_WINDOW_ID=np.array([0]), POLARIZATION_ID=np.array([0]),
               CORR_TYPE=np.array([[9]]), FLAG_ROW=np.array([False, True]),
               FLAG=np.array([[[False, False], [False, False]]]),
               MODEL_DATA=np.array([[[1., 1.], model]]))
    # The second channel on the good row has a value, or is itself flagged.
    if model[0]:
        tb.cols["FLAG"][0, 1, 0] = True
    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=lambda: tb))
    assert bool(core.model_column_problems("m", None)) == (not model[0])


def test_gate_transfer_checks_the_source_antenna_order(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "_require_casa", lambda: None)
    monkeypatch.setattr(core, "_copy_ms", lambda *a: None)
    monkeypatch.setattr(core, "get_antenna_rows",
                        lambda path: (list("BA" if path == "old.cal" else "AB"), ["X", "Y"], []))
    monkeypatch.setattr(core, "predict_model_column", lambda *a, **kw: {})
    monkeypatch.setattr(core, "model_column_problems", lambda *a: [])
    monkeypatch.setattr(core, "read_vis_summary", lambda *a, **kw: SimpleNamespace(antenna_names=["A", "B"]))
    monkeypatch.setattr(core._solint, "geometry", lambda *a: None)
    monkeypatch.setattr(core, "_resolve_candidate", lambda *a: ({}, "linear"))
    monkeypatch.setattr(core, "_amplitude_combine", lambda *a: "")
    monkeypatch.setattr(core._solint, "model_resolve_compare",
                        lambda *a, **kw: dict(decision="apply", acceptance={"reason": "test"}))
    monkeypatch.setattr(core, "gaincal_every_observation", lambda **kw: Path(kw["caltable"]).mkdir())
    monkeypatch.setattr(core, "_copy_gate_flags", lambda *a: pytest.fail("transferring B's flags onto A"))
    with pytest.raises(ValueError, match="ANTENNA"):
        core.phase_resolve("src.ms", stage=2, solve={}, selection={}, engine_table="old.cal",
                           model_images_old=["old"], model_images_new=["new"], results_dir=str(tmp_path))


@pytest.mark.parametrize("kind", ["absolute", "relative"])
def test_copy_does_not_write_through_ms_links(tmp_path, kind):
    src = tmp_path / "input.ms"
    src.mkdir()
    backing = tmp_path / "FIELD"
    backing.mkdir()
    (backing / "table.dat").write_bytes(b"original")
    (src / "FIELD").symlink_to(backing if kind == "absolute" else "../FIELD")
    dst = tmp_path / "working.ms"
    core._copy_ms(src, dst)
    (dst / "FIELD" / "table.dat").write_bytes(b"changed")
    assert (src / "FIELD" / "table.dat").read_bytes() == b"original"


def test_failed_removal_is_not_recorded_as_deleted(monkeypatch, tmp_path):
    old = tmp_path / "old.cal"
    old.mkdir()
    before = len(core._DELETIONS)
    monkeypatch.setattr(core.shutil, "rmtree", lambda *a, **kw: None)
    with pytest.warns(UserWarning, match="old.cal"):
        core._safe_rmtree_path(old)
    assert old.exists() and len(core._DELETIONS) == before


def test_repeat_after_failure_keeps_the_previous_record(tmp_path):
    aj = job(tmp_path)
    aj._inspect_ms = lambda: (_ for _ in ()).throw(RuntimeError("first run"))
    with pytest.raises(RuntimeError, match="first run"):
        aj.run()
    record = tmp_path / "out" / "justification.json"
    before = record.read_bytes()
    Path(aj.cfg.vis).rmdir()
    with pytest.raises(FileNotFoundError):
        aj.run()
    assert record.read_bytes() == before


def test_old_amplitude_ms_is_disclosed_even_after_early_failure(tmp_path):
    aj = job(tmp_path)
    old = tmp_path / "out" / "final_selfcal_amplitude.ms"
    old.mkdir(parents=True)
    aj._inspect_ms = lambda: (_ for _ in ()).throw(RuntimeError("new failure"))
    with pytest.warns(UserWarning, match="final_selfcal_amplitude.ms"), pytest.raises(RuntimeError):
        aj.run()
    log = json.loads((old.parent / "justification.json").read_text())
    assert old.name in log["preexisting_products"] and old.exists()


def test_log_write_failure_keeps_primary_error(tmp_path):
    aj = job(tmp_path)
    aj._inspect_ms = lambda: (_ for _ in ()).throw(RuntimeError("MS read failed"))
    aj._write_justification_json = lambda: (_ for _ in ()).throw(OSError(errno.ENOSPC, "disk full"))
    with pytest.warns(UserWarning, match="disk full"), pytest.raises(RuntimeError, match="MS read failed"):
        aj.run()
    assert json.loads((aj.workdir / core.PROGRESS_FILE).read_text().splitlines()[-1])["ok"] is False


def test_partial_apply_excludes_other_fields_observations(tmp_path, monkeypatch):
    aj = job(tmp_path)
    aj._derived.update(resolved_field_id="3")
    table = Table(DATA=np.ones((1, 1, 3)))
    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=lambda: table))
    monkeypatch.setattr(core, "_data_pairs", lambda vis, field=None: (
        {(0, 0), (1, 0)} if field == "3" else {(0, 0), (1, 0), (2, 0)}))
    seen = []
    monkeypatch.setattr(core, "casatasks", SimpleNamespace(
        applycal=lambda **kw: seen.append(kw["observation"])))
    aj._applycal("m", "t", leave={(1, 0)})
    assert seen == ["0"]


def test_single_hand_g1_reports_the_two_hand_assumption(tmp_path, monkeypatch):
    # A single XX hand, weight 2 per channel on the nine baselines to antenna 9.
    a, b = np.triu_indices(10, 1)
    data = np.ones((1, 2, a.size), complex)
    w = np.broadcast_to(np.where(b == 9, 2., 12.5), data.shape)
    r = core._solint.reduce_visibilities(data, data, np.zeros_like(data, bool), w, corr_types=[9])
    vs = core._solint.VisSummary(a*0, a*0, a*0+1, a*0, a, b, r["y"], r["P"], list("ABCDEFGHIJ"))
    aj = job(tmp_path)
    aj._sc = dict(geom=core._solint.geometry(vs), combine_spw="spw")
    aj.justification["derived"]["spectral_setup"] = {"corr_types": [[9]]}
    cand = dict(kind="eb", gaincal_solint="inf", label="eb")
    snr = core._solint.gate_table(vs, aj._sc["geom"], cand, np.ones(a.size), "spw").snr[0]
    assert snr[-1] == pytest.approx(6.) and np.median(snr) / np.sqrt(2) > 5
    z = np.zeros(10, int)
    table = Table(FLAG=np.zeros((2, 1, 10), bool), TIME=z.astype(float), OBSERVATION_ID=z,
                  SPECTRAL_WINDOW_ID=z, ANTENNA1=np.arange(10))
    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=lambda: table))
    with pytest.warns(UserWarning, match="single parallel hand"):
        rec = aj._gate_caltable("t", vs, cand, np.ones(a.size), per_polarisation=True)
    assert rec["per_antenna"] == {"J": 1}


def test_short_write_preserves_last_complete_record(tmp_path, monkeypatch):
    aj = job(tmp_path)
    aj.workdir = tmp_path
    record = tmp_path / "justification.json"
    record.write_text('{"previous": true}')

    def short_write(obj, stream, **kw):
        stream.write("{")
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(core.json, "dump", short_write)
    with pytest.raises(OSError, match="disk full"):
        aj._write_justification_json()
    assert record.read_text() == '{"previous": true}'


@pytest.mark.parametrize("kind", ["image", "re-solve"])
def test_no_replacement_over_a_stale_product(tmp_path, monkeypatch, kind):
    monkeypatch.setattr(core.shutil, "rmtree", lambda *a, **kw: None)
    monkeypatch.setattr(core, "_require_casa", lambda: None)
    monkeypatch.setattr(core, "get_antenna_rows", lambda *a: (["A"], ["X"], []))
    monkeypatch.setattr(core, "_copy_ms", lambda *a: pytest.fail("started with an old table"))
    stale = tmp_path / ("clean_sc1.image" if kind == "image" else core.PHASE_RESOLVE_FILES["table"])
    stale.mkdir()
    with pytest.warns(UserWarning, match="could not remove"), pytest.raises(core.StorageError):
        if kind == "image":
            core._safe_rmtree_glob(tmp_path, "clean_sc1.*")
        else:
            core.phase_resolve("src.ms", stage=2, solve={}, selection={}, engine_table="old.cal",
                               model_images_old=["old"], model_images_new=["new"], results_dir=str(tmp_path))



@pytest.mark.parametrize("interp", ["linear", "linearperobs"])
def test_reach_does_not_claim_an_observation_excluded_from_applycal(monkeypatch, interp):
    from ajisai.diagnostics import GainIndex
    index = GainIndex([0., 0.], [0, 0], [0, 0], [0, 1], [False, False])
    block = (0, np.array([0., 100.]), np.array([0, 1]), np.array([0, 0]), np.array([1, 1]),
             [(0, np.array([1., 3.]))])
    monkeypatch.setattr(core, "_gain_diagnostics", lambda *a: ({}, index))
    monkeypatch.setattr(core, "visibility_weight_blocks", lambda *a: [block])
    selection = {"missing_observations": [{"observation": 1, "spws": [0]}]}
    core._stage_diagnostics(selection, "m", "0", [("t", None)], interp, {})
    assert selection["correction_reach"]["total"]["fractions"] == {
        "own": .25, "previous": .75, "interpolated": 0.}



def test_failed_cover_keeps_a_neighbouring_file(tmp_path, monkeypatch):
    model = tmp_path / "sky.model"
    model.mkdir()
    other = tmp_path / "sky.model.ft_cover"
    other.write_text("independent")
    monkeypatch.setattr(core, "_image_spectral_axis", lambda p: (230.e9, 1.e9))
    monkeypatch.setattr(core, "_data_frequency_edges", lambda p: (225.e9, 235.e9))

    def interrupted(path):
        raise RuntimeError("cannot open image")

    monkeypatch.setattr(core, "casatools", SimpleNamespace(image=lambda: SimpleNamespace(open=interrupted)))
    with pytest.raises(RuntimeError, match="cannot open image"):
        core.models_covering_data([str(model)], "m")
    assert other.is_file() and other.read_text() == "independent"
    assert set(tmp_path.iterdir()) == {model, other}


def test_mosaic_prediction_keeps_unrelated_files(tmp_path, monkeypatch):
    note = tmp_path / "amplitude_predict.notes"
    note.write_text("independent")

    def tclean(**kwargs):
        Path(kwargs["imagename"] + ".image").mkdir()

    monkeypatch.setattr(core, "casatasks", SimpleNamespace(tclean=tclean))
    core.predict_model_column("copy.ms", 0, ["m.model"], gridder="mosaic", cell="0.05arcsec",
                              imsize=[256, 256], phasecenter="J2000 10h00m00s -30d00m00s", workdir=tmp_path)
    assert note.is_file() and note.read_text() == "independent"
    assert set(tmp_path.iterdir()) == {note}



@pytest.mark.parametrize("flag_xx", [False, True])
def test_model_check_uses_the_hands_that_can_be_solved(monkeypatch, flag_xx):
    model = np.zeros((4, 2, 1))
    model[[0, 3], 0, 0] = 1.
    flags = np.zeros_like(model, bool)
    flags[3, 1, 0] = True
    flags[0, 1, 0] = flag_xx
    if not flag_xx:
        model[1, 1, 0] = 1.
    tb = Table(SPECTRAL_WINDOW_ID=np.array([0]), POLARIZATION_ID=np.array([0]),
               CORR_TYPE=np.array([[9], [10], [11], [12]]),
               FLAG_ROW=np.zeros(1, bool), FLAG=flags, MODEL_DATA=model)
    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=lambda: tb))
    issues = core.model_column_problems("m", None)
    assert len(issues) == int(not flag_xx)
    if issues:
        assert "[1]" in issues[0]

