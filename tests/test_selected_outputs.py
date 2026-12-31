"""Selected fields and replacing earlier products, without CASA."""
from pathlib import Path
from types import SimpleNamespace
import os

import numpy as np
import pytest

from ajisai import AJISAI, AJISAIConfig, SelfcalStep, core, ms_utils, solint
from tests.test_on_source_time import FakeMsmd, ON
from tests.test_selfcal_bookkeeping import _fake_imaging, _pipeline


def _job(vis, out):
    return AJISAI(AJISAIConfig(vis=str(vis), results_dir=str(out), verbose=False, show_banner=False))


@pytest.mark.parametrize("relative", [True, False])
def test_input_subtable_inside_previous_product(tmp_path, monkeypatch, relative):
    monkeypatch.chdir(tmp_path)
    root = Path("results/final_selfcal.ms")
    (root / "FIELD").mkdir(parents=True)
    (root / "FIELD/table.dat").write_bytes(b"original")
    vis = Path("linked.ms")
    vis.mkdir()
    (vis / "FIELD").symlink_to(Path("..") / root / "FIELD" if relative else (root / "FIELD").absolute())
    job = _job(vis, root.parent)
    # A DATA split needs its source's FIELD even if the input MS has another name.
    job._selected_stage = lambda: dict(data_ms=str(vis), stage=0)
    def split(**kw):
        assert (vis / "FIELD/table.dat").read_bytes() == b"original"
    monkeypatch.setattr(core, "casatasks", SimpleNamespace(split=split))
    job._inspect_ms = job._write_final_ms
    with pytest.raises(ValueError, match="own files"):
        job.run()
    assert (vis / "FIELD/table.dat").read_bytes() == b"original"
    assert not (root.parent / "intermediate").exists()


def test_broken_delivery_links_are_replaced(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = Path("results")
    out.mkdir()
    for name in ("final.image", "final.fits"):
        (out / name).symlink_to("../old." + name)
    job = _job("data.ms", out)
    job._setup_workdir()
    job.best_fits, job.best_image = "current.fits", "current.image"
    Path(job.best_fits).write_bytes(b"current")
    Path(job.best_image).mkdir()
    Path(job.best_image, "table.dat").write_bytes(b"current")
    job._copy_final()
    assert not Path("old.final.fits").exists()
    assert sorted(job.justification["preexisting_products"]) == ["final.fits", "final.image"]
    assert (out / "final.image/table.dat").read_bytes() == b"current"
    assert (out / "final.fits").read_bytes() == b"current"
    assert not (out / "final.fits").is_symlink()


def test_stale_split_destination_stops_before_any_solve(tmp_path, monkeypatch):
    job, tasks, events, _ = _pipeline(tmp_path, monkeypatch)
    _fake_imaging(job, events)
    # The recorder simulates an unsuccessful removal.
    (job.workdir / "intermediate/selfcal_1.ms").mkdir()
    with pytest.raises(core.StorageError):
        job._run_iteration(1, SelfcalStep("p", "inf"))
    assert not tasks.named("split")


def test_failed_split_is_not_delivered(tmp_path, monkeypatch):
    job = _job("data.ms", tmp_path)
    job.workdir = tmp_path
    job._selected_stage = lambda: {"data_ms": "data.ms", "stage": 0}
    def failed(**kw):
        Path(kw["outputvis"]).mkdir()
        return False
    monkeypatch.setattr(core, "casatasks", SimpleNamespace(split=failed))
    with pytest.raises(core.StorageError):
        job._write_final_ms()
    assert job.final_ms is None and job.justification["final_ms"] is None


@pytest.mark.parametrize("field", [None, "same"])
def test_on_source_time_of_the_field_used(tmp_path, monkeypatch, field):
    ms = FakeMsmd([(0, 1, 0, ON, [0., 6., 12.]), (1, 1, 1, ON, [60., 90.])], {"same": [0, 1]})
    class Table:
        def open(self, path):
            pass
        def close(self):
            pass
        def getcol(self, key):
            return np.array({"FIELD_ID": [0, 1], "NAME": ["same", "same"], "NUM_CHAN": [2]}[key])
    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=Table))
    monkeypatch.setattr(core, "_compute_avg_integration_time", lambda *a: 6.)
    monkeypatch.setattr(core, "get_on_source_time", lambda v, field: ms_utils._on_source_seconds(ms, field, ON))
    monkeypatch.setattr(core, "get_median_frequency", lambda v: 100e9)
    job = AJISAI(AJISAIConfig(vis=str(tmp_path), field=field, verbose=False))
    job.select_refant = lambda: dict(refant="A", refant_id=0, antenna_names=["A"])
    job._prepare_working_vis = lambda: None
    job._spectral_setup = lambda v, fid: dict(fmin_hz=99e9, fmax_hz=101e9, corr_types=[[9]])
    job._inspect_ms()
    assert job._field_int() == 0
    assert job.justification["derived"]["onsource_time_sec"]["value"] == 12.


def test_amplitude_resolves_duplicate_names_within_the_field(tmp_path, monkeypatch):
    from tests.test_ampstage_entry import _entry_fakes, sim
    from tests.test_ampstage_resolve import _rows
    vs, _ = sim.simulate(n_ant=10, n_scans=3, n_int=8, r=30., sigma_amp=.02, seed=2)
    vs = _rows(vs, (vs.a1 != 0) & (vs.a2 != 0))
    vs.antenna_names[0:2] = ["X", "X"]
    _entry_fakes(monkeypatch, vs, [])
    monkeypatch.setattr(core, "_fields_with_rows", lambda vis: 2)
    # Antenna 0 occurs only in the other field. Antenna 1 has some flags.
    xyz = np.arange(30.).reshape(10, 3)
    monkeypatch.setattr(core, "get_antenna_rows", lambda v: (vs.antenna_names, list(range(10)), xyz))
    monkeypatch.setattr(core, "get_antenna_ids_with_rows", lambda v, field=None: set(range(int(field is not None), 10)))
    monkeypatch.setattr(core, "get_antenna_flag_counts", lambda v, field:
                        [(0 if field is not None else 10, 0), (10, 3)] + [(10, 0)] * 8)
    result = core.selfcal_amplitude("data.ms", model_images=["sky.model"], results_dir=str(tmp_path),
                                    field="0", refant="X", peak_snr=1.)
    assert result["engine"]["reference"]["refant_id"] == 1


def test_combined_g1_stop_names_the_failing_field():
    # Two EBs with three weak windows each, one EB with a single faint field.
    a, b = np.triu_indices(8, 1)
    obs = np.repeat([0, 0, 0, 1, 1, 1, 2], a.size)
    spw = np.repeat([0, 1, 2, 0, 1, 2, 0], a.size)
    power = np.where(obs == 2, 1., 16.) / 7.
    half = np.stack([power, power]) / 2
    vs = solint.VisSummary(time=10. * obs, obs=obs, scan=obs, field=np.where(obs == 2, 2, 1), spw=spw,
                           a1=np.tile(a, 7), a2=np.tile(b, 7), y=power, P=power, y_half=half, P_half=half,
                           antenna_names=list("ABCDEFGH"))
    rec = solint.evaluate_stage(1, vs, [], solint.geometry(vs), combine_spw="spw", refant=0)
    fallback = rec["stage1_spw_fallback"]
    assert fallback["per_spw"]["snr_median"] == pytest.approx(4.)
    assert fallback["combined"]["snr_median"] == pytest.approx(np.sqrt(48))
    assert rec["decision"] == "stop"
    assert "field(s) 2" in rec["reason"]


def test_previous_permissions_are_kept(tmp_path):
    path = tmp_path / "justification.json"
    path.write_text("{}")
    path.chmod(0o600)
    job = _job("data.ms", tmp_path)
    job.workdir = tmp_path
    old = os.umask(0o022)
    try:
        job._write_justification_json()
    finally:
        os.umask(old)
    assert path.stat().st_mode & 0o777 == 0o600


def test_autocorrelation_cannot_supply_missing_model(monkeypatch):
    from tests.test_run_boundaries import Table

    class Model(Table):
        def query(self, query, **kw):
            keep = np.array([True, "ANTENNA1!=ANTENNA2" not in query.replace(" ", "")])
            return Table(**{k: self.cols[k][..., keep] for k in ("FLAG", "MODEL_DATA")})

    model = np.ones((1, 2, 2))
    model[0, 1, 0] = 0.  # no prediction for the cross-correlation in channel 1
    tb = Model(SPECTRAL_WINDOW_ID=np.array([0]), POLARIZATION_ID=np.array([0]), CORR_TYPE=np.array([[9]]),
               FLAG=np.zeros_like(model, bool), MODEL_DATA=model)
    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=lambda: tb))
    issues = core.model_column_problems("data.ms", 1)
    assert len(issues) == 1 and "[1]" in issues[0]


@pytest.mark.parametrize("kind", ["phase", "several", "amplitude"])
def test_partial_apply_mixed_shapes(kind, tmp_path, monkeypatch):
    from tests.test_run_boundaries import Table
    data = [np.arange(n)[None, :] + i * 10. for i, n in enumerate([2, 5, 2, 5])]
    corrected = [x + 100 for x in data]

    class Mixed(Table):
        def getcolshapestring(self, col, start, n):
            return [str(list(x.shape)) for x in data[start:start+n]]

        def isscalarcol(self, col):
            return col != "DATA"

        def getcol(self, col, start=0, n=None):
            if col == "DATA":
                return np.stack(data[start:start+n], axis=-1)
            return super().getcol(col, start, n)

        def putcol(self, col, values, start, n):
            assert col == "CORRECTED_DATA"
            for i in range(n):
                corrected[start+i][:] = values[..., i]

    tb = Mixed(CORRECTED_DATA=np.ones(4), OBSERVATION_ID=np.zeros(4), FIELD_ID=np.array([1, 1, 0, 0]),
               SPECTRAL_WINDOW_ID=np.array([0, 1]), DATA_DESC_ID=np.array([0, 1, 0, 1]))
    calls = []

    def applycal(field, observation, spw, **kw):
        calls.append((field, observation, spw))
        corrected[0][:] = data[0] + 1.

    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=lambda: tb))
    monkeypatch.setattr(core, "casatasks", SimpleNamespace(applycal=applycal))
    job = _job("data.ms", tmp_path)
    job._derived["resolved_field_id"] = "1"
    leave = {(0, 1)}
    if kind == "phase":
        job._applycal("data.ms", "t", leave=leave)
    elif kind == "several":
        job._applycal_tables("data.ms", [("t", None)], leave=leave)
    else:
        core._apply_amplitude_table("data.ms", "t", None, leave=leave, field=1)
    assert calls == [("1", "0", "0")]
    for i, x in enumerate(corrected):
        np.testing.assert_array_equal(x, data[i] + int(i == 0))
