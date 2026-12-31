"""Small designs with explicit answers, independent of CASA."""
import json
import os
import stat

import numpy as np
import pytest

from ajisai import core, perant, solint as so


EB = dict(kind="eb", label="EB", gaincal_solint="inf")


def _band(low, extra=False):
    i, j = np.triu_indices(6 + int(extra), 1)
    p = np.where(j < 6, 20., 0.)
    lo = np.where(j < 6, low if low is not None else np.where(j == 5, 2., 12.), 0.)
    halves = np.stack([lo, p - lo])
    data = halves * np.exp(1j * (.04 * (i ** 2 - j ** 2) + .03 * j * np.array([[-1], [1]])))
    return so.VisSummary(i * 0, i * 0, i * 0 + 1, i * 0, i, j, data.sum(axis=0), p,
                         list("ABCDEFG" if extra else "ABCDEF"), y_half=data, P_half=halves)


@pytest.mark.parametrize("low", [5., .5, None, 10.])
def test_loss_is_averaged_over_the_data_actually_scored(low):
    vs = _band(low)
    geom = so.geometry(vs)
    splits = so.make_splits(vs, geom, "band")
    noise = np.ones(vs.n_rows)
    # One solution for each antenna. Weight each end by its incident
    # *held* power, evaluate the loss at its *training* SNR.
    incident = np.eye(6)[vs.a1] + np.eye(6)[vs.a2]
    power = vs.P_half @ incident
    expected = np.sum(power[::-1] * so.phase_loss(np.sqrt(power))) / power.sum()
    extrap = np.sum(power[::-1] * so.extrapolated_loss(np.sqrt(power))) / power.sum()
    rec = so.loss_correction(vs, geom, EB, splits, noise, "all")
    assert rec["thermal_held"] == pytest.approx(expected, abs=1e-10)
    assert rec.get("held_extrapolated", 0.) == pytest.approx(extrap, abs=1e-10)
    pair = perant.G2Pair(vs, geom, splits, [noise * 0] * 2, noise, [EB], 0, 4, loss=so.phase_loss)
    other = pair.loss(np.zeros(6, int), variant="B")
    assert other["thermal_held"] == pytest.approx(expected, abs=1e-10)


def test_antenna_without_held_power_does_not_add_a_jackknife_replicate():
    def score(vs):
        geom = so.geometry(vs)
        splits = so.make_splits(vs, geom, "band")
        return so.holdout_coherence(vs, geom, EB, [np.zeros(vs.n_rows)] * 2, splits, np.ones(vs.n_rows), "all")
    ref = score(_band(5.))
    extra = score(_band(5., extra=True))
    assert ref["C_held"] == pytest.approx(extra["C_held"])
    assert ref["n_jackknife"] == extra["n_jackknife"] == 6
    assert extra["sigma"] == pytest.approx(ref["sigma"], abs=1e-10)


@pytest.mark.parametrize("ref", [0, 3])
def test_fisher_centre_excludes_unreachable_antennas(ref):
    mat = np.zeros((2, 8, 8))
    mat[:, :5, :5] = (1 - np.eye(5)) * 6.25
    mat[0, 5, 6] = mat[0, 6, 5] = 187.5
    w = mat.sum(axis=2)
    fr, fw = perant.fisher_snr(mat, w, w > 0, ref)
    # Complete five-antenna graph, covariance about the mean is
    # (I - 11'/5) / (5 * 6.25), independent of the phase origin.
    np.testing.assert_allclose(fw[:, :5], 6.25, rtol=0, atol=1e-10)
    assert np.all(fr[0, 5:7] == 0) and np.all(np.isnan(fw[0, 5:7]))


def test_adjacent_scans_never_overwrite_an_integration_on_the_fft_grid():
    vs = so.VisSummary([0., 1.5, 2.5], [0]*3, [4, 2, 3], [0]*3, [0]*3, [1]*3,
                       [9]*3, [9]*3, ["A", "B"], interval=[1]*3)
    geom = so.geometry(vs)
    s = {0: {"s": 1.}}
    assert so.snr_rates(vs, s, geom)["median"] == pytest.approx(3.)
    lag = so.lag_structure_function(vs, s, geom)
    assert sum(lag["n_pairs"]) == 3
    assert lag["tau_s"][0] == pytest.approx(1.)


@pytest.mark.parametrize("link", [False, True])
def test_replacing_record_preserves_neighbours_and_private_mode(tmp_path, link):
    job = core.AJISAI(core.AJISAIConfig(vis="in.ms"))
    job.workdir = tmp_path
    record = tmp_path / "justification.json"
    record.write_text("{}")
    record.chmod(0o600)
    part = tmp_path / f"justification.json.{os.getpid()}.part"
    other = tmp_path / "note" if link else part
    other.write_text("private")
    if link:
        part.symlink_to(other)
    job._write_justification_json()
    assert json.loads(record.read_text())["stages"] == []
    assert part.exists() and other.read_text() == "private"
    assert stat.S_IMODE(record.stat().st_mode) == 0o600


def test_input_subtable_in_previous_result_survives_rerun(tmp_path):
    source, results = tmp_path / "input.ms", tmp_path / "out"
    source.mkdir()
    old = results / "final_selfcal.ms"
    sub = old / "FIELD"
    sub.mkdir(parents=True)
    (sub / "table.dat").write_bytes(b"only copy")
    (source / "FIELD").symlink_to(sub)
    job = core.AJISAI(core.AJISAIConfig(vis=str(source), results_dir=str(results)))
    with core._inputs_kept([source]), pytest.raises(ValueError, match="would be deleted"):
        job._check_inputs_are_not_products()
        core._remove_before_write(old)
    assert (source / "FIELD" / "table.dat").read_bytes() == b"only copy"


@pytest.mark.parametrize("cross_flag", [False, True])
def test_model_coverage_only_checks_cross_correlations(monkeypatch, cross_flag):
    from types import SimpleNamespace
    from tests.test_run_boundaries import Table

    class MS(Table):
        def query(self, query, **kwargs):
            selected = [0] if "ANTENNA1!=ANTENNA2" in query.replace(" ", "") else [0, 1]
            return Table(**{name: self.cols[name][..., selected] for name in ("FLAG", "MODEL_DATA")})

    tab = MS(SPECTRAL_WINDOW_ID=np.array([0]), POLARIZATION_ID=np.array([0]),
             CORR_TYPE=np.array([[9]]), FLAG=np.array([[[False, False], [cross_flag, False]]]),
             MODEL_DATA=np.array([[[1., 1.], [0., float(not cross_flag)]]]))
    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=lambda: tab))
    assert bool(core.model_column_problems("vis", None)) == (not cross_flag)


@pytest.mark.parametrize("gridder", ["standard", "mosaic"])
def test_amplitude_accepts_existing_model_with_prediction_prefix(tmp_path, monkeypatch, gridder):
    from tests.test_ampstage_entry import _run

    model = tmp_path / "amp" / "amplitude_predict.model"
    model.mkdir(parents=True)
    (model / "table.dat").write_bytes(b"input")
    out, tasks, events, _ = _run(tmp_path, monkeypatch, model_images=[str(model)], gridder=gridder,
                                cell="0.1arcsec", imsize=[128, 128], phasecenter="J2000 10h00m00s -30d00m00s")
    assert out["record"]["decision"] == "apply"
    assert (model / "table.dat").read_bytes() == b"input"
    if gridder == "mosaic":
        assert tasks.named("tclean")[0]["imagename"] + ".model" != str(model)
    assert ("rm", str(model)) not in events


def test_zero_power_station_leaves_structure_function_error_unchanged():
    def lag(extra):
        v = _band(5., extra)
        a, b = np.tile(v.a1, 2), np.tile(v.a2, 2)
        t = np.repeat([0, 1], v.n_rows)
        p = np.tile(v.P, 2)
        data = p * np.exp(.02j * t * (a*a - b*b))
        state = so.VisSummary(t, t*0, t*0, t*0, a, b, data, p, v.antenna_names)
        return so.lag_structure_function(state, {0: {"s": 1.}}, so.geometry(state))
    ref, extra = lag(False), lag(True)
    assert ref["n_pairs"] == extra["n_pairs"] == [15]
    assert ref["sigma_D"][0] == pytest.approx(extra["sigma_D"][0], abs=1e-10)


def test_reference_fallback_names_its_actual_population(monkeypatch):
    xyz = np.zeros((4, 3))
    xyz[:, 0] = [0., 10., 20., 1000.]
    monkeypatch.setattr(core, "_require_casa", lambda: None)
    monkeypatch.setattr(core, "get_antenna_rows", lambda vis: (list("ABCD"), list("abcd"), xyz))
    monkeypatch.setattr(core, "get_antenna_flag_counts", lambda vis, field: [(2, 1)] * 3 + [(0, 0)])
    rec = core.select_refant("vis", strategy="hybrid", field="3")
    assert rec["refant"] == "B" and rec["center_xyz"][0] == 10.
    assert rec["fallback_used"] and "all antennas" not in rec["reason"]
