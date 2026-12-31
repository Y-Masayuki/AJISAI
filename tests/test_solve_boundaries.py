"""Boundary cases for the visibility summaries, gates and table checks."""

import numpy as np
import pytest

from ajisai import ampstage, core, mlphase, solint


def _summary(a1, a2, **columns):
    n = len(a1)
    return solint.VisSummary(
        time=np.zeros(n), scan=np.ones(n), obs=np.zeros(n), spw=np.zeros(n),
        a1=a1, a2=a2, antenna_names=[str(i) for i in range(max(a2) + 1)],
        **columns)


@pytest.mark.parametrize("corr", [[10, 11], [6, 7], [9], [12], [5], [8]])
def test_only_parallel_hands_enter_the_solve(corr):
    data = np.ones((len(corr), 2, 1), complex)
    result = solint.reduce_visibilities(data, data, np.zeros_like(data, bool),
                                        np.ones(data.shape), corr_types=corr,
                                        halves=True, per_hand=True)
    nch = 2 if len(corr) == 1 else 0
    for name in ("n_valid", "S", "W", "y", "P", "S_hand", "y_hand", "y_half_hand", "y_half", "P_half"):
        assert result[name].sum() == nch, name


def test_g1_per_field_uses_the_requested_threshold():
    vs = _summary([0, 0], [1, 1], y=[1, 1], P=[1, 1], field=[2, 4])
    units = solint.Units(np.arange(2), np.arange(2), vs.obs, vs.spw, np.ones(2))
    snr = np.array([[6., 6.], [7., 7.]])
    assert solint.g1_per_field(vs, units, snr)["pass"]
    assert solint.g1_per_field(vs, units, snr, threshold=7.)["failing_fields"] == ["2"]


@pytest.mark.parametrize("fallback", [False, True])
def test_g1_explains_a_field_failure_above_the_global_threshold(fallback):
    # Pointing 2 was observed in the faint window only.
    a1, a2 = np.triu_indices(8, 1)
    spw = np.repeat([0, 1, 2], a1.size)
    field = np.where(spw == 2, 2, 1)
    P = np.where(field == 2, 1., 100.) / 7.
    halves = np.stack([P, P]) / 2
    vs = solint.VisSummary(time=10. * field, obs=np.zeros(len(P)), scan=field, field=field, spw=spw,
                           a1=np.tile(a1, 3), a2=np.tile(a2, 3), y=P, P=P, y_half=halves, P_half=halves,
                           antenna_names=list("ABCDEFGH"))
    rec = solint.evaluate_stage(1, vs, [], solint.geometry(vs), combine_spw="spw", refant=0,
                                spw_fallback=fallback)
    if fallback:
        assert rec["stage1_spw_fallback"]["used"]
        g1 = rec["stage1_spw_fallback"]["per_spw"]
    else:
        assert rec["decision"] == "stop"
        g1 = rec["candidates"][0]["g1"]
    assert g1["snr_median"] == pytest.approx(10.)
    assert "10.00 per spw < 5" not in rec["reason"]
    assert "field(s) 2" in rec["reason"]


@pytest.mark.parametrize("value", [complex(np.nan), complex(np.inf), 0j, np.exp(2e-6j), 1 + 0j])
def test_phase_table_requires_defined_phases(value):
    vs = _summary([0], [1], y=[1], P=[1])
    units = solint.Units(np.array([0]), vs.time, vs.obs, vs.spw, np.ones(1))
    good = np.ones((1, 2), bool)
    cp = np.array([[[1., value]]], complex)
    rec = mlphase.write_checks(
        np.array([0, 0]), np.ones(2, bool), np.arange(2), np.zeros(2), np.zeros((1, 2)),
        good, good, cp, np.zeros_like(cp, bool), vs, units, {0: 1.}, 0)
    assert rec["pass"] == (value == 1)


def test_remote_antenna_is_not_a_closure_trend():
    # Four antennas on a square, one far away. The long-baseline bin is
    # exactly the column of antenna 4, even with unequal visibility weights.
    pos = np.array([[0., 0.], [0., 20.], [20., 0.], [20., 20.], [1000., 0.]])
    a1, a2 = np.triu_indices(len(pos), 1)
    uv = np.linalg.norm(pos[a1] - pos[a2], axis=1)
    P = np.full(a1.size, 1e4)
    y = P * np.where(a2 == 4, 1.04, 1.)
    vs = _summary(a1, a2, y=y, P=P, uvdist_m=uv)
    result = ampstage.uv_trend_test(vs, np.ones(a1.size))[0]
    assert len(result["bins"]) == 2
    assert result["dof"] == 0
    assert result["D"] == pytest.approx(0., abs=1e-10)
    assert result["pass"] and result["threshold"] is None


def test_sparse_amplitude_trend_uses_the_rank_of_the_full_design():
    # In one scan, only 0-1 and the six baselines of 2..5 have usable
    # cells. The first two antenna columns are identical.
    a1 = np.array([0, 2, 2, 2, 3, 3, 4])
    a2 = np.array([1, 3, 4, 5, 4, 5, 5])
    uv = np.array([20., 20., 20., 1000., 28., 990., 980.])
    A = np.eye(6)[a1] + np.eye(6)[a2]
    B = np.column_stack([A, uv > 100])
    gain = np.exp(A @ np.linspace(-.03, .03, 6))
    P = np.full(a1.size, 1e5)
    vs = _summary(a1, a2, y=P * gain, P=P, uvdist_m=uv)
    result = ampstage.uv_trend_test(vs, np.ones(a1.size))[0]
    assert len(result["bins"]) == 2
    assert result["dof"] == np.linalg.matrix_rank(B) - np.linalg.matrix_rank(A) == 0
    assert result["R1"] == pytest.approx(0., abs=1e-10)


def test_one_integration_is_the_only_interval_passing_g1():
    # The strong observation has five windows and two scans, the weak
    # observation has only one integration. On combining windows, many
    # weak antennas pull the median down for intervals of two slots or more.
    rows = []
    for obs, nant, n_spw, n_time, weight in [(0, 9, 5, 8, 25.), (1, 40, 1, 1, .01)]:
        for t in range(n_time):
            y = weight + (-1) ** t * np.sqrt(weight / 2) if obs == 0 else weight
            for spw in range(n_spw):
                for a, b in zip(*np.triu_indices(nant, 1)):
                    rows.append((obs, spw, t // 4, 100 * obs + t, a, b, y, weight))
    obs, spw, scan, time, a1, a2, y, P = np.array(rows).T
    vs = solint.VisSummary(time=time, obs=obs, scan=scan, spw=spw, a1=a1, a2=a2, y=y, P=P,
                           antenna_names=[str(i) for i in range(40)], interval=np.ones(len(rows)))
    geom = solint.geometry(vs)
    first = solint.evaluate_stage(1, vs, [], geom, combine_spw="spw", refant=0)
    assert first["decision"] == "apply"
    saved = first["_"]
    chain = [solint.StageSolve(1, saved["chosen"], vs, saved["s_rows"], saved["chosen_corr"],
                               combine_spw="spw")]
    rec = solint.evaluate_stage(2, vs, chain, geom, combine_spw="all", refant=0, h3="walk_ab")
    assert [c["label"] for c in rec["candidates"] if c["g1"]["pass"]] == ["1s"]
    assert rec["decision"] == "stop" and rec["chosen"] is None
    assert "even/odd" in rec["reason"]


@pytest.mark.parametrize("gaintype", ["T", "G"])
def test_phase_resolve_replays_the_engines_g1(gaintype, tmp_path, monkeypatch):
    # Changing the point-source position changes the predicted phase at
    # four antennas only. They reach G1 when the hands are combined.
    a1, a2 = np.triu_indices(10, 1)
    P = np.where(a2 >= 6, 4., 25.)
    angle = np.array([0.] * 6 + [.8, -.8, .9, -.9])
    sky = np.exp(1j * (angle[a1] - angle[a2]))
    weights = np.stack([.45 * P, .55 * P])

    def summary(model):
        y = weights * sky * np.conj(model)
        return _summary(a1, a2, y=y.sum(axis=0), P=P, y_half=y, P_half=weights)

    old, new = summary(1.), summary(sky)
    tables = iter((old, new))
    monkeypatch.setattr(core, "_require_casa", lambda: None)
    monkeypatch.setattr(core, "_field_id_for", lambda *args: 0)
    monkeypatch.setattr(core, "_copy_ms", lambda *args: None)
    monkeypatch.setattr(core, "get_antenna_rows", lambda *args: (old.antenna_names, [], []))
    monkeypatch.setattr(core, "_require_antenna_rows", lambda *args: None)
    monkeypatch.setattr(core, "predict_model_column", lambda *args, **kw: {})
    monkeypatch.setattr(core, "model_column_problems", lambda *args: [])
    monkeypatch.setattr(core, "read_vis_summary", lambda *args, **kw: next(tables))
    out = core.phase_resolve(
        str(tmp_path / "data.ms"), stage=1, solve={"gaintype": gaintype}, selection={"chosen": "EB"},
        engine_table=str(tmp_path / "engine"), model_images_old=[str(tmp_path / "old")],
        model_images_new=[str(tmp_path / "new")], results_dir=str(tmp_path / "out"), write_table=False)
    result = out["record"]["compare"]
    assert result["split"] == "band"
    if gaintype == "G":
        assert result["decision"] == "keep", result
        assert abs(result["improvement_corr"]) < 1e-10
        assert result["baseline_phase_change"]["rms_rad"] < 1e-10
    else:
        assert result["decision"] == "apply", result
        assert result["improvement_corr"] > result["sigma"] > 0
