"""
Which solution a gaincal table row belongs to (``solint.match_solution_units``), numpy only.

gaincal writes a solution over several scans at a mean time in which the scans weigh by their (model) amplitude. With
short scans scattered over a long time that mean can lie much farther from the predicted time than the integration time
on source, so the row belongs to the solution whose data cover its TIME.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from ajisai import mlphase as ml
from ajisai import solint as so
from tests import solint_sim as sim

IT = 6.0
MJD_S = 5.0e9           # table times are MJD seconds: the matching must hold at that size


def _scattered(n_scans=12, n_int=5, gap=300.0, offset=MJD_S, seed=3, **kw):
    """Scans of 30 s spread over an hour."""
    vs, _ = sim.simulate(n_ant=8, n_scans=n_scans, n_int=n_int, it=IT, gap=gap, seed=seed, obs_offset=offset,
                         interval=True, **kw)
    return vs


def _cand(geom, kind):
    return next(c for c in so.geometry_candidates(geom) if c["kind"] == kind)


def _gate(vs, geom, cand, mode=False):
    return so.gate_table(vs, geom, cand, so._s_rows(vs, so.noise_scale(vs, geom)), mode)


def _amplitude_times(vs, amp_of_scan):
    """The TIME of one solution per observation and antenna: the mean weighted by each scan's amplitude."""
    t, o, a = [], [], []
    for ob in np.unique(vs.obs):
        for ant in range(vs.n_ant):
            r = (vs.obs == ob) & ((vs.a1 == ant) | (vs.a2 == ant))
            w = np.array([amp_of_scan[int(s)] for s in vs.scan[r]])
            t.append(np.sum(w * (vs.time[r] - MJD_S)) / np.sum(w) + MJD_S)
            o.append(ob)
            a.append(ant)
    return np.array(t), np.array(o), np.array(a)


@pytest.fixture(scope="module")
def two_blocks():
    """Two execution blocks of an hour with a scan amplitude that falls with time."""
    a = _scattered(seed=3)
    b = _scattered(seed=4, offset=MJD_S + 86400.0)
    vs, _ = sim.concat([(a, None), (b, None)])
    geom = so.geometry(vs)
    t, o, ant = _amplitude_times(vs, {k + 1: 1.0 / (1.0 + k) for k in range(12)})
    return vs, geom, t, o, ant


def test_scattered_scans_with_unequal_amplitudes_are_matched(two_blocks):
    vs, geom, t, o, ant = two_blocks
    cand = _cand(geom, "eb")
    units = so.solution_units(vs, geom, cand, False)
    spw = np.zeros(t.size, int)
    # the rows lie farther from the predicted time than half the time on source
    j, ok, dt = ml.match_rows(units, geom.int_time, t, o, spw, ant, vs.n_ant)
    assert not ok.any() and dt.min() > 0.5 * IT * units.n_times.max()
    j, ok, _ = ml.match_rows(units, geom.int_time, t, o, spw, ant, vs.n_ant,
                             coverage=ml.unit_coverage(vs, units)[:2])
    assert ok.all() and np.array_equal(units.obs[j], o)
    gt = _gate(vs, geom, cand)
    weak = dataclasses.replace(gt, snr=np.where(np.arange(vs.n_ant)[None, :] == 2, 1.0, 9.0) * np.ones_like(gt.snr))
    res = so.caltable_gate(weak, t, o, spw, ant)
    assert res["unmatched"] == 0 and res["unmatched_per_observation"] == {}
    assert np.array_equal(res["flag"], ant == 2)


def test_rows_of_another_time_stay_unmatched(two_blocks):
    vs, geom, t, o, ant = two_blocks
    cand = _cand(geom, "eb")
    t2 = np.where(o == 1, t + 7200.0, t)         # the second block's rows two hours after its data
    res = so.caltable_gate(_gate(vs, geom, cand), t2, o, np.zeros(t.size, int), ant)
    assert res["unmatched"] == int((o == 1).sum())
    assert res["unmatched_per_observation"] == {"1": int((o == 1).sum())}
    assert np.array_equal(res["matched"], o == 0) and not res["flag"][o == 1].any()
    # and an observation the data do not have
    res = so.caltable_gate(_gate(vs, geom, cand), t, o + 5, np.zeros(t.size, int), ant)
    assert res["unmatched"] == t.size


def test_rows_between_two_scans_stay_unmatched_with_one_solution_per_scan(two_blocks):
    vs, geom, _, _, _ = two_blocks
    units = so.solution_units(vs, geom, _cand(geom, "scan"), False)
    t = units.time + 150.0                       # half the gap: outside every scan
    z = np.zeros(t.size, int)
    _, ok, _ = ml.match_rows(units, geom.int_time, t, units.obs, z, z, vs.n_ant,
                             coverage=so.unit_coverage(vs, units)[:2])
    assert not ok.any()


@pytest.mark.parametrize("kind", ["int", "scan"])
def test_a_row_never_goes_to_a_neighbouring_solution(kind):
    """Every time inside a solution's data belongs to it, up to the edges between adjoining solutions."""
    vs = _scattered(n_scans=6, n_int=20, gap=IT)          # scans without a gap: the solutions adjoin
    geom = so.geometry(vs)
    cand = next(c for c in so.geometry_candidates(geom) if c["kind"] == kind and c.get("n_int") != 1)
    units = so.solution_units(vs, geom, cand, False)
    t0, t1, _ = so.unit_coverage(vs, units)
    for f in (0.0, 0.03, 0.5, 0.97, 1.0):
        t = t0 + f * (t1 - t0)
        j, ok, _ = ml.match_rows(units, geom.int_time, t, units.obs, np.zeros(t.size, int),
                                 np.zeros(t.size, int), vs.n_ant, coverage=(t0, t1))
        assert ok.all() and np.array_equal(j, np.arange(t.size)), f


def test_rows_at_the_predicted_times_keep_their_solution(two_blocks):
    vs, geom, _, _, _ = two_blocks
    for cand in so.geometry_candidates(geom):
        units = so.solution_units(vs, geom, cand, False)
        rng = np.random.default_rng(1)
        t = units.time + rng.uniform(-0.45, 0.45, units.time.size) * IT
        kw = dict(cal_obs=units.obs, cal_spw=np.zeros(t.size, int), cal_ant=np.zeros(t.size, int), n_ant=vs.n_ant)
        old = ml.match_rows(units, geom.int_time, t, **kw)
        new = ml.match_rows(units, geom.int_time, t, coverage=so.unit_coverage(vs, units)[:2], **kw)
        assert old[1].all()
        for x, y in zip(old, new):
            np.testing.assert_array_equal(x, y)


def _units(time, first, last, n_times):
    n = len(time)
    u = so.Units(of_row=np.zeros(0, int), time=np.array(time, float), obs=np.zeros(n, int),
                 group=np.full(n, -1), n_times=np.array(n_times), time_full=np.array(time, float))
    return u, (np.array(first, float), np.array(last, float))


def test_overlapping_solutions():
    # A covers 0-1000 s, B 900-2000 s: a TIME in the overlap is decided by the predicted times and their tolerance only
    u, cov = _units([500.0, 1450.0], [0.0, 900.0], [1000.0, 2000.0], [10, 10])
    args = (np.zeros(5, int), np.zeros(5, int), np.zeros(5, int), 1)
    j, ok, _ = ml.match_rows(u, {0: IT}, [100.0, 899.0, 950.0, 1001.0, 1990.0], *args, coverage=cov)
    assert j.tolist() == [0, 0, -1, 1, 1] and ok.tolist() == [True, True, False, True, True]
    # a third solution with a nearer predicted time that does not cover the row is not taken
    u, cov = _units([50.0, 50.0, 106.0], [0.0, 0.0, 103.0], [100.0, 100.0, 109.0], [17, 17, 2])
    j, ok, _ = ml.match_rows(u, {0: IT}, [99.0], [0], [0], [0], 1, coverage=cov)
    assert j.tolist() == [0] and ok.tolist() == [True]


def test_the_label_spw_tells_scans_of_the_same_times_apart():
    """Two solutions of the same times and different spws: the gate uses the one that holds the row's label spw."""
    gt = so.GateTable(time=np.array([50.0, 50.0]), obs=np.zeros(2, int), group=np.full(2, -1),
                      snr=np.array([[9.0], [1.0]]), n_times=np.array([5, 5]), int_time={0: IT},
                      coverage=(np.array([0.0, 0.0]), np.array([100.0, 100.0])),
                      spws=np.array([[True, False], [False, True]]))
    res = so.caltable_gate(gt, [90.0, 90.0], [0, 0], [0, 1], [0, 0])
    assert res["unmatched"] == 0 and res["flag"].tolist() == [False, True]


def test_a_label_spw_flagged_in_one_solution_still_reaches_it():
    """gaincal labels a combined solution with its lowest spw even where that spw is fully flagged."""
    kw = dict(unit_time=[10.0, 70.0], unit_obs=[0, 0], unit_group=[-1, -1], n_times=[3, 3], int_time={0: IT},
              coverage=([4.0, 64.0], [16.0, 76.0]), spws_of_unit=np.array([[True, True], [False, True]]))
    j, ok, _ = so.match_solution_units(cal_time=[10.0, 70.0], cal_obs=[0, 0], cal_spw=[0, 0], **kw)
    assert j.tolist() == [0, 1] and ok.all()
    # not a solution that rows with a label of their own have reached (spw 1 observed in a scan of its own)
    j, ok, _ = so.match_solution_units(cal_time=[10.0, 70.0, 70.0], cal_obs=[0] * 3, cal_spw=[0, 0, 1], **kw)
    assert ok.tolist() == [True, False, True] and j[2] == 1
    # a solution that covers the row comes before one of its label that is merely near
    j, ok, _ = so.match_solution_units([25.0, 34.0], [0, 0], [-1, -1], [4, 1], {0: IT}, [25.0, 34.0], [0, 0], [0, 0],
                                       coverage=([10.0, 34.0], [28.0, 34.0]), spws_of_unit=[[True, True], [False, True]])
    assert j.tolist() == [0, 1] and ok.all()


def test_a_time_on_the_edge_of_two_solutions_is_decided_as_by_the_nearest_time():
    kw = dict(unit_time=[0.0, IT, 2 * IT], unit_obs=[0] * 3, unit_group=[-1] * 3, n_times=None, int_time={0: IT},
              cal_time=[0.5 * IT, 1.5 * IT], cal_obs=[0, 0], cal_spw=[0, 0])
    old = so.match_solution_units(**kw)
    new = so.match_solution_units(coverage=([0.0, IT, 2 * IT],) * 2, **kw)
    assert old[1].all() and new[1].all() and np.array_equal(old[0], new[0])


def test_a_table_without_coverage_is_matched_by_the_nearest_time():
    gt = so.GateTable(time=np.array([50.0]), obs=np.zeros(1, int), group=np.full(1, -1), snr=np.array([[1.0]]),
                      n_times=np.array([5]), int_time={0: IT})
    res = so.caltable_gate(gt, [64.0, 66.0], [0, 0], [0, 0], [0, 0])
    assert res["flag"].tolist() == [True, False] and res["unmatched"] == 1
