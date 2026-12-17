"""Stable order of visibility rows for the two measurements of one stage."""
from itertools import permutations
import pickle
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from ajisai import solint as so
from tests import solint_sim as sim


def _lexsort(vs, geom=None):
    return np.lexsort((vs.time, vs.a2, vs.a1, vs.spw, vs.obs))


def _five_rows(indices, time=(0., 1., 1., 2., 0.)):
    idx = list(indices)
    # Tied keys carry different data. The scan number must not break the tie.
    grid = np.array([0, 1, 1, 2, 0])[idx]
    vs = so.VisSummary(time=np.array(time)[idx], obs=np.zeros(5), spw=np.zeros(5),
                       a1=np.zeros(5), a2=np.array([1, 1, 1, 1, 2])[idx],
                       scan=np.array([1, 1, 0, 0, 0])[idx], antenna_names=list("ABC"),
                       y=np.array([8+1j, 9-1j, 7+2j, 8+1j, 6+2j])[idx], P=np.full(5, 8.))
    geom = SimpleNamespace(int_time={0: 1.}, slots_from_interval={}, k_in_scan=grid,
                           tgrid=grid, it_ref=1., obs_span={0: 3.})
    return vs, geom


def _pairs_and_deltas(vs, order):
    t = vs.time[order]
    dt = np.diff(t)
    same = np.ones(dt.size, bool)
    for col in (vs.obs, vs.spw, vs.a1, vs.a2, vs.scan):
        same &= col[order][1:] == col[order][:-1]
    weight = vs.P[order]
    i = np.flatnonzero(same & (dt > 0) & (dt < 1.5) & (weight[1:] > 0) & (weight[:-1] > 0))
    return np.column_stack((order[i], order[i + 1])), dt


def _trace_noise(vs, geom):
    """Observe the actual order, y operands and time differences in noise_scale."""
    orders, endpoints, deltas = [], [], []

    class Samples(np.ndarray):
        def __getitem__(self, index):
            if hasattr(self, "rows"):
                endpoints.append(self.rows[index])
                return np.asarray(self)[index]
            ordered = super().__getitem__(index)
            ordered.rows = np.arange(vs.n_rows)[index]
            orders.append(ordered.rows)
            return ordered

    diff = np.diff

    def trace_diff(values, *args, **kwargs):
        result = diff(values, *args, **kwargs)
        if values.dtype.kind == "f":
            deltas.append(result)
        return result

    with patch.object(vs, "y", vs.y.view(Samples)), patch.object(np, "diff", trace_diff):
        so.noise_scale(vs, geom)
    assert len(orders) == 1 and len(endpoints) >= 2 and deltas
    return orders[0], np.column_stack(endpoints[:2]), deltas


def _measure(vs, geom):
    noise = so.noise_scale(vs, geom)
    return noise, so.lag_structure_function(vs, noise, geom)


def _check_order(vs, geom):
    expected = _lexsort(vs)
    with np.errstate(invalid="ignore"):
        actual, pairs, deltas = _trace_noise(vs, geom)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
        ref_pairs, ref_dt = _pairs_and_deltas(vs, expected)
        np.testing.assert_array_equal(pairs, ref_pairs)
        assert all(dt.dtype == ref_dt.dtype and dt.tobytes() == ref_dt.tobytes() for dt in deltas)
        with patch.object(so, "_measurement_order", _lexsort):
            ref = _measure(vs, geom)
        # Includes floating-point bit patterns, NaNs, pair counts and lag bins.
        assert pickle.dumps(_measure(vs, geom)) == pickle.dumps(ref)


def test_all_permutations_with_equal_keys():
    for indices in permutations(range(5)):
        _check_order(*_five_rows(indices))


def test_nonfinite_times_always_use_stable_sort():
    for time in ((0., 1., 2., np.nan, 0.), (-np.inf, 1., 1., np.inf, 0.),
                 (np.nan, np.inf, -np.inf, np.nan, 0.)):
        vs, geom = _five_rows(range(5), time)
        with patch.object(np, "lexsort", wraps=np.lexsort) as sort:
            _measure(vs, geom)
            assert sort.call_count == 2
        _check_order(vs, geom)


def test_stage_checks_its_own_order_and_shares_only_within_stage():
    vs, _ = sim.simulate(n_ant=6, n_scans=2, n_int=5, n_spw=2, r=3., interval=True)
    vs = sim.reorder(vs, _lexsort(vs))
    geom = so.geometry(vs)
    with patch.object(np, "lexsort", wraps=np.lexsort) as sort:
        with patch.object(so, "_measurement_order", _lexsort, create=True):
            reference = _measure(vs, geom)
        assert sort.call_count == 2
        sort.reset_mock()
        assert pickle.dumps(_measure(vs, geom)) == pickle.dumps(reference)
        assert sort.call_count == 0
    # Re-evaluate the same object after changing its keys in place.
    for expected_sorts in (0, 1, 0):
        geom = so.geometry(vs)
        with patch.object(so, "_sort_order", wraps=so._sort_order) as sort:
            record = so.evaluate_stage(1, vs, [], geom)
            assert sort.call_count == expected_sorts
        with patch.object(so, "_measurement_order", _lexsort):
            reference = so.evaluate_stage(1, vs, [], so.geometry(vs))
        assert pickle.dumps(record) == pickle.dumps(reference)
        vs.time[:2] = vs.time[1::-1]


@pytest.mark.parametrize("r, expected_modes", [(3., ["spw"]), (.8, ["spw", "all"]), (.1, ["spw", "all"])])
def test_stage_measures_and_gates_once_per_mode(r, expected_modes):
    vs, _ = sim.simulate(n_ant=6, n_scans=2, n_int=5, n_spw=2, r=r, interval=True)
    geom = so.geometry(vs)
    with patch.object(so, "_measurement_order", wraps=so._measurement_order) as order, \
            patch.object(so, "_s_rows", wraps=so._s_rows) as scales, \
            patch.object(so, "_candidate_g1", wraps=so._candidate_g1) as gate, \
            patch.object(so, "unit_snr", wraps=so.unit_snr) as snr, \
            patch.object(so, "_unit_times", wraps=so._unit_times) as times:
        record = so.evaluate_stage(1, vs, [], geom)
    assert order.call_count == scales.call_count == 1
    assert [call.args[3] for call in gate.call_args_list] == expected_modes
    full = [call for call in snr.call_args_list if call.kwargs.get("rows") is None]
    assert len(full) == len(expected_modes)
    assert len({(id(c.args[1]), id(c.args[2])) for c in times.call_args_list}) == times.call_count
    assert record["measured"]["s"] == {str(k): v for k, v in so.noise_scale(vs, geom).items()}
    # A new evaluation must use the new weights, even on the same geometry.
    vs.w = np.linspace(1., 2., vs.n_rows)
    vs.P *= 1.5
    assert pickle.dumps(so.evaluate_stage(1, vs, [], geom)) == pickle.dumps(
        so.evaluate_stage(1, vs, [], so.geometry(vs)))


def test_shared_grids_match_separate_measurements_with_nonconsecutive_observations():
    vs, _ = sim.concat([sim.simulate(n_ant=6, n_int=n, n_scans=2, n_spw=2, interval=True,
                                    obs_offset=1000. * i) for i, n in enumerate((5, 8))])
    vs.obs[:] = 3 * vs.obs + 1
    for indices in (slice(None), np.random.default_rng(2).permutation(vs.n_rows)):
        state = sim.reorder(vs, indices)
        geom = so.geometry(state)
        noise, lag = _measure(state, geom)
        rates = so.snr_rates(state, noise, geom, "all")
        rates.pop("unit_per_antenna")
        with patch.object(so, "_grid_sizes", wraps=so._grid_sizes) as grids:
            measured = so.evaluate_stage(1, state, [], geom, combine_spw="all")["measured"]
        assert grids.call_count == 1
        assert pickle.dumps(measured["r"]) == pickle.dumps(rates)
        assert pickle.dumps(measured["D_eff"]) == pickle.dumps(lag)


def test_key_priority_and_block_boundaries(monkeypatch):
    vs, geom = _five_rows(range(5))
    monkeypatch.setattr(so, "_ORDER_BLOCK_ROWS", 2)
    for col in (vs.obs, vs.spw, vs.a1, vs.a2, vs.time):
        original = col.copy()
        col[:] = [0, 1, 0, 1, 2]
        with patch.object(so, "_noise_scale") as noise:
            so.noise_scale(vs, geom)
        idx = np.arange(5)[noise.call_args.args[2]]
        np.testing.assert_array_equal(idx, _lexsort(vs))
        col[:] = original


@pytest.mark.parametrize("n, time, sorts", [(0, 0., 0), (1, 0., 0), (1, np.nan, 2)])
def test_empty_and_single_row(n, time, sorts):
    vs, geom = _five_rows(range(5))
    vs = sim.reorder(vs, slice(n))
    vs.time[:] = time
    geom.k_in_scan = geom.tgrid = geom.tgrid[:n]
    with patch.object(so, "_sort_order", wraps=so._sort_order) as sort:
        noise, lag = _measure(vs, geom)
        assert sort.call_count == sorts
    assert not lag["n_pairs"]
    assert (noise[0]["n_pairs"] == 0 if n else noise == {})
    _check_order(vs, geom)


@pytest.mark.parametrize("indices", [range(5), range(4, -1, -1)], ids=["sorted", "unsorted"])
@pytest.mark.parametrize("strided, readonly", [(False, False), (True, False), (False, True), (True, True)])
def test_measurements_preserve_inputs(indices, strided, readonly):
    vs, geom = _five_rows(indices)
    vs.P[2] = 0.
    snapshots = []
    for obj in (vs, geom):
        for name, arr in vars(obj).items():
            if not isinstance(arr, np.ndarray):
                continue
            if strided:
                arr = np.repeat(arr, 2)[::2]
                assert not arr.flags.c_contiguous
                setattr(obj, name, arr)
            arr.flags.writeable = not readonly
            snapshots.append((obj, name, arr, arr.tobytes()))
    _check_order(vs, geom)
    for obj, name, arr, original in snapshots:
        assert getattr(obj, name) is arr
        assert arr.tobytes() == original
        assert arr.flags.writeable == (not readonly)


def _three_rows():
    vs, _ = _five_rows(range(5))
    vs = sim.reorder(vs, slice(3))
    vs.time[:] = [0., 1., 3.]
    vs.scan[:] = 0
    vs.interval = np.ones(3)
    geom = so.geometry(vs)
    assert geom.slots_from_interval[0]
    return vs, geom


def test_short_geometry_raises_at_integer_index():
    vs, geom = _three_rows()
    geom.k_in_scan = np.array([0, 1])
    with patch.object(so, "_measurement_order", _lexsort), pytest.raises(IndexError) as expected:
        so.noise_scale(vs, geom)
    with patch.object(so, "_sort_order", wraps=so._sort_order) as sort:
        with pytest.raises(IndexError) as actual:
            so.noise_scale(vs, geom)
        sort.assert_called_once_with(vs)
    assert str(actual.value) == str(expected.value)


def test_long_geometry_uses_integer_indices():
    vs, geom = _three_rows()
    geom.k_in_scan = np.array([0, 1, 3, 4])
    with patch.object(so, "_measurement_order", _lexsort):
        expected = _measure(vs, geom)
    assert expected[0][0]["n_pairs"] == 1
    with patch.object(so, "_sort_order", wraps=so._sort_order) as sort:
        assert pickle.dumps(_measure(vs, geom)) == pickle.dumps(expected)
        assert sort.call_count == 2


@pytest.mark.parametrize("slots", [np.arange(3)[:, None], [0, 1, 2]], ids=["matrix", "list"])
def test_stage_checks_slot_shape_before_sharing_order(slots):
    vs, geom = _three_rows()
    geom.k_in_scan = slots
    with patch.object(so, "_noise_scale", side_effect=RuntimeError("stop at measurement")) as noise:
        with pytest.raises(RuntimeError, match="stop at measurement"):
            so.evaluate_stage(1, vs, [], geom)
    order = noise.call_args.args[2]
    assert isinstance(order, np.ndarray)
    np.testing.assert_array_equal(order, _lexsort(vs))
