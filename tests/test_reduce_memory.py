"""Memory-lean reductions give bit-identical results.

``reduce_visibilities`` releases its temporaries early and forms products in
place; ``read_vis_summary`` assembles its columns one at a time; later stage
states share state 0's identical row arrays. None of this may change a single
bit of the sums, the records or the solutions.
"""
from __future__ import annotations

import sys

import numpy as np
import pytest

from ajisai.solint import PARALLEL_HANDS, reduce_visibilities


def _reduce_reference(data, model, flag, weight, flag_row=None, corr_types=None, halves=False):
    """``reduce_visibilities`` as plain expressions (the form before the memory work)."""
    data = np.asarray(data)
    model = np.asarray(model)
    flag = np.asarray(flag, dtype=bool)
    w = np.asarray(weight, dtype=float)
    if w.ndim == 2:
        w = np.broadcast_to(w[:, None, :], data.shape)
    if corr_types is not None:
        sel = [i for i, c in enumerate(corr_types) if int(c) in PARALLEL_HANDS]
        if not sel:
            sel = list(range(data.shape[0]))
        data, model, flag, w = data[sel], model[sel], flag[sel], w[sel]
    ok = ~flag & np.isfinite(data) & np.isfinite(w) & (w > 0)
    if flag_row is not None:
        ok &= ~np.asarray(flag_row, dtype=bool)[None, None, :]
    okm = ok & np.isfinite(model)
    v = np.where(okm, data, 0.0)
    m = np.where(okm, model, 0.0)
    ww = np.where(okm, w, 0.0)
    prod = ww * v * np.conj(m)
    pw = ww * np.abs(m) ** 2
    if data.shape[0] >= 2:
        both = ok[0] & ok[-1]
        wt = np.where(both, w[0] + w[-1], 0.0).sum(axis=0)
    else:
        wt = np.where(ok, w, 0.0).sum(axis=(0, 1))
    out = {
        "y": prod.sum(axis=(0, 1)),
        "P": pw.sum(axis=(0, 1)),
        "S": np.where(ok, data, 0.0).sum(axis=(0, 1)),
        "n_valid": ok.sum(axis=(0, 1)),
        "W": wt,
    }
    nchan = data.shape[1]
    if halves and nchan >= 2:
        h = nchan // 2
        out["y_half"] = np.stack([prod[:, :h].sum(axis=(0, 1)), prod[:, h:].sum(axis=(0, 1))])
        out["P_half"] = np.stack([pw[:, :h].sum(axis=(0, 1)), pw[:, h:].sum(axis=(0, 1))])
    return out


def _chunk(rng, npol, nchan, nrow, order, spectrum):
    shape = (npol, nchan, nrow)
    d = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    m = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    d.flat[rng.integers(0, d.size, 50)] = np.nan
    m.flat[rng.integers(0, m.size, 50)] = np.inf
    f = rng.random(shape) < 0.1
    w = (rng.random(shape) if spectrum else rng.random((npol, nrow))).astype(np.float32)
    w.flat[rng.integers(0, w.size, 20)] = 0.0
    fr = rng.random(nrow) < 0.01
    lay = np.asfortranarray if order == "F" else np.ascontiguousarray
    return lay(d), lay(m), lay(f), lay(w), fr


CORR = {1: [9], 2: [9, 12], 4: [9, 10, 11, 12]}


@pytest.mark.parametrize("npol", [1, 2, 4])
@pytest.mark.parametrize("nchan", [1, 4, 54])
@pytest.mark.parametrize("nrow", [1, 2, 1000])
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("spectrum", [True, False])
def test_reduce_visibilities_bit_identical(npol, nchan, nrow, order, spectrum):
    """72 cases: polarizations, channels, rows, memory layout, WEIGHT or WEIGHT_SPECTRUM, NaN, inf, zero weights."""
    rng = np.random.default_rng(1000 * npol + 10 * nchan + nrow + (order == "F") + 2 * spectrum)
    d, m, f, w, fr = _chunk(rng, npol, nchan, nrow, order, spectrum)
    halves = nchan >= 2
    ref = _reduce_reference(d.copy(order="K"), m.copy(order="K"), f.copy(order="K"), w.copy(order="K"), fr,
                            CORR[npol], halves=halves)
    new = reduce_visibilities(d.copy(order="K"), m.copy(order="K"), f.copy(order="K"), w.copy(order="K"), fr,
                              CORR[npol], halves=halves)
    assert new.keys() == ref.keys()
    for k in ref:
        assert new[k].dtype == ref[k].dtype, k
        assert new[k].shape == ref[k].shape, k
        assert np.array_equal(new[k], ref[k], equal_nan=True), k


def test_reduce_visibilities_all_correlations_without_types():
    rng = np.random.default_rng(3)
    d, m, f, w, fr = _chunk(rng, 2, 8, 50, "F", True)
    ref = _reduce_reference(d, m, f, w, fr, None, halves=True)
    new = reduce_visibilities(d, m, f, w, fr, None, halves=True)
    assert all(np.array_equal(new[k], ref[k], equal_nan=True) and new[k].dtype == ref[k].dtype for k in ref)


@pytest.mark.skipif(sys.version_info < (3, 9), reason="tracemalloc.reset_peak needs Python 3.9")
def test_reduce_visibilities_peak_bytes_per_sample():
    """Peak NumPy memory above inputs held by the caller: at most 70 bytes per sample (105 with plain expressions)."""
    import tracemalloc

    rng = np.random.default_rng(5)
    npol, nchan, nrow = 2, 54, 40000
    d, m, f, w, fr = _chunk(rng, npol, nchan, nrow, "F", True)
    held = [x.copy(order="K") for x in (d, m, f, w)]
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        reduce_visibilities(*held, fr, CORR[npol], halves=True)
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    assert peak / (npol * nchan * nrow) <= 70.0


# ----------------------------------------------------------------------------
# Later stage states share state 0's identical row arrays
# ----------------------------------------------------------------------------

def _fresh(vs):
    """A state as read_vis_summary returns it: its own copy of every array."""
    import copy

    new = copy.copy(vs)
    for k, v in vars(vs).items():
        if isinstance(v, np.ndarray):
            setattr(new, k, v.copy())
    return new


def _stage_loop(share):
    """The data-mode stage loop on simulated data, every later state read afresh, with or without sharing."""
    import json

    from ajisai import solint as so
    from tests import solint_sim as sim

    s0, _ = sim.simulate(n_ant=30, n_scans=4, n_int=20, it=6.0, n_spw=4, r=3.0, tau0=200.0, halves=True,
                         interval=True, seed=3)
    s0.w = np.full(s0.n_rows, 2.0)
    geom = so.geometry(s0)
    state, chain, out, own_bytes = s0, [], [], []
    for stage in range(1, so.MAX_PHASE_STAGES + 2):
        rec = so.evaluate_stage(stage, state, chain, geom, combine_spw="all" if stage > 1 else "spw", refant=0)
        out.append(json.dumps(so.strip_internal(rec), sort_keys=True, default=repr))
        out.append(rec["_"]["s_rows"].tobytes())
        if rec["decision"] != "apply":
            break
        cand = rec["_"]["chosen"]
        chain.append(so.StageSolve(stage, cand, state, rec["_"]["s_rows"], rec["_"]["chosen_corr"]))
        nxt = _fresh(sim.production(state, geom, cand, s0, "all" if stage > 1 else "spw", 0))
        nxt.track_phase(s0)
        if share:
            nxt.share_rows(s0)
            if state is not s0:
                state.S = None     # the simulator's stand-in for gaincal read it above; the pipeline drops it at once
        state = nxt
    # bytes per row that every kept later state holds of its own
    s0_arrays = {id(v) for v in vars(s0).values() if isinstance(v, np.ndarray)}
    for c in chain[1:]:
        own_bytes.append(sum(v.nbytes for v in vars(c.state).values()
                             if isinstance(v, np.ndarray) and id(v) not in s0_arrays) / c.state.n_rows)
    return out, chain, own_bytes


def test_shared_row_arrays_keep_records_and_noise_scales_identical():
    plain, chain_a, bytes_plain = _stage_loop(share=False)
    shared, chain_b, bytes_shared = _stage_loop(share=True)
    assert len(chain_a) >= 2 and len(chain_a) == len(chain_b)
    assert plain == shared
    assert max(bytes_plain) >= 160
    assert max(bytes_shared) <= 90      # bytes per row a later state keeps of its own


def test_share_rows_only_bit_identical_arrays():
    from ajisai.solint import VisSummary

    n = 6
    base = dict(time=np.arange(n, dtype=float), obs=np.zeros(n), scan=np.ones(n), spw=np.zeros(n),
                a1=np.zeros(n), a2=np.ones(n), y=np.ones(n), P=np.ones(n), antenna_names=["A", "B"],
                uvdist_m=np.full(n, 10.0), w=np.full(n, 2.0), interval=np.full(n, 6.0))
    s0 = VisSummary(**base)
    w = np.full(n, 2.0)
    w[3] = 2.5
    uv = np.full(n, 10.0)
    st = VisSummary(**{**{k: (np.array(v) if isinstance(v, np.ndarray) else v) for k, v in base.items()},
                       "w": w, "uvdist_m": uv})
    zero0 = VisSummary(**{**base, "interval": np.zeros(n)})
    zero1 = VisSummary(**{**base, "interval": -np.zeros(n)})
    names = st.share_rows(s0)
    assert st.w is not s0.w and "w" not in names           # different weights stay the state's own
    assert st.time is s0.time and st.uvdist_m is s0.uvdist_m
    assert set(names) == {"time", "obs", "scan", "spw", "a1", "a2", "interval", "uvdist_m"}
    assert "interval" not in zero1.share_rows(zero0)        # +0.0 and -0.0 compare equal but differ in bits
