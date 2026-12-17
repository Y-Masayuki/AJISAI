"""Held-out sigma diagnostics (J0, JT and JMIN)."""
from __future__ import annotations

import json
import math
import warnings
from types import SimpleNamespace

import numpy as np

from ajisai import solint as so
from tests.solint_sim import run_loop, simulate


def _g2(n_ant=10, seed=3):
    vs, _ = simulate(n_ant=n_ant, n_scans=4, n_int=20, r=2.0, tau0=200.0, seed=seed)
    geom = so.geometry(vs)
    cands = sorted([c for c in so.geometry_candidates(geom) if c["kind"] in ("int", "scan")],
                   key=lambda c: c["T_s"])
    s_rows = np.ones(vs.n_rows)
    splits = so.make_splits(vs, geom, "time")
    bases = so.reference_bases([], geom, splits, False, 0, 4)
    return vs, geom, cands, s_rows, splits, bases


def test_sigma_stays_antenna_jackknife():
    """(a) "sigma" is the antenna delete-one jackknife (J0) as before, recomputed here from the sums."""
    vs, geom, cands, s_rows, splits, bases = _g2()
    g2 = so.holdout_coherence(vs, geom, cands[1], bases, splits, s_rows, False, 0, 4, keep_sums=True)
    csums, present = g2["_sums"], g2["_present"]
    rsums = [so._held_sums(vs, sp, b) for sp, b in zip(splits, bases)]
    dv = np.array([-math.log(so._coherence(csums, a)) + math.log(so._coherence(rsums, a)) for a in present])
    n = dv.size
    j0 = math.sqrt((n - 1) / n * np.sum((dv - dv.mean()) ** 2))
    assert g2["sigma"] == j0
    assert g2["sigma_variants"]["J0"] == g2["sigma"]


def test_jt_jmin_finite_positive():
    """(b) JT and JMIN are finite and positive on the simulator; JMIN = min(J0, JT); K = 10."""
    for n_ant, seed in ((10, 3), (16, 5)):
        vs, geom, cands, s_rows, splits, bases = _g2(n_ant, seed)
        sv = so.holdout_coherence(vs, geom, cands[1], bases, splits, s_rows, False, 0, 4)["sigma_variants"]
        assert sv["k_time"] == so.K_TIME == 10
        assert sv["JT"] is not None and np.isfinite(sv["JT"]) and sv["JT"] > 0
        assert sv["JMIN"] is not None and np.isfinite(sv["JMIN"]) and sv["JMIN"] > 0
        assert sv["JMIN"] == min(sv["J0"], sv["JT"])
        json.dumps(sv, allow_nan=False)


def _reference_time_blocks(vs, splits, k_want=None):
    """Reference partition of held-out times into up to ten blocks."""
    held_any = np.zeros(vs.time.size, dtype=bool)
    for sp in splits:
        held_any |= np.asarray(sp.held, dtype=bool)
    t = np.asarray(vs.time, dtype=float)
    ut = np.unique(t[held_any]) if held_any.any() else np.unique(t)
    k = min(k_want or 10, ut.size)
    edges = ut[np.linspace(0, ut.size, k + 1).astype(int)[1:-1]] if k > 1 else np.array([])
    return np.searchsorted(edges, t, side="right"), k


def test_time_blocks_match_held_out_time_ranks():
    """Compare held-out time blocks with the reference calculation and a four-block example."""
    t = np.repeat(np.arange(12.0), 2)                     # two rows per time; time 10, 11 never held out
    vs = SimpleNamespace(time=t)
    held_a = (t < 10) & (np.arange(t.size) % 2 == 0)
    held_b = (t < 10) & (np.arange(t.size) % 2 == 1) & (t > 0)
    splits = [SimpleNamespace(held=held_a), SimpleNamespace(held=held_b)]
    blk, k = so._time_blocks(vs, splits, 4)
    # held-out times 0..9: edges at ranks 2, 5, 7 -> times 2, 5, 7
    assert k == 4
    np.testing.assert_array_equal(blk, np.repeat([0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 3, 3], 2))
    for kw in (None, 4, 20, 1):
        b1, k1 = so._time_blocks(vs, splits, kw)
        b2, k2 = _reference_time_blocks(vs, splits, kw)
        assert k1 == k2
        np.testing.assert_array_equal(b1, b2)
    sim = _g2()
    b1, k1 = so._time_blocks(sim[0], sim[4])
    b2, k2 = _reference_time_blocks(sim[0], sim[4])
    assert k1 == k2 == 10
    np.testing.assert_array_equal(b1, b2)


def _reference_sums(vs, split, phase):
    y0, P = so._data(vs, split.half_held)
    yc = np.where(split.held, y0 * np.exp(-1j * phase), 0.0)
    w = np.where(split.held, P, 0.0)
    n_ant = vs.n_ant
    N = yc.sum()
    D = w.sum()
    Na = (np.bincount(vs.a1, yc.real, n_ant) + np.bincount(vs.a2, yc.real, n_ant)
          + 1j * (np.bincount(vs.a1, yc.imag, n_ant) + np.bincount(vs.a2, yc.imag, n_ant)))
    Da = np.bincount(vs.a1, w, n_ant) + np.bincount(vs.a2, w, n_ant)
    return {"N": N, "D": D, "Na": Na, "Da": Da}


def _reference_coherence(vs, geom, cand, bases, splits, s_rows, combine_spw, refant=None,
                         minblperant=4, gate=True, keep_sums=False):
    """Reference, candidate and delete-one estimates in their original order."""
    present = np.flatnonzero((np.bincount(vs.a1, minlength=vs.n_ant)
                              + np.bincount(vs.a2, minlength=vs.n_ant)) > 0)
    rsums, csums, cphase = [], [], []
    for sp, base in zip(splits, bases):
        rsums.append(_reference_sums(vs, sp, base))
        if cand is not None:
            dphi, _ = so._train_solution(vs, geom, cand, combine_spw, sp, base, s_rows, refant,
                                         minblperant, gate=gate)
            cphase.append(base + dphi)
            csums.append(_reference_sums(vs, sp, base + dphi))
    v_ref = -math.log(so._coherence(rsums))
    out = {"V_ref": v_ref, "C_ref": math.exp(-v_ref)}
    if cand is None:
        return out
    v_c = -math.log(so._coherence(csums))
    dv = np.array([-math.log(so._coherence(csums, a)) + math.log(so._coherence(rsums, a))
                   for a in present])
    n = dv.size
    sigma = float(math.sqrt((n - 1) / n * np.sum((dv - dv.mean()) ** 2))) if n > 1 else float("nan")
    blk, k_time = so._time_blocks(vs, splits)
    s_jt = float("nan")
    if k_time > 1:
        rb = [so._block_sums(vs, sp, base, blk, k_time) for sp, base in zip(splits, bases)]
        cb = [so._block_sums(vs, sp, ph, blk, k_time) for sp, ph in zip(splits, cphase)]
        dvt = np.array([-math.log(so._coh_drop_block(csums, cb, b)) + math.log(so._coh_drop_block(rsums, rb, b))
                        for b in range(k_time)])
        s_jt = so._jk(dvt[np.isfinite(dvt)])
    s_jmin = float(np.nanmin([sigma, s_jt])) if np.isfinite([sigma, s_jt]).any() else float("nan")
    out.update({"V_held": v_c, "C_held": math.exp(-v_c), "dV_raw": v_c - v_ref, "sigma": sigma,
                "n_jackknife": int(n),
                "sigma_variants": {"J0": so._finite_or_none(sigma), "JT": so._finite_or_none(s_jt),
                                   "JMIN": so._finite_or_none(s_jmin), "k_time": int(k_time)}})
    if keep_sums:
        out["_sums"] = csums
        out["_present"] = present
    return out


def _signature(value):
    if isinstance(value, dict):
        return type(value), {k: _signature(v) for k, v in value.items() if k != "phase_sums"}
    if isinstance(value, (list, tuple)):
        return type(value), [_signature(x) for x in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return type(value), value.dtype, value.shape, value.tobytes()
    return type(value), np.float64(value).tobytes() if isinstance(value, float) else value


def test_shadow_decision_recorded_decisions_unchanged(monkeypatch):
    def evaluate():
        state, _ = simulate(n_ant=10, n_scans=4, n_int=20, r=2.0, tau0=200.0, seed=7)
        with warnings.catch_warnings(record=True) as log:
            warnings.simplefilter("always")
            records, _, final = run_loop(state)
        return records, _signature(final.phi0), [(w.category, str(w.message)) for w in log]

    records, phases, messages = evaluate()
    monkeypatch.setattr(so, "holdout_coherence", _reference_coherence)
    before, old_phases, old_messages = evaluate()
    assert messages == old_messages and phases == old_phases
    assert len(records) == len(before) > 0 and any(r.get("chosen") for r in records)
    for r, b in zip(records, before):
        if r.get("chosen"):
            chosen = r["_"]["chosen"]
            assert r["phase_sums"] == chosen["g2"]["phase_sums"]
            assert "phase_sums" not in b
        for key in ("decision", "chosen", "reason", "chosen_combine_spw"):
            assert r.get(key) == b.get(key)
        assert (r["threshold"] == b["threshold"]) or (np.isnan(r["threshold"]) and np.isnan(b["threshold"]))
        assert _signature(so.strip_internal(r)) == _signature(so.strip_internal(b))
        sv, sh = r["sigma_variants"], r["shadow_decision_jmin"]
        assert set(sv) == {"J0", "JT", "JMIN", "k_time"}
        assert sh["decision"] in ("apply", "skip", "stop")
        assert sh["differs"] == (sh["decision"] != r["decision"])
        dj = so.acceptance(r["stage"], r["_"]["chosen"]["g2"]["improvement_corr"], sv["JMIN"])
        assert sh["decision"] == ("apply" if dj["accept"] else ("skip" if r["stage"] == 1 else "stop"))
        json.dumps({k: r[k] for k in ("sigma_variants", "shadow_decision_jmin")})
        json.dumps(so.strip_internal(r), default=str)


def test_phase_sums_use_the_held_band_and_reference_phase(monkeypatch):
    a1 = np.array([0, 0, 1])
    a2 = np.array([1, 2, 2])
    d = np.array([1., 3., 4.])
    base = np.array([0.1, -0.2, -0.3])
    zeros = np.zeros(3, int)
    all_rows = np.ones(3, bool)
    split = so.Split("upper held", all_rows, all_rows, 0, 1)
    for fraction in (0., 0.5, 1., None, -0.5, 1.5):
        h = np.array([0.25, 0.125, -0.125]) if fraction is not None else np.zeros(3)
        y = h * fraction if fraction is not None else np.full(3, 0.2)
        data = d * (1 + 1j * y) * np.exp(1j * base)
        vs = so.VisSummary(zeros, zeros, zeros, zeros, a1, a2, data + 2j, d + 1, ["a", "b", "c"],
                           y_half=np.array([np.full(3, 2j), data]), P_half=np.array([np.ones(3), d]))
        monkeypatch.setattr(so, "_train_solution", lambda *args, **kw: (h, all_rows))
        result = so.holdout_coherence(vs, None, {}, [base], [split], np.ones(3), False)
        s = result["phase_sums"]
        json.dumps(s, allow_nan=False)
        b = s["weighted_cross_sum"]
        power = s["weighted_prediction_square_sum"]
        for t in (0, 0.25, 0.5, 0.75, 1):
            direct = np.sum(d * (y - t * h) ** 2)
            np.testing.assert_allclose(np.sum(d * y ** 2) - 2 * t * b + t * t * power, direct, atol=1e-14)
        if fraction is None:
            assert power == 0 and s["best_fraction"] is None
        else:
            np.testing.assert_allclose(b / power, fraction, atol=1e-14)
            np.testing.assert_allclose(s["best_fraction"], np.clip(fraction, 0, 1), atol=1e-14)
        # The held-out coherence still uses the entire extra phase.
        v = -math.log(so._coherence([so._held_sums(vs, split, base + h)]))
        assert result["V_held"].hex() == v.hex()


def test_prediction_is_masked_without_changing_inputs():
    held = np.array([True, False])
    sp = so.Split("held", ~held, held, None, None)
    y, w = np.array([1j, 0j]), np.array([1., 0.])
    vs = SimpleNamespace(y0=lambda: y, P=w, a1=np.array([0, 0]), a2=np.array([1, 1]), n_ant=2)
    prediction = np.array([.5, np.nan])
    arrays = [held, prediction, y, w]
    before = _signature(arrays)
    with np.errstate(all="raise"):
        sums = so._held_sums(vs, sp, np.zeros(2), prediction=prediction)
    assert sums.pop("cross") == .5 and sums.pop("power") == .25
    assert _signature(sums) == _signature(_reference_sums(vs, sp, np.zeros(2)))
    assert _signature(arrays) == before


def test_unavailable_phase_products_preserve_the_coherence(monkeypatch):
    vs, geom, cands, s_rows, splits, bases = _g2()
    args = (vs, geom, cands[1], bases, splits, s_rows, False)
    reference = _reference_coherence(*args)
    original = np.einsum

    def fail_diagnostic(*args, **kwargs):
        if set(np.geterr().values()) == {"ignore"}:
            raise FloatingPointError
        return original(*args, **kwargs)

    monkeypatch.setattr(np, "einsum", fail_diagnostic)
    result = so.holdout_coherence(*args)
    assert result.pop("phase_sums") == {"weighted_cross_sum": None, "weighted_prediction_square_sum": None,
                                        "best_fraction": None}
    assert _signature(result) == _signature(reference)
