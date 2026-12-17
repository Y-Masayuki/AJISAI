"""Hardening tests for ajisai.solint (pure numpy, no CASA).

Each test checks a numerical result or a documented property of a public function,
mainly for functions no other test calls (gaincal_solint_string,
gaincal_solint_string_mixed, interpolation_weights, solve_phases,
a2prime_record) and for edge cases (empty inputs, NaN, boundaries of the
gates, single solution, single antenna set).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from ajisai import solint as so


# ---------------------------------------------------------------------------
# gaincal_solint_string
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 0, -3])
def test_gaincal_solint_string_single_integration_is_int(n):
    assert so.gaincal_solint_string(n, 6.048, 20) == "int"


def test_gaincal_solint_string_value_is_n_it_minus_it_over_4m():
    # n = 2, IT = 6 s, longest scan 10 integrations -> M = 5 chunks, delta = 6/20 = 0.3 s
    assert so.gaincal_solint_string(2, 6.0, 10) == "11.7000s"
    # the longest scan shorter than n: M = 1, delta = IT/4
    assert so.gaincal_solint_string(4, 2.0, 3) == "7.5000s"
    # seconds with 4 decimals and an "s" suffix
    s = so.gaincal_solint_string(3, 6.048, 20)
    m = math.ceil(20 / 3)
    assert s == f"{3 * 6.048 - 6.048 / (4.0 * m):.4f}s"


@pytest.mark.parametrize("n,it,nmax", [(2, 6.0, 10), (3, 6.048, 20), (5, 2.016, 37), (7, 1.0, 7)])
def test_gaincal_solint_string_makes_chunks_of_exactly_n(n, it, nmax):
    """gaincal bins floor((t - t_first)/solint): every chunk of the longest scan holds n integrations,
    also with timestamp jitter well below delta = IT/(4M)."""
    S = float(so.gaincal_solint_string(n, it, nmax)[:-1])
    m = max(1, math.ceil(max(nmax, n) / n))
    delta = it / (4.0 * m)
    rng = np.random.default_rng(1)
    for jitter in (0.0, 0.45 * delta):
        t = np.arange(nmax) * it + rng.uniform(-jitter, jitter, nmax)
        chunk = np.floor((t - t[0]) / S).astype(int)
        np.testing.assert_array_equal(chunk, np.arange(nmax) // n)


# Check both margins of the CASA solution interval.
def test_gaincal_solint_string_actual_edge_margins():
    """What the rule guarantees: each edge is >= 3 IT/4 after the last integration of a chunk and
    >= delta before the first integration of the next chunk (k delta, k <= M - 1)."""
    for n, it, nmax in ((2, 6.0, 10), (3, 6.048, 20), (5, 2.016, 37)):
        S = float(so.gaincal_solint_string(n, it, nmax)[:-1])
        m = max(1, math.ceil(max(nmax, n) / n))
        delta = it / (4.0 * m)
        t = np.arange(nmax) * it
        for k in range(1, m):
            edge = k * S
            assert edge - t[t < edge].max() >= 0.75 * it - 1e-3
            assert t[t >= edge].min() - edge >= delta - 1e-3


# ---------------------------------------------------------------------------
# gaincal_solint_string_mixed
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n,it,nmax", [(2, 6.0, 10), (3, 6.048, 20), (5, 2.016, 37)])
def test_mixed_solint_equals_single_rule_for_one_integration_time(n, it, nmax):
    assert so.gaincal_solint_string_mixed(n, it, [it, it], nmax) == so.gaincal_solint_string(n, it, nmax)


def test_mixed_solint_is_never_int():
    s = so.gaincal_solint_string_mixed(1, 6.0, [6.0], 10)
    assert s != "int" and s.endswith("s")
    # one step with a single time: n IT - IT/(4M) with M = 10
    assert s == f"{6.0 - 6.0 / 40.0:.4f}s"


def test_mixed_solint_common_window_two_integration_times():
    # step 6 s (lcm of 2 s and 6 s), 2 steps: n_i = 6 (2 s) and 2 (6 s); windows (11.6, 12] and (10.8, 12]
    s = so.gaincal_solint_string_mixed(2, 6.0, [2.0, 6.0], 10)
    assert s == "11.9000s"
    S = float(s[:-1])
    rng = np.random.default_rng(2)
    for t_int, n_i in ((2.0, 6), (6.0, 2)):
        nint = int(10 * 6.0 / t_int)            # the longest scan, 10 steps
        for jitter in (0.0, 0.02):
            t = np.arange(nint) * t_int + rng.uniform(-jitter, jitter, nint)
            chunk = np.floor((t - t[0]) / S).astype(int)
            np.testing.assert_array_equal(chunk, np.arange(nint) // n_i)


# ---------------------------------------------------------------------------
# candidate_solints edge cases
# ---------------------------------------------------------------------------

def test_candidates_single_integration_scans_have_no_int_candidates():
    c = so.candidate_solints(1, 6.0, scans_per_obs=4)
    assert [x["kind"] for x in c] == ["scan", "eb"]
    # EB length without eb_span: scans x integrations x IT
    assert c[-1]["T_s"] == pytest.approx(4 * 6.0)
    assert c[-1]["gaincal_solint"] == "inf" and c[-1]["time_combine"] == "scan"


@pytest.mark.parametrize("nscan", [12, 13])
def test_candidates_shortest_first_and_int_solints_from_the_rule(nscan):
    # 12: divisors only; 13 (prime): the only divisor is 1, so non-divisor multiples must fill the gap
    c = so.candidate_solints(nscan, 6.0, scans_per_obs=3, scan_nint_max=nscan)
    T = [x["T_s"] for x in c]
    assert T == sorted(T)
    for x in c:
        if x["kind"] == "int":
            assert x["gaincal_solint"] == so.gaincal_solint_string(x["n_int"], 6.0, nscan)
            assert x["T_s"] == pytest.approx(x["n_int"] * 6.0)
            assert x["n_int"] < nscan
            assert x["divisor"] is (nscan % x["n_int"] == 0)
    # neighbouring candidates within a factor 2 (non-divisor multiples fill larger gaps)
    ints = [x["n_int"] for x in c if x["kind"] == "int"] + [nscan]
    assert len(ints) >= 3
    assert all(b / a <= so.CANDIDATE_MAX_RATIO + 1e-9 for a, b in zip(ints[:-1], ints[1:]))


# ---------------------------------------------------------------------------
# interpolation_weights and kappa_geometry
# ---------------------------------------------------------------------------

def test_interpolation_weights_reproduce_linear_interpolation():
    rng = np.random.default_rng(3)
    st = np.sort(rng.uniform(0, 1000, 12))
    y = rng.normal(size=st.size)
    t = rng.uniform(-100, 1100, 400)
    lo, hi, f = so.interpolation_weights(t, st)
    val = (1 - f) * y[lo] + f * y[hi]
    # np.interp is constant outside the range, as the docstring promises
    np.testing.assert_allclose(val, np.interp(t, st, y), atol=1e-12)
    assert np.all((f >= 0) & (f <= 1))


def test_interpolation_weights_constant_outside_and_exact_on_solution_times():
    st = np.array([10.0, 20.0, 40.0])
    lo, hi, f = so.interpolation_weights([0.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0], st)
    np.testing.assert_array_equal(lo, [0, 0, 0, 1, 1, 2, 2])
    np.testing.assert_array_equal(hi, [0, 1, 1, 2, 2, 2, 2])
    np.testing.assert_allclose(f, [0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.0])


def test_interpolation_weights_single_solution():
    lo, hi, f = so.interpolation_weights([-5.0, 0.0, 5.0], [0.0])
    np.testing.assert_array_equal(lo, [0, 0, 0])
    np.testing.assert_array_equal(hi, [0, 0, 0])
    np.testing.assert_array_equal(f, [0.0, 0.0, 0.0])


def test_nearest_weights_outside_the_solution_range():
    lo, hi, f = so.nearest_weights([-10.0, 100.0], [0.0, 10.0, 20.0])
    np.testing.assert_array_equal(lo, [0, 2])
    np.testing.assert_array_equal(hi, lo)
    np.testing.assert_array_equal(f, [0.0, 0.0])


@pytest.mark.parametrize("interp", ["linear", "nearest"])
def test_kappa_geometry_of_no_evaluated_integration_is_nan(interp):
    assert math.isnan(so.kappa_geometry([], [0.0, 10.0], interp))


# ---------------------------------------------------------------------------
# casa_loss / phase_loss
# ---------------------------------------------------------------------------

def test_casa_loss_keeps_the_shape_and_is_monotonic():
    snr = np.array([[0.5, 1.0, 2.0], [3.0, 20.0, 100.0]])
    L = so.casa_loss(snr)
    assert L.shape == snr.shape
    flat = L.ravel()
    assert np.all(np.diff(flat) < 0)


def test_casa_loss_continuous_at_the_table_ends():
    eps = 1e-9
    assert so.casa_loss(20.0 + eps) == pytest.approx(so.casa_loss(20.0), rel=1e-6)
    assert so.casa_loss(2.0 - eps) == pytest.approx(so.casa_loss(2.0), rel=1e-6)


def test_casa_loss_infinite_snr_is_the_thermal_limit_zero():
    assert so.casa_loss(np.inf) == 0.0


def test_phase_loss_is_restored_after_an_exception():
    before = so._ACTIVE_LOSS
    with pytest.raises(RuntimeError):
        with so.loss_table(lambda s: np.zeros(np.shape(s))):
            assert float(so.phase_loss(5.0)) == 0.0
            raise RuntimeError("boom")
    assert so._ACTIVE_LOSS is before
    assert float(so.phase_loss(5.0)) == pytest.approx(0.0492)


# ---------------------------------------------------------------------------
# Closed forms
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("beta", [2 / 3, 1.0, 5 / 3])
def test_variance_ratio_is_one_at_the_optimum(beta):
    assert so.variance_ratio(1.0, beta) == pytest.approx(1.0)


def test_variance_ratio_1p5x_costs_8_to_15_percent():
    """Increasing T to 1.5 times the optimum raises V by 8-15 % (beta 1 to 5/3; 15.4 % rounds to 15)."""
    for beta in (1.0, 5 / 3):
        r = float(so.variance_ratio(1.5, beta)) - 1.0
        assert 0.08 <= r < 0.155


def test_snr_at_the_optimum_for_a_4_percent_loss():
    """For a 4 % loss the solution SNR at the optimum is 5-7, 5.2 for beta = 5/3 linear.

    V* = (1 + 1/beta) kappa / SNR(T*)^2 with V* = 0.04 (loss 1 - exp(-V) ~ V)."""
    snrs = {}
    for beta in (5 / 3, 1.0, 2 / 3):
        a = so.atmospheric_coefficient(beta, "linear")
        r = 1.0
        lo, hi = 1e-3, 1e9        # tau0 (s): V* falls as tau0 grows
        for _ in range(200):
            mid = math.sqrt(lo * hi)
            T = so.optimal_solint(mid, beta, r, a=a)
            if so.residual_variance_closed(T, mid, beta, r, a) > 0.04:
                lo = mid
            else:
                hi = mid
        T = so.optimal_solint(lo, beta, r, a=a)
        snrs[beta] = r * math.sqrt(T)
    assert round(snrs[5 / 3], 1) == 5.2
    assert all(5.0 <= s <= 7.0 for s in snrs.values())


def test_optimal_solint_scaling_with_tau0_and_r():
    beta, a = 5 / 3, so.atmospheric_coefficient(5 / 3, "linear")
    T1 = so.optimal_solint(100.0, beta, 1.0, a=a)
    assert so.optimal_solint(200.0, beta, 1.0, a=a) / T1 == pytest.approx(2 ** (beta / (beta + 1)))
    assert so.optimal_solint(100.0, beta, 2.0, a=a) / T1 == pytest.approx(2 ** (-2 / (beta + 1)))


def test_atmospheric_coefficient_rejects_unknown_interp():
    with pytest.raises(ValueError):
        so.atmospheric_coefficient(1.0, "cubic")


# ---------------------------------------------------------------------------
# solve_phases
# ---------------------------------------------------------------------------

def _wrap(x):
    return np.angle(np.exp(1j * np.asarray(x)))


def _model(phi, Q):
    """Noise-free sums Y_ij = Q_ij exp(i(phi_i - phi_j)) (Hermitian)."""
    phi = np.asarray(phi)
    return Q * np.exp(1j * (phi[:, None] - phi[None, :]))


def _full_q(n):
    Q = np.ones((n, n))
    np.fill_diagonal(Q, 0.0)
    return Q


def test_solve_phases_recovers_true_phases_and_the_sign():
    rng = np.random.default_rng(4)
    n = 8
    phi = rng.uniform(-math.pi, math.pi, n)
    Q = _full_q(n) * rng.uniform(0.5, 2.0, (n, n))
    Q = 0.5 * (Q + Q.T)
    ph, valid = so.solve_phases(_model(phi, Q)[None], Q[None], refant=2)
    assert valid.all()
    np.testing.assert_allclose(_wrap(ph[0] - _wrap(phi - phi[2])), 0.0, atol=1e-7)
    assert ph[0, 2] == 0.0


def test_solve_phases_default_reference_is_the_antenna_with_most_baselines():
    rng = np.random.default_rng(5)
    n = 7
    phi = rng.uniform(-math.pi, math.pi, n)
    Q = _full_q(n)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        Q[i, j] = Q[j, i] = 0.0          # antennas 0-2 lose baselines; 3 is the first with the most
    ph, valid = so.solve_phases(_model(phi, Q)[None], Q[None])
    assert valid.all()
    assert ph[0, 3] == 0.0
    np.testing.assert_allclose(_wrap(ph[0] - _wrap(phi - phi[3])), 0.0, atol=1e-7)


def test_solve_phases_minblperant_cascade_and_invalid_refant():
    n = 7
    Q = np.zeros((n, n))
    for i in range(5):
        for j in range(5):
            if i != j:
                Q[i, j] = 1.0
    for i, j in ((5, 0), (5, 1), (5, 2), (5, 6), (6, 0)):
        Q[i, j] = Q[j, i] = 1.0
    # antenna 6: 2 baselines -> no solution; then antenna 5 keeps 3 (0, 1, 2) -> no solution either
    phi = np.linspace(-1.0, 1.0, n)
    ph, valid = so.solve_phases(_model(phi, Q)[None], Q[None], refant=6, minblperant=4)
    np.testing.assert_array_equal(valid[0], [True] * 5 + [False, False])
    np.testing.assert_array_equal(ph[0, 5:], 0.0)
    # the requested refant has no solution: phases referred to the antenna with most baselines (0)
    assert ph[0, 0] == 0.0
    np.testing.assert_allclose(_wrap(ph[0, :5] - (phi[:5] - phi[0])), 0.0, atol=1e-7)


def test_solve_phases_units_are_independent_and_empty_unit_has_no_solution():
    n = 5
    Q = _full_q(n)
    phi_a = np.array([0.1, -0.4, 0.9, 2.0, -2.5])
    Y = np.stack([_model(phi_a, Q), np.zeros((n, n), complex)])
    QQ = np.stack([Q, np.zeros((n, n))])
    ph, valid = so.solve_phases(Y, QQ, refant=0)
    assert valid[0].all() and not valid[1].any()
    np.testing.assert_array_equal(ph[1], 0.0)
    np.testing.assert_allclose(_wrap(ph[0] - (phi_a - phi_a[0])), 0.0, atol=1e-7)


# ---------------------------------------------------------------------------
# G1 gate
# ---------------------------------------------------------------------------

def test_g1_gate_boundary_and_absent_antennas():
    snr = np.array([[5.0, 0.0, 5.0], [6.0, 0.0, 4.0]])
    g = so.g1_gate(snr)
    assert g["pass"] is True                    # median 5.0 >= 5 (absent antenna 1 not counted)
    assert g["snr_median"] == pytest.approx(5.0)
    np.testing.assert_array_equal(g["good"], [[True, False, True], [True, False, False]])
    assert math.isnan(g["antenna_median"][1])
    assert g["failing_antennas"] == [2]
    assert g["solution_pass_fraction"] == pytest.approx(3 / 4)


def test_g1_gate_no_data_fails_without_error():
    g = so.g1_gate(np.zeros((0, 4)))
    assert g["pass"] is False and g["snr_median"] == 0.0 and g["failing_antennas"] == []
    g = so.g1_gate(np.full((3, 2), np.nan))
    assert g["pass"] is False and not g["good"].any()


# ---------------------------------------------------------------------------
# Rules A/B and the choice
# ---------------------------------------------------------------------------

def test_rule_a_and_rule_b_without_numbers():
    assert so.rule_a([]) is None
    assert so.rule_a([{"index": 0, "improvement_corr": None}]) is None
    assert so.rule_b([], [0, 1]) is None
    assert so.rule_b([{"index": 0, "V_held": None}], [0]) is None


def test_rule_b_one_shorter_than_the_argmin():
    ev = [{"index": i, "V_held": v} for i, v in enumerate([0.30, 0.20, 0.10, 0.15])]
    assert so.rule_b(ev, [0, 1, 2, 3]) == 1
    assert so.rule_b(ev, [2, 3]) == 2                  # the argmin is the shortest passing one
    assert so.rule_b(ev, [0, 1, 3]) == 2               # the argmin is not among the passing ones


def test_choose_solint_single_answer_and_equal_lengths():
    T = {0: 10.0, 1: 10.0, 2: 30.0}
    assert so.choose_solint(None, 2, T.get) == (2, "only one rule gave an answer")
    assert so.choose_solint(1, None, T.get) == (1, "only one rule gave an answer")
    assert so.choose_solint(None, None, T.get)[0] is None
    k, why = so.choose_solint(2, 0, T.get)
    assert k == 2 and "longer" in why


# ---------------------------------------------------------------------------
# Acceptance and the corrected improvement
# ---------------------------------------------------------------------------

def test_acceptance_later_stage_strictly_above_one_sigma():
    sig = 2e-4
    assert so.acceptance(2, sig, sig)["accept"] is False
    assert so.acceptance(2, sig * (1 + 1e-9), sig)["accept"] is True
    r = so.acceptance(3, -1.0, sig)
    assert r["accept"] is False and r["noop"] is False and r["reason"]


def test_acceptance_stage1_skips_only_below_minus_two_sigma():
    sig = 1e-3
    assert so.acceptance(1, -2.0 * sig, sig)["accept"] is True
    assert so.acceptance(1, -2.0 * sig * (1 + 1e-9), sig)["accept"] is False
    # A nonfinite stage-1 sigma is treated as missing. The gate does not use
    # it and the stage is not applied (before, it counted as 0 and a zero change was applied)
    r = so.acceptance(1, 0.0, float("nan"))
    assert r["accept"] is False and r["sigma_unusable"] is True and r["reason"]


@pytest.mark.parametrize("sigma", [float("nan"), float("inf"), 0.0, -1e-3])
def test_acceptance_later_stage_without_usable_sigma_stops(sigma):
    r = so.acceptance(2, 1.0, sigma)
    assert r["accept"] is False and r["noop"] is False and r["reason"]
    assert math.isnan(r["threshold"])


def test_acceptance_noop_guard():
    r = so.acceptance(2, 1.0, so.NOOP_SIGMA / 2)
    assert r["accept"] is False and r["noop"] is True and "no change" in r["reason"]
    r = so.acceptance(2, 1.0, so.NOOP_SIGMA * 2)
    assert r["accept"] is True and r["noop"] is False


def test_corrected_improvement_equal_interval_is_two_sided():
    c = so.corrected_improvement(dV_raw=-0.001, corr_cand=0.003, T_cand=60.0, T_prev=60.0, corr_prev=0.002)
    assert c["two_sided"] is True
    assert c["improvement_corr"] == pytest.approx(0.001 + 0.003 - 0.002)
    c = so.corrected_improvement(-0.001, 0.003, 60.0 + 1e-6, 60.0, 0.002)
    assert c["two_sided"] is False and c["correction_ref"] == 0.0


# ---------------------------------------------------------------------------
# DR veto
# ---------------------------------------------------------------------------

def test_dr_veto_rules():
    assert so.dr_veto(1, 100.0, 50.0)["veto"] is False
    assert so.dr_veto(1, 100.0, 50.0)["applies"] is False
    assert so.dr_veto(2, 100.0, 100.0)["veto"] is False           # equal is not a fall
    r = so.dr_veto(3, 100.0, 99.0)
    assert r["veto"] is True and r["change"] == pytest.approx(-0.01) and r["reason"]
    for b, a in ((None, 50.0), (100.0, None), (float("nan"), 50.0), (100.0, float("inf"))):
        r = so.dr_veto(2, b, a)
        assert r["applies"] is True and r["veto"] is False and "not used" in r["reason"]


def test_dr_veto_zero_previous_dr():
    r = so.dr_veto(2, 0.0, 0.0)
    assert r["veto"] is False and r["change"] is None and r["reason"]
    r = so.dr_veto(2, 0.0, 5.0)
    assert r["veto"] is False and r["change"] is None


# ---------------------------------------------------------------------------
# Rule A2' (record only) and P_M/P_N
# ---------------------------------------------------------------------------

def test_a2prime_record_cases():
    r = so.a2prime_record(1, 0.01, 2.0, 3.0, True)
    assert r["would_accept"] is None and r["differs_from_decision"] is False
    assert r["x_prime"] == pytest.approx(0.03) and r["eps"] == so.A2P_EPS
    r = so.a2prime_record(2, 0.01, 2.0, 3.0, True)
    assert r["would_accept"] is True and r["differs_from_decision"] is False
    r = so.a2prime_record(2, 1e-4, 2.0, 3.0, True)            # x' = 3e-4 <= eps
    assert r["would_accept"] is False and r["differs_from_decision"] is True
    r = so.a2prime_record(2, 0.01, 2.0, 3.0, False)           # rejected stays rejected
    assert r["would_accept"] is False and r["differs_from_decision"] is False
    r = so.a2prime_record(2, so.A2P_EPS, 2.0, 1.0, True)      # x' == eps is not above it
    assert r["would_accept"] is False


def test_a2prime_record_without_numbers():
    r = so.a2prime_record(2, float("nan"), None, float("inf"), True)
    assert r["x_prime"] is None and r["would_accept"] is None and r["differs_from_decision"] is False
    assert r["pm_over_pn_held"] is None and r["pm_over_pn_full"] is None
    r = so.a2prime_record(2, 0.01, 1.0, 1.0, None)
    assert r["would_accept"] is None and r["differs_from_decision"] is False


def test_pm_over_pn_ignores_rows_without_power_and_masked_rows():
    P = np.array([2.0, 0.0, -1.0, np.nan, 4.0])
    s = np.array([1.0, 5.0, 5.0, 5.0, 2.0])
    assert so.pm_over_pn(P, s) == pytest.approx((2.0 + 4.0) / (2.0 * (1.0 + 2.0)))
    rows = np.array([True, True, True, True, False])
    assert so.pm_over_pn(P, s, rows) == pytest.approx(2.0 / 2.0)
    assert math.isnan(so.pm_over_pn(np.array([]), 1.0))
    assert math.isnan(so.pm_over_pn(P, s, np.zeros(5, bool)))


# ---------------------------------------------------------------------------
# combine_spw_decision and applycal_interp_string
# ---------------------------------------------------------------------------

def test_combine_spw_decision_boundaries():
    assert so.combine_spw_decision(5.0, 9.0)["combine_spw"] is False      # per-spw SNR not < 5
    assert so.combine_spw_decision(4.9, 5.0)["combine_spw"] is True       # combined SNR >= 5
    r = so.combine_spw_decision(4.9, 4.99)
    assert r["combine_spw"] is False and r["reason"]


def test_applycal_interp_string_keeps_the_frequency_part_and_case():
    assert so.applycal_interp_string("linearPD,nearest", "nearest") == "nearestPD,nearest"
    assert so.applycal_interp_string(" linearperobs ,linearflag", "nearest") == "nearestperobs,linearflag"


def test_spw_mode_mapping():
    assert so.spw_mode(None) == "spw" and so.spw_mode(False) == "spw" and so.spw_mode(True) == "all"
    assert so.spw_mode("bb") == "bb"
    with pytest.raises(ValueError):
        so.spw_mode("baseband")


# ---------------------------------------------------------------------------
# integration_step
# ---------------------------------------------------------------------------

def test_integration_step_is_the_lcm_for_aligned_intervals():
    r = so.integration_step([2.016, 6.048, 6.048], 6.048)
    assert r["rule"] == "lcm" and r["step_s"] == pytest.approx(6.048)
    assert r["multiples"] == [3, 1] and r["warning"] is None


def test_integration_step_ignores_nan_and_non_positive_times():
    r = so.integration_step([float("nan"), 0.0, -2.0, 6.048], 5.0)
    assert r["rule"] == "single" and r["step_s"] == 5.0 and r["distinct_s"] == [6.048]
    r = so.integration_step([], 6.0)
    assert r["rule"] == "single" and r["step_s"] == 6.0 and r["distinct_s"] == []


def test_integration_step_within_one_percent_is_one_value():
    r = so.integration_step([6.0, 6.05], 6.02)
    assert r["rule"] == "single" and r["step_s"] == 6.02 and len(r["distinct_s"]) == 1


def test_integration_step_lcm_above_four_times_the_longest_falls_back_with_warning():
    r = so.integration_step([6.0, 7.0], 6.5)              # lcm 42 s = 6 x 7 s > 4 x 7 s
    assert r["rule"] == "median_fallback" and r["step_s"] == 6.5
    assert r["lcm_s"] == pytest.approx(42.0) and r["multiples"] == [7, 6]
    assert r["warning"]
    r = so.integration_step([2.0, 8.0], 6.0)              # lcm 8 s = 1 x the longest
    assert r["rule"] == "lcm" and r["step_s"] == pytest.approx(8.0) and r["multiples"] == [4, 1]


# ---------------------------------------------------------------------------
# fit_structure_function / structure_model
# ---------------------------------------------------------------------------

def test_fit_structure_function_recovers_a_power_law():
    tau = np.array([6.0, 12.0, 24.0, 48.0, 96.0, 192.0])
    D = (tau / 100.0) ** 1.5
    fit = so.fit_structure_function(tau, D, 1e-4 * np.ones_like(tau))
    assert fit["significant"] is True and fit["beta_at_limit"] is False
    assert fit["beta"] == pytest.approx(1.5, abs=1e-9)
    assert fit["tau0_s"] == pytest.approx(100.0, rel=1e-6)
    model = so.structure_model(fit)
    np.testing.assert_allclose(model(np.array([-24.0, 24.0])), (24.0 / 100.0) ** 1.5, rtol=1e-6)


def test_fit_structure_function_beta_at_the_upper_limit():
    tau = np.array([6.0, 12.0, 24.0, 48.0])
    fit = so.fit_structure_function(tau, (tau / 50.0) ** 2.5, 1e-5 * np.ones_like(tau))
    assert fit["beta"] == pytest.approx(so.BETA_RANGE[1]) and fit["beta_at_limit"] is True


def test_fit_structure_function_needs_two_measured_lags():
    fit = so.fit_structure_function([6.0, 12.0, -1.0, 24.0], [0.1, np.nan, 0.2, 0.3], [0.01, 0.01, 0.01, 0.0])
    assert fit["significant"] is False and fit["amplitude"] == 0.0 and fit["reason"]
    assert np.all(so.structure_model(fit)(np.array([1.0, 100.0])) == 0.0)


def test_fit_structure_function_noise_only_is_not_significant():
    tau = np.array([6.0, 12.0, 24.0, 48.0])
    fit = so.fit_structure_function(tau, np.zeros(4), np.ones(4))
    assert fit["significant"] is False and fit["tau0_s"] is None
    assert "not" in fit["reason"] or "no significant" in fit["reason"]
    np.testing.assert_array_equal(so.structure_model(fit)(tau), 0.0)


# ---------------------------------------------------------------------------
# spwmap from labels and nu_ref
# ---------------------------------------------------------------------------

def test_spwmap_from_labels_concat_merged_setups_need_per_observation_maps():
    """Docstring example: 3 EBs x 2 spws labelled 0, 1, 1 -> no single map; each observation has its own."""
    spws = {0: [0, 1], 1: [0, 1], 2: [0, 1]}
    r = so.spwmap_from_labels({0: [0], 1: [1], 2: [1]}, spws, 2)
    assert r["global"] is None
    assert r["per_observation"] == {0: [0, 0], 1: [1, 1], 2: [1, 1]}
    assert r["label"] == {0: 0, 1: 1, 2: 1} and r["relabel"] == {}


def test_spwmap_from_labels_one_map_and_relabel_of_extra_labels():
    spws = {0: [0, 1, 2, 3], 1: [4, 5, 6, 7]}
    r = so.spwmap_from_labels({0: [1, 0, 0], 1: [4]}, spws, 8)
    assert r["global"] == [0, 0, 0, 0, 4, 4, 4, 4]
    assert r["relabel"] == {0: ([0, 1], 0)}
    # an observation without labels gets no map and keeps the identity in the global map
    r = so.spwmap_from_labels({0: [], 1: [4]}, spws, 8)
    assert 0 not in r["per_observation"] and r["global"] == [0, 1, 2, 3, 4, 4, 4, 4]


def test_spwmap_for_combined_spw_conflict_raises():
    assert so.spwmap_for_combined_spw({0: [2, 3], 1: [], 2: [4, 5]}, 6) == [0, 1, 2, 2, 4, 4]
    with pytest.raises(ValueError):
        so.spwmap_for_combined_spw({0: [0, 1], 1: [1, 2]}, 3)


def test_bandwidth_weighted_frequency_rules():
    nu = {0: 220e9, 1: 230e9, 2: 240e9}
    bw = {0: 2e9, 1: 2e9, 2: 0.5e9}
    assert so.bandwidth_weighted_frequency([0, 1, 2], nu, bw) == pytest.approx(
        (220e9 * 2 + 230e9 * 2 + 240e9 * 0.5) / 4.5)
    # duplicates count once; a spw without a bandwidth -> equal weights
    assert so.bandwidth_weighted_frequency([0, 0, 2], nu, bw) == pytest.approx((220e9 * 2 + 240e9 * 0.5) / 2.5)
    assert so.bandwidth_weighted_frequency([0, 1], nu, {0: 2e9}) == pytest.approx(225e9)
    assert so.bandwidth_weighted_frequency([0, 1], nu, None) == pytest.approx(225e9)
    # the sign of TOTAL_BANDWIDTH does not matter; zero bandwidths -> equal weights
    assert so.bandwidth_weighted_frequency([0, 2], nu, {0: -2e9, 2: 0.5e9}) == pytest.approx(
        (220e9 * 2 + 240e9 * 0.5) / 2.5)
    assert so.bandwidth_weighted_frequency([0, 2], nu, {0: 0.0, 2: 0.0}) == pytest.approx(230e9)
    with pytest.raises(ValueError):
        so.bandwidth_weighted_frequency([], nu, bw)
