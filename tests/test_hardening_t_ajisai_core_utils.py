"""Boundary tests for ``ajisai.core``, ``ajisai.perant``, ``ajisai.mlphase`` and ``ajisai.convergence``.

Covers empty inputs, NaNs, infinities, single polarisation, units and the boundaries of stage rules.
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from ajisai import convergence as cv
from ajisai import core
from ajisai import mlphase as ml
from ajisai import perant as pa
from ajisai import solint as so


# ----------------------------------------------------------------------------- convergence.noise_floor

def test_noise_floor_docstring_values():
    # docstring: N = 1e4 beams -> 4.9 sigma; 100 beams -> 3.9 sigma (false rate 1 %, two-sided)
    assert round(cv.noise_floor(1.0, 1e4), 1) == 4.9
    assert round(cv.noise_floor(1.0, 100), 1) == 3.9


def test_noise_floor_scales_with_sigma_and_clamps_n_beams():
    assert cv.noise_floor(2e-3, 100) == pytest.approx(2.0 * cv.noise_floor(1e-3, 100), rel=1e-12)
    # fewer than one beam is one beam: Phi^-1(1 - 0.01/2) = 2.5758
    assert cv.noise_floor(1.0, 0.0) == pytest.approx(cv.noise_floor(1.0, 1.0), rel=1e-12)
    assert cv.noise_floor(1.0, 1.0) == pytest.approx(2.5758293, abs=1e-6)
    # more beams, higher floor
    assert cv.noise_floor(1.0, 1e5) > cv.noise_floor(1.0, 1e4) > cv.noise_floor(1.0, 1e2)


# ----------------------------------------------------------------------------- convergence.minor_cycles

def test_minor_cycles_trailing_slash_and_other_images():
    lines = [
        "INFO SDAlgorithmBase::deconvolve [img.final] iters=0->100, model=0.0->0.5, peakres=0.1->0.05",
        "INFO SDAlgorithmBase::deconvolve [other] iters=0->7, model=0.0->9.0, peakres=1.0->0.5",
        "INFO SDAlgorithmBase::deconvolve [img.final/] iters=100->150, model=0.5->0.6, peakres=0.05->0.04",
        "INFO unrelated line",
    ]
    out = cv.minor_cycles(lines, "img.final/")
    assert [c["iters"] for c in out] == [100, 150]
    assert [c["iters_done"] for c in out] == [100, 50]
    assert out[1]["model_before"] == 0.5 and out[1]["model_after"] == 0.6
    assert out[1]["peak_before"] == 0.05 and out[1]["peak_after"] == 0.04
    assert cv.minor_cycles([], "img") == []


# ----------------------------------------------------------------------------- convergence.limit_cycle

def _cycles(models, peaks=None):
    peaks = peaks if peaks is not None else [1.0] * len(models)
    return [{"model_after": m, "peak_before": p, "peak_after": p * 0.9} for m, p in zip(models, peaks)]


def test_limit_cycle_needs_window_plus_one_cycles():
    osc = [1.0, 1.5, 1.0, 1.5, 1.0, 1.5, 1.0]
    got = cv.limit_cycle(_cycles(osc))
    assert got is not None and got["kind"] == "model_oscillation"
    assert got["window"] == 6 and got["swing"] == 0.12
    assert len(got["model_flux_jy"]) == 7 and len(got["start_peaks_jy"]) == 6
    assert cv.limit_cycle(_cycles(osc[1:])) is None      # 6 cycles: not enough for window 6
    assert cv.limit_cycle([]) is None


def test_limit_cycle_swing_threshold_and_monotone():
    # monotone growth never alternates
    assert cv.limit_cycle(_cycles([0.1 * i for i in range(1, 12)])) is None
    # alternating but every step 0.01 of 1.0 < 0.12: healthy
    assert cv.limit_cycle(_cycles([1.0, 1.01, 1.0, 1.01, 1.0, 1.01, 1.0])) is None
    # all zero model: amp 0 -> no diagnosis
    assert cv.limit_cycle(_cycles([0.0] * 10)) is None


def test_limit_cycle_floor_drops_noise_cycles_and_window_clamp():
    osc = [1.0, 1.5, 1.0, 1.5, 1.0, 1.5, 1.0]
    # every cycle starts below the floor: nothing is judged
    assert cv.limit_cycle(_cycles(osc, peaks=[1e-4] * 7), floor_jy=1e-3) is None
    # window below 2 is clamped to 2 (three cycles suffice)
    got = cv.limit_cycle(_cycles([1.0, 2.0, 1.0]), window=1)
    assert got is not None and got["window"] == 2


# ----------------------------------------------------------------------------- convergence.casa_stop_pathology

def test_casa_stop_pathology_codes_and_floor():
    cyc = _cycles([0.1, 0.2, 0.3], peaks=[0.01, 0.02, 0.05])
    for code in (4, 5, 6):
        got = cv.casa_stop_pathology(code, cyc, floor_jy=1e-3)
        assert got["kind"] == "casa_divergence" and got["stopcode"] == code
        assert got["lowest_start_peak_jy"] == 0.01 and got["last_start_peak_jy"] == 0.05
    for code in (None, 0, 1, 2, 3, 7, 8):
        assert cv.casa_stop_pathology(code, cyc) is None
    assert cv.casa_stop_pathology(5, []) is None
    # the residual reached the noise floor: the CLEAN is done
    assert cv.casa_stop_pathology(5, cyc, floor_jy=0.02) is None


# ----------------------------------------------------------------------------- mlphase.ml_loss / loss_of / wrap

def test_ml_loss_reproduces_table_nodes_and_is_continuous():
    snr = np.asarray(ml.ML_LOSS_SNR)
    assert np.allclose(ml.ml_loss(snr), ml.ML_LOSS_NEG_LN_C, rtol=1e-12)
    # continuity at both ends of the table
    assert ml.ml_loss([20.0 * (1 + 1e-9)])[0] == pytest.approx(0.0025, rel=1e-6)
    assert ml.ml_loss([2.0 * (1 - 1e-9)])[0] == pytest.approx(0.5917, rel=1e-6)
    # thermal limit above 20
    assert ml.ml_loss([40.0])[0] == pytest.approx(0.0025 / 4.0, rel=1e-12)


def test_ml_loss_monotone_shape_and_nonpositive():
    s = np.logspace(-1, 3, 400)
    v = ml.ml_loss(s)
    assert np.all(np.isfinite(v)) and np.all(np.diff(v) < 0)
    assert ml.ml_loss(np.ones((3, 4)) * 5.0).shape == (3, 4)
    out = ml.ml_loss([0.0, -1.0, np.nan])
    assert np.all(np.isinf(out)) and np.all(out > 0)


def test_ml_loss_below_casa_loss_on_the_table():
    # The ML solutions have lower loss at each table node.
    s = np.asarray(ml.ML_LOSS_SNR)
    assert np.all(ml.ml_loss(s) < so.casa_loss(s))


def test_ml_loss_infinite_snr_follows_thermal_limit():
    assert ml.ml_loss([np.inf])[0] == 0.0


def test_loss_of_solvers():
    assert ml.loss_of("ml") is ml.ml_loss
    assert ml.loss_of("casa") is None
    for bad in ("CASA", "ML", "", "auto"):
        with pytest.raises(ValueError):
            ml.loss_of(bad)


def test_wrap_range_and_equivalence():
    x = np.linspace(-20.0, 20.0, 1001)
    w = ml.wrap(x)
    assert np.all(w <= np.pi + 1e-12) and np.all(w >= -np.pi - 1e-12)
    k = (x - w) / (2 * np.pi)
    assert np.allclose(k, np.round(k), atol=1e-9)
    assert ml.wrap(2 * np.pi + 0.3) == pytest.approx(0.3, abs=1e-12)
    assert ml.wrap([]).shape == (0,)


# ----------------------------------------------------------------------------- mlphase.rescale_train_z / gate

def test_rescale_train_z_scale_and_nan():
    z = np.array([2.0, 2.0, np.nan, 3.0])
    den_all = np.array([4.0, 4.0, 4.0, 0.0])
    den_tr = np.array([1.0, 0.0, 1.0, 1.0])
    out = ml.rescale_train_z(z, den_all, den_tr)
    assert out[0] == pytest.approx(4.0)
    assert np.isnan(out[1]) and np.isnan(out[2]) and np.isnan(out[3])


def test_gate_boundaries_and_nan():
    assert so.G1_SNR_MIN == 5.0 and ml.ZCV_MIN == 2.0
    valid = np.array([[True, True, True, True, False]])
    g1 = np.array([[5.0, 4.999, 9.0, 9.0, 9.0]])
    z = np.array([[2.0, 9.0, np.nan, 1.999, 9.0]])
    g = ml.gate(valid, g1, z)
    assert g["g1"].tolist() == [[True, False, True, True, True]]
    assert g["zcv"].tolist() == [[True, True, False, False, True]]
    # good = valid & G1 & z_cv >= 2: only the first passes (the last is not valid)
    assert g["good"].tolist() == [[True, False, False, False, False]]
    assert g["valid"] is valid


def test_gate_counts_fractions():
    # 2 units x 3 antennas; antenna 2 never present
    snr = np.array([[6.0, 6.0, 0.0], [6.0, 6.0, 0.0]])
    valid = np.array([[True, True, True], [True, False, True]])
    g1 = np.array([[True, False, True], [True, True, True]])
    zok = np.array([[True, True, True], [False, True, True]])
    z = np.array([[3.0, 3.0, 3.0], [1.0, np.nan, 3.0]])
    parts = {"valid": valid, "g1": g1, "zcv": zok, "good": valid & g1 & zok}
    rec = ml.gate_counts(None, parts, z, snr, ["A0", "A1", "A2"])
    assert rec["n_present"] == 4 and rec["n_valid"] == 3
    assert rec["n_fail_g1"] == 1 and rec["n_fail_zcv_only"] == 1 and rec["n_good"] == 1
    assert rec["zcv_median"] == pytest.approx(3.0)
    assert rec["flagged_fraction_per_antenna"] == {"A0": 0.5, "A1": 1.0}
    assert rec["flagged_fraction"] == pytest.approx(2.0 / 3.0)


def test_gate_counts_nothing_present():
    snr = np.zeros((2, 2))
    parts = {k: np.ones((2, 2), bool) for k in ("valid", "g1", "zcv", "good")}
    rec = ml.gate_counts(None, parts, np.full((2, 2), np.nan), snr, ["A0", "A1"])
    assert rec["n_present"] == 0 and rec["n_valid"] == 0 and rec["n_good"] == 0
    assert rec["zcv_median"] is None and rec["flagged_fraction"] is None
    assert rec["flagged_fraction_per_antenna"] == {}


# ----------------------------------------------------------------------------- mlphase.outside_coverage / keep_antennas

def test_outside_coverage_boundaries_and_nonfinite():
    tt = np.array([5.0, 10.5, 11.0, -1.0, np.nan, 5.0])
    tmin = np.array([0.0, 0.0, 0.0, 0.0, 0.0, -np.inf])
    tmax = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
    it = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    d = ml.outside_coverage(tt, tmin, tmax, it)
    assert d[0] == 0.0
    assert d[1] == 0.0                       # last + it/2 is inside
    assert d[2] == pytest.approx(0.5)
    assert d[3] == pytest.approx(0.5)        # first - it/2 = -0.5
    assert np.isinf(d[4]) and np.isinf(d[5])
    # scalar integration time broadcasts
    assert ml.outside_coverage([12.0], [0.0], [10.0], 2.0)[0] == pytest.approx(1.0)


def test_keep_antennas_does_not_mutate_and_empty_keep():
    flag = np.zeros((2, 1, 4), bool)
    ant = np.array([0, 1, 2, 1])
    out = ml.keep_antennas(flag, ant, [1])
    assert out[..., [0, 2]].all() and not out[..., [1, 3]].any()
    assert not flag.any()
    assert ml.keep_antennas(flag, ant, []).all()


# ----------------------------------------------------------------------------- perant helpers

def test_antenna_median_snr_absent_and_nan():
    snr = np.array([[1.0, 0.0, np.nan], [3.0, 0.0, 4.0], [5.0, 0.0, 6.0]])
    out = pa.antenna_median_snr(snr)
    assert out[0] == pytest.approx(3.0)
    assert np.isnan(out[1])                 # never present
    assert out[2] == pytest.approx(5.0)     # NaN is not present (NaN > 0 is False)


def test_assign_first_pass_order_threshold_refant():
    values = {10: np.array([1.0, 0.5, np.nan, 0.0]),
              20: np.array([2.0, 1.0, np.nan, 0.0]),
              40: np.array([3.0, 3.0, np.nan, 0.0])}
    assign, reason = pa.assign_first_pass(values, [10, 20, 40], 1.0, refant=3, n_ant=4)
    assert assign == [10, 20, None, 10]
    assert reason[0] == "passes at T_u"
    assert reason[1] == "first pass at a longer interval"     # reaching the threshold exactly passes
    assert reason[2] == "no pass up to the scan: previous stage"
    assert reason[3] == "refant"
    assign2, _ = pa.assign_first_pass(values, [10, 20, 40], 1.0, refant=None, n_ant=4)
    assert assign2[3] is None


def test_correction_factors_state0_and_nonfinite():
    l_full = np.array([[0.1, 0.2], [0.3, np.inf]])
    losses = {"l_pair": np.zeros((2, 2)), "l_full": l_full,
              "l_A": np.array([[0.3, 0.2], [np.nan, 0.5]]),
              "l_B": np.array([[0.1, 0.4], [0.3, 0.5]])}
    cA, cB = pa._correction_factors(losses)
    assert cA.shape == (2, 3) and cB.shape == (2, 3)
    assert np.all(cA[:, 0] == 1.0) and np.all(cB[:, 0] == 1.0)
    assert cA[0, 1] == pytest.approx(math.exp(0.2))
    assert cA[0, 2] == pytest.approx(1.0)
    # NaN and -inf exponents: the docstring gives no value; a correction factor must stay a finite number
    assert np.all(np.isfinite(cA)) and np.all(np.isfinite(cB))
    assert cB[0, 2] == pytest.approx(math.exp(0.2))


def test_accept_strict_one_sigma_no_floor():
    # Phase stages require delta > 1 sigma with no 0.001 floor.
    assert so.ACCEPT_SIGMA == 1.0 and so.ACCEPT_FLOOR == 0.0
    r = pa.accept(0.002, 0.002)
    assert r["accept"] is False and r["undecidable"] is False and r["threshold"] == pytest.approx(0.002)
    assert pa.accept(0.0020001, 0.002)["accept"] is True
    # below 0.001 a delta above 1 sigma is accepted
    assert pa.accept(0.0005, 0.0001)["accept"] is True
    assert pa.accept(-0.5, 0.1)["accept"] is False


def test_accept_undecidable_cases():
    for d, s in ((0.0, 0.0), (0.1, -0.1), (np.nan, 0.1), (0.1, np.nan), (np.inf, 0.1), (0.1, np.inf),
                 (None, 0.1), (0.1, None)):
        r = pa.accept(d, s)
        assert r["accept"] is False and r["undecidable"] is True and r["threshold"] is None, (d, s)


# ----------------------------------------------------------------------------- core.solint_seconds

# the docstring's examples and units (s, min, h, none); "m" and "sec" are accepted by the code but not promised
@pytest.mark.parametrize("s,exp", [("36.300s", 36.3), ("1.5min", 90.0), ("0.5h", 1800.0), ("60", 60.0),
                                   (" 10 s ", 10.0), ("1e2s", 100.0), ("12.5S", 12.5)])
def test_solint_seconds_units(s, exp):
    assert core.solint_seconds(s) == pytest.approx(exp)


def test_solint_seconds_inf_int_and_bad():
    assert core.solint_seconds("inf") is None
    assert core.solint_seconds("INF") is None
    assert core.solint_seconds("int") is None
    assert core.solint_seconds("int", 6.048) == pytest.approx(6.048)
    for bad in ("", "abc", "10 days", "-5s"):
        with pytest.raises(ValueError):
            core.solint_seconds(bad)


# ----------------------------------------------------------------------------- core.placeholder_rows

def test_placeholder_rows_rules():
    flags = np.array([[[True, True, False]], [[True, True, True]]])      # (npol 2, nchan 1, nrow 3)
    snr = np.array([[[0.0, 0.0, 0.0]], [[0.0, 3.0, 0.0]]])
    cp = np.ones((2, 1, 3), complex)
    out = core.placeholder_rows(flags, snr, cp)
    assert out.tolist() == [True, False, False]
    # without SNR no row is a placeholder
    assert not core.placeholder_rows(flags).any() and core.placeholder_rows(flags).shape == (3,)
    # a flagged SNR-0 row with a gain that is not exactly 1 is not a placeholder
    cp2 = cp.copy()
    cp2[0, 0, 0] = 1.0 + 1e-9
    assert core.placeholder_rows(flags, snr, cp2).tolist() == [False, False, False]
    assert core.placeholder_rows(np.zeros((0,), bool), np.zeros((0,))).shape == (0,)


# ----------------------------------------------------------------------------- core.model_zero_channels

def test_model_zero_channels_nan_and_unflagged():
    a = [1.0, 0.0, np.nan, 0.0, np.inf]
    n = [5, 5, 5, 0, 5]
    # docstring: zero or not finite with unflagged data is bad; channel 3 has no data
    assert core.model_zero_channels(a, n) == [1, 2, 4]
    assert core.model_zero_channels([], []) == []


# ----------------------------------------------------------------------------- core.no_data_to_nan

def test_no_data_to_nan_rules():
    px = np.array([[0.0, 1.0], [0.0, -0.0]])
    good = np.array([[False, False], [True, False]])
    out = core.no_data_to_nan(px, good)
    assert np.isnan(out[0, 0]) and out[0, 1] == 1.0     # masked non-zero kept
    assert out[1, 0] == 0.0                              # good zero kept
    assert np.isnan(out[1, 1])                           # -0.0 is exactly 0
    assert not np.isnan(px).any()                        # input untouched
    same = core.no_data_to_nan(px, np.zeros((3,), bool))
    assert np.array_equal(same, px)


# ----------------------------------------------------------------------------- core.beam_area_pix / clipped_std_ratio

def test_beam_area_pix_value_and_units():
    assert core.beam_area_pix(1.0, 1.0, 1.0) == pytest.approx(math.pi / (4 * math.log(2)), rel=1e-15)
    assert core.beam_area_pix(1.0, 1.0, 1.0) == pytest.approx(1.1330900354567985, rel=1e-12)
    arcsec = math.pi / 180.0 / 3600.0
    a1 = core.beam_area_pix(0.12, 0.08, 0.02)
    a2 = core.beam_area_pix(0.12 * arcsec, 0.08 * arcsec, 0.02 * arcsec)
    assert a1 == pytest.approx(a2, rel=1e-12)
    assert core.beam_area_pix(0.12, 0.08, 0.04) == pytest.approx(a1 / 4.0, rel=1e-12)


def test_clipped_std_ratio_value_domain_and_monotone():
    assert core.clipped_std_ratio(3.0) == pytest.approx(0.98485, abs=1e-5)
    for bad in (math.sqrt(3.0), 1.0, 0.0, -3.0):
        with pytest.raises(ValueError):
            core.clipped_std_ratio(bad)
    vals = [core.clipped_std_ratio(n) for n in (2.0, 2.5, 3.0, 4.0, 5.0)]
    assert all(b > a for a, b in zip(vals, vals[1:]))
    assert vals[-1] < 1.0 and vals[-1] > 0.9999


# ----------------------------------------------------------------------------- core.residual_rms

def test_residual_rms_gaussian_constant_and_small():
    rng = np.random.default_rng(20261110)
    x = rng.normal(0.0, 2e-3, size=(1000, 1000))
    assert core.residual_rms(x) == pytest.approx(2e-3, rel=3e-3)
    assert core.residual_rms(np.full((50, 50), 3.0)) == 0.0
    # fewer than 10 usable pixels: plain std of the whole image (finite pixels), not divided
    small = np.array([1.0, 2.0, 3.0, np.nan])
    assert core.residual_rms(small) == pytest.approx(np.nanstd(small))
    with warnings.catch_warnings():               # numpy's all-NaN warning is not part of the promise
        warnings.simplefilter("ignore", RuntimeWarning)
        assert np.isnan(core.residual_rms(np.full((3, 3), np.nan)))


def test_residual_rms_exclude_and_outlier():
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(400, 400))
    x[200:210, 200:210] = 1e3                  # a bright source
    ex = np.zeros(x.shape, bool)
    ex[195:215, 195:215] = True
    assert core.residual_rms(x, exclude=ex) == pytest.approx(1.0, rel=0.02)
    # the clip removes the source without the aperture too
    assert core.residual_rms(x) == pytest.approx(1.0, rel=0.02)


# ----------------------------------------------------------------------------- core._noise_stokes

def test_noise_stokes_feeds_and_single_pol():
    assert core._noise_stokes([[9, 10, 11, 12]]) == "Q"
    assert core._noise_stokes([[9, 12], np.array([12, 9])]) == "Q"
    assert core._noise_stokes([[5, 8]]) == "V"
    assert core._noise_stokes([]) is None
    assert core._noise_stokes([[9]]) is None                  # single polarisation: no difference image
    assert core._noise_stokes([[9, 12], [5, 8]]) is None      # mixed feeds
    assert core._noise_stokes([[9, 12], [9]]) is None         # one setup without the pair


# ----------------------------------------------------------------------------- core._jsonable / _scalars

def test_jsonable_numpy_paths_tuples():
    obj = {1: np.int64(3), "f": np.float32(0.5), "a": np.arange(3), "p": Path("/a/b"),
           "t": (np.int32(1), [np.float64(2.0)]), "n": None, "s": "x"}
    out = core._jsonable(obj)
    assert out == {"1": 3, "f": 0.5, "a": [0, 1, 2], "p": "/a/b", "t": [1, [2.0]], "n": None, "s": "x"}
    assert type(out["1"]) is int and type(out["f"]) is float
    json.dumps(out)


def test_jsonable_numpy_bool_is_plain_bool():
    out = core._jsonable({"flag": np.bool_(True)})
    assert type(out["flag"]) is bool
    assert json.dumps(out) == '{"flag": true}'


def test_scalars_filters_non_scalars():
    rec = {"a": 1, "b": "x", "c": [1, 2], "d": {"e": 1}, "f": None, "g": np.float64(1.5), "h": True}
    assert core._scalars(rec) == {"a": 1, "b": "x", "f": None, "g": 1.5, "h": True}
    assert core._scalars(None) == {} and core._scalars([1, 2]) == {}


def test_scalars_keeps_numpy_bool():
    assert core._scalars({"ok": np.bool_(False)}) == {"ok": False}


# ----------------------------------------------------------------------------- perant.fisher_snr

def test_fisher_snr_two_antennas_analytic():
    # one baseline of information I: phase difference variance 1/I; grounded on the refant the other antenna has
    # 1/sqrt(C) = sqrt(I), the refant itself C = 0 -> inf; about the mean of two antennas var = 1/(4 I) each
    I = 9.0
    Iab = np.zeros((1, 2, 2))
    Iab[0, 0, 1] = Iab[0, 1, 0] = I
    rowsum = Iab.sum(axis=2)
    fref, fw = pa.fisher_snr(Iab, rowsum, rowsum > 0, refant=0)
    assert np.isinf(fref[0, 0]) and fref[0, 1] == pytest.approx(math.sqrt(I))
    assert fw[0, 0] == pytest.approx(2.0 * math.sqrt(I)) and fw[0, 1] == pytest.approx(2.0 * math.sqrt(I))
    # refant None: grounded on the best-connected antenna (here a tie, the first)
    fref2, fw2 = pa.fisher_snr(Iab, rowsum, rowsum > 0, refant=None)
    assert np.allclose(fw2, fw) and np.isinf(fref2[0, 0])


def test_fisher_snr_empty_units_and_absent_refant():
    fref, fw = pa.fisher_snr(np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros((0, 3), bool), refant=0)
    assert fref.shape == (0, 3) and fw.shape == (0, 3)
    # refant 2 has no data in the unit: grounded on antenna 0 (largest row sum)
    Iab = np.zeros((1, 3, 3))
    Iab[0, 0, 1] = Iab[0, 1, 0] = 4.0
    rowsum = Iab.sum(axis=2)
    fref, _ = pa.fisher_snr(Iab, rowsum, rowsum > 0, refant=2)
    assert np.isinf(fref[0, 0]) and fref[0, 1] == pytest.approx(2.0)
    assert np.isfinite(fref[0, 2]) and fref[0, 2] < 1e-3      # absent antenna: tiny diagonal, no information


# ----------------------------------------------------------------------------- mlphase.table_columns / casa_snr_summary

def test_table_columns_placeholders_snr_and_paramerr():
    j = np.array([0, 0, 1, 1, 1])
    ok = np.array([True, True, False, True, True])
    ant = np.array([0, 1, 0, 1, 0])
    valid = np.array([[True, False], [True, True]])
    good = np.array([[True, False], [False, True]])
    ph = np.array([[0.3, 0.1], [0.2, 0.4]])
    snr_col = np.array([[np.nan, 5.0], [3.0, 4.0]])
    col = ml.table_columns(j, ok, ant, ph, good, valid, snr_col, (2, 1, 5))
    assert col["CPARAM"].shape == (2, 1, 5) and col["FLAG"].dtype == bool
    assert col["solution"].tolist() == [True, False, False, True, True]
    # row 0: a solution with a non-finite statistic -> SNR -1, PARAMERR 1/max(-1, 1e-6)
    assert np.all(col["SNR"][..., 0] == -1.0) and np.all(col["PARAMERR"][..., 0] == pytest.approx(1e6))
    assert np.allclose(col["CPARAM"][..., 0], np.exp(0.3j)) and not col["FLAG"][..., 0].any()
    # rows 1 (antenna without a valid solution) and 2 (unmatched row): CASA's placeholder
    for r in (1, 2):
        assert np.all(col["CPARAM"][..., r] == 1.0) and np.all(col["SNR"][..., r] == 0.0)
        assert np.all(col["PARAMERR"][..., r] == 0.0) and col["FLAG"][..., r].all()
    # row 3: good solution; row 4: valid but gated -> flagged, phase still written
    assert np.allclose(col["PARAMERR"][..., 3], 0.25) and not col["FLAG"][..., 3].any()
    assert col["FLAG"][..., 4].all() and np.allclose(col["CPARAM"][..., 4], np.exp(0.2j))
    assert np.all(col["SNR"][..., 4] == 3.0)


def test_casa_snr_summary_empty_and_rules():
    out = ml.casa_snr_summary([])
    assert out["median"] is None and out["n"] == 0 and out["median_skeleton"] is None
    assert out["n_skeleton"] == 0 and out["per_observation"] == {}
    snr = np.array([[[3.0, 0.0, np.nan, 5.0]]])
    sk = np.zeros((1, 1, 4), bool)
    fin = np.array([[[False, False, False, True]]])
    out = ml.casa_snr_summary([(snr, sk, fin, np.array([0, 0, 1, 1]), np.array([0, 1, 2, 3]))])
    # applied: unflagged in both, finite and positive -> only 3.0
    assert out["median"] == 3.0 and out["n"] == 1
    # skeleton: every unflagged finite positive entry -> 3 and 5
    assert out["median_skeleton"] == 4.0 and out["n_skeleton"] == 2
    assert out["per_observation"]["0"] == {"median": 3.0, "n": 1, "n_ant": 1}
    assert out["per_observation"]["1"] == {"median": None, "n": 0, "n_ant": 0}


def test_flagged_solution_fractions_empty_table():
    assert core.flagged_solution_fractions([], [], np.zeros((1, 1, 0), bool)) == []


# ----------------------------------------------------------------------------- core.spectral_cover_increment / axis_problems

def test_spectral_cover_increment_sign_and_cover():
    assert core._DOPPLER_TOLERANCE == 2.0e-4
    # already covering: None
    assert core.spectral_cover_increment(230e9, 4e9, 229e9, 231e9) is None
    # descending spw: the increment keeps the negative sign and covers both widened edges
    new = core.spectral_cover_increment(230e9, -1e9, 229e9, 231.5e9, rtol=0.0)
    assert new == pytest.approx(-3e9)
    new = core.spectral_cover_increment(230e9, -1e9, 229e9, 231.5e9)
    assert new < 0
    assert 230e9 - abs(new) / 2 <= 229e9 * (1 - 2e-4) and 230e9 + abs(new) / 2 >= 231.5e9 * (1 + 2e-4)
    # a zero increment is returned positive
    assert core.spectral_cover_increment(230e9, 0.0, 229e9, 231e9, rtol=0.0) == pytest.approx(2e9)


def test_axis_problems_invalid_axis_and_missing_edges():
    assert len(core.axis_problems(float("nan"), 0.0, 229e9, 231e9)) == 2
    assert len(core.axis_problems(-1.0, 1e9, 229e9, 231e9)) == 1
    assert len(core.axis_problems(230e9, float("inf"), 229e9, 231e9)) == 1
    # without the data's edges only the axis itself is judged
    assert core.axis_problems(230e9, 1e9, None, 231e9) == []
    assert core.axis_problems(230e9, 1e9, 229e9, None) == []


def test_axis_problems_cover_tolerance_and_negative_width():
    # the single channel [229, 231] GHz covers the data; a negative width counts by its size
    assert core.axis_problems(230e9, 2e9, 229e9, 231e9) == []
    assert core.axis_problems(230e9, -2e9, 229e9, 231e9) == []
    # an edge short by less than the tolerance (2e-4 x 231 GHz = 46.2 MHz) passes, by more fails
    assert core.axis_problems(230e9, 2e9 - 2 * 40e6, 229e9, 231e9) == []
    assert core.axis_problems(230e9, 2e9 - 2 * 50e6, 229e9, 231e9) != []


def test_axis_problems_exact_with_reffreq_far_edge():
    # docstring: data 216-234 GHz with reffreq 218 GHz -> axis 218 +- 16 GHz
    assert core.axis_problems(218e9, 32e9, 216e9, 234e9, exact=True, reffreq_hz=218e9) == []
    assert core.axis_problems(218e9, 30e9, 216e9, 234e9, exact=True, reffreq_hz=218e9) != []
    # exact without reffreq: the axis is the data's range, two-sided
    assert core.axis_problems(225e9, 18e9, 216e9, 234e9, exact=True) == []
    assert core.axis_problems(225e9, 20e9, 216e9, 234e9, exact=True) != []
    # the meaningless CASA 6.5.1 axis (crval 62 GHz, width 343 GHz: -109.5 to 233.5 GHz) covers data up to
    # 233.5 GHz but fails the exact test
    assert core.axis_problems(62e9, 343e9, 216e9, 232e9) == []
    assert core.axis_problems(62e9, 343e9, 216e9, 232e9, exact=True) != []
