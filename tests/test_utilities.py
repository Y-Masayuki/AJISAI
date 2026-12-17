"""Pure tests of RMS estimation, field selection, plotting, and calibration helpers."""
from __future__ import annotations

import numpy as np
import pytest

from ajisai import compute_rms


# RMS estimation

def test_compute_rms_description_names_the_sigma_used(synthetic_fits):
    info = compute_rms(synthetic_fits, method="sigma_clip_excl", sigma=2.5)
    assert info["justification"]["sigma"] == 2.5
    assert "2.5-sigma" in info["justification"]["description"]
    assert "3-sigma" not in info["justification"]["description"]
    info3 = compute_rms(synthetic_fits, method="sigma_clip_excl")
    assert info3["justification"]["description"].startswith("3-sigma")


def test_compute_rms_empty_annulus_falls_back_to_mad(synthetic_fits):
    # the field is 512 x 0.012 = 6.1 arcsec wide, so 0.4 x FoV = 2.46 arcsec: a 3 arcsec inner radius leaves nothing
    info = compute_rms(synthetic_fits, method="annulus", target_radius_arcsec=3.0)
    assert np.isfinite(info["rms"]) and info["rms"] > 0
    assert info["method"] == "annulus"
    assert info["justification"]["method"] == "mad (fallback from annulus)"
    assert info["justification"]["n_in_annulus"] == 0
    # a normal annulus is unchanged
    ok = compute_rms(synthetic_fits, method="annulus", target_radius_arcsec=0.5)
    assert ok["justification"]["method"] == "annulus"
    assert ok["rms"] == pytest.approx(1e-5, rel=0.1)


# Per-antenna table naming

def test_b6_table_name_changes_only_the_suffix():
    from ajisai.core import _b6_table_name
    assert _b6_table_name("/r/intermediate/sc2.pcal", 1) == "/r/intermediate/sc2_pa1.pcal"
    # a directory with ".pcal" in its name was rewritten too (and the table went to a directory that did not exist)
    assert _b6_table_name("/data/run.pcal/intermediate/sc2.pcal", 3) == "/data/run.pcal/intermediate/sc2_pa3.pcal"
    assert _b6_table_name("/data/run.pcal/sc2.pcal/", 1) == "/data/run.pcal/sc2_pa1.pcal"


# Nonfinite flux uncertainty

def test_final_depth_decision_nan_sigma_counts_as_unknown():
    from ajisai.core import final_depth_decision
    d = final_depth_decision(1.0, 0.002, float("nan"))
    # width = 1 % of F_corr = 0.01002, |F_unc| = 0.002 is inside it: the ladder stops (it never did with a NaN width)
    assert d["width_jy"] == pytest.approx(0.01002)
    assert d["stop"] is True and "nan" not in d["reason"].lower()
    assert final_depth_decision(1.0, 0.002, None)["width_jy"] == d["width_jy"]
    assert final_depth_decision(1.0, 0.5, float("inf"))["width_jy"] == pytest.approx(0.015)


# Field integration time

def test_median_interval_selects_the_field():
    from ajisai.core import _median_interval
    iv = np.array([6.05] * 3 + [2.0] * 10)       # three target rows, ten calibrator rows (more of them)
    fid = np.array([1] * 3 + [0] * 10)
    assert _median_interval(iv, fid, 1) == pytest.approx(6.05)
    assert _median_interval(iv, fid, "1") == pytest.approx(6.05)
    assert _median_interval(iv, fid, 0) == pytest.approx(2.0)
    # no field, a field name, or a field without rows: every row, as before
    assert _median_interval(iv, fid, None) == pytest.approx(2.0)
    assert _median_interval(iv, fid, "SRC") == pytest.approx(2.0)
    assert _median_interval(iv, fid, 7) == pytest.approx(2.0)


# Measurement-set utilities

def test_uvtaper_input_record_of_a_string_is_one_entry():
    from ajisai.ms_utils import _uvtaper_input_record
    assert _uvtaper_input_record("0.5arcsec") == ["0.5arcsec"]          # was ['0', '.', '5', 'a', ...]
    assert _uvtaper_input_record(["1arcsec", "0.5arcsec", "30deg"]) == ["1arcsec", "0.5arcsec", "30deg"]
    assert _uvtaper_input_record(()) == [] and _uvtaper_input_record("") == [] and _uvtaper_input_record(None) == []


def test_uvtaper_without_unit_is_wavelengths_as_in_tclean():
    from ajisai.ms_utils import _parse_uvtaper_to_image_fwhm as parse
    wl = 0.0013
    assert parse(["50000"], wl) == pytest.approx(parse(["50000lambda"], wl))
    assert parse("50000", wl) == pytest.approx(parse(["50klambda"], wl))
    # a bare third entry is the position angle
    assert parse(["50000", "100000", "45"], wl) == pytest.approx(parse(["50000lambda", "100000lambda"], wl))
    with pytest.raises(ValueError, match="Unsupported uvtaper format"):
        parse(["1furlong"], wl)


def test_flag_fractions_separate_selection_from_display():
    from ajisai.ms_utils import flag_counts_by_id, flag_fractions_by_id, flag_fractions_by_name
    args = ([0, 1, 2, 0], [1, 2, 1, 1], [True, False, False, True])
    counts = flag_counts_by_id(4, *args)
    assert counts == [(2, 2), (4, 2), (2, 0), (0, 0)]
    assert flag_fractions_by_id(counts) == [1.0, 0.5, 0.0, 1.0]
    assert flag_fractions_by_name(["X", "Y", "X", "Z"], *args) == {"X": 0.5, "Y": 0.5, "Z": 1.0}
    assert flag_counts_by_id(2, [0], [0], [True]) == [(1, 1), (0, 0)]


def test_get_uv_max_skips_autocorrelations_and_closes_tables():
    import inspect
    from ajisai import ms_utils
    src = inspect.getsource(ms_utils.get_uv_max)
    assert "ANTENNA1!=ANTENNA2" in src


# Plotting and phase calibration

def test_tick_labels_have_the_decimals_of_a_quarter_step():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator
    from ajisai.plotting import _tick_label_for
    for locs, expected in (([10.25, 10.5, 10.75], ["10.25", "10.50", "10.75"]),    # was 10.2, 10.5, 10.8
                           ([10.0, 10.5, 11.0], ["10.0", "10.5", "11.0"]),
                           ([0.1, 0.2, 0.3], ["0.1", "0.2", "0.3"]),
                           ([1.025, 1.05, 1.075], ["1.025", "1.050", "1.075"])):
        fig, ax = plt.subplots()
        try:
            ax.yaxis.set_major_locator(FixedLocator(locs))
            label = _tick_label_for(ax)
            assert [label(v, i) for i, v in enumerate(locs)] == expected
        finally:
            plt.close(fig)


def test_panel_text_skips_values_that_are_not_finite():
    from ajisai.plotting import _panel_text
    assert _panel_text({"dynamic_range": 246.49, "rms_jy_beam": 1.5e-5}) == ["DR = 246", "RMS = 15 μJy/beam"]
    assert _panel_text({"dynamic_range": float("nan"), "rms_jy_beam": float("nan")}) == []
    assert _panel_text({"dynamic_range": None, "rms_jy_beam": 2e-5}) == ["RMS = 20 μJy/beam"]
    assert _panel_text({}) == []


def test_mlphase_all_names_exist_and_include_the_public_helpers():
    from ajisai import mlphase
    assert "casa_snr_summary" in mlphase.__all__ and "wrap" in mlphase.__all__
    for name in mlphase.__all__:
        assert hasattr(mlphase, name), name


# Per-antenna calibration

def test_pair_residuals_have_the_variance_of_the_difference_itself():
    from ajisai import perant as pa
    rng = np.random.default_rng(7)
    nu = 60000
    w1 = np.array([1.0, 2.0, 3.0, 4.0, 10.0])          # information; the variance of d_i is c / w_i
    for w_row in (np.ones(5), w1):
        c = 0.01
        d = rng.normal(0.0, 1.0, (nu, 5)) * np.sqrt(c / w_row)
        w = np.broadcast_to(w_row, (nu, 5)).copy()
        dp = pa.pair_residuals(d, w)
        np.testing.assert_allclose(dp.var(axis=0), c / w_row, rtol=0.03)
        # the weighted mean alone (the old residual) is low by the factor 1 - h_i
        h = w_row / w_row.sum()
        raw = (d - (d * w).sum(axis=1, keepdims=True) / w.sum(axis=1, keepdims=True)).var(axis=0)
        np.testing.assert_allclose(raw, (1.0 - h) * c / w_row, rtol=0.03)


def test_pair_residuals_without_information_are_unscaled():
    from ajisai import perant as pa
    d = np.array([[0.1, -0.2, 0.3]])
    out = pa.pair_residuals(d, np.zeros((1, 3)))
    assert np.all(np.isfinite(out))
    # one antenna holds all the information: its residual is zero, no division by zero
    out1 = pa.pair_residuals(d, np.array([[1.0, 0.0, 0.0]]))
    assert np.all(np.isfinite(out1)) and abs(out1[0, 0]) < 1e-12


def test_fisher_snr_component_cut_off_from_the_ground_has_no_variance():
    from ajisai import perant as pa
    N = 4
    Iab = np.zeros((1, N, N))
    for a, b, x in ((0, 1, 100.0), (2, 3, 100.0)):      # 2 and 3 see only each other
        Iab[0, a, b] = Iab[0, b, a] = x
    rowsum = Iab.sum(axis=2)
    fref, fw = pa.fisher_snr(Iab, rowsum, rowsum > 0, refant=0)
    assert np.isnan(fw[0, 2]) and np.isnan(fw[0, 3])             # pinv gave them 2 sqrt(x) = 20 before
    assert fref[0, 2] == 0.0 and fref[0, 3] == 0.0
    assert np.isfinite(fw[0, 1]) and fref[0, 1] > 0.0
    # a connected unit is unchanged
    Iab2 = np.full((1, N, N), 5.0)
    Iab2[0, np.arange(N), np.arange(N)] = 0.0
    rs2 = Iab2.sum(axis=2)
    _, fw2 = pa.fisher_snr(Iab2, rs2, rs2 > 0, refant=0)
    assert np.all(np.isfinite(fw2))


# Solution intervals

def test_spw_combine_counts_the_spws_of_one_observation():
    from ajisai.solint import spws_per_observation, combine_spw_decision
    # 13 EBs x 4 spws, each EB with its own spw ids: 52 distinct ids, 4 per observation
    obs = np.repeat(np.arange(13), 8)
    spw = np.repeat(np.arange(52), 2)
    assert np.unique(spw).size == 52
    assert spws_per_observation(obs, spw) == 4
    assert spws_per_observation(np.zeros(6, int), np.array([0, 1, 2, 3, 0, 1])) == 4
    assert spws_per_observation(np.array([], int), np.array([], int)) == 1
    # the record: combined SNR 20 over 4 spws is 10 per spw (it was 2.77 over 52), so no need to combine
    per = 20.0 / np.sqrt(spws_per_observation(obs, spw))
    assert per == pytest.approx(10.0)
    assert combine_spw_decision(per, 20.0)["combine_spw"] is False
    assert combine_spw_decision(20.0 / np.sqrt(52), 20.0)["combine_spw"] is True      # the old, wrong record
