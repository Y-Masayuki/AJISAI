"""
Pure tests of the imaging rules in ``ajisai.core``.

No CASA is needed: the functions tested here take numbers or numpy arrays.
They pin the product naming (``.image.tt0`` for mtmfs), the deconvolver
choice, the multiscale scale ladder bounded by the mask region, the
signal-free noise image, the post-tclean / post-ft consistency checks, and
the final-image CLEAN-depth stop rule, using reference values from an observation.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from ajisai.core import (
    _cell_to_arcsec,
    _deconvolver_kwargs,
    _disk_fits,
    _image_name,
    _imsize_list,
    _model_images,
    _noise_stokes,
    _relabel_needed,
    _relabel_caveat,
    ALMA_CYCLE3_START_MJD_S,
    aperture_flux_terms,
    final_depth_decision,
    imaging_consistency_problems,
    model_zero_channels,
    multiscale_scales,
    psf_volume_within,
    scale_ladder,
)


# ---------------------------------------------------------------------------
# Product names
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("product, expected", [
    ("image", "b.image"),
    ("model", "b.model"),
    ("residual", "b.residual"),
    ("psf", "b.psf"),
    ("sumwt", "b.sumwt"),
    ("mask", "b.mask"),
])
def test_image_name_single_term(product, expected):
    assert _image_name("b", 1, product) == expected


@pytest.mark.parametrize("product, expected", [
    ("image", "b.image.tt0"),
    ("model", "b.model.tt0"),
    ("residual", "b.residual.tt0"),
    ("psf", "b.psf.tt0"),
    ("sumwt", "b.sumwt.tt0"),
    ("pb", "b.pb.tt0"),
    # products without a Taylor suffix
    ("mask", "b.mask"),
    ("alpha", "b.alpha"),
    ("alpha.error", "b.alpha.error"),
])
def test_image_name_mtmfs(product, expected):
    assert _image_name("b", 2, product) == expected


def test_image_name_default_is_restored_tt0_and_accepts_paths(tmp_path):
    assert _image_name(tmp_path / "clean_sc1", 3) == str(tmp_path / "clean_sc1") + ".image.tt0"
    assert _image_name("b", 2, "image", term=1) == "b.image.tt1"


def test_model_images_one_per_taylor_term():
    assert _model_images("b", 1) == ["b.model"]
    assert _model_images("b", 2) == ["b.model.tt0", "b.model.tt1"]


# ---------------------------------------------------------------------------
# Deconvolver
# ---------------------------------------------------------------------------
def test_mtmfs_when_nterms_above_one_keeps_scales():
    kw = _deconvolver_kwargs("multiscale", 2, [0, 13, 39])
    assert kw == {"deconvolver": "mtmfs", "nterms": 2, "scales": [0, 13, 39]}


def test_mtmfs_from_hogbom_uses_point_scale_only():
    assert _deconvolver_kwargs("hogbom", 2, [0, 5]) == {
        "deconvolver": "mtmfs", "nterms": 2, "scales": [0]}


def test_single_term_multiscale_and_hogbom():
    assert _deconvolver_kwargs("multiscale", 1, [0, 5, 15]) == {
        "deconvolver": "multiscale", "scales": [0, 5, 15]}
    assert _deconvolver_kwargs("hogbom", 1, [0, 5]) == {"deconvolver": "hogbom"}


def test_mtmfs_with_one_term_runs_as_multiscale():
    """CASA's mtmfs writes <base>.image.tt0 even for nterms = 1, while the readers of an nterms = 1 image use
    <base>.image: one Taylor term runs as multiscale with the same scales, whose products carry
    the names the readers use (nterms = 1 images are multiscale)."""
    kw = _deconvolver_kwargs("mtmfs", 1, [0, 5, 15])
    assert kw == {"deconvolver": "multiscale", "scales": [0, 5, 15]}
    assert _deconvolver_kwargs("mtmfs", 1, None) == {"deconvolver": "multiscale", "scales": [0]}
    # more than one term is still mtmfs, with the Taylor-suffixed names
    assert _deconvolver_kwargs("mtmfs", 2, [0, 5])["deconvolver"] == "mtmfs"


# ---------------------------------------------------------------------------
# Cell and imsize parsing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cell, arcsec", [
    ("0.0062arcsec", 0.0062),
    ("6.2mas", 0.0062),
    ('0.1"', 0.1),
    (0.25, 0.25),
    (["0.03arcsec"], 0.03),
    ("0.001deg", 3.6),
])
def test_cell_to_arcsec(cell, arcsec):
    assert _cell_to_arcsec(cell) == pytest.approx(arcsec)


def test_cell_to_arcsec_rejects_garbage():
    with pytest.raises(ValueError):
        _cell_to_arcsec("small")


def test_imsize_list():
    assert _imsize_list(2700) == [2700, 2700]
    assert _imsize_list((4320,)) == [4320, 4320]
    assert _imsize_list((512, 256)) == [512, 256]
    with pytest.raises(ValueError):
        _imsize_list((1, 2, 3))


# ---------------------------------------------------------------------------
# Multiscale scales
# ---------------------------------------------------------------------------
def test_scale_ladder_factor_three_for_fractional_beam():
    """Observational example with a 13.07 px beam and a half-extent near 400 px; scales are 0, 13, 39, 118 and 353 px."""
    assert scale_ladder(13.07, 400.0) == [0, 13, 39, 118, 353]


def test_scale_ladder_no_beam():
    assert scale_ladder(0.0, 100.0) == [0]


def _disk(n, radius):
    yy, xx = np.mgrid[:n, :n]
    c = (n - 1) / 2.0
    return np.hypot(xx - c, yy - c) <= radius


def test_disk_fits_inside_round_region():
    region = _disk(101, 30.0)
    assert _disk_fits(region, 25)
    assert _disk_fits(region, 30)
    assert not _disk_fits(region, 32)
    assert not _disk_fits(np.zeros((10, 10), bool), 1)


def test_multiscale_scales_bounded_by_region_half_size():
    """Round region of radius 30 pix (L = 60): with b = 3 -> 0, 3, 9, 27 (81 > L/2)."""
    scales, reason = multiscale_scales(3.0, _disk(101, 30.0))
    assert scales == [0, 3, 9, 27]
    assert "fits inside the mask region" in reason


def test_multiscale_scales_thin_region_limits_scale():
    """A 9-pixel-wide strip cannot hold a scale of radius 9 even though it is long."""
    region = np.zeros((200, 200), bool)
    region[96:105, 10:190] = True
    scales, _ = multiscale_scales(3.0, region)
    assert scales == [0, 3]


def test_multiscale_scales_without_region_is_legacy_0_1_3_beams():
    scales, reason = multiscale_scales(5.0, None)
    assert scales == [0, 5, 15]
    assert "no mask region" in reason


def test_multiscale_scales_region_smaller_than_beam():
    scales, _ = multiscale_scales(10.0, _disk(41, 4.0))
    assert scales == [0]


# ---------------------------------------------------------------------------
# Signal-free noise image
# ---------------------------------------------------------------------------
def test_noise_stokes_linear_and_circular():
    assert _noise_stokes([[9, 12]]) == "Q"            # XX, YY -> (XX-YY)/2
    assert _noise_stokes([[9, 10, 11, 12]]) == "Q"    # full pol, linear
    assert _noise_stokes([[5, 8]]) == "V"             # RR, LL -> (RR-LL)/2
    assert _noise_stokes([[9, 12], [9, 12]]) == "Q"


def test_noise_stokes_without_parallel_pair():
    assert _noise_stokes([[9]]) is None
    assert _noise_stokes([[9, 12], [9]]) is None      # every setup needs the pair
    assert _noise_stokes([]) is None


# ---------------------------------------------------------------------------
# Post-tclean consistency
# ---------------------------------------------------------------------------
def test_consistency_ok_for_lsrk_image_of_topo_data():
    """CASA 6.5.1 image of a 2-spw simulation: LSRK band 15 MHz below the TOPO data."""
    problems = imaging_consistency_problems(
        ref_freq_hz=231.391025e9, width_hz=3.06231486e9, sumwt=3.5e9,
        data_fmin_hz=229.875e9, data_fmax_hz=232.9375e9)
    assert problems == []


def test_consistency_ok_with_reffreq_off_centre():
    """With reffreq, CASA keeps ref = reffreq and widens the band symmetrically."""
    problems = imaging_consistency_problems(
        ref_freq_hz=230.1e9, width_hz=5.644365807e9, sumwt=1.0e10,
        data_fmin_hz=229.875e9, data_fmax_hz=232.9375e9)
    assert problems == []


def test_consistency_detects_dropped_channels():
    problems = imaging_consistency_problems(
        ref_freq_hz=230.5e9, width_hz=1.0e9, sumwt=1.0,
        data_fmin_hz=229.875e9, data_fmax_hz=232.9375e9)
    assert len(problems) == 1 and "does not cover" in problems[0]


@pytest.mark.parametrize("sumwt", [0.0, -1.0, float("nan")])
def test_consistency_detects_empty_gridding(sumwt):
    problems = imaging_consistency_problems(230e9, 2e9, sumwt, 229.5e9, 230.5e9)
    assert any("sumwt" in p for p in problems)


def test_consistency_detects_bad_frequency_axis():
    problems = imaging_consistency_problems(float("nan"), 2e9, 1.0, 229.5e9, 230.5e9)
    assert any("reference frequency" in p for p in problems)


DATA = (215.9688e9, 233.9375e9)  # TOPO channel edges for the equal-width layout.


def test_axis_without_reffreq_must_be_the_data_range():
    """Use the same axis checks as ASEBI's engines.common.axis_problems."""
    from ajisai.core import axis_problems
    lo, hi = DATA
    # what tclean wrote (LSRK, -14 MHz): passes the exact test
    assert axis_problems(224.9383e9, 17.9676e9, lo, hi, exact=True) == []
    # a narrower axis (half the band dropped) fails both tests
    bad = axis_problems(229.0e9, 10.0e9, lo, hi, exact=True)
    assert any("does not cover" in p for p in bad) and any("without reffreq" in p for p in bad)
    # Invalid axes from CASA 6.5.1 on macOS have crval 0 or cover everything.
    assert "not finite/positive" in axis_problems(0.0, 9.27716e242, lo, hi, exact=True)[0]
    wide = axis_problems(62.4537e9, 342.893e9, lo, hi, exact=True)
    assert len(wide) == 1 and "without reffreq" in wide[0]
    assert axis_problems(62.4537e9, 342.893e9, lo, hi) == []          # the cover test let it through


def test_axis_with_reffreq_sees_the_far_edge_only():
    from ajisai.core import axis_problems
    lo, hi = 216.03e9, 233.94e9
    ref = 218.0e9
    w = 2.0 * max(abs(lo - ref), abs(hi - ref))
    assert axis_problems(ref, w, lo, hi, reffreq_hz=ref, exact=True) == []
    # only the 232-234 GHz spw imaged, reffreq near the dropped side: the same axis; sumwt sees it
    assert axis_problems(ref, 2.0 * (233.94e9 - ref), lo, hi, reffreq_hz=ref, exact=True) == []
    assert axis_problems(ref, 2.0 * (225.0e9 - ref), lo, hi, reffreq_hz=ref, exact=True)
    assert axis_problems(ref, 3.1e231, lo, hi, reffreq_hz=ref, exact=True)
    assert axis_problems(62.45e9, w, lo, hi, reffreq_hz=ref, exact=True)
    # The selected channels account for one third of the gridded weight.
    p = imaging_consistency_problems(218e9, 31.84e9, 10.0, lo, hi, reffreq_hz=218e9,
                                     exact_axis=True, expected_sumwt=30.0)
    assert len(p) == 1 and "0.333333" in p[0]


def test_model_zero_channels():
    absmax = [0.06, 0.0, 0.05, 0.0, float("nan")]
    n_unflagged = [10, 10, 0, 0, 3]
    # channel 1: unflagged data, zero model -> bad; channel 3: all flagged -> ignored;
    # channel 4: non-finite model -> bad
    assert model_zero_channels(absmax, n_unflagged) == [1, 4]
    assert model_zero_channels([0.1, 0.2], [5, 5]) == []


def test_relabel_needed():
    """Frames come from the MEASINFO keywords (codes mapped through TabRefTypes/Codes)."""
    assert _relabel_needed([["J2000", "ICRS"]], [])
    assert not _relabel_needed([["ICRS", "ICRS"]], ["ICRS"])
    assert _relabel_needed([], ["J2000"])
    assert not _relabel_needed([], None)
    assert not _relabel_needed([["ICRS"], ["ICRS"], ["ICRS"]], ["ICRS", "ICRS"])


def test_alma_cycle3_start():
    # 2015-10-01 00:00 UTC = MJD 57296, in seconds (the MS TIME unit)
    assert ALMA_CYCLE3_START_MJD_S == 57296 * 86400.0


def test_relabel_caveat():
    """The label-only relabel is right only for ALMA data observed before Cycle 3."""
    before, after = ALMA_CYCLE3_START_MJD_S - 86400.0, ALMA_CYCLE3_START_MJD_S
    assert _relabel_caveat(["ALMA"], before) is None
    assert _relabel_caveat(["ALMA", "ACA"], before) is None
    msg = _relabel_caveat(["ALMA"], after)
    assert "Cycle 3" in msg and "not ALMA" not in msg
    msg = _relabel_caveat(["EVLA"], before)
    assert "not ALMA" in msg and "2015-10-01" not in msg
    assert "unknown" in _relabel_caveat(["ALMA"], None)
    assert "not ALMA" in _relabel_caveat([], before)


# ---------------------------------------------------------------------------
# Aperture flux of the final image
# ---------------------------------------------------------------------------
def _gauss(n, sigma_pix, amp=1.0):
    yy, xx = np.mgrid[:n, :n]
    c = n // 2
    return amp * np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2 * sigma_pix ** 2))


def test_psf_volume_of_gaussian_is_beam_area():
    sigma = 4.0
    psf = _gauss(129, sigma)
    # Whole volume of a Gaussian = 2 pi sigma^2 pixels.
    assert psf_volume_within(psf, 60.0) == pytest.approx(2 * math.pi * sigma ** 2, rel=1e-6)
    # Within 1 sigma: 2 pi sigma^2 (1 - e^-1/2), up to pixelisation.
    assert psf_volume_within(psf, sigma) == pytest.approx(
        2 * math.pi * sigma ** 2 * (1 - math.exp(-0.5)), rel=0.05)


def test_aperture_flux_terms_recovers_residual_flux():
    """A residual that is 2 mJy of point flux convolved with the PSF gives F_unc = 2 mJy."""
    n, sigma = 129, 3.0
    psf = _gauss(n, sigma)
    model = np.zeros((n, n))
    model[n // 2, n // 2] = 0.010                      # 10 mJy CLEAN component
    residual = 0.002 * psf                             # 2 mJy left uncleaned (Jy/beam)
    aperture = _disk(n, 40.0)
    fwhm_pix = 2.0 * math.sqrt(2.0 * math.log(2.0)) * sigma
    cell = 0.01
    t = aperture_flux_terms(model, residual, psf, aperture, cell,
                            fwhm_pix * cell, fwhm_pix * cell, sigma_jy=1e-5)
    assert t["f_model_jy"] == pytest.approx(0.010)
    assert t["f_unc_jy"] == pytest.approx(0.002, rel=1e-3)
    assert t["f_corr_jy"] == pytest.approx(0.012, rel=1e-4)
    # Gaussian PSF = Gaussian CLEAN beam: no restored-flux bias.
    assert t["omega_clean_pix"] == pytest.approx(t["omega_r_pix"], rel=1e-3)
    assert abs(t["restored_bias_jy"]) < 1e-6
    # sigma_F from the residual's own noise: this residual has none
    # outside the aperture; sigma sqrt(N_pix / Omega_beam) (the formula of many papers) is recorded alongside
    assert t["sigma_f_method"] == "noise_acf" and t["sigma_f_jy"] < 1e-30
    assert t["sigma_f_beam_formula_jy"] == pytest.approx(
        1e-5 * math.sqrt(t["aperture_npix"] / t["omega_clean_pix"]), rel=1e-12)
    assert t["sigma_source"] == "given" and t["residual_rms_jy"] == 1e-5


# Reference flux values for a two-part mask. The disk and ellipse
# cover 49 and 395 pixels. The residual noise is white and gives a sigma_F of 11.70 uJy.
ASEBI_C8 = {
    "F_model": 0.0042, "F_unc": 0.001560785056708188, "F_corr": 0.005760785056708188,
    "omega_R_pix": None, "n_pix": 444.0, "sigma_F": 1.1695883113343142e-05,
    "restored_bias": -0.0004062803662587096, "sigma": 2.0177652568969158e-05,
    "omega_beam": 46.73996396259294,
}
# its parts in ASEBI's order, (n_pix, centre (x, y), Omega_R,k, Omega_clean,k, F_unc,k)
ASEBI_C8_PARTS = [
    (49, [80.0, 40.0], 29.89563290729688, 30.319670353460282, 6.731188537328579e-06),
    (395, [69.8126582278481, 51.21772151898734], 34.59357206709177, 46.67389234957014, 0.0015540538681708593),
]


def _c8_fixed_input():
    """A fixed input for the flux bookkeeping: elliptical PSF (peak 1) with a negative sidelobe
    ring, a residual source plus noise, two CLEAN components and an irregular, off-centre mask
    (an ellipse and a small disk)."""
    n, cell, bmaj, bmin = 128, 0.02, 0.15, 0.11
    yy, xx = np.mgrid[:n, :n].astype(float)
    sx = bmin / cell / (2 * math.sqrt(2 * math.log(2)))
    sy = bmaj / cell / (2 * math.sqrt(2 * math.log(2)))
    r = np.hypot(xx - 64, yy - 64)
    psf = np.exp(-0.5 * (((xx - 64) / sx) ** 2 + ((yy - 64) / sy) ** 2))
    psf -= 0.08 * np.exp(-0.5 * ((r - 12.0) / 2.5) ** 2)
    psf[64, 64] = 1.0
    rng = np.random.default_rng(42)
    residual = (4e-4 * np.exp(-0.5 * (((xx - 70) / 6.0) ** 2 + ((yy - 52) / 4.0) ** 2))
                + 2e-5 * rng.standard_normal((n, n)))
    model = np.zeros((n, n))
    model[50, 72] = 3e-3
    model[55, 66] = 1.2e-3
    u, v = xx - 69.8, yy - 51.3
    ang = math.radians(30.0)
    a = (u * math.cos(ang) + v * math.sin(ang)) / 14.0
    b = (-u * math.sin(ang) + v * math.cos(ang)) / 9.0
    mask = (a ** 2 + b ** 2 <= 1.0) | (np.hypot(xx - 80, yy - 40) <= 4.0)
    return model, residual, psf, mask, cell, bmaj, bmin


def test_aperture_flux_terms_gives_asebis_numbers():
    """Reference flux terms for a fixed two-part mask.

    The reference arrays use [y, x] order. Transposing gives the same image in AJISAI's CASA [x, y] order."""
    model, residual, psf, mask, cell, bmaj, bmin = _c8_fixed_input()
    t = aperture_flux_terms(model.T, residual.T, psf.T, mask.T, cell, bmaj, bmin)
    asebi = {"f_model_jy": ASEBI_C8["F_model"], "f_unc_jy": ASEBI_C8["F_unc"],
             "f_corr_jy": ASEBI_C8["F_corr"], "aperture_npix": ASEBI_C8["n_pix"],
             "sigma_f_jy": ASEBI_C8["sigma_F"], "restored_bias_jy": ASEBI_C8["restored_bias"],
             "residual_rms_jy": ASEBI_C8["sigma"], "omega_clean_pix": ASEBI_C8["omega_beam"]}
    for k, v in asebi.items():
        assert t[k] == pytest.approx(v, rel=1e-12), k
    assert t["omega_r_pix"] is None and t["aperture_centre_pix"] is None      # two parts
    assert len(t["aperture_parts"]) == 2 and t["aperture_warnings"] == []
    for q, (n_pix, centre, omega_r, omega_clean, f_unc) in zip(t["aperture_parts"], ASEBI_C8_PARTS):
        assert q["n_pix"] == n_pix and q["centre_xy_pix"] == pytest.approx(centre, rel=1e-12)
        assert q["omega_r_pix"] == pytest.approx(omega_r, rel=1e-12)
        assert q["omega_clean_pix"] == pytest.approx(omega_clean, rel=1e-12)
        assert q["measured"] and q["f_unc_jy"] == pytest.approx(f_unc, rel=1e-12)
    # ASEBI's arrays given as they are (x and y swapped): the same totals
    tt = aperture_flux_terms(model, residual, psf, mask, cell, bmaj, bmin)
    for k in asebi:
        assert tt[k] == pytest.approx(t[k], rel=1e-12), k


def test_sigma_f_for_observed_residual_noise():
    """Observational example with residual rms 40.89 uJy, 1 690 757 pixels, beam 175.6 px,
    Omega_R 458.6 px: 1.536 mJy (ASEBI), where AJISAI's previous formula gave 2.483 mJy."""
    from ajisai.core import aperture_sigma_f
    sf = aperture_sigma_f(4.089310917109791e-05, 1690757, 175.60688102090526, 458.63056445753966)
    assert sf == pytest.approx(0.0015363794858863106, rel=1e-12)
    old = 4.089310917109791e-05 * math.sqrt(1690757 / 458.63056445753966)
    assert old == pytest.approx(2.483e-3, rel=1e-3)


def test_residual_rms_clips_and_excludes_the_aperture():
    from ajisai.core import residual_rms
    rng = np.random.default_rng(1)
    img = 1e-5 * rng.standard_normal((200, 200))
    img[90:110, 90:110] += 1e-2                       # bright source, excluded by the aperture
    ap = np.zeros(img.shape, bool)
    ap[80:120, 80:120] = True
    assert residual_rms(img, exclude=ap) == pytest.approx(1e-5, rel=0.03)
    img[5, 5] = 1.0                                   # an outlier outside it is clipped
    assert residual_rms(img, exclude=ap) == pytest.approx(1e-5, rel=0.03)


def test_aperture_flux_terms_empty_aperture_raises():
    with pytest.raises(ValueError):
        aperture_flux_terms(np.zeros((5, 5)), np.zeros((5, 5)), _gauss(5, 1.0),
                            np.zeros((5, 5), bool), 0.1, 0.3, 0.3, 1e-5)


# ---------------------------------------------------------------------------
# The final-image CLEAN-depth stop rule
# ---------------------------------------------------------------------------
# Fluxes from one observation in mJy, with sigma_F = 1.54 mJy.
OBSERVED_DEPTH_STEPS = [  # (nsigma, F_model, F_unc)
    (3.0, 215.4, 9.9),
    (2.0, 219.1, 6.6),
    (1.0, 221.9, 4.0),
]


def test_depth_rule_continues_after_3_sigma():
    d = final_depth_decision(215.4e-3, 9.9e-3, 1.54e-3)
    assert d["f_corr_jy"] == pytest.approx(225.3e-3)
    assert d["width_jy"] == pytest.approx(4.62e-3)        # max(3 x 1.54, 1% x 225) mJy
    assert not d["f_unc_within_width"]
    assert d["f_corr_change_jy"] is None
    assert not d["stop"]


def test_depth_rule_stops_at_2_sigma_on_f_corr_change():
    """F_corr changes by 0.4 mJy from 3 to 2 sigma (< 4.6 mJy): stop at 2 sigma."""
    prev = None
    stopped_at = None
    for nsig, f_model, f_unc in OBSERVED_DEPTH_STEPS:
        d = final_depth_decision(f_model * 1e-3, f_unc * 1e-3, 1.54e-3, prev)
        prev = d["f_corr_jy"]
        if d["stop"]:
            stopped_at = nsig
            break
    assert stopped_at == 2.0
    assert d["f_corr_change_within_width"] and not d["f_unc_within_width"]
    assert "changed" in d["reason"]


def test_depth_rule_stops_when_f_unc_within_width():
    d = final_depth_decision(221.9e-3, 4.0e-3, 1.54e-3)  # The 1 sigma step
    assert d["f_unc_within_width"] and d["stop"]


def test_depth_rule_one_percent_floor():
    """For a bright source the 1 % of F_corr dominates 3 sigma_F."""
    d = final_depth_decision(1.0, 0.008, 1e-4)
    assert d["width_jy"] == pytest.approx(0.01008)
    assert d["stop"]


def test_depth_rule_negative_f_unc_uses_absolute_value():
    d = final_depth_decision(0.100, -0.010, 1e-4)
    assert not d["f_unc_within_width"]


def test_restored_bias_for_observed_beam_area_ratio():
    """Omega_R / Omega_clean = 458.6 / 175: restored image over-counts F_unc by 1.62x."""
    ratio = 458.6 / 175.0 - 1.0
    assert ratio == pytest.approx(1.62, abs=0.01)
    assert 6.6 * ratio == pytest.approx(10.7, abs=0.1)     # +11 mJy at 2 sigma


# ---------------------------------------------------------------------------
# Model prediction: the model's spectral range must cover the data (ft)
# ---------------------------------------------------------------------------
def test_spectral_cover_widens_only_when_the_image_misses_a_channel():
    """In one observation, the tclean mfs range began at 219.5245 GHz and the lowest data edge
    (a descending spw) was 219.5046 GHz, so ft wrote no model there. The widened increment keeps
    the reference frequency, keeps the sign, and covers the data plus the LSRK/TOPO margin."""
    from ajisai.core import spectral_cover_increment, _DOPPLER_TOLERANCE
    ref, inc = 226.20413e9, 13.359292e9
    lo, hi = 219.504590e9, 232.862603e9
    new = spectral_cover_increment(ref, inc, lo, hi)
    assert new is not None and new > abs(inc)
    assert ref - new / 2 <= lo * (1 - _DOPPLER_TOLERANCE) + 1.0
    assert ref + new / 2 >= hi * (1 + _DOPPLER_TOLERANCE) - 1.0
    assert spectral_cover_increment(ref, -inc, lo, hi) < 0          # sign of the axis kept
    # an axis that already covers the data with the margin is left alone
    assert spectral_cover_increment(ref, 2.0 * (hi * 1.001 - ref), lo, hi) is None
