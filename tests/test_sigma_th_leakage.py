"""
sigma_th with the Stokes I leakage removed (``ajisai.core.leakage_corrected_noise``; no CASA needed).

A difference of the amplitude scales of the two parallel hands puts a copy of the Stokes I dirty image, with its
sidelobes, into the signal-free difference image ``(XX - YY)/2``. In an observational example, the copy was 0.107 of I and
the MAD of Q 2.33 mJy/beam against about 1.4-1.5 mJy/beam of thermal noise, so the default CLEAN to 3 sigma_th stopped
near 5 times the noise. sigma_th is the MAD-based std of ``Q - a_hat I`` (a_hat fitted where the source dominates) scaled to the noise
of I using the gain-scale end of the band, capped at the MAD of Q.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from astropy.io import fits

from ajisai import ImagingConfig
from ajisai.core import NOISE_LEAKAGE_RULES, leakage_corrected_noise
from tests.test_selfcal_bookkeeping import _pipeline

SIGMA = 1.5e-3            # thermal noise of I and of Q (Jy/beam)


def _sky(n=256, seed=1):
    """A dirty image without noise whose sidelobes fill the whole image: a bright compact source plus a smooth
    random field of about 10 times the noise far from the source. In one observational example, the Stokes I
    dirty image measured 15.7 mJy/beam there, or 10.6 times the noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n]
    src = 0.35 * np.exp(-0.5 * ((xx - n / 2) ** 2 + (yy - n / 2) ** 2) / 3.0 ** 2)
    k = np.fft.fftfreq(n)
    kk = np.hypot(*np.meshgrid(k, k))
    field = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * np.exp(-0.5 * (kk / 0.03) ** 2)))
    field *= 10.0 * SIGMA / field.std()
    return src + field


def _images(a, n=256, seed=2, sky=None):
    """(Q, I) dirty images of hands with amplitude scales 1 + a and 1 - a: I = sky + n_I, Q = a sky + n_Q, n_I and n_Q
    independent with std SIGMA."""
    rng = np.random.default_rng(seed)
    s = _sky(n) if sky is None else sky
    return a * s + rng.normal(0.0, SIGMA, s.shape), s + rng.normal(0.0, SIGMA, s.shape)


def _band(a):
    """The factor between the two ends of the band, (1 + a^2)/(1 - a^2)."""
    return (1.0 + a * a) / (1.0 - a * a)


def _gain_images(a, n=256, seed=2, sigma_x=SIGMA, sigma_y=SIGMA, sky=None):
    """(Q, I, true noise of I) for hands whose gains differ: XX = (1 + a)(sky + n_X), YY = (1 - a)(sky + n_Y), so the
    gains scale the noise too and the noise of I and Q is correlated (2a/(1 + a^2) for equal hand noise). With
    sigma_x != sigma_y the hands' system temperatures differ as well."""
    rng = np.random.default_rng(seed)
    s = _sky(n) if sky is None else sky
    nx, ny = rng.normal(0.0, sigma_x, s.shape), rng.normal(0.0, sigma_y, s.shape)
    xx, yy = (1.0 + a) * (s + nx), (1.0 - a) * (s + ny)
    true = 0.5 * math.sqrt((1.0 + a) ** 2 * sigma_x ** 2 + (1.0 - a) ** 2 * sigma_y ** 2)
    return (xx - yy) / 2.0, (xx + yy) / 2.0, true


@pytest.mark.parametrize("a", [0.0, 0.02, 0.107, -0.2, 0.4])
def test_a_copy_of_the_signal_only_gives_a_value_inside_the_band_and_never_below_the_noise(a):
    """Independent equal noise per hand, the difference in the signal only: the true noise is the equal-noise end
    d/sqrt(1 + a^2); the value is the gain-scale end, (1 + a^2)/(1 - a^2) above it (the safe side), never above the
    raw MAD."""
    q, i = _images(a)
    r = leakage_corrected_noise(q, i)
    assert r["measured"] and r["fallback_reason"] is None and r["n_fit_pix"] >= 50
    assert r["corrected_equal_noise_jy_beam"] == pytest.approx(SIGMA, rel=0.03)
    assert r["corrected_gain_scale_jy_beam"] == pytest.approx(r["corrected_equal_noise_jy_beam"] * _band(r["a_hat"]),
                                                              rel=1e-9)
    assert r["value_jy_beam"] == min(r["raw_jy_beam"], r["corrected_gain_scale_jy_beam"])
    assert r["value_jy_beam"] >= 0.97 * SIGMA                      # not below the noise
    # fitted on the ~90 pixels where |I| > 5 x its MAD: scatter about 1e-3; an error da adds only da x the I
    # sidelobes (0.004 x 10 sigma) in quadrature to the noise, 0.08 % of it
    assert r["a_hat"] == pytest.approx(a, abs=4e-3)
    assert 0.0 <= r["explained_fraction"] <= 1.0
    from astropy.stats import mad_std
    assert r["raw_jy_beam"] == pytest.approx(float(mad_std(q)), rel=1e-12)
    if abs(a) >= 0.1:
        assert r["raw_jy_beam"] > 1.3 * SIGMA and r["applied"]     # the copy of I inflates the raw value


@pytest.mark.parametrize("a", [0.107, -0.2, 0.4])
def test_a_difference_of_the_hands_gains_gives_the_noise_of_i(a):
    """Unequal gains correlate the noise of I and Q. The equal-noise estimate is low by 2.3 % at
    a = 0.107 and 28 % at a = 0.4. The gain-scale estimate gives the noise of I."""
    q, i, true = _gain_images(a)
    r = leakage_corrected_noise(q, i)
    assert r["measured"] and r["applied"]
    assert r["value_jy_beam"] == pytest.approx(true, rel=0.03)
    assert r["corrected_equal_noise_jy_beam"] < r["value_jy_beam"]


@pytest.mark.parametrize("ratio", [1.11, 1.24])
def test_unequal_hand_noise_without_a_source_is_not_taken_for_a_copy(ratio):
    """With equal gains, unequal system temperatures and no source, fitting every pixel can infer a
    spurious leakage of 0.10–0.21. No pixel has |I| > 5 times its MAD here, so the estimator keeps the raw MAD."""
    rng = np.random.default_rng(4)
    sy = SIGMA * math.sqrt(2.0 / (1.0 + ratio ** 2))
    nx, ny = rng.normal(0.0, ratio * sy, (256, 256)), rng.normal(0.0, sy, (256, 256))
    q, i = (nx - ny) / 2.0, (nx + ny) / 2.0
    r = leakage_corrected_noise(q, i)
    assert not r["measured"] and not r["applied"] and r["few_source_pixels"]
    assert r["value_jy_beam"] == r["raw_jy_beam"] and r["a_hat"] is None
    assert "cannot be measured" in r["fallback_reason"]


def test_unequal_hand_noise_with_a_source_and_a_copy_stays_on_the_safe_side():
    """Gains 1.107/0.893 and system temperatures 1.24 apart: the value is within the band and not below the noise
    of I by more than the band's width."""
    q, i, true = _gain_images(0.107, sigma_x=1.24 * SIGMA, sigma_y=SIGMA)
    r = leakage_corrected_noise(q, i)
    assert r["measured"] and r["applied"]
    assert r["value_jy_beam"] >= 0.97 * true
    assert r["value_jy_beam"] <= 1.06 * true


def test_without_leakage_the_value_is_the_raw_mad():
    """Two observational examples had fitted leakage coefficients of 0.0037 and 0.0024."""
    q, i = _images(0.0, seed=5)
    r = leakage_corrected_noise(q, i)
    assert abs(r["a_hat"]) < 2e-3
    assert r["value_jy_beam"] == pytest.approx(r["raw_jy_beam"], rel=0.01)
    assert r["value_jy_beam"] <= r["raw_jy_beam"]


def test_leakage_correction_with_bright_sidelobes():
    """a = 0.107 and I sidelobes 10 times the noise: the raw MAD is sqrt(1 + (0.107 x 10)^2) = 1.46 times the noise
    (2.33 against 1.48 in one observational example). The value is the noise times at most (1 + a^2)/(1 - a^2) = 1.023."""
    q, i = _images(0.107)
    r = leakage_corrected_noise(q, i)
    expected_raw = SIGMA * math.sqrt(1.0 + (0.107 * 10.0) ** 2)
    assert r["raw_jy_beam"] == pytest.approx(expected_raw, rel=0.06)
    assert SIGMA * 0.97 <= r["value_jy_beam"] <= SIGMA * _band(0.107) * 1.03


def test_pixels_without_data_are_left_out():
    q, i = _images(0.107)
    q[:20] = np.nan                       # outside the primary-beam cut
    i[:, :10] = np.nan
    r = leakage_corrected_noise(q, i)
    assert r["applied"] and r["n_pix"] == int((np.isfinite(q) & np.isfinite(i)).sum())
    assert r["corrected_equal_noise_jy_beam"] == pytest.approx(SIGMA, rel=0.03)


def test_the_rules():
    assert NOISE_LEAKAGE_RULES == ("subtract_i", "none") and ImagingConfig().noise_leakage == "subtract_i"


KEYS = {"value_jy_beam", "applied", "measured", "raw_jy_beam", "a_hat", "explained_fraction", "corrected_jy_beam",
        "corrected_equal_noise_jy_beam", "corrected_gain_scale_jy_beam", "n_pix", "n_fit_pix", "source_nsigma",
        "few_source_pixels", "fallback_reason"}


def test_without_an_i_image_the_raw_mad_is_used_and_said_so():
    q, _ = _images(0.107)
    r = leakage_corrected_noise(q, None)
    assert set(r) == KEYS
    assert not r["applied"] and not r["measured"] and r["value_jy_beam"] == r["raw_jy_beam"]
    assert r["a_hat"] is None and r["corrected_jy_beam"] is None
    assert "no Stokes I" in r["fallback_reason"]


def test_an_i_image_on_another_grid_is_not_used():
    q, i = _images(0.107)
    r = leakage_corrected_noise(q, i[:128])
    assert set(r) == KEYS
    assert not r["applied"] and r["value_jy_beam"] == r["raw_jy_beam"]
    assert "grid" in r["fallback_reason"]


@pytest.mark.parametrize("i, words", [(np.zeros((64, 64)), "cannot be measured"),
                                      (np.full((64, 64), np.nan), "no pixel finite")])
def test_an_unusable_i_image_falls_back_to_the_raw_mad(i, words):
    q = np.random.default_rng(3).normal(0.0, SIGMA, (64, 64))
    r = leakage_corrected_noise(q, i)
    assert set(r) == KEYS
    assert not r["applied"] and r["value_jy_beam"] == r["raw_jy_beam"]
    assert r["raw_jy_beam"] == pytest.approx(SIGMA, rel=0.05)
    assert words in r["fallback_reason"]


# ---------------------------------------------------------------------------
# AJISAI._measure_noise with the CASA calls replaced
# ---------------------------------------------------------------------------
def _write_fits(path, data, crval=(165.0, -34.7)):
    h = fits.Header()
    h["CTYPE1"], h["CTYPE2"] = "RA---SIN", "DEC--SIN"
    h["CRPIX1"], h["CRPIX2"] = data.shape[1] / 2 + 1, data.shape[0] / 2 + 1
    h["CRVAL1"], h["CRVAL2"] = crval
    h["CDELT1"], h["CDELT2"] = -0.05 / 3600, 0.05 / 3600
    h["BMAJ"], h["BMIN"], h["BPA"] = 0.25 / 3600, 0.25 / 3600, 0.0
    fits.PrimaryHDU(data=data.astype(np.float32), header=h).writeto(str(path), overwrite=True)


def _noise_run(tmp_path, monkeypatch, a=0.107, imaging=None, shifted=False, crval_i=(165.0, -34.7)):
    aj, tasks, events, vis = _pipeline(tmp_path, monkeypatch, imaging=imaging)
    interm = aj.workdir / "intermediate"
    q, i = _images(a)
    _write_fits(interm / "noise_Q.fits", q)
    _write_fits(interm / ("noise_I.fits" if shifted else "dirty.fits"), i, crval=crval_i)
    if shifted:
        (interm / "noise_I.image").mkdir()
        aj._derived["dirty_image_of"] = ("pre_shift.ms", "0")
    else:
        aj._derived["dirty_image_of"] = (vis, "0")
    aj._derived["noise_stokes"] = "Q"
    tcleans = []
    aj._tclean = lambda vis, imagename, **kw: tcleans.append((str(imagename), kw.get("stokes"))) or 1
    aj._export_and_stats = lambda base, nterms, fits_path, rms_method=None: aj.compute_image_stats(
        str(fits_path), rms_method=rms_method)
    return aj, tasks, tcleans, q, i


def test_measure_noise_removes_the_i_copy_and_records_it(tmp_path, monkeypatch):
    aj, tasks, tcleans, q, i = _noise_run(tmp_path, monkeypatch)
    with _no_warning():
        aj._measure_noise()
    rec = aj.justification["derived"]["sigma_th"]
    leak = rec["leakage"]
    assert leak["rule"] == "subtract_i" and leak["applied"]
    assert aj._derived["sigma_th"] == rec["value_jy_beam"] == leak["corrected_jy_beam"] == leak["value_jy_beam"]
    assert SIGMA * 0.97 <= rec["value_jy_beam"] <= SIGMA * (1.0 + 0.107 ** 2) / (1.0 - 0.107 ** 2) * 1.03
    assert leak["raw_jy_beam"] == pytest.approx(rec["rms_info"]["rms"]) and leak["raw_jy_beam"] > 1.3 * SIGMA
    assert leak["a_hat"] == pytest.approx(0.107, abs=4e-3) and 0.5 < leak["explained_fraction"] < 1.0
    assert leak["i_image"].endswith("dirty.image") and leak["fallback_reason"] is None
    assert rec["stokes"] == "Q" and "removed" in rec["reason"]
    assert tcleans == [(str(aj.workdir / "intermediate" / "noise_Q"), "Q")]      # no extra image
    assert tasks.named("exportfits") == []                                    # dirty.fits read as it is


def test_measure_noise_with_the_rule_none_keeps_the_raw_mad(tmp_path, monkeypatch):
    aj, tasks, tcleans, q, i = _noise_run(tmp_path, monkeypatch, imaging=ImagingConfig(noise_leakage="none"))
    aj._measure_noise()
    rec = aj.justification["derived"]["sigma_th"]
    assert not rec["leakage"]["applied"] and rec["leakage"]["rule"] == "none"
    assert aj._derived["sigma_th"] == rec["value_jy_beam"] == rec["leakage"]["raw_jy_beam"]
    assert rec["value_jy_beam"] > 1.3 * SIGMA
    assert rec["leakage"]["a_hat"] is None and rec["leakage"]["measured"] is False


def test_measure_noise_after_a_phase_shift_makes_the_i_image_of_the_shifted_ms(tmp_path, monkeypatch):
    aj, tasks, tcleans, q, i = _noise_run(tmp_path, monkeypatch, shifted=True)
    aj._measure_noise()
    interm = aj.workdir / "intermediate"
    assert tcleans == [(str(interm / "noise_Q"), "Q"), (str(interm / "noise_I"), "I")]
    assert [kw["imagename"] for kw in tasks.named("exportfits")] == [str(interm / "noise_I.image")]
    leak = aj.justification["derived"]["sigma_th"]["leakage"]
    assert leak["applied"] and leak["i_image"].endswith("noise_I.image")
    assert SIGMA * 0.97 <= aj._derived["sigma_th"] <= SIGMA * 1.06


def test_measure_noise_falls_back_when_the_i_image_is_on_another_grid(tmp_path, monkeypatch):
    aj, tasks, tcleans, q, i = _noise_run(tmp_path, monkeypatch, crval_i=(165.001, -34.7))
    with pytest.warns(UserWarning, match="leakage is not removed"):
        aj._measure_noise()
    rec = aj.justification["derived"]["sigma_th"]
    leak = rec["leakage"]
    assert not leak["applied"] and "CRVAL1" in leak["fallback_reason"]
    assert aj._derived["sigma_th"] == rec["value_jy_beam"] == leak["raw_jy_beam"] == leak["value_jy_beam"]


def test_measure_noise_falls_back_without_the_i_image(tmp_path, monkeypatch):
    aj, tasks, tcleans, q, i = _noise_run(tmp_path, monkeypatch)
    (aj.workdir / "intermediate" / "dirty.fits").unlink()           # and no dirty.image to export it from
    with pytest.warns(UserWarning, match="leakage is not removed"):
        aj._measure_noise()
    leak = aj.justification["derived"]["sigma_th"]["leakage"]
    assert not leak["applied"] and "no Stokes I dirty image" in leak["fallback_reason"]
    assert aj._derived["sigma_th"] == leak["raw_jy_beam"]


RECORD_KEYS = KEYS | {"rule", "i_image"}


def test_measure_noise_records_every_key_in_every_branch(tmp_path, monkeypatch):
    """The leakage record has the same keys whatever the branch (null where nothing was
    measured), as docs/outputs.md lists them."""
    seen = {}
    for name, kw in (("subtract_i", {}), ("none", {"imaging": ImagingConfig(noise_leakage="none")}),
                     ("other_grid", {"crval_i": (165.001, -34.7)})):
        (tmp_path / name).mkdir()
        aj, tasks, tcleans, q, i = _noise_run(tmp_path / name, monkeypatch, **kw)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            aj._measure_noise()
        seen[name] = aj.justification["derived"]["sigma_th"]["leakage"]
    (tmp_path / "no_pair").mkdir()
    aj, tasks, events, vis = _pipeline(tmp_path / "no_pair", monkeypatch)
    aj._derived["noise_stokes"] = None
    aj._derived["dirty_rms"] = 2.0e-3
    aj._measure_noise()
    seen["no_pair"] = aj.justification["derived"]["sigma_th"]["leakage"]
    for name, leak in seen.items():
        assert RECORD_KEYS <= set(leak), (name, sorted(RECORD_KEYS - set(leak)))
    assert seen["no_pair"]["value_jy_beam"] == 2.0e-3 and seen["no_pair"]["raw_jy_beam"] is None
    assert seen["no_pair"]["measured"] is False and seen["no_pair"]["a_hat"] is None


def test_measure_noise_on_circular_hands_uses_stokes_v(tmp_path, monkeypatch):
    """(RR - LL)/2 holds the same copy of I when the hands' scales differ; the rule is the same."""
    aj, tasks, tcleans, q, i = _noise_run(tmp_path, monkeypatch)
    interm = aj.workdir / "intermediate"
    (interm / "noise_Q.fits").rename(interm / "noise_V.fits")
    aj._derived["noise_stokes"] = "V"
    with _no_warning():
        aj._measure_noise()
    rec = aj.justification["derived"]["sigma_th"]
    assert rec["stokes"] == "V" and "(RR-LL)/2" in rec["reason"] and rec["leakage"]["applied"]
    assert SIGMA * 0.97 <= rec["value_jy_beam"] <= SIGMA * 1.06
    assert tcleans == [(str(interm / "noise_V"), "V")]


def test_measure_noise_falls_back_when_the_i_image_cannot_be_made(tmp_path, monkeypatch):
    """After a phase shift the Stokes I dirty image is made for the noise; a tclean error leaves the raw MAD, with
    the error in the reason and a warning."""
    aj, tasks, tcleans, q, i = _noise_run(tmp_path, monkeypatch, shifted=True)

    def _tclean(vis, imagename, **kw):
        if kw.get("stokes") == "I":
            raise RuntimeError("tclean failed")
        return 1
    aj._tclean = _tclean
    with pytest.warns(UserWarning, match="leakage is not removed"):
        aj._measure_noise()
    leak = aj.justification["derived"]["sigma_th"]["leakage"]
    assert not leak["applied"] and "could not be made (tclean failed)" in leak["fallback_reason"]
    assert aj._derived["sigma_th"] == leak["raw_jy_beam"] == leak["value_jy_beam"]


class _no_warning:
    """No warning at all inside the block."""

    def __enter__(self):
        import warnings
        self._cm = warnings.catch_warnings(record=True)
        self.w = self._cm.__enter__()
        warnings.simplefilter("always")
        return self

    def __exit__(self, *exc):
        self._cm.__exit__(*exc)
        assert not [str(w.message) for w in self.w], [str(w.message) for w in self.w]
        return False
