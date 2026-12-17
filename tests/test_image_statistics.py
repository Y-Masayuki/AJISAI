"""
Statistics AJISAI takes on its own CASA images (no CASA needed: the image tool is faked).

- The final image's flux bookkeeping leaves
  out the residual's pixels without data: the mosaic gridder writes 0, masked,
  where the primary beam is below pblimit, and those zeros pulled the residual
  rms (sigma, and sigma_F with it) far below the noise.
- The convergence watch's noise floor counts the
  independent beams in the CLEAN mask with the real beam, not with an assumed
  5 pixels per FWHM.
- ``deconvolver="mtmfs"`` with ``nterms=1`` reaches tclean as multiscale, so
  that its products carry the names the readers use.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from ajisai import ImagingConfig, core
from ajisai import convergence as C
from ajisai.core import aperture_flux_terms, beam_area_pix, no_data_to_nan, residual_rms
from tests.test_selfcal_bookkeeping import _pipeline


class _FakeImage:
    """casatools.image() on a dict {path: (pixels, pixel mask)}; mask True = good, as CASA's getmask."""

    def __init__(self, store):
        self.store = store
        self.path = None

    def open(self, path):
        self.path = str(path)

    def getchunk(self, dropdeg=True, getmask=False):
        pixels, good = self.store[self.path]
        return np.array(good if getmask else pixels)

    def close(self):
        self.path = None


class _FakeCasatools:
    def __init__(self, store):
        self.store = store

    def image(self):
        return _FakeImage(self.store)


# ---------------------------------------------------------------------------
# #19: pixels without data in the residual of a mosaic image
# ---------------------------------------------------------------------------
def test_no_data_to_nan_only_masked_exact_zeros():
    pix = np.array([[0.0, 0.0, 1e-5], [-2e-5, 0.0, 3e-5]])
    good = np.array([[False, True, False], [True, False, True]])
    out = no_data_to_nan(pix, good)
    # masked and exactly 0 -> NaN; a good zero and a masked value (standard gridder) are kept
    assert np.isnan(out[0, 0]) and np.isnan(out[1, 1])
    assert out[0, 1] == 0.0 and out[0, 2] == 1e-5 and out[1, 0] == -2e-5 and out[1, 2] == 3e-5
    assert pix[0, 0] == 0.0                                   # the input is not changed
    # a mask of another shape leaves the pixels as they are
    assert np.array_equal(no_data_to_nan(pix, np.zeros((3, 3), bool)), pix)


def test_residual_rms_of_a_mosaic_residual_counts_pixels_with_data_only():
    """44 % of the pixels zero (the mosaic gridder below pblimit): the clipped rms reads 0.63 of the noise when
    the zeros are counted, the noise itself when they are left out."""
    rng = np.random.default_rng(19)
    x = 1e-5 * rng.standard_normal((300, 300))
    good = np.ones(x.shape, bool)
    good[:132, :] = False                                     # 44 % without data
    x[~good] = 0.0
    assert residual_rms(x) == pytest.approx(0.63e-5, rel=0.05)
    assert residual_rms(no_data_to_nan(x, good)) == pytest.approx(1e-5, rel=0.02)


def _mosaic_final_image(n=200, cell=0.05, beam=0.25, sigma=1e-5, r_data=85.0, seed=7):
    """A final image as tclean's mosaic gridder writes it: residual noise sigma inside r_data pixels, 0 and masked
    outside (43 % of the pixels), 1.2 mJy left uncleaned at the centre; a 10 mJy CLEAN component; a Gaussian PSF."""
    rng = np.random.default_rng(seed)
    c = n // 2
    xx, yy = np.indices((n, n))
    r = np.hypot(xx - c, yy - c)
    s_pix = beam / cell / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    psf = np.exp(-0.5 * (r / s_pix) ** 2)
    residual = sigma * rng.standard_normal((n, n)) + 1.2e-3 * psf
    good = r <= r_data
    residual[~good] = 0.0
    model = np.zeros((n, n))
    model[c, c] = 0.010
    geom = {"bmaj_arcsec": beam, "bmin_arcsec": beam, "cell_arcsec": cell, "refpix": [float(c), float(c)]}
    return model, residual, psf, good, geom


def test_final_flux_terms_leave_out_the_mosaic_gridders_no_data_pixels(tmp_path, monkeypatch):
    aj, tasks, events, vis = _pipeline(tmp_path, monkeypatch)
    model, residual, psf, good, geom = _mosaic_final_image()
    assert 0.40 < 1.0 - good.mean() < 0.46
    base = str(tmp_path / "final_clean")
    ones = np.ones(model.shape, bool)
    store = {base + ".model": (model, ones), base + ".residual": (residual, good), base + ".psf": (psf, ones)}
    monkeypatch.setattr(core, "casatools", _FakeCasatools(store))
    monkeypatch.setattr(core, "_HAS_CASA", True)
    monkeypatch.setattr(core, "_image_beam_cell", lambda path: dict(geom))
    t = aj._final_flux_terms(base, 1)
    # sigma is the noise of the pixels with data (counting the zeros gave about 0.63 of it)
    assert t["residual_rms_jy"] == pytest.approx(1e-5, rel=0.03)
    # the same numbers as the bookkeeping on the residual with its no-data pixels NaN (ASEBI's read_image)
    aperture = aj._final_aperture(base, 1, residual.shape, geom)
    ref = aperture_flux_terms(model, no_data_to_nan(residual, good), psf, aperture, geom["cell_arcsec"],
                              geom["bmaj_arcsec"], geom["bmin_arcsec"])
    for k in ("residual_rms_jy", "sigma_f_jy", "f_unc_jy", "f_model_jy", "omega_r_pix", "aperture_npix"):
        assert t[k] == pytest.approx(ref[k], rel=1e-12), k
    # the aperture sums are those of the zeros-counted residual (a zero adds nothing)
    old = aperture_flux_terms(model, residual, psf, aperture, geom["cell_arcsec"],
                              geom["bmaj_arcsec"], geom["bmin_arcsec"])
    assert t["f_unc_jy"] == pytest.approx(old["f_unc_jy"], rel=1e-12)
    assert t["f_unc_jy"] == pytest.approx(1.2e-3, rel=0.05)
    assert old["residual_rms_jy"] < 0.7 * t["residual_rms_jy"]


def test_final_flux_terms_keep_masked_values_of_the_standard_gridder(tmp_path, monkeypatch):
    """The standard gridder masks below pblimit too but keeps the values there: they stay in the rms."""
    aj, tasks, events, vis = _pipeline(tmp_path, monkeypatch)
    model, residual, psf, good, geom = _mosaic_final_image()
    rng = np.random.default_rng(8)
    residual[~good] = 3e-5 * rng.standard_normal(int((~good).sum()))     # noisier outer pixels, kept
    base = str(tmp_path / "final_clean")
    ones = np.ones(model.shape, bool)
    store = {base + ".model": (model, ones), base + ".residual": (residual, good), base + ".psf": (psf, ones)}
    monkeypatch.setattr(core, "casatools", _FakeCasatools(store))
    monkeypatch.setattr(core, "_HAS_CASA", True)
    monkeypatch.setattr(core, "_image_beam_cell", lambda path: dict(geom))
    t = aj._final_flux_terms(base, 1)
    aperture = aj._final_aperture(base, 1, residual.shape, geom)
    assert t["residual_rms_jy"] == pytest.approx(residual_rms(residual, exclude=aperture), rel=1e-12)


# ---------------------------------------------------------------------------
# #20: independent beams in the CLEAN mask for the watch's noise floor
# ---------------------------------------------------------------------------
def test_stall_floor_counts_beams_with_the_dirty_images_beam(tmp_path, monkeypatch):
    """N = mask pixels / beam volume. A 0.6" x 0.5" beam on 0.05" cells is 136 pixels;
    the previous 5 pixels per FWHM (28.3 pixels) counted 4.8 times as many beams and raised the floor."""
    aj, tasks, events, vis = _pipeline(tmp_path, monkeypatch)       # sigma_th 10 uJy, cell 0.05"
    aj.justification["derived"]["dirty_image"] = {"bmaj_arcsec": 0.6, "bmin_arcsec": 0.5}
    mask = np.zeros((256, 256))
    mask[28:228, 28:228] = 1.0                                       # 40 000 pixels
    monkeypatch.setattr(core, "_read_image_plane", lambda path: mask)
    floor = aj._stall_floor_jy({"imagename": str(tmp_path / "final_clean")})
    rate = aj.cfg.imaging.stall_false_rate
    beam = beam_area_pix(0.6, 0.5, 0.05)
    assert beam == pytest.approx(136.0, rel=0.01)
    assert floor == pytest.approx(C.noise_floor(1e-5, 40000 / beam, rate), rel=1e-12)
    assert floor < C.noise_floor(1e-5, 40000 / (1.1331 * 25.0), rate)
    # without a known beam the 5-pixel estimate remains the fallback
    aj.justification["derived"]["dirty_image"] = {"bmaj_arcsec": None, "bmin_arcsec": None}
    assert aj._stall_beam_pix() == pytest.approx(1.1331 * 25.0)
    # without a mask image yet: one beam
    def no_mask(path):
        raise RuntimeError("no such image")
    monkeypatch.setattr(core, "_read_image_plane", no_mask)
    assert aj._stall_floor_jy({"imagename": "x"}) == pytest.approx(C.noise_floor(1e-5, 1.0, rate))


# ---------------------------------------------------------------------------
# #21: deconvolver="mtmfs" with nterms=1
# ---------------------------------------------------------------------------
def test_mtmfs_with_one_term_reaches_tclean_as_multiscale(tmp_path, monkeypatch):
    aj, tasks, events, vis = _pipeline(
        tmp_path, monkeypatch, imaging=ImagingConfig(deconvolver="mtmfs", reffreq="230GHz"))
    base = str(tmp_path / "clean_iter0")
    nterms = aj._tclean(vis, base, niter=0, threshold_jy=0.0, check=False)
    (kw,) = tasks.named("tclean")
    assert kw["deconvolver"] == "multiscale" and kw["scales"] == [0, 5, 15]
    assert "nterms" not in kw and "reffreq" not in kw
    # the names the readers use are the names multiscale writes
    assert nterms == 1 and core._image_name(base, nterms) == base + ".image"


@pytest.mark.parametrize("kind", ["stationary", "switch", "translation", "tie", "grid", "missing", "single"])
def test_stage_peaks_on_the_same_grid(monkeypatch, tmp_path, kind):
    before = np.zeros((11, 13))
    before[3, 4], before[3, 6] = 4., 2.
    after = before.copy()
    if kind == "stationary":
        after[3, 4] = 3.
    elif kind == "switch":
        after[3, 4], after[3, 6] = 2., 4.
    elif kind == "translation":
        after = np.roll(before, 2, axis=1)
    elif kind == "tie":
        after[3, 6] = 4.
    elif kind == "missing":
        after[3, 4] = np.nan
    elif kind == "single":
        after[3, 4] = 0.

    paths = []
    for name, data in (("before", before), ("after", after)):
        header = core.fits.Header({"CDELT1": -0.001, "CDELT2": 0.001, "CRPIX1": 7., "CRPIX2": 6.,
                                   "CRVAL1": float(kind == "grid" and name == "after"), "CRVAL2": 0.,
                                   "BMAJ": .001, "BMIN": .001, "BPA": 0., "RADESYS": "ICRS",
                                   "CTYPE1": "RA---SIN", "CTYPE2": "DEC--SIN"})
        paths.append(str(tmp_path / (name + ".fits")))
        core.fits.writeto(paths[-1], data, header)
    reads = []
    open_fits = core.fits.open

    def counted(name, *args, **kwargs):
        reads.append(name)
        return open_fits(name, *args, **kwargs)

    monkeypatch.setattr(core.fits, "open", counted)
    first = core.compute_image_stats(paths[0], rms_method="mad", _peak_context={})["peak_tracking"]
    stats = core.compute_image_stats(paths[1], rms_method="mad", _peak_context={"previous": first, "previous_stage": 0})
    # One read for peak and beam and one for the independent RMS pass.
    assert reads == [paths[0], paths[0], paths[1], paths[1]]
    track = stats.pop("peak_tracking")
    rms_info = core.compute_rms(paths[1], method="mad")
    rms = rms_info["rms"]
    peak = float(np.nanmax(after))
    reference = {"peak_jy_beam": peak, "rms_jy_beam": rms,
                 "snr": peak / rms if rms > 0 else np.nan, "dynamic_range": peak / rms if rms > 0 else np.nan,
                 "bmaj_arcsec": .001 * 3600., "bmin_arcsec": .001 * 3600., "bpa_deg": 0.}
    assert stats.pop("rms_info") == rms_info and stats.keys() == reference.keys()
    for key, value in reference.items():
        assert type(stats[key]) is type(value) and np.float64(stats[key]).tobytes() == np.float64(value).tobytes()
    assert stats["peak_jy_beam"].hex() == float(np.nanmax(after)).hex() == track["peak_jy_beam"].hex()
    assert track["previous_xy_pix"] == [4, 3] and track["previous_stage"] == 0
    if kind in ("grid", "missing"):
        assert track["at_previous_jy_beam"] is None
    else:
        assert track["at_previous_jy_beam"] == after[3, 4]
    if kind in ("tie", "grid", "missing", "single"):
        assert track["change"] == "undetermined" and track["reason"]
    else:
        assert track["change"] == kind
    if kind == "tie":
        assert track["tied"]
    if kind in ("switch", "translation"):
        assert track["peak_xy_pix"] == [6, 3]
        assert track["secondary_xy_pix"] == ([4, 3] if kind == "switch" else [8, 3])


def test_peak_reference_on_a_remade_stage(tmp_path, monkeypatch):
    aj, _, _, _ = _pipeline(tmp_path, monkeypatch)
    aj.stages = [{"stage": 0, "image": "a.image", "image_base": "a", "peak_tracking": {"peak_xy_pix": [2, 1]}},
                 {"stage": 1}, {"stage": 2, "image": "b.image", "image_base": "b"}]
    monkeypatch.setattr(aj, "_export_and_stats", lambda *args: dict(aj._peak_context))
    ctx = aj._stage_image_stats("b", 1, "b.fits")
    assert ctx == {"previous_stage": 0, "previous": aj.stages[0]["peak_tracking"]}
    assert aj._peak_context is None
    assert aj.selfcal_summary()["stages"][0]["peak_tracking"] == ctx["previous"]


@pytest.mark.parametrize("gap", [False, True])
def test_uncertain_second_peak_never_promotes_a_weaker_point(gap):
    from ajisai import peaks
    a = np.zeros((7, 9))
    a[3, 1:4] = [4., 2., 2.]
    if gap:
        a[3, 2] = np.nan
    b = a.copy()
    b[3, 1], b[3, 3] = 2., 4.
    a[1, 6] = b[1, 6] = 1.
    header = {"CDELT1": -.001, "CDELT2": .001, "CRVAL1": 0., "CRVAL2": 0.,
              "CTYPE1": "RA---SIN", "CTYPE2": "DEC--SIN", "RADESYS": "ICRS"}
    grid = peaks.fits_grid({"data2d": a, "crpix": (4., 3.), "header": header})
    before = peaks.track(a, 4., grid)
    after = peaks.track(b, 4., grid, before, 0)
    assert before["secondary_xy_pix"] is after["secondary_xy_pix"] is None
    assert after["change"] == "undetermined" and after["reason"]
    assert after["at_previous_jy_beam"] == 2.


@pytest.mark.parametrize("tie", [False, True])
def test_peak_tracking_is_plain_json(tie):
    import json
    from ajisai import peaks
    a = np.zeros((7, 9))
    a[3, 4] = 4.
    a[1, 6] = 1.
    if tie:
        a[5, 2] = 4.
    header = {"CDELT1": -.001, "CDELT2": .001, "CRVAL1": 0., "CRVAL2": 0.,
              "CTYPE1": "RA---SIN", "CTYPE2": "DEC--SIN", "RADESYS": "ICRS"}
    grid = peaks.fits_grid({"data2d": a, "crpix": (4., 3.), "header": header})
    before = peaks.track(a, 4., grid)
    after = peaks.track(a, 4., grid, before, 0)
    assert before["tied"] is tie and type(before["isolated"]) is bool
    json.dumps([before, after])  # no default: every value is a plain Python type
