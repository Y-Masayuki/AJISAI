"""Final-image flux bookkeeping for masks with separate parts.

Placing one dirty beam at the centroid of the whole mask can put it between the parts, where sidelobes can make
Omega_R non-positive. The reference cases cover two-part masks, an arc, one-pixel parts and an unmeasurable part.
The arrays are constructed in [y, x] order and transposed for AJISAI's CASA [x, y] convention.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

from ajisai import core
from ajisai.core import (
    APERTURE_OMEGA_R_MIN_FRAC,
    _mask_parts,
    aperture_flux_terms,
    aperture_sigma_f,
    clipped_std_ratio,
    final_depth_decision,
    residual_rms,
)
from tests.test_image_statistics import _FakeCasatools
from tests.test_selfcal_bookkeeping import _fake_imaging, _pipeline, _with_stages


def psf_sim(n=256, n_ant=40, beam_pix=2.0, seed=1):
    """ASEBI's simulated dirty beam (tests/test_imaging.py): peak 1 at (n/2, n/2), 40 antennas, a 1.5 h track
    (hour angle +-0.2 rad), 5.2-pixel FWHM (beam volume about 30 px); [y, x]."""
    rng = np.random.default_rng(seed)
    r = rng.lognormal(0.0, 0.7, n_ant)
    th = rng.uniform(0, 2 * np.pi, n_ant)
    i, j = np.triu_indices(n_ant, 1)
    bx = r[i] * np.cos(th[i]) - r[j] * np.cos(th[j])
    by = r[i] * np.sin(th[i]) - r[j] * np.sin(th[j])
    h = np.linspace(-0.2, 0.2, 30)[:, None]
    u = (bx * np.cos(h) + by * np.sin(h)).ravel()
    v = (0.4 * (by * np.cos(h) - bx * np.sin(h))).ravel()
    s = n / (2.0 * beam_pix * np.percentile(np.hypot(u, v), 90))
    iu = np.round(u * s).astype(int) % n
    iv = np.round(v * s).astype(int) % n
    g = np.zeros((n, n))
    np.add.at(g, (iv, iu), 1.0)
    np.add.at(g, (-iv % n, -iu % n), 1.0)
    p = np.fft.fftshift(np.real(np.fft.ifft2(g)))
    return p / p.max()


def circle(shape, centre_xy, radius):
    """ASEBI's circle_mask: [y, x], pixels within ``radius`` of (x, y)."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return (xx - centre_xy[0]) ** 2 + (yy - centre_xy[1]) ** 2 <= radius * radius


def beam_for(omega_beam, cell=1.0):
    """(cell, bmaj, bmin) of a circular beam of volume ``omega_beam`` pixels."""
    b = math.sqrt(omega_beam * 4.0 * math.log(2.0) / math.pi) * cell
    return cell, b, b


def terms(model, resid, psf, mask, omega_beam, sigma=None, centre=None):
    """AJISAI's bookkeeping on ASEBI-ordered [y, x] arrays (given transposed, as CASA's [x, y])."""
    cell, bmaj, bmin = beam_for(omega_beam)
    return aperture_flux_terms(model.T, resid.T, psf.T, mask.T, cell, bmaj, bmin, sigma_jy=sigma, centre=centre)


def _old_centroid_omega(psf, mask):
    """Compute Omega_R with one dirty beam centred on the whole mask's centroid."""
    ys, xs = np.nonzero(mask)
    pk = np.unravel_index(int(np.argmax(psf)), psf.shape)
    dy, dx = int(round(pk[0] - ys.mean())), int(round(pk[1] - xs.mean()))
    return float(psf[ys + dy, xs + dx].sum())


# ---------------------------------------------------------------------------
# the residual rms is sigma for Gaussian noise
# ---------------------------------------------------------------------------
def test_residual_rms_is_sigma_for_gaussian_noise():
    """Iterative 3-sigma clipping gives 0.98485 sigma for Gaussian noise. Dividing out this factor
    avoids a 1.5 % underestimate of both the rms and sigma_F. Use the values from ASEBI's robust_rms test."""
    assert clipped_std_ratio(3.0) == pytest.approx(0.984846, abs=1e-6)
    assert clipped_std_ratio(5.0) == pytest.approx(1.0, abs=1e-5)
    with pytest.raises(ValueError):
        clipped_std_ratio(1.5)
    vals = [residual_rms(np.random.default_rng(100 + k).normal(0.0, 2.5e-5, 1_000_000)) for k in range(6)]
    assert np.mean(vals) == pytest.approx(2.5e-5, rel=1e-3)
    assert max(abs(v / 2.5e-5 - 1.0) for v in vals) < 2e-3
    x = np.random.default_rng(7).normal(0.0, 1.0, 1_000_000)
    assert residual_rms(x, nsigma=2.5) == pytest.approx(1.0, abs=3e-3)
    # fewer than 10 pixels outside the aperture: the plain std of the image, not divided
    y = np.arange(20.0)
    assert residual_rms(y, exclude=y > 2) == pytest.approx(float(np.std(y)), rel=1e-12)


# ---------------------------------------------------------------------------
# the CLEAN mask part by part
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("r1,r2,sep,old_omega", [(15, 15, 80, -1.6079), (15, 10, 80, 4.0761), (8, 8, 120, 1.9470)])
def test_two_part_mask_centres_the_dirty_beam_on_each_part(r1, r2, sep, old_omega):
    """1 Jy left uncleaned at the centre of part 1. One dirty beam on the mask's centroid fell between the parts:
    Omega_R -1.6, 4.1 and 2.0 px (AJISAI raised on the first, and read F_unc 7.8 and 16 Jy on the others); part
    by part 32-33 px and F_unc 0.91-1.0 Jy."""
    n = 256
    psf = psf_sim(n)
    c1, c2 = (n / 2 - sep / 2, n / 2), (n / 2 + sep / 2, n / 2)
    m1 = circle((n, n), c1, r1)
    mask = m1 | circle((n, n), c2, r2)
    resid = np.roll(psf, int(c1[0] - n / 2), axis=1)
    model = np.zeros((n, n))
    model[int(c1[1]), int(c1[0])] = 0.5
    assert _old_centroid_omega(psf, mask) == pytest.approx(old_omega, abs=1e-4)
    sig, ob = 0.01, 30.0
    t = terms(model, resid, psf, mask, ob, sigma=sig)
    one = terms(model, resid, psf, m1, ob, sigma=sig)
    parts = t["aperture_parts"]
    assert len(parts) == 2 and t["aperture_npix"] == mask.sum()
    p1 = min(parts, key=lambda q: q["centre_xy_pix"][0])
    assert p1["centre_xy_pix"] == pytest.approx(list(c1)) and p1["n_pix"] == m1.sum()
    assert p1["omega_r_pix"] == pytest.approx(one["omega_r_pix"], rel=1e-12) and p1["f_unc_jy"] == pytest.approx(1.0)
    assert all(q["omega_r_pix"] > 25.0 and q["measured"] for q in parts)
    assert t["f_unc_jy"] == pytest.approx(1.0, abs=0.1)
    assert t["f_model_jy"] == pytest.approx(0.5) and t["f_corr_jy"] == pytest.approx(0.5 + t["f_unc_jy"])
    # sigma_F from the residual's noise autocorrelation over both parts
    assert t["sigma_f_method"] == "noise_acf" and all(q["sigma_f_jy"] >= 0.0 for q in parts)
    assert t["omega_r_pix"] is None and t["aperture_centre_pix"] is None and t["aperture_shift_pix"] is None
    assert t["aperture_warnings"] == []
    # one part keeps the previous keys
    assert one["aperture_centre_pix"] == pytest.approx(list(c1)) and one["omega_r_pix"] == p1["omega_r_pix"]
    # restored-flux bias summed over the parts = sum(residual) / Omega_clean - F_unc
    assert t["restored_bias_jy"] == pytest.approx(float(resid[mask].sum()) / ob - t["f_unc_jy"], rel=1e-9)
    # a source centre given by the caller (x, y) goes to the part that holds it, the other keeps its own
    tc = terms(model, resid, psf, mask, ob, sigma=sig, centre=(c2[0] + 2.0, c2[1]))
    assert sorted(q["centre_xy_pix"][0] for q in tc["aperture_parts"]) == pytest.approx([c1[0], c2[0] + 2.0])


def test_two_part_numbers_are_asebis():
    """Disks of radius 15 and 10 px, 80 px apart: compare part order, centres and fluxes to the reference values.
    Check both the noise-autocorrelation sigma_F and the one-beam fallback."""
    n = 256
    psf = psf_sim(n)
    mask = circle((n, n), (88.0, 128.0), 15) | circle((n, n), (168.0, 128.0), 10)
    resid = np.roll(psf, -40, axis=1)
    model = np.zeros((n, n))
    model[128, 88] = 0.5
    t = terms(model, resid, psf, mask, 30.0, sigma=0.01)
    assert t["f_unc_jy"] == pytest.approx(0.9613836553496914, rel=1e-12)
    assert t["sigma_f_jy"] == pytest.approx(0.06695576144161243, rel=1e-12) and t["sigma_f_method"] == "noise_acf"
    assert t["noise_corr_area_beams"] == pytest.approx(2.371546657359411, rel=1e-12)
    assert math.sqrt(sum(aperture_sigma_f(0.01, q["n_pix"], 30.0, q["omega_r_pix"]) ** 2 for q in t["aperture_parts"])) \
        == pytest.approx(0.05374694336554095, rel=1e-12)
    assert t["restored_bias_jy"] == pytest.approx(0.09605614079530755, rel=1e-12)
    got = [(q["n_pix"], q["centre_xy_pix"], q["omega_r_pix"], q["omega_clean_pix"], q["f_unc_jy"])
           for q in t["aperture_parts"]]
    want = [(709, [88.0, 128.0], 32.95769617018345, 29.999999998251226, 1.0),
            (317, [168.0, 128.0], 31.9683879200001, 29.999182204513332, -0.03861634465030862)]
    for g, w in zip(got, want):
        assert g[0] == w[0] and g[1] == w[1]
        assert g[2:] == pytest.approx(w[2:], rel=1e-12)


@pytest.mark.parametrize("r_out,omega_deep", [(38, 26.4246), (50, 34.7720)])
def test_arc_shaped_part_takes_its_deepest_pixel(r_out, omega_deep):
    """An arc (r = 30-38 or 30-50 px): its centroid lies in the empty middle. The dirty beam goes on the part's
    deepest pixel nearest to the centroid (x = 128, mid-width), giving 26.4 / 34.8 px.
    Using the whole mask's centroid gives just 1.4 px for the narrow arc."""
    n = 256
    psf = psf_sim(n)
    yy, xx = np.mgrid[0:n, 0:n]
    rr = np.hypot(xx - 128, yy - 128)
    arc = (rr >= 30) & (rr <= r_out) & (yy >= 128)
    ys, xs = np.nonzero(arc)
    assert not arc[int(round(ys.mean())), int(round(xs.mean()))]
    t = terms(np.zeros((n, n)), np.zeros((n, n)), psf, arc, 30.0, sigma=0.01)
    (p,) = t["aperture_parts"]
    x, y = p["centre_xy_pix"]
    assert x == 128.0 and abs(rr[int(y), int(x)] - 0.5 * (30 + r_out)) <= 1.0
    assert p["omega_r_pix"] == pytest.approx(omega_deep, abs=1e-4) and t["omega_r_pix"] == p["omega_r_pix"]
    assert t["aperture_centre_pix"] == [x, y] and p["measured"]
    if r_out == 38:
        assert _old_centroid_omega(psf, arc) == pytest.approx(1.4, abs=0.05)


def test_one_pixel_parts_add_their_correlated_noise():
    """A part smaller than a beam sums fully correlated noise: sigma N_k / Omega_R,k. Five one-pixel parts beside a
    disk of 49 beams, noise correlated as the beam (400 draws): the scatter of F_unc goes from 6.79 to 7.15,
    predicted 7.00 -> 7.35 by the one-beam formula (sigma sqrt(N_k Omega_beam) for every part: 15.8).
    With the residual's noise autocorrelation, the variance averaged over
    the draws agrees with the exact value (6.71 -> 7.08) to 4 %; this small image
    leaves few noise pixels, so each draw's sigma_F scatters by 28 % (sigma_f_rel_uncertainty: 33 %) and every draw
    with the stray parts warns (36 % of the pair weight unmeasured, or a non-positive variance: the one-beam
    formula)."""
    n, ob = 128, 40.0
    s2 = ob / (2 * math.pi)
    yy, xx = np.mgrid[0:n, 0:n]
    d2 = np.minimum(yy, n - yy) ** 2 + np.minimum(xx, n - xx) ** 2
    kern = np.exp(-d2 / s2)
    fk = np.fft.fft2(kern)
    psf = np.fft.fftshift(np.exp(-d2 / (2 * s2)))
    big = circle((n, n), (40.0, 64.0), 25.0)
    mask = big.copy()
    for x, y in ((100, 20), (110, 60), (100, 100), (118, 100), (90, 115)):
        mask[y, x] = True
    assert beam_for(ob)[1] ** 2 * math.pi / (4 * math.log(2)) == pytest.approx(ob, rel=1e-12)
    rng = np.random.default_rng(5)
    zero = np.zeros((n, n))
    fb, fa, sb, sa = [], [], [], []
    for _ in range(400):
        z = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(0.0, 1.0, (n, n))) * fk)) / np.sqrt(np.sum(kern ** 2))
        tb = terms(zero, z, psf, big, ob, sigma=1.0)
        ta = terms(zero, z, psf, mask, ob, sigma=1.0)
        fb.append(tb["f_unc_jy"])
        fa.append(ta["f_unc_jy"])
        sb.append(tb["sigma_f_jy"])
        sa.append(ta["sigma_f_jy"])
        assert not tb["aperture_warnings"] and len(ta["aperture_warnings"]) == 1
    parts = ta["aperture_parts"]
    assert len(parts) == 6 and all(q["measured"] for q in parts)

    def beam_formula(t):
        return [aperture_sigma_f(1.0, q["n_pix"], ob, q["omega_r_pix"]) for q in t["aperture_parts"]]
    assert [x for x, q in zip(beam_formula(ta), parts) if q["n_pix"] == 1] == pytest.approx([1.0] * 5, rel=1e-3)
    assert math.sqrt(sum(x * x for x in beam_formula(tb))) == pytest.approx(7.00, abs=0.01)
    assert math.sqrt(sum(x * x for x in beam_formula(ta))) == pytest.approx(7.35, abs=0.01)
    assert np.std(fb) == pytest.approx(6.79, abs=0.01) and np.std(fa) == pytest.approx(7.15, abs=0.01)
    sb, sa = np.array(sb), np.array(sa)
    assert math.sqrt(np.mean(sb ** 2)) == pytest.approx(6.71, rel=0.04)
    assert math.sqrt(np.mean(sa ** 2)) == pytest.approx(7.08, rel=0.04)
    assert tb["sigma_f_rel_uncertainty"] == pytest.approx(0.33, abs=0.02)
    old = math.sqrt(sum(q["n_pix"] * ob / q["omega_r_pix"] ** 2 for q in parts))
    assert old == pytest.approx(15.8, abs=0.05)
    assert aperture_sigma_f(1.0, 1, ob, 1.0) == 1.0
    assert aperture_sigma_f(1.0, 4 * ob, ob, ob) == pytest.approx(2.0)          # Four beam areas


def test_unmeasurable_part_is_left_out_and_warned():
    """A part over which the dirty beam sums to no more than half of a CLEAN beam of the same volume (Omega_R,k <= 0
    included; here -3.4 px over a disk of r = 80 px) has no measurable F_unc: recorded with its sign, warned, and
    left out of F_unc, sigma_F and the restored-flux bias. ASEBI's numbers."""
    n, ob = 512, 30.0
    psf = psf_sim(n)
    big = circle((n, n), (180.0, 256.0), 80.0)
    small = circle((n, n), (380.0, 256.0), 12.0)
    resid = np.roll(psf, 380 - 256, axis=1)                         # 1 Jy left uncleaned in the small part
    model = np.zeros((n, n))
    model[256, 180] = 2.0
    model[256, 380] = 0.5
    t = terms(model, resid, psf, big | small, ob, sigma=0.01)
    pb, ps = sorted(t["aperture_parts"], key=lambda q: q["centre_xy_pix"][0])
    assert pb["omega_r_pix"] == pytest.approx(-3.375078982150839, rel=1e-12)
    assert pb["omega_clean_pix"] == pytest.approx(ob, rel=1e-3)
    assert not pb["measured"] and pb["f_unc_jy"] is None and pb["sigma_f_jy"] is None
    assert pb["restored_bias_jy"] is None
    assert ps["measured"] and ps["f_unc_jy"] == pytest.approx(1.0)
    assert ps["omega_r_pix"] == pytest.approx(31.54167234568457, rel=1e-12)
    assert t["f_unc_jy"] == pytest.approx(1.0) and t["f_corr_jy"] == pytest.approx(3.5)
    # sigma_F uses the residual noise autocorrelation, with a one-beam fallback.
    assert t["sigma_f_jy"] == ps["sigma_f_jy"] == pytest.approx(0.039906981995389175, rel=1e-12)
    assert aperture_sigma_f(0.01, ps["n_pix"], ob, ps["omega_r_pix"]) == pytest.approx(0.03646659435666283, rel=1e-12)
    assert len(t["aperture_warnings"]) == 1
    assert "-3.375 px" in t["aperture_warnings"][0] and "part 1 of 2" in t["aperture_warnings"][0]
    assert t["restored_bias_jy"] == pytest.approx(float(resid[small].sum()) / ob - 1.0)
    # the bound is half the CLEAN beam over the part: a disk of r = 60 px is measured, r = 70 px is not
    for r, ok in ((60.0, True), (70.0, False)):
        (p,) = terms(model, resid, psf, circle((n, n), (256.0, 256.0), r), ob, sigma=0.01)["aperture_parts"]
        assert p["measured"] is ok and (p["omega_r_pix"] > APERTURE_OMEGA_R_MIN_FRAC * ob) is ok


def test_non_positive_omega_r_no_longer_raises():
    """For the disk of radius 80 px alone, Omega_R = -3.4 px. The first depth step records
    F_unc and sigma_F as None and sets F_corr = F_model. The depth rule waits for F_corr
    to settle within 1 %."""
    n, ob = 512, 30.0
    psf = psf_sim(n)
    big = circle((n, n), (180.0, 256.0), 80.0)
    resid = np.roll(psf, 380 - 256, axis=1)
    model = np.zeros((n, n))
    model[256, 180] = 2.0
    model[256, 380] = 0.5
    t = terms(model, resid, psf, big, ob, sigma=0.01)
    assert t["f_unc_jy"] is None and t["sigma_f_jy"] is None and t["f_corr_jy"] == pytest.approx(2.0)
    assert t["omega_r_pix"] == pytest.approx(-3.375078982150839, rel=1e-12)
    assert t["restored_bias_jy"] == 0.0 and len(t["aperture_warnings"]) == 2
    assert "no part of the CLEAN mask has a measurable F_unc" in t["aperture_warnings"][1]
    # the whole mask's centroid of two separate disks: -1.6 px, the case that raised, now measured part by part
    two = circle((n, n), (216.0, 256.0), 15) | circle((n, n), (296.0, 256.0), 15)
    assert all(q["measured"] for q in terms(model, resid, psf, two, ob, sigma=0.01)["aperture_parts"])
    # the depth rule without F_unc: the first stage continues, the second stops on the change of F_corr
    d = final_depth_decision(2.0, None, None)
    assert not d["stop"] and d["width_jy"] == pytest.approx(0.02) and not d["f_unc_within_width"]
    assert "no part of the CLEAN mask" in d["reason"]
    d = final_depth_decision(2.015, None, None, prev_f_corr_jy=2.0)
    assert d["stop"] and d["f_corr_change_within_width"] and d["f_corr_jy"] == 2.015
    d = final_depth_decision(2.05, None, None, prev_f_corr_jy=2.0)
    assert not d["stop"] and "changed by 50 mJy" in d["reason"]


def test_mask_parts_without_scipy(monkeypatch):
    """The numpy fallback of the 4-connected labelling gives the same parts in the same order."""
    n = 128
    rng = np.random.default_rng(3)
    mask = rng.random((n, n)) > 0.7
    mask[10:40, 10:40] = True
    with_scipy = _mask_parts(mask)
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.ndimage", None)
    without = _mask_parts(mask)
    assert len(without) == len(with_scipy) > 100
    for (ya, xa), (yb, xb) in zip(with_scipy, without):
        assert np.array_equal(ya, yb) and np.array_equal(xa, xb)
    # diagonal neighbours are separate parts (4-connected)
    d = np.eye(4, dtype=bool)
    assert len(_mask_parts(d)) == 4


# ---------------------------------------------------------------------------
# The final image through the run (no CASA: the image tool is faked)
# ---------------------------------------------------------------------------
def _final_image_store(aj, model, resid, psf, mask, omega_beam, cell=0.05):
    """The final image's products as CASA's [x, y] arrays in a faked image tool, and its geometry."""
    base = str(aj.workdir / "intermediate" / "final_clean")
    nt = int(aj.cfg.imaging.nterms)
    ones = np.ones(resid.T.shape, bool)
    store = {core._image_name(base, nt, "model"): (model.T, ones),
             core._image_name(base, nt, "residual"): (resid.T, ones),
             core._image_name(base, nt, "psf"): (psf.T, ones),
             core._image_name(base, nt, "mask"): (mask.T.astype(float), ones)}
    os.makedirs(core._image_name(base, nt, "mask"), exist_ok=True)       # _final_aperture checks the directory
    _, b, _ = beam_for(omega_beam, cell)
    geom = {"bmaj_arcsec": b, "bmin_arcsec": b, "cell_arcsec": cell,
            "refpix": [resid.shape[1] / 2.0, resid.shape[0] / 2.0]}
    return base, nt, store, geom


def test_final_flux_terms_of_a_two_part_clean_mask(tmp_path, monkeypatch):
    """The case that stopped a run (two disks of r = 15 px, 80 px apart: Omega_R on the mask's centroid -1.6 px):
    _final_flux_terms reads the CLEAN mask image and measures it part by part."""
    aj, tasks, events, vis = _pipeline(tmp_path, monkeypatch)
    n = 256
    psf = psf_sim(n)
    mask = circle((n, n), (88.0, 128.0), 15) | circle((n, n), (168.0, 128.0), 15)
    resid = np.roll(psf, -40, axis=1)
    model = np.zeros((n, n))
    model[128, 88] = 0.5
    base, nt, store, geom = _final_image_store(aj, model, resid, psf, mask, 30.0)
    monkeypatch.setattr(core, "casatools", _FakeCasatools(store))
    monkeypatch.setattr(core, "_HAS_CASA", True)
    monkeypatch.setattr(core, "_image_beam_cell", lambda path: dict(geom))
    t = aj._final_flux_terms(base, nt)
    assert aj._derived["final_aperture"]["kind"] == "clean_mask"
    assert [q["centre_xy_pix"] for q in t["aperture_parts"]] == [[88.0, 128.0], [168.0, 128.0]]
    assert t["f_unc_jy"] == pytest.approx(0.9056937146089619, rel=1e-12)
    # sigma: the residual rms outside the mask (the shifted dirty beam's sidelobes here), / 0.98485
    assert t["residual_rms_jy"] == pytest.approx(residual_rms(resid, exclude=mask), rel=1e-12)


def test_final_image_with_no_measurable_part_stops_on_the_change_of_f_corr(tmp_path, monkeypatch):
    """Run the depth loop on a CLEAN mask whose only part has Omega_R = -3.4 px.
    Each step records the parts and sets F_unc to None. The loop stops at 2 sigma when
    F_corr = F_model changes by 0.75 % (< 1 %). The record includes the parts' warnings."""
    aj, tasks, events, vis = _pipeline(tmp_path, monkeypatch)
    _fake_imaging(aj, events)
    _with_stages(aj, 1)
    aj.final_ms = str(aj.workdir / "final_selfcal.ms")
    n = 512
    psf = psf_sim(n)
    mask = circle((n, n), (180.0, 256.0), 80.0)
    resid = 0.01 * np.random.default_rng(9).normal(size=(n, n))
    model = np.zeros((n, n))
    base, nt, store, geom = _final_image_store(aj, model, resid, psf, mask, 30.0)
    monkeypatch.setattr(core, "casatools", _FakeCasatools(store))
    monkeypatch.setattr(core, "_HAS_CASA", True)
    monkeypatch.setattr(core, "_image_beam_cell", lambda path: dict(geom))
    f_model = iter([2.0, 2.015, 2.02, 2.021])
    fake_tclean = aj._tclean

    def tclean(vis_, imagename, **kw):                 # each depth step CLEANs a little more flux into the model
        m = np.zeros((n, n))
        m[256, 180] = next(f_model)
        store[core._image_name(base, nt, "model")] = (m.T, np.ones((n, n), bool))
        return fake_tclean(vis_, imagename, **kw)
    aj._tclean = tclean
    with pytest.warns(UserWarning, match="no part of the CLEAN mask has a measurable F_unc"):
        aj._make_final_image()
    fi = aj.justification["final_image"]
    assert [s["nsigma"] for s in fi["steps"]] == [3.0, 2.0]
    assert all(s["f_unc_jy"] is None and s["sigma_f_jy"] is None for s in fi["steps"])
    assert [s["f_corr_jy"] for s in fi["steps"]] == pytest.approx([2.0, 2.015])
    assert fi["converged"] and fi["stop_nsigma"] == 2.0 and fi["steps"][-1]["f_corr_change_within_width"]
    (p,) = fi["steps"][-1]["aperture_parts"]
    assert not p["measured"] and p["omega_r_pix"] == pytest.approx(-3.375078982150839, rel=1e-12)
    assert sum("no part of the CLEAN mask" in w for w in fi["warnings"]) == 1
    assert sum("part 1 of 1" in w for w in fi["warnings"]) == 1
    assert "part by part" in fi["rule"]
