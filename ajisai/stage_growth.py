"""Internal module; not part of the public API.

SFG: stage-wise floor-gated mask growth of a user CRTF during the data-driven self-calibration.

``ImagingConfig(mask_mode="user", mask_growth="sfg")``: AJISAI copies the user's CRTF into its work directory and
passes the copy to every tclean. After an accepted stage (stage k >= 1 with status "ok") the residual of that stage's
image is searched for emission above both the thermal noise and the floor of the calibration artefacts around the
mask, and what is found is added to the copy, which the following tclean calls read. A growth is confirmed by the first
accepted stage whose gains were solved with the grown model; a stage not accepted before that, the end of the stage
loop or of the run undoes it, and no later stage grows the mask again; a stage CLEAN that stops in the grown mask is
redone once in the mask before the growth. Every version of the copy is kept.

``ImagingConfig.mask_growth_search`` selects one of two rules.

* Without search factors, ``stage_mask_growth`` finds parts attached to the mask, estimates sigma from the
  residual, and requires persistence.
* With search factors, ``stage_search`` estimates sigma from the Stokes Q/V noise image. Each region is
  cut by ``clip_region`` and tested by ``candidate_growth`` (variance excess z_var >= 3 on the stage residual).
  The same clip and support test apply to regions supplied by the caller through ``mask_growth_candidates``.
  Candidates are judged in descending local significance. Each accepted point or extended sky model is subtracted with the
  full and split images' own PSFs and amplitudes before the remaining candidates are sought and tested again.

The rule (``stage_mask_growth``), per smoothing factor f of (1, 3) x the restoring beam:

* only pixels inside the residual's pixel mask (tclean's pblimit cut) are data (``read_stage_images``);
* sigma_f: the robust rms of the residual smoothed to f beams, over its pixels with data outside the mask grown by
  one beam;
* the floor: min_f, the most negative smoothed value in a band of 3 smoothed beams around the mask, in sigma_f; the
  level is max(3, |min_f| + 1) sigma_f (calibration errors leave negative and positive artefacts of the same size
  around a bright source, so positive ones below that level are not taken as emission);
* the parts: 8-connected components above the level, outside the mask, that touch the mask's 8-neighbours and
  cover at least half a smoothed beam; parts detached from the mask are never added;
* the gates (``StageMaskGrower``): a part is added only when it overlaps a part found at the previous accepted
  stage, and only once the stage image's peak changed by less than 2 % from the previous accepted stage;
* a part found at 1 beam is grown by one beam of the image; a part found at 3 beams is added as found;
* nothing is added on pixels without data.


The module imports no CASA at module level: ``stage_mask_growth`` and the CRTF helpers are pure numpy (scipy when
present); ``read_stage_images`` imports casatools/casatasks when called.
"""
from __future__ import annotations

import logging
import math
import os
import shutil
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

StageHalfReader = Callable[[str, str], Tuple[np.ndarray, np.ndarray, Sequence[str]]]

# ============================================================================
# Mask growth constants
# ============================================================================

#: the version of the SFG rule implemented here (recorded in justification.json)
SFG_VERSION = 8
#: the stage status that means "accepted" for SFG: "ok" (applied, no anomaly). AJISAI also applies a stage marked
#: "anomaly" (the dynamic range fell below half of the previous stage's); SFG does not grow after it and undoes a
#: growth that is still pending
ACCEPTED_STATUS = "ok"
#: Smoothing factors in restoring beams, matching the nonzero multiscale CLEAN scales (b, 3b).
#: Larger scales are searched in the final image. Cutting their halos can remove faint emission.
STAGE_GROWTH_FACTORS: Tuple[int, ...] = (1, 3)
#: the smallest level of a part, in sigma_f
STAGE_GROWTH_NSIGMA: float = 3.0
#: the margin of the negative floor, |min_f| + this, in sigma_f
STAGE_GROWTH_MARGIN_SIGMA: float = 1.0
#: the smallest part, in smoothed beams
STAGE_GROWTH_MIN_PART_BEAMS: float = 0.5
#: Measure min_f in a band around the mask, where the calibration artefacts lie.
#: A whole-image minimum can put the noise-only threshold at 5–6 sigma as image size grows.
STAGE_GROWTH_FLOOR_BAND_BEAMS: float = 3.0
#: Optional finer-scale cutoff. Off by default because it selects positive noise and drops faint emission.
STAGE_GROWTH_CLIP_FINER_SIGMA: Optional[float] = None
#: A part found at 3 beams is added as found. Dilation would put empty sky next to bright emission.
#: A part found at 1 beam is grown by one restoring beam.
STAGE_GROWTH_GROW_LARGE: bool = False
#: Fractional peak change from the previous accepted stage below which calibration is settled.
STAGE_GROWTH_SETTLED_PEAK_FRAC: float = 0.02
#: A part is added only when it overlaps a part found at the previous accepted stage.
STAGE_GROWTH_PERSIST: bool = True

#: With search factors, each clipped search region is tested on the stage residual at s beams for s in CANDIDATE_FACTORS.
#: The variance excess z_s = (mean
#: over the part of (r_s / sigma_s)^2 - 1) x sqrt(N_s / 2), N_s the part's independent s-beams (at least 1), sigma_s as
#: in stage_mask_growth (outside the mask grown by one beam) with every search pixel also left out; z = max_s z_s; a part with
#: z >= CANDIDATE_Z_MIN is added (the mean is recorded only)
CANDIDATE_FACTORS: Tuple[int, ...] = (1, 3)
CANDIDATE_STAT: str = "variance_excess"
CANDIDATE_Z_MIN: float = 3.0              # maximum across 900 shifted null parts: 2.12
CANDIDATE_Z_RECORDED: Tuple[float, ...] = (2.0, 2.5, 3.0, 4.0)

#: ``ImagingConfig.mask_growth_search`` gives the smoothing factors (e.g. (3, 9)). SFG searches each eligible
#: stage's residual for parts touching the mask and for detached components. It uses sigma_f from the Stokes Q/V
#: noise image with the copy of I removed and applies the negative floor. Each region is grown by one beam before
#: the clip and support tests.
SEARCH_NSIGMA_EXT: float = 3.0            # T_f's Gaussian term mu_ext + 3 sigma_ext
#: The smallest number of smoothed beams a detached component of the stage
#: search must cover at or above its level (nsigma sigma_f) where it is found: 0, no size condition. Calibrated on
#: 200 + 200 noise-only fields (1 and 2 EBs) and faint lobes (p 4 / 6 / 8 sigma, 4 beams): with 0, 1 and 2 of 200 null
#: fields added a search part (after the clip and z_var) and every p 8 lobe was kept; 1 smoothed beam lost 7 of 12 p 4
#: and 5 of 14 p 6 lobes for one null add fewer. A detached component is then added only through the two tests of
#: ``DetachedGate``. ``stage_search(min_detached_beams=...)`` keeps the knob for such benches
SEARCH_MIN_DETACHED_BEAMS: float = 0.0

#: Before support testing, cut each candidate part to the restored stage image smoothed to CLIP_FACTOR beams at
#: or above CLIP_K sigma_3 and grown by one restoring beam. Estimate sigma_3 from the Stokes Q/V noise image
#: with the copy of I removed, smoothed the same way, outside the mask grown by one beam.
#: In one example, clipping reduced added empty sky from 16.1 to 0.09 beams with the emission coverage preserved.
CLIP_K: float = 2.0
CLIP_FACTOR: int = 3

#: grow_region dilates by FFT above this radius (pixels): scipy's binary_dilation builds an offset per structure element
GROW_FFT_RADIUS_PIX: float = 16.0
#: pixels outside an image's pixel mask carry no data when their largest |value| is below this fraction of the robust
#: rms inside the mask (used by the reader of the stage images)
NO_DATA_REL: float = 1e-3
#: the first line of every CRTF written here
CRTF_HEAD = "#CRTFv0 CASA Region Text Format version 0"


def rule_record() -> Dict[str, Any]:
    """The rule's version and numbers, for ``justification.json``."""
    return {
        "name": "SFG (stage-wise floor-gated mask growth)",
        "version": SFG_VERSION,
        "factors": [int(f) for f in STAGE_GROWTH_FACTORS],
        "nsigma": STAGE_GROWTH_NSIGMA,
        "margin_sigma": STAGE_GROWTH_MARGIN_SIGMA,
        "min_part_beams": STAGE_GROWTH_MIN_PART_BEAMS,
        "floor_band_beams": STAGE_GROWTH_FLOOR_BAND_BEAMS,
        "clip_finer_sigma": STAGE_GROWTH_CLIP_FINER_SIGMA,
        "grow_large": STAGE_GROWTH_GROW_LARGE,
        "settled_peak_frac": STAGE_GROWTH_SETTLED_PEAK_FRAC,
        "persist": STAGE_GROWTH_PERSIST,
        "accepted_status": ACCEPTED_STATUS,
        "level": "max(nsigma, |min_f| + margin) sigma_f, min_f over a band of floor_band_beams smoothed beams",
        "gates": ("a part is added only when it overlaps a part found at the previous accepted stage, and only once "
                  "the stage image's peak changed by less than settled_peak_frac from the previous accepted stage"),
        "revert": ("a growth is pending through two accepted stages (the first CLEAN in the grown mask, then the "
                   "first gains solved with the grown model) and confirmed at the second; a stage not accepted while "
                   "it is pending, the end of the stage loop or of the run undoes it, and no later stage grows the "
                   "mask again; a stage CLEAN that stops in a grown mask (pending or confirmed) is redone once in the "
                   "mask before the growth"),
        "data": "only pixels inside the residual's pixel mask (tclean's pblimit cut) (version 6)",
        "uses": ("without search factors (use S1), apply the attached growth rule above with its gates; with search "
                 "factors (use S2), clip and test each region from the stage search. Both wait past the first accepted "
                 "stage, require settled calibration and wait for any pending growth"),
        "support": {"factors": [int(f) for f in CANDIDATE_FACTORS], "z_min": CANDIDATE_Z_MIN,
                    "statistic": CANDIDATE_STAT,
                    "z_recorded": [float(t) for t in CANDIDATE_Z_RECORDED],
                    "rule": ("use S2: each piece of a search region left by the clip is tested on the stage's residual "
                             "smoothed to each of factors x the beam: the variance excess z_s = (mean over the part of "
                             "(r_s / sigma_s)^2 - 1) x sqrt(max(1, N_s) / 2), sigma_s as sigma_f with every search "
                             "pixel also left out, z = max_s z_s (the mean recorded only). Supported parts are judged "
                             "in descending local significance. After an acceptance, repeat discovery and validation "
                             "on the full and half residuals with the accepted source response subtracted.")},
        "search": {"nsigma_ext": SEARCH_NSIGMA_EXT, "min_detached_beams": SEARCH_MIN_DETACHED_BEAMS,
                   "rule": ("use S2: search the stage residual for (a) the parts "
                            "touching the mask and (b) the detached components (peak >= T_f), sigma_f from the Stokes "
                            "Q/V noise image, the guard negative_floor; each region grown by one beam"),
                   "detached_at_level": ("with "
                                         "mask_growth_search_detached_at_level: a part at the level of a >= 3 sigma "
                                         "component touching the mask that does not touch the mask itself is judged as "
                                         "a detached component (T_f, the floor); each part and component records its "
                                         "rule (attached, detached, detached_at_level)")},
        "clip": {"k": CLIP_K, "factor": CLIP_FACTOR,
                 "rule": ("use S2: every search region is cut to the stage image's own region where the image smoothed "
                          "to factor beams is >= k sigma_3, grown by one beam; sigma_3 from the Stokes Q/V noise image "
                          "smoothed the same way (the copy of I removed), outside the mask grown by one beam; each "
                          "remaining 8-connected piece is judged")},
        "validated": ("No growth in 15 simulated self-cals without an injected lobe. Injected lobes of 2 sigma "
                      "were confirmed in 8 of 15 cases, and lobes of 4 sigma or more in 12 of 15. None of 300 "
                      "pure-noise stages grew. In one execution block of observed data, the mask grew onto real "
                      "emission with the positions, flux scales and final image unchanged. These results showed "
                      "no imaging benefit."),
    }


def _f(x: Any) -> Optional[float]:
    """A finite float or None (for the records)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ============================================================================
# Array and image geometry helpers
# ============================================================================

def _ndimage():
    """scipy.ndimage when importable (CASA ships it), else None and the numpy fallbacks are used."""
    try:
        from scipy import ndimage
        return ndimage
    except ImportError:  # pragma: no cover - scipy is in CASA's python
        return None


def _fftconvolve_same(a: np.ndarray, k: np.ndarray, mode: str = "same") -> np.ndarray:
    """scipy.signal.fftconvolve(a, k, mode='same') with numpy only. Pure."""
    a = np.asarray(a, float); k = np.asarray(k, float)
    shape = [a.shape[i] + k.shape[i] - 1 for i in range(2)]
    full = np.fft.irfft2(np.fft.rfft2(a, shape) * np.fft.rfft2(k, shape), shape)
    y0, x0 = (k.shape[0] - 1) // 2, (k.shape[1] - 1) // 2      # scipy's 'same': (full - a) // 2 = (k - 1) // 2
    return full[y0:y0 + a.shape[0], x0:x0 + a.shape[1]]


def _fftconvolve():
    try:
        from scipy.signal import fftconvolve
        return fftconvolve
    except ImportError:  # pragma: no cover - scipy is in CASA's python
        return _fftconvolve_same


def _shift_or(dst: np.ndarray, src: np.ndarray, dy: int, dx: int) -> None:
    """dst[y + dy, x + dx] |= src[y, x] (no wrap-around)."""
    ny, nx = src.shape
    ys, yd = slice(max(-dy, 0), ny - max(dy, 0)), slice(max(dy, 0), ny - max(-dy, 0))
    xs, xd = slice(max(-dx, 0), nx - max(dx, 0)), slice(max(dx, 0), nx - max(-dx, 0))
    dst[yd, xd] |= src[ys, xs]


def _neighbours4(m: np.ndarray) -> np.ndarray:
    """``m`` dilated by its 4-neighbours (one step of the cross)."""
    out = m.copy()
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        _shift_or(out, m, dy, dx)
    return out


def clipped_std_ratio(nsigma: float = 3.0) -> float:
    """std of Gaussian noise after iterative nsigma clipping, over sigma (0.98485 for 3 sigma). Needs nsigma > sqrt 3."""
    n = float(nsigma)
    if n <= math.sqrt(3.0):
        raise ValueError(f"nsigma = {n:g}: iterative clipping at or below sqrt(3) sigma does not converge")
    c = 1.0
    for _ in range(10000):
        k = n * c
        g = 1.0 - 2.0 * k * math.exp(-0.5 * k * k) / math.sqrt(2.0 * math.pi) / math.erf(k / math.sqrt(2.0))
        c_new = math.sqrt(g)
        if abs(c_new - c) < 1e-13:
            return c_new
        c = c_new
    return c


def robust_rms(pixels: np.ndarray, exclude: Optional[np.ndarray] = None, nsigma: float = 3.0,
               maxiter: int = 10) -> float:
    """Iterative nsigma-clipped std (median-centred) of the finite pixels not excluded, divided by
    ``clipped_std_ratio(nsigma)``. Raises ValueError when fewer than 10 usable pixels remain (unlike
    ``ajisai.core.robust_rms``, which falls back to the std: the SFG scale is then skipped)."""
    x = np.asarray(pixels, float)
    m = np.isfinite(x)
    if exclude is not None:
        m &= ~np.asarray(exclude, bool)
    x = x[m]
    if x.size < 10:
        raise ValueError("too few pixels for an rms")
    for _ in range(maxiter):
        med = np.median(x); sd = x.std()
        keep = np.abs(x - med) <= nsigma * sd
        if keep.all():
            break
        x = x[keep]
    return float(x.std()) / clipped_std_ratio(nsigma)


def beam_area_pix(bmaj_rad: float, bmin_rad: float, cell_rad: float) -> float:
    """Volume of a Gaussian beam in pixels, pi bmaj bmin / (4 ln 2) / cell^2."""
    return math.pi * float(bmaj_rad) * float(bmin_rad) / (4.0 * math.log(2.0)) / float(cell_rad) ** 2


def beam_fwhm_pix_from_area(area_pix: float) -> float:
    """Geometric-mean FWHM (pixels) of a Gaussian beam of volume ``area_pix`` (the one-beam growth)."""
    return math.sqrt(4.0 * math.log(2.0) * float(area_pix) / math.pi)


def grow_region(mask: np.ndarray, radius_pix: float) -> np.ndarray:
    """Dilate ``mask`` by the disk of offsets with x^2 + y^2 <= r^2 (by FFT above ``GROW_FFT_RADIUS_PIX``). Returns a
    new bool array (a copy of the mask when the radius is below one pixel)."""
    m = np.asarray(mask, bool)
    r = float(radius_pix)
    n = int(math.floor(r))
    if r <= 0 or n == 0 or not m.any():
        return m.copy()
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    disk = xx ** 2 + yy ** 2 <= r * r
    if r > GROW_FFT_RADIUS_PIX:
        return _fftconvolve()(m.astype(float), disk.astype(float), mode="same") > 0.5
    nd = _ndimage()
    if nd is not None:
        return nd.binary_dilation(m, structure=disk)
    out = m.copy()
    for dy, dx in zip(yy[disk], xx[disk]):
        _shift_or(out, m, int(dy), int(dx))
    return out


def connected_region(mask: np.ndarray, seed: Tuple[int, int]) -> np.ndarray:
    """Pixels of ``mask`` 8-connected to ``seed`` = (y, x) (all False when the seed is not in the mask)."""
    mask = np.asarray(mask, bool)
    out = np.zeros_like(mask)
    if not mask[seed]:
        return out
    nd = _ndimage()
    if nd is not None:
        lab, _ = nd.label(mask, structure=np.ones((3, 3)))
        return lab == lab[seed]
    out[seed] = True                                  # pragma: no cover - exercised only without scipy
    while True:
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]; grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]; grown[:, :-1] |= out[:, 1:]
        grown[1:, 1:] |= out[:-1, :-1]; grown[:-1, :-1] |= out[1:, 1:]
        grown[1:, :-1] |= out[:-1, 1:]; grown[:-1, 1:] |= out[1:, :-1]
        grown &= mask
        if (grown == out).all():
            return out
        out = grown


def _label8(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """8-connected labels of ``mask`` (0 = background); scipy's label, or a numpy fallback over the pixels."""
    m = np.asarray(mask, bool)
    nd = _ndimage()
    if nd is not None:
        lab, n = nd.label(m, structure=np.ones((3, 3)))
        return lab, int(n)
    lab = np.zeros(m.shape, np.int64)
    n = 0
    for y, x in zip(*np.nonzero(m)):              # pragma: no cover - exercised only without scipy
        if lab[y, x]:
            continue
        n += 1
        lab[connected_region(m, (int(y), int(x)))] = n
    return lab, n


def smoothing_kernel(beam_major_rad: float, beam_minor_rad: float, beam_pa_rad: float, cell_rad: float,
                     factor: float) -> Optional[np.ndarray]:
    """The elliptical Gaussian that widens the beam to ``factor`` x the beam on both axes (FWHM = beam FWHM x
    sqrt(factor^2 - 1), the beam's position angle, north through east; x grows west), on a centred square of
    half-width ceil(3 sigma_major) + 1 pixels, normalised to sum 1. None for ``factor`` <= 1. Pure."""
    f = float(factor)
    if f <= 1.0:
        return None
    s2 = 1.0 / (8.0 * math.log(2.0))
    w = math.sqrt(f * f - 1.0)
    sa2 = (w * float(beam_major_rad) / float(cell_rad)) ** 2 * s2
    sb2 = (w * float(beam_minor_rad) / float(cell_rad)) ** 2 * s2
    reach = int(math.ceil(3.0 * math.sqrt(max(sa2, sb2)))) + 1
    dy, dx = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    sp, cp = math.sin(float(beam_pa_rad)), math.cos(float(beam_pa_rad))
    a = -dx * sp + dy * cp                       # along the major axis (PA from north through east; x grows west)
    c = -dx * cp - dy * sp                       # along the minor axis
    kern = np.exp(-0.5 * (a * a / sa2 + c * c / sb2))
    return kern / kern.sum()


def smooth_to_beam(image: np.ndarray, beam_major_rad: float, beam_minor_rad: float, beam_pa_rad: float,
                   cell_rad: float, factor: float) -> np.ndarray:
    """``image`` (restored-beam units, (y, x) with x growing west) convolved with ``smoothing_kernel``, normalised to
    a running mean; NaN pixels count as absent and a pixel with less than 90 % of the kernel on data is NaN.
    ``factor`` <= 1 returns a copy. Pure."""
    img = np.asarray(image, float)
    kern = smoothing_kernel(beam_major_rad, beam_minor_rad, beam_pa_rad, cell_rad, factor)
    if kern is None:
        return img.copy()
    fftconvolve = _fftconvolve()
    finite = np.isfinite(img)
    num = fftconvolve(np.where(finite, img, 0.0), kern, mode="same")
    den = fftconvolve(finite.astype(float), kern, mode="same")
    return np.where(den >= 0.9, num / np.where(den >= 0.9, den, 1.0), np.nan)


def _searched_extremes_sigma(sm: np.ndarray, sig: float, m: np.ndarray) -> Tuple[float, float]:
    """(max, min) of ``sm`` in units of ``sig`` over its finite pixels outside ``m`` (NaN, NaN when there is none)."""
    search = np.isfinite(sm) & ~m
    if search.any():
        return (float(np.nanmax(np.where(search, sm, np.nan))) / sig,
                float(np.nanmin(np.where(search, sm, np.nan))) / sig)
    return math.nan, math.nan


# ============================================================================
# The rule
# ============================================================================

def stage_mask_growth(residual: np.ndarray, mask: np.ndarray, beam_major_rad: float, beam_minor_rad: float,
                      beam_pa_rad: float, cell_rad: float, *, factors: Sequence[int] = STAGE_GROWTH_FACTORS,
                      nsigma: float = STAGE_GROWTH_NSIGMA,
                      margin: float = STAGE_GROWTH_MARGIN_SIGMA,
                      min_part_beams: float = STAGE_GROWTH_MIN_PART_BEAMS,
                      floor_band_beams: Optional[float] = STAGE_GROWTH_FLOOR_BAND_BEAMS,
                      erode_smoothing: bool = False,
                      erode_fraction: float = 0.5,
                      clip_finer_sigma: Optional[float] = STAGE_GROWTH_CLIP_FINER_SIGMA,
                      grow_large: bool = STAGE_GROWTH_GROW_LARGE,
                      persist_with: Optional[np.ndarray] = None,
                      return_taken: bool = False,
                      sequential: bool = False):
    """The pixels to add to ``mask`` from the residual of one accepted self-cal stage.
    The reader excludes pixels outside the residual's pixel mask.

    Per factor f of ``factors``: the residual is smoothed to f x the beam (``smooth_to_beam``); sigma_f is the robust
    rms (``robust_rms``) of the smoothed residual over its finite pixels outside the mask grown by one beam of the
    image; min_f is the most negative finite smoothed value in the band of ``floor_band_beams`` smoothed beams
    around the mask (outside the mask anywhere when ``floor_band_beams`` is None), in sigma_f; the level is
    max(``nsigma``, |min_f| + ``margin``) sigma_f (infinite when nothing there is finite). The parts are the
    8-connected components of {smoothed >= level} outside the mask that touch the mask's 8-neighbours, each of at
    least ``min_part_beams`` smoothed beams (f^2 image beams). At f > 1 (with ``clip_finer_sigma``) the parts keep
    only the pixels where the previous (finer) scale's smoothed residual is at least ``clip_finer_sigma`` of its
    sigma (off by default). ``persist_with`` (the grower's persistence gate): only the 8-connected parts of the
    union of the scales' parts that overlap it are kept (the others are recorded in ``persist``). The kept parts of
    f = 1 (of every f with ``grow_large``, off by default) are grown by one beam of the image onto the pixels where
    the residual is finite; the others are added as they are. ``sequential``: optional sequential search (each
    coarser scale searches the residual with the finer scales' parts set to zero and counted as mask). The growth is the union over the factors, minus the mask.
    ``erode_smoothing`` / ``erode_fraction``: optional erosion (off by default), kept so that both functions take the same
    arguments. ``return_taken``: also return the union of the parts before the persistence gate and the growth.

    ``residual`` (y, x) in the image's units with NaN where there is no data, ``mask`` a bool array of its shape;
    beam axes, position angle (north through east) and ``cell_rad`` in rad. Returns (added: bool array, record):
    the record holds per factor ``factor``, ``sigma`` (image units), ``min_sigma``, ``level_sigma``, ``n_parts``
    (parts taken), ``parts`` (each with n_pix, beams in smoothed beams, peak_sigma, accepted), ``added_pix`` and
    ``added_beams`` (image beams), and in total ``added_pix``, ``added_beams``, ``mask_pix``, ``mask_beams`` and
    ``beam_area_pix``. Raises ValueError when the shapes differ.

    """
    res = np.asarray(residual, float)
    m = np.asarray(mask, bool)
    if res.shape != m.shape:
        raise ValueError(f"residual {res.shape} and mask {m.shape} differ in shape")
    finite = np.isfinite(res)
    area1 = beam_area_pix(beam_major_rad, beam_minor_rad, cell_rad)
    grow1 = beam_fwhm_pix_from_area(area1)
    outside_grown = grow_region(m, grow1)          # sigma_f is measured outside the mask grown by one beam
    rim = grow_region(m, 1.5) & ~m                  # the mask's 8-neighbours
    # With ``sequential``, each coarser scale
    # searches the residual with what the finer scales took (grown by one beam) set to zero and counted as mask.
    # In one simulation it lost faint broad emission (area above 1 sigma covered 0.98 -> 0.70), so it is off by default.
    work, m_cur = res, m
    added = np.zeros(m.shape, bool)
    scales: List[Dict[str, Any]] = []
    takes: List[Tuple[int, np.ndarray, Dict[str, Any]]] = []
    prev = None                                              # (smoothed residual, sigma) of the finer scale before
    for f in factors:
        f = int(f)
        sm = smooth_to_beam(work, beam_major_rad, beam_minor_rad, beam_pa_rad, cell_rad, f)
        area_f = area1 * f * f
        rec: Dict[str, Any] = {"factor": f, "sigma": None, "min_sigma": None, "level_sigma": None, "n_parts": 0,
                               "parts": [], "added_pix": 0, "added_beams": 0.0}
        if sequential and m_cur is not m:
            outside_grown = grow_region(m_cur, grow1)
            rim = grow_region(m_cur, 1.5) & ~m_cur
        try:
            sig = robust_rms(sm, exclude=outside_grown)
        except ValueError:
            rec["note"] = "too few pixels"
            scales.append(rec)
            continue
        if not sig > 0:
            rec["note"] = "zero rms"
            scales.append(rec)
            continue
        rec["sigma"] = float(sig)
        if floor_band_beams is None:
            vmin = _searched_extremes_sigma(sm, sig, m)[1]  # finite pixels outside the mask, in sigma_f
        else:
            # Measure min_f in a band around the mask only, of width
            # floor_band_beams smoothed beams, where the calibration artefacts of the source lie; the whole-image min
            # grows with the image's size (multiple testing) and held the level at 5-6 sigma on pure noise
            band = grow_region(m_cur, float(floor_band_beams) * f * grow1) & ~m_cur
            vmin = _searched_extremes_sigma(sm, sig, ~band)[1]
            rec["floor_band_beams"] = float(floor_band_beams)
        floor = abs(float(vmin)) + float(margin) if math.isfinite(float(vmin)) else math.inf
        level = max(float(nsigma), floor)
        rec["min_sigma"] = _f(vmin)
        rec["level_sigma"] = _f(level)
        if not math.isfinite(level):
            rec["note"] = "nothing finite outside the mask"
            scales.append(rec)
            continue
        lab, _ = _label8(np.isfinite(sm) & (sm >= level * sig) & ~m_cur)
        take = np.zeros(m.shape, bool)
        for lid in np.unique(lab[rim]):
            if lid == 0:
                continue
            part = lab == lid
            n_pix = int(part.sum())
            ok = n_pix >= float(min_part_beams) * area_f
            rec["parts"].append({"n_pix": n_pix, "beams": n_pix / area_f,
                                 "peak_sigma": float(np.nanmax(sm[part]) / sig), "accepted": bool(ok)})
            if ok:
                take |= part
        rec["n_parts"] = sum(1 for p in rec["parts"] if p["accepted"])
        if take.any() and clip_finer_sigma is not None and f > 1 and prev is not None:
            # Keep only the pixels the finer scale supports (its smoothed residual at or above
            # clip_finer_sigma of its sigma): the coarse contour's halo outside the emission is cut
            psm, psig = prev
            keep = np.isfinite(psm) & (psm >= float(clip_finer_sigma) * psig)
            rec["clipped_pix"] = int((take & ~keep).sum())
            take = take & keep
        if take.any() and erode_smoothing and f > 1:
            # The smoothed contour of emission lies outside its true edge by up to half the
            # extra width of the kernel; erode the taken parts by (f - 1) * erode_fraction image beams
            r = float(erode_fraction) * (f - 1) * grow1
            eroded = take & ~grow_region(~take, r)
            rec["eroded_pix"] = int(take.sum() - eroded.sum())
            take = eroded
        takes.append((f, take, rec))
        scales.append(rec)
        prev = (sm, sig)
        if sequential and take.any():
            taken_grown = grow_region(take, grow1) & finite
            m_cur = m_cur | taken_grown
            work = np.where(taken_grown, 0.0, work)
    taken_all = np.zeros(m.shape, bool)
    for _, take, _ in takes:
        taken_all |= take
    kept = taken_all
    persist: Optional[Dict[str, Any]] = None
    if persist_with is not None:
        pw = np.asarray(persist_with, bool)
        if pw.shape != m.shape:
            raise ValueError(f"persist_with {pw.shape} and mask {m.shape} differ in shape")
        lab_all, n_all = _label8(taken_all)
        kept = np.zeros(m.shape, bool)
        dropped = 0
        for lid in range(1, int(n_all) + 1):
            part = lab_all == lid
            if (part & pw).any():
                kept |= part
            else:
                dropped += 1
        persist = {"parts": int(n_all), "kept_parts": int(n_all) - dropped, "dropped_not_persistent": dropped,
                   "dropped_pix": int((taken_all & ~kept).sum())}
    for f, take, rec in takes:
        take = take & kept
        if take.any():
            if grow_large or f == 1:
                grown = grow_region(take, grow1) & finite & ~m  # by one beam of the image, onto data only
            else:
                grown = take & finite & ~m                               # optional setting: no growth at f > 1
            rec["added_pix"] = int(grown.sum())
            rec["added_beams"] = float(grown.sum()) / area1
            added |= grown
    added &= ~m
    out = {"factors": [int(f) for f in factors], "nsigma": float(nsigma), "margin_sigma": float(margin),
           "min_part_beams": float(min_part_beams), "beam_area_pix": float(area1),
           "mask_pix": int(m.sum()), "mask_beams": float(m.sum()) / area1, "scales": scales,
           "added_pix": int(added.sum()), "added_beams": float(added.sum()) / area1,
           "taken_pix": int(taken_all.sum()), "persist": persist}
    if return_taken:
        return added, out, taken_all
    return added, out


def _mu_ext(n_beam: float) -> float:
    """Leading large-N scale of the noise maximum, sqrt(2 ln N) (0 for N <= 1), not its exact mean."""
    n = float(n_beam)
    return math.sqrt(2.0 * math.log(n)) if n > 1.0 else 0.0


def _sigma_ext(n_beam: float) -> float:
    """Guard width pi / (sqrt 3 sqrt(2 ln N)), not the SD of a Gaussian maximum (infinite guard for N <= 1)."""
    n = float(n_beam)
    return math.pi / (math.sqrt(3.0) * math.sqrt(2.0 * math.log(n))) if n > 1.0 else math.inf


def fill_small_holes(mask: np.ndarray, max_pix: float) -> Tuple[np.ndarray, int]:
    """Fill enclosed holes smaller than ``max_pix`` pixels (one image beam).
    Where the mask and a growth meet, holes of one beam or more remain open.
    Returns (filled mask, filled pixels). Pure (scipy.ndimage)."""
    from scipy import ndimage
    m = np.asarray(mask, bool)
    holes = ndimage.binary_fill_holes(m) & ~m
    if not holes.any():
        return m.copy(), 0
    lab, n = ndimage.label(holes)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    small = np.isin(lab, [i for i in range(1, n + 1) if sizes[i] < float(max_pix)])
    return m | small, int(small.sum())


def stage_search(residual: np.ndarray, mask: np.ndarray, reference: np.ndarray, beam_major_rad: float,
                 beam_minor_rad: float, beam_pa_rad: float, cell_rad: float, factors: Sequence[int], *,
                 nsigma: float = STAGE_GROWTH_NSIGMA, margin: float = STAGE_GROWTH_MARGIN_SIGMA,
                 min_part_beams: float = STAGE_GROWTH_MIN_PART_BEAMS,
                 nsigma_ext: float = SEARCH_NSIGMA_EXT,
                 min_detached_beams: Optional[float] = None,
                 detached_at_level: bool = False,
                 regions_by_factor: Optional[Dict[int, np.ndarray]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Search a stage residual for candidate regions using the negative-floor guard.

    Per factor f of ``factors``: the residual (NaN without data) and the signal-free ``reference`` (the run's Stokes Q/V
    noise image on the same grid, NaN where the residual has none) smoothed to f x the beam; sigma_f the robust rms of
    the smoothed reference outside the mask grown by one beam; min_f the most negative smoothed residual over the
    searched pixels (finite, outside the mask), floor = |min_f| + ``margin`` (sigma_f). (a): the 8-connected parts at or
    above max(``nsigma``, floor) outside the mask that touch its 8-neighbours, each of at least ``min_part_beams``
    smoothed beams. (b): the >= ``nsigma`` components that do not touch the mask, taken when their peak reaches
    T_f = max(mu_ext + ``nsigma_ext`` sigma_ext over the searched beams, the largest |reference_f| / sigma_f, ``nsigma``)
    and exceeds the floor. Each taken region is grown by one beam of the image onto pixels with data.
    ``detached_at_level`` handles the gap between (a) and (b). A component at or above ``nsigma`` that
    touches the mask is left to (a) by (b), and (a) takes
    only its parts at the level that touch the mask; with this flag each 8-connected part at the level inside such a
    component that does not touch the mask is judged as a detached component of (b), with the same conditions (T_f, the
    floor, ``min_detached_beams``). Every part and component records the ``rule`` that judged it ("attached": (a),
    "detached": (b), "detached_at_level": the flag), and each factor ``taken_by_rule`` (pixels taken before the growth).
    Returns (the union of the regions outside the mask, record: per factor sigma, min_sigma, floor_sigma, level_sigma,
    threshold_sigma, n_beam, parts (peak_sigma, n_pix, beams, accepted, rule) and components (peak_sigma, n_pix, beams,
    taken, reason, rule), taken_by_rule, region_pix; detached_at_level). Pure; raises ValueError when the shapes
    differ."""
    res = np.asarray(residual, float)
    m = np.asarray(mask, bool)
    ref = np.asarray(reference, float)
    if res.shape != m.shape or ref.shape != m.shape:
        raise ValueError(f"residual {res.shape}, mask {m.shape} and reference {ref.shape} differ in shape")
    min_det = float(SEARCH_MIN_DETACHED_BEAMS if min_detached_beams is None else min_detached_beams)
    finite = np.isfinite(res)
    ref = np.where(finite, ref, np.nan)
    area1 = beam_area_pix(beam_major_rad, beam_minor_rad, cell_rad)
    grow1 = beam_fwhm_pix_from_area(area1)
    excl = grow_region(m, grow1)
    rim = grow_region(m, 1.5) & ~m
    out = np.zeros(m.shape, bool)
    rec: Dict[str, Any] = {"factors": [int(f) for f in factors], "nsigma": float(nsigma), "margin_sigma": float(margin),
                           "nsigma_ext": float(nsigma_ext), "min_detached_beams": min_det,
                           "detached_at_level": bool(detached_at_level), "scales": []}
    for f in factors:
        f = int(f)
        sm = smooth_to_beam(res, beam_major_rad, beam_minor_rad, beam_pa_rad, cell_rad, f)
        sq = smooth_to_beam(ref, beam_major_rad, beam_minor_rad, beam_pa_rad, cell_rad, f)
        area_f = area1 * f * f
        srec: Dict[str, Any] = {"factor": f, "sigma": None, "parts": [], "components": [], "region_pix": 0}
        rec["scales"].append(srec)
        qv = np.where(np.isfinite(sq) & ~excl, sq, np.nan)
        try:
            sig = float(robust_rms(qv))
        except ValueError:
            srec["note"] = "too few pixels for sigma"
            continue
        if not sig > 0:
            srec["note"] = "zero rms"
            continue
        srec["sigma"] = sig
        search = np.isfinite(sm) & ~m
        if not search.any():
            srec["note"] = "nothing searched"
            continue
        vmin = float(np.min(sm[search])) / sig
        floor = abs(vmin) + float(margin)
        level = max(float(nsigma), floor)
        n_beam = float(search.sum()) / area_f
        t_gauss = _mu_ext(n_beam) + float(nsigma_ext) * _sigma_ext(n_beam)
        q_ext = float(np.nanmax(np.abs(qv))) / sig if np.isfinite(qv).any() else 0.0
        thr = max(t_gauss, q_ext, float(nsigma))
        srec.update(min_sigma=_f(vmin), floor_sigma=_f(floor), level_sigma=_f(level), threshold_sigma=_f(thr),
                    n_beam=n_beam, gauss_extreme_sigma=_f(t_gauss), reference_extreme_sigma=_f(q_ext),
                    max_sigma=_f(float(np.max(sm[search])) / sig))
        take = np.zeros(m.shape, bool)
        by_rule = {"attached": 0, "detached": 0, "detached_at_level": 0}
        # (a) the parts touching the mask, at the level
        hi = np.isfinite(sm) & (sm >= level * sig) & ~m
        lab_a, _ = _label8(hi)
        for lid in np.unique(lab_a[rim]):
            if lid == 0:
                continue
            part = lab_a == lid
            ok = part.sum() >= float(min_part_beams) * area_f
            srec["parts"].append({"peak_sigma": float(np.nanmax(sm[part])) / sig, "n_pix": int(part.sum()),
                                  "beams": float(part.sum()) / area_f, "accepted": bool(ok), "rule": "attached"})
            if ok:
                take |= part
                by_rule["attached"] += int(part.sum())
        # (b) the components detached from the mask, against T_f and the floor
        lab_o, n_o = _label8(np.isfinite(sm) & (sm >= float(nsigma) * sig) & ~m)
        attached = set(int(x) for x in np.unique(lab_o[rim])) - {0}

        def judge(comp: np.ndarray, rule: str) -> None:
            pk = float(np.nanmax(sm[comp])) / sig
            size = float(comp.sum()) / area_f
            ok = pk >= thr and pk > floor and size >= min_det
            why = ("taken" if ok else (f"peak {pk:.2f} below T_f {thr:.2f}" if pk < thr else
                                       f"peak {pk:.2f} not above the floor {floor:.2f} (guard negative_floor)"
                                       if pk <= floor else
                                       f"covers {size:.2f} smoothed beams, fewer than {min_det:g} (a compact detached "
                                       "component: rule (1)'s)"))
            if ok or pk >= float(nsigma) + 0.5:
                srec["components"].append({"peak_sigma": pk, "n_pix": int(comp.sum()),
                                           "beams": float(comp.sum()) / area_f, "taken": bool(ok), "reason": why,
                                           "rule": rule})
            if ok:
                take[comp] = True
                by_rule[rule] += int(comp.sum())
        for lid in range(1, int(n_o) + 1):
            if lid in attached:
                continue
            judge(lab_o == lid, "detached")
        if detached_at_level and level > float(nsigma):
            # The parts at the level of an attached >= nsigma
            # component that do not touch the mask, which neither (a) (they do not touch it) nor (b) (their component
            # does) judged, are judged as detached components with the same conditions
            for lid in sorted(attached):
                lh, nh = _label8(hi & (lab_o == lid))
                for j in range(1, int(nh) + 1):
                    comp = lh == j
                    if (comp & rim).any():
                        continue                               # (a)'s part at the level
                    judge(comp, "detached_at_level")
        srec["taken_by_rule"] = by_rule
        if take.any():
            grown = grow_region(take, grow1) & finite & ~m          # Grow each region by one beam of the image.
            srec["region_pix"] = int(grown.sum())
            out |= grown
            if regions_by_factor is not None:
                regions_by_factor[int(f)] = grown
    rec["region_pix"] = int(out.sum())
    return out, rec


def clip_region(image: np.ndarray, residual: np.ndarray, reference: Optional[np.ndarray], mask: np.ndarray,
                beam_major_rad: float, beam_minor_rad: float, beam_pa_rad: float, cell_rad: float, *,
                k: float = CLIP_K, factor: int = CLIP_FACTOR) -> Tuple[np.ndarray, Dict[str, Any]]:
    """The region a candidate part is cut to before its support test: the stage ``image`` (restored, NaN without data) smoothed to ``factor`` x the beam, where it is
    >= ``k`` sigma_3, grown by one beam of the image. sigma_3 = the robust rms of ``reference`` (the run's Stokes Q/V
    noise image on the same grid, the copy of I removed; NaN where the residual has none) smoothed the same way, outside
    ``mask`` grown by one beam. Without a reference of the grid the residual smoothed the same way gives sigma_3
    (recorded: sigma_source). Returns (the region, record: k, factor, sigma_3, sigma_source, region_pix, image_pix).
    Pure; raises ValueError when the shapes differ."""
    img = np.asarray(image, float)
    res = np.asarray(residual, float)
    m = np.asarray(mask, bool)
    if img.shape != m.shape or res.shape != m.shape:
        raise ValueError(f"image {img.shape}, residual {res.shape} and mask {m.shape} differ in shape")
    area1 = beam_area_pix(beam_major_rad, beam_minor_rad, cell_rad)
    grow1 = beam_fwhm_pix_from_area(area1)
    rec: Dict[str, Any] = {"k": float(k), "factor": int(factor), "sigma_3": None, "sigma_source": None,
                           "region_pix": 0}
    finite = np.isfinite(res)
    if reference is not None and np.asarray(reference).shape == m.shape:
        src = np.where(finite, np.asarray(reference, float), np.nan)
        rec["sigma_source"] = "reference (Stokes Q/V)"
    else:
        src = res
        rec["sigma_source"] = "residual (no Stokes Q/V reference on the grid)"
    sq = smooth_to_beam(src, beam_major_rad, beam_minor_rad, beam_pa_rad, cell_rad, int(factor))
    out = np.zeros(m.shape, bool)
    try:
        sig = float(robust_rms(sq, exclude=grow_region(m, grow1)))
    except ValueError:
        rec["note"] = "too few pixels for sigma_3: nothing kept"
        return out, rec
    if not sig > 0:
        rec["note"] = "zero sigma_3: nothing kept"
        return out, rec
    rec["sigma_3"] = sig
    si = smooth_to_beam(np.where(np.isfinite(img), img, np.nan), beam_major_rad, beam_minor_rad, beam_pa_rad, cell_rad,
                        int(factor))
    core = np.isfinite(si) & (si >= float(k) * sig)
    out = grow_region(core, grow1)
    rec["region_pix"] = int(out.sum())
    rec["core_pix"] = int(core.sum())
    return out, rec


#: A component of a stage's growth that does not touch the mask (8-neighbours)
#: is added only when both tests pass: (1) its local Stokes I significance, Z_loc = (its largest smoothed residual) /
#: sigma_loc >= DETACHED_Z_LOC_MIN, sigma_loc the robust rms of the same smoothed residual over the annulus of its radii
#: about the mask's centroid, outside the mask grown by one beam and farther from the component than one smoothed-beam
#: FWHM; (2) the same component in the residuals of the two
#: halves of the data (``split_selections``: each half holds every array and configuration), each with
#: its largest value within one smoothed-beam FWHM of the full data's peak >= DETACHED_HALF_Z_MIN sigma_loc,i (the half
#: reproduces the full data's peak; along an extended component a half's own maximum may lie farther), and fluxes
#: that agree within DETACHED_FLUX_NSIGMA combined errors. A component either test rejects, or that cannot be tested,
#: is not added and is recorded as a candidate.
DETACHED_Z_LOC_MIN: float = 4.5
DETACHED_HALF_Z_MIN: float = 2.5
DETACHED_FLUX_NSIGMA: float = 3.0
DETACHED_ANNULUS_BEAMS_MIN: float = 50.0


def psf_at_peak(psf: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
    """The PSF normalised to 1 at its peak (NaN read as 0) and the (y, x) pixel of that peak, the centre about which
    ``subtract_shifted_psf`` places it. Raises ValueError when the PSF has no positive
    peak. Pure."""
    p = np.nan_to_num(np.asarray(psf, float))
    peak = float(p.max()) if p.size else 0.0
    if not peak > 0:
        raise ValueError("the PSF has no positive peak")
    k = int(np.argmax(p))
    return p / peak, (k // p.shape[1], k % p.shape[1])


def subtract_shifted_psf(residual: np.ndarray, psf: np.ndarray, psf_peak_yx: Tuple[int, int],
                         at_yx: Tuple[int, int], amp: float) -> None:
    """``residual[y, x] -= amp * psf[y - at_y + peak_y, x - at_x + peak_x]`` in place: the PSF with its peak moved to
    ``at_yx``. Only where the moved PSF lies on the image: the part beyond the image edge is cut and nothing wraps
    around. ``psf`` normalised to 1 at ``psf_peak_yx`` (``psf_at_peak``). Pure."""
    ny, nx = residual.shape
    dy, dx = int(psf_peak_yx[0]) - int(at_yx[0]), int(psf_peak_yx[1]) - int(at_yx[1])
    y0, y1 = max(0, -dy), min(ny, psf.shape[0] - dy)
    x0, x1 = max(0, -dx), min(nx, psf.shape[1] - dx)
    if y1 > y0 and x1 > x0:
        residual[y0:y1, x0:x1] -= float(amp) * psf[y0 + dy:y1 + dy, x0 + dx:x1 + dx]


@dataclass
class GrowthHalves:
    """Lazy readers on one grid. PSFs are in full-data, half A, half B order."""
    residuals: Callable[[], Tuple[np.ndarray, np.ndarray]]
    psfs: Callable[[], Sequence[np.ndarray]]

    def __call__(self):
        return self.residuals()


def _sky_model(residual, part, pos, psf, centre, sigma, beam_area):
    """Fit the accepted footprint only. The point limit preserves the native peak photometry."""
    ys, xs = np.nonzero(part & np.isfinite(residual))
    origin = (int(ys.min()), int(xs.min()))
    box = (slice(origin[0], ys.max() + 1), slice(origin[1], xs.max() + 1))
    data = residual[box]
    support = part[box] & np.isfinite(data)
    peak = (pos[0] - origin[0], pos[1] - origin[1])
    error = data.copy()
    subtract_shifted_psf(error, psf, centre, peak, data[peak])
    if sigma is None or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("no native local noise for the source model")
    limit = DETACHED_Z_LOC_MIN * sigma
    sum_limit = limit * math.sqrt(len(ys) * beam_area)

    def significant(err):
        return err.max() >= limit or err.sum() >= sum_limit

    if not significant(error[support]):
        return None, origin, box

    # A padded convolution on the footprint and its adjoint. Only PSF lags between
    # pixels in this box can enter the fit; retain the entire PSF for prediction.
    h, w = data.shape
    shape = (2 * h - 1, 2 * w - 1)
    try:
        from scipy.fft import next_fast_len
    except ImportError:  # exact padding also works with numpy alone
        pass
    else:
        shape = tuple(next_fast_len(n, real=True) for n in shape)
    dy, dx = [np.arange(max(1 - n, -c), min(n, s - c))
              for n, c, s in zip(data.shape, centre, psf.shape)]
    kernel = np.zeros(shape)
    kernel[np.ix_(dy % shape[0], dx % shape[1])] = psf[np.ix_(dy + centre[0], dx + centre[1])]
    transfer = np.fft.rfft2(kernel)
    adjoint = transfer.conj()
    lipschitz = np.abs(transfer).max() ** 2

    def apply(sky, operator):
        return np.fft.irfft2(np.fft.rfft2(sky, s=shape) * operator, s=shape)[:h, :w]

    # Accelerated projected least squares, stopped at the measured native noise.
    sky = np.zeros_like(data)
    trial = sky
    noise_norm = sigma * math.sqrt(len(ys))
    for k in range(128):
        error = np.where(support, data - apply(trial, transfer), 0.)
        update = np.where(support, np.maximum(0., trial + apply(error, adjoint) / lipschitz), 0.)
        trial = update + (k / (k + 3.)) * (update - sky)
        sky = update
        if np.linalg.norm(error) <= noise_norm:
            error = (data - apply(sky, transfer))[support]
            if np.linalg.norm(error) <= noise_norm and not significant(error):
                return sky, origin, box
    if significant((data - apply(sky, transfer))[support]):
        raise ValueError("accepted source model leaves significant native emission")
    return sky, origin, box


def _subtract_source(plane, psf, centre, model, origin, box, part, pos):
    """Predict with a linear convolution, fitting the image's flux units inside the accepted part."""
    work = plane.copy()
    if model is None:
        amp = float(plane[pos])
        subtract_shifted_psf(work, psf, centre, pos, amp)
        return work, amp
    try:
        from scipy.signal import oaconvolve
    except ImportError:  # numpy-only installation
        shape = tuple(a + b - 1 for a, b in zip(psf.shape, model.shape))
        response = np.fft.irfft2(np.fft.rfft2(psf, s=shape) * np.fft.rfft2(model, s=shape), s=shape)
    else:
        response = oaconvolve(psf, model, mode="full")
    y, x = centre
    h, w = model.shape
    inside = part[box] & np.isfinite(plane[box])
    template = response[y:y + h, x:x + w][inside]
    norm = np.dot(template, template)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("no measurable source response inside the footprint")
    scale = float(np.dot(plane[box][inside], template) / norm)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("no positive source amplitude inside the footprint")
    subtract_shifted_psf(work, response, centre, origin, scale)
    return work, scale * float(response[y + pos[0] - origin[0], x + pos[1] - origin[1]])


class DetachedGate:
    """The two tests of a detached component on one stage. ``residual`` (y, x) with NaN where there
    are no data, ``mask`` the stage's mask, ``beam`` (bmaj, bmin, bpa, cell) in radians, ``halves`` a callable
    returning the two half-data residuals on the same grid, loaded once for validation or PSF subtraction."""

    def __init__(self, residual: np.ndarray, mask: np.ndarray, beam: Tuple[float, float, float, float],
                 halves: Optional[Callable[[], Tuple[np.ndarray, np.ndarray]]] = None) -> None:
        self.residual = np.asarray(residual, float)
        self.mask = np.asarray(mask, bool)
        self.beam = tuple(float(b) for b in beam)
        self._sm: Dict[int, np.ndarray] = {}
        self.area1 = beam_area_pix(self.beam[0], self.beam[1], self.beam[3])
        self.fwhm1 = beam_fwhm_pix_from_area(self.area1)
        self._halves = halves
        self._split: Optional[Any] = None
        self._split_sm: Dict[int, List[np.ndarray]] = {}
        self._geometry: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._psfs = None
        self.subtraction_error = None

    def subtract_peak(self, part, row):
        """Subtract one shared sky distribution through each image's measured PSF."""
        _, pos = self._peak(self.residual, part)
        try:
            if pos is None:
                raise ValueError("no finite native peak in the accepted region")
            split = self._load_halves()
            if isinstance(split, str):
                raise ValueError(split)
            if self._psfs is None:
                if not isinstance(self._halves, GrowthHalves):
                    raise ValueError("missing growth PSFs")
                psfs = self._halves.psfs()
                if len(psfs) != 3 or any(np.shape(p) != part.shape for p in psfs):
                    raise ValueError("need the full and both half PSFs on the residual grid")
                self._psfs = [psf_at_peak(p) for p in psfs]
            planes = (self.residual, *split)
            if not all(np.isfinite(plane[pos]) for plane in planes):
                raise ValueError("no finite peak in all three residuals")
            sigma, _, _ = self.sigma_loc(self.residual, part, self.away(part, 1), 1)
            model, origin, box = _sky_model(self.residual, part, pos, *self._psfs[0], sigma, self.area1)
            fitted = [_subtract_source(plane, psf, centre, model, origin, box, part, pos)
                      for plane, (psf, centre) in zip(planes, self._psfs)]
        except Exception as ex:
            if _is_io_failure(ex):
                raise
            self.subtraction_error = str(ex)
            row["psf_subtraction_error"] = str(ex)
            return
        self.residual, a, b = [work for work, amp in fitted]
        self._split = (a, b)
        amps = [amp for work, amp in fitted]
        row["subtraction_model"] = "point" if model is None else "extended"
        row["subtracted_peak_yx"] = list(pos)
        row["subtracted_amplitudes"] = amps
        self._sm.clear()
        self._split_sm.clear()

    def _geom(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._geometry is None:
            ys, xs = np.nonzero(self.mask)
            if ys.size:
                yy, xx = np.ogrid[:self.mask.shape[0], :self.mask.shape[1]]
                r2 = ((yy - ys.mean()) ** 2 + (xx - xs.mean()) ** 2).astype(np.float32)
            else:
                r2 = np.zeros(self.mask.shape, np.float32)
            self._geometry = (r2, ~grow_region(self.mask, self.fwhm1))
        return self._geometry

    def smoothed(self, f: int) -> np.ndarray:
        """The residual smoothed to f x the beam (kept for the stage)."""
        f = int(f)
        if f not in self._sm:
            self._sm[f] = smooth_to_beam(self.residual, *self.beam, f)
        return self._sm[f]

    def judge_at(self, part: np.ndarray, factors: Sequence[int]) -> Dict[str, Any]:
        """Both tests at each of ``factors`` (the scales at which the part was found), smallest first; the part passes
        when both tests pass at one scale. Returns that scale's record, else the record of the scale with the largest
        Z_loc, with every scale's numbers under ``by_factor``."""
        rows = []
        for f in sorted(set(int(x) for x in factors)):
            rows.append(self.judge(part, f, self.smoothed(f)))
            if rows[-1]["accepted"]:
                break
        pick = rows[-1] if rows[-1]["accepted"] else max(rows, key=lambda r: -math.inf if r["z_loc"] is None
                                                          else r["z_loc"])
        return dict(pick, by_factor=[{k: r.get(k) for k in ("factor", "z_loc", "sigma_loc", "accepted", "reason")}
                                     for r in rows])

    def away(self, part: np.ndarray, f: int) -> np.ndarray:
        """The pixels farther from ``part`` than one smoothed-beam FWHM (f x the beam's), where its noise is measured."""
        return ~grow_region(np.asarray(part, bool), self.fwhm1 * int(f))

    def sigma_loc(self, sm: np.ndarray, part: np.ndarray, away: np.ndarray, f: int
                  ) -> Tuple[Optional[float], int, List[float]]:
        """The robust rms of ``sm`` over the annulus of the part's radii from the mask's centroid, outside the mask
        grown by one beam and within ``away`` (the part itself never enters its own noise). An annulus holding fewer
        pixels than DETACHED_ANNULUS_BEAMS_MIN smoothed beams (f x the beam) is widened on both sides by one
        smoothed-beam FWHM at a time until it does; when the image ends first there is no local rms. Returns the rms,
        the annulus's size and its inner and outer radii (pixels)."""
        r2, outside = self._geom()
        rr = np.sqrt(r2[part].astype(float))
        lo, hi = float(rr.min()), float(rr.max())
        base = outside & away & np.isfinite(sm)
        need = DETACHED_ANNULUS_BEAMS_MIN * self.area1 * int(f) ** 2
        step = self.fwhm1 * int(f)
        r_end = math.sqrt(float(r2.max()))
        while True:
            ann = base & (r2 >= lo * lo) & (r2 <= hi * hi)
            n = int(ann.sum())
            if n >= need:
                break
            if lo <= 0.0 and hi >= r_end:
                return None, n, [lo, hi]
            lo, hi = max(0.0, lo - step), hi + step
        try:
            sig = float(robust_rms(sm, exclude=~ann))
        except ValueError:
            return None, n, [lo, hi]
        return (sig if sig > 0 else None), n, [lo, hi]

    @staticmethod
    def _peak(sm: np.ndarray, part: np.ndarray) -> Tuple[Optional[float], Optional[Tuple[int, int]]]:
        v = np.where(part & np.isfinite(sm), sm, -np.inf)
        i = int(np.argmax(v))
        if not np.isfinite(v.flat[i]):
            return None, None
        y, x = np.unravel_index(i, v.shape)
        return float(v.flat[i]), (int(y), int(x))

    def _load_halves(self):
        if self._split is None:
            try:
                if self._halves is None:
                    raise ValueError("no split-data residuals for this stage")
                a, b = self._halves()
                if np.shape(a) != self.mask.shape or np.shape(b) != self.mask.shape:
                    raise ValueError("the split-data residuals are not on the stage's grid")
                self._split = (np.asarray(a, float), np.asarray(b, float))
            except Exception as ex:                       # recorded; the component is then not added
                if _is_io_failure(ex):
                    raise
                self._split = str(ex) or type(ex).__name__
        return self._split

    def _halves_smoothed(self, f: int) -> Any:
        split = self._load_halves()
        if isinstance(split, str):
            return split
        if f not in self._split_sm:
            bmaj, bmin, bpa, cell = self.beam
            self._split_sm[f] = [smooth_to_beam(h, bmaj, bmin, bpa, cell, f) for h in split]
        return self._split_sm[f]

    def judge(self, part: np.ndarray, f: int, sm: np.ndarray) -> Dict[str, Any]:
        """Test (1), then test (2) when (1) passes. Returns the record of the component (accepted, reason, the numbers
        of both tests); position in (y, x) pixels."""
        part = np.asarray(part, bool)
        row = self._local_test(part, int(f), sm)
        return row if "reason" in row else self._split_test(part, int(f), row)

    def _local_test(self, part, f, sm):
        row: Dict[str, Any] = {"factor": f, "n_pix": int(part.sum()), "accepted": False, "z_loc": None,
                               "sigma_loc": None, "peak_yx": None, "halves": []}
        if not part.any():
            return dict(row, reason="empty component")
        away = self.away(part, f)
        sig, nann, radii = self.sigma_loc(sm, part, away, f)
        pk, pos = self._peak(sm, part)
        row.update(sigma_loc=sig, annulus_pix=nann, annulus_radii_pix=radii, peak_yx=None if pos is None else list(pos))
        if sig is None or pk is None:
            return dict(row, reason="no local rms or no data in the component")
        row["z_loc"] = pk / sig
        if not row["z_loc"] >= DETACHED_Z_LOC_MIN:
            return dict(row, reason="local significance %.2f < %g" % (row["z_loc"], DETACHED_Z_LOC_MIN))
        return row

    def _split_test(self, part, f, row):
        pos = row["peak_yx"]
        away = self.away(part, f)
        halves = self._halves_smoothed(f)
        if isinstance(halves, str):
            return dict(row, reason="split data not tested: " + halves)
        area_f = self.area1 * f * f
        n_f = float(part.sum()) / area_f
        width = self.fwhm1 * f
        yy, xx = np.ogrid[:part.shape[0], :part.shape[1]]
        near = part & ((yy - pos[0]) ** 2 + (xx - pos[1]) ** 2 <= width * width)
        hs = []
        for h in halves:
            s_i, _, _ = self.sigma_loc(h, part, away, f)
            p_i, q_i = self._peak(h, near)
            d_i = None if q_i is None else math.hypot(q_i[0] - pos[0], q_i[1] - pos[1])
            hs.append({"sigma_loc": s_i, "z_loc": None if (s_i is None or p_i is None) else p_i / s_i,
                       "peak_yx": None if q_i is None else list(q_i), "distance_pix": d_i,
                       "flux": float(np.nansum(np.where(part, h, 0.0))) / area_f,
                       "error": None if s_i is None else s_i * math.sqrt(n_f)})
        row["halves"] = hs
        if any(h["z_loc"] is None or h["error"] is None or h["distance_pix"] is None for h in hs):
            return dict(row, reason="split data not tested: no local rms or no data in a half")
        diff = abs(hs[0]["flux"] - hs[1]["flux"])
        lim = DETACHED_FLUX_NSIGMA * math.hypot(hs[0]["error"], hs[1]["error"])
        row.update(flux_difference=diff, flux_limit=lim, smoothed_beam_fwhm_pix=width)
        if min(h["z_loc"] for h in hs) < DETACHED_HALF_Z_MIN:
            return dict(row, reason="split data: a half below %g sigma_loc" % DETACHED_HALF_Z_MIN)
        if diff > lim:
            return dict(row, reason="split data: the fluxes of the halves disagree")
        return dict(row, accepted=True, reason="both tests passed")


@dataclass
class _SearchJudge:
    gate: DetachedGate
    regions: Dict[int, np.ndarray]

    def __call__(self, part, f, sm):
        found = [k for k, region in self.regions.items() if np.shape(region) == part.shape and (region & part).any()]
        return self.gate.judge_at(part, found) if found else self.gate.judge(part, f, sm)


def detached_judge(gate: DetachedGate, search_regions: Dict[int, np.ndarray]) -> _SearchJudge:
    """Bind the stage's gate to the scales that discovered its search candidates."""
    return _SearchJudge(gate, search_regions)


#: EBs of one array whose longest baselines lie within this factor of the
#: shortest of them form one configuration: their beams differ by less than the smallest smoothing (3 beams) of the
#: tests, so either half recovers a component as the other does.
SPLIT_CONFIG_RATIO: float = 2.0


def split_selections(starts: Dict[Tuple[int, int], float],
                     arrays: Optional[Dict[int, Tuple[Tuple[float, ...], float]]] = None) -> List[Dict[str, str]]:
    """The two halves of the data for testing detached components, so that each half holds every array and
    configuration of the data. ``starts`` maps (observation id, scan) to the scan's start time; ``arrays`` maps an
    observation id to (its dish diameters, its longest baseline); without it all EBs are one configuration. A
    configuration is the EBs of one set of dish diameters whose longest baselines lie within SPLIT_CONFIG_RATIO of the
    shortest of them. Two or more EBs of a configuration are dealt to the halves in turn (in order of longest baseline,
    then time), the turn running on from one configuration to the next (largest dishes and shortest baselines first);
    a configuration of one EB gives each half one of the two halves (in time) of its scans. A single-scan
    configuration raises ValueError because the scan cannot enter both halves. A half is a list of scans
    when the scan numbers are distinct across EBs, else a list of EBs.
    """
    first: Dict[int, float] = {}
    for (eb, _), t in starts.items():
        first[eb] = min(first.get(eb, t), t)
    arrays = arrays or {}

    def info(eb: int) -> Tuple[Tuple[float, ...], float]:
        d, lb = arrays.get(eb, ((), 0.0))
        return tuple(sorted(float(x) for x in d)), float(lb)
    by_dish: Dict[Tuple[float, ...], List[int]] = {}
    for eb in first:
        by_dish.setdefault(info(eb)[0], []).append(eb)
    configs: List[List[int]] = []
    for dish in sorted(by_dish, key=lambda d: (-max(d) if d else 0.0, d)):
        ebs = sorted(by_dish[dish], key=lambda e: (info(e)[1], first[e], e))
        for e in ebs:
            if configs and configs[-1][0] in by_dish[dish] and info(e)[1] <= SPLIT_CONFIG_RATIO * info(configs[-1][0])[1]:
                configs[-1].append(e)
            else:
                configs.append([e])
    halves: Tuple[List[Tuple[int, int]], List[Tuple[int, int]]] = ([], [])
    turn = 0
    for cfg in configs:
        if len(cfg) == 1:
            scans = sorted((k for k in starts if k[0] == cfg[0]), key=lambda k: (starts[k], k))
            if len(scans) == 1:
                raise ValueError(f"configuration of EB {cfg[0]} has only one scan ({scans[0][1]})")
            mid = (len(scans) + 1) // 2
            halves[turn % 2].extend(scans[:mid])
            halves[(turn + 1) % 2].extend(scans[mid:])
            turn += len(scans) % 2
            continue
        for e in cfg:
            halves[turn % 2].extend(sorted(k for k in starts if k[0] == e))
            turn += 1
    if not (halves[0] and halves[1]):
        raise ValueError("fewer than two EBs and fewer than two scans")
    numbers = [sc for (_, sc) in starts]
    if len(set(numbers)) == len(numbers):
        return [{"scan": ",".join(str(sc) for sc in sorted(sc for (_, sc) in h))} for h in halves]
    ebs = [sorted(set(eb for (eb, _) in h)) for h in halves]
    if set(ebs[0]) & set(ebs[1]):
        raise ValueError("scan numbers repeat across EBs: an EB's scans cannot be split")
    return [{"observation": ",".join(str(e) for e in grp)} for grp in ebs]


def eb_arrays(vis: str, starts: Dict[Tuple[int, int], float]) -> Dict[int, Tuple[Tuple[float, ...], float]]:
    """For each observation id of ``starts``: the dish diameters (m, rounded to 0.1) of the antennas of its scans and
    the longest baseline (m) between them, from the MS metadata and the ANTENNA table (no visibility is read)."""
    from casatools import msmetadata as _msmd, table as _table
    tb = _table()
    tb.open(os.path.join(str(vis), "ANTENNA"))
    try:
        pos = np.asarray(tb.getcol("POSITION"), float).T
        dish = np.asarray(tb.getcol("DISH_DIAMETER"), float)
    finally:
        tb.close()
    md = _msmd()
    md.open(str(vis))
    try:
        out: Dict[int, Tuple[Tuple[float, ...], float]] = {}
        for eb in sorted(set(eb for (eb, _) in starts)):
            ants = sorted(set(int(a) for (o, sc) in starts if o == eb for a in md.antennasforscan(sc, obsid=eb)))
            p = pos[ants]
            lb = float(np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(-1)).max()) if len(ants) > 1 else 0.0
            out[eb] = (tuple(sorted(set(round(float(dish[a]), 1) for a in ants))), lb)
    finally:
        md.close()
    return out


def scan_starts(vis: str, selection: Dict[str, Any]) -> Dict[Tuple[int, int], float]:
    """The start time of each (observation id, scan) of ``vis`` under the MS ``selection`` (field, spw, scan,
    observation), from the MS metadata (no visibility is read)."""
    from casatools import ms as _ms, msmetadata as _msmd
    mt = _ms()
    mt.open(vis)
    try:
        if selection:
            mt.msselect(dict(selection))
        idx = mt.msselectedindices()
    finally:
        mt.close()
    md = _msmd()
    md.open(vis)
    try:
        def ids(key: str) -> List[int]:
            return [int(v) for v in np.atleast_1d(idx.get(key, [])) if int(v) >= 0]
        obs = ids("observationid") or list(range(int(md.nobservations())))
        fields, spws, scans_sel = ids("field"), ids("spw"), set(ids("scan"))
        starts: Dict[Tuple[int, int], float] = {}
        for o in obs:
            scans = set(int(v) for v in md.scannumbers(obsid=o))
            if fields:
                scans &= set(int(v) for f in fields for v in md.scansforfield(f, obsid=o))
            if spws:
                scans &= set(int(v) for w in spws for v in md.scansforspw(w, obsid=o))
            if scans_sel:
                scans &= scans_sel
            for sc in scans:
                t = np.asarray(md.timesforscan(sc, obsid=o), float)
                if t.size:
                    starts[(int(o), int(sc))] = float(t.min())
    finally:
        md.close()
    return starts


def split_residuals(image_path: str, directory: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """The residuals of the two halves of the data (``split_selections``) for the stage image ``image_path``: the
    image's own tclean call (from the image's history) on each half with niter 0 and the stage's model, read as
    ``read_stage_images`` reads a residual ((y, x), NaN outside the pixel mask), scaled to the full data's beam area."""
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        return _split_residuals(image_path, tmp, [])


def _split_residuals(image_path, tmp, psf_paths):
    import ast
    from casatasks import tclean
    from casatools import image as _image, quanta as _quanta
    ia, qa = _image(), _quanta()
    ia.open(str(image_path))
    try:
        hist = ia.history(list=False)
        full_beam = ia.restoringbeam()
        cs = ia.coordsys()
        try:
            direction = cs.referencevalue(type="direction")["numeric"]
            centre = "%s %.17grad %.17grad" % (cs.referencecode(type="direction")[0], direction[0], direction[1])
            spectral = cs.referencevalue(type="spectral", format="q")["quantity"]["*1"]
        finally:
            cs.done()
    finally:
        ia.close()
    names = set(("vis field spw timerange uvrange antenna scan observation intent datacolumn imsize cell phasecenter "
                 "projection specmode reffreq gridder mosweight normtype pblimit deconvolver scales nterms weighting "
                 "robust uvtaper wprojplanes").split())
    kw: Dict[str, Any] = {}
    for line in hist:
        if line.strip() == "taskname=tclean":
            kw = {}
            continue
        k, sep, v = line.partition("=")
        if sep and k.strip() in names:
            try:
                kw[k.strip()] = ast.literal_eval(v.strip())
            except (ValueError, SyntaxError):
                kw[k.strip()] = v.strip()
    if not {"vis", "imsize", "cell"} <= set(kw):
        raise ValueError("the stage image has no tclean history")
    # the halves on the stage image's grid and the model's reference frequency, whatever the data selected
    if not kw.get("phasecenter"):
        kw["phasecenter"] = centre
    if not kw.get("reffreq"):
        kw["reffreq"] = "%.17g%s" % (spectral["value"], spectral["unit"])
    base, sep, suffix = str(image_path).rpartition(".image")
    if not sep:
        raise ValueError("cannot find the stage model beside " + str(image_path))
    nterms = int(kw.get("nterms", 1) or 1) if suffix else 1
    models = [base + ".model" + (".tt%d" % i if suffix else "") for i in range(nterms)]
    if not all(os.path.isdir(p) for p in models):
        raise ValueError("the stage model is missing")
    starts = scan_starts(str(kw["vis"]), {k: kw[k] for k in ("field", "spw", "scan", "observation") if kw.get(k)})

    def area(b: Dict[str, Any]) -> float:
        return qa.convert(b["major"], "rad")["value"] * qa.convert(b["minor"], "rad")["value"]
    out = []
    psf_paths.append(base + ".psf" + suffix)
    for i, sel in enumerate(split_selections(starts, eb_arrays(str(kw["vis"]), starts))):
        dest = os.path.join(tmp, "half%d" % i)
        tclean(**dict(kw, **sel, imagename=dest, niter=0, startmodel=models, stokes="I", savemodel="none",
                      calcres=True, calcpsf=True, interactive=False, parallel=False))
        ia.open(dest + ".image" + suffix)
        try:
            ratio = area(full_beam) / area(ia.restoringbeam())
        finally:
            ia.close()
        out.append(read_image_plane(dest + ".residual" + suffix) * ratio)
        psf_paths.append(dest + ".psf" + suffix)
    return out[0], out[1]


@dataclass
class _CandidatePart:
    pixels: np.ndarray
    factor: int
    row: Dict[str, Any]
    detected: bool = True

    def mask(self, shape):
        region = np.zeros(shape, bool)
        region.flat[self.pixels] = True
        return region


def _rediscovered_parts(gate, pending, fresh, records):
    """Only a new peak inside a still-pending footprint of the same origin and search scale can enter."""
    groups = {}
    for part in pending:
        key = (part.row.get("origin"), part.row.get("search_factor"))
        groups.setdefault(key, []).append(part)
    by_rule = {}
    for part in fresh:
        key = (part.row.get("origin"), part.row.get("search_factor"))
        by_rule.setdefault(key, []).append(part)
    remaining = []
    for key, parts in groups.items():
        owner = np.zeros(gate.mask.shape, dtype=np.int32)
        for i, part in enumerate(parts, 1):
            owner.flat[part.pixels] = i
        matched = set()
        for part in by_rule.get(key, ()):
            _, pos = gate._peak(gate.smoothed(part.factor), part.mask(owner.shape))
            i = owner[pos] if pos is not None else 0
            if not i:
                continue
            if i in matched:  # the discovery footprint split
                part.row["part"] = len(records) + 1
                records.append(part.row)
            else:
                number = parts[i - 1].row["part"]
                part.row["part"] = number
                records[number - 1] = part.row
            matched.add(i)
            remaining.append(part)
        for i, part in enumerate(parts, 1):
            if i not in matched:
                part.detected = False
                remaining.append(part)
    return remaining


def _select_candidates(gate, pending, discover, records):
    """Re-rank the remaining parts after every accepted component."""
    rim = grow_region(gate.mask, 1.5) & ~gate.mask
    kept = []
    while pending:
        ranked = []
        for part in pending:
            f = part.factor
            region = part.mask(rim.shape)
            touches = bool(rim.flat[part.pixels].any())
            if gate.subtraction_error is None:
                row = gate._local_test(region, f, gate.smoothed(f))
                if not part.detected:
                    row.update(accepted=False, reason="below discovery criteria after PSF subtraction")
                elif touches:
                    # AJISAI's attached parts require variance support but no split-data test.
                    row.update(accepted=True, reason="supported component touches the mask")
            else:
                row = dict(factor=f, n_pix=len(part.pixels), accepted=False, peak_yx=None, z_loc=None,
                           sigma_loc=None, halves=[], reason="PSF retest unavailable: " + gate.subtraction_error)
            row["touches_mask"] = touches
            ranked.append((row, part))
        ranked.sort(key=lambda item: item[0]["z_loc"] if item[0]["z_loc"] is not None else -math.inf, reverse=True)
        pending = []
        for i, (row, part) in enumerate(ranked):
            region = part.mask(rim.shape)
            if "reason" not in row:
                row = gate._split_test(region, part.factor, row)
            part.row["psf_retest" if row["touches_mask"] else "detached_gate"] = row
            if "search_factor" in part.row and not row["touches_mask"]:
                row["by_factor"] = [{k: row[k] for k in ("factor", "z_loc", "sigma_loc", "accepted", "reason")}]
            if row["accepted"]:
                kept.append(part)
                pending = [p for _, p in ranked[i + 1:]]
                if pending or not row["touches_mask"]:
                    gate.subtract_peak(region, row)
                break
            part.row["detached_rejected" if not row["touches_mask"] else "psf_rejected"] = True
        if pending and gate.subtraction_error is None:
            pending = _rediscovered_parts(gate, pending, discover(), records)
    return kept


def candidate_growth(residual: np.ndarray, mask: np.ndarray, candidates: np.ndarray, beam_major_rad: float,
                     beam_minor_rad: float, beam_pa_rad: float, cell_rad: float, *,
                     factors: Sequence[int] = CANDIDATE_FACTORS,
                     z_min: float = CANDIDATE_Z_MIN,
                     origins: Optional[Dict[str, np.ndarray]] = None,
                     clip: Optional[np.ndarray] = None, clip_k: Optional[float] = None,
                     added_by_origin: Optional[Dict[str, np.ndarray]] = None,
                     detached_gate: Optional[Callable[[np.ndarray, int, np.ndarray], Dict[str, Any]]] = None,
                     rediscover: Optional[Callable] = None
                     ) -> Tuple[np.ndarray, Dict[str, Any]]:
    """The candidate parts a stage residual supports.

    ``candidates`` (bool, the residual's shape): the candidate regions rasterised on the stage's grid. For each look s
    of ``factors`` the residual (NaN without data) is smoothed to s x the beam (``smooth_to_beam``; s = 1: as it is);
    sigma_s is the robust rms of that smoothed residual over its finite pixels outside the mask grown by one beam of
    the image and outside every candidate pixel (so that the candidates do not raise it). Each 8-connected part of
    ``candidates`` outside ``mask`` is judged on its pixels with data at each look, u = r_s / sigma_s: the variance
    excess z_s = (mean u^2 - 1) x sqrt(N_s / 2), N_s = their number / the s-beam's area, at least 1 (pure noise gives
    about 0; positive structure and its bowl both count); z = the largest z_s; a part with z >= ``z_min`` is supported.
    The mean, z_mean,s = mean u x sqrt(N_s), is recorded only. Returns (the supported pixels with data outside the mask,
    record: factors, statistic, sigma per look, z_min, per part n_pix, n_data_pix, z, z_by_scale, z_mean,
    z_mean_by_scale, supported and per recorded threshold whether it passes; supported_pix, supported_beams (image
    beams)). Pure; raises ValueError when the shapes differ.

    ``clip`` (bool, the residual's shape; e.g.
    ``clip_region``) cuts each part before its test: each 8-connected part of an origin is cut to ``clip`` and every
    8-connected piece left is judged alone; a row records n_pix_before_clip (its part's pixels before the clip),
    pre_clip_part, clip_k, and a part the clip removes entirely gets a row with n_pix 0 and clipped_away.
    ``added_by_origin`` receives the accepted pixels per origin. With a stage's ``detached_judge`` or
    ``DetachedGate.judge``, candidates from all origins and search scales share working residuals. After
    subtraction, ``rediscover(work)`` supplies the new (candidate union, origins, search regions by scale, clip).
    Caller-supplied footprints are fixed when no search is supplied. Support is remeasured in either case."""
    m = np.asarray(mask, bool)
    beam = (beam_major_rad, beam_minor_rad, beam_pa_rad, cell_rad)
    search_regions = {}
    if isinstance(detached_gate, _SearchJudge):
        gate, search_regions = detached_gate.gate, detached_gate.regions
    else:
        gate = getattr(detached_gate, "__self__", None)
    sequential = isinstance(gate, DetachedGate)
    if not sequential:
        gate = DetachedGate(residual, m, beam)

    def discover(candidates, origins, regions, clip):
        return _candidate_parts(gate, candidates, origins, regions, clip, clip_k, factors, z_min)

    parts, rec = discover(candidates, origins, search_regions, clip)
    if sequential:
        def again():
            inputs = rediscover(gate.residual) if rediscover else (candidates, origins, search_regions, clip)
            return discover(*inputs)[0]
        parts = _select_candidates(gate, parts, again, rec["parts"])
    elif detached_gate is not None:
        # A caller-provided single-part predicate has no working images or PSFs.
        touch = grow_region(m, 1.5)
        kept = []
        for part in parts:
            if not touch.flat[part.pixels].any():
                row = detached_gate(part.mask(m.shape), part.factor, gate.smoothed(part.factor))
                part.row["detached_gate"] = row
                if not row.get("accepted"):
                    part.row["detached_rejected"] = True
                    continue
            kept.append(part)
        parts = kept
    out = np.zeros(m.shape, bool)
    if added_by_origin is not None:
        for row in rec["parts"]:
            key = row.get("origin", "caller")
            if row["supported"] and key not in added_by_origin:
                added_by_origin[key] = np.zeros(m.shape, bool)
    for part in parts:
        out.flat[part.pixels] = True
        if added_by_origin is not None:
            key = part.row.get("origin", "caller")
            added_by_origin[key].flat[part.pixels] = True
    rec.update(supported_pix=int(out.sum()), supported_beams=float(out.sum()) / gate.area1)
    return out, rec


def _candidate_parts(gate, candidates, origins, search_regions, clip, clip_k, factors, z_min):
    res, m = gate.residual, gate.mask
    c = np.asarray(candidates, bool)
    cl = None if clip is None else np.asarray(clip, bool)
    if cl is not None and cl.shape != m.shape:
        raise ValueError("clip must have the residual's shape")
    if res.shape != m.shape or c.shape != m.shape:
        raise ValueError(f"residual {res.shape}, mask {m.shape} and candidates {c.shape} differ in shape")
    area1 = gate.area1
    exclude = grow_region(m, gate.fwhm1) | c
    looks: List[Tuple[int, np.ndarray, Optional[float], float]] = []
    rec: Dict[str, Any] = {"factors": [int(f) for f in factors], "statistic": CANDIDATE_STAT, "z_min": float(z_min),
                           "sigma": {}, "parts": [],
                           "candidate_pix": int(c.sum()), "supported_pix": 0, "supported_beams": 0.0}
    if cl is not None:
        rec["clip_k"] = None if clip_k is None else float(clip_k)
    for f in factors:
        f = int(f)
        sm = gate.smoothed(f)
        try:
            sig: Optional[float] = float(robust_rms(sm, exclude=exclude))
        except ValueError:
            sig = None
        if sig is not None and not sig > 0:
            sig = None
        rec["sigma"][str(f)] = sig
        looks.append((f, sm, sig, area1 * f * f))
    parts = []
    if all(lk[2] is None for lk in looks):
        rec["note"] = "too few pixels or zero rms at every look"
        return parts, rec
    # Find 8-connected parts separately for each origin so a region of one origin cannot ride on another's support.
    groups = [(name, None, region) for name, region in (origins or {None: c}).items()
              if name != "search" or not search_regions]
    if origins and "search" in origins:
        groups.extend(("search", f, region) for f, region in sorted(search_regions.items()))
    parts_list = []
    for name, scale, region in groups:
        reg = np.asarray(region, bool) & ~m
        info = {"search_factor": scale} if scale is not None else {}
        lab, n = _label8(reg)
        for lid in range(1, int(n) + 1):
            part = lab == lid
            if cl is None:
                parts_list.append((name, part, info))
                continue
            # the clip; each piece left is judged alone
            info = dict(info, n_pix_before_clip=int(part.sum()), pre_clip_part=f"{name}:{lid}" if name else str(lid),
                        clip_k=rec.get("clip_k"))
            lab2, n2 = _label8(part & cl)
            if n2 == 0:
                parts_list.append((name, np.zeros(m.shape, bool), dict(info, clipped_away=True)))
            for j in range(1, int(n2) + 1):
                parts_list.append((name, lab2 == j, info))
    for name, part, info in parts_list:
        row: Dict[str, Any] = {"part": len(rec["parts"]) + 1, "n_pix": int(part.sum()), "z": None, "z_by_scale": {},
                               "z_mean": None, "z_mean_by_scale": {}, "supported": False}
        if name is not None:
            row["origin"] = name
        row.update(info)
        best: Optional[float] = None
        best_factor = None
        data_any = np.zeros(m.shape, bool)
        for f, sm, sig, area_f in looks:
            data = part & np.isfinite(sm)
            z = zm = None
            if sig is not None and data.any():
                nb = max(1.0, float(data.sum()) / area_f)
                u = sm[data] / sig
                z = float((np.mean(u * u) - 1.0) * math.sqrt(nb / 2.0))
                zm = float(u.mean() * math.sqrt(nb))
                data_any |= data
            row["z_by_scale"][str(f)] = z
            row["z_mean_by_scale"][str(f)] = zm
            if z is not None and (best is None or z > best):
                best = z
                best_factor = f
            if zm is not None and (row["z_mean"] is None or zm > row["z_mean"]):
                row["z_mean"] = zm
        row["n_data_pix"] = int(data_any.sum())
        if best is not None:
            row.update(z=best, supported=bool(best >= float(z_min)),
                       passes={f"{t:g}": bool(best >= t) for t in CANDIDATE_Z_RECORDED})
            if best >= float(z_min):
                take = part & np.isfinite(res) & ~m
                if take.any():
                    # A caller footprint overlapping the stage search is also judged at the scales that found it.
                    found = ([row["search_factor"]] if "search_factor" in row else
                             [f for f, region in sorted(search_regions.items()) if (take & region).any()])
                    pixels = np.flatnonzero(take)
                    for f in found or [None]:
                        decision = dict(row, part=len(rec["parts"]) + 1)
                        if f is not None:
                            decision["search_factor"] = f
                        parts.append(_CandidatePart(pixels, best_factor if f is None else f, decision))
                        rec["parts"].append(decision)
                    continue
        rec["parts"].append(row)
    return parts, rec


# ============================================================================
# CRTF of a pixel region
# ============================================================================

@dataclass
class SinProjection:
    """Pixel -> world mapping of a SIN-projected image (what CASA writes for interferometric images).

    ``ref_pix`` = (x, y) 0-based, ``ref_radec`` in rad, ``incr`` = (d RA-axis, d Dec-axis) in rad per pixel (the RA
    increment is negative for the usual east-left image).
    """
    ref_pix: Tuple[float, float]
    ref_radec: Tuple[float, float]
    incr: Tuple[float, float]

    def pix2world(self, x, y):
        """(ra, dec) in rad, RA in [0, 2 pi), of the pixel coordinates ``x``, ``y`` (0-based, scalars or arrays)."""
        l = (np.asarray(x, float) - self.ref_pix[0]) * self.incr[0]
        m = (np.asarray(y, float) - self.ref_pix[1]) * self.incr[1]
        a0, d0 = self.ref_radec
        n = np.sqrt(np.clip(1.0 - l * l - m * m, 0.0, None))
        dec = np.arcsin(m * math.cos(d0) + n * math.sin(d0))
        ra = a0 + np.arctan2(l, n * math.cos(d0) - m * math.sin(d0))
        return np.mod(ra, 2.0 * math.pi), dec


def _as_pix2world(pix2world) -> Callable:
    f = getattr(pix2world, "pix2world", pix2world)
    if not callable(f):
        raise TypeError("pix2world must be a callable (x, y) -> (ra, dec) or have a pix2world method")
    return f


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill holes: background not 4-connected to the border joins the region (safe side for a mask)."""
    nd = _ndimage()
    if nd is not None:
        return nd.binary_fill_holes(mask)
    bg = ~mask                                                     # pragma: no cover - without scipy only
    reach = np.zeros_like(mask)
    reach[0, :] = bg[0, :]; reach[-1, :] = bg[-1, :]; reach[:, 0] = bg[:, 0]; reach[:, -1] = bg[:, -1]
    while True:
        grown = _neighbours4(reach) & bg
        if (grown == reach).all():
            return ~reach
        reach = grown


def _label4(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """4-connected component labels (1..n)."""
    nd = _ndimage()
    if nd is not None:
        lab, n = nd.label(mask)            # the default 2-D structure is the 4-connected cross
        return lab, int(n)
    lab = np.zeros(mask.shape, int)                                # pragma: no cover - without scipy only
    n = 0
    ny, nx = mask.shape
    for y0, x0 in zip(*np.nonzero(mask)):
        if lab[y0, x0]:
            continue
        n += 1
        lab[y0, x0] = n
        stack = [(y0, x0)]
        while stack:
            y, x = stack.pop()
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < ny and 0 <= xx < nx and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = n
                    stack.append((yy, xx))
    return lab, n


def _trace_outlines(comp: np.ndarray) -> List[np.ndarray]:
    """Closed outlines along pixel edges, region on the left (counter-clockwise for x right, y up); vertices are
    pixel-corner indices (i, j) = corner at pixel coordinates (i - 0.5, j - 0.5). At a vertex with two ways out the
    left turn is taken, which keeps diagonally touching parts apart."""
    p = np.pad(comp, 1)
    inside = p[1:-1, 1:-1]
    edges: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}

    def add(sel, start, end):
        ys, xs = np.nonzero(sel)
        for y, x in zip(ys.tolist(), xs.tolist()):
            edges.setdefault(start(x, y), []).append(end(x, y))

    add(inside & ~p[:-2, 1:-1], lambda x, y: (x, y), lambda x, y: (x + 1, y))                 # below empty
    add(inside & ~p[1:-1, 2:], lambda x, y: (x + 1, y), lambda x, y: (x + 1, y + 1))         # right empty
    add(inside & ~p[2:, 1:-1], lambda x, y: (x + 1, y + 1), lambda x, y: (x, y + 1))         # above empty
    add(inside & ~p[1:-1, :-2], lambda x, y: (x, y + 1), lambda x, y: (x, y))                 # left empty
    loops = []
    while edges:
        start = min(edges)
        cur, d, loop = start, None, [start]
        while True:
            outs = edges[cur]
            if d is None or len(outs) == 1:
                nxt = outs[0]
            else:
                pref = [(-d[1], d[0]), d, (d[1], -d[0])]              # left, straight, right
                nxt = min(outs, key=lambda o: pref.index((o[0] - cur[0], o[1] - cur[1])))
            outs.remove(nxt)
            if not outs:
                del edges[cur]
            d = (nxt[0] - cur[0], nxt[1] - cur[1])
            cur = nxt
            if cur == start:
                break
            loop.append(cur)
        pts = np.asarray(loop, float)
        d_in = pts - np.roll(pts, 1, axis=0)
        d_out = np.roll(pts, -1, axis=0) - pts
        pts = pts[np.any(d_in != d_out, axis=1)]                    # drop collinear vertices
        loops.append(pts)
    return loops


def _signed_area(pts: np.ndarray) -> float:
    """Shoelace area of a closed polygon (n, 2) of (x, y) vertices, positive when counter-clockwise."""
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def region_polygons(region: np.ndarray) -> List[np.ndarray]:
    """Outline polygons of a boolean (y, x) region, as (n, 2) arrays of pixel coordinates (x, y): holes filled, one
    polygon per 4-connected component, vertices on pixel corners (rasterised on the same grid by pixel centres the
    polygons give back the filled region)."""
    filled = _fill_holes(np.asarray(region, bool))
    lab, n = _label4(filled)
    polys = []
    for k in range(1, n + 1):
        comp = lab == k
        ys, xs = np.nonzero(comp)
        y0, x0 = ys.min(), xs.min()
        sub = comp[y0:ys.max() + 1, x0:xs.max() + 1]
        for pts in _trace_outlines(sub):
            if _signed_area(pts) > 0:                                  # outer outlines only
                polys.append(pts + np.array([x0 - 0.5, y0 - 0.5]))
    return polys


_CRTF_FRAMES = ("J2000", "ICRS", "B1950", "GALACTIC")


def crtf_text(polygons_world: Sequence[np.ndarray], frame: str = "J2000") -> str:
    """CRTF text with one ``poly`` per polygon; vertices (ra, dec) in rad, written in deg. Raises ValueError for
    another frame than J2000, ICRS, B1950, GALACTIC or a polygon of fewer than three vertices."""
    fr = frame.upper()
    if fr not in _CRTF_FRAMES:
        raise ValueError(f"frame {frame!r} not one of {_CRTF_FRAMES}")
    lines = [CRTF_HEAD]
    for poly in polygons_world:
        pts = np.asarray(poly, float)
        if pts.ndim != 2 or pts.shape[0] < 3:
            raise ValueError("a polygon needs at least three vertices")
        ra = np.degrees(pts[:, 0]) % 360.0
        dec = np.degrees(pts[:, 1])
        lines.append("poly [" + ", ".join("[%.9fdeg, %.9fdeg]" % (a, d) for a, d in zip(ra, dec))
                     + "] coord=" + fr)
    return "\n".join(lines) + "\n"


def crtf_from_region(region: np.ndarray, pix2world, frame: str = "J2000") -> str:
    """CRTF polygons of a boolean (y, x) region; ``pix2world`` a callable (x, y) -> (ra, dec) in rad or an object with
    such a method (``SinProjection``). Raises ValueError for an empty region."""
    to_world = _as_pix2world(pix2world)
    polys = []
    for pts in region_polygons(region):
        ra, dec = to_world(pts[:, 0], pts[:, 1])
        polys.append(np.column_stack([np.asarray(ra, float), np.asarray(dec, float)]))
    if not polys:
        raise ValueError("empty region: no CRTF polygon")
    return crtf_text(polys, frame)


def crtf_union(texts: Sequence[str]) -> str:
    """One CRTF text holding the region lines of several (the header once; CASA masks the union). Raises ValueError
    when no text holds a region line."""
    body = []
    for t in texts:
        body += [ln for ln in str(t).splitlines() if ln.strip() and not ln.startswith("#CRTF")]
    if not body:
        raise ValueError("no polygon in any CRTF text")
    return "\n".join([CRTF_HEAD] + body) + "\n"


# ============================================================================
# Reading a stage's images (CASA, imported when called)
# ============================================================================

def _no_data_to_nan(pixels: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Pixels outside the image pixel mask are NaN when their
    largest |value| is at most ``NO_DATA_REL`` x the robust rms (1.4826 MAD) of the unmasked pixels (the mosaic
    gridder's cut at pblimit: exactly 0 in a residual); otherwise the masked values are kept."""
    a = np.array(pixels, float, copy=True)
    g = np.asarray(good, bool)
    if g.shape != a.shape or g.all():
        return a
    outside = a[~g]
    outside = outside[np.isfinite(outside)]
    if outside.size == 0:
        return a
    inside = a[g]
    inside = inside[np.isfinite(inside)]
    if inside.size:
        med = float(np.median(inside))
        scale = 1.4826 * float(np.median(np.abs(inside - med)))
    else:
        scale = 0.0
    if float(np.max(np.abs(outside))) <= NO_DATA_REL * scale:
        a[~g] = np.nan
    return a


def _remove_image(path: str) -> None:
    if os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)
    elif os.path.exists(path):
        os.remove(path)


def read_stage_images(image: str, residual: str, crtf: str, scratch: str) -> Dict[str, Any]:
    """The inputs of ``stage_mask_growth`` from one stage's CASA images (casatools and casatasks, imported here).

    ``image``: the restored image (``.image`` or ``.image.tt0``), whose restoring beam, cell and direction axes are
    used; ``residual``: its residual (``.residual`` / ``.residual.tt0``), read as tclean writes it, (y, x) with x
    growing west and NaN without data (``_no_data_to_nan``); ``crtf``: the CRTF to rasterise on the residual's grid
    (CASA makemask, mode copy, into ``scratch``, which is removed afterwards). Returns a dict with ``residual``,
    ``mask`` (bool), ``beam`` (bmaj, bmin, pa in rad), ``cell_rad``, ``proj`` (``SinProjection``), ``frame`` and the
    paths. Raises when an image cannot be read, has no restoring beam, or has a non-negative RA increment.
    """
    import casatools  # type: ignore
    ia = casatools.image()
    qa = casatools.quanta()
    ia.open(str(image))
    try:
        beam = ia.restoringbeam()
        cs = ia.coordsys()
        try:
            ref = cs.referencevalue(type="direction", format="n")["numeric"]
            inc = cs.increment(type="direction", format="n")["numeric"]
            refpix = cs.referencepixel(type="direction")["numeric"]
            units = list(cs.units(type="direction"))
            code = cs.referencecode(type="direction")
        finally:
            cs.done()
    finally:
        ia.close()
    if "major" not in beam and "beams" in beam:             # per-plane beams: the first
        beam = beam["beams"]["*0"]["*0"]
    if "major" not in beam:
        raise ValueError(f"{image} has no restoring beam")
    to_rad = {"rad": 1.0, "deg": math.pi / 180.0, "arcsec": math.pi / 180.0 / 3600.0,
              "arcmin": math.pi / 180.0 / 60.0, "mas": math.pi / 180.0 / 3.6e6}
    fa, fd = to_rad.get(units[0], 1.0), to_rad.get(units[1], 1.0)
    if not float(inc[0]) < 0:
        raise ValueError(f"{image}: RA increment {float(inc[0]):.3e} is not negative (x must grow to the west, as "
                         "tclean writes)")
    bmaj = float(qa.convert(beam["major"], "rad")["value"])
    bmin = float(qa.convert(beam["minor"], "rad")["value"])
    bpa = float(qa.convert(beam["positionangle"], "rad")["value"])
    ia.open(str(residual))
    try:
        chunk = np.asarray(ia.getchunk(dropdeg=True), float)
        good = np.asarray(ia.getchunk(dropdeg=True, getmask=True), bool)
    finally:
        ia.close()
    # Every pixel outside the residual's pixel mask (tclean's pblimit cut) is NaN. Including masked values
    # can bias the smoothed rms. In an image with 66 % of its pixels masked, it raised sigma at 3 beams by 18 %.
    arr = np.where(good, np.asarray(chunk, float), np.nan)
    while arr.ndim > 2:
        arr = arr[..., 0]
    res = arr.T                                              # CASA order is (x, y); make it (y, x)
    mask = raster_crtf(residual, crtf, scratch)
    fr = code[0] if isinstance(code, (list, tuple)) else str(code)
    proj = SinProjection((float(refpix[0]), float(refpix[1])), (float(ref[0]) * fa, float(ref[1]) * fd),
                         (float(inc[0]) * fa, float(inc[1]) * fd))
    return {"residual": res, "mask": mask, "beam": (bmaj, bmin, bpa), "cell_rad": abs(float(inc[0]) * fa),
            "image": str(image), "residual_path": str(residual), "proj": proj, "frame": str(fr).upper(),
            "outside_pixel_mask": int((~np.asarray(good, bool)).sum())}


def read_image_plane(path: str) -> np.ndarray:
    """Read the first plane of CASA image ``path`` as (y, x) floats with NaN outside its pixel mask.
    This reads the restored image for clipping as ``read_stage_images`` reads the residual."""
    import casatools  # type: ignore
    ia = casatools.image()
    ia.open(str(path))
    try:
        chunk = np.asarray(ia.getchunk(dropdeg=True), float)
        good = np.asarray(ia.getchunk(dropdeg=True, getmask=True), bool)
    finally:
        ia.close()
    arr = np.where(good, chunk, np.nan)
    while arr.ndim > 2:
        arr = arr[..., 0]
    return arr.T


def raster_crtf(residual: str, crtf: str, scratch: str) -> np.ndarray:
    """A CRTF rasterised on the grid of the CASA image ``residual`` (CASA makemask, mode copy, into ``scratch``, which is
    removed afterwards), (y, x) bool."""
    import casatasks  # type: ignore
    import casatools  # type: ignore
    ia = casatools.image()
    _remove_image(scratch)
    casatasks.makemask(mode="copy", inpimage=str(residual), inpmask=str(crtf), output=str(scratch), overwrite=True)
    try:
        ia.open(str(scratch))
        try:
            mk = np.asarray(ia.getchunk(dropdeg=True), float)
        finally:
            ia.close()
    finally:
        _remove_image(scratch)
    while mk.ndim > 2:
        mk = mk[..., 0]
    return np.nan_to_num(mk.T) > 0.5


def read_reference(folder: str, shape: Tuple[int, ...]) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """The run's Stokes Q (V) noise image in ``folder`` (``noise_Q.image`` or ``noise_V.image``, ``.tt0`` for mtmfs) on
    the grid of shape ``shape``, (y, x), with the copy of Stokes I removed as for sigma_th when the I image of the same
    grid lies beside it (``noise_I.image``, else ``dirty.image``; ``core.leakage_corrected_noise``: (Q - a I) sqrt(1 +
    a^2) / (1 - a^2) when applied). Returns (pixels or None, record: image, stokes, i_image, leakage, reason). CASA."""
    import casatools  # type: ignore

    def read(path: str) -> Optional[np.ndarray]:
        ia = casatools.image()
        ia.open(path)
        try:
            a = np.asarray(ia.getchunk(dropdeg=True), float)
        finally:
            ia.close()
        while a.ndim > 2:
            a = a[..., 0]
        return a.T
    info: Dict[str, Any] = {"image": None, "stokes": None, "i_image": None, "leakage": None}
    for st in ("Q", "V"):
        for name in (f"noise_{st}.image", f"noise_{st}.image.tt0"):
            path = os.path.join(str(folder), name)
            if not os.path.isdir(path):
                continue
            q = read(path)
            if q is None or tuple(q.shape) != tuple(shape):
                info.setdefault("other_grid", []).append(path)
                continue
            info.update(image=path, stokes=st)
            for iname in ("noise_I.image", "noise_I.image.tt0", "dirty.image", "dirty.image.tt0"):
                ipath = os.path.join(str(folder), iname)
                if not os.path.isdir(ipath):
                    continue
                ipix = read(ipath)
                if ipix is None or ipix.shape != q.shape:
                    continue
                info["i_image"] = ipath
                try:
                    from .core import leakage_corrected_noise
                    lk = dict(leakage_corrected_noise(q, ipix))
                except Exception as ex:  # noqa: BLE001 - Q is used as it is, as said
                    info["leakage"] = {"applied": False, "reason": f"{type(ex).__name__}: {ex}"}
                    return q, info
                info["leakage"] = {k: lk.get(k) for k in ("applied", "a_hat", "fallback_reason")}
                if lk.get("applied"):
                    a = float(lk["a_hat"])
                    return (q - a * ipix) * math.sqrt(1.0 + a * a) / (1.0 - a * a), info
                return q, info
            info["leakage"] = {"applied": False, "reason": "no Stokes I image beside the noise image: Q as it is"}
            return q, info
    info["reason"] = f"no Stokes Q/V noise image on the stage's grid in {folder}"
    return None, info


def read_used_mask(residual: str, shape: Tuple[int, ...]) -> Optional[np.ndarray]:
    """The mask the stage's CLEAN used (``<base>.mask`` next to its ``<base>.residual(.tt0)``), (y, x) bool, or None
    when it is absent, unreadable or of another shape (recorded for diagnosis)."""
    try:
        import casatools  # type: ignore
        r = str(residual)
        base = r[:r.index(".residual")] if ".residual" in r else r
        path = base + ".mask"
        if not os.path.isdir(path):
            return None
        ia = casatools.image()
        ia.open(path)
        try:
            mk = np.asarray(ia.getchunk(dropdeg=True), float)
        finally:
            ia.close()
        while mk.ndim > 2:
            mk = mk[..., 0]
        out = np.nan_to_num(mk.T) > 0.5
        return out if out.shape == tuple(shape) else None
    except Exception:  # noqa: BLE001 - a record only
        return None


# ============================================================================
# The grower: the events of the stage loop
# ============================================================================

def _is_io_failure(exc: BaseException) -> bool:
    from .core import is_io_failure     # core imports this module
    return is_io_failure(exc)


def _write_text(path: str, text: str) -> None:
    """Write ``text`` to ``path`` through a temporary file in the same folder (a reader never sees half a file)."""
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


#: the keys of a stage record kept in ``StageMaskGrower.row`` (the progress event and the summary)
_ROW_KEYS = ("event", "stage", "label", "status", "accepted", "action", "added_beams", "would_add_beams",
             "taken_beams", "mask_beams_before", "mask_beams_after", "peak", "peak_change_frac", "settled",
             "clean_accepted_at", "confirmed_by", "reverted", "reverted_stage", "reason", "version", "error",
             "anomaly_reason", "mask_check", "outside_pixel_mask_pix", "gains_with_growth_applied", "holes_filled_pix",
             "added_crtfs", "added_beams_by_origin", "clip", "image_before", "image_after")
_SCALE_KEYS = ("factor", "sigma", "min_sigma", "level_sigma", "n_parts", "added_pix", "added_beams", "clipped_pix",
               "note")


class StageMaskGrower:
    """Grow the CRTF at ``crtf_path`` after an accepted stage and undo unconfirmed growth.
    Search factors enable the stage search. Without them, use the attached growth rule.

    ``crtf_path``: the CRTF every tclean reads (AJISAI: its copy of the user's CRTF). It is changed in place; the
    original is kept as ``<crtf_path>.orig`` (written once) and every grown version as ``<crtf_path>.stage<k>``.
    ``log``: a ``logging.Logger`` (or an object with ``info``/``warning``) or a callable taking one line.

    Events (dicts): "stage" with ``stage``, ``label``, ``status``, ``peak_jy_beam`` and the stage's ``image`` and
    ``residual`` paths; "end" with ``ok`` (and ``error``). A stage k >= 1 with status "ok" is accepted. At an accepted
    stage the residual is read (``read_stage``), the current CRTF rasterised on its grid and ``stage_mask_growth`` run
    with ``persist_with`` = the parts taken at the previous accepted stage (nothing is added at the first accepted
    stage); the growth is held back while the stage image's peak changed by ``STAGE_GROWTH_SETTLED_PEAK_FRAC`` or more
    from the previous accepted stage. When pixels are added, the CRTF becomes the union of the current text and the
    polygons of the added pixels. A growth is pending through two accepted stages: the first CLEAN in the grown mask
    ("clean"; that stage's gains were solved with the model before the growth), then the first gains solved with the
    grown model ("gains"), and is confirmed at the second; no other growth is made while one is pending. A stage not
    accepted while a growth is pending, the end of the run (``ok`` true or false) while it is pending, or
    ``undo_for_redo`` (a CLEAN that stopped in the grown mask) undoes it (the previous version is written back; the
    record says ``reverted`` and why) and stops every later growth; without a pending growth a stage not accepted only
    does not grow the mask itself. ``undo_for_redo`` without a pending growth undoes the last confirmed growth that
    is still in the mask, one growth per stopped CLEAN, the newest first. Stage 0 never grows. Errors are warned
    about and recorded; only a failure of the disk (``ajisai.core.is_io_failure``) is raised, except by the event
    "end".
    An "anomaly" stage (AJISAI applies it) whose gains were solved with the model of the undone growth gets
    ``gains_with_growth_applied`` in its row, also when the growth was undone by ``undo_for_redo`` during that
    stage's own CLEAN.
    ``records`` holds one dict per event (``__call__`` returns it); ``summary()`` the compact account.
    The text of every undone mask is kept (``undone``): an image CLEANed in such a mask is made again by the caller
    in the mask written back, and ``remade`` records it.

    Image locations come with each stage record. The optional ``halves`` callable supplies the stage's
    two residual planes and the PSF paths in full-data, half A, half B order.
    """

    def __init__(self, crtf_path: str, *, log: Optional[Any] = None, candidates: Optional[Any] = None,
                 search_factors: Sequence[int] = (), reference_dir: Optional[str] = None,
                 search_detached_at_level: bool = False, halves: Optional[StageHalfReader] = None) -> None:
        self.crtf_path = os.path.abspath(crtf_path)
        self._halves = halves
        # The stage search judges the parts at the level of an
        # attached component that do not touch the mask as detached components (stage_search(detached_at_level=))
        self.search_detached_at_level = bool(search_detached_at_level)
        self.log = log
        # the factors of the stage search (() = off) and the folder of the run's Stokes Q/V noise image.
        # With search factors, apply only the stage search.
        # Without search factors, use stage_mask_growth.
        self.search_factors = tuple(int(f) for f in (search_factors or ()))
        self.reference_dir = str(reference_dir) if reference_dir else None
        # Each origin's parts are judged independently.
        if isinstance(candidates, dict):
            self.candidates_by_origin = {str(k): os.path.abspath(str(v)) for k, v in candidates.items() if v}
        elif candidates:
            self.candidates_by_origin = {"caller": os.path.abspath(str(candidates))}
        else:
            self.candidates_by_origin = {}
        self.candidates = (self.candidates_by_origin.get("caller") if list(self.candidates_by_origin) == ["caller"]
                           else (dict(self.candidates_by_origin) or None))
        self.records: List[Dict[str, Any]] = []
        self.original = self.crtf_path + ".orig"
        if not os.path.exists(self.original):
            shutil.copyfile(self.crtf_path, self.original)
        self._pending: Optional[Dict[str, Any]] = None     # the last growth, not yet confirmed (phase clean / gains)
        self._stopped: Optional[str] = None                # why no stage may grow any more
        self._prev_taken: Optional[np.ndarray] = None      # the parts taken at the previous accepted stage
        self._prev_peak: Optional[float] = None            # the peak of the previous accepted stage's image
        # the confirmed growths that are still in the mask, oldest first (for a redo after a runaway)
        self._kept: List[Dict[str, Any]] = []
        self._undone: List[str] = []                       # the text of every grown mask that was written back
        # the growth a stopped CLEAN undid after the stage in flight had solved its gains with the grown model (its
        # stage number), until that stage's own event
        self._redo_gains_of: Optional[int] = None

    @classmethod
    def from_user_crtf(cls, source: str, crtf_path: str, *, log: Optional[Any] = None,
                       candidates: Optional[Any] = None, search_factors: Sequence[int] = (),
                       reference_dir: Optional[str] = None,
                       search_detached_at_level: bool = False,
                       halves: Optional[StageHalfReader] = None) -> "StageMaskGrower":
        """A grower on a fresh copy of ``source`` at ``crtf_path``: the copy, its ``.orig`` and the ``.stage<k>``
        versions of an earlier run in the same folder are replaced or removed first. ``candidates``: a CRTF of
        candidate regions, copied to ``<crtf_path>.candidates``, or {origin: CRTF}, each copied to
        ``<crtf_path>.candidates.<origin>``.
        """
        crtf_path = os.path.abspath(crtf_path)
        folder, name = os.path.split(crtf_path)
        os.makedirs(folder, exist_ok=True)
        for f in os.listdir(folder):
            if f == name + ".orig" or (f.startswith(name + ".stage") and f[len(name) + 6:].isdigit()):
                os.remove(os.path.join(folder, f))
            elif f.startswith(name + ".stage") and ".added_" in f and f.endswith(".crtf"):
                os.remove(os.path.join(folder, f))             # an earlier run's per-origin additions
        shutil.copyfile(source, crtf_path)
        cand: Optional[Any] = None
        if isinstance(candidates, dict):          # one CRTF per origin
            cand = {}
            for k, v in candidates.items():
                if v:
                    dst = f"{crtf_path}.candidates.{k}"
                    shutil.copyfile(str(v), dst)
                    cand[str(k)] = dst
        elif candidates:
            cand = crtf_path + ".candidates"
            shutil.copyfile(candidates, cand)
        return cls(crtf_path, log=log, candidates=cand, search_factors=search_factors, reference_dir=reference_dir,
                   search_detached_at_level=search_detached_at_level, halves=halves)

    # ---- I/O (overridden in the tests) ------------------------------------------------------------------------
    def read_stage(self, stage: int, ev: Dict[str, Any]) -> Dict[str, Any]:
        """The residual, the current CRTF on its grid, the beam, cell and projection of stage ``stage``'s images
        (``read_stage_images`` on the event's ``image`` and ``residual``)."""
        if not ev.get("image") or not ev.get("residual"):
            raise FileNotFoundError(f"stage {stage}: no image or residual in the stage record")
        scratch = os.path.join(os.path.dirname(self.crtf_path), f"stage_growth_raster_sc{int(stage)}.mask")
        data = read_stage_images(ev["image"], ev["residual"], self.crtf_path, scratch)
        data["used_mask"] = read_used_mask(ev["residual"], np.asarray(data["mask"]).shape)
        if self.candidates_by_origin:
            by = {k: raster_crtf(ev["residual"], v, f"{scratch}.candidates.{k}")
                  for k, v in self.candidates_by_origin.items()}
            data["candidates_by_origin"] = by
            data["candidates"] = np.logical_or.reduce(list(by.values()))
        shape = np.asarray(data["residual"]).shape
        if self.search_factors or self.candidates_by_origin:
            # the search's sigma (the reference) and the clip's image
            folder = self.reference_dir or os.path.dirname(str(ev["residual"]))
            data["reference"], data["reference_info"] = read_reference(folder, shape)
            img = read_image_plane(ev["image"])
            if img.shape == shape:
                data["image_pixels"] = img
        return data

    def region_crtf(self, region: np.ndarray, data: Dict[str, Any]) -> str:
        """CRTF text of ``region`` on the stage's grid."""
        return crtf_from_region(region, data["proj"], data["frame"])

    def stage_halves(self, stage: int, data: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        """Read the half-data residuals on the stage grid and retain the PSF paths for candidate retests.
        """
        with ExitStack() as scratch:
            directory = data.get("split_directory")
            if directory is None:
                directory = scratch.enter_context(tempfile.TemporaryDirectory(dir=os.path.dirname(self.crtf_path)))
            psf_paths = data.get("psf_paths", [])
            if self._halves is None:
                return _split_residuals(data["image"], directory, psf_paths)
            a, b, paths = self._halves(data["image"], directory)
            psf_paths.extend(paths)
            return a, b

    # ---- the events -------------------------------------------------------------------------------------------
    def __call__(self, ev: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        e = dict(ev or {})
        n0 = len(self.records)
        try:
            self._event(e)
        except Exception as ex:  # noqa: BLE001 - warned and recorded, but for a failure of the disk
            if e.get("event") != "end" and _is_io_failure(ex):      # the end event also closes a run that stopped
                raise
            rec = {"event": e.get("event"), "stage": e.get("stage"), "status": e.get("status"), "action": "error",
                   "error": f"{type(ex).__name__}: {str(ex)[:400]}"}
            self.records.append(rec)
            self._say(f"stage growth: event {e.get('event')} stage {e.get('stage')}: {rec['error']} (recorded; the "
                      "self-cal goes on with the CRTF as it is)", warn=True)
        return self.records[-1] if len(self.records) > n0 else {}

    def undo_for_redo(self, reason: str) -> Optional[Dict[str, Any]]:
        """A CLEAN stopped (the watch, or the runaway test of its image) while a growth was in the mask: write the
        CRTF back to the version before the newest growth in it (the pending one; without one, the last confirmed
        growth that is still in the mask) and stop growing, so the caller can redo that CLEAN once in the previous
        mask. Earlier confirmed growths remain until another stopped CLEAN undoes the newest one.
        Returns the record, or None when no growth is left in the mask (the caller
        then lets the error stop the run). Never raises."""
        try:
            if self._pending is None and self._kept:
                # A CLEAN that stops in a mask whose growth was already confirmed is redone
                # in the mask before that growth as well (the gains solved with it stay: they were accepted)
                self._pending = dict(self._kept.pop(), phase="confirmed")
            if self._pending is None:
                return None
            rec: Dict[str, Any] = {"event": "redo", "stage": None, "action": "none", "reverted": False}
            # phase "gains": the growth's first CLEAN was accepted, so the stage whose CLEAN stopped now has solved
            # its gains with the grown model and applied them (a remake never meets a pending growth: every undo
            # ends the growing). The pending state goes with the undo; that stage's event still has to say it
            self._redo_gains_of = int(self._pending["stage"]) if self._pending["phase"] == "gains" else None
            self._revert(rec, f"{reason[:300]} while the growth of stage {self._pending['stage']} was in the mask "
                              f"(phase {self._pending['phase']}): the CLEAN is redone in the mask before the growth")
            self._stopped = self._stopped or "a CLEAN stopped in the grown mask and was redone without the growth"
            self.records.append(rec)
            return rec
        except Exception as ex:  # noqa: BLE001
            self._say(f"stage growth: undo for a redo failed: {type(ex).__name__}: {ex}", warn=True)
            return None

    def _event(self, e: Dict[str, Any]) -> None:
        kind = e.get("event")
        if kind == "stage":
            self._stage_event(e)
        elif kind in ("stages_done",):
            # the stage loop is over (AJISAI's "best" progress event follows it): a growth not yet confirmed is undone
            # before the final image reads the mask
            rec = {"event": kind, "action": "none", "reverted": False}
            if self._pending is not None:
                self._revert(rec, f"the self-cal stages ended before the growth of stage {self._pending['stage']} was "
                                  f"confirmed (phase {self._pending['phase']}: no accepted stage solved its gains with "
                                  "the grown model)")
                self.records.append(rec)
        elif kind == "end":
            rec = {"event": "end", "ok": e.get("ok"), "action": "none", "reverted": False}
            if e.get("ok") is False:
                rec["error"] = str(e.get("error") or "")[:400]
                if self._pending is not None:
                    self._revert(rec, f"the run stopped after the growth of stage {self._pending['stage']} "
                                      f"({str(e.get('error') or '')[:200]})")
                self._stopped = self._stopped or "the run stopped"
            elif self._pending is not None:
                # never confirmed by an accepted stage whose gains used the grown model
                self._revert(rec, f"the run ended before the growth of stage {self._pending['stage']} was confirmed "
                                  f"(phase {self._pending['phase']}: no accepted stage solved its gains with the grown "
                                  "model)")
            self.records.append(rec)

    def _stage_event(self, e: Dict[str, Any]) -> None:
        stage, status = e.get("stage"), e.get("status")
        k = int(stage) if stage is not None else -1
        rec: Dict[str, Any] = {"event": "stage", "stage": stage, "label": e.get("label"), "status": status,
                               "accepted": bool(k >= 1 and status == ACCEPTED_STATUS), "action": "none",
                               "reverted": False}
        if e.get("anomaly_reason"):
            rec["anomaly_reason"] = str(e["anomaly_reason"])[:300]
        if k < 1:
            rec["reason"] = "stage 0 (the image before any gain solution) does not grow the mask"
            self.records.append(rec)
            return
        redo_gains_of, self._redo_gains_of = self._redo_gains_of, None
        if not rec["accepted"]:
            if redo_gains_of is not None and status == "anomaly":
                # the growth was undone when this stage's CLEAN stopped (undo_for_redo), after its gains had been
                # solved with the grown model: AJISAI applies an anomaly stage, so they stay
                rec["gains_with_growth_applied"] = True
                rec["reason"] = (f"stage {k} ({e.get('label')}) has status {status!r}, not accepted; the growth of "
                                 f"stage {redo_gains_of} was undone when this stage's CLEAN stopped in the grown mask "
                                 "(phase gains); AJISAI applies an anomaly stage, so its gains, solved with the grown "
                                 "model, stay in the data")
            if self._pending is not None:
                # A stage not accepted while a growth is pending (its CLEAN, or its
                # gains solved with the grown model) undoes it, and no later stage grows the mask again
                gains_kept = status == "anomaly" and self._pending["phase"] == "gains"
                self._revert(rec, f"stage {k} ({e.get('label')}) has status {status!r}, not accepted, while the "
                                  f"growth of stage {self._pending['stage']} was pending (phase "
                                  f"{self._pending['phase']})" + (
                                      "; AJISAI applies an anomaly stage, so its gains, solved with the grown model, "
                                      "stay in the data" if gains_kept else ""))
                if gains_kept:
                    rec["gains_with_growth_applied"] = True
                if self._stopped is None:
                    self._stopped = f"the growth of an earlier stage was undone at stage {k} (status {status!r})"
            # a stage not accepted without a growth before it does not grow the mask itself, but a later accepted
            # stage still may grow after it is accepted
            rec.setdefault("reason", f"status {status!r}: no growth after a stage that is not accepted")
            self.records.append(rec)
            return
        hold: Optional[str] = None
        if self._pending is not None:
            p = self._pending
            if p["phase"] == "clean":
                # the first accepted CLEAN in the grown mask; its gains were solved with the model before the growth
                p["phase"], p["clean_stage"] = "gains", k
                p["record"]["clean_accepted_at"] = k
                hold = (f"the growth of stage {p['stage']} waits for the next accepted stage, whose gains are solved "
                        "with the grown model")
            else:
                p["record"]["confirmed_by"] = k                # its gains used the grown model and were accepted
                self._kept.append(p)                           # for a redo after a later runaway
                self._pending = None
        if self._stopped is not None:
            rec.update(action="held", reason=f"no growth: {self._stopped} earlier", added_beams=0.0)
            self.records.append(rec)
            return
        data = self.read_stage(k, e)
        bmaj, bmin, bpa = data["beam"]
        shape0 = np.asarray(data["mask"]).shape
        prev = self._prev_taken
        if prev is not None and prev.shape != shape0:
            prev = None                                        # another grid: no persistence across it
        if self.search_factors:
            # With search factors, run only the stage search. An empty "taken" preserves
            # the wait at the first accepted stage and the grid check.
            area = float(beam_area_pix(bmaj, bmin, data["cell_rad"]))
            mk0 = np.asarray(data["mask"], bool)
            added, taken = np.zeros(shape0, bool), np.zeros(shape0, bool)
            grec = {"rule": "use S2: the stage search only", "beam_area_pix": area,
                    "mask_pix": int(mk0.sum()), "mask_beams": float(mk0.sum()) / area, "scales": [],
                    "added_pix": 0, "added_beams": 0.0}
        else:
            persist_with = prev if prev is not None else np.zeros(shape0, bool)
            added, grec, taken = stage_mask_growth(data["residual"], data["mask"], bmaj, bmin, bpa, data["cell_rad"],
                                                   persist_with=persist_with if STAGE_GROWTH_PERSIST else None,
                                                   return_taken=True)
            area = grec["beam_area_pix"]
        # the stage image's peak: AJISAI's own (the event's peak_jy_beam), else read from the image
        peak = _f(e.get("peak_jy_beam"))
        peak = peak if peak is not None else _f(data.get("peak"))
        ppeak = self._prev_peak
        change = (abs(peak - ppeak) / abs(ppeak)) if (peak is not None and ppeak) else None
        settled = change is not None and change < STAGE_GROWTH_SETTLED_PEAK_FRAC
        if data.get("outside_pixel_mask") is not None:
            rec["outside_pixel_mask_pix"] = int(data["outside_pixel_mask"])   # masked pixels left out
        rec.update(growth=grec, residual=data.get("residual_path"), mask_beams_before=grec["mask_beams"],
                   peak=peak, peak_change_frac=_f(change), settled=bool(settled),
                   taken_beams=float(taken.sum()) / area, first_accepted=prev is None)
        used = data.get("used_mask")
        if used is not None and np.asarray(used).shape == shape0:
            mk = np.asarray(data["mask"], bool)
            rec["mask_check"] = {"crtf_pix": int(mk.sum()), "used_pix": int(used.sum()),
                                 "crtf_not_used_pix": int((mk & ~used).sum()),
                                 "used_not_crtf_pix": int((used & ~mk).sum())}
        self._prev_taken, self._prev_peak = taken, peak
        cand_add = np.zeros(shape0, bool)
        cand = data.get("candidates")
        origins = {k: np.asarray(v, bool) for k, v in (data.get("candidates_by_origin") or {}).items()
                   if np.asarray(v).shape == shape0}
        by_origin: Dict[str, np.ndarray] = {}
        if hold is None and self._pending is not None:
            hold = f"no growth while the growth of stage {self._pending['stage']} is pending"
        elif hold is None and prev is None:
            hold = ("no growth at the first accepted stage: no earlier accepted stage to measure the image peak's "
                    "change against" if self.search_factors else
                    "no growth at the first accepted stage: nothing to compare its parts with (persistence)")
        elif hold is None and not settled:
            hold = (f"no growth: the calibration has not settled (image peak changed by "
                    f"{'?' if change is None else f'{100 * change:.2f} %'} from the previous accepted stage, limit "
                    f"{100 * STAGE_GROWTH_SETTLED_PEAK_FRAC:.0f} %)")

        beam = (bmaj, bmin, bpa, data["cell_rad"])
        ref = data.get("reference")
        search_stage = bool(self.search_factors and hold is None and np.shape(ref) == shape0)
        if self.search_factors and not search_stage:
            reason = f"held: {hold}" if hold is not None else ((data.get("reference_info") or {}).get("reason")
                                                               or "no Stokes Q/V reference on the stage's grid")
            rec["search"] = {"made": False, "reason": reason, "reference": data.get("reference_info")}
        has_caller = cand is not None and np.shape(cand) == shape0
        base = np.asarray(cand, bool) if has_caller else np.zeros(shape0, bool)
        if has_caller and not origins:
            origins = {"caller": base}
        image = data.get("image_pixels")
        restored = np.shape(image) == shape0
        fixed_clip = None

        def discover(work, initial=False):
            nonlocal fixed_clip
            regions = {}
            union, groups = base, origins
            if search_stage:
                region, sr = stage_search(work, data["mask"], ref, *beam, self.search_factors,
                                          detached_at_level=self.search_detached_at_level, regions_by_factor=regions)
                if initial:
                    rec["search"] = dict(sr, reference=data.get("reference_info"))
                if region.any():
                    union, groups = base | region, dict(origins, search=region)
            clip = fixed_clip
            if clip is None and (has_caller or union.any()):
                clip, cr = clip_region(image if restored else work, work, ref, data["mask"], *beam)
                if initial:
                    rec["clip"] = dict(cr, image="stage image" if restored else "residual (the stage image was not read)")
                if restored and np.shape(ref) == shape0:
                    fixed_clip = clip  # both the restored image and Q/V reference are independent of subtraction
            return union, groups, regions, clip

        if has_caller or search_stage:
            union, groups, regions, clip = discover(data["residual"], initial=True)
            if has_caller or union.any():
                psf_paths = []
                with ExitStack() as scratch:
                    def halves():
                        if hold is not None:
                            raise ValueError("not imaged at a held stage")
                        directory = os.path.dirname(os.path.abspath(self.crtf_path))
                        tmp = scratch.enter_context(tempfile.TemporaryDirectory(dir=directory))
                        return self.stage_halves(k, dict(data, split_directory=tmp, psf_paths=psf_paths))

                    readers = GrowthHalves(halves, lambda: [read_image_plane(path) for path in psf_paths])
                    gate = DetachedGate(data["residual"], data["mask"], beam, halves=readers)
                    judge = detached_judge(gate, regions)
                    if hold is not None:
                        judge = lambda part, f, sm: gate.judge(part, f, sm)
                    cand_add, rec["candidates"] = candidate_growth(
                        data["residual"], data["mask"], union, *beam, origins=groups, clip=clip, clip_k=CLIP_K,
                        added_by_origin=by_origin, detached_gate=judge, rediscover=discover)
        if "candidates" in rec:
            for row in rec["candidates"]["parts"]:
                row["added"] = bool(hold is None and row.get("supported") and not row.get("detached_rejected")
                                    and not row.get("psf_rejected"))
            rec["candidates"]["added_pix"] = 0 if hold is not None else int((cand_add & ~added).sum())
            rec["candidates"]["held"] = hold
        own = np.asarray(added, bool).copy()                   # SFG's own parts, recorded per origin
        if hold is None:
            added = added | cand_add                           # SFG's own parts and the supported candidates: one growth
        if hold is not None:
            rec.update(action="held", reason=hold, added_beams=0.0,
                       would_add_beams=float((added | cand_add).sum()) / area, mask_beams_after=grec["mask_beams"])
            self._say(f"stage growth: stage {k} accepted: {hold}")
        elif added.any():
            # the enclosed holes smaller than one beam where the mask and the growth meet are filled
            full = np.asarray(data["mask"], bool) | added
            filled, n_holes = fill_small_holes(full, area)
            if n_holes:
                added = added | (filled & ~full)
            rec["holes_filled_pix"] = int(n_holes)
            parts_by = {"sfg": own & added}
            parts_by.update({str(o): np.asarray(v, bool) & added for o, v in by_origin.items()})
            if n_holes:
                parts_by["holes"] = filled & ~full
            rec.update(added_beams=float(added.sum()) / area,
                       mask_beams_after=float((np.asarray(data["mask"], bool) | added).sum()) / area)
            with open(self.crtf_path) as f:
                old = f.read()
            new = crtf_union([old, self.region_crtf(added, data)])
            version = f"{self.crtf_path}.stage{k}"
            _write_text(version, new)
            # Write the pixels each origin added, one CRTF per origin
            # ("sfg": SFG's own parts; "holes": the filled holes), for the caller's check of the kept growth by origin
            rec["added_crtfs"], rec["added_beams_by_origin"] = {}, {}
            for o, reg in parts_by.items():
                if reg.any():
                    path = f"{version}.added_{o}.crtf"
                    _write_text(path, self.region_crtf(reg, data))
                    rec["added_crtfs"][o] = path
                    rec["added_beams_by_origin"][o] = float(reg.sum()) / area
            _write_text(self.crtf_path, new)
            rec.update(action="grown", version=version)
            self._pending = {"stage": k, "previous_text": old, "record": rec, "phase": "clean"}
            self._say(f"stage growth: stage {k} accepted: +{rec['added_beams']:.2f} beams (mask "
                      f"{rec['mask_beams_before']:.1f} -> {rec['mask_beams_after']:.1f} beams); CRTF {self.crtf_path}")
        else:
            rec.update(action="nothing added", added_beams=0.0, mask_beams_after=grec["mask_beams"])
            self._say(f"stage growth: stage {k} accepted: nothing added (mask {rec['mask_beams_before']:.1f} beams)")
        self.records.append(rec)

    def _revert(self, rec: Dict[str, Any], reason: str) -> None:
        """Write back the version before the pending growth; mark both records."""
        p = self._pending
        assert p is not None
        with open(self.crtf_path) as f:
            self._undone.append(f.read())
        _write_text(self.crtf_path, p["previous_text"])
        rec.update(reverted=True, reverted_stage=p["stage"], reason=reason, action="reverted")
        p["record"]["reverted_by"] = {"event": rec.get("event"), "stage": rec.get("stage"), "reason": reason}
        self._pending = None
        self._say(f"stage growth: {reason}: the growth of stage {p['stage']} is undone (CRTF {self.crtf_path})",
                  warn=True)

    def undone(self, text: Optional[str]) -> bool:
        """True when ``text`` is the text of a grown mask that was written back (and is not the mask now)."""
        if text is None or text not in self._undone:
            return False
        with open(self.crtf_path) as f:
            return f.read() != text

    def remade(self, stage: Any, before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
        """Record that the caller made the CLEAN of applied stage ``stage`` again in the mask written back, because
        its image had been CLEANed in a growth that was undone. ``before`` and ``after``:
        the statistics of the two images. The stage's gains and its acceptance are unchanged."""
        rec = {"event": "remade", "stage": stage, "action": "remade", "reverted": False,
               "image_before": dict(before), "image_after": dict(after),
               "reason": (f"the image of stage {stage} was CLEANed in a growth of the mask that was undone: its CLEAN "
                          "was made again in the mask written back; the stage's gains and acceptance stay")}
        self.records.append(rec)
        self._say(f"stage growth: {rec['reason']}", warn=True)
        return rec

    def _say(self, msg: str, warn: bool = False) -> None:
        lg = self.log if self.log is not None else logging.getLogger(__name__)
        if hasattr(lg, "warning"):
            (lg.warning if warn else lg.info)(msg)
        else:
            lg(msg)

    # ---- the account ------------------------------------------------------------------------------------------
    @staticmethod
    def row(r: Dict[str, Any]) -> Dict[str, Any]:
        """The compact form of one record: stage, status, action, added beams, mask beams before/after, reverted and
        why, and per scale sigma, min and level in sigma, parts taken and added beams."""
        out = {k: r.get(k) for k in _ROW_KEYS if r.get(k) is not None}
        if r.get("reverted_by"):
            out["reverted_by"] = dict(r["reverted_by"])
        g = r.get("growth")
        if g and g.get("persist"):
            out["persist"] = dict(g["persist"])
        if g:
            out["scales"] = [{k: s.get(k) for k in _SCALE_KEYS if s.get(k) is not None} for s in g["scales"]]
        sr = r.get("search")
        if sr:
            out["search"] = {"made": sr.get("made", True), "reason": sr.get("reason"), "region_pix": sr.get("region_pix"),
                             "min_detached_beams": sr.get("min_detached_beams"),
                             "scales": [{k: x.get(k) for k in ("factor", "sigma", "min_sigma", "floor_sigma",
                                                               "threshold_sigma", "max_sigma", "region_pix")}
                                        for x in sr.get("scales", [])]}
        c = r.get("candidates")
        if c:
            out["candidates"] = {"sigma": c.get("sigma"), "added_pix": c.get("added_pix"), "held": c.get("held"),
                                 "parts": [dict({k: p.get(k) for k in ("part", "n_pix", "z", "z_by_scale",
                                                                       "supported", "added", "origin")},
                                                **{k: p[k] for k in ("n_pix_before_clip", "pre_clip_part", "clip_k",
                                                                     "clipped_away", "excluded") if k in p})
                                           for p in c.get("parts", [])]}
        return out

    def summary(self) -> Dict[str, Any]:
        """Per event a compact row (``row``), the counts, the beams added and kept, the paths of the CRTF, its
        original and its versions, and why the growth stopped (None when it did not)."""
        grown = [r for r in self.records if r.get("action") == "grown"]
        kept = [r for r in grown if not r.get("reverted_by")]
        return {"crtf": self.crtf_path, "original": self.original, "sfg_version": SFG_VERSION,
                "use": "S2" if self.search_factors else "S1", "candidates": self.candidates,
                "candidates_by_origin": dict(self.candidates_by_origin),
                "search_factors": list(self.search_factors),
                "search_detached_at_level": bool(self.search_detached_at_level),
                "versions": [r["version"] for r in grown],
                "n_events": len(self.records), "n_grown": len(grown), "n_reverted": len(grown) - len(kept),
                "n_errors": sum(1 for r in self.records if r.get("action") == "error"),
                "n_remade": sum(1 for r in self.records if r.get("action") == "remade"),
                "added_beams_kept": float(sum(float(r.get("added_beams") or 0.0) for r in kept)),
                "n_confirmed": sum(1 for r in grown if r.get("confirmed_by") is not None),
                "stopped": self._stopped, "pending_stage": (self._pending or {}).get("stage"),
                "stages": [self.row(r) for r in self.records]}
