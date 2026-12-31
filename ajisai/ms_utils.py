#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ajisai.ms_utils
===============
Measurement-set query utilities for AJISAI.

This module provides native casatools/numpy implementations of the small
subset of analysisUtils (Todd Hunter / NRAO) functions that AJISAI relies on.
Keeping these helpers in one module removes the dependency on the full
analysisUtils.py module (about 110,000 lines), which does not run on every
Python version that CASA ships.

Where a function replaces an analysisUtils function, its docstring names
that function and, where available, the validated test inputs and outputs.

Replaced analysisUtils functions:
    1. ValueMapping              -> get_array_info()
    2. timeOnSource              -> get_on_source_time()
    3. medianFrequencyOfIntent   -> get_median_frequency()
    4. getBaselineStats          -> get_baseline_at_percentile()
    5. pickCellSize              -> pick_cell_imsize(rule="percentile")
    6. rad2radec                 -> rad_to_radec()
    7. ICRSToJ2000               -> icrs_to_j2000()  (casatools.measures)

It also holds AJISAI's sky-direction helpers: parsing user coordinates
(RA in hours, Dec in degrees) into radians, frame conversion with
casatools.measures, and writing a direction into FIELD/SOURCE in each
column's own frame (the phase-shift step).

Validation against the original analysisUtils:
    Test MS: 232 GHz, 90-percentile baseline = 3293.48 m
    Expected pickCellSize output: [0.0081 arcsec, [4800, 4800]]
    See test_pick_cell_imsize() at the bottom of this file.

Author: Masayuki Yamaguchi (Kyushu Univ./NAOJ) and AJISAI development team
License: MIT
"""
from __future__ import annotations

import math
import os
import re
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Any exception counts as "CASA unavailable" (casatools raises its own error at
# import when its runtime data cannot be found or fetched).
_CASA_IMPORT_ERROR: Optional[str] = None
try:
    import casatools  # type: ignore
    import casatasks  # type: ignore
    _HAS_CASA = True
except Exception as _casa_err:
    casatools = None  # type: ignore
    casatasks = None  # type: ignore
    _HAS_CASA = False
    _CASA_IMPORT_ERROR = f"{type(_casa_err).__name__}: {_casa_err}"
    del _casa_err


# ============================================================================
# Physical constants
# ============================================================================
SPEED_OF_LIGHT_M_S = 2.99792458e8
ARCSEC_PER_RAD = 180.0 * 3600.0 / math.pi  # ~= 206264.806

# ALMA antenna parameters (12 m dish, central obscuration 0.75 m).
# The dish diameter is read from ANTENNA/DISH_DIAMETER (smallest dish = largest
# primary beam); ALMA_DISH_DIAMETER_M is only the fallback for an MS without
# usable values in that column.
ALMA_DISH_DIAMETER_M = 12.0
ALMA_DISH_OBSCURATION_M = 0.75
ALMA_DEFAULT_TAPER_DB = 10.0

# Default cell rule: cell = 1 / (CELL_SAMPLES_PER_UMAX * u_max), with u_max (in
# wavelengths) from the longest unflagged baseline at the highest frequency.
CELL_SAMPLES_PER_UMAX = 5.0

# Cell rules accepted by pick_cell_imsize / ImagingConfig.cell_rule.
CELL_RULES = ("umax", "percentile")


# ============================================================================
# Helpers (internal)
# ============================================================================
def _require_casa() -> None:
    """Raise ``RuntimeError`` if casatools/casatasks are unavailable."""
    if not _HAS_CASA:
        raise RuntimeError(
            "ajisai.ms_utils requires casatools/casatasks. "
            "Run from within CASA or install modular CASA via "
            "'pip install casatools casatasks'."
            + (f" Import error: {_CASA_IMPORT_ERROR}" if _CASA_IMPORT_ERROR else "")
        )


def _round_to_sig_figs(value: float, n_sig_figs: int = 2) -> float:
    """Round to N significant figures (analysisUtils.roundFigures equivalent).

    Example: _round_to_sig_figs(0.008058, 2) -> 0.0081
    """
    if value == 0.0 or not math.isfinite(value):
        return value
    exponent = math.floor(math.log10(abs(value)))
    factor = 10 ** (n_sig_figs - 1 - exponent)
    return round(value * factor) / factor


def _floor_to_sig_figs(value: float, n_sig_figs: int = 4) -> float:
    """Round a positive value DOWN to N significant figures.

    Used for the u_max cell rule: rounding must never make the cell larger
    than 1/(5 u_max), so the value is truncated rather than rounded.

    Example: _floor_to_sig_figs(0.0035579, 4) -> 0.003557
    """
    if value <= 0.0 or not math.isfinite(value):
        return value
    exponent = math.floor(math.log10(value))
    factor = 10 ** (n_sig_figs - 1 - exponent)
    # The small epsilon keeps exact decimal values (e.g. 0.0062) from being
    # truncated one step down by binary floating-point representation.
    return math.floor(value * factor * (1.0 + 1e-12)) / factor


def _smallest_5_smooth_at_least(n: int) -> int:
    """Return the smallest integer >= n whose only prime factors are 2, 3, 5.

    Used to choose an FFT-friendly image size. Equivalent to
    cleanhelper.getOptimumSize() in CASA.

    Examples:
        _smallest_5_smooth_at_least(4691) -> 4800  (= 2^6 * 3 * 5^2)
        _smallest_5_smooth_at_least(1001) -> 1024  (= 2^10)
    """
    if n <= 1:
        return 1
    best = None
    # 2^a up to 2^16 = 65536 is enough for any ALMA image
    for a in range(0, 17):
        pa = 2 ** a
        if pa > n * 8:  # quick prune
            break
        for b in range(0, 11):
            pab = pa * (3 ** b)
            if pab > n * 8:
                break
            for c in range(0, 9):
                v = pab * (5 ** c)
                if v >= n and (best is None or v < best):
                    best = v
    return best if best is not None else n


def _smallest_even_5_smooth_at_least(n: int) -> int:
    """Return the smallest EVEN integer >= n whose only prime factors are 2, 3, 5 (2^a 3^b 5^c with a >= 1).

    The image size rule (pick_cell_imsize, the default imsize of a run). An odd size such as 375, 1125 or 1875 is
    5-smooth, but tclean's mosaic gridder (dishes of more than one diameter, as 12 m + 7 m) stops at the first PSF on
    it with "FFT2D does not deal with odd numbers on x-y plane" (CASA 6.5.6 and 6.7.4: 1875 pixels fail, 1920 pass).

    ``n`` is a pixel count (a float is rounded up). Returns the image size in pixels.

    Examples: 361 -> 384, 375 -> 384, 1875 -> 1920, 4691 -> 4800; n <= 2 -> 2.
    """
    n = max(int(math.ceil(n)), 2)
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1 and n % 2 == 0:
            return n
        n += 1


def _baars_taper_factor(taper_db: float = 10.0) -> float:
    """Baars (2007) tapering factor for the ALMA primary beam.

    ``taper_db`` is the illumination edge taper in dB. Returns the
    dimensionless constant b in FWHM = b * lambda/D.
    For taper_db=10 dB, b ~= 1.137.

    Reference: Baars 2007 book, Eq 4.13 (used by ALMA pipeline since 2014).
    """
    tau = 10 ** (-0.05 * taper_db)
    return 1.269 - 0.566 * tau + 0.534 * (tau ** 2) - 0.208 * (tau ** 3)


def _central_obscuration_factor(
    diameter_m: float = ALMA_DISH_DIAMETER_M,
    obscuration_m: float = ALMA_DISH_OBSCURATION_M,
) -> float:
    """Airy-pattern width factor for a centrally obscured dish (Schroeder, Astronomical Optics, Table 10.1).

    ``diameter_m`` and ``obscuration_m`` are the dish and the central
    obscuration diameters in metres. The tabulated factor is linearly
    interpolated in the obscuration ratio and divided by its unobscured
    value 1.22: returns 1.0 for no obscuration and smaller values as the
    obscuration grows.
    """
    epsilon = obscuration_m / diameter_m
    # Knot values from analysisUtils.centralObstructionFactor:
    eps_knots = np.array([0.0, 0.1, 0.2, 0.33, 0.4])
    factor_knots = np.array([1.22, 1.205, 1.167, 1.098, 1.058])
    # Use a simple linear interpolation (scipy spline gives nearly identical
    # values within the standard ALMA range and adds a dependency).
    factor_eps = np.interp(epsilon, eps_knots, factor_knots)
    return float(factor_eps / 1.22)


def _primary_beam_fwhm_arcsec(
    freq_hz: float,
    diameter_m: float = ALMA_DISH_DIAMETER_M,
    obscuration_m: float = ALMA_DISH_OBSCURATION_M,
    taper_db: float = ALMA_DEFAULT_TAPER_DB,
) -> float:
    """ALMA primary beam FWHM in arcsec at the given frequency.

    ``freq_hz`` in Hz; ``diameter_m`` and ``obscuration_m`` in metres;
    ``taper_db`` the edge taper in dB. FWHM = b * lambda/D, where b combines
    the Baars taper factor and the central-obscuration correction.

    At 232.994 GHz on a 12 m dish with 0.75 m obscuration and 10 dB taper,
    returns ~24.9 arcsec.
    """
    wavelength_m = SPEED_OF_LIGHT_M_S / freq_hz
    b = _baars_taper_factor(taper_db) * _central_obscuration_factor(
        diameter_m, obscuration_m
    )
    return b * wavelength_m / diameter_m * ARCSEC_PER_RAD


def _gaussian_offset_for_pb_level(fwhm_arcsec: float, pb_level: float) -> float:
    """Radius (arcsec) at which a Gaussian beam drops to ``pb_level``.

    ``fwhm_arcsec`` is the beam FWHM in arcsec and ``pb_level`` the response
    relative to the peak, in (0, 1]. Used to size images that cover the
    primary beam down to a chosen attenuation.
    For pb_level=0.2 and FWHM=24.9, returns ~19.0 arcsec.

    Raises ``ValueError`` when ``pb_level`` is outside (0, 1].
    """
    if not (0.0 < pb_level <= 1.0):
        raise ValueError(f"pb_level must be in (0, 1]; got {pb_level}")
    # Gaussian: G(r) = exp(-r^2 / (2 sigma^2)), with sigma = FWHM / 2.3548
    sigma = fwhm_arcsec / 2.3548
    return sigma * math.sqrt(-2.0 * math.log(pb_level))


# Fourier-transform conversion constant: a uv-domain Gaussian with FWHM_uv
# in wavelengths corresponds to an image-domain Gaussian with FWHM_image
# (in radians) such that FWHM_image * FWHM_uv = 4 ln 2 / pi ~= 0.8825.
_UVTAPER_FWHM_PRODUCT = 4.0 * math.log(2.0) / math.pi  # ~= 0.8825


def _uvtaper_input_record(uvtaper) -> List[str]:
    """The tclean ``uvtaper`` value as the list of entries that goes into the justification (a string is one entry)."""
    if not uvtaper:
        return []
    return [uvtaper] if isinstance(uvtaper, str) else list(uvtaper)


def _is_bare_number(text: str) -> bool:
    """True for text that is a plain number (no unit)."""
    try:
        float(text)
    except ValueError:
        return False
    return True


def _parse_uvtaper_to_image_fwhm(uvtaper, wavelength_m: float) -> float:
    """Parse a tclean-style ``uvtaper`` value and return the image-domain
    Gaussian FWHM in arcsec.

    For Gaussian uvtaper with FWHM in the uv-domain = FWHM_uv (wavelengths),
    the resulting image-domain Gaussian has FWHM_image (radians) such that
    FWHM_image * FWHM_uv = 4 ln 2 / pi (approx 0.8825).

    ``uvtaper`` is the tclean value (a string or a list of strings);
    ``wavelength_m`` (metres) converts a taper given in metres.

    Accepted forms (CASA tclean conventions):
        ``[]`` or ``None`` or ``''``       -> returns 0.0 (no taper)
        ``['X arcsec']`` or ``['X"']``     -> image-domain FWHM = X arcsec
        ``['X mas']``                      -> image-domain FWHM = X milliarcsec
        ``['X Mlambda']``                  -> uv FWHM = X * 1e6 wavelengths
        ``['X klambda']``                  -> uv FWHM = X * 1000 wavelengths
        ``['X lambda']``                   -> uv FWHM = X wavelengths
        ``['X m']``                        -> uv FWHM = X meters, converted
                                              to wavelengths via the given
                                              ``wavelength_m``
        ``['X arcsec', 'Y arcsec', 'PA']`` -> elliptical taper; the geometric
                                              mean sqrt(X*Y) is used (a
                                              circular-equivalent approximation)

    Units are matched case-insensitively. Entries ending in ``deg`` or
    ``rad`` (the position angle) are ignored. An entry without a unit is
    wavelengths, as tclean reads it, except the third entry of a list (the
    position angle), which is ignored.

    Returns
    -------
    float
        Image-domain Gaussian FWHM in arcsec corresponding to the taper.
        Returns 0.0 when no taper is set.

    Raises
    ------
    ValueError
        For an entry with a unit other than those above.
    """
    if uvtaper is None or uvtaper == "" or (isinstance(uvtaper, (list, tuple)) and len(uvtaper) == 0):
        return 0.0
    if isinstance(uvtaper, str):
        uvtaper = [uvtaper]

    parts = []
    for i, entry in enumerate(uvtaper):
        s = str(entry).strip().lower()
        # PA / angle entries (degrees) are ignored for the size estimate
        if s.endswith("deg") or s.endswith("rad"):
            continue
        if _is_bare_number(s):
            if i >= 2:
                continue            # the position angle of an elliptical taper, a bare number of degrees
            s += "lambda"           # tclean reads a bare number as wavelengths
        parts.append(s)
    if not parts:
        return 0.0

    image_fwhms_arcsec = []
    for s in parts:
        if s.endswith("arcsec"):
            image_fwhms_arcsec.append(float(s[:-len("arcsec")].strip()))
        elif s.endswith('"'):
            image_fwhms_arcsec.append(float(s[:-1].strip()))
        elif s.endswith("mas"):
            image_fwhms_arcsec.append(float(s[:-len("mas")].strip()) * 1e-3)
        elif s.endswith("klambda"):
            num = float(s[:-len("klambda")].strip())
            fwhm_uv_wavelengths = num * 1e3
            image_fwhms_arcsec.append(
                _UVTAPER_FWHM_PRODUCT / fwhm_uv_wavelengths * ARCSEC_PER_RAD
            )
        elif s.endswith("mlambda"):
            num = float(s[:-len("mlambda")].strip())
            fwhm_uv_wavelengths = num * 1e6
            image_fwhms_arcsec.append(
                _UVTAPER_FWHM_PRODUCT / fwhm_uv_wavelengths * ARCSEC_PER_RAD
            )
        elif s.endswith("lambda"):
            num = float(s[:-len("lambda")].strip())
            image_fwhms_arcsec.append(
                _UVTAPER_FWHM_PRODUCT / num * ARCSEC_PER_RAD
            )
        elif s.endswith("m"):
            num = float(s[:-1].strip())
            fwhm_uv_wavelengths = num / wavelength_m
            image_fwhms_arcsec.append(
                _UVTAPER_FWHM_PRODUCT / fwhm_uv_wavelengths * ARCSEC_PER_RAD
            )
        else:
            raise ValueError(
                f"Unsupported uvtaper format: {s!r}. Use units 'arcsec', "
                f"'mas', 'klambda', 'mlambda', 'lambda', or 'm'."
            )

    # For elliptical tapers (e.g. ['1arcsec', '0.5arcsec', '30deg']) take
    # the geometric mean as a circular-equivalent FWHM.
    if len(image_fwhms_arcsec) >= 2:
        return float(math.sqrt(image_fwhms_arcsec[0] * image_fwhms_arcsec[1]))
    return float(image_fwhms_arcsec[0])


# ============================================================================
# Dish diameter and u_max: pure parts (the CASA readers are in the public API)
# ============================================================================
def smallest_dish_diameter(
    diameters,
    fallback_m: float = ALMA_DISH_DIAMETER_M,
) -> Dict[str, Any]:
    """Smallest dish diameter (= largest primary beam) from DISH_DIAMETER values.

    ``diameters`` are the ANTENNA/DISH_DIAMETER values in metres (any
    array-like, or None); ``fallback_m`` is in metres. Non-finite and
    non-positive entries are ignored. When nothing usable is
    left (column missing, empty, or all zero), ``fallback_m`` is returned with
    ``source='fallback'``.

    Returns
    -------
    dict
        ``diameter_m``, ``source`` (``'ANTENNA/DISH_DIAMETER'`` or
        ``'fallback'``), ``n_antennas``, ``unique_diameters_m``, ``reason``.
    """
    vals = np.asarray(diameters if diameters is not None else [], dtype=float).ravel()
    good = vals[np.isfinite(vals) & (vals > 0.0)]
    if good.size == 0:
        return {
            "diameter_m": float(fallback_m),
            "source": "fallback",
            "n_antennas": int(vals.size),
            "unique_diameters_m": [],
            "reason": (f"ANTENNA/DISH_DIAMETER missing or not positive; "
                       f"fallback {fallback_m:g} m"),
        }
    unique = sorted(set(float(x) for x in np.round(good, 3)))
    return {
        "diameter_m": float(good.min()),
        "source": "ANTENNA/DISH_DIAMETER",
        "n_antennas": int(vals.size),
        "unique_diameters_m": unique,
        "reason": (f"smallest dish of {unique} m in ANTENNA/DISH_DIAMETER "
                   f"(largest primary beam)"),
    }


def max_uv_of_unflagged_rows(uvw_m, flag, flag_row=None):
    """Longest projected baseline among rows that carry unflagged data.

    ``uvw_m`` is the UVW column in metres, shape ``(3, nrow)``; ``flag`` the
    FLAG column, shape ``(npol, nchan, nrow)``; ``flag_row`` (optional) the
    FLAG_ROW column. A row counts when it is not FLAG_ROW-flagged and has at
    least one unflagged sample.

    Returns a pair: the ``sqrt(u**2 + v**2)`` of the longest counted row in
    metres (0.0 if none), and a boolean array over channels that is True
    where any counted row has an unflagged sample.
    """
    flag = np.asarray(flag, dtype=bool)
    row_ok = ~flag.all(axis=(0, 1))
    if flag_row is not None:
        row_ok &= ~np.asarray(flag_row, dtype=bool)
    if not row_ok.any():
        return 0.0, np.zeros(flag.shape[1], dtype=bool)
    chan_ok = (~flag[:, :, row_ok]).any(axis=(0, 2))
    uvw_m = np.asarray(uvw_m, dtype=float)
    uv = np.hypot(uvw_m[0, row_ok], uvw_m[1, row_ok])
    return float(uv.max()), chan_ok


def uv_max_from_maxima(
    max_uv_m_by_spw: Dict[int, float],
    fmax_hz_by_spw: Dict[int, float],
) -> Dict[str, Any]:
    """u_max in wavelengths from per-spw maxima.

    ``u_max = max over spw of (longest unflagged |uv| in m) * f_max / c``, where
    ``f_max`` is the highest frequency with unflagged data in that spw.

    ``max_uv_m_by_spw`` maps spw -> longest unflagged ``|uv|`` (metres) and
    ``fmax_hz_by_spw`` maps spw -> ``f_max`` (Hz); spws missing from the
    second map, or with a non-positive or non-finite value, are skipped.

    Returns
    -------
    dict
        ``u_max_lambda`` (wavelengths), ``baseline_m``, ``freq_hz`` and
        ``spw`` of the spw that gives the largest u_max.

    Raises
    ------
    ValueError
        If no spw has a positive baseline and frequency (all data flagged).
    """
    best: Optional[Dict[str, Any]] = None
    for spw, uv_m in max_uv_m_by_spw.items():
        f_hz = fmax_hz_by_spw.get(spw)
        if f_hz is None or not (math.isfinite(uv_m) and uv_m > 0.0):
            continue
        if not (math.isfinite(f_hz) and f_hz > 0.0):
            continue
        u = uv_m * f_hz / SPEED_OF_LIGHT_M_S
        if best is None or u > best["u_max_lambda"]:
            best = {"u_max_lambda": float(u), "baseline_m": float(uv_m),
                    "freq_hz": float(f_hz), "spw": int(spw)}
    if best is None:
        raise ValueError("no unflagged baseline: u_max cannot be determined")
    return best


def cell_from_umax(u_max_lambda: float, samples: float = CELL_SAMPLES_PER_UMAX) -> float:
    """Cell size in arcsec, ``1 / (samples * u_max)`` radians.

    ``u_max`` is in wavelengths. With the default ``samples = 5`` the longest
    baseline's fringe is sampled by five pixels. Raises ``ValueError`` for a
    non-positive or non-finite ``u_max`` or a non-positive ``samples``.
    """
    if not (u_max_lambda > 0.0 and math.isfinite(u_max_lambda)):
        raise ValueError(f"u_max must be positive and finite; got {u_max_lambda!r}")
    if not samples > 0.0:
        raise ValueError(f"samples must be positive; got {samples!r}")
    return ARCSEC_PER_RAD / (samples * u_max_lambda)


# ============================================================================
# Public API
# ============================================================================
def get_array_info(vis: str) -> Dict[str, Any]:
    """Return basic array properties of an MS (replacement for ValueMapping).

    ``vis`` is the path of the measurement set; its ANTENNA, POLARIZATION
    and SPECTRAL_WINDOW subtables are read (read-only).

    Returns
    -------
    dict
        with keys::

            n_antennas              : int
            dish_diameters_m        : list of float (ANTENNA/DISH_DIAMETER; [] if absent)
            min_dish_diameter_m     : float (smallest dish; 12 m fallback if absent)
            n_polarizations         : int (NUM_CORR of POLARIZATION row 0)
            spw_bandwidths_hz       : list of float (TOTAL_BANDWIDTH per SPW)
            spw_total_bandwidth_hz  : float
            spw_mean_freqs_hz       : list of float (mean frequency per SPW)
    """
    _require_casa()
    info: Dict[str, Any] = {}

    tb = casatools.table()
    tb.open(vis + "/ANTENNA")
    try:
        info["n_antennas"] = int(len(tb.getcol("NAME")))
        diam = tb.getcol("DISH_DIAMETER") if "DISH_DIAMETER" in tb.colnames() else []
        info["dish_diameters_m"] = [float(x) for x in diam]
    finally:
        tb.close()
    info["min_dish_diameter_m"] = smallest_dish_diameter(info["dish_diameters_m"])["diameter_m"]

    tb.open(vis + "/POLARIZATION")
    try:
        corr_types = tb.getcol("NUM_CORR")
        info["n_polarizations"] = int(corr_types[0]) if corr_types.size > 0 else 0
    finally:
        tb.close()

    tb.open(vis + "/SPECTRAL_WINDOW")
    try:
        bw = tb.getcol("TOTAL_BANDWIDTH")
        info["spw_bandwidths_hz"] = [float(x) for x in bw]
        info["spw_total_bandwidth_hz"] = float(np.sum(bw))
        # Mean freq per spw
        means = []
        for ispw in range(len(bw)):
            cf = tb.getcell("CHAN_FREQ", ispw)
            means.append(float(np.mean(cf)))
        info["spw_mean_freqs_hz"] = means
    finally:
        tb.close()

    return info


def _on_source_seconds(msmd, field: Optional[str], intent: str) -> float:
    """The sum behind :func:`get_on_source_time` on an open msmetadata tool, one observation (EB) at a time.

    Scan numbers repeat between the observations of a concatenated MS (concat keeps them), and msmetadata's
    default ``obsid=-1`` means every observation: scan 5 of two EBs a day apart was one scan whose first-to-last
    span is a day. The scans with ``intent`` are taken per observation; when
    no observation has a scan with it (the call fails, or returns nothing: an MS without that intent) every scan
    counts. ``field``: a FIELD_ID, or a name, which selects every FIELD row of that name (concat keeps rows of one
    name whose directions differ).
    """
    try:
        n_obs = max(int(msmd.nobservations()), 1)
    except Exception:
        n_obs = 1
    per_obs = {}
    for obs in range(n_obs):
        try:
            per_obs[obs] = [int(s) for s in msmd.scansforintent(intent, obsid=obs)]
        except Exception:
            per_obs[obs] = []
    if not any(per_obs.values()):
        per_obs = {obs: [int(s) for s in msmd.scannumbers(obsid=obs)] for obs in range(n_obs)}
    fids = None
    if field is not None:
        try:
            fids = [int(field)]
        except ValueError:
            fids = [int(f) for f in msmd.fieldsforname(field)]
    total_sec = 0.0
    for obs, scans in per_obs.items():
        if fids is not None:
            wanted = set()
            for fid in fids:
                try:
                    wanted |= {int(s) for s in msmd.scansforfield(fid, obsid=obs)}
                except Exception:      # the field is not observed in this observation
                    continue
            scans = [s for s in scans if s in wanted]
        for s in scans:
            times = msmd.timesforscan(s, obsid=obs)
            if len(times) < 2:
                continue
            # Sum of integration intervals approximated by (last - first).
            # For sub-scan boundaries, this is a slight under-estimate;
            # for ALMA continuum scans the error is well below 1%.
            total_sec += float(times[-1] - times[0])
    return total_sec


def get_on_source_time(
    vis: str,
    field: Optional[str] = None,
    intent: str = "OBSERVE_TARGET#ON_SOURCE",
) -> float:
    """Total on-source integration time in seconds (replaces timeOnSource).

    ``vis`` is the measurement set; ``field`` a FIELD_ID or field name
    (None: all fields; a name selects every FIELD row of that name);
    ``intent`` the scan intent (all scans when no observation has a scan
    with it). For every selected scan of every observation (EB) the span
    ``last - first`` of casatools.msmetadata.timesforscan() is summed, so a
    scan contributes one integration less than its full length; a scan
    that holds several fields (a mosaic) counts in full for each of them.
    """
    _require_casa()
    msmd = casatools.msmetadata()
    msmd.open(vis)
    try:
        return _on_source_seconds(msmd, field, intent)
    finally:
        msmd.close()


def get_median_frequency(
    vis: str,
    intent: str = "OBSERVE_TARGET#ON_SOURCE",
    ignore_chanavg_spws: bool = True,
) -> float:
    """Median of the mean frequencies of SPWs with the given intent.

    Replaces analysisUtils.medianFrequencyOfIntent. ``vis`` is the
    measurement set and ``intent`` the scan intent (all spws when
    the intent query raises an error). WVR spws are excluded; with
    ``ignore_chanavg_spws`` single-channel spws are excluded as well
    whenever a multi-channel spw remains. Returns Hz; raises
    ``RuntimeError`` when no spw is left.
    """
    _require_casa()
    msmd = casatools.msmetadata()
    msmd.open(vis)
    try:
        try:
            spws = list(msmd.spwsforintent(intent))
        except Exception:
            spws = list(range(msmd.nspw()))

        # Exclude WVR spws (these have name containing 'WVR' in ALMA MSes)
        try:
            wvr = set(msmd.wvrspws())
        except Exception:
            wvr = set()
        spws = [s for s in spws if s not in wvr]

        if ignore_chanavg_spws:
            # Single-channel spws are usually chan-averaged WVR-derived spws
            multi = [s for s in spws if msmd.nchan(s) > 1]
            if multi:
                spws = multi

        if not spws:
            raise RuntimeError(f"No SPWs found with intent={intent!r}")

        freqs = [float(msmd.meanfreq(s)) for s in spws]
        return float(np.median(freqs))
    finally:
        msmd.close()


def _casa_column_reader(table_path: str, column: str) -> np.ndarray:
    """Read one column of a CASA table as an array (raises KeyError if the column is absent; read-only)."""
    _require_casa()
    tb = casatools.table()
    tb.open(table_path, nomodify=True)
    try:
        if column not in tb.colnames():
            raise KeyError(f"{table_path} has no column {column!r}")
        return np.asarray(tb.getcol(column))
    finally:
        tb.close()


def get_dish_diameter_m(
    vis: str,
    fallback_m: float = ALMA_DISH_DIAMETER_M,
    table_reader=None,
) -> Dict[str, Any]:
    """Smallest dish diameter of the array, read from ``ANTENNA/DISH_DIAMETER``.

    The smallest dish has the largest primary beam, so it sets the field of
    view that must be imaged. ``fallback_m`` (12 m) is used only when the
    column is missing or holds no positive value.

    ``table_reader(table_path, column)`` returns the column as an array; the
    default reads it with casatools (tests pass a fake reader). The result is
    the dict of :func:`smallest_dish_diameter`.
    """
    reader = table_reader if table_reader is not None else _casa_column_reader
    try:
        diameters = reader(vis + "/ANTENNA", "DISH_DIAMETER")
    except Exception:  # column absent or table unreadable -> fallback
        diameters = None
    return smallest_dish_diameter(diameters, fallback_m=fallback_m)


def _field_id_for(vis: str, field: Optional[str]) -> Optional[int]:
    """FIELD_ID for a field given as an ID string or a NAME (None or '' gives None).

    A name is looked up in ``vis``/FIELD; the first row with that NAME is
    returned and ``ValueError`` is raised when there is none.
    """
    if field is None or str(field).strip() == "":
        return None
    try:
        return int(field)
    except ValueError:
        pass
    names = list(_casa_column_reader(vis + "/FIELD", "NAME"))
    matches = [i for i, n in enumerate(names) if n == field]
    if not matches:
        raise ValueError(f"Field name {field!r} not found in {vis}/FIELD")
    return matches[0]


# Number of visibility samples (npol * nchan * nrow) read per chunk when
# scanning the MAIN table, so that large MSs are never loaded at once.
_CHUNK_SAMPLES = 20_000_000


def get_uv_max(vis: str, field: Optional[str] = None) -> Dict[str, Any]:
    """Longest unflagged baseline at the highest frequency, in wavelengths.

    For every data description the cross-correlation MAIN rows of the field
    are scanned in chunks; a row counts when it has at least one unflagged
    sample. The
    result is ``u_max = max over spw of max|uv| (m) * f_max / c`` with
    ``f_max`` the highest channel frequency that has unflagged data in the
    counted rows. ``vis`` is the measurement set (read-only) and ``field`` a
    FIELD_ID or field name (None: all fields). A field name selects the first
    FIELD row with that name only.

    Returns
    -------
    dict
        ``u_max_lambda``, ``baseline_m`` (``|uv|`` of the longest counted row),
        ``freq_hz`` (f_max of the spw giving u_max), ``spw``, ``fmin_hz``
        (lowest unflagged channel frequency over all spws), ``fmax_hz``.

    Raises
    ------
    ValueError
        If a field name is not in the FIELD table, or if no unflagged
        cross-correlation row remains (:func:`uv_max_from_maxima`).
    RuntimeError
        If casatools is not available.
    """
    _require_casa()
    fid = _field_id_for(vis, field)
    dd_spw = _casa_column_reader(vis + "/DATA_DESCRIPTION", "SPECTRAL_WINDOW_ID")
    tb = casatools.table()
    tb.open(vis + "/SPECTRAL_WINDOW")
    try:
        chan_freq = {i: np.asarray(tb.getcell("CHAN_FREQ", i), dtype=float)
                     for i in range(tb.nrows())}
    finally:
        tb.close()

    max_uv: Dict[int, float] = {}
    chan_any: Dict[int, np.ndarray] = {}
    tb.open(vis)
    try:
        for dd in range(len(dd_spw)):
            query = f"DATA_DESC_ID=={dd} && ANTENNA1!=ANTENNA2"   # autocorrelations are no baselines
            if fid is not None:
                query += f" && FIELD_ID=={fid}"
            sub = tb.query(query, columns="UVW,FLAG,FLAG_ROW")
            try:
                nrow = sub.nrows()
                if nrow == 0:
                    continue
                spw = int(dd_spw[dd])
                npol, nchan = np.asarray(sub.getcell("FLAG", 0)).shape
                chunk = max(1, _CHUNK_SAMPLES // max(1, npol * nchan))
                for start in range(0, nrow, chunk):
                    nr = min(chunk, nrow - start)
                    m, ok = max_uv_of_unflagged_rows(
                        sub.getcol("UVW", start, nr),
                        sub.getcol("FLAG", start, nr),
                        sub.getcol("FLAG_ROW", start, nr),
                    )
                    max_uv[spw] = max(max_uv.get(spw, 0.0), m)
                    prev = chan_any.get(spw)
                    chan_any[spw] = ok if prev is None else (prev | ok)
            finally:
                sub.close()
    finally:
        tb.close()

    fmax: Dict[int, float] = {}
    fmin_all: List[float] = []
    for spw, ok in chan_any.items():
        if ok.any():
            freqs = chan_freq[spw][ok]
            fmax[spw] = float(freqs.max())
            fmin_all.append(float(freqs.min()))
    best = uv_max_from_maxima(max_uv, fmax)
    best["fmin_hz"] = float(min(fmin_all))
    best["fmax_hz"] = float(max(fmax.values()))
    return best


def weight_column_queries(colnames, query: str) -> List[Tuple[str, str]]:
    """(TaQL query, weight column) pairs that together select the rows of ``query``.

    WEIGHT_SPECTRUM is read on the rows where its cell is defined and WEIGHT
    on the others. A concat of MSs with and without WEIGHT_SPECTRUM defines it
    on the rows of some inputs only (the earliest input decides whether the
    column exists), and reading an undefined cell aborts CASA 6.5.1
    ("TiledStMan: calcCacheSize: invalid arguments"): a presence check on the
    first row of a data description is not enough. TaQL ``ISDEFINED`` splits the rows; tclean likewise uses
    WEIGHT_SPECTRUM where it is defined.

    ``colnames`` are the MAIN table's column names and ``query`` a TaQL
    selection. Returns a list of ``(query, column)`` pairs: one pair with
    WEIGHT when the table has no WEIGHT_SPECTRUM column, otherwise two.
    """
    if "WEIGHT_SPECTRUM" not in list(colnames):
        return [(query, "WEIGHT")]
    return [(f"({query}) && ISDEFINED(WEIGHT_SPECTRUM)", "WEIGHT_SPECTRUM"),
            (f"({query}) && !ISDEFINED(WEIGHT_SPECTRUM)", "WEIGHT")]


def stokes_i_weight_sum(vis: str, field: Optional[str] = None,
                        chunk_samples: int = _CHUNK_SAMPLES) -> Dict[str, Any]:
    """The sumwt a natural-weighted Stokes I image of the field must have.

    CASA tests verify the following formula. tclean's
    natural-weighting sumwt (mfs, and tt0 of mtmfs, with or without reffreq)
    is the sum, over the cross-correlation rows without FLAG_ROW and the
    channels where both parallel hands are unflagged, of ``w_p + w_q``
    (with a single parallel hand, ``w_p``), WEIGHT_SPECTRUM on the rows where
    it is defined and WEIGHT elsewhere (:func:`weight_column_queries`); a
    zero weight is not a flag, autocorrelations do not count. AJISAI passes
    the imaged field. Under CASA 6.5.1 it equals tclean's sumwt to better than
    1e-8 with unequal hand weights, one-hand and channel flags and
    per-channel weights (``tests/test_casa_imaging_checks.py``).

    ``vis`` is the measurement set (read-only), ``field`` a FIELD_ID or field
    name (None: all fields) and ``chunk_samples`` the number of samples read
    per chunk. Returns a dict with ``expected_sumwt``, ``per_spw`` (the sum
    per spw, keyed by the spw as a string), ``n_rows``, ``n_samples``,
    ``weight_column`` and ``rule`` (the rule in words).
    """
    _require_casa()
    from .solint import PARALLEL_HANDS

    fid = _field_id_for(vis, field)
    dd_spw = _casa_column_reader(vis + "/DATA_DESCRIPTION", "SPECTRAL_WINDOW_ID")
    dd_pol = _casa_column_reader(vis + "/DATA_DESCRIPTION", "POLARIZATION_ID")
    tb = casatools.table()
    tb.open(vis + "/POLARIZATION")
    try:
        corr = [np.asarray(tb.getcell("CORR_TYPE", i)).ravel() for i in range(tb.nrows())]
    finally:
        tb.close()
    total = 0.0
    per_spw: Dict[int, float] = {}
    n_rows = n_samples = 0
    used = set()
    tb.open(vis)
    try:
        cols = tb.colnames()
        for dd in range(len(dd_spw)):
            par = [i for i, c in enumerate(corr[int(dd_pol[dd])]) if int(c) in PARALLEL_HANDS][:2]
            if not par:                         # no parallel hand: no Stokes I sample
                continue
            query = f"DATA_DESC_ID=={dd} && ANTENNA1!=ANTENNA2 && !FLAG_ROW"
            if fid is not None:
                query += f" && FIELD_ID=={fid}"
            spw = int(dd_spw[dd])
            for q, wcol in weight_column_queries(cols, query):
                sub = tb.query(q, columns=f"FLAG,{wcol}")
                try:
                    nrow = sub.nrows()
                    if nrow == 0:
                        continue
                    used.add(wcol)
                    npol, nchan = np.asarray(sub.getcell("FLAG", 0)).shape
                    chunk = max(1, chunk_samples // max(1, npol * nchan))
                    for start in range(0, nrow, chunk):
                        nr = min(chunk, nrow - start)
                        f = np.asarray(sub.getcol("FLAG", start, nr), dtype=bool)
                        ok = ~f[par[0]] & ~f[par[-1]]           # (nchan, nrow): both hands unflagged
                        w = np.asarray(sub.getcol(wcol, start, nr), dtype=np.float64)
                        ww = w[par[0]] + w[par[1]] if len(par) == 2 else w[par[0]]
                        if ww.ndim == 1:                        # WEIGHT: the same for every channel
                            count = ok.sum(axis=0)
                            s_chunk = float(np.sum(np.where(count > 0, ww, 0.0) * count))
                        else:
                            s_chunk = float(np.sum(ww[ok]))
                        total += s_chunk
                        per_spw[spw] = per_spw.get(spw, 0.0) + s_chunk
                        n_rows += nr
                        n_samples += int(ok.sum())
                finally:
                    sub.close()
    finally:
        tb.close()
    return {"expected_sumwt": total, "per_spw": {str(k): v for k, v in sorted(per_spw.items())},
            "n_rows": n_rows, "n_samples": n_samples,
            "weight_column": (" and ".join(sorted(used)) + (" (per row)" if len(used) > 1 else "")
                              if used else None),
            "rule": ("sum over the cross-correlation rows without FLAG_ROW and the channels where "
                     "both parallel hands are unflagged of w_p + w_q (WEIGHT_SPECTRUM where "
                     "defined, else WEIGHT) = tclean's natural-weighting Stokes I sumwt")}


def read_vis_summary(vis: str, field: Optional[str] = None, band_halves: bool = False,
                     chunk_samples: int = _CHUNK_SAMPLES, per_hand: bool = False):
    """Read DATA, MODEL_DATA, WEIGHT and FLAG of a field once into an ``ajisai.solint.VisSummary``.

    The held-out evaluation uses the four columns from this single pass to solve in NumPy.

    Cross-correlations of the field only; per row the sums of
    :func:`ajisai.solint.reduce_visibilities` over the parallel hands
    (WEIGHT_SPECTRUM on the rows where it is defined, else WEIGHT:
    :func:`weight_column_queries`), the UV
    distance (m), the INTERVAL, the row's weight in the predicted solution time
    (``W`` of the reduction) and, with ``band_halves=True``, the sums over
    the lower and upper half of each spw's channels. ``per_hand=True`` adds the
    sums of each parallel hand (``S_hand``, ``y_hand``, ``y_half_hand``), with
    which :meth:`ajisai.solint.VisSummary.track_phase` brings the data back
    after a gain table per polarisation. Rows without any valid
    sample are dropped; the first and last TIME of every (observation, scan)
    are taken over all its rows before that, fully flagged rows included
    (``VisSummary.scan_bounds``: gaincal's time grid starts at the first row of the scan). The table is opened
    read-only.

    ``vis`` is the measurement set (it must have MODEL_DATA), ``field`` a
    FIELD_ID or field name (None: all fields) and ``chunk_samples`` the
    number of samples read per chunk. The rows of the returned
    ``VisSummary`` are sorted by observation, spw, antenna pair and time;
    it also carries the antenna names and the per-spw centre frequency,
    baseband and bandwidth. Raises ``RuntimeError`` without MODEL_DATA, or
    with ``band_halves=True`` for an spw of one channel.
    """
    _require_casa()
    from .solint import VisSummary, reduce_visibilities

    fid = _field_id_for(vis, field)
    spw_freq, spw_bb = spectral_window_info(vis)
    spw_bw = spectral_window_bandwidths(vis)
    dd_spw = _casa_column_reader(vis + "/DATA_DESCRIPTION", "SPECTRAL_WINDOW_ID")
    dd_pol = _casa_column_reader(vis + "/DATA_DESCRIPTION", "POLARIZATION_ID")
    names = [str(n) for n in _casa_column_reader(vis + "/ANTENNA", "NAME")]
    tb = casatools.table()
    tb.open(vis + "/POLARIZATION")
    try:
        corr = [np.asarray(tb.getcell("CORR_TYPE", i)).ravel() for i in range(tb.nrows())]
    finally:
        tb.close()
    parts: Dict[str, List[np.ndarray]] = {k: [] for k in (
        "time", "obs", "scan", "spw", "a1", "a2", "y", "P", "S", "uv", "yh", "Ph", "iv", "w", "field", "Sp", "yp", "yhp")}
    bounds: Dict[Tuple[int, int], Tuple[float, float]] = {}
    tb.open(vis)
    try:
        cols = tb.colnames()
        if "MODEL_DATA" not in cols:
            raise RuntimeError(f"{vis} has no MODEL_DATA column; predict the model first")
        queries = []
        for dd in range(len(dd_spw)):
            query = f"DATA_DESC_ID=={dd} && ANTENNA1!=ANTENNA2"
            if fid is not None:
                query += f" && FIELD_ID=={fid}"
            queries += [(dd, q, wcol) for q, wcol in weight_column_queries(cols, query)]
        for dd, query, wcol in queries:
            sub = tb.query(query)
            try:
                nrow = sub.nrows()
                if nrow == 0:
                    continue
                npol, nchan = np.asarray(sub.getcell("FLAG", 0)).shape
                chunk = max(1, chunk_samples // max(1, npol * nchan))
                ctypes = corr[int(dd_pol[dd])]
                for start in range(0, nrow, chunk):
                    nr = min(chunk, nrow - start)
                    red = reduce_visibilities(
                        sub.getcol("DATA", start, nr), sub.getcol("MODEL_DATA", start, nr),
                        sub.getcol("FLAG", start, nr), sub.getcol(wcol, start, nr),
                        sub.getcol("FLAG_ROW", start, nr), ctypes,
                        halves=band_halves and nchan >= 2, per_hand=per_hand)
                    keep = red["n_valid"] > 0
                    uvw = sub.getcol("UVW", start, nr)
                    t_all = sub.getcol("TIME", start, nr)
                    o_all = sub.getcol("OBSERVATION_ID", start, nr)
                    s_all = sub.getcol("SCAN_NUMBER", start, nr)
                    _update_scan_bounds(bounds, o_all, s_all, t_all)
                    parts["time"].append(t_all[keep])
                    parts["obs"].append(o_all[keep])
                    parts["scan"].append(s_all[keep])
                    parts["field"].append(sub.getcol("FIELD_ID", start, nr)[keep])      # per-field G1
                    parts["iv"].append(sub.getcol("INTERVAL", start, nr)[keep])
                    parts["w"].append(red["W"][keep])
                    parts["spw"].append(np.full(int(keep.sum()), int(dd_spw[dd])))
                    parts["a1"].append(sub.getcol("ANTENNA1", start, nr)[keep])
                    parts["a2"].append(sub.getcol("ANTENNA2", start, nr)[keep])
                    parts["y"].append(red["y"][keep])
                    parts["P"].append(red["P"][keep])
                    parts["S"].append(red["S"][keep])
                    parts["uv"].append(np.hypot(uvw[0], uvw[1])[keep])
                    if band_halves:
                        if "y_half" not in red:
                            raise RuntimeError(f"spw {int(dd_spw[dd])} of {vis} has one channel; "
                                               f"the band cannot be split into halves")
                        parts["yh"].append(red["y_half"][:, keep])
                        parts["Ph"].append(red["P_half"][:, keep])
                    if per_hand:
                        parts["Sp"].append(red["S_hand"][:, keep])
                        parts["yp"].append(red["y_hand"][:, keep])
                        if band_halves:
                            parts["yhp"].append(red["y_half_hand"][..., keep])
            finally:
                sub.close()
    finally:
        tb.close()
    # Peak memory: assemble one column at a time. Each column's chunks are joined, put in
    # row order and released before the next; integer columns become int64 here, once.
    def column(k):
        v = parts.pop(k)
        return np.concatenate(v, axis=-1) if v else np.zeros(0)

    keys = {k: column(k) for k in ("time", "obs", "spw", "a1", "a2")}
    order = np.lexsort((keys["time"], keys["a2"], keys["a1"], keys["spw"], keys["obs"]))

    def pick(x, dtype=None):
        x = x[..., order] if x.ndim >= 2 else x[order]
        return x if dtype is None else x.astype(dtype, copy=False)

    out = {"time": pick(keys.pop("time"))}
    for k in ("obs", "spw", "a1", "a2"):
        out[k] = pick(keys.pop(k), np.int64)
    out["scan"] = pick(column("scan"), np.int64)
    for k in ("y", "P", "S", "uv", "iv", "w"):
        out[k] = pick(column(k))
    fld = column("field")
    out["field"] = pick(fld).astype(np.int64) if fld.size else None
    del fld
    yh, ph = column("yh"), column("Ph")
    out["yh"] = pick(yh) if band_halves else None
    del yh
    out["Ph"] = pick(ph) if band_halves else None
    del ph
    for k in ("Sp", "yp", "yhp"):
        x = column(k)
        out[k] = pick(x) if per_hand and (k != "yhp" or band_halves) else None
        del x

    return VisSummary(
        time=out.pop("time"), obs=out.pop("obs"), scan=out.pop("scan"),
        spw=out.pop("spw"), a1=out.pop("a1"), a2=out.pop("a2"), y=out.pop("y"),
        P=out.pop("P"), antenna_names=names, S=out.pop("S"), uvdist_m=out.pop("uv"),
        y_half=out.pop("yh"), P_half=out.pop("Ph"), source=str(vis),
        interval=out.pop("iv"), w=out.pop("w"), scan_bounds=bounds,
        spw_freq_hz=spw_freq, spw_baseband=spw_bb, spw_bandwidth_hz=spw_bw,
        field=out.pop("field"), S_hand=out.pop("Sp"), y_hand=out.pop("yp"), y_half_hand=out.pop("yhp"))


def spectral_window_info(vis: str) -> Tuple[Dict[int, float], Dict[int, Optional[int]]]:
    """The centre frequency (Hz) and the baseband of every spectral window of ``vis``.

    The frequencies scale a combined-spw solve as
    applycal 'linearPD' does; the baseband is read from the ALMA spw name
    (``...#BB_k#...``), None where the name has none (then per-baseband
    solves are not offered).

    Returns two dicts keyed by spw ID: the mean CHAN_FREQ in Hz and the
    baseband number (or None). Read-only.
    """
    _require_casa()
    tb = casatools.table()
    tb.open(vis + "/SPECTRAL_WINDOW", nomodify=True)
    try:
        n = tb.nrows()
        freq = {i: float(np.mean(np.asarray(tb.getcell("CHAN_FREQ", i), dtype=float))) for i in range(n)}
        names = [str(x) for x in tb.getcol("NAME")] if n else []
    finally:
        tb.close()
    bb: Dict[int, Optional[int]] = {}
    for i, nm in enumerate(names):
        m = re.search(r"BB_(\d+)", nm)
        bb[i] = int(m.group(1)) if m else None
    return freq, bb


def spectral_window_bandwidths(vis: str) -> Dict[int, float]:
    """The TOTAL_BANDWIDTH (Hz) of every spectral window of ``vis`` (read-only).

    These bandwidths weight the reference frequency of a
    combined-spw solve (``solint.bandwidth_weighted_frequency``). Returns
    ``{spw_id: bandwidth_hz}``.
    """
    _require_casa()
    tb = casatools.table()
    tb.open(vis + "/SPECTRAL_WINDOW")
    try:
        return {i: float(tb.getcell("TOTAL_BANDWIDTH", i)) for i in range(tb.nrows())}
    finally:
        tb.close()


def spws_with_data(vis: str, field=None) -> Dict[int, List[int]]:
    """Observation -> the spectral windows with unflagged cross-correlation data of ``field`` (read-only).

    These are the spws that one gaincal call with ``spw`` in
    ``combine`` solves together. Their bandwidth-weighted mean is the reference
    frequency of the table (the fixed schedule; the data mode takes them
    from its summary). A row counts when FLAG_ROW is false and not every
    FLAG is set (TaQL, evaluated in the table system).

    ``field`` is a FIELD_ID or field name (None: all fields). Returns
    ``{observation_id: sorted spw IDs}``.
    """
    _require_casa()
    fid = _field_id_for(vis, None if field is None else str(field))
    dd_spw = _casa_column_reader(vis + "/DATA_DESCRIPTION", "SPECTRAL_WINDOW_ID")
    cond = "ANTENNA1 != ANTENNA2 && NOT FLAG_ROW && NOT ALL(FLAG)"
    if fid is not None:
        cond = f"FIELD_ID == {int(fid)} && " + cond
    tb = casatools.table()
    tb.open(vis)
    try:
        q = tb.query(cond, columns="OBSERVATION_ID, DATA_DESC_ID")
        try:
            pairs = (set(zip(np.asarray(q.getcol("OBSERVATION_ID")).tolist(),
                             np.asarray(q.getcol("DATA_DESC_ID")).tolist())) if q.nrows() else set())
        finally:
            q.close()
    finally:
        tb.close()
    out: Dict[int, set] = {}
    for o, d in pairs:
        out.setdefault(int(o), set()).add(int(dd_spw[int(d)]))
    return {o: sorted(v) for o, v in sorted(out.items())}


def _update_scan_bounds(bounds: Dict[Tuple[int, int], Tuple[float, float]], obs, scan, time) -> None:
    """Widen the (first, last) TIME of every (observation, scan) by the given rows.

    ``obs``, ``scan`` and ``time`` (MJD seconds) are per-row arrays of equal
    length; ``bounds`` is updated in place.
    """
    obs = np.asarray(obs)
    scan = np.asarray(scan)
    time = np.asarray(time, dtype=float)
    if time.size == 0:
        return
    keys = np.stack([obs, scan])
    uk, inv = np.unique(keys, axis=1, return_inverse=True)
    inv = np.asarray(inv).ravel()
    lo = np.full(uk.shape[1], np.inf)
    hi = np.full(uk.shape[1], -np.inf)
    np.minimum.at(lo, inv, time)
    np.maximum.at(hi, inv, time)
    for j in range(uk.shape[1]):
        k = (int(uk[0, j]), int(uk[1, j]))
        if k in bounds:
            lo_j, hi_j = bounds[k]
            bounds[k] = (min(lo_j, float(lo[j])), max(hi_j, float(hi[j])))
        else:
            bounds[k] = (float(lo[j]), float(hi[j]))


def get_antenna_rows(vis: str):
    """NAME, STATION and positions of every ANTENNA row, in row order.

    Returns a tuple ``(names, stations, positions)``: two lists of str and a
    numpy array of shape (n, 3) with the geocentric ITRF X, Y, Z in metres.
    Raises ``RuntimeError`` if casatools is not available.
    """
    _require_casa()
    tb = casatools.table()
    tb.open(str(vis) + "/ANTENNA")
    try:
        return ([str(n) for n in tb.getcol("NAME")], [str(x) for x in tb.getcol("STATION")],
                np.asarray(tb.getcol("POSITION")).T.copy())
    finally:
        tb.close()


def get_antenna_positions(vis: str) -> Dict[str, np.ndarray]:
    """Antenna positions by name from the ANTENNA table.

    Parameters
    ----------
    vis : str
        Path to the MeasurementSet (read-only).

    Returns
    -------
    dict
        ``{name: position}`` with str keys and numpy.ndarray values. Each position is a copy of the ANTENNA
        POSITION cell: shape (3,), geocentric ITRF X, Y, Z in metres.

    Raises
    ------
    RuntimeError
        If casatools is not available.

    Notes
    -----
    When several ANTENNA rows share a NAME, the position of the last such
    row is kept and a ``UserWarning`` is issued. Use
    :func:`get_antenna_rows` for the positions of every row. The pipeline
    uses this function only for the baseline-length distribution.
    """
    names, _, positions = get_antenna_rows(vis)
    out = {name: pos.copy() for name, pos in zip(names, positions)}
    if len(out) < len(names):
        warnings.warn(f"{len(names) - len(out)} ANTENNA row(s) of {vis} share a NAME with another row; "
                      "get_antenna_positions keeps the last position of each name")
    return out


def get_antenna_ids_with_rows(vis: str, field: Optional[str] = None) -> set:
    """ANTENNA ids at either end of a selected MAIN row, regardless of flags."""
    _require_casa()
    fid = _field_id_for(vis, field)
    tb = casatools.table()
    tb.open(vis)
    used = set()
    try:
        for start in range(0, tb.nrows(), _CHUNK_SAMPLES):
            n = min(_CHUNK_SAMPLES, tb.nrows() - start)
            keep = slice(None) if fid is None else tb.getcol("FIELD_ID", start, n) == fid
            for name in ("ANTENNA1", "ANTENNA2"):
                used.update(map(int, np.unique(tb.getcol(name, start, n)[keep])))
    finally:
        tb.close()
    return used


def get_antennas_with_rows(vis: str) -> set:
    """Display names of the rows in use."""
    used = get_antenna_ids_with_rows(vis)
    atb = casatools.table()
    atb.open(vis + "/ANTENNA")
    try:
        names = [str(n) for n in atb.getcol("NAME")]
    finally:
        atb.close()
    return {names[i] for i in used if 0 <= i < len(names)}


def _flag_axes(shape):
    axes = re.fullmatch(r"\[\s*(\d+)\s*,\s*(\d+)\s*\]", shape)
    return tuple(map(int, axes.groups())) if axes else None


def _uniform_flag_shape(sub, nrow, row_limit, base=None, sel=""):
    """Prove uniformity without transferring a shape string per variable cell.

    ``sub`` is the selection ``sel`` of the open table ``base``. TaQL runs
    on ``base`` with ``sel`` in its condition, because a selection made by
    a query is not a table that a further TaQL command can name.
    None means the caller must split by data description or check the
    strings. A sample alone is never evidence for the remaining rows.
    """
    nr = min(2, nrow, row_limit)
    shapes = sub.getcolshapestring("FLAG", 0, nr)
    if len(shapes) not in (1, nr) or shapes[0] != shapes[-1]:
        return None
    axes = _flag_axes(shapes[0])
    if axes is None:
        return None
    if len(shapes) == nr == nrow:
        return axes
    # A single shape for a multi-row request is the fixed-column result.
    # Confirm it with the descriptor when the reader exposes isvarcol.
    if nr > 1 and len(shapes) == 1 and (not hasattr(sub, "isvarcol") or not sub.isvarcol("FLAG")):
        return axes
    return _check_flag_axes(sub if base is None else base, axes, sel)


def _check_flag_axes(tb, axes, sel):
    # The selection includes the probe row. The query must match ONE axis
    # order for the entire selection, never either orientation per cell.
    for npol, nchan in dict.fromkeys((axes, axes[::-1])):
        try:
            cond = ("!ISDEFINED(FLAG) || NDIM(FLAG) != 2 || "
                    f"ANY(SHAPE(FLAG) != [{npol}, {nchan}])")
            if sel:
                cond = f"({sel}) && ({cond})"
            different = tb.query(cond + " LIMIT 1")
        except RuntimeError:
            # Some table readers cannot evaluate shape expressions.
            return None
        try:
            if different.nrows() == 0:
                return axes
        finally:
            different.close()
    return None


def _flag_shape(sub, dd, nrow, row_limit, offset=0):
    """Check a data description before any potentially mixed-shape FLAG read."""
    shape = None
    for start in range(0, nrow, row_limit):
        nr = min(row_limit, nrow - start)
        shapes = sub.getcolshapestring("FLAG", offset + start, nr)
        # A fixed-shape column reports one shape, a variable column one per row.
        if len(shapes) != nr:
            if len(shapes) != 1 or (hasattr(sub, "isvarcol") and sub.isvarcol("FLAG")):
                raise RuntimeError(f"Cannot read FLAG shapes for DATA_DESC_ID {dd}")
        if shape is None:
            shape = shapes[0]
        uniform = (np.all(shapes == shape) if isinstance(shapes, np.ndarray)
                   else shapes.count(shape) == len(shapes))
        if not uniform:
            raise RuntimeError(f"Inconsistent FLAG shapes for DATA_DESC_ID {dd}")
        del shapes
    axes = _flag_axes(shape)
    if axes is None:
        raise RuntimeError(f"Invalid FLAG shape for DATA_DESC_ID {dd}")
    return axes


def _cell_axes(sub, column, start, nr):
    """The one shape of the cells of ``column`` in ``nr`` rows from ``start``, or None when they differ."""
    shapes = sub.getcolshapestring(column, start, nr)
    # A fixed-shape column reports one shape, a variable column one per row.
    if len(shapes) != nr and (len(shapes) != 1 or (hasattr(sub, "isvarcol") and sub.isvarcol(column))):
        return None
    first = shapes[0]
    uniform = (np.all(shapes == first) if isinstance(shapes, np.ndarray)
               else shapes.count(first) == len(shapes))
    axes = re.fullmatch(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]", first) if uniform else None
    return tuple(int(n) for n in axes.group(1).split(",")) if axes else None


def uv_klambda(uvdist_m, frequency_hz):
    """Convert projected distances in one data window to thousands of wavelengths."""
    if frequency_hz is None or not np.isfinite(frequency_hz) or frequency_hz <= 0:
        return None
    return np.asarray(uvdist_m, dtype=float) * frequency_hz / SPEED_OF_LIGHT_M_S / 1000


def visibility_weight_blocks(vis, field=None):
    """Yield cross-correlation weights, integration times and projected baseline lengths.

    Select the field and data description in the query. Read each selected
    flag and weight cell once, including when only some spectra are defined.
    The last item is the length in thousands of wavelengths, or None.
    """
    _require_casa()
    from .solint import PARALLEL_HANDS

    fid = _field_id_for(vis, field)
    spws = _casa_column_reader(vis + "/DATA_DESCRIPTION", "SPECTRAL_WINDOW_ID")
    pols = _casa_column_reader(vis + "/DATA_DESCRIPTION", "POLARIZATION_ID")
    try:
        frequencies, _ = spectral_window_info(vis)
    except Exception:
        frequencies = {}
    tb = casatools.table()
    tb.open(vis + "/POLARIZATION", nomodify=True)
    try:
        corr = [np.asarray(tb.getcell("CORR_TYPE", i)).ravel() for i in range(tb.nrows())]
    finally:
        tb.close()
    # Leave room for the row indices, the weight spectrum and its reduction.
    row_limit = max(1, _CHUNK_SAMPLES // 128)
    tb.open(vis, nomodify=True)
    try:
        columns = tb.colnames()
        for dd, (spw, pol) in enumerate(zip(spws, pols)):
            hands = [(p, int(c in (8, 12))) for p, c in enumerate(corr[int(pol)]) if c in PARALLEL_HANDS]
            query = f"DATA_DESC_ID == {dd} && ANTENNA1 != ANTENNA2"
            if fid is not None:
                query += f" && FIELD_ID == {fid}"
            shape = None
            for q, wcol in weight_column_queries(columns, query):
                sub = tb.query(q)
                try:
                    n = sub.nrows()
                    if not n:
                        continue
                    axes = _flag_shape(sub, dd, n, row_limit)
                    if shape is not None and axes != shape:
                        raise RuntimeError(f"Inconsistent FLAG shapes for DATA_DESC_ID {dd}")
                    shape = axes
                    chunk = min(row_limit, max(1, _CHUNK_SAMPLES // (16 * max(1, axes[0] * axes[1]))))
                    for start in range(0, n, chunk):
                        nr = min(chunk, n - start)
                        flags = sub.getcol("FLAG", start, nr)
                        if flags.shape != axes + (nr,):
                            raise RuntimeError(f"Inconsistent FLAG shapes for DATA_DESC_ID {dd}")
                        row_flag = sub.getcol("FLAG_ROW", start, nr)
                        # A block read of cells that differ in shape corrupts memory instead of raising.
                        if _cell_axes(sub, wcol, start, nr) != (axes if wcol == "WEIGHT_SPECTRUM" else axes[:1]):
                            raise RuntimeError(f"Inconsistent {wcol} shapes for DATA_DESC_ID {dd}")
                        w = sub.getcol(wcol, start, nr)
                        weights = []
                        for p, hand in hands:
                            valid = ~flags[p] & ~row_flag
                            wp = w[p]
                            valid &= np.isfinite(wp) & (wp > 0)
                            weights.append((hand, np.sum(np.where(valid, wp, 0.), axis=0, dtype=float)))
                        interval = sub.getcol("INTERVAL", start, nr) if "INTERVAL" in columns else None
                        lengths = None
                        if "UVW" in columns and spw in frequencies:
                            try:
                                if _cell_axes(sub, "UVW", start, nr) != (3,):
                                    raise RuntimeError("UVW cells of another shape")
                                uvw = sub.getcol("UVW", start, nr)
                                lengths = uv_klambda(np.hypot(uvw[0], uvw[1]), frequencies[spw])
                            except Exception:
                                # A missing coordinate must leave the weight record usable.
                                lengths = None
                        yield (int(spw), sub.getcol("TIME", start, nr), sub.getcol("OBSERVATION_ID", start, nr),
                               sub.getcol("ANTENNA1", start, nr), sub.getcol("ANTENNA2", start, nr), weights,
                               interval, lengths)
                finally:
                    sub.close()
    finally:
        tb.close()


class _FlagRowCounts:
    """Accumulate by MAIN id until ANTENNA.NAME determines the table length."""

    def __init__(self):
        self.counts: Dict[int, List[int]] = {}
        # Unpadded bincount lengths by statistic (total, flagged) and endpoint.
        self.lengths = [[0, 0], [0, 0]]

    def clear(self):
        self.counts.clear()
        self.lengths = [[0, 0], [0, 0]]

    def _add(self, ids, statistic, endpoint):
        if not ids.size:
            return
        width = int(ids.max()) + 1
        lengths = self.lengths[statistic]
        lengths[endpoint] = max(lengths[endpoint], width)
        if width > ids.size or ids.min() < 0:
            # A sparse or invalid id must not size an allocation or abort the read.
            keys, values = np.unique(ids, return_counts=True)
        else:
            hist = np.bincount(ids)
            keys = np.flatnonzero(hist)
            values = hist[keys]
        for key, value in zip(keys, values):
            self.counts.setdefault(int(key), [0, 0])[statistic] += int(value)

    def add_block(self, ant1, ant2, flagged):
        ant1, ant2 = np.asarray(ant1, int), np.asarray(ant2, int)
        cross = ant1 != ant2
        self._add(ant1, 0, 0)
        self._add(ant2[cross], 0, 1)
        self._add(ant1[flagged], 1, 0)
        self._add(ant2[cross & flagged], 1, 1)

    def read_blocks(self, sub, nrow, row_limit, axes, dd=None, *, offset=0, field_id=None):
        npol, nchan = axes
        chunk = min(row_limit, max(1, _CHUNK_SAMPLES // max(1, npol * nchan)))
        stop = offset + nrow
        for start in range(offset, stop, chunk):
            nr = min(chunk, stop - start)
            keep = None
            if field_id is not None:
                keep = sub.getcol("FIELD_ID", start, nr) == field_id
                if not keep.any():
                    continue
                if keep.all():
                    keep = None
            ant1 = sub.getcol("ANTENNA1", start, nr)
            ant2 = sub.getcol("ANTENNA2", start, nr)
            flags = sub.getcol("FLAG", start, nr)
            if flags.shape != (npol, nchan, nr):
                where = "selection" if dd is None else f"DATA_DESC_ID {dd}"
                raise RuntimeError(f"Inconsistent FLAG shapes for {where}")
            flagged = np.all(flags, axis=(0, 1))
            del flags
            if keep is not None:
                ant1, ant2, flagged = ant1[keep], ant2[keep], flagged[keep]
            self.add_block(ant1, ant2, flagged)
            del ant1, ant2, flagged

    def finish(self, n_ant):
        """Check the same two sums, in order, as flag_counts_by_id."""
        if not self.counts:
            return [(0, 0)] * n_ant
        low = min(self.counts)
        if low < 0:
            np.bincount([low])  # Preserve NumPy's negative-id exception.
        widths = []
        for left, right in self.lengths:
            left, right = max(n_ant, left), max(n_ant, right)
            if left != right and 1 not in (left, right):
                # Let NumPy report the incompatible shapes without allocating
                # histograms proportional to an out-of-range id.
                np.add(np.broadcast_to(0, left), np.broadcast_to(0, right))
            widths.append(right if left == 1 else left)
        if widths[0] != n_ant:
            raise ValueError("MAIN antenna id outside ANTENNA")
        return [tuple(self.counts.get(i, [0, 0])) for i in range(n_ant)]


def _field_dd_runs(tb, nrow, row_limit, field_id):
    """Yield contiguous selected rows of one data description within each block."""
    for start in range(0, nrow, row_limit):
        nr = min(row_limit, nrow - start)
        keep = tb.getcol("FIELD_ID", start, nr) == field_id
        if not keep.any():
            continue
        ids = tb.getcol("DATA_DESC_ID", start, nr)
        changes = keep[1:] != keep[:-1]
        changes |= keep[1:] & (ids[1:] != ids[:-1])
        left = 0
        for right in np.append(np.flatnonzero(changes) + 1, nr):
            right = int(right)
            if keep[left]:
                yield int(ids[left]), start + left, right - left
            left = right
        del ids


def _read_mixed_field(tb, nrow, row_limit, field_id, counts):
    """Verify every selected description before reading any FLAG values."""
    axes = {}
    verified = set()
    # Shape strings cost more per row than the two integer endpoints.
    shape_limit = min(row_limit, 65_536)
    for dd, start, nr in _field_dd_runs(tb, nrow, row_limit, field_id):
        if dd in verified:
            continue
        if dd not in axes:
            probe = _flag_shape(tb, dd, 1, row_limit, offset=start)
            if _check_flag_axes(tb, probe, f"DATA_DESC_ID == {dd}") is not None:
                axes[dd] = probe
                verified.add(dd)
                continue
        # An unselected row can defeat the proof even within this DD.
        # Check only selected runs, including agreement across block edges.
        shape = _flag_shape(tb, dd, nr, shape_limit, offset=start)
        if axes.setdefault(dd, shape) != shape:
            raise RuntimeError(f"Inconsistent FLAG shapes for DATA_DESC_ID {dd}")

    if not axes:
        return
    for dd, start, nr in _field_dd_runs(tb, nrow, row_limit, field_id):
        counts.read_blocks(tb, nr, row_limit, axes[dd], dd, offset=start)


def _read_flag_counts(tb, field_id, counts, row_limit):
    nrow = tb.nrows()
    if not nrow:
        return
    # Read MAIN ids even on the uniform path so a missing or unreadable
    # DATA_DESC_ID still fails before reading the visibility columns.
    ddids = set()
    for start in range(0, nrow, row_limit):
        nr = min(row_limit, nrow - start)
        ids = tb.getcol("DATA_DESC_ID", start, nr)
        if field_id is None:
            # MAIN usually contains runs of baselines with the same description.
            ddids.add(int(ids[0]))
            ddids.update(map(int, np.unique(ids[1:][ids[1:] != ids[:-1]])))
        del ids

    # Filtering after the FLAG read is safe only with a proof for all MAIN
    # rows, including other fields in the same block. Otherwise restrict
    # each read to a verified run of the selected field and a single DD.
    columns = tb.colnames() if hasattr(tb, "colnames") else ()
    if "FLAG" in columns:
        axes = _uniform_flag_shape(tb, nrow, row_limit)
        if axes is None and field_id is None and len(ddids) == 1:
            axes = _flag_shape(tb, next(iter(ddids)), nrow, row_limit)
        if axes is not None:
            if field_id is None:
                counts.read_blocks(tb, nrow, row_limit, axes)
                return
            try:
                counts.read_blocks(tb, nrow, row_limit, axes, field_id=field_id)
                return
            except RuntimeError:
                # A row of another field may be unreadable. Count again from
                # the selected rows alone, whose own failure still raises.
                counts.clear()

    if field_id is not None:
        _read_mixed_field(tb, nrow, row_limit, field_id, counts)
        return

    for dd in sorted(ddids):
        dd_sel = f"DATA_DESC_ID == {dd}"
        sub = tb.query(dd_sel)
        try:
            size = sub.nrows()
            if size:
                axes = (_uniform_flag_shape(sub, size, row_limit, tb, dd_sel)
                        if "FLAG" in columns else None)
                if axes is None:
                    axes = _flag_shape(sub, dd, size, row_limit)
                counts.read_blocks(sub, size, row_limit, axes, dd)
        finally:
            sub.close()


def get_antenna_flag_counts(vis: str, field: Optional[str] = None) -> List[Tuple[int, int]]:
    """Total and fully flagged visibility rows for each ANTENNA row.

    Read bounded blocks after verifying one FLAG shape across the selection
    or, when shapes vary, within each DATA_DESC_ID.
    Only the integer counts survive a block. A row is fully flagged when
    FLAG is true across all correlations and channels, independent of FLAG_ROW.

    ``field`` is a FIELD_ID or field name (None: all fields).
    """
    _require_casa()
    tb = casatools.table()
    counts = _FlagRowCounts()
    # Bound both int64 endpoint arrays even for very narrow windows.
    row_limit = max(1, _CHUNK_SAMPLES // (2 * np.dtype(np.int64).itemsize))
    tb.open(vis)
    try:
        field_id = None
        if field is not None:
            try:
                field_id = int(field)
            except ValueError:
                ftb = casatools.table()
                ftb.open(vis + "/FIELD")
                try:
                    names = list(ftb.getcol("NAME"))
                finally:
                    ftb.close()
                matches = [i for i, n in enumerate(names) if n == field]
                if not matches:
                    raise ValueError(f"Field name {field!r} not found in {vis}/FIELD")
                field_id = matches[0]
        _read_flag_counts(tb, field_id, counts, row_limit)
    finally:
        tb.close()
    atb = casatools.table()
    atb.open(vis + "/ANTENNA")
    try:
        n_ant = len(atb.getcol("NAME"))
    finally:
        atb.close()
    return counts.finish(n_ant)


def flag_counts_by_id(n_ant, ant1, ant2, fully_flagged):
    """Count each visibility once per endpoint, including autocorrelations only once."""
    ant1, ant2 = np.asarray(ant1, int), np.asarray(ant2, int)
    flagged = np.asarray(fully_flagged, bool)
    cross = ant1 != ant2
    total = np.bincount(ant1, minlength=n_ant) + np.bincount(ant2[cross], minlength=n_ant)
    bad = np.bincount(ant1[flagged], minlength=n_ant) + np.bincount(ant2[cross & flagged], minlength=n_ant)
    if len(total) != n_ant:
        raise ValueError("MAIN antenna id outside ANTENNA")
    return list(zip(total.tolist(), bad.tolist()))


def flag_fractions_by_id(counts):
    """Fully flagged fractions in ANTENNA order. No rows gives 1.0."""
    return [bad / total if total else 1.0 for total, bad in counts]


def _display_fractions(names, counts):
    pooled: Dict[str, List[int]] = {}
    for name, (total, bad) in zip(names, counts):
        pair = pooled.setdefault(str(name), [0, 0])
        pair[0] += total
        pair[1] += bad
    return dict(zip(pooled, flag_fractions_by_id(pooled.values())))


def flag_fractions_by_name(ant_names, ant1, ant2, fully_flagged) -> Dict[str, float]:
    """Fully flagged fractions per antenna name from row arrays, pooled over rows with the same name.

    ``ant_names`` are the ANTENNA names in row order, ``ant1``/``ant2`` the
    antenna ids of each visibility row and ``fully_flagged`` a bool per row
    (:func:`flag_counts_by_id`, :func:`flag_fractions_by_id`).
    """
    return _display_fractions(ant_names, flag_counts_by_id(len(ant_names), ant1, ant2, fully_flagged))


def get_antenna_flag_stats(vis: str, field: Optional[str] = None) -> Dict[str, float]:
    """Fraction of fully flagged visibility rows per antenna name.

    Parameters
    ----------
    vis : str
        Path to the MeasurementSet (read-only).
    field : str or int, optional
        FIELD_ID or field name (a name selects the first FIELD row with that
        name). None counts all fields.

    Returns
    -------
    dict
        ``{antenna name: fraction}`` (str to float) in [0, 1]: the number of MAIN rows of
        that antenna (either end; an autocorrelation counts once) whose FLAG
        is true in every correlation and channel (FLAG_ROW is not used),
        divided by the number of its rows. ANTENNA rows with the same name
        are pooled. An antenna with no rows gets 1.0.

    Raises
    ------
    ValueError
        If a field name is not in the FIELD table.
    RuntimeError
        If casatools is not available.

    Notes
    -----
    The pipeline uses these fractions for display (the reference-antenna
    figure) and for the baseline-length distribution; the per-row counts
    are :func:`get_antenna_flag_counts`.
    """
    counts = get_antenna_flag_counts(vis, field)
    names, _, _ = get_antenna_rows(vis)
    return _display_fractions(names, counts)


def get_baseline_lengths(
    vis: str,
    unflagged: bool = False,
    flag_cutoff: float = 0.99,
) -> np.ndarray:
    """Return a 1D ndarray of physical (unprojected) baseline lengths in meters.

    Computed from the ANTENNA POSITION column. Each pair of antenna names
    appears once, whether or not it was observed. With ``unflagged=True``, antennas whose fully
    flagged row fraction (:func:`get_antenna_flag_stats`) is at least
    ``flag_cutoff`` (0-1) are excluded.
    """
    _require_casa()
    positions = get_antenna_positions(vis)
    names = list(positions.keys())
    n_ant = len(names)
    pos = np.column_stack([positions[n] for n in names])  # shape (3, n_ant)

    if unflagged:
        flag_frac = get_antenna_flag_stats(vis)
        keep = np.array([flag_frac.get(n, 1.0) < flag_cutoff for n in names], dtype=bool)
    else:
        keep = np.ones(n_ant, dtype=bool)

    lengths: List[float] = []
    for i in range(n_ant):
        if not keep[i]:
            continue
        for j in range(i + 1, n_ant):
            if not keep[j]:
                continue
            dx = pos[0, i] - pos[0, j]
            dy = pos[1, i] - pos[1, j]
            dz = pos[2, i] - pos[2, j]
            lengths.append(math.sqrt(dx * dx + dy * dy + dz * dz))
    return np.array(lengths)


def get_baseline_at_percentile(
    vis: str,
    percentile: float = 90.0,
    unflagged: bool = False,
) -> float:
    """Return the baseline length at a given percentile, in meters.

    Replaces a focused subset of analysisUtils.getBaselineStats.

    Parameters
    ----------
    vis : str
        Path to the MeasurementSet (read-only).
    percentile : float
        0 to 100; for example 5 = 5th percentile (shortest), 90 = 90th
        percentile (close to longest), 50 = median.
    unflagged : bool
        Exclude almost fully flagged antennas (see
        :func:`get_baseline_lengths`).

    Returns
    -------
    float
        The baseline length (m) at ``percentile``.

    Raises
    ------
    RuntimeError
        If the MS has no baseline, or if casatools is not available.
    """
    lengths = get_baseline_lengths(vis, unflagged=unflagged)
    if lengths.size == 0:
        raise RuntimeError(f"No baselines found in {vis}")
    return float(np.percentile(lengths, percentile))


def pick_cell_imsize(
    vis: str,
    npix_per_beam: int = 10,
    max_baseline_percentile: float = 90.0,
    pb_level: float = 0.2,
    intent: str = "OBSERVE_TARGET#ON_SOURCE",
    diameter_m: Optional[float] = None,
    obscuration_m: float = ALMA_DISH_OBSCURATION_M,
    taper_db: float = ALMA_DEFAULT_TAPER_DB,
    uvtaper=(),
    rule: str = "umax",
    field: Optional[str] = None,
    samples_per_umax: float = CELL_SAMPLES_PER_UMAX,
) -> Dict[str, Any]:
    """Pick cell size and image size from the MS.

    Two cell rules are available (``rule``):

    ``"umax"`` (default)
        ``cell = 1 / (samples_per_umax * u_max)`` with ``u_max`` (wavelengths)
        from the longest unflagged baseline at the highest frequency
        (:func:`get_uv_max`), truncated to 4 significant figures so that it
        never exceeds the rule. The image covers the primary beam down to
        ``pb_level`` at the lowest unflagged frequency.
    ``"percentile"`` (legacy)
        Replaces ``analysisUtils.pickCellSize``: the synthesized beam is
        ``wavelength / B`` with ``B`` the ``max_baseline_percentile``-th
        percentile baseline at the median frequency; with ``uvtaper`` the
        effective beam is ``sqrt(beam**2 + taper_fwhm**2)`` (an approximation
        accurate to roughly 10-20 percent for moderate tapers);
        ``cell = effective_beam / npix_per_beam`` rounded to 2 significant
        figures. The image covers the primary beam down to ``pb_level`` at
        the median frequency. Validated against ``analysisUtils`` (no
        uvtaper): at 232.994 GHz with 90-percentile baseline = 3293.48 m,
        cellsize = 0.0081 arcsec and imsize = [4800, 4800].

    In both rules the primary beam uses ``diameter_m``; when it is ``None``
    the smallest dish in ``ANTENNA/DISH_DIAMETER`` is used (largest primary
    beam), with 12 m only as a fallback. The image size is rounded up to the
    smallest even 5-smooth integer (FFT-friendly; even for the mosaic
    gridder). The predicted (tapered) beam from the percentile baseline is
    returned by both rules for the actual-vs-predicted beam check of the
    dirty image.

    Parameters
    ----------
    vis : str
        Measurement set (read-only).
    npix_per_beam : int
        Pixels per beam FWHM (percentile rule only).
    max_baseline_percentile : float
        Percentile (0-100) of the baseline lengths for the predicted beam.
    pb_level : float
        Primary-beam response (0-1] at the image edge.
    intent : str
        Scan intent whose spws give the median frequency.
    diameter_m : float or None
        Dish diameter in metres for the primary beam (None: the smallest
        dish in ANTENNA/DISH_DIAMETER).
    obscuration_m : float
        Central-obscuration diameter in metres.
    taper_db : float
        Illumination edge taper in dB.
    uvtaper : str or sequence of str
        tclean ``uvtaper`` (see ``_parse_uvtaper_to_image_fwhm``).
    rule : str
        ``"umax"`` or ``"percentile"`` (``CELL_RULES``).
    field : str, optional
        FIELD_ID or name whose rows give u_max (umax rule; None: all).
    samples_per_umax : float
        Pixels per fringe of the longest baseline (umax rule).

    Returns
    -------
    dict
        Keys include ``cell_arcsec``, ``cell`` (tclean-ready string),
        ``imsize_xy``, ``rule``, ``beam_fwhm_arcsec`` (untapered),
        ``taper_image_fwhm_arcsec`` (0.0 if no uvtaper),
        ``predicted_effective_beam_arcsec``, ``primary_beam_arcsec``,
        ``pb_freq_hz``, ``dish_diameter_m``, ``dish``, ``fov_arcsec``,
        ``baseline_m``, ``freq_hz``, ``uv_max`` (None for the percentile
        rule), and ``justification``.

    Raises
    ------
    ValueError
        If ``rule`` is not in ``CELL_RULES``, or (umax rule) if no unflagged
        baseline remains (:func:`get_uv_max`).
    RuntimeError
        If casatools is not available or the MS has no baseline.
    """
    _require_casa()
    if rule not in CELL_RULES:
        raise ValueError(f"rule must be one of {CELL_RULES}; got {rule!r}")

    freq_hz = get_median_frequency(vis, intent=intent)
    wavelength_m = SPEED_OF_LIGHT_M_S / freq_hz
    baseline_m = get_baseline_at_percentile(vis, percentile=max_baseline_percentile)

    # Predicted (untapered and tapered) synthesized beam from the percentile
    # baseline. It sets the legacy cell and is kept for the beam check.
    beam_fwhm_arcsec = wavelength_m / baseline_m * ARCSEC_PER_RAD
    taper_image_fwhm = _parse_uvtaper_to_image_fwhm(uvtaper, wavelength_m)
    effective_beam_arcsec = math.sqrt(beam_fwhm_arcsec ** 2 + taper_image_fwhm ** 2)

    # Dish diameter: smallest dish in ANTENNA (largest primary beam).
    if diameter_m is None:
        dish = get_dish_diameter_m(vis)
    else:
        dish = {"diameter_m": float(diameter_m), "source": "argument",
                "n_antennas": None, "unique_diameters_m": [float(diameter_m)],
                "reason": f"diameter_m={diameter_m:g} given by the caller"}
    dish_m = dish["diameter_m"]

    uvmax: Optional[Dict[str, Any]] = None
    if rule == "umax":
        uvmax = get_uv_max(vis, field=field)
        cell_arcsec_raw = cell_from_umax(uvmax["u_max_lambda"], samples=samples_per_umax)
        cell_arcsec = _floor_to_sig_figs(cell_arcsec_raw, n_sig_figs=4)
        pb_freq_hz = uvmax["fmin_hz"]
        cell_reason = (
            f"cell = 1/({samples_per_umax:g} u_max) = {cell_arcsec_raw:.6g} arcsec "
            f"(truncated to {cell_arcsec:.4g}); u_max = {uvmax['u_max_lambda']:.6g} lambda "
            f"from the longest unflagged baseline ({uvmax['baseline_m']:.1f} m) at the "
            f"highest unflagged frequency ({uvmax['freq_hz'] / 1e9:.4f} GHz, spw "
            f"{uvmax['spw']})"
        )
        if taper_image_fwhm > 0.0:
            cell_reason += ("; uvtaper widens the beam but the cell still samples the "
                            "untapered u_max (use rule='percentile' or an explicit cell "
                            "for heavily tapered images)")
    else:
        cell_arcsec_raw = effective_beam_arcsec / npix_per_beam
        cell_arcsec = _round_to_sig_figs(cell_arcsec_raw, n_sig_figs=2)
        pb_freq_hz = freq_hz
        if taper_image_fwhm > 0.0:
            cell_reason = (
                f"legacy percentile rule: effective_beam = sqrt(beam^2 + taper^2) = "
                f"sqrt({beam_fwhm_arcsec:.4f}^2 + {taper_image_fwhm:.4f}^2) "
                f"= {effective_beam_arcsec:.4f} arcsec; "
                f"cellsize = effective_beam / {npix_per_beam}; "
                f"verify against actual dirty-image beam (approximation accurate "
                f"to ~10-20% for moderate tapers)"
            )
        else:
            cell_reason = (
                f"legacy percentile rule: cellsize = beam/{npix_per_beam} from the "
                f"{max_baseline_percentile:.0f}-percentile baseline "
                f"({baseline_m:.1f} m); no uvtaper applied"
            )

    # imsize from the primary beam at pb_level.
    # Note: analysisUtils.pickCellSize has two code paths -- the 'asdm path'
    # which does int(ceil(2*offset)/cell) and the 'vis path' which goes via
    # plotmosaic and effectively does ceil(2*offset/cell). For single-field
    # vis input, the vis path is invoked, and the validated test value
    # [0.0081, [4800,4800]] was produced by it. So we replicate the vis-path
    # behaviour (no inner ceil) here.
    pb_fwhm_arcsec = _primary_beam_fwhm_arcsec(
        pb_freq_hz, diameter_m=dish_m, obscuration_m=obscuration_m, taper_db=taper_db,
    )
    offset_arcsec = _gaussian_offset_for_pb_level(pb_fwhm_arcsec, pb_level)
    raw_size = int(math.ceil(2 * offset_arcsec / cell_arcsec))
    optimum_size = _smallest_even_5_smooth_at_least(raw_size)
    imsize_xy = [optimum_size, optimum_size]

    return {
        "cell_arcsec": cell_arcsec,
        "cell": f"{cell_arcsec}arcsec",
        "imsize_xy": imsize_xy,
        "rule": rule,
        "beam_fwhm_arcsec": beam_fwhm_arcsec,
        "taper_image_fwhm_arcsec": taper_image_fwhm,
        "predicted_effective_beam_arcsec": effective_beam_arcsec,
        "primary_beam_arcsec": pb_fwhm_arcsec,
        "pb_freq_hz": pb_freq_hz,
        "dish_diameter_m": dish_m,
        "dish": dish,
        "fov_arcsec": optimum_size * cell_arcsec,
        "baseline_m": baseline_m,
        "freq_hz": freq_hz,
        "uv_max": uvmax,
        "justification": {
            "method": "ajisai.ms_utils.pick_cell_imsize",
            "rule": rule,
            "samples_per_umax": samples_per_umax if rule == "umax" else None,
            "uv_max": uvmax,
            "max_baseline_percentile": max_baseline_percentile,
            "npix_per_beam": npix_per_beam if rule == "percentile" else None,
            "pb_level": pb_level,
            "pb_freq_hz": pb_freq_hz,
            "dish": dish,
            "untapered_beam_fwhm_arcsec": beam_fwhm_arcsec,
            "uvtaper_input": _uvtaper_input_record(uvtaper),
            "taper_image_fwhm_arcsec": taper_image_fwhm,
            "predicted_effective_beam_arcsec": effective_beam_arcsec,
            "primary_beam_fwhm_arcsec": pb_fwhm_arcsec,
            "gaussian_offset_at_pblevel_arcsec": offset_arcsec,
            "raw_image_size_pix": raw_size,
            "optimum_size_5smooth_pix": optimum_size,
            "description": cell_reason,
        },
    }


# ============================================================================
# Sky directions: parsing, formatting, frame conversion, FIELD/SOURCE writes
# ============================================================================
# CASA reads a ':'-separated declination as a time: '-24:12:23.0' becomes
# -363.1 deg, i.e. Dec -3.1 deg, without any message. AJISAI therefore parses
# every user coordinate itself (RA in hours, Dec in degrees, whatever the
# separators) and passes CASA only radian strings ('ICRS 4.25rad -0.42rad').
# Frames are converted with casatools.measures, never with astropy: astropy's
# FK5 uses other frame-tie constants (USNO Circular 179) and differs from
# CASA's J2000 (the IAU 2000 frame bias) by 20-25 mas.

#: Frames in which AJISAI converts and writes directions. ICRS <-> J2000 is a
#: fixed rotation (the frame bias, at most about 23 mas); frames that need an
#: epoch or an observatory position are refused rather than guessed.
SKY_FRAMES = ("ICRS", "J2000")

_TWO_PI = 2.0 * math.pi
_MAS_PER_RAD = ARCSEC_PER_RAD * 1e3

_RA_PATTERNS = (
    re.compile(r"^(\d{1,2}):(\d{1,2}):(\d{1,2}(?:\.\d*)?)$"),
    re.compile(r"^(\d{1,2})h\s*(\d{1,2})m\s*(\d{1,2}(?:\.\d*)?)s?$", re.IGNORECASE),
    re.compile(r"^(\d{1,2})\s+(\d{1,2})\s+(\d{1,2}(?:\.\d*)?)$"),
)
_DEC_PATTERNS = (
    re.compile(r"^(\d{1,3}):(\d{1,2}):(\d{1,2}(?:\.\d*)?)$"),
    re.compile(r"^(\d{1,3})\.(\d{1,2})\.(\d{1,2}(?:\.\d*)?)$"),
    re.compile(r"^(\d{1,3})d\s*(\d{1,2})m\s*(\d{1,2}(?:\.\d*)?)s?$", re.IGNORECASE),
    re.compile(r"^(\d{1,3})\s+(\d{1,2})\s+(\d{1,2}(?:\.\d*)?)$"),
)
_UNIT_ANGLE = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(rad|deg)$",
                         re.IGNORECASE)


def _angle_with_unit(text: str) -> Optional[float]:
    """Radians of an angle written with an explicit unit ('4.21rad', '241.4deg'); else None."""
    m = _UNIT_ANGLE.match(text)
    if m is None:
        return None
    value = float(m.group(1))
    return math.radians(value) if m.group(2).lower() == "deg" else value


def parse_ra(text: str) -> float:
    """Right ascension string -> radians in [0, 2 pi).

    Sexagesimal RA is in hours: ``'HH:MM:SS.s'``, ``'HHhMMmSS.ss'`` or
    ``'HH MM SS.s'``. An angle with a unit (``'241.4deg'``, ``'4.21rad'``) is
    also accepted. ``'.'``-separated RA is refused (CASA would read it as
    degrees).
    """
    s = str(text).strip()
    value = _angle_with_unit(s)
    if value is not None:
        return value % _TWO_PI
    body = s[1:].strip() if s.startswith("+") else s
    for pattern in _RA_PATTERNS:
        m = pattern.match(body)
        if m is None:
            continue
        h, mi, sec = int(m.group(1)), int(m.group(2)), float(m.group(3))
        if h >= 24 or mi >= 60 or sec >= 60.0:
            raise ValueError(f"right ascension {text!r} out of range (HH < 24, MM < 60, SS < 60)")
        return math.radians(15.0 * (h + mi / 60.0 + sec / 3600.0))
    raise ValueError(
        f"cannot parse right ascension {text!r}; give hours as 'HH:MM:SS.s', "
        f"'HHhMMmSS.ss' or 'HH MM SS.s', or an angle with a unit ('241.4deg', '4.21rad')"
    )


def parse_dec(text: str) -> float:
    """Declination string -> radians in [-pi/2, pi/2].

    Sexagesimal Dec is always in degrees, whichever separators are used:
    ``'-24:12:23.0'``, ``'-24.12.23.0'`` (CASA's form), ``'-24d12m23.0s'`` or
    ``'-24 12 23.0'``. An angle with a unit (``'-24.2064deg'``,
    ``'-0.4225rad'``) is also accepted; a bare decimal number is refused
    (its unit would be a guess).
    """
    s = str(text).strip()
    value = _angle_with_unit(s)
    if value is not None:
        if abs(value) > math.pi / 2.0:
            raise ValueError(f"declination {text!r} out of range (|Dec| <= 90 deg)")
        return value
    sign = 1.0
    body = s
    if body[:1] in ("+", "-"):
        sign = -1.0 if body[0] == "-" else 1.0
        body = body[1:].strip()
    for pattern in _DEC_PATTERNS:
        m = pattern.match(body)
        if m is None:
            continue
        d, mi, sec = int(m.group(1)), int(m.group(2)), float(m.group(3))
        deg = d + mi / 60.0 + sec / 3600.0
        if mi >= 60 or sec >= 60.0 or deg > 90.0:
            raise ValueError(f"declination {text!r} out of range (|Dec| <= 90, MM < 60, SS < 60)")
        return sign * math.radians(deg)
    raise ValueError(
        f"cannot parse declination {text!r}; give degrees as 'DD:MM:SS.s', 'DD.MM.SS.s', "
        f"'DDdMMmSS.ss' or 'DD MM SS.s', or an angle with a unit ('-24.2deg', '-0.42rad')"
    )


def parse_ra_dec(ra: str, dec: str) -> Tuple[float, float]:
    """(RA, Dec) strings -> radians: RA in hours, Dec in degrees.

    See :func:`parse_ra` and :func:`parse_dec` for the accepted forms.
    """
    return parse_ra(ra), parse_dec(dec)


def _sexagesimal_fields(value: float, precision: int) -> Tuple[int, int, int, int]:
    """Whole units, minutes, seconds and the ``precision``-digit fraction of a value >= 0.

    The value is rounded once, at the last printed digit, so that a carry
    (59.9999996 s) propagates into the minutes and units.
    """
    scale = 10 ** int(precision)
    total = int(round(value * 3600.0 * scale))
    units, rem = divmod(total, 3600 * scale)
    minutes, rem = divmod(rem, 60 * scale)
    seconds, frac = divmod(rem, scale)
    return units, minutes, seconds, frac


def _seconds_text(seconds: int, frac: int, precision: int) -> str:
    """The seconds field ``'SS'`` or ``'SS.fff'`` with ``precision`` fraction digits."""
    return f"{seconds:02d}" + (f".{frac:0{precision}d}" if precision > 0 else "")


def format_ra(ra_rad: float, precision: int = 5, sep: str = ":") -> str:
    """RA in radians -> ``'HH:MM:SS.sssss'`` (hours; ``precision`` decimals of seconds)."""
    hours = (math.degrees(float(ra_rad)) % 360.0) / 15.0
    h, m, s, f = _sexagesimal_fields(hours, precision)
    return f"{h % 24:02d}{sep}{m:02d}{sep}{_seconds_text(s, f, precision)}"


def format_dec(dec_rad: float, precision: int = 5, sep: str = ".") -> str:
    """Dec in radians -> ``'+DD.MM.SS.sssss'`` (degrees; ``precision`` decimals of seconds).

    The default ``'.'`` separators are the form CASA reads as an angle; with
    ``':'`` CASA would read the declination as a time (hours).
    """
    deg = math.degrees(float(dec_rad))
    sign = "-" if deg < 0 else "+"
    d, m, s, f = _sexagesimal_fields(abs(deg), precision)
    return f"{sign}{d:02d}{sep}{m:02d}{sep}{_seconds_text(s, f, precision)}"


def casa_direction_string(frame: str, ra_rad: float, dec_rad: float) -> str:
    """``'<frame> <ra>rad <dec>rad'`` with single spaces: the form AJISAI passes to CASA.

    Radians with 15 decimals (1e-15 rad, far below a micro-arcsecond) leave
    nothing to CASA's sexagesimal parser.
    """
    return f"{frame} {float(ra_rad):.15f}rad {float(dec_rad):.15f}rad"


def _check_frame(frame: str) -> str:
    """Upper-case frame name if it is in :data:`SKY_FRAMES`; otherwise ``ValueError``."""
    f = str(frame).strip().upper()
    if f not in SKY_FRAMES:
        raise ValueError(f"direction frame {frame!r} is not supported; AJISAI converts and "
                         f"writes directions only in {SKY_FRAMES}")
    return f


def convert_direction(ra_rad: float, dec_rad: float, frame_from: str,
                      frame_to: str) -> Tuple[float, float]:
    """The same physical direction in another frame (casatools.measures).

    Frames are those of ``SKY_FRAMES``. Returns ``(ra, dec)`` in radians
    with RA in [0, 2 pi). With equal frames the input is returned (RA
    wrapped) without calling CASA.
    """
    f_in, f_out = _check_frame(frame_from), _check_frame(frame_to)
    if f_in == f_out:
        return float(ra_rad) % _TWO_PI, float(dec_rad)
    _require_casa()
    me = casatools.measures()
    qa = casatools.quanta()
    try:
        m = me.measure(me.direction(f_in, qa.quantity(float(ra_rad), "rad"),
                                    qa.quantity(float(dec_rad), "rad")), f_out)
    finally:
        me.done()
    return float(m["m0"]["value"]) % _TWO_PI, float(m["m1"]["value"])


def angular_offset_mas(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Great-circle distance between two directions in the same frame, in mas (haversine).

    All four angles are in radians.
    """
    s = (math.sin((dec2 - dec1) / 2.0) ** 2
         + math.cos(dec1) * math.cos(dec2) * math.sin((ra2 - ra1) / 2.0) ** 2)
    return 2.0 * math.asin(min(1.0, math.sqrt(s))) * _MAS_PER_RAD


# --- Reference frames of MS direction columns ---------------------------------
# A direction column carries a MEASINFO keyword. A fixed reference has
# MEASINFO['Ref'] for the whole column; a variable reference (ALMA's FIELD
# table) names an integer column in MEASINFO['VarRefCol'] whose codes map to
# frame names through MEASINFO['TabRefTypes'] / ['TabRefCodes']. The codes are
# read from that table, never assumed (0 = J2000 and 21 = ICRS in current
# casacore, but the mapping belongs to the table).

def frame_of_code(measinfo: Dict[str, Any], code: int) -> str:
    """Frame name of a reference code through MEASINFO TabRefTypes/TabRefCodes.

    A code listed twice (AZEL and AZELNE share one) maps to its first name.
    """
    types = [str(t) for t in measinfo.get("TabRefTypes", [])]
    codes = [int(c) for c in measinfo.get("TabRefCodes", [])]
    for t, c in zip(types, codes):
        if c == int(code):
            return t
    raise ValueError(f"reference code {int(code)} is not in MEASINFO TabRefCodes")


def code_of_frame(measinfo: Dict[str, Any], frame: str) -> int:
    """Reference code of a frame name through MEASINFO TabRefTypes/TabRefCodes."""
    types = [str(t) for t in measinfo.get("TabRefTypes", [])]
    codes = [int(c) for c in measinfo.get("TabRefCodes", [])]
    if frame not in types or len(codes) != len(types):
        raise ValueError(f"frame {frame!r} is not in MEASINFO TabRefTypes")
    return codes[types.index(frame)]


def direction_frames(measinfo: Dict[str, Any], ref_codes=None,
                     nrow: Optional[int] = None) -> List[str]:
    """Per-row frame names of a direction column.

    ``measinfo`` is the column's MEASINFO keyword. For a variable reference
    (``'VarRefCol'`` present) ``ref_codes`` are the values of that column;
    for a fixed reference every one of ``nrow`` rows has ``MEASINFO['Ref']``
    (J2000 when absent, casacore's default).
    """
    if "VarRefCol" in measinfo:
        if ref_codes is None:
            raise ValueError(f"variable-reference column {measinfo['VarRefCol']!r}: "
                             f"its codes are needed")
        return [frame_of_code(measinfo, c) for c in np.asarray(ref_codes).ravel()]
    if nrow is None:
        raise ValueError("nrow is needed for a fixed-reference column")
    return [str(measinfo.get("Ref", "J2000"))] * int(nrow)


def _column_measinfo(tb, column: str) -> Dict[str, Any]:
    """MEASINFO keyword of ``column`` of an open casatools table (empty dict if absent)."""
    keywords = tb.getcolkeywords(column) or {}
    return dict(keywords.get("MEASINFO", {}))


def _column_frames(tb, column: str) -> List[str]:
    """Per-row frames of a direction column of an open casatools table."""
    mi = _column_measinfo(tb, column)
    if "VarRefCol" in mi:
        return direction_frames(mi, ref_codes=tb.getcol(str(mi["VarRefCol"])))
    return direction_frames(mi, nrow=tb.nrows())


def field_direction_frame(vis: str, field_id: int, column: str = "PHASE_DIR") -> str:
    """Frame of one FIELD row's direction column (per row for a variable reference).

    ``field_id`` is the FIELD row and ``column`` one of PHASE_DIR, DELAY_DIR,
    REFERENCE_DIR. Returns the frame name, e.g. ``'ICRS'``. Read-only.
    """
    _require_casa()
    tb = casatools.table()
    tb.open(vis + "/FIELD")
    try:
        return _column_frames(tb, column)[int(field_id)]
    finally:
        tb.close()


def field_id_by_name(vis: str, name: str) -> int:
    """FIELD_ID of the field called ``name``.

    When several FIELD rows carry the name, the one with rows in MAIN is
    returned; anything still ambiguous (or no match) raises ``ValueError``.
    Used after tasks that may reindex FIELD (CASA 6.5 ``phaseshift`` with a
    field selection renumbers the selected field from 0).
    """
    names = [str(n) for n in _casa_column_reader(vis + "/FIELD", "NAME")]
    matches = [i for i, n in enumerate(names) if n == str(name)]
    if len(matches) > 1:
        present = set(int(x) for x in np.unique(_casa_column_reader(vis, "FIELD_ID")))
        matches = [i for i in matches if i in present]
    if len(matches) != 1:
        raise ValueError(f"field {name!r} matches FIELD rows {matches} of {vis}; "
                         f"expected exactly one")
    return matches[0]


_FIELD_DIRECTION_COLUMNS = ("PHASE_DIR", "DELAY_DIR", "REFERENCE_DIR")


def write_field_direction(ms: str, field_ids, ra_rad: float, dec_rad: float,
                          frame: str) -> Dict[str, Any]:
    """Write one direction into FIELD PHASE_DIR, DELAY_DIR, REFERENCE_DIR and SOURCE.DIRECTION.

    The direction ``(ra_rad, dec_rad)`` in ``frame`` is converted with
    casatools.measures into the frame of every cell it is written to: per row
    for a variable-reference column (ALMA's ``PhaseDir_Ref`` etc., codes
    mapped through MEASINFO TabRefTypes/TabRefCodes), the column's
    ``MEASINFO['Ref']`` for a fixed one. No reference code or label is
    changed, so the physical direction is exact in whatever frames the MS
    uses. Higher-order polynomial terms (``NUM_POLY > 0``) are set to zero.

    SOURCE rows are those of the SOURCE_IDs of ``field_ids``; a SOURCE_ID
    that other FIELD rows (not rewritten) also use is left unchanged and
    reported. Fields with an ephemeris (``EPHEMERIS_ID >= 0``) are refused.
    UVW and the visibilities are not touched (this is the step after
    ``phaseshift``, which shifts the data and computes UVW itself).

    ``ms`` is modified in place (FIELD and SOURCE, written directly with
    casatools.table); ``field_ids`` are FIELD rows; ``ra_rad`` and
    ``dec_rad`` are in radians in ``frame`` (one of ``SKY_FRAMES``).

    Returns a record of what was written (for the run's justification).
    """
    _require_casa()
    target_frame = _check_frame(frame)
    fids = [int(f) for f in field_ids]
    record: Dict[str, Any] = {
        "method": "ajisai.ms_utils.write_field_direction",
        "field_ids": fids,
        "target": {"frame": target_frame, "ra_rad": float(ra_rad), "dec_rad": float(dec_rad)},
        "field": {},
        "source": {"source_ids": [], "rows": [], "left_unchanged": {}},
    }
    cache: Dict[str, Tuple[float, float]] = {}

    def in_frame(f: str) -> Tuple[float, float]:
        if f not in cache:
            cache[f] = convert_direction(ra_rad, dec_rad, target_frame, f)
        return cache[f]

    tb = casatools.table()
    tb.open(ms + "/FIELD", nomodify=False)
    try:
        nrow = tb.nrows()
        bad = [f for f in fids if not 0 <= f < nrow]
        if bad:
            raise ValueError(f"FIELD rows {bad} not in {ms}/FIELD ({nrow} rows)")
        cols = tb.colnames()
        if "EPHEMERIS_ID" in cols:
            eph = tb.getcol("EPHEMERIS_ID")
            moving = [f for f in fids if int(eph[f]) >= 0]
            if moving:
                raise ValueError(f"FIELD rows {moving} of {ms} use an ephemeris; a fixed "
                                 f"direction cannot be written for them")
        src_ids = [int(x) for x in tb.getcol("SOURCE_ID")]
        num_poly = [int(x) for x in tb.getcol("NUM_POLY")] if "NUM_POLY" in cols else [0] * nrow
        for col in _FIELD_DIRECTION_COLUMNS:
            if col not in cols:
                continue
            frames = _column_frames(tb, col)
            written: Dict[str, Any] = {}
            for f in fids:
                ra_f, dec_f = in_frame(frames[f])
                cell = np.array(tb.getcell(col, f), dtype=float)
                cell[:, :] = 0.0
                cell[0, 0] = ra_f
                cell[1, 0] = dec_f
                tb.putcell(col, f, cell)
                written[str(f)] = {"frame": frames[f], "ra_rad": ra_f, "dec_rad": dec_f}
            record["field"][col] = written
        record["num_poly_zeroed"] = [f for f in fids if num_poly[f] > 0]
    finally:
        tb.close()

    wanted = sorted({src_ids[f] for f in fids if src_ids[f] >= 0})
    others = {src_ids[g] for g in range(len(src_ids)) if g not in fids}
    for sid in wanted:
        if sid in others:
            record["source"]["left_unchanged"][str(sid)] = (
                "SOURCE_ID also used by FIELD rows that were not rewritten")
    sids = [s for s in wanted if s not in others]
    if not sids:
        return record
    if not os.path.isdir(ms + "/SOURCE"):
        record["source"]["left_unchanged"]["all"] = "no SOURCE table"
        return record
    tb.open(ms + "/SOURCE", nomodify=False)
    try:
        if tb.nrows() == 0 or "DIRECTION" not in tb.colnames():
            record["source"]["left_unchanged"]["all"] = "SOURCE has no rows or no DIRECTION"
            return record
        frames = _column_frames(tb, "DIRECTION")
        sid_col = [int(x) for x in tb.getcol("SOURCE_ID")]
        rows = [r for r, s in enumerate(sid_col) if s in sids]
        for r in rows:
            ra_s, dec_s = in_frame(frames[r])
            cell = np.array(tb.getcell("DIRECTION", r), dtype=float)
            cell[0] = ra_s
            cell[1] = dec_s
            tb.putcell("DIRECTION", r, cell)
        record["source"]["source_ids"] = sids
        record["source"]["rows"] = rows
        record["source"]["frames"] = sorted({frames[r] for r in rows})
    finally:
        tb.close()
    return record


def field_direction_offsets(ms: str, field_id: int, ra_rad: float, dec_rad: float,
                            frame: str) -> Dict[str, Any]:
    """Offsets (mas) of a FIELD row's three directions and its SOURCE rows from a direction.

    Every stored direction is converted from its own frame into ``frame``
    with casatools.measures before the offset is taken. Read-only.

    ``ra_rad`` and ``dec_rad`` are radians in ``frame``. Returns
    ``{'field': {column: mas}, 'source': {row: mas}, 'max_mas': float or None}``.
    """
    _require_casa()
    target_frame = _check_frame(frame)
    out: Dict[str, Any] = {"field": {}, "source": {}}
    tb = casatools.table()
    tb.open(ms + "/FIELD")
    try:
        sid = int(tb.getcell("SOURCE_ID", int(field_id)))
        for col in _FIELD_DIRECTION_COLUMNS:
            if col not in tb.colnames():
                continue
            fr = _column_frames(tb, col)[int(field_id)]
            cell = np.asarray(tb.getcell(col, int(field_id)), dtype=float)
            a, d = convert_direction(cell[0, 0], cell[1, 0], fr, target_frame)
            out["field"][col] = angular_offset_mas(a, d, ra_rad, dec_rad)
    finally:
        tb.close()
    if sid >= 0 and os.path.isdir(ms + "/SOURCE"):
        tb.open(ms + "/SOURCE")
        try:
            if tb.nrows() and "DIRECTION" in tb.colnames():
                frames = _column_frames(tb, "DIRECTION")
                for r, s in enumerate(int(x) for x in tb.getcol("SOURCE_ID")):
                    if s != sid:
                        continue
                    cell = np.asarray(tb.getcell("DIRECTION", r), dtype=float)
                    a, d = convert_direction(cell[0], cell[1], frames[r], target_frame)
                    out["source"][str(r)] = angular_offset_mas(a, d, ra_rad, dec_rad)
        finally:
            tb.close()
    values = list(out["field"].values()) + list(out["source"].values())
    out["max_mas"] = max(values) if values else None
    return out


# ============================================================================
# Coordinate strings (replace rad2radec and ICRSToJ2000)
# ============================================================================
def rad_to_radec(
    ra_rad: float,
    dec_rad: float,
    hms_dms: bool = True,
    delimiter: str = " ",
    precision: int = 5,
) -> str:
    """Convert RA/Dec from radians to a sexagesimal string.

    Replaces analysisUtils.rad2radec when called with explicit ra/dec values.

    Parameters
    ----------
    ra_rad, dec_rad
        radians
    hms_dms
        if True, output like ``'HH:MM:SS.sssss +DD.MM.SS.sssss'``
        (RA in hours with ':' separators, Dec in degrees with
        '.' separators: CASA reads a ':'-separated declination
        as hours); if False, decimal degrees.
    delimiter
        separator between RA and Dec.
    precision
        decimal places on the seconds field (or on the degrees).

    Returns
    -------
    str
        ``RA<delimiter>Dec``, sexagesimal (``hms_dms=True``) or decimal
        degrees with RA in [0, 360).
    """
    if hms_dms:
        return f"{format_ra(ra_rad, precision)}{delimiter}{format_dec(dec_rad, precision)}"
    ra_deg = math.degrees(float(ra_rad)) % 360.0
    return f"{ra_deg:.{precision}f}{delimiter}{math.degrees(float(dec_rad)):.{precision}f}"


def rad_to_radec_from_imfit(
    imfitdict: Dict[str, Any],
    component: int = 0,
    hms_dms: bool = True,
    delimiter: str = " ",
    precision: int = 5,
) -> str:
    """Extract RA/Dec from an imfit result dict and return as a string.

    Replaces ``analysisUtils.rad2radec(imfitdict=...)``. The imfit dict
    structure is
    ``imfitdict['deconvolved']['component0']['shape']['direction']``
    with ``m0`` = RA (radians) and ``m1`` = Dec (radians). The string has
    the layout of :func:`rad_to_radec` (Dec with '.' separators).
    """
    comp = imfitdict["deconvolved"][f"component{component}"]
    direction = comp["shape"]["direction"]
    ra_rad = float(direction["m0"]["value"])
    dec_rad = float(direction["m1"]["value"])
    return rad_to_radec(ra_rad, dec_rad, hms_dms=hms_dms,
                         delimiter=delimiter, precision=precision)


def _sexagesimal_to_colon(token: str) -> str:
    """Normalise a single sexagesimal token to ':'-separated form.

    CASA / analysisUtils declination strings use '.' as the *field*
    separator, e.g. ``-34.17.38.348`` (= -34d 17m 38.348s). Convert the field
    separators to ':' while preserving the fractional seconds. RA tokens
    (already ':'-separated) and unrecognised tokens are returned unchanged.
    """
    if ":" in token:
        return token
    sign, body = "", token
    if body[:1] in "+-":
        sign, body = body[0], body[1:]
    fields = body.split(".")
    if len(fields) == 3:          # DD.MM.SS
        d, m, s = fields
    elif len(fields) == 4:        # DD.MM.SS.ffff  -> seconds = SS.ffff
        d, m, s = fields[0], fields[1], f"{fields[2]}.{fields[3]}"
    else:
        return token             # unknown layout; left to the caller's parser
    return f"{sign}{d}:{m}:{s}"


def _split_radec(coord_str: str) -> tuple:
    """Split a CASA/analysisUtils RA-Dec string into (ra_str, dec_str).

    Accepts both real-world input layouts:

    * CASA / analysisUtils form ``'HH:MM:SS.s DD.MM.SS.s'`` -- RA uses ':'
      separators, Dec uses '.' separators. This is the coordinate part of
      ``imstat``'s ``maxposf`` (its comma-separated Stokes and frequency
      fields removed) and what ``au.rad2radec`` emits.
    * Space-separated form ``'HH MM SS.s DD MM SS.s'`` (6 whitespace tokens).

    Both are returned ':'-separated; :func:`parse_dec` reads the
    declination as degrees.
    """
    tokens = coord_str.split()
    if len(tokens) == 2:
        return _sexagesimal_to_colon(tokens[0]), _sexagesimal_to_colon(tokens[1])
    if len(tokens) == 6:
        return ":".join(tokens[:3]), ":".join(tokens[3:])
    raise ValueError(
        f"Cannot parse RA/Dec string {coord_str!r}; expected CASA form "
        f"'HH:MM:SS.s DD.MM.SS.s' or space form 'HH MM SS.s DD MM SS.s'"
    )


def icrs_to_j2000(coord_str: str, precision: int = 7) -> str:
    """Convert an ICRS sexagesimal coordinate string to J2000 as CASA defines it.

    Replaces analysisUtils.ICRSToJ2000. The conversion is
    ``casatools.measures`` ICRS -> J2000, i.e. the IAU 2000 frame bias that
    CASA applies whenever it relates the two frames: a fixed rotation, so the
    returned numbers differ from the input by up to about 23 mas while the
    direction is the same. astropy's FK5 is not used: its frame-tie
    constants (USNO Circular 179) differ from CASA's J2000 by 20-25 mas.

    Input may be either the CASA / analysisUtils layout
    ``'HH:MM:SS.s DD.MM.SS.s'`` (RA ':'-separated, Dec '.'-separated -- the
    coordinate part of ``imstat``'s ``maxposf``, without its commas, Stokes
    and frequency, and the format of ``au.rad2radec``) or the
    space-separated ``'HH MM SS.s DD MM SS.s'`` layout; the declination is
    read as degrees in either case.

    The output keeps the CASA convention: RA with ':' separators and Dec
    with '.' separators (e.g. ``'15:45:06.3210123 -34.17.38.3341234'``), with
    ``precision`` decimals of seconds (the default 7 keeps the string within
    2 micro-arcseconds of the conversion). The '.' matters because CASA
    interprets ':' in a declination as a time (hours). Requires CASA.
    """
    ra_str, dec_str = _split_radec(coord_str)
    ra, dec = parse_ra_dec(ra_str, dec_str)
    ja, jd = convert_direction(ra, dec, "ICRS", "J2000")
    return f"{format_ra(ja, precision)} {format_dec(jd, precision)}"


# ============================================================================
# Self-test (run on a known MS to verify pickCellSize agreement)
# ============================================================================
def test_pick_cell_imsize(vis: str, verbose: bool = True) -> Dict[str, Any]:
    """Self-check of the percentile sizing rule against analysisUtils for one reference MS.

    The reference values (analysisUtils, 232 GHz, 90-percentile baseline
    3293.48 m) are meaningful only for the matching reference data::

        cellsize = 0.0081 arcsec
        imsize   = [4800, 4800]

    Run from CASA with the test MS::

        from ajisai.ms_utils import test_pick_cell_imsize
        test_pick_cell_imsize("/path/to/test.ms")

    Uses the legacy percentile rule; with ``verbose`` the values and a
    PASS/FAIL line per check are printed. Returns the
    :func:`pick_cell_imsize` result.
    """
    result = pick_cell_imsize(
        vis,
        npix_per_beam=10,
        max_baseline_percentile=90,
        rule="percentile",   # the analysisUtils-equivalent legacy rule
    )
    if verbose:
        print("=" * 60)
        print("  ajisai.ms_utils.pick_cell_imsize self-test")
        print("=" * 60)
        print(f"  cellsize         : {result['cell_arcsec']:.5f} arcsec")
        print(f"  imsize           : {result['imsize_xy']}")
        print(f"  beam FWHM        : {result['beam_fwhm_arcsec']:.5f} arcsec")
        print(f"  primary beam     : {result['primary_beam_arcsec']:.3f} arcsec")
        print(f"  FoV              : {result['fov_arcsec']:.3f} arcsec")
        print(f"  baseline (90%ile): {result['baseline_m']:.2f} m")
        print(f"  median freq      : {result['freq_hz']/1e9:.3f} GHz")
        print()
        print("  Expected (analysisUtils): cellsize=0.0081, imsize=[4800,4800]")
        # Pass/fail
        cell_ok = abs(result['cell_arcsec'] - 0.0081) < 1e-4
        imsize_ok = result['imsize_xy'] == [4800, 4800]
        print(f"  cellsize match   : {'PASS' if cell_ok else 'FAIL'}")
        print(f"  imsize match     : {'PASS' if imsize_ok else 'FAIL'}")
    return result


# ============================================================================
# Numerical self-checks (no CASA required; pure math)
# ============================================================================
def _self_check_math() -> bool:
    """Run pure-math checks (no MS required). Returns True if all pass; prints each failure."""
    ok = True
    # 1. 5-smooth rounding
    cases = [
        (4691, 4800),
        (1000, 1000),  # 2^3 * 5^3
        (1001, 1024),  # 2^10
        (4938, 5000),  # 2^3 * 5^4
    ]
    for n_in, n_expected in cases:
        n_out = _smallest_5_smooth_at_least(n_in)
        if n_out != n_expected:
            print(f"  FAIL: _smallest_5_smooth_at_least({n_in}) = {n_out}, "
                  f"expected {n_expected}")
            ok = False
    # 2. roundFigures
    for v_in, sf, v_expected in [(0.008058, 2, 0.0081), (123.456, 3, 123.0), (0.0, 2, 0.0)]:
        v_out = _round_to_sig_figs(v_in, sf)
        if abs(v_out - v_expected) > 1e-6:
            print(f"  FAIL: _round_to_sig_figs({v_in}, {sf}) = {v_out}, "
                  f"expected {v_expected}")
            ok = False
    # 3. Baars taper factor at 10 dB ~ 1.137
    b = _baars_taper_factor(10.0)
    if abs(b - 1.137) > 0.005:
        print(f"  FAIL: _baars_taper_factor(10) = {b}, expected ~1.137")
        ok = False
    # 4. Primary beam at 232.994 GHz ~ 24.9 arcsec
    pb = _primary_beam_fwhm_arcsec(232.994e9)
    if abs(pb - 24.9) > 0.5:
        print(f"  FAIL: PB at 232.994 GHz = {pb} arcsec, expected ~24.9")
        ok = False
    # 5. Gaussian offset at FWHM=24.9, pb_level=0.2 ~ 19.0 arcsec
    off = _gaussian_offset_for_pb_level(24.93, 0.2)
    if abs(off - 19.0) > 0.5:
        print(f"  FAIL: offset(FWHM=24.93, pb=0.2) = {off}, expected ~19.0")
        ok = False
    # 6. Full pickCellSize math at 232.994 GHz, 3293.48 m (no uvtaper)
    freq_hz = 232.994e9
    baseline_m = 3293.48
    wavelength_m = SPEED_OF_LIGHT_M_S / freq_hz
    beam = wavelength_m / baseline_m * ARCSEC_PER_RAD
    cell = _round_to_sig_figs(beam / 10, 2)
    pb_fwhm = _primary_beam_fwhm_arcsec(freq_hz)
    off = _gaussian_offset_for_pb_level(pb_fwhm, 0.2)
    raw = int(math.ceil(2 * off / cell))
    final = _smallest_even_5_smooth_at_least(raw)
    if not (abs(cell - 0.0081) < 1e-4 and final == 4800):
        print(f"  FAIL: end-to-end at V883Ori parameters -> "
              f"cell={cell}, imsize={final}; expected 0.0081 / 4800")
        ok = False

    # 7. uvtaper parser
    # 7a. Empty input -> 0
    if _parse_uvtaper_to_image_fwhm([], wavelength_m) != 0.0:
        print("  FAIL: _parse_uvtaper_to_image_fwhm([]) != 0.0")
        ok = False
    if _parse_uvtaper_to_image_fwhm(None, wavelength_m) != 0.0:
        print("  FAIL: _parse_uvtaper_to_image_fwhm(None) != 0.0")
        ok = False
    # 7b. Direct image-domain FWHM
    v = _parse_uvtaper_to_image_fwhm(["1arcsec"], wavelength_m)
    if abs(v - 1.0) > 1e-6:
        print(f"  FAIL: ['1arcsec'] -> {v}, expected 1.0")
        ok = False
    v = _parse_uvtaper_to_image_fwhm(['0.5"'], wavelength_m)
    if abs(v - 0.5) > 1e-6:
        print(f"  FAIL: ['0.5\"'] -> {v}, expected 0.5")
        ok = False
    v = _parse_uvtaper_to_image_fwhm(["100mas"], wavelength_m)
    if abs(v - 0.1) > 1e-6:
        print(f"  FAIL: ['100mas'] -> {v}, expected 0.1")
        ok = False
    # 7c. uv-domain klambda
    # At 100 klambda: FWHM_image = 0.8825 / (100e3) * 206265 = 1.82 arcsec
    v = _parse_uvtaper_to_image_fwhm(["100klambda"], wavelength_m)
    expected = _UVTAPER_FWHM_PRODUCT / 100e3 * ARCSEC_PER_RAD  # ~1.82
    if abs(v - expected) > 0.01:
        print(f"  FAIL: ['100klambda'] -> {v}, expected ~{expected:.3f}")
        ok = False
    # 7d. Elliptical taper: geometric mean
    v = _parse_uvtaper_to_image_fwhm(["2arcsec", "0.5arcsec", "30deg"], wavelength_m)
    if abs(v - 1.0) > 1e-6:  # sqrt(2 * 0.5) = 1.0
        print(f"  FAIL: ['2arcsec','0.5arcsec','30deg'] -> {v}, expected 1.0")
        ok = False

    # 8. End-to-end with uvtaper: should give larger cell than no-uvtaper
    # At these settings with 0.5arcsec image-domain taper, effective
    # beam is sqrt(0.0806^2 + 0.5^2) ~= 0.506 arcsec, so cell ~= 0.051
    # (rounded to 2 sig figs).
    taper = _parse_uvtaper_to_image_fwhm(["0.5arcsec"], wavelength_m)
    eff_beam = math.sqrt(beam ** 2 + taper ** 2)
    cell_tapered = _round_to_sig_figs(eff_beam / 10, 2)
    if not (cell_tapered > cell and abs(cell_tapered - 0.051) < 0.005):
        print(f"  FAIL: uvtaper=0.5arcsec -> cell={cell_tapered}, "
              f"expected ~0.051 (must be > {cell})")
        ok = False
    return ok


if __name__ == "__main__":
    print("ajisai.ms_utils self-checks (math only, no CASA required)")
    ok = _self_check_math()
    print(f"\nResult: {'ALL PASS' if ok else 'SOME FAILURES'}")
