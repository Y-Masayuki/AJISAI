#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ajisai.core
===========
Core implementation of the AJISAI self-calibration pipeline.

The names re-exported by the top-level package (``ajisai.__all__``) are the
usual entry points; use::

    from ajisai import AJISAI, AJISAIConfig

The other public functions of this module (``ajisai.core.<name>``) expose
the individual calculations and checks of a run for advanced use. Names
that start with an underscore are internal.

Typical usage (run from within CASA or with modular CASA installed)::

    from ajisai import AJISAI, AJISAIConfig

    cfg = AJISAIConfig(vis="/path/to/data.ms")
    aj = AJISAI(cfg).run()
    print(aj.best_image, aj.best_metric_value)

Multi-field usage (field names can repeat, so the field ID is part of each
project name and every run gets its own work directory)::

    from ajisai import AJISAI, AJISAIConfig, list_target_fields

    vis = "/path/to/multi_field.ms"
    for f in list_target_fields(vis):
        cfg = AJISAIConfig(vis=vis, field=f["id"],
                           projname=f"run_{f['id']}_{f['name']}")
        AJISAI(cfg).run()

Copyright (c) 2026 Masayuki Yamaguchi (Kyushu Univ./NAOJ).
Released under the MIT License.
"""

# ============================================================================
# Imports
# ============================================================================
from __future__ import annotations

import contextlib
import errno
import functools
import inspect
import json
import math
import os
import re
import shutil
import tempfile
import time
import uuid
import warnings
from dataclasses import asdict, dataclass, field as _dc_field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.stats import sigma_clip, sigma_clipped_stats
from astropy.utils.exceptions import AstropyUserWarning

# CASA imports are guarded so that this module can be imported in test
# environments without CASA installed. Methods that actually need CASA
# will raise a clear error when called.
# Any exception counts as "CASA unavailable", not only ImportError: casatools
# raises its own error at import when its runtime data cannot be found or
# fetched, and ``import ajisai`` must still work then.
_CASA_IMPORT_ERROR: Optional[str] = None
try:
    import casatools  # type: ignore
    import casatasks  # type: ignore
    _HAS_CASA = True
except Exception as _casa_err:  # pragma: no cover
    casatools = None  # type: ignore
    casatasks = None  # type: ignore
    _HAS_CASA = False
    _CASA_IMPORT_ERROR = f"{type(_casa_err).__name__}: {_casa_err}"
    del _casa_err
# casaplotms is only needed for the per-iteration gain plots; without it (e.g.
# a headless server or a CASA build that lacks it) the plots are skipped.
try:
    import casaplotms  # type: ignore
except ImportError:  # pragma: no cover
    casaplotms = None  # type: ignore

# AJISAI MS query helpers (native casatools-based replacement for analysisUtils).
from .plotting import (
    panels_from_metrics,
    plot_refant_selection,
    plot_selfcal_images,
    plot_selfcal_summary,
)
from .ms_utils import (
    get_on_source_time,
    get_median_frequency,
    get_baseline_at_percentile,
    get_antenna_rows,
    get_antenna_ids_with_rows,
    get_antenna_flag_counts,
    visibility_weight_blocks,
    weight_column_queries,
    flag_fractions_by_id,
    get_dish_diameter_m,
    pick_cell_imsize,
    read_vis_summary,
    spectral_window_bandwidths,
    spectral_window_info,
    spws_with_data,
    stokes_i_weight_sum,
    SKY_FRAMES,
    parse_ra_dec,
    rad_to_radec,
    casa_direction_string,
    convert_direction,
    code_of_frame,
    field_direction_frame,
    field_id_by_name,
    write_field_direction,
    field_direction_offsets,
    _column_frames,
    _column_measinfo,
    CELL_RULES,
    _CHUNK_SAMPLES,
    _primary_beam_fwhm_arcsec,
    _smallest_even_5_smooth_at_least,
    _field_id_for,
)
_HAS_MS_UTILS = True
# Data-driven solution intervals (pure numpy).
from .commonphase import remove_common_phase
from . import solint as _solint
from . import mlphase as _mlphase
from . import perant as _perant
from .diagnostics import FlagHistory, GainIndex, correction_reach, flag_reasons
# The amplitude stage of mode="data" (pure numpy).
from . import ampstage as _ampstage
from .stage_growth import StageHalfReader


# Version is defined in ajisai/__init__.py. This local copy is used for
# the justification log and for the standalone __main__ smoke test.
__version__ = "0.4.0"
# The interface it numbers: the entry points (selfcal_measurement, selfcal_amplitude, amplitude_closure_after,
# AJISAI(cfg).run() with schedule mode "data"), the configuration fields a calling pipeline sets (ImagingConfig:
# cell, imsize, scales, user mask, final_depth, startmodel, stall_*; GainCalConfig: minsnr, applymode, the spw
# grouping) and the records it reads (justification.json, stage images and tables). Raise ASEBI_API when any of
# them changes incompatibly or a new one is needed, and raise the dev number of __version__ with every change a
# calling pipeline depends on. See CHANGELOG.md for the compatibility changes associated with each version.
#: Compatibility number of the interface used by an external calling pipeline (ASEBI): its entry points,
#: the configuration fields it sets and the records it reads. A pipeline built against this interface
#: requires this exact number (and a minimum ``__version__``); it is raised whenever the interface changes
#: incompatibly. See the versioning page of the documentation.
ASEBI_API = 17

# ``AJISAIConfig.field = MOSAIC_FIELDS`` selects every field with
# rows (the pointings of a mosaic, or the fields of one source that a concat kept apart). With more than one field the
# gain solutions combine the fields (gaincal combine adds 'field': the atmosphere is common to pointings arcseconds to
# arcminutes apart, and the held-out evaluation of :mod:`ajisai.solint` solves on time units that ignore the field), the
# images need a gridder that applies each pointing's primary beam when the fields hold more than one pointing (phase
# centres more than MOSAIC_POINTING_TOL_ARCSEC apart), and the phase shift is refused (it moves one field).
MOSAIC_FIELDS = "*"
MOSAIC_POINTING_TOL_ARCSEC = 1.0
PROGRESS_FILE = "progress.jsonl"
#: The values of ``ImagingConfig.mask_growth``, "off" (the user mask unchanged) or "sfg" (ajisai.stage_growth,
#: mask_mode="user" only).
MASK_GROWTH_MODES = ("off", "sfg")
#: the copy of the user's CRTF that SFG grows, in the work directory's intermediate/ (with .orig and .stage<k>)
SFG_MASK_NAME = "user_mask_sfg.crtf"


class _SfgLog:
    """The SFG grower's log: its lines printed when verbose, its warnings through ``warnings.warn``."""

    def __init__(self, verbose: bool) -> None:
        self.verbose = bool(verbose)

    def info(self, msg: str) -> None:
        if self.verbose:
            print(f"[AJISAI] {msg}")

    def warning(self, msg: str) -> None:
        warnings.warn(f"[AJISAI] {msg}")


def _display_available() -> bool:
    """True when plotms can open its display: macOS (its own window server), or an X display that answers.
    plotms without one does not raise, it hangs, so callers check first. A DISPLAY
    that is set is not enough: a job started from an ssh session keeps its forwarded DISPLAY (localhost:10.0) after
    the session is gone, and plotms hangs on it. The server is tried: the unix socket of ":N",
    or a TCP connection to port 6000 + N of "host:N" (1 s)."""
    import re
    import socket
    import sys
    if sys.platform == "darwin":
        return True
    disp = os.environ.get("DISPLAY") or ""
    m = re.match(r"^(?:unix)?([^:]*):(\d+)(?:\.\d+)?$", disp)
    if not m:
        return False
    host, num = m.group(1), int(m.group(2))
    if host in ("", "unix"):
        return os.path.exists(f"/tmp/.X11-unix/X{num}")
    try:
        with socket.create_connection((host, 6000 + num), timeout=1.0):
            return True
    except OSError:
        return False


def _b6_table_name(caltable: Any, idx: int) -> str:
    """The per-antenna table of assignment ``idx`` next to ``caltable``: ``sc2.pcal`` -> ``sc2_pa1.pcal``.

    Only the file name's suffix is changed; a directory of the path may contain ``.pcal`` itself.
    """
    p = Path(str(caltable))
    return str(p.with_name(f"{p.stem}_pa{idx}{p.suffix}"))


def _jsonable(obj: Any) -> Any:
    """numpy scalars and arrays, paths, tuples -> plain JSON values (the progress events)."""
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def _scalars(d: Any) -> Dict[str, Any]:
    """The plain scalar entries of a record (for a progress event)."""
    if not isinstance(d, dict):
        return {}
    return {str(k): _jsonable(v) for k, v in d.items()
            if isinstance(v, (str, int, float, bool, np.bool_, np.integer, np.floating)) or v is None}


# ============================================================================
# Configuration dataclasses (immutable for reproducibility)
# ============================================================================

@dataclass(frozen=True)
class ImagingConfig:
    """Settings of the CLEAN images (CASA ``tclean``) of a run.

    The dirty image and the science CLEANs of a run share ``cell`` and ``imsize``
    (the test image of the reference antenna can be smaller). The
    science CLEANs (initial CLEAN, each self-cal iteration, the final image)
    share ``nterms``, ``reffreq`` and ``scales``; their mask can grow during
    the run. The dirty images use one Taylor term and no CLEAN mask.
    ``None`` means "derived from the data" (the derivation is recorded in
    ``justification.json``).
    The one-line descriptions below are summaries; the configuration page
    of the documentation describes each field in full.
    """
    #: Briggs robust parameter (tclean ``robust``).
    robust: float = 0.5
    #: Visibility weighting scheme (tclean ``weighting``).
    weighting: str = "briggs"
    #: CLEAN iteration budget at one requested depth (split into chunks by the convergence watch).
    niter: int = 50000
    # CASA's default 0.1: a loop gain of 0.05 doubled the minor-cycle iterations, which carry most of a large
    # mtmfs image's time, for no gain on compact sources.
    #: CLEAN loop gain (tclean ``gain``).
    gain: float = 0.1
    #: tclean ``cyclefactor``.
    cyclefactor: float = 1.5
    #: Deconvolver of the science CLEANs; ``"mtmfs"`` is used automatically when ``nterms > 1``.
    deconvolver: str = "multiscale"
    #: tclean gridder (``"mosaic"`` for a joint run over several pointings).
    gridder: str = "standard"
    #: Apply the primary-beam correction in tclean.
    pbcor: bool = False
    #: Run tclean in parallel mode (mpicasa).
    parallel: bool = False
    #: tclean ``uvtaper``, e.g. ``("1arcsec",)``; ``()`` — no taper.
    uvtaper: Tuple[str, ...] = ()
    #: Number of Taylor terms of the science CLEANs; ``> 1`` selects ``"mtmfs"``, with the scales of a
    #: multiscale or mtmfs ``deconvolver`` and point sources only for the others.
    nterms: int = 1
    # --- Image geometry (None = derived from the data) ---
    #: Pixel size, a tclean cell string such as ``"0.0062arcsec"`` or ``"6.2mas"``; ``None`` — derived by ``cell_rule``.
    cell: Optional[str] = None
    #: Image size ``N`` or ``(Nx, Ny)`` in pixels; ``None`` — the smallest dish's primary beam to 20 % response.
    imsize: Optional[Tuple[int, ...]] = None
    #: Image centre of every tclean of the run, a CASA direction string (e.g. ``"ICRS 16h00m00s -30d00m00s"``);
    #: ``None``: tclean's default, the phase centre of the first selected field.
    phasecenter: Optional[str] = None
    #: Rule of the derived cell — ``"umax"`` (``1/(5 u_max)``, longest unflagged baseline at the highest
    #: frequency) or ``"percentile"`` (beam of the 90th-percentile baseline divided by ``cellpix``).
    cell_rule: str = "umax"
    #: Pixels per synthesized beam for ``cell_rule="percentile"``.
    cellpix: int = 10
    #: Taylor-expansion reference frequency for ``"mtmfs"``, e.g. ``"227.0GHz"``; ``None`` — CASA's default
    #: (the middle of the frequency range). The value used is read back from the image and recorded.
    reffreq: Optional[str] = None
    #: Multiscale scales in pixels; ``None`` — ``(0, b, 3b)`` from the measured beam ``b``. Scales at which
    #: the smoothed PSF does not peak at its centre are dropped and recorded.
    scales: Optional[Tuple[int, ...]] = None
    # --- CLEAN depth of the self-cal loop ---
    #: ``"pure_noise"`` — threshold ``threshold_nsigma x sigma_th``, with ``sigma_th`` measured once on the
    #: dirty image of the difference of the parallel hands ((XX-YY)/2 or (RR-LL)/2), or on the dirty Stokes I
    #: image when the windows share no such pair; ``"image_rms"``: ``threshold_factor`` x the RMS of the previous image.
    threshold_mode: str = "pure_noise"
    #: Multiple of ``sigma_th`` for ``threshold_mode="pure_noise"``.
    threshold_nsigma: float = 3.0
    #: Multiple of the previous image's RMS for ``threshold_mode="image_rms"``.
    threshold_factor: float = 1.0
    #: Copy of Stokes I in the difference image of ``sigma_th`` (:func:`leakage_corrected_noise`) —
    #: ``"subtract_i"`` fits and removes the copy of I; ``"none"`` uses the MAD of the Q (or V) dirty image.
    noise_leakage: str = "subtract_i"
    # --- Final image (made once, on the selected iteration's data) ---
    #: Depth schedule of the final image in units of ``sigma_th`` — CLEAN to the first depth, then continue
    #: through the next ones until the aperture flux has converged (:func:`final_depth_decision`);
    #: ``()``: no final image (``final.image`` is then the selected stage's image).
    final_depth: Tuple[float, ...] = (3.0, 2.0, 1.0, 0.5)
    #: Radius (arcsec, about the phase centre) of the aperture of the flux convergence test; ``None`` — the
    #: CLEAN mask region, or ``AJISAIConfig.rms_exclude_beam_factor`` beams when there is no mask.
    final_aperture_arcsec: Optional[float] = None
    #: Convergence watch — run every CLEAN in chunks of ``stall_chunk_niter`` iterations and check the
    #: minor-cycle log for a limit cycle, a CASA divergence stop or a runaway residual after each chunk.
    stall_check: bool = True
    # A chunk restart (calcpsf=False, calcres=False) costs a few seconds, so the chunk size only sets how late a
    # stall is noticed; 1500 iterations is about 1 h on a 4374^2 mtmfs image.
    #: Maximum iterations per tclean call when the convergence watch is on.
    stall_chunk_niter: int = 1500
    #: Number of consecutive alternating increments of the model flux that make a limit cycle.
    stall_window: int = 6
    #: Model images (one per Taylor term) the first CLEAN starts from (tclean ``startmodel``); ignored, with
    #: the reason recorded, when their number or their size in pixels does not match the run (the pixel size and
    #: the sky position are not checked); ``()``: none.
    startmodel: Tuple[str, ...] = ()
    #: Noise floor of the convergence watch — an upper bound of the probability that noise alone exceeds the floor
    #: somewhere in the mask (:func:`ajisai.convergence.noise_floor`).
    stall_false_rate: float = 0.01
    #: Mask strategy — ``"auto-multithresh"`` (CASA's automatic masking), ``"interactive"`` (drawn in the
    #: CASA viewer; CASA <= 6.6, refused when ``AJISAIConfig.caller="asebi"``), ``"user"`` (``user_mask``)
    #: or ``"none"``.
    mask_mode: str = "auto-multithresh"
    #: CRTF region file (first line ``#CRTF``) or CASA mask image for ``mask_mode="user"``.
    user_mask: Optional[str] = None
    #: Growth of the user mask during the self-calibration (:data:`MASK_GROWTH_MODES`) — ``"off"`` (the mask
    #: unchanged) or ``"sfg"`` (stage-wise floor-gated growth, ``ajisai.stage_growth``; needs
    #: ``mask_mode="user"`` with a CRTF ``user_mask`` and ``SelfcalSchedule(mode="data")``).
    mask_growth: str = "off"
    #: With ``mask_growth="sfg"`` — a CRTF of candidate regions, or a mapping ``{origin: CRTF}`` whose origins
    #: are tested independently; each candidate part joins a stage's growth only when its residual supports
    #: it. ``None``: no candidates.
    mask_growth_candidates: Optional[Any] = None
    #: With ``mask_growth="sfg"`` — smoothing factors in restoring beams (e.g. ``(3, 9)``) of a search for
    #: emission touching or detached from the mask at each stage where the mask may grow; when given, the
    #: search replaces the attached-growth rule. ``()``: no search.
    mask_growth_search: Tuple[int, ...] = ()
    #: With ``mask_growth_search`` — judge a part that touches the mask only below the search level as
    #: detached (the peak, floor and size tests then apply).
    mask_growth_search_detached_at_level: bool = False
    # auto-multithresh tunables (CASA defaults are conservative for ALMA continuum)
    #: auto-multithresh ``sidelobethreshold``.
    sidelobethreshold: float = 2.0
    #: auto-multithresh ``noisethreshold``.
    noisethreshold: float = 4.25
    #: auto-multithresh ``lownoisethreshold``.
    lownoisethreshold: float = 1.5
    #: auto-multithresh ``minbeamfrac``.
    minbeamfrac: float = 0.3
    #: auto-multithresh ``growiterations``.
    growiterations: int = 75


@dataclass(frozen=True)
class GainCalConfig:
    """Settings of the gain solves (CASA ``gaincal``) and of their application (``applycal``).

    A frozen dataclass. Most fields are the gaincal or applycal argument of the same name
    (``gaincal_interp`` and ``applycal_interp`` are the ``interp`` of each task). The fields from
    ``spw_mode`` to ``stage1_rule`` select the rules of ``SelfcalSchedule(mode="data")``. Each
    field's one-line description below is a summary; the configuration page of the documentation
    gives the full rules.
    """
    #: Minimum number of baselines per antenna for a gain solution (gaincal ``minblperant``).
    minblperant: int = 4
    #: SNR floor of the CASA gaincal solutions; solutions below it are flagged (with ``applymode="calonly"``
    #: the data stay unflagged).
    minsnr: float = 3.0
    #: gaincal gain type — ``"T"`` (parallel hands averaged) or ``"G"``; ``mode="data"`` requires ``"T"``.
    gaintype: str = "T"
    #: gaincal ``combine`` of ``mode="fixed"``. ``mode="data"`` chooses its own per stage, but a ``combine`` with
    #: ``spw`` makes it solve all spws together, whatever ``spw_mode`` says.
    combine: str = "scan"
    #: gaincal ``interp`` (time, frequency) of a solve without prior tables. The residual solves of
    #: ``stage1_rule="common_first"`` apply the common table with ``applycal_interp``.
    gaincal_interp: str = "linear,linear"
    #: applycal ``interp``; ``perobs`` keeps the time interpolation from crossing an observation (execution
    #: block) boundary of a concatenated MS.
    applycal_interp: str = "linearPDperobs"
    #: applycal ``applymode``; ``"calonly"`` (required by ``mode="data"``) keeps the data of an
    #: antenna without a solution. That antenna gets no correction; a solution at the other end of the baseline is
    #: still applied.
    applymode: str = "calonly"
    #: applycal ``calwt``; ``False`` — the self-calibration tables never change WEIGHT (an amplitude step
    #: with ``calwt=True`` would rescale the weights by ``|g|^2``).
    calwt: bool = False
    #: applycal ``spwmap`` for every table of ``mode="fixed"``, e.g. ``(0, 0, 0, 0)`` when the solve combines
    #: spws; ``()``: identity. ``mode="data"`` derives its maps from the table labels.
    spwmap: Tuple[int, ...] = ()
    #: Grouping of the solves over spectral windows in ``mode="data"`` — ``"auto"`` (stage 1 per spw, shorter
    #: stages combined unless a per-baseband or per-spw solve wins on held-out data, then a per-spw constants
    #: stage), ``"spw"`` or ``"all"`` (that grouping for every stage).
    spw_mode: str = "auto"
    #: Solve stage 1 and the constants stage per polarisation (gaintype ``"G"``) when the per-polarisation
    #: predicted SNR still passes G1; ``"T"`` otherwise.
    stage1_per_polarisation: bool = True
    # The following settings apply from stage 2 onward in mode="data", excluding the constants stage. For plain
    # gaincal tables with a fixed evaluation window and a single interval per stage, set phase_solver="casa",
    # h3_rule="ajisai" and per_antenna="off".
    #: Phase solver of the later stages — ``"ml"`` (the maximum-likelihood solver of :mod:`ajisai.mlphase`,
    #: written into a gaincal table) or ``"casa"`` (gaincal ``"p"`` with ``minsnr`` and G1).
    phase_solver: str = "ml"
    #: Interval choice of a later stage — ``"walk_ab"`` (window walk on the held-out curve,
    #: :func:`ajisai.solint.walk_ab`) or ``"ajisai"`` (rules A and B on the initial window).
    h3_rule: str = "walk_ab"
    #: ``"on"`` — each antenna gets the shortest interval at which its network Fisher SNR reaches 5
    #: (:mod:`ajisai.perant`) when the held-out test accepts this against one interval; ``"off"``: one
    #: interval for every antenna.
    per_antenna: str = "on"
    #: Loss correction of the band-split held-out test of the per-antenna table — ``"one_sided"`` or
    #: ``"two_sided"`` (both differences are recorded; the decision uses this one).
    per_antenna_band_correction: str = "one_sided"
    #: Application of a combined-spw phase table — ``"linearPD"`` (label spwmap with ``linearPD``; the phase
    #: interpolation depends on the CASA version) or ``"expanded"`` (one row per data spw, phase scaled by
    #: ``nu_s / nu_ref``, the same on every CASA version; :func:`expand_combined_phase_table`).
    phase_apply: str = "linearPD"
    #: Stage 1 rule — ``"per_part"`` (each group of spws solved directly) or ``"common_first"`` (one
    #: common EB phase with spws and polarisations combined first, the parts solved on top of it).
    stage1_rule: str = "per_part"


@dataclass(frozen=True)
class SelfcalStep:
    """One step of a fixed self-calibration schedule (``SelfcalSchedule(mode="fixed")``).

    ``calmode`` is the CASA gaincal calmode, ``solint`` a CASA solution interval or ``"N*IT"``
    (N times the integration time), ``solnorm`` normalises amplitude solutions and ``label``
    names the step in the justification log.
    """
    #: gaincal calmode — ``"p"`` (phase), ``"a"`` (amplitude only) or ``"ap"`` (both).
    calmode: str
    #: CASA solution interval, or ``"N*IT"`` with IT the integration time.
    solint: str
    #: Normalise the gain solutions (set it for amplitude steps to limit a drift of the flux scale).
    solnorm: bool = False
    #: Name of the step in the justification log and the output file names.
    label: Optional[str] = None


#: The fixed ladder (``SelfcalSchedule(mode="fixed")``).
FIXED_SCHEDULE_STEPS: Tuple[SelfcalStep, ...] = (
    SelfcalStep("p", "inf",  label="phase_inf"),
    SelfcalStep("p", "6*IT", label="phase_6IT"),
    SelfcalStep("p", "3*IT", label="phase_3IT"),
    SelfcalStep("a", "inf",  solnorm=True, label="amp_inf"),
)

#: Self-calibration modes:
#: "data" (stages and solints from the data) and "fixed".
SELFCAL_MODES = ("data", "fixed")
#: The amplitude stage of mode="data" (``SelfcalSchedule.amplitude``): "never" or "conditional".
AMPLITUDE_SCHEDULES = ("never", "conditional")
#: What a run does with an iteration anomaly (``AJISAIConfig.on_iter_anomaly``): it is recorded and warned about.
ITER_ANOMALY_ACTIONS = ("log_only",)
#: The gain types a step solves for (``SelfcalStep.calmode``): phase, amplitude, both.
STEP_CALMODES = ("p", "a", "ap")


@dataclass(frozen=True)
class SelfcalSchedule:
    """How the self-calibration stages are chosen.

    ``mode="data"`` (default): phase stages with solution intervals decided
    from the data (:mod:`ajisai.solint`). Stage 1 is one solution per
    execution block (EB); it is skipped when its held-out change is below
    -2 sigma, and the loop then continues. Every later stage measures the
    noise scale, the solution-SNR rate and the phase structure function,
    predicts the residual phase variance of candidate intervals (divisors of
    the scan length, the scan, the EB), gates them on the predicted solution
    SNR (G1) and chooses and accepts one on held-out integrations (G2, a
    corrected improvement above 1 sigma). At most three main stages; a later
    stage that is not accepted ends the main loop. With automatic spw grouping,
    several spws and an accepted short stage, one per-spw constants stage
    follows, and after an accepted constants stage up to five re-solves. The
    best stage is the last accepted one (stage 0, the initial CLEAN, when
    none is). ``steps`` must keep its default (``ValueError`` otherwise).

    ``mode="fixed"``: every step of ``steps`` is run (default: the
    ladder ``inf -> 6*IT -> 3*IT -> amplitude inf``) and the best iteration
    is chosen by ``AJISAIConfig.quality_metric``.

    ``amplitude``: the amplitude stage of ``mode="data"``:
    ``"never"`` (default) or ``"conditional"``: after the final image, one amplitude stage is tried
    (:func:`selfcal_amplitude`: its preconditions, the closure tests, the held-out test at 2 sigma
    and the short-baseline flux test), the final image is remade from the pre-stage final model on
    the stage's data and the stage is kept only when the checks after it pass (closure, dynamic
    range, corrected flux); otherwise the product and the final image stay as before.
    """
    #: Steps of ``mode="fixed"`` (must keep the default with ``mode="data"``).
    steps: Tuple[SelfcalStep, ...] = FIXED_SCHEDULE_STEPS
    #: ``"data"`` (stages and intervals decided from the data) or ``"fixed"`` (the steps of ``steps``).
    mode: str = "data"
    #: Amplitude stage of ``mode="data"`` — ``"never"`` or ``"conditional"`` (see :data:`AMPLITUDE_SCHEDULES`).
    amplitude: str = "never"


@dataclass(frozen=True)
class PlotConfig:
    """Options for the diagnostic figures written at the end of ``run()``.

    The fields prefixed ``images_`` control ``selfcal_images.png``, the
    gallery of the CLEAN image of every self-cal iteration. The summary and
    reference-antenna figures have no options.
    """
    #: Matplotlib colour map of the gallery.
    images_cmap: str = "inferno"
    #: Power-law stretch of the top row (1 = linear).
    images_gamma: float = 1.0
    #: Stretch of a second row; ``None`` draws one row only.
    images_gamma2: Optional[float] = 0.3
    #: Half-width of the field shown, in units of the geometric-mean beam.
    images_fov_beam_factor: float = 10.0
    #: Half-width of the field shown in arcsec; overrides ``images_fov_beam_factor`` when set.
    images_fov_radius_arcsec: Optional[float] = None
    #: Panel centre — ``"phase"`` (phase centre) or ``"peak"`` (brightest pixel of the last image).
    images_center: str = "phase"


@dataclass(frozen=True)
class AJISAIConfig:
    """
    Top-level user-facing configuration.

    The minimum required parameter is ``vis``. Everything else has a
    sensible default or is auto-derived from the data. The one-line
    descriptions below are summaries; the configuration page of the
    documentation describes each field in full.
    """
    # === Required ===
    #: Path to the input measurement set (only read, never written).
    vis: str

    # === Recommended / auto-derived if None ===
    #: Field ID (as a string) or name; ``None`` — the lowest populated FIELD_ID; ``"*"`` — every populated
    #: field jointly (use ``ImagingConfig(gridder="mosaic")`` for several pointings).
    field: Optional[str] = None
    #: Project name; ``None`` — the basename of ``vis`` without ``.ms``, plus ``_field<field>`` (or
    #: ``_mosaic``) when a field is selected explicitly.
    projname: Optional[str] = None
    #: Output directory; ``None`` — ``./ajisai_<projname>/``.
    results_dir: Optional[str] = None

    # === Sub-configs (composition) ===
    #: Imaging settings (:class:`ImagingConfig`).
    imaging: ImagingConfig = _dc_field(default_factory=ImagingConfig)
    #: Gain-solve and application settings (:class:`GainCalConfig`).
    gaincal: GainCalConfig = _dc_field(default_factory=GainCalConfig)
    #: How the self-calibration stages are chosen (:class:`SelfcalSchedule`).
    schedule: SelfcalSchedule = _dc_field(default_factory=SelfcalSchedule)
    #: Options of the diagnostic figures (:class:`PlotConfig`).
    plots: PlotConfig = _dc_field(default_factory=PlotConfig)

    # === Phase shift ===
    #: Shift a single selected field so that the target lies at the phase centre before the
    #: self-calibration (helpful, not required, for the model accuracy).
    phase_shift: bool = False
    # RA is read as hours and Dec as degrees whatever the separators (':' '.' 'h m s' 'd m s' or spaces) and
    # converted to radians at validation; CASA only ever receives radians.
    #: Target of the phase shift, ``(ra, dec, frame)`` with frame ``"ICRS"`` or ``"J2000"``, e.g.
    #: ``("16:25:45.0", "-24:12:23.0", "ICRS")``; ``None``: the brightest pixel of the dirty image.
    phase_center: Optional[Tuple[str, str, str]] = None

    # === Strategy switches ===
    #: Reference-antenna selection — ``"hybrid"``, ``"geometric_center"``, ``"flag_stats"`` or ``"manual"``
    #: (see :func:`select_refant`).
    refant_strategy: str = "hybrid"
    #: Antenna name or ANTENNA row for ``refant_strategy="manual"``.
    refant_manual: Optional[Union[str, int]] = None
    #: Flagged-fraction threshold — ``"hybrid"`` candidates have a flagged fraction strictly below it.
    refant_flag_threshold: float = 0.25
    #: RMS estimator of the image statistics (:func:`compute_rms`) — ``"sigma_clip_excl"``, ``"sigma_clip"``,
    #: ``"annulus"`` or ``"mad"``.
    rms_method: str = "sigma_clip_excl"
    #: ``"sigma_clip_excl"`` — radius, in beams, of the circle about the image centre left out of the RMS.
    rms_exclude_beam_factor: float = 5.0
    #: ``"annulus"`` — inner radius in arcsec of the off-source annulus (required and positive with that
    #: method; ignored otherwise).
    rms_target_radius_arcsec: Optional[float] = None
    #: Clipping threshold in standard deviations of ``"sigma_clip_excl"`` and ``"sigma_clip"``.
    rms_sigma: float = 3.0
    #: Maximum number of clipping iterations of ``"sigma_clip_excl"`` and ``"sigma_clip"``.
    rms_maxiters: int = 5
    #: ``"sigma_clip_excl"`` — minimum area outside the exclusion circle in beam areas, below which the
    #: residual image is measured instead; ``None``: a minimum of 100 pixels (below it, the MAD of every pixel).
    rms_min_beams: Optional[float] = None
    #: Best iteration of ``schedule.mode="fixed"`` — ``"dynamic_range"``, ``"peak_snr"`` or ``"snr"``; all are
    #: the peak divided by the RMS (:func:`compute_image_stats`), so they pick the same iteration. Any
    #: other value is refused. With ``mode="data"`` the best stage is the last accepted one.
    quality_metric: str = "dynamic_range"
    #: Handling of an iteration anomaly (e.g. a large dynamic-range drop) — ``"log_only"`` records it in
    #: the justification without changing the pipeline flow.
    on_iter_anomaly: str = "log_only"

    # === Data hygiene ===
    # AJISAI never writes to the input MS (``vis``): every MODEL/CORRECTED column and every relabelling lives in
    # copies under results_dir.
    #: Relabel the J2000 frame code of ALMA data observed before Cycle 3 (ICRS numbers labelled J2000) as
    #: ICRS in a copy (``intermediate/input_icrs.ms``); any other J2000 label is kept, with a warning. The earliest
    #: observation decides for the whole MS, so check a concatenation of different Cycles yourself.
    relabel_j2000_to_icrs: bool = True
    #: Who drives the run — ``"user"`` (standalone) or ``"asebi"`` (a calling pipeline; interactive masking
    #: is then refused).
    caller: str = "user"

    # === Evaluation-only switch ===
    #: How a stage of ``schedule.mode="data"`` is accepted — ``"heldout"`` or ``"same_data_snr"`` (the image
    #: S/N of the data the gains were solved from; biased upwards, for benchmarks only).
    acceptance: str = "heldout"

    # === Misc ===
    #: Print progress to stdout while running.
    verbose: bool = True
    #: Print the AJISAI banner at the start of ``run()``.
    show_banner: bool = True


# ============================================================================
# Pure utility functions (CASA-independent)
# ============================================================================

def load_fits_image(fitsfile: str) -> Dict[str, Any]:
    """Read the first image plane and the geometry of a FITS image.

    Parameters
    ----------
    fitsfile : str
        Path to a FITS image (e.g. exported from CASA with ``exportfits``).

    Returns
    -------
    dict
        Keys:

        - ``data2d``: 2-D array of the primary HDU, the first plane of any
          leading (Stokes, frequency) axes (``data[0]`` is taken until two
          axes remain, whatever their length).
        - ``cdelt_arcsec``: pixel size along x in arcsec (positive).
        - ``bmaj_arcsec``, ``bmin_arcsec``: restoring-beam axes in arcsec, or
          None when the header has neither BMAJ nor BMIN.
        - ``beam_pix``: geometric-mean beam FWHM in pixels, or None.
        - ``crpix``: (x, y) reference pixel, 0-indexed.
        - ``shape``: (ny, nx).
        - ``x_arcsec``, ``y_arcsec``: 1-D offsets in arcsec from the reference
          pixel (x grows to the east, i.e. leftward).
        - ``header``: the primary header.

    Raises
    ------
    KeyError
        The header lacks CDELT1, CDELT2, CRPIX1 or CRPIX2.
    """
    with fits.open(fitsfile) as hdul:
        hdr = hdul[0].header
        data = hdul[0].data
    while data.ndim > 2:
        data = data[0]

    cdelt_x = abs(hdr["CDELT1"]) * 3600.0  # arcsec/pix
    cdelt_y = abs(hdr["CDELT2"]) * 3600.0

    bmaj = hdr.get("BMAJ")
    bmin = hdr.get("BMIN")
    bmaj_as = bmaj * 3600.0 if bmaj is not None else None
    bmin_as = bmin * 3600.0 if bmin is not None else None
    beam_pix = (np.sqrt(bmaj_as * bmin_as) / cdelt_x) if bmaj is not None else None

    nx, ny = data.shape[1], data.shape[0]
    crpix1 = hdr["CRPIX1"] - 1  # FITS is 1-indexed; convert to 0-indexed
    crpix2 = hdr["CRPIX2"] - 1

    # Offset grids (arcsec). RA grows leftward in standard image convention.
    x_arcsec = (np.arange(nx) - crpix1) * (-cdelt_x)
    y_arcsec = (np.arange(ny) - crpix2) * cdelt_y

    return {
        "data2d": data,
        "cdelt_arcsec": cdelt_x,
        "bmaj_arcsec": bmaj_as,
        "bmin_arcsec": bmin_as,
        "beam_pix": beam_pix,
        "crpix": (crpix1, crpix2),
        "shape": data.shape,
        "x_arcsec": x_arcsec,
        "y_arcsec": y_arcsec,
        "header": hdr,
    }


RMS_EXCL_MIN_PIXELS = 100   # sigma_clip_excl needs at least this many pixels outside the exclusion circle


def _clip_correction(sigma: float) -> float:
    """:func:`clipped_std_ratio` of ``sigma``, the factor compute_rms divides its clipped std by; 1.0 (not divided)
    for ``sigma`` <= sqrt(3), where iterative clipping has no fixed point.
    Such low ``rms_sigma`` values are accepted without correction."""
    return clipped_std_ratio(sigma) if float(sigma) > math.sqrt(3.0) else 1.0


def _n_after_clipping(data, sigma: float, maxiters: int) -> int:
    """The number of finite pixels that the clipping of ``sigma_clipped_stats`` keeps (same centre, scale, limits)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AstropyUserWarning)       # the blanked pixels: said by the statistics already
        kept = sigma_clip(data, sigma=sigma, maxiters=maxiters, cenfunc="median", stdfunc="std", masked=False)
    return int(np.isfinite(kept).sum())


def compute_rms(
    fitsfile: str,
    method: str = "sigma_clip_excl",
    exclude_factor: float = 5.0,
    sigma: float = 3.0,
    maxiters: int = 5,
    target_radius_arcsec: Optional[float] = None,
    min_beams: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute off-source RMS noise of a CASA-exported FITS image.

    ``min_beams`` (``sigma_clip_excl`` only; ``AJISAIConfig.rms_min_beams``):
    None keeps the minimum of ``RMS_EXCL_MIN_PIXELS`` pixels outside the exclusion circle (below it, the MAD of
    every finite pixel, which may include the source). A number counts the outside in beam areas
    (1.1331 beam_pix^2) instead: below it the result is NaN with ``below_min_beams`` True, and the caller measures
    the residual image (:class:`AJISAI` does so with :func:`~ajisai.core.residual_image_rms`). Either way the
    justification records ``n_beams_outside`` and ``rms_rel_uncertainty`` = 1 / (2 sqrt(n_beams)) (the noise is
    correlated over a beam: about 2 n_pix / Omega_beam degrees of freedom).

    On a reference FITS image, ``sigma_clip_excl``
    agrees with the annulus method to within 1 percent, while
    requiring no source-dependent ``target_radius`` input.

    Parameters
    ----------
    fitsfile : str
        Path to a CASA-exported FITS image (the first plane is used, as in
        :func:`load_fits_image`).
    method : str, optional
        One of:

        - ``"sigma_clip_excl"`` (default, recommended): sigma-clipping
          after excluding a circle of radius ``exclude_factor * beam``
          about the reference pixel. Robust to bright sources and PB-masked
          regions. Without BMAJ/BMIN in the header it warns and falls back
          to ``"sigma_clip"``.
        - ``"sigma_clip"``: sigma-clipping over the entire image.
        - ``"annulus"``: standard deviation of the finite pixels in an
          annulus about the reference pixel; requires
          ``target_radius_arcsec`` (in the pipeline, set
          ``AJISAIConfig.rms_target_radius_arcsec``).
        - ``"mad"``: median absolute deviation based std.
    exclude_factor : float, optional
        ``"sigma_clip_excl"``: radius of the excluded circle in beams
        (geometric-mean FWHM; default 5).
    sigma : float, optional
        Clipping threshold in standard deviations of ``"sigma_clip_excl"``
        and ``"sigma_clip"`` (default 3).
    maxiters : int, optional
        Maximum number of clipping iterations (default 5).
    target_radius_arcsec : float, optional
        ``"annulus"``: inner radius in arcsec (required); the outer radius is
        0.4 times the image width. With fewer than ``RMS_EXCL_MIN_PIXELS``
        finite pixels in the annulus, the MAD-based std of every finite pixel
        is used. This function checks only that the radius is given;
        :class:`AJISAI` also requires it to be positive.
    min_beams : float, optional
        ``"sigma_clip_excl"``: minimum area outside the exclusion circle in
        beam areas (see above); None (default): a minimum of
        ``RMS_EXCL_MIN_PIXELS`` pixels.

    Notes
    -----
    ``sigma_clip_excl`` and ``sigma_clip`` divide the clipped standard
    deviation by :func:`~ajisai.core.clipped_std_ratio` (0.98485 at 3 sigma), so that the
    rms equals sigma for Gaussian noise, as in :func:`~ajisai.core.residual_rms`.
    The factor is recorded as ``justification["clip_correction"]``. Without it,
    the estimate would be 1.5 % low at 3 sigma. The decisions that use this
    rms compare it with itself (the DR veto, the anomaly flag, the best
    iteration, same_data_snr), so the factor cancels in them. It does change
    the peak SNR that the amplitude stage requires, and the CLEAN threshold
    where this rms stands in for sigma_th (no parallel-hand pair) or sets
    it (threshold_mode="image_rms"). The
    minimum of ``RMS_EXCL_MIN_PIXELS`` (100) pixels outside the exclusion
    circle counts pixels, not beams: the noise is correlated over a beam, so a
    few hundred pixels can hold about one independent sample; ``min_beams``
    sets the minimum in beam areas instead.

    Returns
    -------
    dict
        Keys: ``rms`` (RMS in Jy/beam), ``method``, ``n_kept`` (pixels used
        in the estimate, those left by the clipping), ``n_total_finite`` (finite pixels in the image),
        ``justification`` (structured rationale for the justification log)
        and, only when ``min_beams`` is not reached, ``below_min_beams``
        (True; ``rms`` is then NaN).

    Raises
    ------
    ValueError
        ``method="annulus"`` without ``target_radius_arcsec``, or an unknown
        ``method``.
    """
    img = load_fits_image(fitsfile)
    data = img["data2d"]
    n_finite = int(np.isfinite(data).sum())

    if method == "sigma_clip_excl":
        if img["beam_pix"] is None:
            warnings.warn("No BMAJ/BMIN in FITS header; falling back to sigma_clip without center exclusion")
            return compute_rms(fitsfile, method="sigma_clip", sigma=sigma, maxiters=maxiters)
        cx, cy = img["crpix"]
        ny, nx = data.shape
        yy, xx = np.mgrid[:ny, :nx]
        r_pix = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        mask_off = r_pix > exclude_factor * img["beam_pix"]
        masked = np.where(mask_off, data, np.nan)
        n_outside = int(np.isfinite(masked).sum())
        omega_pix = 1.1331 * float(img["beam_pix"]) ** 2
        n_beams = n_outside / omega_pix if omega_pix > 0 else float("nan")
        beams_rec = {"n_beams_outside": float(n_beams), "min_beams": min_beams,
                     "rms_rel_uncertainty": (1.0 / (2.0 * math.sqrt(n_beams)) if n_beams > 0 else None)}
        if min_beams is not None and not (n_beams >= float(min_beams)):
            return {"rms": float("nan"), "method": method, "n_kept": 0, "n_total_finite": n_finite,
                    "below_min_beams": True,
                    "justification": dict(beams_rec, method="sigma_clip_excl (too few beams outside)",
                                          exclude_factor_beam=exclude_factor, beam_pix=float(img["beam_pix"]),
                                          n_outside_exclusion=n_outside, fallback="residual (by the caller)",
                                          description=(f"the {exclude_factor:.1f} x beam exclusion left {n_beams:.1f} "
                                                       f"beam areas (< {float(min_beams):g}); the residual image is "
                                                       "measured instead"))}
        if n_outside < RMS_EXCL_MIN_PIXELS and min_beams is None:
            # The exclusion circle covers (almost) the whole finite image: a field only a few beams wide, e.g. a
            # 7 m dirty image whose primary beam limits the field to ~5 beams (0 pixels
            # left, sigma_th = nan). Fall back to the robust scatter of every finite pixel and say so.
            info = compute_rms(fitsfile, method="mad")
            info["justification"] = {"method": "mad (fallback from sigma_clip_excl)", "exclude_factor_beam": exclude_factor,
                                     "exclude_radius_pix": float(exclude_factor * img["beam_pix"]),
                                     "beam_pix": float(img["beam_pix"]), "n_outside_exclusion": n_outside,
                                     "min_pixels": RMS_EXCL_MIN_PIXELS,
                                     "description": (f"the {exclude_factor:.1f} x beam exclusion left {n_outside} finite "
                                                     f"pixels (< {RMS_EXCL_MIN_PIXELS}): MAD-based std of all finite "
                                                     "pixels used instead (may include the source)")}
            info["justification"].update(beams_rec, fallback="mad_all")
            info["method"] = method
            info["n_kept"] = n_finite
            return info
        _, _, std = sigma_clipped_stats(
            masked, sigma=sigma, maxiters=maxiters,
            cenfunc="median", stdfunc="std",
        )
        n_kept = _n_after_clipping(masked, sigma, maxiters)
        cc = _clip_correction(sigma)
        return {
            "rms": float(std) / cc,
            "method": method,
            "n_kept": n_kept,
            "n_total_finite": n_finite,
            "justification": {
                "method": "sigma_clip_excl",
                "sigma": sigma,
                "maxiters": maxiters,
                "exclude_factor_beam": exclude_factor,
                "exclude_radius_pix": float(exclude_factor * img["beam_pix"]),
                "beam_pix": float(img["beam_pix"]),
                "clip_correction": cc,
                **beams_rec,
                "fallback": "none",
                "description": (
                    f"{sigma:g}-sigma iterative clipping (astropy.stats.sigma_clipped_stats) "
                    f"after excluding a central circle of radius "
                    f"{exclude_factor:.1f} x beam from the image, the clipped std "
                    f"divided by {cc:.5f} (sigma for Gaussian noise). "
                    f"Validated to agree with annulus method within 1% on "
                    f"a test image."
                ),
            },
        }

    elif method == "sigma_clip":
        _, _, std = sigma_clipped_stats(
            data, sigma=sigma, maxiters=maxiters,
            cenfunc="median", stdfunc="std",
        )
        cc = _clip_correction(sigma)
        return {
            "rms": float(std) / cc,
            "method": method,
            "n_kept": _n_after_clipping(data, sigma, maxiters),
            "n_total_finite": n_finite,
            "justification": {
                "method": "sigma_clip",
                "sigma": sigma,
                "maxiters": maxiters,
                "clip_correction": cc,
                "description": (f"sigma-clipping over the entire image (no center exclusion), the clipped std "
                                f"divided by {cc:.5f} (sigma for Gaussian noise)."),
            },
        }

    elif method == "annulus":
        if target_radius_arcsec is None:
            raise ValueError("method='annulus' requires target_radius_arcsec to be set")
        cx, cy = img["crpix"]
        ny, nx = data.shape
        yy, xx = np.mgrid[:ny, :nx]
        x_as = (xx - cx) * img["cdelt_arcsec"]
        y_as = (yy - cy) * img["cdelt_arcsec"]
        r_as = np.sqrt(x_as ** 2 + y_as ** 2)
        fov_as = nx * img["cdelt_arcsec"]
        mask = (r_as > target_radius_arcsec) & (r_as < 0.4 * fov_as)
        region = data[mask & np.isfinite(data)]
        if region.size < RMS_EXCL_MIN_PIXELS:
            # The annulus is (almost) empty, e.g. target_radius_arcsec >= 0.4 x the field of view: std of nothing is
            # NaN and every threshold after it too. Same policy as sigma_clip_excl: MAD of all finite pixels, said so.
            info = compute_rms(fitsfile, method="mad")
            info["justification"] = {"method": "mad (fallback from annulus)",
                                     "target_radius_arcsec": target_radius_arcsec,
                                     "outer_radius_arcsec": 0.4 * fov_as,
                                     "n_in_annulus": int(region.size), "min_pixels": RMS_EXCL_MIN_PIXELS,
                                     "description": (f"the annulus held {region.size} finite pixels "
                                                     f"(< {RMS_EXCL_MIN_PIXELS}): MAD-based std of all finite "
                                                     "pixels used instead (may include the source)")}
            info["method"] = method
            return info
        return {
            "rms": float(region.std()),
            "method": method,
            "n_kept": int(region.size),
            "n_total_finite": n_finite,
            "justification": {
                "method": "annulus",
                "target_radius_arcsec": target_radius_arcsec,
                "outer_radius_arcsec": 0.4 * fov_as,
                "description": "std of the pixels in an annulus around the phase center (the earlier AJISAI method).",
            },
        }

    elif method == "mad":
        from astropy.stats import mad_std
        return {
            "rms": float(mad_std(data, ignore_nan=True)),
            "method": method,
            "n_kept": n_finite,
            "n_total_finite": n_finite,
            "justification": {"method": "mad", "description": "MAD-based std (robust)."},
        }

    else:
        raise ValueError(f"Unknown RMS method: {method!r}")


def residual_image_rms(data, beam_pix: float, sigma: float = 3.0, maxiters: int = 5,
                       min_beams: float = 10.0) -> Dict[str, Any]:
    """The rms of a residual image over all its finite pixels: ``sigma``-clipped std about the median divided by the
    clipping factor (as :func:`~ajisai.core.compute_rms`), the fallback of ``AJISAIConfig.rms_min_beams`` when the restored image
    leaves fewer beam areas outside its exclusion circle. The residual holds the data
    minus the model, so to first order no source; what the CLEAN left of the emission stays in it. NaN when the
    finite pixels make fewer than ``min_beams`` beam areas. Pure."""
    x = np.asarray(data, dtype=float)
    x = x[np.isfinite(x)]
    omega = 1.1331 * float(beam_pix) ** 2
    n_beams = x.size / omega if omega > 0 else 0.0
    out: Dict[str, Any] = {"n_beams": float(n_beams), "min_beams": float(min_beams), "sigma": sigma}
    if not (n_beams >= float(min_beams)) or x.size < 10:
        out.update(rms=float("nan"), reason=f"the residual holds {n_beams:.1f} beam areas (< {float(min_beams):g})")
        return out
    _, _, std = sigma_clipped_stats(x, sigma=sigma, maxiters=maxiters, cenfunc="median", stdfunc="std")
    cc = _clip_correction(sigma)
    out.update(rms=float(std) / cc, n_kept=_n_after_clipping(x, sigma, maxiters), clip_correction=cc, rel_uncertainty=1.0 / (2.0 * math.sqrt(n_beams)),
               reason="the residual image's clipped rms (all finite pixels)")
    return out


#: Rules for the copy of Stokes I in the difference image that measures the noise (``ImagingConfig.noise_leakage``).
NOISE_LEAKAGE_RULES = ("subtract_i", "none")


#: Pixels with ``|I|`` above this many MAD-based stds of the Stokes I dirty image carry the fit of the copy of I in Q
#: (``leakage_corrected_noise``): there the source dominates, so the noise of I and Q (correlated when the hands'
#: scales or noise differ) has little weight in a_hat.
LEAKAGE_SOURCE_NSIGMA = 5.0
#: Fewer such pixels than this and the copy is not measured (the MAD of the difference image is kept).
LEAKAGE_MIN_FIT_PIX = 50


def leakage_corrected_noise(q, i=None, source_nsigma: float = LEAKAGE_SOURCE_NSIGMA,
                            min_fit_pix: int = LEAKAGE_MIN_FIT_PIX) -> Dict[str, Any]:
    """The thermal noise of a parallel-hand difference image (Stokes Q or V) with its copy of Stokes I removed.

    A difference in the amplitude scales of the two parallel hands (X and Y, or R and L) puts a copy of the Stokes I
    image into ``(XX - YY)/2``: ``Q = a I + n_Q``, and the copy carries the source, its sidelobes and the spread of
    the phase errors over the whole image, so the MAD of Q exceeds the noise (TW Hya, the public demo data:
    a_hat = 0.107, the hands' amplitude ratio about 1.24; MAD of Q 2.33 mJy/beam against 1.41-1.48 from a
    time-differenced copy of the data).

    The copy is measured as ``a_hat = sum(Q I) / sum(I^2)`` over the pixels where the Stokes I dirty image (same grid
    and weighting) exceeds ``source_nsigma`` times its own MAD-based std: there the source dominates, so the noise of
    I and Q, which is correlated when the hands' scales or system temperatures differ, has little weight in a_hat (fitted over
    every pixel, two hands with system temperatures 1.24 apart and no source give a_hat about 0.2 from the noise
    alone). With fewer than ``min_fit_pix`` such pixels the copy is not measured and the MAD of Q is kept
    (``measured`` False; a weak source leaves too little copy to matter).

    The noise is then the MAD-based std of ``d = Q - a_hat I`` over the pixels finite in both, scaled to the noise of
    Stokes I. That scale depends on what the hands' difference is: a difference of the signal only (independent equal
    noise per hand) gives ``d / sqrt(1 + a^2)``; a difference of the hands' gains, which scales their noise too
    (correlation 2a/(1 + a^2) between the noise of I and Q), gives ``d sqrt(1 + a^2)/(1 - a^2)``. The value is the
    larger, the gain form (a higher sigma_th CLEANs less deep), and never above the MAD of Q itself. Both estimates
    are recorded. They hold for these two noise models and are not bounds: another noise ratio of the hands can put
    the true noise outside. Without leakage a_hat is near 0 and the value is the MAD of Q (two observed data sets: a_hat 0.0040 and 0.0084 on 13,748 and 2,032 pixels, -0.039 % and 0.000 %). What this does not remove: a leakage that differs between antennas or
    with time, a difference image made by per-hand flags (rows flagged in one hand only), and polarised emission of
    another shape than I (they stay in the value, as before).

    ``q``: the difference image (2-D, NaN for the pixels without data). ``i``: the Stokes I dirty image on the same
    grid, or None. Returns ``value_jy_beam`` (the value to use), ``applied`` (the copy was removed and lowered the
    value), ``measured`` (a_hat was fitted), ``raw_jy_beam`` (the MAD-based std of every finite pixel of q),
    ``a_hat``, ``explained_fraction`` (the fraction of ``sum(Q^2)`` over the fit pixels that ``a_hat I`` explains,
    ``(sum Q I)^2 / (sum Q^2 sum I^2)``), ``corrected_equal_noise_jy_beam`` and ``corrected_gain_scale_jy_beam``
    (the estimates of the two noise models), ``corrected_jy_beam`` (the gain-scale estimate, at most the raw value; None when
    it cannot be used), ``n_pix`` (pixels finite in both), ``n_fit_pix``, ``source_nsigma`` and ``fallback_reason``
    (why there is no corrected value; None when there is one). Every key
    is present in every case (None when it does not apply). Pure.
    """
    from astropy.stats import mad_std
    qa = np.asarray(q, dtype=float)
    raw = float(mad_std(qa, ignore_nan=True)) if np.isfinite(qa).any() else float("nan")
    out: Dict[str, Any] = {"value_jy_beam": raw, "applied": False, "measured": False, "raw_jy_beam": raw,
                           "a_hat": None, "explained_fraction": None, "corrected_jy_beam": None,
                           "corrected_equal_noise_jy_beam": None, "corrected_gain_scale_jy_beam": None,
                           "n_pix": 0, "n_fit_pix": 0, "source_nsigma": float(source_nsigma), "few_source_pixels": False,
                           "fallback_reason": None}
    if i is None:
        out["fallback_reason"] = "no Stokes I dirty image of the same grid: the MAD of the difference image is used"
        return out
    ia = np.asarray(i, dtype=float)
    if ia.shape != qa.shape:
        out["fallback_reason"] = (f"the Stokes I image ({ia.shape}) is not on the grid of the difference image "
                                  f"({qa.shape}): the MAD of the difference image is used")
        return out
    ok = np.isfinite(qa) & np.isfinite(ia)
    n = int(ok.sum())
    out["n_pix"] = n
    if n == 0:
        out["fallback_reason"] = "no pixel finite in both images: the MAD of the difference image is used"
        return out
    s_i = float(mad_std(ia[ok]))
    fit = ok & (np.abs(ia) > float(source_nsigma) * s_i) if s_i > 0 else np.zeros_like(ok)
    nf = int(fit.sum())
    out["n_fit_pix"] = nf
    if nf < int(min_fit_pix):
        out["fallback_reason"] = (f"{nf} pixels where |I| exceeds {source_nsigma:g} times its MAD-based std "
                                  f"(fewer than {int(min_fit_pix)}): the copy of I cannot be measured apart from "
                                  f"the noise, and the MAD of the difference image is used")
        out["few_source_pixels"] = True
        return out
    sii = float(np.sum(ia[fit] ** 2))
    sqi = float(np.sum(qa[fit] * ia[fit]))
    sqq = float(np.sum(qa[fit] ** 2))
    a = sqi / sii if sii > 0 else float("nan")
    if not (math.isfinite(a) and abs(a) < 1.0):
        out["fallback_reason"] = (f"a_hat = sum(Q I)/sum(I^2) over the {nf} fit pixels is {a!r}, not a finite value "
                                  f"between -1 and 1: the MAD of the difference image is used")
        return out
    d = float(mad_std(qa[ok] - a * ia[ok]))
    eq = d / math.sqrt(1.0 + a * a)
    gs = d * math.sqrt(1.0 + a * a) / (1.0 - a * a)
    out.update(measured=True, a_hat=float(a), explained_fraction=(float(sqi * sqi / (sqq * sii)) if sqq > 0 else None),
               corrected_equal_noise_jy_beam=eq, corrected_gain_scale_jy_beam=gs)
    if not (math.isfinite(gs) and gs > 0):
        out["fallback_reason"] = (f"the corrected value is not positive ({gs!r}): the MAD of the difference image "
                                  f"is used")
        return out
    value = min(raw, gs) if math.isfinite(raw) else gs
    out.update(value_jy_beam=float(value), corrected_jy_beam=float(value), applied=bool(value < raw))
    return out


def compute_image_stats(
    fitsfile: str,
    rms_method: str = "sigma_clip_excl",
    *,
    _peak_context=None,
    **rms_kwargs,
) -> Dict[str, Any]:
    """Peak, off-source RMS, peak/RMS and beam of a FITS image.

    ``snr`` and ``dynamic_range`` are the same quantity, the peak divided by
    the off-source RMS of :func:`compute_rms`; both keys are kept because
    ``AJISAIConfig.quality_metric`` names them ("peak_snr" reads ``snr``).

    Parameters
    ----------
    fitsfile : str
        Path to a CASA-exported FITS image (the first plane is used, as in
        :func:`load_fits_image`).
    rms_method : str, optional
        Estimator of :func:`compute_rms` (default ``"sigma_clip_excl"``).
    **rms_kwargs
        Further keyword arguments of :func:`compute_rms` (``exclude_factor``,
        ``sigma``, ``maxiters``, ``target_radius_arcsec``, ``min_beams``).

    Returns
    -------
    dict
        ``peak_jy_beam`` (largest pixel; NaN is ignored), ``rms_jy_beam``, ``snr`` and
        ``dynamic_range`` (both peak / RMS; NaN unless the RMS is positive),
        ``bmaj_arcsec`` and ``bmin_arcsec`` (None without a beam in the
        header), ``bpa_deg`` (NaN without BPA) and ``rms_info`` (the record
        of :func:`compute_rms`).

    Raises
    ------
    ValueError
        From :func:`compute_rms`: an unknown method, or ``"annulus"`` without
        a radius.
    """
    img = load_fits_image(fitsfile)
    data = img["data2d"]
    peak = float(np.nanmax(data))
    rms_info = compute_rms(fitsfile, method=rms_method, **rms_kwargs)
    rms = rms_info["rms"]
    stats = {
        "peak_jy_beam": peak,
        "rms_jy_beam": rms,
        "snr": peak / rms if rms > 0 else np.nan,
        "dynamic_range": peak / rms if rms > 0 else np.nan,
        "bmaj_arcsec": img["bmaj_arcsec"],
        "bmin_arcsec": img["bmin_arcsec"],
        "bpa_deg": float(img["header"].get("BPA", np.nan)),
        "rms_info": rms_info,
    }
    if _peak_context is not None:
        try:
            from . import peaks
            stats["peak_tracking"] = peaks.track(data, peak, peaks.fits_grid(img), **_peak_context)
        except Exception as ex:
            stats["peak_tracking"] = {"change": "undetermined", "reason": type(ex).__name__}
    return stats


# ============================================================================
# Pure helpers for imaging, self-cal bookkeeping and checks (CASA-independent)
# ============================================================================

# tclean products that carry a Taylor-term suffix (".tt0", ".tt1", ...) when
# deconvolver="mtmfs" (nterms > 1). Others (mask, alpha, alpha.error) do not.
_TAYLOR_PRODUCTS = ("image", "model", "residual", "psf", "sumwt", "pb", "weight")


def _image_name(base, nterms: int = 1, product: str = "image", term: int = 0) -> str:
    """Name of a tclean product for an image base name.

    ``nterms == 1``: ``<base>.<product>`` (``.image``, ``.model``, ...).
    ``nterms > 1`` (mtmfs): ``<base>.<product>.tt<term>`` for the Taylor
    products (image, model, residual, psf, sumwt, pb, weight); the other
    products (``mask``, ``alpha``, ``alpha.error``) never take a suffix.

    Every place that reads an image (statistics, FITS export, model
    prediction, checks) goes through this helper, so that statistics are
    always taken on the Taylor-0 (``tt0``) image.
    """
    base = str(base)
    if int(nterms) > 1 and product in _TAYLOR_PRODUCTS:
        return f"{base}.{product}.tt{int(term)}"
    return f"{base}.{product}"


def _model_images(base, nterms: int = 1) -> List[str]:
    """Model image(s) of a tclean run: one per Taylor term for mtmfs."""
    if int(nterms) > 1:
        return [_image_name(base, nterms, "model", t) for t in range(int(nterms))]
    return [_image_name(base, 1, "model")]


def _deconvolver_kwargs(deconvolver: str, nterms: int, scales) -> Dict[str, Any]:
    """tclean deconvolver/nterms/scales for an ImagingConfig.

    ``nterms > 1`` always selects ``mtmfs``; the multiscale scales are kept
    (``[0]`` when the configured deconvolver is not a multiscale one).
    ``mtmfs`` with ``nterms == 1`` runs as ``multiscale`` with the same
    scales (a single Taylor term for intensity). CASA's mtmfs
    names its products ``.image.tt0``, ``.model.tt0``, ... even for one
    term, while every reader of an nterms = 1 image looks for the names
    without the suffix (:func:`_image_name`): a run with ``mtmfs`` and
    ``nterms = 1`` would stop after its first CLEAN.
    """
    nterms = int(nterms)
    sc = [int(x) for x in scales] if scales else [0]
    if nterms > 1:
        if deconvolver not in ("multiscale", "mtmfs"):
            sc = [0]
        return {"deconvolver": "mtmfs", "nterms": nterms, "scales": sc}
    if deconvolver in ("multiscale", "mtmfs"):
        return {"deconvolver": "multiscale", "scales": sc}
    return {"deconvolver": deconvolver}


def _cell_to_arcsec(cell) -> float:
    """Parse a tclean cell ("0.0062arcsec", "6.2mas", '0.1"', 0.1) to arcsec."""
    if isinstance(cell, (list, tuple)):
        cell = cell[0]
    if isinstance(cell, (int, float)):
        return float(cell)
    m = re.fullmatch(r"\s*([0-9.eE+-]+)\s*(arcsec|\"|mas|arcmin|deg|rad)?\s*", str(cell))
    if not m:
        raise ValueError(f"cannot parse cell {cell!r}; use e.g. '0.0062arcsec' or '6.2mas'")
    value = float(m.group(1))
    unit = m.group(2) or "arcsec"
    factor = {"arcsec": 1.0, '"': 1.0, "mas": 1e-3, "arcmin": 60.0,
              "deg": 3600.0, "rad": 180.0 * 3600.0 / math.pi}[unit]
    return value * factor


def _imsize_list(imsize) -> List[int]:
    """Normalise an imsize (N or (Nx, Ny)) to tclean's [Nx, Ny]."""
    if isinstance(imsize, (int, np.integer)):
        return [int(imsize), int(imsize)]
    vals = [int(x) for x in imsize]
    if len(vals) == 1:
        return [vals[0], vals[0]]
    if len(vals) != 2:
        raise ValueError(f"imsize must be N or (Nx, Ny); got {imsize!r}")
    return vals


def scale_ladder(beam_pix: float, max_scale_pix: float, ratio: float = 3.0) -> List[int]:
    """Multiscale scales ``0, b, ratio*b, ratio^2*b, ...`` not larger than ``max_scale_pix``.

    ``b`` is the beam FWHM in pixels and ``ratio`` must be larger than 1.
    The limit is applied before the scales are rounded to whole pixels.
    Duplicates are removed; 0 (the point component) is always first.
    """
    if not (beam_pix > 0 and math.isfinite(beam_pix)):
        return [0]
    out = [0]
    s = float(beam_pix)
    while s <= max_scale_pix + 1e-9:
        v = int(round(s))
        if v > out[-1]:
            out.append(v)
        s *= ratio
    return out


def _disk_fits(mask, radius_pix: float) -> bool:
    """True if a disk of radius ``radius_pix`` fits entirely inside ``mask``.

    This mirrors CASA's own test (MatrixCleaner "Ignoring scale N since it is
    too large to fit within the mask"): a multiscale component of scale size
    ``s`` pixels has a support of radius ``s``. Computed by an FFT
    correlation of the mask's bounding box with the disk.
    """
    mask = np.asarray(mask, dtype=bool)
    if radius_pix <= 0:
        return bool(mask.any())
    idx = np.argwhere(mask)
    if idx.size == 0:
        return False
    lo = idx.min(axis=0)
    hi = idx.max(axis=0) + 1
    sub = mask[tuple(slice(a, b) for a, b in zip(lo, hi))].astype(float)
    r = int(math.ceil(radius_pix))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (xx ** 2 + yy ** 2) <= radius_pix ** 2
    if disk.shape[0] > sub.shape[0] or disk.shape[1] > sub.shape[1]:
        return False
    shape = [sub.shape[0] + disk.shape[0], sub.shape[1] + disk.shape[1]]
    conv = np.fft.irfft2(np.fft.rfft2(sub, shape) * np.fft.rfft2(disk.astype(float), shape),
                         shape)
    return bool((conv > disk.sum() - 0.5).any())


def multiscale_scales(
    beam_pix: float,
    region_mask=None,
    ratio: float = 3.0,
) -> Tuple[List[int], str]:
    """Scales for multiscale/mtmfs CLEAN from the beam and the mask region.

    With a mask region (the user's CRTF rasterised on the image grid): the
    factor-``ratio`` ladder ``0, b, 3b, 9b, ...`` up to the largest scale
    whose support (radius = scale) fits inside the region, i.e. half the
    region size for a round region. Larger scales would be ignored by CASA
    ("Ignoring scale ... too large to fit within the mask").
    Without a region the ladder ends at ``3b``: ``0, b, 3b`` for the default
    ``ratio`` of 3. ``ratio`` must be larger than 1.

    Returns ``(scales, reason)``.
    """
    b = float(beam_pix)
    if region_mask is None or not np.asarray(region_mask, dtype=bool).any():
        scales = scale_ladder(b, 3.0 * b * (1 + 1e-9), ratio=ratio)
        return scales, (f"[0, 1, 3] x beam (beam = {b:.2f} pix); no mask region to "
                        f"bound larger scales")
    mask = np.asarray(region_mask, dtype=bool)
    # Candidate ladder up to the region's bounding size, then keep those that fit.
    extent = float(max(np.ptp(np.argwhere(mask), axis=0)) + 1)
    candidates = scale_ladder(b, extent, ratio=ratio)
    scales = [0]
    for s in candidates[1:]:
        if _disk_fits(mask, s):
            scales.append(s)
        else:
            break
    return scales, (f"0, b, {ratio:g}b, ... (b = beam = {b:.2f} pix) up to the largest scale "
                    f"whose support fits inside the mask region ({int(mask.sum())} pix, "
                    f"extent {extent:.0f} pix)")


# Rational approximation of the prolate spheroidal function used by CASA's
# multiscale components (MatrixCleaner::spheroidal): numerator p, denominator
# q, for 0 <= nu < 0.75 (column 0) and 0.75 <= nu <= 1 (column 1).
_SPHEROIDAL_P = np.array([[8.203343e-2, 4.028559e-3],
                          [-3.644705e-1, -3.697768e-2],
                          [6.278660e-1, 1.021332e-1],
                          [-5.335581e-1, -1.201436e-1],
                          [2.312756e-1, 6.412774e-2]])
_SPHEROIDAL_Q = np.array([[1.0, 1.0],
                          [8.212018e-1, 9.599102e-1],
                          [2.078043e-1, 2.918724e-1]])


def _casa_spheroidal(nu) -> np.ndarray:
    """CASA's ``MatrixCleaner::spheroidal``: 1 at nu <= 0, 0 at nu >= 1."""
    nu = np.asarray(nu, dtype=float)
    out = np.zeros_like(nu)
    parts = (((nu >= 0.0) & (nu < 0.75), 0.75), ((nu >= 0.75) & (nu < 1.0), 1.0))
    for part, (inside, end) in enumerate(parts):
        d = nu[inside] ** 2 - end ** 2
        top = sum(_SPHEROIDAL_P[k, part] * d ** k for k in range(_SPHEROIDAL_P.shape[0]))
        bot = sum(_SPHEROIDAL_Q[k, part] * d ** k for k in range(_SPHEROIDAL_Q.shape[0]))
        out[inside] = top / bot
    out[nu <= 0.0] = 1.0
    return out


def casa_scale_kernel(scale_pix: float, shape) -> np.ndarray:
    """CASA's multiscale component of size ``scale_pix`` on a grid of ``shape``.

    Mirrors ``MatrixCleaner::makeScale``: ``(1 - r^2) x spheroidal(r)`` with
    ``r`` = distance / scale (support radius = scale), centred on pixel
    ``(n0 // 2, n1 // 2)`` and normalised to unit sum; scale 0 is a single
    pixel.
    """
    n0, n1 = (int(x) for x in shape)
    out = np.zeros((n0, n1))
    c0, c1 = n0 // 2, n1 // 2
    s = float(scale_pix)
    if s <= 0.0:
        out[c0, c1] = 1.0
        return out
    r = int(math.ceil(s))
    i0, i1 = max(0, c0 - r), min(n0, c0 + r + 1)
    j0, j1 = max(0, c1 - r), min(n1, c1 + r + 1)
    ii, jj = np.mgrid[i0:i1, j0:j1]
    rad2 = ((ii - c0) / s) ** 2 + ((jj - c1) / s) ** 2
    inside = rad2 < 1.0
    out[i0:i1, j0:j1] = np.where(inside, (1.0 - rad2) * _casa_spheroidal(np.sqrt(rad2)), 0.0)
    return out / out.sum()


def scale_psf_response(psf, scales) -> List[Dict[str, Any]]:
    """The scale-PSF of each multiscale component, as CASA's minor cycle computes it.

    ``psf`` is the PSF plane of the run (peak 1). The scale-PSF is the PSF
    convolved twice with the component (CASA's ``MatrixCleaner::makePsfScales``:
    FFT(psf) x FFT(scale)^2, a circular convolution on the image grid): the
    response of the scale-smoothed residual to a component of that scale.
    For each scale: ``centre``, its value at the PSF peak, i.e. the component's
    own position (= sum over the samples of w ``|FT(scale)|^2`` / sum w: the part
    of the scale's power that the uv coverage samples; the diagonal of the
    Hessian that CASA's mtmfs logs); ``max_abs``, the value of largest
    magnitude anywhere, with its sign, and its pixel ``max_abs_at``;
    ``ok``: the scale-PSF has its largest magnitude at the centre.

    A scale is not ``ok`` when its central response falls below the smoothed
    sidelobes of the PSF, as can happen for a scale larger than the baselines
    measure. An ``ok`` scale is not proven to be well measured.
    CASA normalises each scale by ``max_abs`` and its ``MatrixCleaner::clean``
    refuses to start when ``max_abs`` of any scale is negative ("As Peak of
    PSF is negative, you should setscales again with a smaller scale size"):
    tclean then ends with no CLEAN component at all. When ``max_abs`` is
    positive but away from the centre, CASA runs but normalises the scale by
    a sidelobe, not by the component's own response. Which of the two
    happens depends on the sign of the largest sidelobe; ``ok`` covers both.
    """
    psf = np.asarray(psf, dtype=float)
    while psf.ndim > 2:
        psf = psf[..., 0]
    c = np.unravel_index(int(np.argmax(psf)), psf.shape)
    psf_ft = None
    out: List[Dict[str, Any]] = []
    for s in scales:
        if float(s) <= 0.0:
            conv = psf
        else:
            if psf_ft is None:
                psf_ft = np.fft.rfft2(psf)
            kernel_ft = np.fft.rfft2(np.fft.ifftshift(casa_scale_kernel(s, psf.shape)))
            conv = np.fft.irfft2(psf_ft * kernel_ft * kernel_ft, psf.shape)
        mag = np.abs(conv)
        k = np.unravel_index(int(np.argmax(mag)), conv.shape)
        centre = float(conv[c])
        out.append({"scale": int(s), "centre": centre, "max_abs": float(conv[k]),
                    "max_abs_at": [int(k[0]), int(k[1])],
                    "ok": bool(centre > 0.0 and centre >= float(mag[k]) * (1.0 - 1e-9))})
    return out


def psf_supported_scales(psf, scales) -> Tuple[List[int], List[Dict[str, Any]]]:
    """Scales whose scale-PSF peaks at the component's own position (:func:`scale_psf_response`).

    Returns ``(kept, response)``; scale 0 is always kept.
    """
    response = scale_psf_response(psf, scales)
    kept = [int(r["scale"]) for r in response if r["ok"] or int(r["scale"]) == 0]
    return kept, response


# CASA Stokes codes of the correlation products (casacore Stokes enum).
_CORR_RR, _CORR_LL = 5, 8
_CORR_XX, _CORR_YY = 9, 12


def _noise_stokes(corr_types_per_pol) -> Optional[str]:
    """Stokes parameter whose image is signal-free noise, or None.

    ``(XX - YY)/2`` is Stokes Q for linear feeds, ``(RR - LL)/2`` Stokes V for
    circular feeds; both have the same thermal noise as Stokes I and (to the
    level of the source polarisation) no signal. Every polarisation setup
    of the MS must contain the parallel-hand pair.
    """
    setups = [set(int(c) for c in np.asarray(ct).ravel()) for ct in corr_types_per_pol]
    if not setups:
        return None
    if all({_CORR_XX, _CORR_YY} <= s for s in setups):
        return "Q"
    if all({_CORR_RR, _CORR_LL} <= s for s in setups):
        return "V"
    return None


def solint_seconds(solint: str, int_time_s: Optional[float] = None) -> Optional[float]:
    """Solution interval in seconds from a resolved CASA solint string.

    ``"inf"`` -> None (one solution per scan, or per observation with
    ``combine='scan'``); ``"int"`` -> the integration time; ``"36.300s"``,
    ``"1.5min"``, ``"0.5h"``, ``"60"`` -> seconds.
    """
    s = str(solint).strip().lower()
    if s == "inf":
        return None
    if s == "int":
        return float(int_time_s) if int_time_s is not None else None
    m = re.fullmatch(r"([0-9.]+(?:e[+-]?[0-9]+)?)\s*(s|sec|min|m|h)?", s)
    if not m:
        raise ValueError(f"cannot convert solint {solint!r} to seconds")
    value = float(m.group(1))
    unit = m.group(2) or "s"
    return value * {"s": 1.0, "sec": 1.0, "min": 60.0, "m": 60.0, "h": 3600.0}[unit]


def placeholder_rows(flags, snr=None, cparam=None) -> np.ndarray:
    """Rows of a gain table that gaincal wrote for an antenna without data in that interval: every entry flagged,
    SNR 0 and the gain exactly 1. In a concatenation of execution blocks with different antennas and spw ids most
    rows of a table are such placeholders (the example observation 12 m concat: 17718 of 21930 rows), and they are not lost
    solutions. Without SNR (older callers) no row is a placeholder."""
    f = np.asarray(flags, dtype=bool)
    if not f.size or snr is None:
        return np.zeros(f.shape[-1] if f.ndim else 0, bool)
    allf = f.reshape(-1, f.shape[-1]).all(axis=0)
    zero = (np.asarray(snr).reshape(-1, f.shape[-1]) == 0).all(axis=0)
    if cparam is None:
        return allf & zero
    unit = (np.abs(np.asarray(cparam).reshape(-1, f.shape[-1]) - 1.0) < 1e-12).all(axis=0)
    return allf & zero & unit


def flagged_solution_fractions(obs_ids, spw_ids, flags, snr=None, cparam=None) -> List[Dict[str, Any]]:
    """Fraction of flagged gain solutions per (observation, spw).

    ``flags`` is the caltable FLAG column (npol, nchan, nrow); a solution
    (row) counts as flagged when all its entries are flagged (e.g. below
    ``minsnr``). With ``snr`` (and ``cparam``) the placeholder rows of
    antennas without data (:func:`placeholder_rows`) are not solutions: they
    are counted apart (``n_no_data``) and left out of the fraction
    (with them, the fraction of a 13-EB concatenation read 83 % instead of 2 %).
    """
    obs = np.asarray(obs_ids).ravel()
    spw = np.asarray(spw_ids).ravel()
    f = np.asarray(flags, dtype=bool)
    row_flagged = f.reshape(-1, f.shape[-1]).all(axis=0) if f.size else np.zeros(0, bool)
    empty = placeholder_rows(f, snr, cparam) if f.size else np.zeros(0, bool)
    out = []
    for o, w in sorted(set(zip(obs.tolist(), spw.tolist()))):
        sel = (obs == o) & (spw == w)
        nd = int((sel & empty).sum())
        real = sel & ~empty
        n = int(real.sum())
        k = int(row_flagged[real].sum())
        out.append({"observation": int(o), "spw": int(w), "n_solutions": n,
                    "n_flagged": k, "fraction": (k / n) if n else None, "n_no_data": nd})
    return out


def _gain_diagnostics(table, maps, history, build_index=True):
    """Read the final flags after all edits, including any change of window labels."""
    tb = casatools.table()
    tb.open(str(table), nomodify=True)
    try:
        cols = tb.colnames()
        n = tb.nrows()
        for c in ("FLAG", "SNR", "CPARAM"):
            if (c == "FLAG" or c in cols) and not _array_cells_uniform(tb, c, n):
                raise ValueError(f"{table}: the {c} cells differ in shape or are undefined")
        flags = tb.getcol("FLAG")
        if history is None:
            # A fixed step applies the solve without further gates.
            history = FlagHistory()
            history.snapshot("solve", flags)
        else:
            # A merge can restore a flagged row or introduce a new flag.
            history.snapshot("other", flags)
        empty = placeholder_rows(flags, tb.getcol("SNR") if "SNR" in cols else None,
                                 tb.getcol("CPARAM") if "CPARAM" in cols else None)
        reasons = dict(table=str(table), **flag_reasons(history, flags, empty))
        if not build_index:
            return reasons, None
        index = GainIndex(tb.getcol("TIME"), tb.getcol("OBSERVATION_ID"), tb.getcol("SPECTRAL_WINDOW_ID"),
                          tb.getcol("ANTENNA1"), flags, maps=maps)
        return reasons, index
    finally:
        tb.close()


def _stage_diagnostics(selection, vis, field, tables, interp, histories, expanded=None, summary=None):
    """Measure just the tables about to be applied, using the input weights."""
    reasons, indices = [], []
    selection.update(flag_reasons=reasons, correction_reach=None)
    for table, maps in tables:
        try:
            history = histories.get(table)
            before = None
            if expanded and table in expanded:
                source = expanded[table]
                before, _ = _gain_diagnostics(table, maps, history, build_index=False)
                table, maps = source["table"], None
                history.reorder(source["rows"])
            record, index = _gain_diagnostics(table, maps, history)
            if before is not None:
                record["before_expansion"] = before
            reasons.append(record)
            indices.append(index)
        except Exception as exc:
            reasons.append({"table": str(table), "error": type(exc).__name__})
    if len(indices) != len(tables):
        selection["correction_reach"] = {"error": "Incomplete gain tables"}
        return
    try:
        leave = [(d["observation"], w) for d in selection.get("missing_observations", []) for w in d["spws"]]
        if getattr(summary, "interval", None) is not None and getattr(summary, "w", None) is not None:
            reach = correction_reach(indices, interp, summary=summary, leave=leave)
        else:
            reach = correction_reach(indices, interp, lambda: visibility_weight_blocks(str(vis), field), leave=leave)
        selection["correction_reach"] = reach
    except Exception as exc:
        # A missing measurement must never decide whether to apply a table.
        selection["correction_reach"] = {"error": type(exc).__name__}


#: Keys of the per-stage solve record (``AJISAI.stages[i]["solve"]``); a stable interface for callers that
#: re-use the solutions (e.g. to re-solve or re-apply a stage on other channels).
SOLVE_INFO_KEYS = (
    "table", "solint", "solint_s", "combine", "refant", "field", "calmode", "gaintype",
    "minsnr", "minblperant", "solnorm", "applycal", "model_image", "model_nterms",
    "model_reffreq_hz", "solved_on", "stage_ms", "n_solutions",
    "flagged_solution_fraction", "refant_id", "gaincal_refant",
)


def build_solve_info(
    *,
    table: str,
    solint: str,
    solint_s: Optional[float],
    combine: str,
    refant: str,
    calmode: str,
    gaintype: str,
    minsnr: float,
    minblperant: int,
    solnorm: bool,
    interp: str,
    applymode: str,
    calwt: bool,
    spwmap,
    model_image,
    model_nterms: int,
    model_reffreq_hz: Optional[float],
    solved_on: str,
    stage_ms: Optional[str],
    n_solutions: int,
    flagged_solution_fraction: List[Dict[str, Any]],
    field: str = "",
    spwmap_per_observation: Optional[Dict[int, Sequence[int]]] = None,
    refant_id: Optional[int] = None,
    antenna_names: Sequence[str] = (),
) -> Dict[str, Any]:
    """Per-stage record of how the gain table was solved and applied.

    Enough to re-solve the same stage later (same solint, combine, refant,
    field, model) and to re-apply the table elsewhere (interp, applymode,
    spwmap). ``field`` is the gaincal field selection ("" = all fields).
    ``spwmap_per_observation`` (combined spws):
    the map of each observation from the table's spw labels; ``spwmap`` is
    then the one map for all observations, or [] when the table needs one
    applycal per observation.
    """
    info = {
        "table": str(table),
        "solint": str(solint),
        "solint_s": solint_s,
        "combine": combine,
        "refant": refant,
        "field": str(field),
        "calmode": calmode,
        "gaintype": gaintype,
        "minsnr": float(minsnr),
        "minblperant": int(minblperant),
        "solnorm": bool(solnorm),
        "applycal": {
            "interp": interp,
            "applymode": applymode,
            "calwt": bool(calwt),
            "spwmap": [int(x) for x in spwmap] if spwmap else [],
        },
        "model_image": [str(m) for m in model_image] if isinstance(model_image, (list, tuple))
        else [str(model_image)],
        "model_nterms": int(model_nterms),
        "model_reffreq_hz": model_reffreq_hz,
        "solved_on": str(solved_on),
        "stage_ms": str(stage_ms) if stage_ms is not None else None,
        "n_solutions": int(n_solutions),
        "flagged_solution_fraction": flagged_solution_fraction,
    }
    if refant_id is not None:
        info.update(refant_id=int(refant_id), gaincal_refant=_solint.gaincal_refant(refant, refant_id, antenna_names))
    if spwmap_per_observation is not None:
        info["applycal"]["spwmap_per_observation"] = {
            str(int(o)): [int(x) for x in m] for o, m in sorted(spwmap_per_observation.items())}
    return info


# Largest offset between the image's spectral frame (LSRK) and the data's
# (TOPO) as a fraction of frequency: 60 km/s (Earth's orbit + rotation + the
# Sun's motion are < 50 km/s).
_DOPPLER_TOLERANCE = 2.0e-4


def spectral_cover_increment(ref_hz: float, inc_hz: float, lo_hz: float, hi_hz: float,
                             rtol: float = _DOPPLER_TOLERANCE) -> Optional[float]:
    """Spectral increment, centred on ``ref_hz``, that covers the data's channel edges.

    tclean sets an mfs image's frequency range from the data, and with a
    descending spw (negative channel width) at an edge of the band it was found
    to drop the outermost channel (one execution block: range from 219.5245 GHz,
    data from 219.5046 GHz); ``ft`` then writes no model into that channel.
    Returns the increment (sign of ``inc_hz``) whose range ``ref +- |inc|/2``
    covers ``[lo (1 - rtol), hi (1 + rtol)]``, the data's TOPO edges widened by
    the largest LSRK/TOPO offset, or None when the axis already covers it.
    Widening the axis does not change the predicted values: the model is the
    same at every frequency for nterms = 1, and the Taylor terms are evaluated
    about the reference frequency given to ``ft``.
    """
    lo_m = float(lo_hz) * (1.0 - rtol)
    hi_m = float(hi_hz) * (1.0 + rtol)
    half = 0.5 * abs(float(inc_hz))
    ref = float(ref_hz)
    if ref - half <= lo_m and ref + half >= hi_m:
        return None
    need = 2.0 * max(ref - lo_m, hi_m - ref)
    return math.copysign(need, float(inc_hz) if float(inc_hz) != 0.0 else 1.0)


def axis_problems(ref_freq_hz: float, width_hz: float, data_fmin_hz: Optional[float],
                  data_fmax_hz: Optional[float], tolerance: float = _DOPPLER_TOLERANCE, *,
                  reffreq_hz: Optional[float] = None, exact: bool = False) -> List[str]:
    """Problems of an MFS image's frequency axis against the data's channel edges ([] if consistent).

    Always: the axis is finite and positive and its single channel
    ``[ref - |width|/2, ref + |width|/2]`` covers the data's range within the
    LSRK/TOPO tolerance (``tolerance`` x the highest frequency). ``exact`` adds
    what tclean writes: without reffreq the axis is the data's range (its
    centre and width; two-sided, so a drop at either edge shows), with
    reffreq it is ``reffreq +- max|edge - reffreq|`` (only the edge far from
    reffreq can show: the data 216-234 GHz imaged from the 233 GHz spw alone
    with reffreq 218 GHz has the axis of the whole band).
    The exact test also rejects the invalid axes that CASA 6.5.1 on macOS
    writes for spws of unequal channel counts (crval 62 GHz, width 343 GHz,
    which covers everything).
    """
    problems: List[str] = []
    if not (np.isfinite(ref_freq_hz) and ref_freq_hz > 0):
        problems.append(f"reference frequency is not finite/positive ({ref_freq_hz!r})")
    if not (np.isfinite(width_hz) and width_hz != 0):
        problems.append(f"frequency width is not finite/non-zero ({width_hz!r})")
    if problems or data_fmin_hz is None or data_fmax_hz is None:
        return problems
    half = abs(width_hz) / 2.0
    lo, hi = ref_freq_hz - half, ref_freq_hz + half
    tol = tolerance * data_fmax_hz
    if lo > data_fmin_hz + tol or hi < data_fmax_hz - tol:
        problems.append(
            f"image band {lo / 1e9:.6f}-{hi / 1e9:.6f} GHz does not cover the data "
            f"{data_fmin_hz / 1e9:.6f}-{data_fmax_hz / 1e9:.6f} GHz (channels dropped)")
    if not exact:
        return problems
    w = abs(width_hz)
    if reffreq_hz:
        want = 2.0 * max(abs(data_fmin_hz - reffreq_hz), abs(data_fmax_hz - reffreq_hz))
        if abs(ref_freq_hz - reffreq_hz) > tol or abs(w - want) > 2.0 * tol:
            problems.append(
                f"image axis {ref_freq_hz / 1e9:.6f} GHz, width {w / 1e9:.6f} GHz is not reffreq "
                f"{reffreq_hz / 1e9:.6f} GHz +- max|data edge - reffreq| (width {want / 1e9:.6f} GHz): "
                f"tclean's frequency range is wrong")
    elif (abs(ref_freq_hz - 0.5 * (data_fmin_hz + data_fmax_hz)) > tol
          or abs(w - (data_fmax_hz - data_fmin_hz)) > 2.0 * tol):
        problems.append(
            f"image band {lo / 1e9:.6f}-{hi / 1e9:.6f} GHz of an image made without reffreq is not "
            f"the data's {data_fmin_hz / 1e9:.6f}-{data_fmax_hz / 1e9:.6f} GHz: tclean's frequency "
            f"range is wrong (channels dropped, or a meaningless axis)")
    return problems


def imaging_consistency_problems(
    ref_freq_hz: float,
    width_hz: float,
    sumwt: float,
    data_fmin_hz: Optional[float],
    data_fmax_hz: Optional[float],
    tolerance: float = _DOPPLER_TOLERANCE,
    *,
    reffreq_hz: Optional[float] = None,
    exact_axis: bool = False,
    expected_sumwt: Optional[float] = None,
) -> List[str]:
    """Problems with an MFS image made by tclean ([] if consistent).

    Check the frequency axis with :func:`axis_problems` using ``exact_axis`` and the
    reffreq given to tclean, if any. Also require ``sumwt > 0`` (some data were gridded)
    and, for a natural-weighted Stokes I image, equality with ``expected_sumwt``
    (see :func:`sumwt_problems`).
    """
    return (axis_problems(ref_freq_hz, width_hz, data_fmin_hz, data_fmax_hz, tolerance,
                          reffreq_hz=reffreq_hz, exact=exact_axis)
            + sumwt_problems(sumwt, expected_sumwt))


#: ``|sumwt / expected - 1|`` allowed for a natural-weighted Stokes I image: measured < 1e-8 (CASA 6.5.1, in the
#: test suite); one channel of four 128-channel spws is 2e-3.
SUMWT_RTOL = 1.0e-5


def sumwt_problems(sumwt: float, expected: Optional[float] = None,
                   rtol: float = SUMWT_RTOL) -> List[str]:
    """``sumwt > 0`` and, given ``expected``, equal to the data's Stokes I weight sum ([] if so).

    ``expected`` is
    ``ajisai.ms_utils.stokes_i_weight_sum`` for a natural-weighted Stokes I
    image (Briggs and uniform weighting or a uv taper have no such relation):
    a tclean that gridded only part of the channels (CASA 6.5/6.7 with spws of
    different channel counts) has a smaller sumwt, also when an off-centre
    reffreq makes the image's axis cover the whole band.
    """
    if not (np.isfinite(sumwt) and sumwt > 0):
        return [f"sumwt is not positive ({sumwt!r}): no data were gridded"]
    if expected is None:
        return []
    if not (np.isfinite(expected) and expected > 0):
        return [f"the data hold no unflagged Stokes I weight (expected sumwt {expected!r}) but "
                f"tclean gridded {sumwt:.6g}"]
    ratio = float(sumwt) / float(expected)
    if abs(ratio - 1.0) > rtol:
        what = ("weight is missing: channels or rows of the MS were not gridded" if ratio < 1.0
                else "more weight than the MS holds")
        return [f"sumwt {sumwt:.8g} is {ratio:.6f} x the data's Stokes I weight sum {expected:.8g}: "
                f"{what} (tolerance {rtol:g})"]
    return []


def model_zero_channels(absmax_by_chan, n_unflagged_by_chan) -> List[int]:
    """Channels with unflagged data whose MODEL is zero (or not finite) everywhere.

    After ``ft`` (or a tclean model prediction) every unflagged channel must
    carry a non-zero model, otherwise it would be dropped from the gain solve.
    Causes are an empty model, a channel outside the model's band, or a model
    that is zero at every observed UV point.
    """
    a = np.asarray(absmax_by_chan, dtype=float)
    n = np.asarray(n_unflagged_by_chan)
    bad = (n > 0) & ~(np.isfinite(a) & (a > 0))
    return [int(i) for i in np.flatnonzero(bad)]


def empty_model_problem(models, residual, mask, threshold_jy: float,
                        scales=None, casa_log: Optional[str] = None) -> Optional[str]:
    """Why a CLEAN left no component; None when the model is not empty.

    ``models`` are the model planes (one per Taylor term), ``residual`` the
    residual (tt0) plane and ``mask`` the CLEAN mask plane (None: the whole
    image). With the residual peak inside the mask above the threshold the
    minor cycle did not run; otherwise the mask holds no emission above the
    threshold.
    """
    for m in models:
        m = np.asarray(m, dtype=float)
        if np.any(np.isfinite(m) & (m != 0.0)):
            return None
    res = np.abs(np.asarray(residual, dtype=float))
    if mask is None:
        inside, where = np.isfinite(res), "the image"
    else:
        inside, where = (np.asarray(mask, dtype=float) > 0.5) & np.isfinite(res), "the mask"
    if not inside.any():
        return f"the CLEAN model is empty and {where} has no pixel to CLEAN"
    peak = float(res[inside].max())
    thr = float(threshold_jy)
    if peak > thr:
        log = f" ({casa_log})" if casa_log else ""
        return (f"the CLEAN model is empty although the residual peak inside {where} "
                f"({peak * 1e3:.4g} mJy/beam) is {peak / thr:.1f} x the threshold "
                f"({thr * 1e6:.4g} uJy): the minor cycle did not run. See the CASA log{log} "
                f"of this tclean, e.g. MatrixCleaner 'As Peak of PSF is negative' for a "
                f"multiscale scale the uv coverage cannot see (scales {list(scales or [])})")
    return (f"the CLEAN model is empty: the residual peak inside {where} ({peak * 1e6:.4g} uJy/beam) "
            f"is not above the threshold ({thr * 1e6:.4g} uJy); there is no emission to "
            f"self-calibrate on")


def psf_volume_within(psf, radius_pix: float) -> float:
    """Sum of the PSF (peak normalised to 1) within ``radius_pix`` of its peak.

    The dirty-beam volume in pixels of a circular aperture centred on the
    source; ``aperture_flux_terms`` sums the PSF over the aperture's own
    shape instead.
    """
    p = np.asarray(psf, dtype=float)
    p = np.where(np.isfinite(p), p, 0.0)
    peak_idx = np.unravel_index(int(np.argmax(p)), p.shape)
    peak = p[peak_idx]
    if not peak > 0:
        raise ValueError("PSF has no positive peak")
    grids = np.indices(p.shape)
    r2 = sum((g - c) ** 2 for g, c in zip(grids, peak_idx))
    return float(p[r2 <= radius_pix ** 2].sum() / peak)


def clipped_std_ratio(nsigma: float = 3.0) -> float:
    """std of Gaussian noise after iterative ``nsigma`` clipping, over sigma.

    The fixed point ``c = sqrt(1 - 2 k phi(k) / erf(k / sqrt 2))`` with
    ``k = nsigma c`` (the clip sits at ``nsigma`` times the clipped std):
    0.98485 for 3 sigma (60 x 1e6 normal pixels clipped as in
    :func:`residual_rms`: 0.98483 +- 0.00009). Needs ``nsigma > sqrt(3)``.
    :func:`compute_rms` divides its clipped std by this factor.
    """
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


def residual_rms(residual, exclude=None, nsigma: float = 3.0, maxiter: int = 10) -> float:
    """rms of a residual image: iterative ``nsigma``-clipped standard deviation about the median,
    divided by :func:`clipped_std_ratio` so that it equals sigma for Gaussian noise.

    The finite pixels not in ``exclude`` (the aperture) are used; with fewer
    than 10 of them, the standard deviation of the whole image (not clipped,
    not divided) is used. This can be biased high by a source in the aperture.
    For the aperture flux uncertainty, this fallback is used only when the noise autocorrelation cannot be measured.
    Clipping at 3 sigma also removes noise in the tails. The clipped standard deviation alone converges to
    0.98485 sigma, which would underestimate both the noise and the corresponding sigma_F by 1.5 %.
    """
    x = np.asarray(residual, dtype=float)
    m = np.isfinite(x)
    if exclude is not None:
        m &= ~np.asarray(exclude, dtype=bool)
    if int(m.sum()) < 10:
        return float(np.nanstd(x))
    x = x[m]
    for _ in range(int(maxiter)):
        med = np.median(x)
        sd = x.std()
        keep = np.abs(x - med) <= nsigma * sd
        if keep.all():
            break
        x = x[keep]
    return float(x.std()) / clipped_std_ratio(nsigma)


def no_data_to_nan(pixels, good) -> np.ndarray:
    """Pixels outside a CASA image's pixel mask (``good`` False) that hold exactly 0 carry no data: NaN.

    The mosaic gridder cuts its normalisation where the primary beam falls
    below pblimit: the residual is 0 and masked there. Counted as pixels,
    those zeros pull the residual rms of the flux bookkeeping (:func:`residual_rms`) far below the noise (0.63 of
    it with 44 % zeros, 0.19 with 60 %), and sigma_F with it. The standard
    gridder masks the same region but keeps the values: masked pixels that
    are not exactly 0 are kept. ``good`` of another shape leaves the pixels
    as they are.
    """
    a = np.array(pixels, dtype=float, copy=True)
    g = np.asarray(good, dtype=bool)
    if g.shape != a.shape:
        return a
    a[~g & (a == 0.0)] = np.nan
    return a


def beam_area_pix(bmaj: float, bmin: float, cell: float) -> float:
    """Volume of a Gaussian beam in pixels, ``pi bmaj bmin / (4 ln 2) / cell^2`` (any one unit)."""
    return math.pi * float(bmaj) * float(bmin) / (4.0 * math.log(2.0)) / float(cell) ** 2


def aperture_sigma_f(sigma: float, n_pix: float, beam_pix: float, omega_r_pix: float) -> float:
    """``sigma_F = sigma sqrt(N_pix min(N_pix, Omega_beam)) / Omega_R``: the noise of ``F_unc``.

    A sum of ``N_pix`` residual
    pixels with noise ``sigma`` (Jy/beam) correlated over one beam
    (``Omega_beam`` pixels) has rms ``sigma sqrt(N_pix Omega_beam)``, and
    ``F_unc`` divides that sum by ``Omega_R``. For one aperture: 40.89 uJy, 1 690 757 pixels, 175.6, 458.6 -> 1.54 mJy (the
    previous ``sigma sqrt(N_pix / Omega_R)`` gave 2.48 mJy). An aperture
    smaller than a beam (``N_pix < Omega_beam``) sums fully correlated
    noise, ``sigma N_pix``: a one-pixel part of a CLEAN mask adds
    ``sigma / Omega_R``, not ``sigma sqrt(Omega_beam) / Omega_R``. The
    smaller of the two is exact in both limits and at most sqrt 2 high in
    between. :func:`aperture_flux_terms` adds the parts' sigma_F in
    quadrature.
    """
    n = float(n_pix)
    return float(sigma) * math.sqrt(n * min(n, float(beam_pix))) / float(omega_r_pix)


# A part of the CLEAN mask is measured only when the dirty beam summed over it exceeds this fraction of a CLEAN
# beam of the same volume summed over it (asebi.config.APERTURE_OMEGA_R_MIN_FRAC).
APERTURE_OMEGA_R_MIN_FRAC = 0.5
# Estimate sigma_F from the residual's noise autocorrelation (asebi.config.APERTURE_NOISE_*).
# Grow the CLEAN mask by 3 beam FWHMs before
# the noise is measured, a lag needs 10 beam volumes of pixel pairs, a warning when 5 % of the pair weight is unmeasured
APERTURE_NOISE_GUARD_FWHM = 3.0
APERTURE_NOISE_MIN_PAIR_BEAMS = 10.0
APERTURE_NOISE_UNMEASURED_WARN = 0.05


def _fast_len(n: int) -> int:
    """The smallest 2^a 3^b 5^c >= n (an FFT length numpy transforms fast; as ``asebi.imaging._fast_len``)."""
    n = max(int(n), 1)
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            q = p35
            while q < n:
                q *= 2
            best = min(best, q)
            p35 *= 3
        p5 *= 5
    return best


def _grow_square(mask, g: int) -> np.ndarray:
    """``mask`` grown by ``g`` pixels: every pixel within ``g`` of a mask pixel along y and along x (a square)."""
    out = np.asarray(mask, bool)
    if g <= 0:
        return out.copy()
    for axis in (0, 1):
        n = out.shape[axis]
        c = np.cumsum(out, axis=axis, dtype=np.int64)
        c = np.concatenate([np.zeros_like(np.take(c, [0], axis=axis)), c], axis=axis)   # c[i] = sum of [0, i)
        i = np.arange(n)
        out = (np.take(c, np.minimum(i + g + 1, n), axis=axis) - np.take(c, np.maximum(i - g, 0), axis=axis)) > 0
    return out


def _lag_sum(C: np.ndarray, ys: np.ndarray, xs: np.ndarray, wts: np.ndarray) -> Tuple[float, float]:
    """sum over the lags of C(lag) A(lag), A the autocorrelation of the weights ``wts`` on the pixels (ys, xs) (an
    FFT of the pixels' own extent; C indexed by lag modulo its shape, NaN where not measured, taken as 0), and the
    fraction of sum |A| on the lags where C is not measured (as ``asebi.imaging._lag_sum``)."""
    fy, fx = C.shape
    oy, ox = int(ys.min()), int(xs.min())
    ey, ex = int(ys.max()) - oy + 1, int(xs.max()) - ox + 1
    gy, gx = _fast_len(2 * ey - 1), _fast_len(2 * ex - 1)
    w = np.zeros((gy, gx))
    w[ys - oy, xs - ox] = wts
    F = np.fft.rfft2(w)
    A = np.fft.irfft2(F.real ** 2 + F.imag ** 2, (gy, gx))
    dy, dx = np.arange(-(ey - 1), ey), np.arange(-(ex - 1), ex)
    A = A[np.ix_(dy % gy, dx % gx)]
    Cs = C[np.ix_(dy % fy, dx % fx)]
    bad = ~np.isfinite(Cs)
    tot = float(np.sum(np.abs(A)))
    return float(np.sum(np.where(bad, 0.0, Cs) * A)), (float(np.sum(np.abs(A[bad]))) / tot if tot > 0 else 0.0)


def aperture_noise_sigma(residual, aperture, pixsets, omega_r, beam_pix: float) -> Dict[str, Any]:
    """``sigma_F`` from the residual's own noise autocorrelation.

    ``residual`` [y, x] (Jy/beam; NaN or exactly 0 = no data), ``aperture`` the whole CLEAN mask [y, x] (every
    part), ``pixsets`` the (ys, xs) of the measured parts with their ``omega_r`` (Omega_R,k), ``beam_pix`` the
    CLEAN-beam volume (pixels). The noise autocorrelation ``C(lag) = sum r(x) r(x + lag) / n(lag)`` is taken over
    the residual pixels with data outside the mask grown by ``APERTURE_NOISE_GUARD_FWHM`` (3) beam FWHMs (square
    steps; the geometric-mean FWHM), over the whole image (a box near the mask was biased low and scattered 2-4
    times more on a synthetic test); a lag with fewer than ``APERTURE_NOISE_MIN_PAIR_BEAMS`` (10) x
    Omega_beam pixel pairs is not measured (C = 0). With the weights ``w = 1/Omega_R,k`` on part k,
    ``F_unc = sum w r`` has the variance ``sum_lag C(lag) A_w(lag)`` (``A_w`` the autocorrelation of w: the
    correlation between the parts included); ``sigma_F,k`` the same with part k alone; ``corr_area_beams`` =
    ``sum C A_1 / (C(0) N Omega_beam)`` over the measured parts unweighted (the one-beam formula assumes 1).

    Returns ``method`` "noise_acf" with ``sigma_F``, ``parts_sigma_F``, ``corr_area_beams``, ``noise_pix``,
    ``rel_uncertainty`` (sigma_F's own, ``1 / sqrt(2 noise_pix / N)``) and ``unmeasured_frac``, or ``method`` "beam_formula" with a warning (fewer noise pixels than 10 Omega_beam, or a
    variance <= 0): the caller keeps :func:`aperture_sigma_f`. On four test runs (largest mask part):
    0.90-1.10 of the scatter of F_unc with the part moved to emission-free places, where the one-beam formula gave
    0.40-0.93 (the residual noise is correlated over up to 6 beams).

    ``C`` is non-central (no mean of the noise pixels is subtracted), so
    sigma_F is the rms of F_unc about zero: a residual mean mu over the noise pixels adds about mu N / Omega_R in
    quadrature (kept; a mean-subtracted ACF is biased low at large lags).
    """
    out: Dict[str, Any] = {"method": "beam_formula", "warnings": []}
    if not pixsets:
        return out
    res = np.asarray(residual, float)
    ap = np.asarray(aperture, bool)
    ob = float(beam_pix)
    g = int(math.ceil(APERTURE_NOISE_GUARD_FWHM * math.sqrt(4.0 * math.log(2.0) * ob / math.pi)))
    min_pairs = APERTURE_NOISE_MIN_PAIR_BEAMS * ob
    ys_all = np.concatenate([p[0] for p in pixsets])
    xs_all = np.concatenate([p[1] for p in pixsets])
    ey = int(ys_all.max()) - int(ys_all.min()) + 1
    ex = int(xs_all.max()) - int(xs_all.min()) + 1
    good = np.isfinite(res) & (res != 0) & ~_grow_square(ap, g)
    n_noise = int(good.sum())
    out["noise_pix"] = n_noise
    if n_noise < min_pairs:
        out["warnings"].append(
            f"sigma_F: only {n_noise} residual pixels with data outside the CLEAN mask grown by "
            f"{APERTURE_NOISE_GUARD_FWHM:g} beams (fewer than {APERTURE_NOISE_MIN_PAIR_BEAMS:g} "
            "beams): the noise autocorrelation is not measured, and sigma_F assumes noise correlated over one CLEAN "
            "beam (likely low)")
        return out
    fy, fx = _fast_len(res.shape[0] + ey), _fast_len(res.shape[1] + ex)
    F = np.fft.rfft2(np.where(good, res, 0.0), (fy, fx))
    num = np.fft.irfft2(F.real ** 2 + F.imag ** 2, (fy, fx))
    F = np.fft.rfft2(good.astype(float), (fy, fx))
    cnt = np.rint(np.fft.irfft2(F.real ** 2 + F.imag ** 2, (fy, fx)))
    del F
    C = np.where(cnt >= min_pairs, num / np.maximum(cnt, 1.0), np.nan)
    del num, cnt
    wts = np.concatenate([np.full(p[0].size, 1.0 / float(o)) for p, o in zip(pixsets, omega_r)])
    var, frac = _lag_sum(C, ys_all, xs_all, wts)
    if not var > 0:
        out["warnings"].append(f"sigma_F: the variance from the residual's noise autocorrelation is {var:.3g} (not "
                               "positive): sigma_F assumes noise correlated over one CLEAN beam")
        return out
    parts_sigma = []
    for (ys, xs), o in zip(pixsets, omega_r):
        v, _ = _lag_sum(C, ys, xs, np.full(ys.size, 1.0 / float(o)))
        parts_sigma.append(math.sqrt(max(v, 0.0)))
    if len(pixsets) == 1:
        v1 = var * float(omega_r[0]) ** 2
    else:
        v1, _ = _lag_sum(C, ys_all, xs_all, np.ones(ys_all.size))
    # sigma_F's own relative uncertainty: the noise pixels hold about n = noise / N places of the mask's size, and a
    # variance from n independent samples is uncertain by sqrt(2 / n), its root by 1 / sqrt(2 n)
    out.update(method="noise_acf", sigma_F=math.sqrt(var), parts_sigma_F=parts_sigma, unmeasured_frac=frac,
               corr_area_beams=v1 / (float(C[0, 0]) * ys_all.size * ob),
               rel_uncertainty=1.0 / math.sqrt(2.0 * n_noise / float(ys_all.size)))
    if frac >= APERTURE_NOISE_UNMEASURED_WARN:
        out["warnings"].append(
            f"sigma_F: {100 * frac:.0f} % of the CLEAN mask's pixel-pair weight falls on separations where the "
            "residual's noise autocorrelation has too few pixel pairs (taken as 0): sigma_F may be low")
    return out


def _label4(mask) -> Tuple[np.ndarray, int]:
    """4-connected component labels (1..n), numbered in raster order (scipy.ndimage.label when importable)."""
    try:
        from scipy import ndimage
    except ImportError:  # pragma: no cover - exercised by monkeypatching in the tests
        ndimage = None
    if ndimage is not None:
        lab, n = ndimage.label(mask)            # the default 2-D structure is the 4-connected cross
        return lab, int(n)
    mask = np.asarray(mask, dtype=bool)
    lab = np.zeros(mask.shape, int)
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


def _mask_parts(mask) -> List[Tuple[np.ndarray, np.ndarray]]:
    """(ys, xs) of each 4-connected part of a rasterised mask given as [y, x]
    (``asebi.imaging._mask_parts``). The parts are
    not the CRTF's polygons one to one: polygons drawn on different EB grids
    that overlap join into one part, and a polygon can split when rasterised
    on another grid."""
    lab, n = _label4(mask)
    ys, xs = np.nonzero(lab)
    if n <= 1:
        return [(ys, xs)]
    k = lab[ys, xs]
    order = np.argsort(k, kind="stable")
    ys, xs, k = ys[order], xs[order], k[order]
    cuts = np.flatnonzero(np.diff(k)) + 1
    return list(zip(np.split(ys, cuts), np.split(xs, cuts)))


def _deepest_pixels(ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Indices into (ys, xs) of the part's pixels farthest from its edge: the
    last ones left when the part is eroded step by step (4- and 8-neighbour
    steps in turn, an octagonal distance; ``asebi.imaging._deepest_pixels``)."""
    y0, x0 = int(ys.min()), int(xs.min())
    m = np.zeros((int(ys.max()) - y0 + 3, int(xs.max()) - x0 + 3), bool)
    m[ys - y0 + 1, xs - x0 + 1] = True         # a frame of one empty pixel: the edge erodes like any other
    k = 0
    while True:
        core = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
        if k % 2:
            core &= m[:-2, :-2] & m[:-2, 2:] & m[2:, :-2] & m[2:, 2:]
        if not core.any():
            break
        m = np.zeros_like(m)
        m[1:-1, 1:-1] = core
        k += 1
    return np.flatnonzero(m[ys - y0 + 1, xs - x0 + 1])


def _part_centre(ys: np.ndarray, xs: np.ndarray) -> Tuple[float, float]:
    """(x, y) where the dirty beam's peak goes for a mask part
    (``asebi.imaging._part_centre``): its pixel centroid, or,
    when the centroid falls outside the part (an arc), the part's deepest
    pixel (farthest from its edge; of those, the one nearest to the
    centroid), which keeps the main lobe inside the part as the centroid of
    a compact part does."""
    cx, cy = float(xs.mean()), float(ys.mean())
    ix, iy = int(round(cx)), int(round(cy))
    if np.any((xs == ix) & (ys == iy)):
        return cx, cy
    deep = _deepest_pixels(ys, xs)
    j = int(deep[int(np.argmin((xs[deep] - cx) ** 2 + (ys[deep] - cy) ** 2))])
    return float(xs[j]), float(ys[j])


def _clean_beam_sum(ys: np.ndarray, xs: np.ndarray, centre_xy: Tuple[float, float], beam_pix: float) -> float:
    """A circular Gaussian of peak 1 and volume ``beam_pix`` (the CLEAN
    beam's), centred on ``centre_xy`` and summed over the pixels (ys, xs):
    Omega_clean,k, the volume a dirty beam without sidelobes would have over
    a part (``asebi.imaging._clean_beam_sum``)."""
    r2 = (xs - float(centre_xy[0])) ** 2 + (ys - float(centre_xy[1])) ** 2
    return float(np.sum(np.exp(-math.pi * r2 / float(beam_pix))))


def _pixels_sum_shifted(arr: np.ndarray, ys: np.ndarray, xs: np.ndarray, dy: int, dx: int) -> float:
    """sum of arr[y + dy, x + dx] over the pixels (ys, xs) that land inside ``arr``."""
    ys = ys + int(dy)
    xs = xs + int(dx)
    ok = (ys >= 0) & (ys < arr.shape[0]) & (xs >= 0) & (xs < arr.shape[1])
    return float(np.nansum(arr[ys[ok], xs[ok]]))


def _aperture_warnings(parts: Sequence[Dict[str, Any]]) -> List[str]:
    """Texts for the parts of the CLEAN mask without a measurable F_unc."""
    out = []
    for k, q in enumerate(parts):
        if q["measured"]:
            continue
        out.append(f"CLEAN-mask part {k + 1} of {len(parts)} ({int(q['n_pix'])} px, centre "
                   f"({q['centre_xy_pix'][0]:.1f}, {q['centre_xy_pix'][1]:.1f}) px): the dirty beam summed over "
                   f"it is {q['omega_r_pix']:.4g} px, not above {APERTURE_OMEGA_R_MIN_FRAC:g} x the CLEAN beam "
                   f"summed over it ({q['omega_clean_pix']:.4g} px); its residual is no measurable flux and is "
                   "left out of F_unc and sigma_F")
    if parts and not any(q["measured"] for q in parts):
        out.append("no part of the CLEAN mask has a measurable F_unc: F_corr = F_model, and the CLEAN-depth "
                   "rule uses only the change of F_corr")
    return out


class _SolveAgain(Exception):
    """A phase stage lost solutions that its data predict and is to be made once more from a new copy."""

    def __init__(self, attempt: Dict[str, Any]):
        super().__init__("solve again")
        self.attempt = attempt


class StorageError(OSError):
    """A failure of the disk, not of the data: the run stops, whatever the ``errno`` (:func:`is_io_failure`)."""


class MSCopyError(StorageError):
    """A working copy of a measurement set could not be made, or is not equal to its source.

    ``errno`` is that of the failed copy, or 5 (EIO) for a copy that was made and differs."""


#: errno values of a disk that failed or has no room or permission for a write:
#: EIO, ENOSPC, EDQUOT, EROFS
IO_FAILURE_ERRNOS = (5, 28, 122, 30)
#: message parts of the same failures as CASA words them (it often raises a bare RuntimeError)
IO_FAILURE_MESSAGES = ("Input/output error", "No space left on device", "Directory::create", "Disk quota exceeded",
                       "Read-only file system")
#: "[Errno 28]" (Python), "errno=28" (casacore), "errno: 28"; not a name such as errno28.ms
_ERRNO_IN_TEXT = re.compile(r"\[errno\s+(\d+)\]|\berrno\s*[=:]\s*(\d+)", re.IGNORECASE)


class TableReplaceError(StorageError):
    """A gain table could not be put in the place of another one. The message says where the original table is."""


#: How mode="data" applies a combined-spw phase table (GainCalConfig.phase_apply).
PHASE_APPLY_MODES = ("linearPD", "expanded")


def _wrap_phase(x):
    return np.angle(np.exp(1j * np.asarray(x, dtype=float)))


def expanded_phase_rows(spw_label: np.ndarray, obs: np.ndarray, cparam: np.ndarray, maps: Dict[str, Any],
                        nu_centre: Dict[int, float], nu_ref: Dict[int, float]) -> Dict[str, Any]:
    """The rows of a combined-spw phase table expanded to one row per data spw (pure).

    ``spw_label``/``obs`` per table row, ``cparam`` (npol, nchan, nrow); ``maps`` the table's spwmap record
    (as recorded in a stage's ``solve`` record: ``global`` or ``per_observation``, data spw -> label spw); ``nu_centre`` the data
    spws' centre frequencies (Hz, from the MS), ``nu_ref`` the label spws' reference frequencies (the table's
    CHAN_FREQ). Every row of label L in observation o becomes one row per data spw s
    with ``map_o[s] == L``, its gains' phases ``wrap(nu_s / nu_ref(L) * phase)`` (amplitudes kept): what applycal's
    'linearPD' applies at the solution times, without the version-dependent interpolation. Returns ``src`` (the
    source row of each new row), ``spw`` (the new rows' spw), ``cparam`` and ``factors`` {"o:s": f}."""
    glob_map = maps.get("global")
    po = {int(k): [int(x) for x in v] for k, v in (maps.get("per_observation") or {}).items()}
    src, spws, fac = [], [], {}
    for r in range(int(spw_label.size)):
        o, L = int(obs[r]), int(spw_label[r])
        m = po.get(o) if glob_map is None else [int(x) for x in glob_map]
        if m is None:
            m = [int(x) for x in (glob_map or [])]
        for s, lab in enumerate(m):
            if lab == L and s in nu_centre and L in nu_ref:
                src.append(r)
                spws.append(s)
                fac[f"{o}:{s}"] = float(nu_centre[s] / nu_ref[L])
    src_a = np.asarray(src, dtype=np.int64)
    f = np.array([fac[f"{int(obs[r])}:{s}"] for r, s in zip(src, spws)], dtype=float)
    g = np.asarray(cparam)[:, :, src_a] if src_a.size else np.zeros(np.asarray(cparam).shape[:2] + (0,), complex)
    amp = np.abs(g)
    new = amp * np.exp(1j * _wrap_phase(np.angle(g) * f[None, None, :]))
    return {"src": src_a, "spw": np.asarray(spws, dtype=np.int32), "cparam": new, "factors": fac}


def _array_cells_uniform(tb, column: str, nrows: int) -> bool:
    """Whether every cell of the array column is defined and all have one shape. Reading a column whose cells
    differ in shape in one call returns the first cell's shape for all rows and corrupts memory instead of
    raising, so such a column is read cell by cell."""
    if nrows == 0:
        return True
    if hasattr(tb, "isvarcol") and not tb.isvarcol(column):
        return True
    if not tb.iscelldefined(column, 0):
        return False
    if hasattr(tb, "query"):
        dims = [int(n) for n in re.findall(r"\d+", tb.getcolshapestring(column, 0, 1)[0])]
        # One axis order must hold for every cell; TaQL may list the axes in either order.
        for order in dict.fromkeys((tuple(dims), tuple(dims[::-1]))):
            try:
                other = tb.query(f"!ISDEFINED({column}) || NDIM({column}) != {len(dims)} || "
                                 f"ANY(SHAPE({column}) != [{', '.join(map(str, order))}]) LIMIT 1")
            except RuntimeError:
                break
            try:
                if other.nrows() == 0:
                    return True
            finally:
                other.close()
        else:
            return False
    if not all(tb.iscelldefined(column, r) for r in range(nrows)):
        return False
    return len(set(tb.getcolshapestring(column))) == 1


def _caltable_columns(tb, skip: Sequence[str], nrows: int) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[int, Any]]]:
    """The columns of an open calibration table except ``skip``: whole columns where every cell is defined with one
    shape, and the defined cells by row otherwise. A column with no defined cell (WEIGHT of a gaincal table) is left
    out and keeps its default when rows are added."""
    cols: Dict[str, np.ndarray] = {}
    cells: Dict[str, Dict[int, Any]] = {}
    for c in tb.colnames():
        if c in skip:
            continue
        if tb.isscalarcol(c) or _array_cells_uniform(tb, c, nrows):
            try:
                cols[c] = tb.getcol(c)
            except Exception:  # noqa: BLE001 - a column the table cannot return is left at its default
                pass
            continue
        by_row = {r: tb.getcell(c, r) for r in range(nrows) if tb.iscelldefined(c, r)}
        if by_row:
            cells[c] = by_row
    return cols, cells


def expand_combined_phase_table(caltable: str, out: str, vis: str, maps: Dict[str, Any],
                                expanded_rows=None) -> Dict[str, Any]:
    """Write ``out``: the combined-spw phase table ``caltable`` expanded to one row per data spw of ``vis``
    (:func:`expanded_phase_rows`), to be applied with 'linear' (no PD) and the identity spwmap. Every
    other column is copied from the source row. Returns a record (rows in and out, the factors)."""
    _require_casa()
    tb = casatools.table()
    tb.open(str(vis) + "/SPECTRAL_WINDOW")
    try:
        chan = [np.asarray(tb.getcell("CHAN_FREQ", i), dtype=float) for i in range(tb.nrows())]
    finally:
        tb.close()
    nu_centre = {i: float(np.mean(c)) for i, c in enumerate(chan) if c.size}
    tb.open(str(caltable) + "/SPECTRAL_WINDOW")
    try:
        nu_ref = {i: float(np.mean(np.asarray(tb.getcell("CHAN_FREQ", i), dtype=float))) for i in range(tb.nrows())}
    finally:
        tb.close()
    if os.path.exists(out):
        _safe_rmtree_path(out, "expanded phase table of an earlier attempt, replaced")
    shutil.copytree(str(caltable), str(out))
    tb.open(str(out), nomodify=False)
    try:
        n_in = tb.nrows()
        if not _array_cells_uniform(tb, "CPARAM", n_in):
            raise ValueError(f"{caltable}: the CPARAM cells differ in shape or are undefined; a combined-spw phase "
                             "table has one shape, and this one cannot be expanded")
        cols, cells = _caltable_columns(tb, ("CPARAM", "SPECTRAL_WINDOW_ID"), n_in)
        rows = expanded_phase_rows(tb.getcol("SPECTRAL_WINDOW_ID"), tb.getcol("OBSERVATION_ID"), tb.getcol("CPARAM"),
                                   maps, nu_centre, nu_ref)
        src = rows["src"]
        if expanded_rows is not None:
            expanded_rows[str(caltable)] = {"table": str(out), "rows": src}
        tb.removerows(list(range(n_in)))
        tb.addrows(int(src.size))
        for c, v in cols.items():
            tb.putcol(c, v[..., src])
        for c, by_row in cells.items():
            for j, r in enumerate(src.tolist()):
                if r in by_row:
                    tb.putcell(c, j, by_row[r])
        tb.putcol("SPECTRAL_WINDOW_ID", rows["spw"])
        tb.putcol("CPARAM", rows["cparam"])
    finally:
        tb.close()
    return {"table": str(out), "expanded_from": str(caltable), "rows_in": int(n_in), "rows_out": int(src.size),
            "factors": rows["factors"]}


#: Minimum share of antennas that must pass a stage-1 part (spw, polarisation) for its failure
#: on a partially flagged antenna to count as a failed common part (record only).
STAGE1_PARTIAL_COMMON_SHARE = 0.8


def stage1_partial_record(flag: np.ndarray, ant: np.ndarray, obs: np.ndarray, spw: np.ndarray,
                          snr: Optional[np.ndarray] = None, cparam: Optional[np.ndarray] = None,
                          names: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Antennas of a stage-1 table with some but not all of their parts (spw x polarisation) unflagged (pure; record only). ``flag`` (npol, nchan, nrow) and the row columns of the gated table; rows written
    for an antenna without data (all flagged, SNR 0, gain 1) are left out. The record identifies antennas that fail
    a part that at least ``STAGE1_PARTIAL_COMMON_SHARE`` of the antennas pass: there the parts it passes get a
    correction that the failed ones do not (about 150 deg between parts in one example); a part that most antennas
    fail is a weak spw instead."""
    f = np.asarray(flag, dtype=bool)
    npol = f.shape[0]
    fr = f.reshape(npol, -1, f.shape[-1]).all(axis=1)                    # (npol, nrow)
    empty = fr.all(axis=0)
    if snr is not None:
        s = np.asarray(snr).reshape(npol, -1, f.shape[-1])
        empty &= (s == 0).all(axis=(0, 1))
    if cparam is not None:
        c = np.asarray(cparam).reshape(npol, -1, f.shape[-1])
        empty &= (np.abs(c - 1.0) < 1e-12).all(axis=(0, 1))
    part_n: Dict[Tuple[int, int, int], List[int]] = {}
    ant_parts: Dict[Tuple[int, int], List[Tuple[Tuple[int, int, int], bool]]] = {}
    for r in np.flatnonzero(~empty):
        for p in range(npol):
            key = (int(obs[r]), int(spw[r]), p)
            ok = not bool(fr[p, r])
            v = part_n.setdefault(key, [0, 0])
            v[0] += 1
            v[1] += int(ok)
            ant_parts.setdefault((int(obs[r]), int(ant[r])), []).append((key, ok))
    share = {k: (v[1] / v[0] if v[0] else 0.0) for k, v in part_n.items()}
    out = []
    for (o, a), lst in sorted(ant_parts.items()):
        n_ok = sum(ok for _, ok in lst)
        if 0 < n_ok < len(lst):
            common_failed = sum(1 for k, ok in lst if not ok and share[k] >= STAGE1_PARTIAL_COMMON_SHARE)
            out.append({"antenna_id": a, "antenna": (names[a] if names is not None and 0 <= a < len(names) else str(a)),
                        "observation": o, "parts_passed": int(n_ok), "parts_total": len(lst),
                        "b8_type": bool(common_failed > 0), "common_parts_failed": int(common_failed)})
    return {"n_antenna_observations": len(ant_parts), "n_partial": len(out),
            "n_b8_type": sum(1 for x in out if x["b8_type"]), "antennas": out,
            "rule": "per_part (record only)"}


#: Stage-1 rules (GainCalConfig.stage1_rule).
STAGE1_RULES = ("per_part", "common_first")


def merge_common_residual(r_cparam: np.ndarray, r_flag: np.ndarray, common_phase: np.ndarray,
                          factor: np.ndarray) -> Dict[str, Any]:
    """The stage-1 table of ``stage1_rule="common_first"`` (pure): per row of the residual table (one part:
    spw, all polarisations) ``common_phase`` (rad, NaN where the antenna's common EB solution is flagged) and the
    factor ``nu_s / nu_ref`` of its spw. A part's phase is ``factor x common + residual`` where the residual is
    unflagged and the common phase exists, the residual alone without a common phase, ``factor x common`` (unit
    amplitude, unflagged) where the residual is flagged, and stays flagged without either. Returns ``cparam``,
    ``flag`` and the counts ``n_sum``, ``n_common_only``, ``n_residual_only``."""
    cp = np.asarray(r_cparam).copy()
    fl = np.asarray(r_flag, dtype=bool).copy()
    ph_c = np.asarray(common_phase, dtype=float)
    f = np.asarray(factor, dtype=float)
    have = np.isfinite(ph_c)[None, None, :] & np.ones(fl.shape, bool)
    rot = np.exp(1j * np.where(np.isfinite(ph_c), f * ph_c, 0.0))[None, None, :]
    both = ~fl & have
    only_c = fl & have
    cp = np.where(both, cp * rot, cp)
    cp = np.where(only_c, np.broadcast_to(rot, cp.shape), cp)
    fl = np.where(only_c, False, fl)
    return {"cparam": cp, "flag": fl, "n_sum": int(both.sum()), "n_common_only": int(only_c.sum()),
            "n_residual_only": int((~np.asarray(r_flag, bool) & ~have).sum())}


def _check_common_origins(obs, spw, common_ref, residual_ref, residual_flag):
    """A missing component on just one end cannot cancel its phase origin."""
    common_ref = np.asarray(common_ref)
    residual_ref = np.asarray(residual_ref)
    for flags in np.asarray(residual_flag).reshape(-1, len(obs)):
        used = {}
        for o, s, c, r, flagged in zip(obs, spw, common_ref, residual_ref, flags):
            if c < 0 and flagged:
                continue
            modes, refs = used.setdefault((int(o), int(s)), (set(), set()))
            modes.add((c >= 0, not flagged))
            if c >= 0:
                refs.add(int(c))
            if not flagged:
                refs.add(int(r))
        for key, (modes, refs) in used.items():
            if len(modes) > 1 and len(refs) > 1:
                raise ValueError(f"incompatible ANTENNA2 references for partial common correction {key}: {refs}")


def write_common_first_table(residual: str, common: str, vis: str, common_map: Optional[Dict[str, Any]]
                             ) -> Dict[str, Any]:
    """Merge the common EB table into the stage-1 residual table in place (:func:`merge_common_residual`).
    The common table's rows are matched by (observation, antenna, label spw), the label of the residual row's spw
    from ``common_map`` (a spwmap record as in :func:`expanded_phase_rows`); nu_s is the spw's mean channel frequency in ``vis`` and
    nu_ref the label's CHAN_FREQ in the common table."""
    _require_casa()
    tb = casatools.table()
    tb.open(str(vis) + "/SPECTRAL_WINDOW")
    try:
        nu_c = {i: float(np.mean(np.asarray(tb.getcell("CHAN_FREQ", i), float))) for i in range(tb.nrows())}
    finally:
        tb.close()
    tb.open(str(common) + "/SPECTRAL_WINDOW")
    try:
        nu_ref = {i: float(np.mean(np.asarray(tb.getcell("CHAN_FREQ", i), float))) for i in range(tb.nrows())}
    finally:
        tb.close()
    tb.open(str(common))
    try:
        c_obs, c_ant, c_spw = tb.getcol("OBSERVATION_ID"), tb.getcol("ANTENNA1"), tb.getcol("SPECTRAL_WINDOW_ID")
        c_cp, c_fl = tb.getcol("CPARAM"), tb.getcol("FLAG")
        c_ref = tb.getcol("ANTENNA2")
    finally:
        tb.close()
    phase_c: Dict[Tuple[int, int, int], Tuple[float, int]] = {}
    for r in range(c_obs.size):
        ok = ~c_fl[:, :, r]
        if ok.any():
            phase_c[(int(c_obs[r]), int(c_ant[r]), int(c_spw[r]))] = (float(np.angle(c_cp[:, :, r][ok][0])), int(c_ref[r]))
    glob = (common_map or {}).get("global")
    po = {int(k): v for k, v in ((common_map or {}).get("per_observation") or {}).items()}
    tb.open(str(residual), nomodify=False)
    try:
        r_obs, r_ant, r_spw = tb.getcol("OBSERVATION_ID"), tb.getcol("ANTENNA1"), tb.getcol("SPECTRAL_WINDOW_ID")
        ph = np.full(r_obs.size, np.nan)
        common_ref = np.full(r_obs.size, -1, int)
        fac = np.ones(r_obs.size)
        for r in range(r_obs.size):
            o, a, s = int(r_obs[r]), int(r_ant[r]), int(r_spw[r])
            m = glob if glob is not None else po.get(o)
            lab = int(m[s]) if m is not None and s < len(m) else s
            p = phase_c.get((o, a, lab))
            if p is not None and s in nu_c and lab in nu_ref and nu_ref[lab] > 0:
                ph[r], common_ref[r] = p
                fac[r] = nu_c[s] / nu_ref[lab]
        flags = tb.getcol("FLAG")
        if r_obs.size:
            _check_common_origins(r_obs, r_spw, common_ref, tb.getcol("ANTENNA2"), flags)
        res = merge_common_residual(tb.getcol("CPARAM"), flags, ph, fac)
        tb.putcol("CPARAM", res["cparam"])
        tb.putcol("FLAG", res["flag"])
    finally:
        tb.close()
    return {"table": str(residual), "common": str(common), "n_sum": res["n_sum"],
            "n_common_only": res["n_common_only"], "n_residual_only": res["n_residual_only"]}


def interp_scales_phase(interp: str) -> bool:
    """True when an applycal interpolation scales the phase with frequency (``PD`` in its time part, before the comma)."""
    return "PD" in str(interp).split(",")[0]


def strip_pd(interp: str) -> str:
    """The applycal time interpolation without the phase-delay scaling: 'linearPDperobs' -> 'linearperobs'."""
    return str(interp).replace("PD", "")


def is_io_failure(exc: BaseException) -> bool:
    """True for a failure of the disk that no data decides (input/output error, disk full, quota exceeded, read-only
    file system, a bad copy of a measurement set). Pure.

    Such an exception must not be turned into a stage's "no solution" (a self-cal that looks ended by the data):
    the handler of gaincal re-raises it (applycal and tclean are not caught). A :class:`StorageError`,
    ``OSError.errno`` 5, 28, 122 or 30, the same number in the text ("[Errno 28]", "errno=28") or one of
    :data:`IO_FAILURE_MESSAGES` there, for the exception, its cause or its context."""
    seen = set()
    e: Optional[BaseException] = exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, StorageError) or getattr(e, "errno", None) in IO_FAILURE_ERRNOS:
            return True
        text = str(e)
        if any(m in text for m in IO_FAILURE_MESSAGES):
            return True
        if any(int(a or b) in IO_FAILURE_ERRNOS for a, b in _ERRNO_IN_TEXT.findall(text)):
            return True
        e = e.__cause__ or e.__context__
    return False


def run_stop_reason(loop: str, stages: Sequence[Dict[str, Any]],
                    resolve_stages: Optional[Dict[str, Any]] = None) -> str:
    """Why the whole self-cal ended. Pure.

    ``loop`` is the text of the loop of short phase stages (the cap ``MAX_PHASE_STAGES`` or the stop that ended
    it). The constants stage and its re-solves run after the loop and the run ends on one of them: the last of
    them decides. When it was not applied it is the reason; when it was applied, the re-solve record's reason (the
    cap of re-solves). The loop's own text follows in parentheses. ``loop`` is returned unchanged when no stage ran
    after the loop."""
    loop = str(loop or "")
    post = [s for s in stages or [] if isinstance(s, dict) and s.get("constants")]
    if not post:
        return loop
    last = post[-1]
    k = last.get("stage")
    why = str(last.get("reason") or "")
    if last.get("decision") != "apply":
        what = (f"re-solve {last['resolve']} of the constants (stage {k})" if last.get("resolve")
                else f"the constants stage (stage {k})")
        end = f"{what} was not applied" + (f": {why}" if why else "")
    else:
        rs = resolve_stages or {}
        end = f"{rs.get('reason') or 'no stage after it'}; stage {k}, the last, was applied"
        why = str(rs.get("reason") or "")
    if not loop:
        return end
    if why and why in loop:
        return loop
    return f"{end} (the loop of short phase stages had ended: {loop})"


def aperture_flux_terms(
    model,
    residual,
    psf,
    aperture,
    cell_arcsec: float,
    bmaj_arcsec: float,
    bmin_arcsec: float,
    sigma_jy: Optional[float] = None,
    centre=None,
) -> Dict[str, Any]:
    """Flux bookkeeping of a CLEAN image inside an aperture, part by part.

    - The aperture is the CLEAN mask (a boolean image; AJISAI uses a circle
      when there is no mask), taken part by part: the 4-connected parts of
      the rasterised mask. ``F_model`` = model sum (Jy/pixel) in it.
    - ``Omega_R,k`` = the dirty beam (peak 1) summed over part k carried so
      that the part's centre falls on the PSF peak (each axis shifted by the
      rounded difference). The centre of a part is its pixel centroid, or,
      when the centroid falls outside the part (an arc), its deepest pixel
      (farthest from its edge; of those, the one nearest to the centroid).
      ``centre`` (x, y) (the source centre) replaces it for the part that
      holds it (the nearest part; a one-part mask: always).
    - A part is measured when ``Omega_R,k`` exceeds
      ``APERTURE_OMEGA_R_MIN_FRAC`` (1/2) of ``Omega_clean,k``, a CLEAN beam
      of the same volume summed over the part about the same centre. Below
      it (``Omega_R,k <= 0`` included), often because negative sidelobes
      cancel the main lobe, the residual cannot be converted to a flux. This
      does not mean that no flux is left. The part is left out of ``F_unc``, ``sigma_F`` and the
      restored-flux bias, recorded with the sign of ``Omega_R,k`` and warned
      (``aperture_warnings``). Nothing is raised for it.
    - ``F_unc = sum_k S_k / Omega_R,k`` over the measured parts (``S_k`` the
      residual summed over part k) is the flux not yet CLEANed,
      ``F_corr = F_model + F_unc``. No measured part: ``F_unc`` and
      ``sigma_F`` are None, ``F_corr = F_model``, and the depth rule uses
      only the change of ``F_corr`` (:func:`final_depth_decision`).
    - ``sigma_F`` comes from the residual's own
      noise autocorrelation over the measured parts
      (:func:`~ajisai.core.aperture_noise_sigma`; ``sigma_f_method`` "noise_acf",
      ``noise_corr_area_beams`` the area the noise is correlated over, in
      beams). Only when that cannot be measured (warned) the one-beam
      formula: ``sigma`` = the residual rms outside the aperture
      (:func:`~ajisai.core.residual_rms`, over the pixels with data), unless ``sigma_jy``
      is given; ``sigma_F^2 = sum_k sigma^2 N_k min(N_k, Omega_beam) /
      Omega_R,k^2`` (:func:`~ajisai.core.aperture_sigma_f` per part) with ``Omega_beam``
      the restoring-beam volume (pixels); ``sigma_f_method``
      "beam_formula". ``sigma_f_beam_formula_jy`` = ``sigma sqrt(N /
      Omega_beam)`` over the measured parts (the formula of many papers,
      the noise of the restored image's sum / Omega_beam) is for comparison
      only. The one-beam formula was 0.40-0.93 of the measured scatter in
      four test runs (the residual noise is correlated over up to 6 beams),
      the autocorrelation 0.90-1.10.
    - The restored image counts the residual with the CLEAN beam, so its
      aperture flux is biased by ``sum_k F_unc,k (Omega_R,k/Omega_clean - 1)``
      over the measured parts (``restored_bias_jy``,
      ``Omega_clean = Omega_beam``).

    The arrays are in CASA's axis order [x, y] (as ``casatools.image``
    returns an image plane); the parts are found on the transposed [y, x]
    arrays (the row-major order of the same image read from FITS), so that
    a reader of either order gets the same parts in the same order, the same
    centres and the same numbers. Positions are (x, y) = (axis 0, axis 1). One part keeps the previous
    keys' meaning (``omega_r_pix``, ``aperture_centre_pix``,
    ``aperture_shift_pix`` of that part); several parts set them None and
    ``aperture_parts`` lists each part: ``n_pix``, ``centre_xy_pix``,
    ``shift_xy_pix``, ``omega_r_pix`` (with its sign), ``omega_clean_pix``
    (Omega_clean,k), ``measured``, ``f_unc_jy``, ``sigma_f_jy`` and
    ``restored_bias_jy`` (None when not measured).

    Centring a single dirty beam on the whole mask can place its peak between
    parts of comparable size. The sum of sidelobes can then give a non-positive
    Omega_R. For two 15-pixel disks 80 pixels apart, a single aperture gives
    -1.6 px, compared with 33 px per part.

    Parameters
    ----------
    model, residual : numpy.ndarray
        Model (Jy/pixel) and residual (Jy/beam) planes, [x, y].
    psf : numpy.ndarray
        The dirty beam on the same grid (its peak is normalised to 1).
    aperture : numpy.ndarray
        Boolean aperture (CLEAN mask) on the same grid.
    cell_arcsec : float
        Pixel size in arcsec.
    bmaj_arcsec, bmin_arcsec : float
        Restoring beam FWHM axes in arcsec (they set ``Omega_beam``).
    sigma_jy : float, optional
        Residual rms of the one-beam formula; None: measured outside the
        aperture.
    centre : tuple, optional
        (x, y) source centre in pixels (see above).

    Returns
    -------
    dict
        ``f_model_jy``, ``f_unc_jy``, ``f_corr_jy``, ``sigma_f_jy``,
        ``sigma_f_method``, ``sigma_f_fallback``, ``sigma_f_rel_uncertainty``,
        ``sigma_f_beam_formula_jy``, ``noise_corr_area_beams``,
        ``restored_bias_jy``, ``residual_rms_jy``, ``sigma_source``,
        ``omega_clean_pix`` (``Omega_beam``), ``aperture_npix``,
        ``aperture_parts`` and ``aperture_warnings``, and the one-part keys
        described above.

    Raises
    ------
    ValueError
        An empty aperture, or arrays of different shapes.
    """
    ap = np.asarray(aperture, dtype=bool)
    n_pix = int(ap.sum())
    if n_pix == 0:
        raise ValueError("empty aperture")
    model = np.asarray(model, dtype=float)
    residual = np.asarray(residual, dtype=float)
    p = np.asarray(psf, dtype=float)
    if ap.shape != residual.shape or p.shape != residual.shape or model.shape != residual.shape:
        raise ValueError(f"aperture {ap.shape}, psf {p.shape}, model {model.shape} and residual "
                         f"{residual.shape} differ")
    # CASA order [x, y] -> [y, x], as ASEBI's casa engine reads the image
    ap, model, residual, p = ap.T, model.T, residual.T, p.T
    py, px = np.unravel_index(int(np.nanargmax(p)), p.shape)
    peak = float(p[py, px])
    pix = _mask_parts(ap)
    centres = [_part_centre(ys, xs) for ys, xs in pix]
    if centre is not None:
        k_c = 0
        if len(pix) > 1:
            d2 = [float(np.min((xs - float(centre[0])) ** 2 + (ys - float(centre[1])) ** 2)) for ys, xs in pix]
            k_c = int(np.argmin(d2))
        centres[k_c] = (float(centre[0]), float(centre[1]))
    sigma = residual_rms(residual, exclude=ap) if sigma_jy is None else float(sigma_jy)
    # below 10 finite pixels outside the aperture residual_rms falls back to the unclipped std of
    # the whole residual, aperture included (biased high by the source)
    rms_fallback = (sigma_jy is None and int((np.isfinite(residual) & ~ap).sum()) < 10)
    omega_beam = beam_area_pix(bmaj_arcsec, bmin_arcsec, cell_arcsec)
    parts: List[Dict[str, Any]] = []
    for (ys, xs), (cx, cy) in zip(pix, centres):
        dy, dx = int(round(float(py) - cy)), int(round(float(px) - cx))
        omega_r = _pixels_sum_shifted(p, ys, xs, dy, dx) / peak
        # Omega_clean,k about where the PSF peak landed (the centre rounded by the shift)
        omega_clean = _clean_beam_sum(ys, xs, (float(px) - dx, float(py) - dy), omega_beam)
        measured = bool(omega_r > APERTURE_OMEGA_R_MIN_FRAC * omega_clean)
        f_unc_k = float(np.nansum(residual[ys, xs])) / omega_r if measured else None
        parts.append({
            "n_pix": int(ys.size),
            "centre_xy_pix": [float(cx), float(cy)],
            "shift_xy_pix": [dx, dy],
            "omega_r_pix": omega_r,
            "omega_clean_pix": omega_clean,
            "measured": measured,
            "f_unc_jy": f_unc_k,
            "sigma_f_jy": aperture_sigma_f(sigma, ys.size, omega_beam, omega_r) if measured else None,
            "restored_bias_jy": f_unc_k * (omega_r / omega_beam - 1.0) if measured else None,
        })
    used = [q for q in parts if q["measured"]]
    f_model = float(np.nansum(np.where(ap, model, 0.0)))
    f_unc = float(sum(q["f_unc_jy"] for q in used)) if used else None
    sigma_f = math.sqrt(sum(q["sigma_f_jy"] ** 2 for q in used)) if used else None
    # Estimate sigma_F from the residual's noise autocorrelation. Use the
    # one-beam formula above only when it cannot be measured, with a warning.
    method = "beam_formula" if used else None
    corr_area = rel_unc = None
    noise_warnings: List[str] = []
    if used:
        k_used = [k for k, q in enumerate(parts) if q["measured"]]
        nz = aperture_noise_sigma(residual, ap, [pix[k] for k in k_used], [parts[k]["omega_r_pix"] for k in k_used],
                                  omega_beam)
        noise_warnings = list(nz["warnings"])
        if nz["method"] == "noise_acf":
            sigma_f, method, corr_area = nz["sigma_F"], "noise_acf", nz["corr_area_beams"]
            rel_unc = nz["rel_uncertainty"]
            for k, s_k in zip(k_used, nz["parts_sigma_F"]):
                parts[k]["sigma_f_jy"] = s_k
    n_used = float(sum(q["n_pix"] for q in used))
    one = parts[0] if len(parts) == 1 else None
    return {
        "aperture_npix": n_pix,
        "aperture_centre_pix": list(one["centre_xy_pix"]) if one else None,
        "aperture_shift_pix": list(one["shift_xy_pix"]) if one else None,
        "aperture_parts": parts,
        "aperture_warnings": _aperture_warnings(parts) + noise_warnings,
        "omega_r_pix": one["omega_r_pix"] if one else None,
        "omega_clean_pix": omega_beam,
        "residual_rms_jy": sigma,
        "sigma_source": "residual rms outside the aperture" if sigma_jy is None else "given",
        "f_model_jy": f_model,
        "f_unc_jy": f_unc,
        "f_corr_jy": f_model + (f_unc or 0.0),
        "sigma_f_jy": sigma_f,
        "sigma_f_method": method,
        # the beam-formula sigma_F rests on the whole-image std (the noise ACF failed too)
        "sigma_f_fallback": ("whole_image_std" if rms_fallback and method == "beam_formula" else None),
        "noise_corr_area_beams": corr_area,
        "sigma_f_rel_uncertainty": rel_unc,
        "sigma_f_beam_formula_jy": sigma * math.sqrt(n_used / omega_beam) if used else None,
        "restored_bias_jy": float(sum(q["restored_bias_jy"] for q in used)),
    }


def final_depth_decision(
    f_model_jy: float,
    f_unc_jy: Optional[float],
    sigma_f_jy: Optional[float],
    prev_f_corr_jy: Optional[float] = None,
    f_max_jy: Optional[float] = None,
) -> Dict[str, Any]:
    """Stop rule of the final image's CLEAN depth.

    After each depth stage (3 -> 2 -> 1 -> 0.5 sigma_th) with
    ``F_corr = F_model + F_unc`` inside the aperture and the width
    ``w = max(3 sigma_F, 0.01 |F_corr|)``, stop when

    - ``|F_unc| <= w`` (the flux left in the residual is within the noise /
      1 % of the total), or
    - ``|F_corr - F_corr(previous stage)| <= w`` (deeper CLEAN no longer
      changes the corrected flux).

    ``f_unc_jy`` and ``sigma_f_jy`` None (no part of the CLEAN mask with a
    measurable F_unc, :func:`aperture_flux_terms`): ``F_corr = F_model``,
    ``w = 0.01 |F_corr|``, and only the change of ``F_corr`` counts. A
    ``sigma_f_jy`` that is not finite counts as unknown (0).

    A flux that is not finite, or (``f_max_jy``) larger in magnitude than
    the bound a CLEAN of these data can reach, is a CLEAN that ran away: the
    rule is not met whatever the width says (a width of 1 % of an absurd
    ``F_corr`` contains any ``F_unc``), and ``flux_runaway`` is true.
    The pipeline's final image sets the bound to
    ``ajisai.convergence.IMAGE_RUNAWAY_FACTOR`` (1000) x the dirty image's
    peak x the aperture's area in restoring beams.

    Parameters
    ----------
    f_model_jy : float
        Model flux in the aperture (Jy).
    f_unc_jy, sigma_f_jy : float or None
        Residual flux correction and its uncertainty (Jy), from
        :func:`aperture_flux_terms`; None when no part is measurable.
    prev_f_corr_jy : float, optional
        ``F_corr`` of the previous depth stage; None at the first.
    f_max_jy : float, optional
        Bound on the absolute flux; None (or not finite): no bound.

    Returns
    -------
    dict
        ``f_corr_jy``, ``width_jy``, ``f_unc_within_width``,
        ``f_corr_change_jy`` (None without a previous stage),
        ``f_corr_change_within_width``, ``stop``, ``flux_runaway``,
        ``f_max_jy`` (the bound used, or None) and ``reason``.
    """
    f_corr = f_model_jy + (0.0 if f_unc_jy is None else f_unc_jy)
    # a NaN sigma_F is truthy and max(nan, x) is nan (both stop tests then fail at every depth): count it as unknown
    sigma_f = float(sigma_f_jy) if sigma_f_jy is not None and math.isfinite(float(sigma_f_jy)) else 0.0
    width = max(3.0 * sigma_f, 0.01 * abs(f_corr))
    unc_ok = f_unc_jy is not None and abs(f_unc_jy) <= width
    change = None if prev_f_corr_jy is None else f_corr - prev_f_corr_jy
    change_ok = change is not None and abs(change) <= width
    if unc_ok:
        reason = (f"|F_unc| = {abs(f_unc_jy) * 1e3:.3g} mJy <= max(3 sigma_F, 1% F_corr) "
                  f"= {width * 1e3:.3g} mJy")
    elif change_ok:
        reason = (f"F_corr changed by {abs(change) * 1e3:.3g} mJy since the previous stage "
                  f"<= max(3 sigma_F, 1% F_corr) = {width * 1e3:.3g} mJy")
    elif f_unc_jy is None:
        reason = ("no part of the CLEAN mask has a measurable F_unc: F_corr = F_model"
                  + (" (no previous stage to compare with)" if change is None else
                     f" changed by {abs(change) * 1e3:.3g} mJy > 1% F_corr = {width * 1e3:.3g} mJy"))
    else:
        reason = (f"|F_unc| = {abs(f_unc_jy) * 1e3:.3g} mJy > {width * 1e3:.3g} mJy"
                  + ("" if change is None else
                     f" and F_corr changed by {abs(change) * 1e3:.3g} mJy"))
    # a flux that is not finite, or beyond the bound, is a CLEAN that ran away: no width can make it converge
    not_finite = [f"{name} = {v}" for name, v in (("F_model", f_model_jy), ("F_unc", f_unc_jy), ("F_corr", f_corr))
                  if v is not None and not math.isfinite(float(v))]
    bound = float(f_max_jy) if f_max_jy is not None and math.isfinite(float(f_max_jy)) else None
    over = [] if not_finite or bound is None else [
        f"|{name}| = {abs(float(v)):.3g} Jy" for name, v in (("F_model", f_model_jy), ("F_corr", f_corr))
        if abs(float(v)) > bound]
    runaway = bool(not_finite or over)
    if runaway:
        unc_ok = change_ok = False
        reason = (("the aperture flux is not a finite number (" + "; ".join(not_finite) + ")") if not_finite else
                  ("the aperture flux exceeds the bound a CLEAN of these data can reach (" + "; ".join(over)
                   + f" > {bound:.3g} Jy)")) + ": the CLEAN has run away, the depth rule is not met"
    return {
        "f_corr_jy": f_corr,
        "width_jy": width,
        "f_unc_within_width": bool(unc_ok),
        "f_corr_change_jy": change,
        "f_corr_change_within_width": bool(change_ok),
        "stop": bool(unc_ok or change_ok),
        "flux_runaway": runaway,
        "f_max_jy": bound,
        "reason": reason,
    }


#: Diagnoses of a CLEAN that ran away from the data: its final image is not delivered.
_RUNAWAY_KINDS = ("residual_runaway", "image_runaway")


def _final_stall_warning(nsigma: float, stall: Dict[str, Any], runaway: bool, record_key: str = "final_image") -> str:
    """The warning of a final image whose CLEAN was stopped, worded by the kind of the stop.

    A limit cycle and tclean's own divergence stop leave an image that is delivered, not converged; a runaway
    (``runaway``) leaves one that is not delivered."""
    kind = str(stall.get("kind"))
    cycles = stall.get("cycles")
    after = f"after {cycles} major cycles" if cycles is not None else "after an unknown number of major cycles"
    what = {"model_oscillation": f"the CLEAN at the {nsigma:g} sigma_th step stopped {after} in a limit cycle of "
                                 "the model flux",
            "casa_divergence": f"the CLEAN at the {nsigma:g} sigma_th step stopped {after} on tclean's own "
                               "divergence stop",
            "residual_runaway": f"the CLEAN at the {nsigma:g} sigma_th step stopped {after}: its residual ran away "
                                "from the data",
            "image_runaway": f"the image of the {nsigma:g} sigma_th step ran away from the data"
            }.get(kind, f"the CLEAN at the {nsigma:g} sigma_th step stopped {after}")
    text = f"final image: {what} ({kind}: {stall.get('reason')}); "
    if runaway:
        return text + ("the image is not delivered (made: false" + ("; final.image and final.fits are the selected "
                       "stage's image" if record_key == "final_image" else "") + ")")
    return text + "the image is not converged and its model is not trusted"


def _relabel_needed(field_frames, source_frames) -> bool:
    """Would :func:`relabel_J2000_to_ICRS` change anything?

    ``field_frames``: per-row frame names of the FIELD direction columns
    (one sequence per column); ``source_frames``: those of SOURCE.DIRECTION.
    Frame names come from the MEASINFO keywords (variable-reference codes
    mapped through TabRefTypes/TabRefCodes), never from assumed codes.
    """
    for frames in list(field_frames) + [source_frames or []]:
        if any(str(f) == "J2000" for f in frames):
            return True
    return False


# Start of ALMA Cycle 3 (2015-10-01 00:00 UTC) as an MJD in seconds, the unit
# of the MS TIME columns. ALMA data observed before it carry a J2000 label on
# ICRS numbers (ALMA knowledgebase), which a label-only relabel corrects.
ALMA_CYCLE3_START_MJD_S = float(
    (datetime(2015, 10, 1) - datetime(1858, 11, 17)).days * 86400)


def _relabel_caveat(telescope_names, start_mjd_s: Optional[float]) -> Optional[str]:
    """Why a J2000 label must NOT be relabelled for these data (None when the relabel is right).

    The relabel changes the frame label and keeps the numbers. That is the
    correction for ALMA data observed before Cycle 3 (ICRS numbers labelled
    J2000); for any other data with a J2000 label the numbers are genuine
    J2000 and the relabel would move every direction by the frame bias (up
    to about 23 mas), so those labels are kept.
    """
    names = sorted({str(n).strip().upper() for n in telescope_names})
    reasons = []
    if not names or any(n not in ("ALMA", "ACA") for n in names):
        reasons.append(f"TELESCOPE_NAME {names} is not ALMA")
    if start_mjd_s is None:
        reasons.append("the observation start time is unknown")
    elif float(start_mjd_s) >= ALMA_CYCLE3_START_MJD_S:
        reasons.append("the observation starts on or after 2015-10-01 (ALMA Cycle 3)")
    if not reasons:
        return None
    return ("the J2000 label is kept as genuine J2000: the label-only J2000 -> ICRS relabel is "
            "only right for ALMA data observed before Cycle 3 (ICRS numbers labelled J2000); here "
            + " and ".join(reasons) + " (relabelling genuine J2000 numbers would move them by the "
              "frame bias, up to about 23 mas)")


# ============================================================================
# MS-querying utilities (CASA-dependent)
# ============================================================================

def _require_casa():
    if not _HAS_CASA:
        raise RuntimeError(
            "casatools/casatasks are not available in this Python environment. "
            "AJISAI MS-level operations require CASA. Run from within CASA or "
            "install modular CASA (pip install casatools casatasks)."
            + (f" Import error: {_CASA_IMPORT_ERROR}" if _CASA_IMPORT_ERROR else "")
        )


# ajisai.ms_utils implements MS-level queries directly with casatools.


# Every working file or directory AJISAI removes through _safe_rmtree_path is appended here (path, size, reason);
# run() copies the entries of its own run to justification["deleted_files"], which ASEBI copies to its
# workspace.deleted record ("the path, the size and the reason of what is deleted").
_DELETIONS: List[Dict[str, Any]] = []
_DEFAULT_DELETE_REASON = "stale or temporary working file, removed before it is written again"


def _path_bytes(p: Path) -> int:
    """Total size in bytes of a file or of all files below a directory (unreadable entries count 0)."""
    try:
        if not p.is_dir():
            return int(p.stat().st_size)
    except OSError:
        return 0
    total = 0
    for root, _dirs, files in os.walk(str(p)):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return int(total)


#: The user's inputs (MSs, images, region files) of the calls in progress: :func:`_safe_rmtree_path` refuses to
#: remove them, anything inside them, and any directory that holds them. Set by :func:`_inputs_kept`.
_KEPT_INPUTS: List[str] = []


def _path_ids(path) -> set:
    """What identifies one path: its absolute form as written, with every link resolved, and (when it exists) the
    file itself (device and inode), which also covers other names of the same directory."""
    out = {os.path.abspath(str(path)), os.path.realpath(str(path))}
    try:
        st = os.stat(str(path))
        out.add((st.st_dev, st.st_ino))
    except OSError:
        pass
    return out


def paths_overlap(a, b) -> bool:
    """True when ``a`` and ``b`` are the same file or directory or one lies inside the other, as written or with
    every link resolved. Neither has to exist."""
    def chain(path):
        out = set()
        for q in (os.path.abspath(str(path)), os.path.realpath(str(path))):
            while True:
                out |= _path_ids(q)
                parent = os.path.dirname(q)
                if parent == q:
                    break
                q = parent
        return out
    return bool(_path_ids(a) & chain(b) or _path_ids(b) & chain(a))


def _input_paths(path):
    """Include linked subtables: deleting a previous output could break the input before it is copied."""
    yield path
    seen = set()
    for base, dirs, files in os.walk(path, followlinks=True):
        real = os.path.realpath(base)
        if real in seen:
            dirs.clear()
            continue
        seen.add(real)
        for name in dirs + files:
            child = os.path.join(base, name)
            if os.path.islink(child):
                yield child


def _refuse_own_files(inputs: Sequence[Tuple[str, Any]], files: Sequence[Any], what: str) -> None:
    """ValueError when an input overlaps a file the call writes or removes. ``inputs``: (name, path); ``files``: the
    paths; ``what``: the call, for the message. Checks directory entries without modifying them."""
    for name, path in ((name, p) for name, root in inputs for p in _input_paths(root)):
        for f in files:
            if paths_overlap(path, f):
                raise ValueError(f"[AJISAI] {what}: {name} {path} is one of its own files, {f}, or holds or lies inside "
                                 "it, and would be deleted or overwritten; choose another results_dir (or copy "
                                 "the input elsewhere first)")


@contextlib.contextmanager
def _inputs_kept(paths: Sequence[Any]):
    """While the block runs, :func:`_safe_rmtree_path` refuses to remove ``paths``."""
    added = [str(p) for p in paths]
    _KEPT_INPUTS.extend(added)
    try:
        yield
    finally:
        for p in added:
            _KEPT_INPUTS.remove(p)


def _keeps_inputs(what: str, files: Callable[[str], Sequence[str]], *names: str):
    """Decorator of a function with ``results_dir``: the arguments ``names`` (a path, or a sequence of paths) are its
    inputs (None or "": no input). They must not overlap ``files(results_dir)`` (ValueError before anything is
    written) and are not removed while it runs."""
    def wrap(fn):
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def call(*args, **kwargs):
            given = sig.bind(*args, **kwargs).arguments
            inputs = []
            for n in names:
                v = given.get(n)
                inputs += [(n, str(x)) for x in ([] if v is None else [v] if isinstance(v, (str, os.PathLike)) else v)
                           if str(x)]
            _refuse_own_files(inputs, files(str(given["results_dir"])), what)
            with _inputs_kept([x for _, x in inputs]):
                return fn(*args, **kwargs)
        return call
    return wrap


def _safe_rmtree_path(path, reason: Optional[str] = None) -> None:
    """Remove a path (file or directory) within the workdir safely.

    Raises RuntimeError, and removes nothing, when the path is an input of the
    call in progress, lies inside one or holds one (:func:`paths_overlap`).

    Refuses to operate on paths outside any obvious working directory (i.e.,
    paths that resolve to something like '/' or contain no parent directory
    in the workspace). This is the replacement for the dangerous
    ``os.system("rm -rf sc*")`` calls in the original AJISAI.py.

    What is removed is recorded in the module list ``_DELETIONS`` as
    ``{"path", "bytes", "reason"}`` (``reason`` defaults to a general one); a
    run writes its entries to ``justification["deleted_files"]``.
    """
    p = Path(path)
    if not p.exists() and not p.is_symlink():
        return
    # Refuse paths whose absolute resolution has fewer than 3 parts (e.g. '/', '/tmp')
    resolved = p.resolve()
    if len(resolved.parts) < 3:
        warnings.warn(f"Refusing to rmtree suspicious path: {resolved}")
        return
    for kept in _KEPT_INPUTS:
        if paths_overlap(p, kept):
            raise RuntimeError(f"[AJISAI] refused to remove {p}: it is, holds or lies inside the input {kept}")
    link = p.is_symlink()
    size = p.lstat().st_size if link else _path_bytes(p)
    if p.is_dir() and not link:
        shutil.rmtree(p, ignore_errors=True)
    else:
        try:
            p.unlink()
        except OSError:
            pass
    if os.path.lexists(p):
        warnings.warn(f"[AJISAI] could not remove {p}")
        return
    _DELETIONS.append({"path": str(p.absolute() if link else resolved), "bytes": size,
                       "reason": reason or _DEFAULT_DELETE_REASON})


def _remove_before_write(path, reason=None):
    """Do not let a task resume an old image or reuse a stale table."""
    _safe_rmtree_path(path, reason)
    if os.path.lexists(path):
        raise StorageError(errno.EIO, f"[AJISAI] previous output still present: {path}")


def _split_ms(**kwargs):
    """A failed split can leave a partial MS at the destination."""
    if casatasks.split(**kwargs) is False:
        raise StorageError(errno.EIO, f"[AJISAI] split failed: {kwargs['outputvis']}")


def _safe_rmtree_glob(parent, pattern: str) -> None:
    """Remove paths matching ``pattern`` under ``parent`` (no path traversal)."""
    parent = Path(parent)
    if not parent.is_dir():
        return
    # Strict: pattern must NOT contain '..' or absolute paths
    if ".." in pattern or pattern.startswith("/"):
        warnings.warn(f"Refusing dangerous pattern: {pattern!r}")
        return
    for p in parent.glob(pattern):
        _remove_before_write(p)


def _relabel_column(tb, column: str) -> Dict[str, Any]:
    """Relabel J2000 -> ICRS in one direction column of an open table (numbers unchanged)."""
    mi = _column_measinfo(tb, column)
    if "VarRefCol" in mi:
        refcol = str(mi["VarRefCol"])
        j2000, icrs = code_of_frame(mi, "J2000"), code_of_frame(mi, "ICRS")
        codes = np.asarray(tb.getcol(refcol))
        rows = np.flatnonzero(codes == j2000)
        if rows.size:
            codes = codes.copy()
            codes[rows] = icrs
            tb.putcol(refcol, codes)
        return {"reference": "variable", "ref_column": refcol, "j2000_code": j2000,
                "icrs_code": icrs, "rows_relabelled": [int(r) for r in rows]}
    ref = str(mi.get("Ref", "J2000"))   # casacore's default when no Ref is stored
    if ref == "J2000":
        mi.setdefault("type", "direction")
        mi["Ref"] = "ICRS"
        tb.putcolkeyword(column, "MEASINFO", mi)
        return {"reference": "fixed", "ref": "J2000 -> ICRS (whole column)",
                "rows_relabelled": list(range(tb.nrows()))}
    return {"reference": "fixed", "ref": ref, "rows_relabelled": []}


def relabel_J2000_to_ICRS(msfile: str, verbose: bool = False) -> Dict[str, Any]:
    """
    Relabel J2000 frame entries in FIELD and SOURCE tables to ICRS.

    A label-only change: the numbers are kept, so it
    is right for ALMA data observed before Cycle 3, whose ICRS numbers carry
    a J2000 label, and wrong (by the frame bias, up to about 23 mas) for
    genuine J2000 numbers. Operates in place on the MS; safe to call
    repeatedly (idempotent). The pipeline calls it only on its own copies
    (never on the input MS).

    FIELD PHASE_DIR, DELAY_DIR and REFERENCE_DIR and SOURCE.DIRECTION are
    handled alike: for a variable-reference column the J2000 rows get the
    ICRS code, both codes read from the column's MEASINFO
    TabRefTypes/TabRefCodes; a fixed-reference column labelled J2000 is
    relabelled as a whole. A table that cannot be relabelled is reported
    with a warning and in the returned record (``errors``), never skipped
    silently. A failure of the disk (:func:`is_io_failure`) is raised.

    Parameters
    ----------
    msfile : str
        Measurement set to relabel in place (writable).
    verbose : bool, optional
        Print each relabelled column (default False).

    Returns
    -------
    dict
        ``{"FIELD": {column: record}, "SOURCE": {...}, "errors": [...]}``;
        a table that does not exist has ``{"absent": True}``.

    Raises
    ------
    RuntimeError
        CASA (casatools) is not available.
    """
    _require_casa()
    out: Dict[str, Any] = {"FIELD": {}, "SOURCE": {}, "errors": []}
    tb = casatools.table()
    for table, columns in (("FIELD", ("PHASE_DIR", "DELAY_DIR", "REFERENCE_DIR")),
                           ("SOURCE", ("DIRECTION",))):
        path = msfile + "/" + table
        if not os.path.isdir(path):
            out[table]["absent"] = True
            continue
        try:
            tb.open(path, nomodify=False)
        except Exception as exc:  # recorded and warned, not swallowed
            if is_io_failure(exc):
                raise
            msg = f"relabel_J2000_to_ICRS: cannot open {path}: {exc}"
            out["errors"].append(msg)
            warnings.warn(msg)
            continue
        try:
            for col in columns:
                if col not in tb.colnames():
                    continue
                try:
                    rec = _relabel_column(tb, col)
                except Exception as exc:  # recorded and warned, not swallowed
                    if is_io_failure(exc):
                        raise
                    msg = f"relabel_J2000_to_ICRS: {table}.{col} not relabelled: {exc}"
                    out["errors"].append(msg)
                    warnings.warn(msg)
                    continue
                out[table][col] = rec
                if verbose and rec["rows_relabelled"]:
                    print(f"[AJISAI] {table}.{col}: J2000 -> ICRS "
                          f"({len(rec['rows_relabelled'])} rows, label only)")
        finally:
            tb.close()
    return out


def _max_pixel_world_coords(imagename: str) -> Dict[str, Any]:
    """World coordinates of the brightest pixel in a CASA image.

    Uses casatasks.imstat for the pixel (always succeeds; the max pixel
    always exists) and the image's coordinate system for its direction, in
    radians at the pixel centre (``imstat``'s ``maxposf`` string is rounded
    to milliseconds of time, i.e. up to 15 mas, and is not used).

    Returns
    -------
    dict with keys:
        ra_rad, dec_rad : direction of the pixel centre (radians)
        frame : "ICRS", "J2000", "B1950", etc. (whatever the image declares)
        ra, dec : the same direction as strings (RA hours with ':', Dec
                  degrees with '.'), for the record only
        pixel : the pixel indices from imstat
    """
    _require_casa()
    stats = casatasks.imstat(imagename=imagename, stokes="I")
    pixel = [int(p) for p in np.asarray(stats["maxpos"]).ravel()]
    ia = casatools.image()
    qa = casatools.quanta()
    ia.open(imagename)
    try:
        cs = ia.coordsys()
        try:
            world = cs.toworld([float(p) for p in pixel], "m")["measure"]["direction"]
        finally:
            cs.done()
    finally:
        ia.close()
    ra_rad = float(qa.convert(world["m0"], "rad")["value"]) % (2.0 * math.pi)
    dec_rad = float(qa.convert(world["m1"], "rad")["value"])
    frame = str(world["refer"]).upper()
    ra, dec = rad_to_radec(ra_rad, dec_rad, precision=7).split()
    return {"ra_rad": ra_rad, "dec_rad": dec_rad, "frame": frame, "ra": ra, "dec": dec,
            "pixel": pixel}


def _median_interval(intervals: Any, field_ids: Any, field: Optional[Any]) -> float:
    """Median INTERVAL (s) of the rows of the field ``field`` (a FIELD_ID); of every row when ``field`` is None,
    is not a field id, or selects no row (the fallback of :func:`_compute_avg_integration_time`)."""
    intervals = np.asarray(intervals, dtype=float)
    try:
        fid = int(str(field).strip()) if field is not None else None
    except ValueError:
        fid = None
    if fid is not None:
        sel = intervals[np.asarray(field_ids).astype(int) == fid]
        if sel.size:
            return float(np.median(sel))
    return float(np.median(intervals))


def _compute_avg_integration_time(vis: str, field: Optional[str] = None) -> float:
    """Average per-integration (dump) time from listobs metadata.

    Used to resolve solint expressions like '6*IT'. Returns seconds.
    Note: despite its position in CASA's listobs output (under each scan),
    'IntegrationTime' is the per-dump time, not the scan duration.
    """
    _require_casa()
    metadata = casatasks.listobs(vis=vis, verbose=True, intent="OBSERVE_TARGET#ON_SOURCE")
    times = []
    for key, val in metadata.items():
        if not key.startswith("scan"):
            continue
        # listobs scan entries: {scan_id: {field_id_str: {..., 'IntegrationTime': N}}}
        for subkey, info in val.items():
            if isinstance(info, dict) and "IntegrationTime" in info:
                if field is None or str(info.get("FieldId", subkey)) == str(field):
                    times.append(info["IntegrationTime"])
    if not times:
        # Fallback: read INTERVAL column directly from MAIN
        tb = casatools.table()
        tb.open(vis)
        try:
            intervals = tb.getcol("INTERVAL")
            field_ids = tb.getcol("FIELD_ID")
        finally:
            tb.close()
        if intervals.size == 0:
            raise RuntimeError(f"Could not determine integration time for {vis}")
        return _median_interval(intervals, field_ids, field)
    return float(np.mean(times))


def _is_mosaic_fields(field: Any) -> bool:
    """True when ``AJISAIConfig.field`` asks for every field (MOSAIC_FIELDS)."""
    return field is not None and str(field).strip() == MOSAIC_FIELDS


def mosaic_pointing_groups(directions: Sequence[Tuple[float, float]],
                           tol_arcsec: float = MOSAIC_POINTING_TOL_ARCSEC) -> List[List[int]]:
    """Indices of ``directions`` ((ra, dec) in rad) grouped into pointings: a direction within ``tol_arcsec`` of a
    group's first direction joins it (great-circle separation), the groups in order of their first member (pure)."""
    tol = float(tol_arcsec) * np.pi / 180.0 / 3600.0
    groups: List[List[int]] = []
    for k, (ra, dec) in enumerate(directions):
        for g in groups:
            ra0, dec0 = directions[g[0]]
            h = (np.sin((dec - dec0) / 2.0) ** 2 + np.cos(dec) * np.cos(dec0) * np.sin((ra - ra0) / 2.0) ** 2)
            if 2.0 * np.arcsin(min(1.0, float(np.sqrt(max(0.0, h))))) <= tol:
                g.append(k)
                break
        else:
            groups.append([k])
    return groups


def list_target_fields(vis: str, intent: str = "OBSERVE_TARGET#ON_SOURCE") -> List[Dict]:
    """Target fields of a measurement set (requires CASA).

    Parameters
    ----------
    vis : str
        Measurement set (only read).
    intent : str, optional
        Scan intent of the targets (default ``"OBSERVE_TARGET#ON_SOURCE"``).
        If the intent lookup fails (e.g. the MS has no such intent), every
        field with scans is returned instead.

    Returns
    -------
    list
        One dictionary ``{"id": "0", "name": "target"}`` per field, sorted by
        field ID (the ID as a string). Names can repeat, so include the ID in
        the project name of independent runs; every run then gets its own
        work directory::

            for f in list_target_fields(vis):
                cfg = AJISAIConfig(vis=vis, field=f["id"],
                                   projname=f"run_{f['id']}_{f['name']}")
                AJISAI(cfg).run()

    Raises
    ------
    RuntimeError
        CASA (casatools) is not available.
    """
    _require_casa()
    msmd = casatools.msmetadata()
    msmd.open(vis)
    try:
        try:
            field_ids = msmd.fieldsforintent(intent)
        except Exception:
            # Fallback: any field that has rows in MAIN
            field_ids = msmd.fieldsforscans(msmd.scannumbers())
        names = msmd.fieldnames()
        out = []
        for fid in sorted(set(int(f) for f in field_ids)):
            out.append({"id": str(fid), "name": str(names[fid])})
        return out
    finally:
        msmd.close()


# Antenna row queries are
# provided by ajisai_ms_utils and re-exported above for backward compatibility.


def refant_geometry(positions: np.ndarray, present: Optional[Sequence[bool]] = None):
    """Centre and distances for the reference-antenna rule (pure).

    ``positions``: (n, 3) ITRF X, Y, Z in metres, one row per ANTENNA id; ``present``: which antennas have rows
    in the MAIN table (None: all). Returns ``(centre, dist)``: the centroid over the antennas with data (all of them
    when none has) and every antenna's 3-D distance to it, ``|p - centre|``. An antenna without rows has no data to
    calibrate with and does not pull the centre. The 3-D distance replaces the one in the ITRF X-Y plane, which is the equatorial plane and not the
    array's horizontal one (2 km due north of the centroid at the ALMA latitude counted as 0.78 km).
    """
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    mask = np.ones(len(pos), dtype=bool) if present is None else np.asarray(present, dtype=bool)
    if not mask.any():
        mask = np.ones(len(pos), dtype=bool)
    centre = pos[mask].mean(axis=0)
    return centre, np.linalg.norm(pos - centre, axis=1)


def select_refant(
    vis: str,
    strategy: str = "hybrid",
    flag_threshold: float = 0.25,
    manual: Optional[Union[str, int]] = None,
    field: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Select a reference antenna using one of four strategies.

    Strategies:
        "hybrid" (default):
            1. Compute per-antenna flag fraction.
            2. Keep antennas with flag_fraction < flag_threshold.
            3. Among the kept set, pick the one closest (3-D distance, see
               :func:`~ajisai.core.refant_geometry`) to the geometric center of the
               antennas that have data.
            4. If the kept set is empty, choose the antenna with data
               nearest that centre, without the flag filter (as
               "geometric_center"; antennas without data are never chosen
               when any antenna has data).
        "geometric_center":
            The antenna with data nearest to the 3-D centroid of the antennas
            with data.
        "flag_stats":
            Lowest flag fraction (ignoring position).
        "manual":
            Use the specified row or name. Repeated names use hybrid on matching rows with data.

    Parameters
    ----------
    vis : str
        Measurement set (only read; requires CASA).
    strategy : str, optional
        ``"hybrid"`` (default), ``"geometric_center"``, ``"flag_stats"`` or
        ``"manual"``.
    flag_threshold : float, optional
        Candidates have a flagged fraction strictly below this value
        (``"hybrid"``, and repeated names under ``"manual"``; default 0.25).
    manual : str or int, optional
        ANTENNA row or name for ``"manual"``.
    field : str, optional
        Field selection of both the centroid and flag counts (None: every field).

    Returns
    -------
    dict
        ``refant`` (name), ``refant_id`` and ``chosen_index`` (ANTENNA row),
        ``strategy``, ``flag_threshold``, ``fallback_used``, ``reason``; per
        antenna ``antenna_names``, ``antenna_stations``, ``antenna_x``,
        ``antenna_y``, ``antenna_z`` (ITRF, m), ``antenna_flag_frac`` (zeros
        when the flags were not counted), ``antenna_has_data`` and
        ``antenna_dist_from_center`` (None for antennas without data);
        ``center_xy``, ``center_xyz``, ``distance_metric`` and
        ``antenna_row_counts`` (None when the flags were not counted). The
        record feeds the justification log and the reference-antenna figure.

    Raises
    ------
    ValueError
        An unknown strategy; a manual row or name that does not exist, or a
        repeated name none of whose rows has data; no antenna with data while
        antenna names repeat.
    RuntimeError
        CASA (casatools) is not available.
    """
    _require_casa()
    names, stations, positions = get_antenna_rows(vis)
    xyz = np.array([np.asarray(p, dtype=float)[:3] for p in positions])
    xs, ys = xyz[:, 0], xyz[:, 1]
    matches = [a for a, name in enumerate(names) if name == manual] if strategy == "manual" else []
    counts = None
    if strategy in ("hybrid", "flag_stats") or len(matches) > 1:
        counts = get_antenna_flag_counts(vis, field=field)
    if field is not None and counts is not None:
        present = np.array([total > 0 for total, _ in counts])
    else:
        with_rows = get_antenna_ids_with_rows(vis) if field is None else get_antenna_ids_with_rows(vis, field)
        present = np.array([i in with_rows for i in range(len(names))])
    if not present.any() and len(set(names)) < len(names) and strategy != "manual":
        raise ValueError("no antenna row with data for reference selection")
    centre, dist = refant_geometry(xyz, present)
    cx, cy = float(centre[0]), float(centre[1])
    if present.any():
        dist = np.where(present, dist, np.inf)      # an antenna without data is never the reference

    if counts is not None:
        flags = np.array(flag_fractions_by_id(counts))
    else:
        flags = np.zeros(len(names))

    if strategy == "manual":
        fallback_used = False
        reason = "user-specified (strategy='manual')"
        if isinstance(manual, (int, np.integer)) and not isinstance(manual, bool) and 0 <= manual < len(names):
            idx = int(manual)
        elif len(matches) == 1:
            idx = matches[0]
        elif matches:
            eligible = [a for a in matches if present[a]]
            if not eligible:
                raise ValueError(f"no row of antenna {manual!r} has data")
            filtered = [a for a in eligible if flags[a] < flag_threshold]
            fallback_used = not filtered
            idx = min(filtered or eligible, key=lambda a: dist[a])
            rule = "no row below threshold" if fallback_used else f"flag fraction < {flag_threshold}"
            reason = (f"user-specified name {manual!r} matches rows {matches}; hybrid chose row {idx} "
                      f"nearest the centre among matching rows with data ({rule})")
        else:
            raise ValueError(f"strategy='manual' requires a valid antenna row or name from {names!r}")
        chosen = names[idx]

    elif strategy == "geometric_center":
        idx = int(np.argmin(dist))
        chosen = names[idx]
        reason = "geometric center of the antennas with data, 3-D distance (no flag filter)"
        fallback_used = False

    elif strategy == "flag_stats":
        if present.any():
            idx = int(np.argmin(np.where(present, flags, np.inf)))
        else:
            idx = int(np.argmin(flags))
        chosen = names[idx]
        reason = f"minimum flag fraction = {flags[idx]:.3f}"
        fallback_used = False

    elif strategy == "hybrid":
        candidate_mask = (flags < flag_threshold) & present
        if candidate_mask.sum() == 0:
            # Fallback: pure geometric center
            idx = int(np.argmin(dist))
            chosen = names[idx]
            reason = (f"no antenna has flag_fraction < {flag_threshold:.2f}; "
                      f"fell back to geometric_center for the selected data")
            fallback_used = True
        else:
            # Among candidates: nearest to geometric center
            cand_dist = np.where(candidate_mask, dist, np.inf)
            idx = int(np.argmin(cand_dist))
            chosen = names[idx]
            reason = (f"hybrid: nearest to the geometric center (3-D distance) among "
                      f"{int(candidate_mask.sum())} antennas with "
                      f"flag_fraction < {flag_threshold:.2f}")
            fallback_used = False
    else:
        raise ValueError(f"Unknown refant strategy: {strategy!r}")

    return {
        "refant": chosen,
        "strategy": strategy,
        "flag_threshold": flag_threshold,
        "fallback_used": fallback_used,
        "reason": reason,
        "antenna_names": names,
        "antenna_x": xs.tolist(),
        "antenna_y": ys.tolist(),
        "antenna_flag_frac": flags.tolist(),
        "antenna_z": xyz[:, 2].tolist(),
        "antenna_has_data": present.tolist(),
        "antenna_dist_from_center": [float(d) if np.isfinite(d) else None for d in dist],
        "distance_metric": "3-D distance to the centroid of the antennas with data (ITRF, metres)",
        "center_xy": (cx, cy),
        "center_xyz": (float(centre[0]), float(centre[1]), float(centre[2])),
        "chosen_index": idx,
        "refant_id": idx,
        "antenna_stations": stations,
        "antenna_row_counts": counts,
    }


# ============================================================================
# Main class
# ============================================================================

class AJISAI:
    """Automated Justification-based Imaging and Self-calibration.

    **Design philosophy**

    - Fire-and-forget: user provides minimal input, AJISAI does the rest.
    - Justification-based: the main decisions are logged with their reasons.
    - Subclassable: each strategy step is an overridable method.

    **Typical usage**

    .. code-block:: python

       cfg = AJISAIConfig(vis="data.ms")
       aj = AJISAI(cfg).run()
       print(aj.best_image, aj.justification)

    **Overriding the reference antenna selection**

    .. code-block:: python

       class MyAJISAI(AJISAI):
           def select_refant(self):
               return select_refant(self.cfg.vis, strategy="manual", manual=0)
       MyAJISAI(cfg).run()

    Attributes
    ----------
    cfg : AJISAIConfig
        The configuration of the run.
    workdir : pathlib.Path or None
        Output directory, set by :meth:`run`.
    metrics : list
        One dictionary per image (the rows of ``metrics.csv``).
    stages : list
        Per-stage records (stage 0 = no self-calibration): data and stage MS,
        image and model, and for later stages the solve record
        (:data:`SOLVE_INFO_KEYS`).
    best_image, best_fits : str or None
        CLEAN image of the selected stage (``.image.tt0`` for several Taylor
        terms) and its FITS export.
    best_metric_value : float or None
        Value of the configured metric of that image (dynamic range by
        default).
    final_ms : str or None
        The delivered DATA-only measurement set.
    final_image, final_fits : str or None
        The delivered image and its FITS export.
    justification : dict
        The record written to ``justification.json``.
    """

    def __init__(self, config: AJISAIConfig, progress: Optional[Callable[[Dict[str, Any]], None]] = None,
                 halves: Optional[StageHalfReader] = None):
        """Prepare a run. No data are read or files written until :meth:`run`.

        Parameters
        ----------
        config : AJISAIConfig
            Run configuration recorded in ``justification.json``.
        progress : callable, optional
            Receives one dictionary per progress event (``start``, ``noise``,
            ``stage``, ``best``, ``final_image``, ``end``; each with ``time``,
            ``elapsed_s`` and ``event``). Once the work directory exists, the same
            events are appended to ``progress.jsonl``. If the callback fails,
            AJISAI warns once and continues the run.
        halves : StageHalfReader, optional
            ``halves(image_path, tmpdir) -> (residual_a, residual_b, psf_paths)``:
            a callable that takes the stage image path and a temporary directory
            and returns the two D−M residual planes of the split data (on the
            stage image's grid) and the PSF paths for the full data set, half A
            and half B. Used by the split-data test of mask-growth candidates; a
            split failure is recorded in the candidate's growth decision.
        """
        self.cfg: AJISAIConfig = config
        # ASEBI_API 2: progress events while the run goes on (see _progress); a callable, not a config
        # field, so that the configuration recorded in justification.json stays plain data
        self._progress_cb = progress
        self._halves = halves
        self._reset_run()

    def _reset_run(self):
        self._progress_warned = False
        self._t0 = time.time()
        # Mutable state populated during run()
        self.metrics: List[Dict[str, Any]] = []
        self.justification: Dict[str, Any] = {
            "ajisai_version": __version__,
            "casa_version": _casa_version_string(),
            "casa_log": _casa_log_path(),
            "started_at": None,
            "finished_at": None,
            "input_config": asdict(self.cfg),
            "derived": {},
            "iterations": [],
            "stages": [],
            "checks": [],
            "best": None,
            "final_ms": None,
            "final_image": None,
        }
        self._derived: Dict[str, Any] = {}
        self.workdir: Optional[Path] = None
        self.best_image: Optional[str] = None
        self.best_fits: Optional[str] = None
        self.best_metric_value: Optional[float] = None
        # Per-stage records (stage 0 = no self-cal): data and stage MS, image
        # and model, and for stages >= 1 the solve information ("solve", see
        # SOLVE_INFO_KEYS). Also written to justification.json ("stages").
        self.stages: List[Dict[str, Any]] = []
        # DATA-only MS of the selected stage, and the final (deep) image.
        self.final_ms: Optional[str] = None
        self.final_image: Optional[str] = None
        self.final_fits: Optional[str] = None
        # ImagingConfig.mask_growth="sfg": the grower of the copy of the user's CRTF (made at the first tclean)
        self._sfg = None
        # ... and the text of the CRTF copy each stage CLEAN read, by image base (see _sfg_remake_after_undo)
        self._sfg_mask_of: Dict[str, str] = {}

    # ----------------------------------------------------------------------
    # Public API
    # ----------------------------------------------------------------------
    def run(self) -> "AJISAI":
        """Top-level pipeline orchestrator.

        **Pipeline order**

        1. Validate inputs.
        2. Set up working directory.
        3. Inspect MS (refant, frequency, integration time, etc.); the input
           MS is only read (a relabelled copy is made if needed).
        4. Compute imaging parameters (cell from u_max, imsize from the
           primary beam of the smallest dish).
        5. Make dirty image (beam and peak); check that tclean grids all the
           data (a natural-weighted reference image without reffreq: the
           frequency range and sumwt).
        6. Apply phase shift if requested (off by default).
        7. Measure the thermal noise sigma_th on a signal-free dirty image.
        8. Derive the multiscale scales from the beam and the mask region.
        9. Make initial CLEAN image (iteration 0).
        10. Self-calibrate (each stage on a temporary copy of the previous
            stage's MS; stage MSs are kept). ``schedule.mode="data"``
            (default): phase stages decided from the data (stage 1 one
            solution per EB, then G1/G2 on candidate intervals, at most three
            main stages, then, when eligible, a per-spw constants stage and
            up to five re-solves); ``mode="fixed"``: every step of
            ``schedule.steps``.
        11. Select the best stage: the last accepted one (``mode="data"``),
            or by ``quality_metric`` (``mode="fixed"``).
        12. Write the DATA-only ``final_selfcal.ms`` of that iteration and
            make the final (deep) image from it.
        13. ``schedule.amplitude="conditional"`` (mode "data"): the amplitude
            stage on the final product (:func:`selfcal_amplitude`), the final
            image remade from the pre-stage final model and the checks after
            it.
        14. Write summary CSV, summary PNG, and justification JSON.

        Returns
        -------
        AJISAI
            This instance, with ``best_image``, ``final_ms``, ``final_image``,
            ``stages``, ``metrics`` and ``justification`` filled in.

        Raises
        ------
        FileNotFoundError
            ``vis`` does not exist.
        ValueError
            An invalid configuration (checked before any file is written) or
            a field selection that the MS does not contain.
        RuntimeError
            CASA is not available, or a step failed, e.g. a self-calibration
            CLEAN stopped by the convergence watch.

        An error found before the output directory is made (a missing ``vis``,
        an invalid configuration, an input that the run would delete) writes
        no file. Once the output directory is set up, AJISAI tries to
        record a failure in ``justification.json`` with ``error`` = {``type``,
        ``message``}. A write failure can leave a previous record in place.
        """
        if self.justification.get("started_at") is not None:
            self._reset_run()
            self._sc = {}
            self._watch_not_judged_warned = False
        with _inputs_kept([self.cfg.vis] + [p for _, p in self._other_inputs()]):
            return self._run()

    def _run(self) -> "AJISAI":
        """The steps of :meth:`run`."""
        self.justification["started_at"] = datetime.utcnow().isoformat() + "Z"
        self._t0 = time.time()
        n_deleted0 = len(_DELETIONS)
        if self.cfg.show_banner:
            self._print_banner()
        failed: Optional[str] = None
        try:
            self._validate_inputs()
            self._setup_workdir()
            self._progress("start", vis=str(self.cfg.vis), mode=self.cfg.schedule.mode, ajisai_version=__version__)
            self._inspect_ms()
            self._compute_imaging_params()
            self._make_dirty_image()
            self._check_reference_image()
            self._apply_phase_shift_if_requested()
            self._measure_noise()
            self._progress("noise", sigma_th_jy=self._derived.get("sigma_th"))
            self._compute_scales()
            self._make_initial_clean()
            if self.cfg.schedule.mode == "fixed":
                for i, step in enumerate(self.cfg.schedule.steps, 1):
                    self._run_iteration(i, step)
            else:
                self._run_data_driven()
            if self._sfg is not None:
                # SFG: the stage loop is over; a growth not yet confirmed is undone before the final image reads the copy
                self._sfg({"event": "stages_done"})
                self.justification["mask_growth"] = self._sfg_summary()
            self._select_best()
            # SFG: the selected stage's image is not one CLEANed in a growth that was undone
            self._sfg_remake_after_undo(self._selected_stage())
            self._progress("best", **dict(_scalars(self.justification.get("best")),
                                          best_stage=self.selfcal_summary().get("best_stage")))
            self._write_final_ms()
            self._make_final_image()
            self._progress("final_image", **dict(_scalars(self.justification.get("final_image")), image=self.final_image))
            if self.cfg.schedule.mode == "data":
                self._amplitude_stage()
            self._write_summary()
        except BaseException as ex:
            failed = f"{type(ex).__name__}: {ex}"
            self.justification["error"] = {"type": type(ex).__name__, "message": str(ex)}
            raise
        finally:
            self.justification["finished_at"] = datetime.utcnow().isoformat() + "Z"
            self.justification["deleted_files"] = [dict(d) for d in _DELETIONS[n_deleted0:]]
            if self._sfg is not None:
                # SFG: a run that stops undoes the growth its last CLEAN read (this event never raises)
                self._sfg({"event": "end", "ok": failed is None, "error": failed})
                self.justification["mask_growth"] = self._sfg_summary()
            try:
                self._write_justification_json()
            except Exception as err:
                if failed is None:
                    failed = f"{type(err).__name__}: {err}"
                    raise
                warnings.warn(f"Could not record the run failure in justification.json: {err}")
            finally:
                self._progress("end", ok=failed is None, error=failed)
        return self

    # ----------------------------------------------------------------------
    # Progress events (ASEBI_API 2)
    # ----------------------------------------------------------------------
    def _progress(self, event: str, **data: Any) -> None:
        """One progress event while the run goes on: a line of ``progress.jsonl`` in the work directory (once it
        exists) and the ``progress`` callable given to the constructor, if any. Events: start, noise, stage (one
        per stage record, with the image statistics, the solution interval and the CLEAN iterations), best,
        final_image, end. Never raises: a failing callable is warned about once and the run goes on."""
        rec: Dict[str, Any] = {"time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                               "elapsed_s": round(time.time() - self._t0, 1), "event": str(event)}
        rec.update({k: v for k, v in _jsonable(data).items() if k not in rec})
        wd = getattr(self, "workdir", None)
        if wd is not None:
            try:
                with open(Path(wd) / PROGRESS_FILE, "a") as f:
                    f.write(json.dumps(rec, default=str) + "\n")
            except (OSError, TypeError, ValueError):
                pass
        if self._progress_cb is not None:
            try:
                self._progress_cb(dict(rec))
            except Exception as ex:  # noqa: BLE001 -- the caller's sink must never stop the self-cal
                if not self._progress_warned:
                    warnings.warn(f"[AJISAI] the progress callable failed ({type(ex).__name__}: {ex}); "
                                  "events still go to progress.jsonl")
                    self._progress_warned = True

    def _stage_progress(self, stage: Dict[str, Any]) -> Dict[str, Any]:
        """The event of one stage record: label and status, the statistics of its iteration record (appended just
        before the stage record) and the iterations of its CLEAN (the convergence watch)."""
        its = self.justification.get("iterations") or []
        it = its[-1] if its else {}
        if it.get("iteration") not in (None, stage.get("stage")) and it.get("label") != stage.get("label"):
            it = {}
        out: Dict[str, Any] = {"stage": stage.get("stage"), "label": stage.get("label"),
                               "status": stage.get("status")}
        for k in ("solint", "solint_s", "peak_jy_beam", "rms_jy_beam", "snr", "dynamic_range", "threshold_jy",
                  "n_gaincal_solutions", "anomaly_reason"):
            if it.get(k) is not None:
                out[k] = it[k]
        base = stage.get("image_base")
        for c in reversed(self.justification.get("checks") or []):
            if base and c.get("kind") == "clean_watch" and c.get("image_base") == base:
                out["clean_iterations"] = c.get("iterations")
                out["clean_major_cycles"] = c.get("major_cycles")
                break
        return out

    # ----------------------------------------------------------------------
    # Banner
    # ----------------------------------------------------------------------
    @staticmethod
    def _print_banner() -> None:
        """Print the AJISAI ASCII banner. Called from run() by default."""
        print("--------------------------------------")
        print(r"""
    _         _  ___  ____      _     ___
   / \       | ||_ _|/ ___|    / \   |_ _|
  / _ \   _  | | | | \___ \   / _ \   | |
 / ___ \ | |_| | | |  ___) | / ___ \  | |
/_/   \_\ \___/ |___||____/ /_/   \_\|___|

ALMA
Justification-based
Imaging
Self-calibration and
Automation
Infrastructure
        """)
        print("--------------------------------------")
        print(f"  AJISAI version {__version__}")
        print("--------------------------------------")

    # ----------------------------------------------------------------------
    # Overridable strategy hooks (Phase 1 surface)
    # ----------------------------------------------------------------------
    def select_refant(self) -> Dict[str, Any]:
        """Choose reference antenna. Override for custom strategies."""
        return select_refant(
            vis=self.cfg.vis,
            strategy=self.cfg.refant_strategy,
            flag_threshold=self.cfg.refant_flag_threshold,
            manual=self.cfg.refant_manual,
            field=(self._field_opt() if "resolved_field_id" in self._derived else
                   None if _is_mosaic_fields(self.cfg.field) else self.cfg.field),
        )

    def compute_image_stats(self, fitsfile: str, rms_method: Optional[str] = None) -> Dict[str, Any]:
        """Compute peak, RMS, SNR and DR of an image with the configured RMS settings. Override for custom metrics.

        Parameters
        ----------
        fitsfile : str
            Path to a FITS image.
        rms_method : str, optional
            Overrides ``AJISAIConfig.rms_method`` (the signal-free noise image uses "mad": nothing to exclude).

        Returns
        -------
        dict
            The record of :func:`compute_image_stats` (with ``peak_tracking`` when the run tracks the peak).
        """
        return compute_image_stats(
            fitsfile=fitsfile,
            rms_method=rms_method or self.cfg.rms_method,
            _peak_context=getattr(self, "_peak_context", None),
            exclude_factor=self.cfg.rms_exclude_beam_factor,
            sigma=self.cfg.rms_sigma,
            maxiters=self.cfg.rms_maxiters,
            target_radius_arcsec=self.cfg.rms_target_radius_arcsec,
            min_beams=(self.cfg.rms_min_beams if (rms_method or self.cfg.rms_method) == "sigma_clip_excl" else None),
        )

    def select_best_iteration(self) -> int:
        """Pick the best iteration index by DR (or SNR). Skipped iterations
        (no image produced) are excluded automatically since their metric is None.
        Returns the index into :attr:`metrics`, or -1 when no iteration has a
        finite value.

        Anomalous iterations (status='anomaly') are NOT filtered out — if they
        happen to have the highest DR, they are still selected. The user can
        inspect the justification log to understand the anomaly. This is
        consistent with the "all iterations complete + DR best + log only" design.
        """
        metric_key = "dynamic_range" if self.cfg.quality_metric == "dynamic_range" else "snr"
        best_i = -1
        best_v = -np.inf
        for i, m in enumerate(self.metrics):
            v = m.get(metric_key)
            if v is None or not np.isfinite(v):
                continue
            if v > best_v:
                best_v = v
                best_i = i
        return best_i

    # ----------------------------------------------------------------------
    # Internal pipeline methods
    # ----------------------------------------------------------------------
    def _validate_inputs(self) -> None:
        cfg = self.cfg
        if not os.path.exists(cfg.vis):
            raise FileNotFoundError(f"vis not found: {cfg.vis}")
        if cfg.refant_strategy == "manual" and cfg.refant_manual is None:
            raise ValueError("refant_strategy='manual' requires refant_manual to be set")
        # rms_method validation
        if cfg.rms_method == "annulus":
            radius = cfg.rms_target_radius_arcsec
            if radius is None:
                raise ValueError(
                    "rms_method='annulus' requires rms_target_radius_arcsec (inner "
                    "radius of the off-source annulus, in arcsec) to be set"
                )
            if not radius > 0:
                raise ValueError(
                    f"rms_target_radius_arcsec must be positive; got {radius!r}"
                )
            warnings.warn(
                "rms_method='annulus' is the legacy method; consider switching to "
                "'sigma_clip_excl' (the validated default, which needs no target radius)."
            )
        elif cfg.rms_target_radius_arcsec is not None:
            warnings.warn(
                f"rms_target_radius_arcsec is set but rms_method={cfg.rms_method!r}; "
                "the radius is only used by rms_method='annulus' and will be ignored."
            )
        # quality_metric ("snr" is accepted as the name of the metric "peak_snr" reads)
        if cfg.quality_metric not in ("dynamic_range", "peak_snr", "snr"):
            raise ValueError(
                f"quality_metric must be 'dynamic_range' or 'peak_snr'; got {cfg.quality_metric!r}"
            )
        # caller
        if cfg.caller not in ("user", "asebi"):
            raise ValueError(f"caller must be 'user' or 'asebi'; got {cfg.caller!r}")
        # mask_mode validation
        valid_modes = ("auto-multithresh", "interactive", "user", "none")
        if cfg.imaging.mask_mode not in valid_modes:
            raise ValueError(
                f"imaging.mask_mode must be one of {valid_modes}; "
                f"got {cfg.imaging.mask_mode!r}"
            )
        if cfg.imaging.mask_mode == "interactive" and cfg.caller == "asebi":
            raise ValueError(
                "mask_mode='interactive' is refused when caller='asebi' (viewer-free "
                "operation); give a CRTF region file with mask_mode='user' instead"
            )
        if cfg.on_iter_anomaly not in ITER_ANOMALY_ACTIONS:
            raise ValueError(f"on_iter_anomaly must be one of {ITER_ANOMALY_ACTIONS}; got {cfg.on_iter_anomaly!r} "
                             "(an anomaly is recorded and warned about; it does not stop the run)")
        self._validate_imaging_config()
        self._validate_schedule()
        self._validate_phase_interp()
        self._check_inputs_are_not_products()
        if cfg.imaging.mask_mode == "interactive":
            ver = _casa_version_string()
            warnings.warn(
                f"mask_mode='interactive' requires CASA <= 6.6 because the "
                f"casaviewer GUI was removed in CASA 6.7+. Detected CASA "
                f"version: {ver}. If interactive tclean fails to open, switch "
                f"to mask_mode='auto-multithresh' (default) or 'user' with a "
                f"pre-made mask file."
            )
        if cfg.imaging.mask_mode == "user" and not cfg.imaging.user_mask:
            raise ValueError(
                "imaging.mask_mode='user' requires imaging.user_mask to be set "
                "to the path of a pre-made mask file"
            )
        if cfg.imaging.mask_mode == "user" and os.path.isfile(cfg.imaging.user_mask):
            with open(cfg.imaging.user_mask, "r", errors="replace") as fh:
                first = fh.readline()
            if not first.lstrip().startswith("#CRTF"):
                raise ValueError(
                    f"imaging.user_mask {cfg.imaging.user_mask!r} is a file but not a CRTF "
                    f"region file (its first line must start with '#CRTF'); give a CRTF "
                    f"file or a CASA mask image"
                )
        mask_growth = cfg.imaging.mask_growth
        if mask_growth not in MASK_GROWTH_MODES:
            raise ValueError(f"imaging.mask_growth must be one of {MASK_GROWTH_MODES}; got {mask_growth!r}")
        if mask_growth == "sfg":
            if cfg.imaging.mask_mode != "user":
                raise ValueError(
                    f"imaging.mask_growth='sfg' grows a user CRTF and needs mask_mode='user'; got "
                    f"mask_mode={cfg.imaging.mask_mode!r} (not available with auto-multithresh, interactive or none)")
            if not os.path.isfile(cfg.imaging.user_mask):
                raise ValueError(
                    f"imaging.mask_growth='sfg' needs user_mask to be a CRTF region file (a text file whose first "
                    f"line starts with '#CRTF'); {cfg.imaging.user_mask!r} is not a file (a CASA mask image or a "
                    f"missing path)")
            if cfg.schedule.mode != "data":
                raise ValueError("imaging.mask_growth='sfg' grows the mask after the accepted stages of "
                                 f"schedule.mode='data'; got schedule.mode={cfg.schedule.mode!r}")
        search = tuple(getattr(cfg.imaging, "mask_growth_search", ()) or ())
        if search:
            if mask_growth != "sfg":
                raise ValueError("imaging.mask_growth_search is run by SFG and needs mask_growth='sfg'; got "
                                 f"mask_growth={mask_growth!r}")
            if not all(isinstance(f, (int, np.integer)) and int(f) >= 1 for f in search):
                raise ValueError(f"imaging.mask_growth_search must be smoothing factors >= 1 (integers); got {search!r}")
        if getattr(cfg.imaging, "mask_growth_search_detached_at_level", False):
            if not isinstance(cfg.imaging.mask_growth_search_detached_at_level, bool):
                raise ValueError("imaging.mask_growth_search_detached_at_level must be True or False; got "
                                 f"{cfg.imaging.mask_growth_search_detached_at_level!r}")
            if not search:
                raise ValueError("imaging.mask_growth_search_detached_at_level is a rule of the stage search and needs "
                                 "mask_growth_search (its factors); got mask_growth_search=()")
        cand = getattr(cfg.imaging, "mask_growth_candidates", None)
        if cand:
            if mask_growth != "sfg":
                raise ValueError("imaging.mask_growth_candidates is tested by SFG and needs mask_growth='sfg'; got "
                                 f"mask_growth={mask_growth!r}")
            paths = list(cand.values()) if isinstance(cand, dict) else [cand]
            if isinstance(cand, dict) and not all(isinstance(k, str) and k for k in cand):
                raise ValueError(f"imaging.mask_growth_candidates: the origins must be non-empty names; got {list(cand)!r}")
            for c in paths:
                if not isinstance(c, str) or not os.path.isfile(c):
                    raise ValueError(f"imaging.mask_growth_candidates {c!r} is not a file (a CRTF region file)")
                with open(c, "r", errors="replace") as fh:
                    if not fh.readline().lstrip().startswith("#CRTF"):
                        raise ValueError(f"imaging.mask_growth_candidates {c!r} is not a CRTF region file (its first "
                                         "line must start with '#CRTF')")
        # plot options
        if cfg.plots.images_center not in ("phase", "peak"):
            raise ValueError(
                f"plots.images_center must be 'phase' or 'peak'; got {cfg.plots.images_center!r}"
            )
        for name in ("images_gamma", "images_gamma2"):
            val = getattr(cfg.plots, name)
            if val is not None and not val > 0:
                raise ValueError(f"plots.{name} must be positive; got {val!r}")
        # phase_center validation
        if cfg.phase_center is not None:
            if not isinstance(cfg.phase_center, tuple) or len(cfg.phase_center) != 3:
                raise ValueError(
                    "phase_center must be a 3-tuple (ra, dec, frame); "
                    f"got {cfg.phase_center!r}"
                )
            ra, dec, frame = cfg.phase_center
            if not isinstance(ra, str) or not isinstance(dec, str):
                raise ValueError(
                    "phase_center RA and Dec must be strings (RA in hours, Dec in "
                    "degrees), e.g. ('16:25:45.0', '-24:12:23.0', 'ICRS') or "
                    f"('16h25m45.0s', '-24d12m23.0s', 'ICRS'); got ({ra!r}, {dec!r})"
                )
            if not isinstance(frame, str) or frame.upper() not in SKY_FRAMES:
                raise ValueError(
                    f"phase_center frame must be 'ICRS' or 'J2000'; got {frame!r}"
                )
            # Parsed here, not by CASA: CASA reads a ':'-separated Dec as hours
            # ('-24:12:23.0' -> Dec -3.1 deg). Only radians are passed on.
            try:
                ra_rad, dec_rad = parse_ra_dec(ra, dec)
            except ValueError as exc:
                raise ValueError(f"phase_center: {exc}") from exc
            self._derived["phase_center"] = {
                "frame": frame.upper(), "ra_rad": ra_rad, "dec_rad": dec_rad,
                "ra": ra, "dec": dec,
            }
            if not cfg.phase_shift:
                warnings.warn(
                    "phase_center is set but phase_shift=False; the coordinates "
                    "will be ignored. Set phase_shift=True to apply the shift."
                )

    def _validate_imaging_config(self) -> None:
        """Checks of the ImagingConfig fields (geometry, depth)."""
        img = self.cfg.imaging
        if img.cell_rule not in CELL_RULES:
            raise ValueError(f"imaging.cell_rule must be one of {CELL_RULES}; got {img.cell_rule!r}")
        if img.cell is not None and not _cell_to_arcsec(img.cell) > 0:
            raise ValueError(f"imaging.cell must be positive; got {img.cell!r}")
        if img.imsize is not None and min(_imsize_list(img.imsize)) < 1:
            raise ValueError(f"imaging.imsize must be positive; got {img.imsize!r}")
        if int(img.stall_chunk_niter) < 1:
            raise ValueError(f"imaging.stall_chunk_niter must be >= 1; got {img.stall_chunk_niter!r}")
        if int(img.nterms) < 1:
            raise ValueError(f"imaging.nterms must be >= 1; got {img.nterms!r}")
        if img.scales is not None and (len(img.scales) == 0
                                       or any(int(x) < 0 for x in img.scales)):
            raise ValueError(f"imaging.scales must be non-negative pixels; got {img.scales!r}")
        if img.threshold_mode not in ("pure_noise", "image_rms"):
            raise ValueError("imaging.threshold_mode must be 'pure_noise' or 'image_rms'; "
                             f"got {img.threshold_mode!r}")
        if not img.threshold_nsigma > 0:
            raise ValueError(f"imaging.threshold_nsigma must be positive; got {img.threshold_nsigma!r}")
        if img.noise_leakage not in NOISE_LEAKAGE_RULES:
            raise ValueError(f"imaging.noise_leakage must be one of {NOISE_LEAKAGE_RULES}; "
                             f"got {img.noise_leakage!r}")
        depth = tuple(img.final_depth)
        if any(not d > 0 for d in depth) or any(b >= a for a, b in zip(depth, depth[1:])):
            raise ValueError("imaging.final_depth must be positive and strictly decreasing "
                             f"(e.g. (3, 2, 1, 0.5)); got {img.final_depth!r}")
        if img.final_aperture_arcsec is not None and not img.final_aperture_arcsec > 0:
            raise ValueError("imaging.final_aperture_arcsec must be positive; "
                             f"got {img.final_aperture_arcsec!r}")

    def _validate_schedule(self) -> None:
        """Checks of SelfcalSchedule (mode, steps, amplitude) and the gaincal options it needs."""
        cfg = self.cfg
        sch = cfg.schedule
        if sch.mode not in SELFCAL_MODES:
            raise ValueError(f"schedule.mode must be one of {SELFCAL_MODES}; got {sch.mode!r}")
        if cfg.acceptance not in _solint.ACCEPTANCE_MODES:
            raise ValueError(f"acceptance must be one of {_solint.ACCEPTANCE_MODES}; got {cfg.acceptance!r}")
        if cfg.acceptance != "heldout" and sch.mode != "data":
            raise ValueError("acceptance applies to schedule.mode='data' only (mode='fixed' has no held-out test)")
        if sch.amplitude not in AMPLITUDE_SCHEDULES:
            raise ValueError(f"schedule.amplitude must be one of {AMPLITUDE_SCHEDULES}; got {sch.amplitude!r}")
        if sch.mode == "fixed":
            if sch.amplitude != "never":
                raise ValueError("schedule.amplitude='conditional' is the amplitude stage of mode='data'; "
                                 "mode='fixed' takes its amplitude steps from schedule.steps")
            for st in sch.steps:
                if st.calmode not in STEP_CALMODES:
                    raise ValueError(f"SelfcalStep.calmode must be one of {STEP_CALMODES}; got {st.calmode!r} "
                                     f"(step {st.label or st.solint!r})")
            return
        if tuple(sch.steps) != FIXED_SCHEDULE_STEPS:
            raise ValueError(
                "SelfcalSchedule.steps is used only with mode='fixed'; mode='data' (the default) "
                "chooses the stages and solution intervals from the data. Pass "
                "SelfcalSchedule(mode='fixed', steps=...) to run a fixed list of steps")
        if cfg.gaincal.gaintype != "T":
            raise ValueError("schedule.mode='data' solves phase-only gains with gaintype='T' "
                             f"(one phase per antenna for both correlations; stage 1 may use 'G', "
                             f"GainCalConfig.stage1_per_polarisation); got "
                             f"gaincal.gaintype={cfg.gaincal.gaintype!r}")
        if cfg.gaincal.spw_mode not in ("auto", "spw", "all"):
            raise ValueError(f"gaincal.spw_mode must be 'auto', 'spw' or 'all'; got {cfg.gaincal.spw_mode!r}")
        if cfg.gaincal.phase_solver not in _mlphase.PHASE_SOLVERS:
            raise ValueError(f"gaincal.phase_solver must be one of {_mlphase.PHASE_SOLVERS}; "
                             f"got {cfg.gaincal.phase_solver!r}")
        if cfg.gaincal.h3_rule not in _solint.H3_RULES:
            raise ValueError(f"gaincal.h3_rule must be one of {_solint.H3_RULES}; got {cfg.gaincal.h3_rule!r}")
        if cfg.gaincal.per_antenna not in _perant.PER_ANTENNA_SWITCH:
            raise ValueError(f"gaincal.per_antenna must be one of {_perant.PER_ANTENNA_SWITCH}; "
                             f"got {cfg.gaincal.per_antenna!r}")
        if cfg.gaincal.stage1_rule not in STAGE1_RULES:
            raise ValueError(f"gaincal.stage1_rule must be one of {STAGE1_RULES}; got {cfg.gaincal.stage1_rule!r}")
        if cfg.gaincal.phase_apply not in PHASE_APPLY_MODES:
            raise ValueError(f"gaincal.phase_apply must be one of {PHASE_APPLY_MODES}; got {cfg.gaincal.phase_apply!r}")
        if cfg.gaincal.per_antenna_band_correction not in _perant.BAND_CORRECTIONS:
            raise ValueError(f"gaincal.per_antenna_band_correction must be one of {_perant.BAND_CORRECTIONS}; "
                             f"got {cfg.gaincal.per_antenna_band_correction!r}")
        if cfg.gaincal.applymode != "calonly":
            raise ValueError("schedule.mode='data' needs gaincal.applymode='calonly': the solutions "
                             "below the G1 gate are flagged so that those antennas keep the "
                             f"previous stage (got {cfg.gaincal.applymode!r}, which would flag data)")
        # The configured interpolation is linear; a stage switches itself to the
        # nearest form of it only when G2 chose a nearest-interpolation candidate
        # (solint.applycal_interp_string).
        interp = cfg.gaincal.applycal_interp.split(",")[0].strip().lower()
        if not interp.startswith("linear"):
            raise ValueError("schedule.mode='data' predicts and evaluates the stages with linear time "
                             "interpolation of the solutions (a stage switches to nearest only when "
                             "G2 chooses it); gaincal.applycal_interp must be "
                             f"'linear...' (e.g. 'linearPDperobs'); got {cfg.gaincal.applycal_interp!r}")
        parts = [x.strip() for x in cfg.gaincal.combine.split(",") if x.strip()]
        bad = [x for x in parts if x not in ("scan", "spw")]
        if bad:
            raise ValueError(f"gaincal.combine may contain 'scan' and 'spw' in mode='data' (the "
                             f"time combination is chosen per stage); got {cfg.gaincal.combine!r}")

    def _validate_phase_interp(self) -> None:
        """A solution made from several spws together is applied to each spw with its phase scaled by frequency; the
        held-out test assumes it. A setting that would apply such a table without the scaling is refused."""
        g, sch = self.cfg.gaincal, self.cfg.schedule
        if interp_scales_phase(g.applycal_interp):
            return
        combine_spw = "spw" in [x.strip() for x in str(g.combine).split(",")]
        if sch.mode == "fixed":
            why = ("gaincal.combine includes 'spw'"
                   if combine_spw and any("p" in str(st.calmode) for st in sch.steps) else None)
        elif g.stage1_rule == "common_first":
            why = "gaincal.stage1_rule='common_first' solves the spws together first"
        elif g.phase_apply == "expanded":
            why = None                                  # the table itself carries the scaled phases
        else:
            why = ("gaincal.combine includes 'spw'" if combine_spw else
                   f"gaincal.spw_mode={g.spw_mode!r} may solve the spws together" if g.spw_mode != "spw" else None)
        if why:
            raise ValueError(f"gaincal.applycal_interp={g.applycal_interp!r} does not scale the phases of a combined "
                             f"solution with frequency, and {why}. Use 'linearPDperobs'"
                             + ("." if sch.mode == "fixed" else ", or solve every spw on its own (spw_mode='spw')."))

    #: What a run writes, replaces or removes under results_dir.
    _RUN_PRODUCTS = ("intermediate", "diagnostics", "amplitude", "final_selfcal.ms", "final_selfcal_amplitude.ms",
                     "final.image", "final.fits", "metrics.csv", "justification.json", PROGRESS_FILE,
                     "ajisai_refant_selection.png", "selfcal_summary.png", "selfcal_images.png")
    #: Names under intermediate/ that a run writes, replaces or removes (the user may keep other files there).
    _RUN_INTERMEDIATE = re.compile(
        r"(dirty|noise_[A-Z]+|imaging_check|clean_iter0|clean_sc\d+|final_clean(_amplitude)?)\.|sc\d+[._]|selfcal_\d+[._]"
        r"|input_icrs\.ms|phaseshifted\.ms|user_mask_on_grid\.mask|" + re.escape(SFG_MASK_NAME))

    def _other_inputs(self) -> List[Tuple[str, str]]:
        """The user's input files besides the MS: (setting, path)."""
        img = self.cfg.imaging
        cand = img.mask_growth_candidates
        out = [("imaging.startmodel", m) for m in (img.startmodel or ())]
        out += [("imaging.user_mask", img.user_mask)] if img.user_mask else []
        out += [("imaging.mask_growth_candidates", c) for c in
                (cand.values() if isinstance(cand, dict) else [cand] if cand else [])]
        return [(k, str(v)) for k, v in out]

    def _check_inputs_are_not_products(self) -> None:
        """ValueError when the run would delete or overwrite one of its inputs. The MS must not overlap any of
        ``_RUN_PRODUCTS`` (so not lie in intermediate/ either) nor a name of the run in intermediate/ that is a link
        into it; the other inputs may lie in intermediate/ under a name that the run does not use."""
        _, workdir = self._output_paths()
        _refuse_own_files([("vis", self.cfg.vis)], [workdir / n for n in self._RUN_PRODUCTS], "the run")
        interm = workdir / "intermediate"
        files = [workdir / n for n in self._RUN_PRODUCTS if n != "intermediate"]
        if interm.is_dir():
            files += [interm / n for n in sorted(os.listdir(interm)) if self._RUN_INTERMEDIATE.match(n)]
        _refuse_own_files([("vis", self.cfg.vis)] + self._other_inputs(), files, "the run")

    def _output_paths(self) -> Tuple[str, Path]:
        """The project name and the output directory (nothing is created)."""
        cfg = self.cfg
        # Determine projname
        if cfg.projname is None:
            base = os.path.basename(cfg.vis.rstrip("/" + os.sep))
            base = base[:-len(".ms")] if base.endswith(".ms") and base != ".ms" else base
            field_part = ("_mosaic" if _is_mosaic_fields(cfg.field) else
                          f"_field{cfg.field}" if cfg.field is not None else "")
            projname = f"{base}{field_part}"
        else:
            projname = cfg.projname
        # Determine output dir
        if cfg.results_dir is None:
            workdir = Path.cwd() / f"ajisai_{projname}"
        else:
            workdir = Path(cfg.results_dir)
        return projname, workdir

    def _setup_workdir(self) -> None:
        """Create a unique output directory per field/projname."""
        projname, workdir = self._output_paths()
        workdir.mkdir(parents=True, exist_ok=True)
        old = [n for n in self._RUN_PRODUCTS if os.path.lexists(workdir / n)]
        if old:
            self.justification["preexisting_products"] = old
            warnings.warn(f"[AJISAI] Earlier files in {workdir}: {', '.join(old)}. "
                          "Only files written by this run are current. Check justification.json for its outcome.")
        (workdir / "intermediate").mkdir(exist_ok=True)
        self.workdir = workdir
        self._derived["projname"] = projname
        self._derived["workdir"] = str(workdir)
        if self.cfg.verbose:
            print(f"[AJISAI] working directory: {workdir}")

    # ----------------------------------------------------------------------
    # _inspect_ms: refant, scan/integration time, frequency, on-source time,
    # J2000→ICRS relabel, target field validation
    # ----------------------------------------------------------------------
    def _inspect_ms(self) -> None:
        """Inspect MS and record derived parameters with full justification."""
        cfg = self.cfg
        # --- Refant selection (validated, with visualization) ---
        self._validate_field()
        refant_info = self.select_refant()
        if refant_info.get("refant_id") is None:
            raise ValueError("reference selector must supply refant_id")
        self._derived["antenna_names"] = refant_info.get("antenna_names") or get_antenna_rows(self.cfg.vis)[0]
        _solint.gaincal_refant(refant_info["refant"], refant_info["refant_id"], self._derived["antenna_names"])
        self._derived["refant"] = refant_info["refant"]
        self._derived["refant_id"] = refant_info["refant_id"]
        self.justification["derived"]["refant"] = refant_info
        if self.workdir is not None:
            png_path = self.workdir / "ajisai_refant_selection.png"
            plot_refant_selection(
                refant_info, outpath=str(png_path),
                title=f"AJISAI refant: {self._derived.get('projname', '')}",
            )
            if cfg.verbose:
                print(f"[AJISAI] refant = {refant_info['refant']} "
                      f"({refant_info['reason']})")

        # --- Working MS: the input is only read; J2000 -> ICRS relabelling
        #     (CASA hygiene) is done on a copy when needed ---
        self._prepare_working_vis()

        # --- Integration time (per-dump time, used to resolve "N*IT" solints) ---
        # NOTE: original AJISAI named this 'avg_scantime_sec' but it is in fact
        # the per-integration dump time (CASA's listobs returns this in the
        # 'IntegrationTime' field of each scan).
        # the resolved field id (set by _validate_field above): listobs is matched on FieldId, and cfg.field may be
        # a name, which matched no scan and fell back to the median INTERVAL of every field
        inttime_sec = _compute_avg_integration_time(cfg.vis, self._field_opt())
        self._derived["avg_int_time_sec"] = inttime_sec
        self.justification["derived"]["avg_int_time_sec"] = {
            "value": inttime_sec,
            "reason": ("per-integration (dump) time averaged across target scans; "
                       "used to resolve solint expressions like '6*IT'"),
        }

        # --- On-source time from casatools ---
        try:
            onsource_sec = get_on_source_time(cfg.vis, field=self._field_opt())
            self._derived["onsource_time_sec"] = onsource_sec
            self.justification["derived"]["onsource_time_sec"] = {
                "value": onsource_sec,
                "reason": "sum of scan time intervals for OBSERVE_TARGET#ON_SOURCE "
                          "scans (ajisai.ms_utils.get_on_source_time)",
            }
        except Exception as e:
            warnings.warn(f"get_on_source_time failed: {e}")
            self._derived["onsource_time_sec"] = None

        # --- Median frequency from casatools ---
        try:
            freq_hz = get_median_frequency(cfg.vis)
            self._derived["median_freq_hz"] = float(freq_hz)
            self.justification["derived"]["median_freq_hz"] = {
                "value": float(freq_hz),
                "reason": "median of mean frequency over target-intent SPWs "
                          "(ajisai.ms_utils.get_median_frequency)",
            }
        except Exception as e:
            warnings.warn(f"get_median_frequency failed: {e}")
            self._derived["median_freq_hz"] = None

        # --- SPW info ---
        tb = casatools.table()
        tb.open(cfg.vis + "/SPECTRAL_WINDOW")
        try:
            num_chan = tb.getcol("NUM_CHAN").tolist()
            nspw = len(num_chan)
        finally:
            tb.close()
        self._derived["num_chan_per_spw"] = num_chan
        self._derived["nspw"] = nspw

        # --- Frequency range and correlations of the target field (used by
        #     the post-tclean checks and the signal-free noise image) ---
        setup = self._spectral_setup(cfg.vis, self._field_int())
        self._derived["data_fmin_hz"] = setup["fmin_hz"]
        self._derived["data_fmax_hz"] = setup["fmax_hz"]
        self._derived["noise_stokes"] = _noise_stokes(setup["corr_types"])
        self.justification["derived"]["spectral_setup"] = {
            **setup,
            "noise_stokes": self._derived["noise_stokes"],
            "reason": ("frequency range = channel edges of the field's spws (the band "
                       "every MFS image must cover); noise_stokes = the signal-free "
                       "Stokes image of the parallel hands ((XX-YY)/2 = Q, (RR-LL)/2 = V)"),
        }

        if cfg.verbose:
            print(f"[AJISAI] integration time      : {inttime_sec:.2f} s")
            if self._derived.get("onsource_time_sec"):
                print(f"[AJISAI] on-source time        : {self._derived['onsource_time_sec']/60:.2f} min")
            print(f"[AJISAI] median frequency      : "
                  f"{(self._derived.get('median_freq_hz') or 0)/1e9:.3f} GHz")
            print(f"[AJISAI] spectral windows      : {nspw} (channels: {num_chan})")

    def _prepare_working_vis(self) -> None:
        """Choose the MS that the pipeline reads; never write to the input MS.

        The input MS (``cfg.vis``) is opened read-only by every task. With
        ``relabel_j2000_to_icrs=True`` (default) and J2000 frame codes in the
        input, a copy ``intermediate/input_icrs.ms`` is relabelled J2000 ->
        ICRS (frame code only) and used instead; otherwise the input itself
        is the working MS (stage 0).
        """
        cfg = self.cfg
        assert self.workdir is not None
        working = cfg.vis
        relabel_record: Optional[Dict[str, Any]] = None
        caveat: Optional[str] = None
        if not cfg.relabel_j2000_to_icrs:
            reason = "relabel_j2000_to_icrs=False: the input MS is used as it is (read-only)"
        elif not _ms_needs_relabel(cfg.vis):
            reason = "no J2000 frame code in the input; it is used as it is (read-only)"
        else:
            names, start = _observation_telescopes_and_start(cfg.vis)
            caveat = _relabel_caveat(names, start)
            if caveat is None:
                copy = self.workdir / "intermediate" / "input_icrs.ms"
                _safe_rmtree_path(copy)
                _copy_ms(cfg.vis, copy)
                relabel_record = relabel_J2000_to_ICRS(str(copy), verbose=cfg.verbose)
                working = str(copy)
                reason = ("ALMA data observed before Cycle 3 carry J2000 frame codes on ICRS "
                          "numbers; a copy was relabelled J2000 -> ICRS (frame code only, "
                          "coordinates unchanged) so that the input MS is never written")
            else:
                reason = ("J2000 frame codes kept (genuine J2000); the input MS is used as it is "
                          "(read-only)")
                warnings.warn(f"[AJISAI] {caveat}")
                if cfg.verbose:
                    print(f"[AJISAI]   WARN: {caveat}")
        self._derived["input_vis"] = cfg.vis
        self._derived["working_vis"] = working
        self.justification["derived"]["working_vis"] = {
            "input_vis": cfg.vis,
            "working_vis": working,
            "relabel_j2000_to_icrs": cfg.relabel_j2000_to_icrs,
            "reason": reason,
        }
        if relabel_record is not None:
            self.justification["derived"]["working_vis"]["relabel"] = relabel_record
        if caveat is not None:
            self.justification["derived"]["working_vis"]["relabel_caveat"] = caveat
        if cfg.verbose:
            print(f"[AJISAI] working MS            : {working}")

    @staticmethod
    def _spectral_setup(vis: str, field_id: Optional[int]) -> Dict[str, Any]:
        """Frequency range (channel edges) and correlation types of a field's spws (``field_id`` None: of every
        field's, the union; MOSAIC_FIELDS)."""
        msmd = casatools.msmetadata()
        msmd.open(vis)
        try:
            if field_id is None:
                spws = sorted({int(x) for f in range(int(msmd.nfields())) for x in msmd.spwsforfield(f)})
            else:
                spws = sorted(int(x) for x in msmd.spwsforfield(field_id))
            lo: List[float] = []
            hi: List[float] = []
            corr: List[List[int]] = []
            for spw in spws:
                f = np.asarray(msmd.chanfreqs(spw), dtype=float)
                w = np.abs(np.asarray(msmd.chanwidths(spw), dtype=float))
                lo.append(float((f - w / 2.0).min()))
                hi.append(float((f + w / 2.0).max()))
                for dd in msmd.datadescids(spw=spw):
                    pol = msmd.polidfordatadesc(int(dd))
                    corr.append([int(c) for c in msmd.corrtypesforpol(int(pol))])
        finally:
            msmd.close()
        return {
            "spws": spws,
            "fmin_hz": min(lo) if lo else None,
            "fmax_hz": max(hi) if hi else None,
            "corr_types": corr,
        }

    def _validate_field(self, present_fids=None) -> None:
        """Validate cfg.field exists in MAIN table; auto-detect if None."""
        if casatools is None:
            _require_casa()
        cfg = self.cfg
        tb = casatools.table()
        tb.open(cfg.vis + "/FIELD")
        try:
            field_names = list(tb.getcol("NAME"))
        finally:
            tb.close()
        if present_fids is None:
            tb.open(cfg.vis)
            try:
                present_fids = sorted(set(int(x) for x in np.unique(tb.getcol("FIELD_ID"))))
            finally:
                tb.close()
        else:
            present_fids = sorted(set(present_fids))

        self._derived["resolved_field_ids"] = None       # one field (the default); a list for MOSAIC_FIELDS
        if cfg.field is not None and str(cfg.field).strip() == MOSAIC_FIELDS:
            if len(present_fids) == 0:
                raise RuntimeError(f"No FIELD_ID found in MAIN of {cfg.vis}")
            if len(present_fids) > 1:
                self._resolve_mosaic_fields(present_fids, field_names)
                return
            # one field: exactly the single-field path below
            cfg_field = str(present_fids[0])
        else:
            cfg_field = cfg.field
        if cfg_field is None:
            if len(present_fids) == 0:
                raise RuntimeError(f"No FIELD_ID found in MAIN of {cfg.vis}")
            if len(present_fids) > 1:
                warnings.warn(f"Multiple fields {present_fids} present and "
                              f"cfg.field=None; using first ({present_fids[0]}). "
                              f"For multi-field MS, set cfg.field explicitly or "
                              f"loop with list_target_fields().")
            chosen_fid = present_fids[0]
            self._derived["resolved_field_id"] = str(chosen_fid)
            self._derived["resolved_field_name"] = str(field_names[chosen_fid])
        else:
            # Allow either integer ID or NAME
            try:
                fid = int(cfg_field)
                if fid not in present_fids:
                    raise ValueError(f"field id {fid} not present in MAIN "
                                     f"(present: {present_fids})")
                self._derived["resolved_field_id"] = str(fid)
                self._derived["resolved_field_name"] = str(field_names[fid])
            except ValueError:
                # treat as NAME
                matches = [i for i, n in enumerate(field_names) if n == cfg_field]
                if not matches:
                    raise ValueError(f"field name {cfg_field!r} not found in "
                                     f"{cfg.vis}/FIELD")
                if matches[0] not in present_fids:
                    raise ValueError(f"field {cfg_field!r} has no rows in MAIN")
                self._derived["resolved_field_id"] = str(matches[0])
                self._derived["resolved_field_name"] = str(cfg_field)

        if cfg.verbose:
            print(f"[AJISAI] field                 : "
                  f"id={self._derived['resolved_field_id']}, "
                  f"name={self._derived['resolved_field_name']}")

    def _resolve_mosaic_fields(self, present_fids: Sequence[int], field_names: Sequence[str]) -> None:
        """``field = MOSAIC_FIELDS`` with several fields with rows: every field is
        selected (``resolved_field_id`` = "" for CASA's tasks, ``resolved_field_ids`` the list), the pointings are
        counted (phase centres within MOSAIC_POINTING_TOL_ARCSEC are one) and recorded. Several pointings need a gridder
        that applies each pointing's primary beam (not "standard") and refuse the phase shift (it moves one field);
        ValueError otherwise."""
        cfg = self.cfg
        ids = [int(f) for f in present_fids]
        tb = casatools.table()
        tb.open(cfg.vis + "/FIELD")
        try:
            # cell by cell: the fields' PHASE_DIR shapes differ when their NUM_POLY differ
            pdir = [np.asarray(tb.getcell("PHASE_DIR", i), dtype=float) for i in ids]
        finally:
            tb.close()
        dirs = [(float(p[0, 0]), float(p[1, 0])) for p in pdir]
        groups = mosaic_pointing_groups(dirs, MOSAIC_POINTING_TOL_ARCSEC)
        n_point = len(groups)
        if n_point > 1 and str(cfg.imaging.gridder) == "standard":
            raise ValueError(f"field={MOSAIC_FIELDS!r} selects {len(ids)} fields at {n_point} pointings: the images need a "
                             "gridder that applies each pointing's primary beam (imaging.gridder 'mosaic'), not "
                             "'standard'")
        if cfg.phase_shift:
            raise ValueError(f"field={MOSAIC_FIELDS!r} with {len(ids)} fields: the phase shift moves one field and is "
                             "refused (phase_shift=False)")
        self._derived["resolved_field_id"] = ""
        self._derived["resolved_field_ids"] = [str(i) for i in ids]
        self._derived["resolved_field_name"] = str(field_names[ids[0]])
        rec = {"fields": ids, "names": sorted({str(field_names[i]) for i in ids}), "pointings": n_point,
               "pointing_fields": [[ids[k] for k in g] for g in groups],
               "tol_arcsec": MOSAIC_POINTING_TOL_ARCSEC,
               "rule": ("field = MOSAIC_FIELDS: every field with rows; gain solutions combine the fields (gaincal "
                        "combine + 'field'); several pointings need a primary-beam gridder")}
        self._derived["mosaic"] = rec
        self.justification["derived"]["mosaic"] = dict(rec)
        if cfg.verbose:
            print(f"[AJISAI] fields                : {ids} ({n_point} pointing(s), gridder {cfg.imaging.gridder})")

    def _field_sel(self) -> str:
        """The run's field as CASA's tasks take it: the field ID, or "" (every field) for MOSAIC_FIELDS."""
        return str(self._derived["resolved_field_id"])

    def _field_opt(self) -> Optional[str]:
        """The run's field for AJISAI's helpers that take a FIELD_ID or None (every field)."""
        f = str(self._derived["resolved_field_id"])
        return None if f == "" else f

    def _field_int(self) -> Optional[int]:
        """The run's FIELD_ID as an int, None for every field (MOSAIC_FIELDS)."""
        f = self._field_opt()
        return None if f is None else int(f)

    def _several_fields(self) -> bool:
        """True when the run selects more than one field (MOSAIC_FIELDS): the gain solutions combine the fields."""
        ids = (getattr(self, "_derived", None) or {}).get("resolved_field_ids")     # a bare instance: one field
        return bool(ids) and len(ids) > 1

    def _combine_for_fields(self, combine: str) -> str:
        """``combine`` with 'field' added when the run selects several fields; unchanged otherwise."""
        if not self._several_fields():
            return combine
        parts = [x.strip() for x in str(combine or "").split(",") if x.strip()]
        if "field" not in parts:
            parts.append("field")
        return ",".join(parts)

    # ----------------------------------------------------------------------
    # _compute_imaging_params: cellsize, imsize, multiscale scales, MRS
    # ----------------------------------------------------------------------
    def _compute_imaging_params(self) -> None:
        """Determine cell size and image size (scales follow the dirty image).

        - Cell: ``ImagingConfig.cell`` if given; otherwise ``cell_rule``:
          ``"umax"`` (default) = 1/(5 u_max) with u_max from the longest
          unflagged baseline at the highest frequency, or ``"percentile"``
          (legacy rule, beam from the 90th-percentile baseline /
          ``cellpix``).
        - Image size: ``ImagingConfig.imsize`` if given; otherwise the
          primary beam down to 20 % of the smallest dish in
          ``ANTENNA/DISH_DIAMETER`` (12 m only as a fallback), rounded up to
          an even 5-smooth size.
        """
        cfg = self.cfg
        img = cfg.imaging
        vis = self._derived["working_vis"]

        # --- MRS from 5th-percentile shortest baseline (ALMA Tech Handbook Eq 7.7) ---
        try:
            short_baseline_m = get_baseline_at_percentile(vis, percentile=5)
            freq_hz = self._derived["median_freq_hz"]
            wavelength_m = 2.99792458e8 / freq_hz
            mrs_arcsec = (0.983 * 180 * 3600 / np.pi) * wavelength_m / short_baseline_m
        except Exception as e:
            warnings.warn(f"MRS computation failed: {e}")
            mrs_arcsec = None
        self._derived["mrs_arcsec"] = mrs_arcsec
        self.justification["derived"]["mrs_arcsec"] = {
            "value": mrs_arcsec,
            "reason": ("0.983 * lambda / (5th-percentile shortest baseline); "
                       "ALMA Technical Handbook Eq 7.7"),
        }

        # --- cell size and image size ---
        cell_info: Optional[Dict[str, Any]] = None
        if img.cell is None or img.imsize is None:
            cell_info = pick_cell_imsize(
                vis,
                npix_per_beam=img.cellpix,
                max_baseline_percentile=90,
                pb_level=0.2,
                uvtaper=img.uvtaper,
                rule=img.cell_rule,
                field=self._derived["resolved_field_id"],
            )
        if img.cell is not None:
            cell_arcsec = _cell_to_arcsec(img.cell)
            cell = img.cell if isinstance(img.cell, str) else f"{cell_arcsec}arcsec"
            cell_reason = "ImagingConfig.cell given by the caller"
        else:
            assert cell_info is not None
            cell_arcsec = cell_info["cell_arcsec"]
            cell = cell_info["cell"]
            cell_reason = cell_info["justification"]["description"]

        if img.imsize is not None:
            imsize_xy = _imsize_list(img.imsize)
            imsize_reason = "ImagingConfig.imsize given by the caller"
        else:
            assert cell_info is not None
            offset = cell_info["justification"]["gaussian_offset_at_pblevel_arcsec"]
            n = _smallest_even_5_smooth_at_least(int(math.ceil(2 * offset / cell_arcsec)))
            imsize_xy = [n, n]
            imsize_reason = (
                f"covers down to 20% primary-beam attenuation (Baars taper) of the "
                f"{cell_info['dish_diameter_m']:g} m dish ({cell_info['dish']['source']}) at "
                f"{cell_info['pb_freq_hz'] / 1e9:.4f} GHz; rounded to the smallest even 5-smooth integer"
            )

        if cell_info is not None:
            dish = cell_info["dish"]
            pb_arcsec = cell_info["primary_beam_arcsec"]
            beam_arcsec = cell_info["beam_fwhm_arcsec"]
            taper_arcsec = cell_info["taper_image_fwhm_arcsec"]
            predicted = cell_info["predicted_effective_beam_arcsec"]
        else:
            dish = get_dish_diameter_m(vis)
            freq_hz = self._derived.get("median_freq_hz") or 0.0
            pb_arcsec = (_primary_beam_fwhm_arcsec(freq_hz, diameter_m=dish["diameter_m"])
                         if freq_hz > 0 else None)
            beam_arcsec = None
            taper_arcsec = 0.0
            predicted = 0.0   # no prediction -> the beam check is skipped

        self._derived["cell_arcsec"] = cell_arcsec
        self._derived["cell"] = cell
        self._derived["imsize"] = imsize_xy
        self._derived["fov_arcsec"] = imsize_xy[0] * cell_arcsec
        self._derived["dish_diameter_m"] = dish["diameter_m"]
        self._derived["primary_beam_arcsec"] = pb_arcsec
        self._derived["untapered_beam_arcsec"] = beam_arcsec
        self._derived["taper_image_fwhm_arcsec"] = taper_arcsec
        self._derived["predicted_effective_beam_arcsec"] = predicted
        self.justification["derived"]["cellsize"] = {
            "value_arcsec": cell_arcsec,
            "rule": "given" if img.cell is not None else img.cell_rule,
            "uv_max": (cell_info or {}).get("uv_max"),
            "reason": cell_reason,
        }
        self.justification["derived"]["imsize"] = {
            "value": imsize_xy,
            "reason": imsize_reason,
        }
        self.justification["derived"]["dish_diameter"] = dish

        if cfg.verbose:
            print(f"[AJISAI] cell                  : {cell_arcsec:.6g} arcsec "
                  f"({self.justification['derived']['cellsize']['rule']})")
            print(f"[AJISAI] imsize                : {imsize_xy}")
            print(f"[AJISAI] FoV                   : {self._derived['fov_arcsec']:.2f} arcsec")
            print(f"[AJISAI] dish diameter         : {dish['diameter_m']:g} m ({dish['source']})")
            if pb_arcsec:
                print(f"[AJISAI] primary beam (FWHM)   : {pb_arcsec:.2f} arcsec")
            if beam_arcsec:
                print(f"[AJISAI] untapered beam        : {beam_arcsec:.4f} arcsec")
            if taper_arcsec > 0.0:
                print(f"[AJISAI] uvtaper input         : {list(img.uvtaper)}")
                print(f"[AJISAI] taper image FWHM      : {taper_arcsec:.4f} arcsec")
                print(f"[AJISAI] predicted eff. beam   : {predicted:.4f} arcsec "
                      f"(actual will be verified after dirty image)")
            if mrs_arcsec is not None:
                print(f"[AJISAI] MRS                   : {mrs_arcsec:.2f} arcsec")

    # ----------------------------------------------------------------------
    # _apply_phase_shift_if_requested: optional MS shift to bring source on-center
    # ----------------------------------------------------------------------
    def _apply_phase_shift_if_requested(self) -> None:
        """Optionally shift the MS so the target source is at the phase center.

        Default behaviour (``phase_shift=False``): this method is a no-op
        and the pipeline operates on the original input MS.

        With ``phase_shift=True``:

        * If ``cfg.phase_center is None``: the source location is auto-detected
          as the centre of the brightest pixel of the dirty image (method A:
          pixel-accurate, never fails, no user input), read in radians from
          the image's coordinate system.

        * If ``cfg.phase_center`` is a ``(ra, dec, frame)`` tuple where
          ``frame`` is ``"ICRS"`` or ``"J2000"``: the user-supplied
          coordinates are used (parsed to radians at validation: RA in
          hours, Dec in degrees). This route is intended for advanced users
          who need sub-pixel accuracy (e.g. from their own imfit on the
          dirty image, or from VLBI / multi-wavelength astrometry).

        Frame handling (exact in any frame the MS uses):

        1. The frame W of the target field's PHASE_DIR is read from the
           working MS (per row for ALMA's variable-reference columns, codes
           mapped through MEASINFO TabRefTypes/TabRefCodes).
        2. The target is converted into W with ``casatools.measures`` when
           its frame differs (never with astropy, whose FK5 differs from
           CASA's J2000 by 20-25 mas).
        3. ``phaseshift(phasecenter="W <ra>rad <dec>rad")`` shifts the data
           and computes UVW (radians only: CASA reads a ':'-separated Dec
           as hours).
        4. The target field is found in the output by name (CASA 6.5
           ``phaseshift`` renumbers the selected field from 0).
        5. FIELD PHASE_DIR, DELAY_DIR, REFERENCE_DIR and SOURCE.DIRECTION
           are written with :func:`ajisai.ms_utils.write_field_direction`,
           each converted into its own frame. ``phaseshift`` alone is not
           enough: CASA 6.5 writes J2000 numbers into an ICRS-coded
           PHASE_DIR (off by the frame bias, up to about 23 mas) and leaves
           DELAY_DIR, REFERENCE_DIR and SOURCE at the old centre.

        ``fixplanets`` is not used: it writes its numbers unconverted with a
        J2000 code, refuses other frames, and with ``fixuvw=True``
        recomputes UVW from the ANTENNA table (0.5 m wrong for ALMA's DV
        antennas). No frame label is changed here; the read-back offsets of
        all written directions from the target are recorded.

        The shifted MS is written to
        ``<workdir>/intermediate/phaseshifted.ms``, and
        ``self._derived['working_vis']`` (and ``resolved_field_id``, when
        the field was renumbered) is updated to point to it. All
        subsequent CASA tasks (initial CLEAN, self-cal iterations) operate
        on the shifted MS.
        """
        cfg = self.cfg
        # Default: working_vis is the input MS (or its relabelled copy), set
        # by _prepare_working_vis; set here too so this method can run alone.
        self._derived.setdefault("working_vis", cfg.vis)

        if not cfg.phase_shift:
            self._derived["phase_shift_applied"] = False
            self.justification["derived"]["phase_shift"] = {
                "applied": False,
                "reason": "phase_shift=False (default; no correction applied)",
            }
            if cfg.verbose:
                print("[AJISAI] phase shift           : skipped (phase_shift=False)")
            return

        # === Resolve the target direction (radians, with its frame) ===
        if cfg.phase_center is not None:
            ra, dec, frame = cfg.phase_center
            frame = str(frame).upper()
            ra_rad, dec_rad = parse_ra_dec(ra, dec)
            source_label = "user-specified"
            pixel = None
        else:
            dirty_image = Path(_image_name(self.workdir / "intermediate" / "dirty", 1))
            if not dirty_image.exists():
                raise RuntimeError(
                    "Phase shift auto-detection requires the dirty image, "
                    "but dirty.image was not found at "
                    f"{dirty_image}. _make_dirty_image must run first."
                )
            peak = _max_pixel_world_coords(str(dirty_image))
            ra, dec, frame = peak["ra"], peak["dec"], peak["frame"]
            ra_rad, dec_rad = peak["ra_rad"], peak["dec_rad"]
            pixel = peak["pixel"]
            source_label = f"auto: max pixel of dirty image (frame={frame})"
        if frame not in SKY_FRAMES:
            # Image was in some other frame (e.g. B1950); refuse rather than guess
            raise RuntimeError(
                f"The target frame is {frame!r}, but phase shifting only supports "
                f"{SKY_FRAMES}. Specify cfg.phase_center explicitly with a supported frame."
            )

        # === The target in the frame of the field's PHASE_DIR ===
        working = self._derived["working_vis"]
        field_in = str(self._derived["resolved_field_id"])
        ms_frame = field_direction_frame(working, int(field_in), "PHASE_DIR")
        if ms_frame not in SKY_FRAMES:
            raise RuntimeError(
                f"PHASE_DIR of field {field_in} in {working} is in frame {ms_frame!r}; "
                f"phase shifting supports only {SKY_FRAMES}"
            )
        ra_w, dec_w = convert_direction(ra_rad, dec_rad, frame, ms_frame)
        phasecenter = casa_direction_string(ms_frame, ra_w, dec_w)

        # === Phaseshift to new MS (data and UVW) ===
        shifted_vis = str(self.workdir / "intermediate" / "phaseshifted.ms")
        _safe_rmtree_path(shifted_vis)
        casatasks.phaseshift(
            vis=working,
            outputvis=shifted_vis,
            keepmms=True,
            field=field_in,
            spw="",
            scan="",
            intent="",
            array="",
            observation="",
            datacolumn="all",
            phasecenter=phasecenter,
        )

        # === FIELD and SOURCE directions, each in its own frame ===
        field_name = self._derived.get("resolved_field_name")
        if field_name is not None:
            field_out = field_id_by_name(shifted_vis, str(field_name))
        else:
            field_out = int(field_in)
        written = write_field_direction(shifted_vis, [field_out], ra_w, dec_w, ms_frame)
        check = field_direction_offsets(shifted_vis, field_out, ra_rad, dec_rad, frame)

        # === Update state ===
        self._derived["working_vis"] = shifted_vis
        self._derived["phase_shift_applied"] = True
        if str(field_out) != field_in:
            self._derived["input_field_id"] = field_in
            self._derived["resolved_field_id"] = str(field_out)
        self.justification["derived"]["phase_shift"] = {
            "applied": True,
            "source": source_label,
            "input_frame": frame,
            "input_ra": ra,
            "input_dec": dec,
            "target_rad": {"frame": frame, "ra": ra_rad, "dec": dec_rad},
            "dirty_max_pixel": pixel,
            "ms_frame": ms_frame,
            "phasecenter": phasecenter,
            "field_id_in": int(field_in),
            "field_id_out": int(field_out),
            "shifted_vis": shifted_vis,
            "field_source_write": written,
            "readback_offset_mas": check,
            "reason": (
                f"shifted source to phase center; source location was {source_label}; "
                f"phaseshift to the target in the field's frame {ms_frame} "
                f"(casatools.measures), then FIELD PHASE_DIR/DELAY_DIR/REFERENCE_DIR and "
                f"SOURCE.DIRECTION written in their own frames; no fixplanets, UVW from "
                f"phaseshift, no frame label changed"
            ),
        }

        if cfg.verbose:
            print(f"[AJISAI] phase shift applied   : {source_label}")
            target_text = rad_to_radec(ra_rad, dec_rad, precision=7)
            print(f"[AJISAI]   target {frame:<5s}        : {target_text}")
            print(f"[AJISAI]   phasecenter          : {phasecenter}")
            if check.get("max_mas") is not None:
                print(f"[AJISAI]   read-back offset     : {check['max_mas']:.3g} mas (max over "
                      f"FIELD/SOURCE)")
            if str(field_out) != field_in:
                print(f"[AJISAI]   field id             : {field_in} -> {field_out} "
                      f"(renumbered by phaseshift)")
            print(f"[AJISAI]   shifted vis          : {shifted_vis}")

    # ----------------------------------------------------------------------
    # _make_dirty_image: initial RMS reference (no CLEAN, niter=0)
    # ----------------------------------------------------------------------
    def _make_dirty_image(self) -> None:
        """Run tclean(niter=0): dirty-image peak, RMS and the synthesized beam."""
        cfg = self.cfg
        assert self.workdir is not None
        base = self.workdir / "intermediate" / "dirty"
        _safe_rmtree_glob(self.workdir / "intermediate", "dirty.*")

        self._tclean(self._derived["working_vis"], base, niter=0, threshold_jy=0.0, dirty=True)
        # the data and field of this image: _measure_noise takes it as the Stokes I image of the noise image's grid
        # only when the phase shift has not changed them since
        self._derived["dirty_image_of"] = (str(self._derived["working_vis"]),
                                           str(self._derived.get("resolved_field_id")))
        fits_path = self.workdir / "intermediate" / "dirty.fits"
        stats = self._export_and_stats(base, 1, fits_path)
        self._derived["dirty_rms"] = stats["rms_jy_beam"]
        self._derived["dirty_peak"] = stats["peak_jy_beam"]
        self._derived["dirty_dr"] = stats["dynamic_range"]
        self.justification["derived"]["dirty_image"] = stats

        # --- Verify actual beam vs predicted (especially important with uvtaper) ---
        actual_beam_arcsec = math.sqrt(
            (stats["bmaj_arcsec"] or 0.0) * (stats["bmin_arcsec"] or 0.0)
        )
        predicted = self._derived.get("predicted_effective_beam_arcsec", 0.0)
        beam_check = {
            "actual_beam_arcsec": actual_beam_arcsec,
            "predicted_effective_beam_arcsec": predicted,
            "ratio_actual_over_predicted": (
                actual_beam_arcsec / predicted if predicted > 0 else None
            ),
            "mismatch_warning": False,
        }
        if predicted > 0 and actual_beam_arcsec > 0:
            rel_diff = abs(actual_beam_arcsec - predicted) / predicted
            if rel_diff > 0.20:
                beam_check["mismatch_warning"] = True
                beam_check["mismatch_pct"] = rel_diff * 100
                msg = (
                    f"actual dirty-image beam ({actual_beam_arcsec:.4f} arcsec) "
                    f"differs from predicted effective beam "
                    f"({predicted:.4f} arcsec) by {rel_diff*100:.0f}%. "
                    f"Current cell size = {self._derived['cell_arcsec']:.4g} arcsec. "
                    f"With cell_rule='percentile' the cell is based on the prediction; "
                    f"for tighter pixel sampling use cell_rule='umax' (default) or "
                    f"give ImagingConfig.cell/imsize explicitly."
                )
                warnings.warn(f"[AJISAI] {msg}")
                if cfg.verbose:
                    print(f"[AJISAI]   WARN: {msg}")
        self.justification["derived"]["beam_check"] = beam_check

        if cfg.verbose:
            print(f"[AJISAI] dirty image: peak={stats['peak_jy_beam']*1e3:.3f} mJy/bm, "
                  f"RMS={stats['rms_jy_beam']*1e6:.2f} uJy/bm, "
                  f"DR={stats['dynamic_range']:.1f}")
            print(f"[AJISAI]   actual beam     : {actual_beam_arcsec:.4f} arcsec")
            if predicted > 0:
                print(f"[AJISAI]   predicted beam  : {predicted:.4f} arcsec "
                      f"({100*actual_beam_arcsec/predicted:.0f}% of prediction)")

    # ----------------------------------------------------------------------
    # _measure_noise: thermal noise from a signal-free dirty image
    # ----------------------------------------------------------------------
    def _measure_noise(self) -> None:
        """Measure sigma_th, the thermal noise, once on a signal-free image.

        The dirty image of ``(XX - YY)/2`` (Stokes Q, linear feeds) or
        ``(RR - LL)/2`` (Stokes V, circular feeds) has the noise of the
        Stokes I image and, when the two hands have the same amplitude scale,
        no total-intensity signal or sidelobes. A difference of the scales puts
        a copy of the Stokes I image, with its sidelobes, into it; with
        ``ImagingConfig.noise_leakage="subtract_i"`` (default) the copy is
        removed with the Stokes I dirty image of the same grid and weighting
        (:func:`leakage_corrected_noise`: ``a_hat = sum(Q I)/sum(I^2)`` where
        the source dominates, the MAD-based std ``d`` of ``Q - a_hat I`` scaled
        to the gain-scale end ``d sqrt(1 + a_hat^2)/(1 - a_hat^2)`` of the band,
        never above the MAD of Q), and the raw MAD, ``a_hat``, both ends of the
        band and the value are recorded (``justification["derived"]["sigma_th"]
        ["leakage"]``, every key in every branch). Without that I image, or
        when the copy cannot be measured (fewer than 50 source pixels, a_hat
        not finite), the raw MAD is used and the reason recorded; ``"none"`` uses
        the raw MAD. The I image is ``dirty.image``
        unless the phase shift changed the working MS after it was made; then
        a Stokes I dirty image of the shifted MS (``noise_I``) is made the same
        way as the difference image. sigma_th sets the absolute CLEAN
        threshold of every self-cal image (``threshold_nsigma x sigma_th``,
        the same in every iteration) and the depth stages of the final image.
        Without a parallel-hand pair the Stokes I dirty-image RMS is used and
        the fallback is recorded.
        """
        cfg = self.cfg
        assert self.workdir is not None
        stokes = self._derived.get("noise_stokes")
        rule = cfg.imaging.noise_leakage
        if stokes is None:
            sigma = float(self._derived["dirty_rms"])
            info: Dict[str, Any] = {
                "value_jy_beam": sigma,
                "stokes": "I",
                "image": _image_name(self.workdir / "intermediate" / "dirty", 1),
                "reason": ("no parallel-hand pair (XX,YY or RR,LL) for a signal-free image; "
                           "off-source RMS of the Stokes I dirty image used instead (includes "
                           "source sidelobes, so it can overestimate the noise)"),
                # every key of the record, null where nothing was measured
                "leakage": {**leakage_corrected_noise(np.full((1, 1), np.nan)), "rule": rule, "applied": False,
                            "measured": False, "raw_jy_beam": None, "value_jy_beam": sigma, "i_image": None,
                            "fallback_reason": "no difference image: sigma_th is the Stokes I dirty image's rms"},
            }
            if cfg.imaging.threshold_mode == "pure_noise":
                warnings.warn(f"[AJISAI] {info['reason']}")
        else:
            interm = self.workdir / "intermediate"
            base = interm / f"noise_{stokes}"
            _safe_rmtree_glob(interm, f"noise_{stokes}.*")
            self._tclean(self._derived["working_vis"], base, niter=0, threshold_jy=0.0,
                         dirty=True, stokes=stokes)
            fits_path = interm / f"noise_{stokes}.fits"
            # the Stokes Q/U dirty image is signal-free by construction: no source to exclude, so the robust
            # scatter of every finite pixel is the estimator (the configured sigma_clip_excl left no pixel on a
            # 7 m image whose primary beam limits the field to a few beams; example observation)
            stats = self._export_and_stats(base, 1, fits_path, rms_method="mad")
            raw = float(stats["rms_jy_beam"])
            hands = "(XX-YY)/2" if stokes == "Q" else "(RR-LL)/2"
            leak: Dict[str, Any] = {"rule": rule}
            if rule == "subtract_i":
                q_img = load_fits_image(str(fits_path))
                i_fits, i_from, why = self._noise_i_image(q_img)
                i_data = load_fits_image(i_fits)["data2d"] if i_fits else None
                res = leakage_corrected_noise(q_img["data2d"], i_data)
                if why and res["fallback_reason"]:
                    res["fallback_reason"] = f"{why}; {res['fallback_reason']}"
                leak.update(res, raw_jy_beam=raw, i_image=i_from,
                            formula=("a_hat = sum(Q I)/sum(I^2) over the pixels where |I| > "
                                     f"{LEAKAGE_SOURCE_NSIGMA:g} x its MAD-based std; d = MAD-based std of "
                                     "(Q - a_hat I) over the pixels finite in both; value = min(MAD of Q, "
                                     "d sqrt(1 + a_hat^2)/(1 - a_hat^2)) (the gain-scale end of the band "
                                     "[d/sqrt(1 + a_hat^2), d sqrt(1 + a_hat^2)/(1 - a_hat^2)]); Q and I the dirty "
                                     "images of the same grid and weighting"))
                if res["applied"]:
                    sigma = float(res["value_jy_beam"])
                else:
                    sigma = raw
                    leak["value_jy_beam"] = raw
                    if not res["measured"] and not res.get("few_source_pixels"):
                        warnings.warn(f"[AJISAI] sigma_th: the Stokes I leakage is not removed "
                                      f"({res['fallback_reason']})")
            else:
                sigma = raw
                leak.update(leakage_corrected_noise(np.full((1, 1), np.nan)), applied=False, measured=False,
                            raw_jy_beam=raw, value_jy_beam=raw, i_image=None,
                            fallback_reason="ImagingConfig.noise_leakage='none': the MAD of the difference image")
            info = {
                "value_jy_beam": sigma,
                "stokes": stokes,
                "image": _image_name(base, 1),
                "rms_info": stats["rms_info"],
                "reason": ((f"MAD of the Stokes {stokes} dirty image ({hands}) with its copy of the Stokes I dirty "
                            f"image (a_hat = {leak['a_hat']:.4g} fitted where the source dominates, "
                            f"{100 * (leak['explained_fraction'] or 0.0):.1f} % of the sum of squares there) "
                            f"removed, the gain-scale (safe) end of the band: raw MAD {raw * 1e6:.3f} uJy/beam; same "
                            f"weighting, cell and imsize as the Stokes I images")
                           if leak.get("applied") else
                           (f"MAD of the Stokes {stokes} dirty image ({hands}) over its finite pixels, its copy "
                            f"of Stokes I not removed ("
                            + (leak.get("fallback_reason") or "the copy did not lower the value")
                            + "); same weighting, cell and imsize as the Stokes I images")),
                "leakage": leak,
            }
        if not (np.isfinite(sigma) and sigma > 0):
            raise RuntimeError(f"sigma_th is not positive ({sigma!r}); cannot set CLEAN thresholds")
        self._derived["sigma_th"] = sigma
        self.justification["derived"]["sigma_th"] = info
        if cfg.verbose:
            leak = info["leakage"]
            print(f"[AJISAI] sigma_th              : {sigma * 1e6:.3f} uJy/bm "
                  f"(Stokes {info['stokes']} dirty image"
                  + (f", Stokes I copy a = {leak['a_hat']:.4f} removed; raw {leak['raw_jy_beam'] * 1e6:.3f} uJy/bm)"
                     if leak.get("applied") else ")"))

    def _noise_i_image(self, q_img: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """The FITS of the Stokes I dirty image on the grid of the difference image ``q_img`` (a
        :func:`load_fits_image` dict) for :meth:`_measure_noise`: ``(fits path, image name, None)``, or
        ``(None, None, why)``.

        ``dirty.image`` (FITS ``dirty.fits``) when it was made from the working MS and field of the difference
        image; otherwise (the phase shift replaced the working MS) a Stokes I dirty image of the working MS,
        ``noise_I``, made as the difference image is. The grid (shape, reference pixel and value, increments of the
        two sky axes) must match.
        """
        assert self.workdir is not None
        interm = self.workdir / "intermediate"
        now = (str(self._derived["working_vis"]), str(self._derived.get("resolved_field_id")))
        if self._derived.get("dirty_image_of") == now:
            base = interm / "dirty"
            fits_path = interm / "dirty.fits"
        else:
            base = interm / "noise_I"
            fits_path = interm / "noise_I.fits"
            _safe_rmtree_glob(interm, "noise_I.*")
            try:
                self._tclean(self._derived["working_vis"], base, niter=0, threshold_jy=0.0, dirty=True,
                             stokes="I")
            except Exception as e:  # the raw MAD is used and the reason recorded
                if is_io_failure(e):
                    raise
                return None, None, f"the Stokes I dirty image of the working MS could not be made ({e})"
        name = _image_name(base, 1)
        if not fits_path.exists() or base.name == "noise_I":
            if not os.path.exists(name):
                return None, None, f"no Stokes I dirty image {name}"
            casatasks.exportfits(imagename=name, fitsimage=str(fits_path), overwrite=True, history=False)
        if not fits_path.exists():
            return None, None, f"the Stokes I dirty image {name} was not exported to {fits_path}"
        hq = q_img["header"]
        hi = load_fits_image(str(fits_path))["header"]
        keys = ("NAXIS1", "NAXIS2", "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "CDELT1", "CDELT2")
        diff = [k for k in keys if not np.isclose(float(hq.get(k, np.nan)), float(hi.get(k, np.nan)),
                                                  rtol=1e-9, atol=0.0)]
        if diff:
            return None, None, f"the Stokes I dirty image {name} is on another grid ({', '.join(diff)} differ)"
        return str(fits_path), name, None

    # ----------------------------------------------------------------------
    # _compute_scales: multiscale scales from the beam and the mask region
    # ----------------------------------------------------------------------
    def _compute_scales(self) -> None:
        """Multiscale scales (pixels) used by every multiscale/mtmfs tclean.

        ``ImagingConfig.scales`` if given; otherwise ``[0, 1, 3] x b`` with
        ``b`` the dirty-image beam FWHM in pixels (from CASA's
        multiscale example). Which scales serve a source best depends on its
        structure and there is no unique answer; a caller that knows the
        source (ASEBI's final image) gives its own scales. The mask-bounded
        ladder :func:`multiscale_scales` stays available to callers but is not
        the default: tested on one source only, and on a single long-baseline
        EB it reached scales the uv coverage does not see.

        Then, when the deconvolver uses scales, every scale (given or
        derived) whose scale-PSF, from the dirty image's PSF (the PSF of every
        CLEAN of the run), does not peak at the component's own position is
        dropped: the uv coverage does not see that scale, and when the
        largest sidelobe is negative CASA's multiscale minor cycle refuses to
        start and the CLEAN ends with an empty model
        (:func:`scale_psf_response`). A dropped given scale is warned about;
        both are recorded.
        """
        cfg = self.cfg
        img = cfg.imaging
        given = img.scales is not None
        if given:
            scales = [int(x) for x in img.scales]
            reason = "ImagingConfig.scales given by the caller"
        else:
            dirty = self.justification["derived"].get("dirty_image") or {}
            beam_as = math.sqrt((dirty.get("bmaj_arcsec") or 0.0) * (dirty.get("bmin_arcsec") or 0.0))
            beam_pix = beam_as / self._derived["cell_arcsec"] if beam_as > 0 else 0.0
            scales = scale_ladder(beam_pix, 3.0 * beam_pix * (1 + 1e-9))
            reason = (f"[0, 1, 3] x beam (beam = {beam_pix:.2f} pix; the v0.2 rule); larger scales only "
                      f"when the caller gives them")
        used = int(img.nterms) > 1 or img.deconvolver in ("multiscale", "mtmfs")
        candidates = list(scales)
        psf_check: Optional[Dict[str, Any]] = None
        if used and any(int(s) > 0 for s in scales):
            assert self.workdir is not None
            psf_path = _image_name(self.workdir / "intermediate" / "dirty", 1, "psf")
            scales, response = psf_supported_scales(_read_image_plane(psf_path), scales)
            dropped = [r["scale"] for r in response if not r["ok"] and r["scale"] > 0]
            psf_check = {
                "psf": psf_path,
                "response": response,
                "dropped": dropped,
                "rule": ("a scale is kept when its scale-PSF (the dirty PSF convolved twice with "
                         "CASA's component, MatrixCleaner::makeScale/makePsfScales) has its "
                         "largest magnitude at the PSF peak, the component's own position; "
                         "otherwise the uv coverage does not see the scale, and with a negative "
                         "largest sidelobe CASA's multiscale minor cycle refuses to start and "
                         "no component is CLEANed"),
            }
            if dropped:
                reason += (f"; scales {dropped} dropped: their scale-PSF does not peak at the "
                           f"component's position (no baseline short enough to see them)")
                if given:
                    warnings.warn(f"[AJISAI] ImagingConfig.scales {candidates}: scales {dropped} "
                                  f"dropped, their scale-PSF does not peak at the component's "
                                  f"position (with a negative sidelobe peak CASA's multiscale "
                                  f"minor cycle would not start); using {scales}")
        self._derived["scales"] = scales
        self.justification["derived"]["scales"] = {
            "value": scales,
            "used": used,
            "deconvolver": _deconvolver_kwargs(img.deconvolver, img.nterms, scales)["deconvolver"],
            "reason": reason,
            "candidates": candidates,
            "psf_check": psf_check,
        }
        if cfg.verbose:
            print(f"[AJISAI] multiscale scales     : {scales} pix"
                  + ("" if used else " (not used by this deconvolver)")
                  + (f" (dropped {psf_check['dropped']}: the uv coverage does not see them)"
                     if psf_check and psf_check["dropped"] else ""))

    def _user_mask_region(self) -> Optional[np.ndarray]:
        """The user mask (CRTF or mask image) on the dirty-image grid, or None."""
        cfg = self.cfg
        if cfg.imaging.mask_mode != "user" or not cfg.imaging.user_mask:
            return None
        assert self.workdir is not None
        path = cfg.imaging.user_mask
        dirty = _image_name(self.workdir / "intermediate" / "dirty", 1)
        try:
            if os.path.isdir(path):
                region = _read_image_plane(path)
                if region.shape != _read_image_plane(dirty).shape:
                    warnings.warn(f"[AJISAI] user mask {path} is not on the image grid; "
                                  f"scales are not bounded by it")
                    return None
            else:
                out = self.workdir / "intermediate" / "user_mask_on_grid.mask"
                _safe_rmtree_path(out)
                casatasks.makemask(mode="copy", inpimage=dirty, inpmask=path,
                                   output=str(out), overwrite=True)
                region = _read_image_plane(out)
        except Exception as e:  # scales fall back to (0, b, 3b)
            if is_io_failure(e):
                raise
            warnings.warn(f"[AJISAI] could not rasterise user mask {path}: {e}")
            return None
        return np.asarray(region) > 0.5

    # ----------------------------------------------------------------------
    # _make_initial_clean: pre-selfcal CLEAN image (Iter 0)
    # ----------------------------------------------------------------------
    def _loop_threshold_jy(self, previous_rms: float) -> float:
        """CLEAN threshold of a self-cal image (initial CLEAN and every iteration)."""
        img = self.cfg.imaging
        if img.threshold_mode == "pure_noise":
            return float(img.threshold_nsigma * self._derived["sigma_th"])
        return float(img.threshold_factor * previous_rms)

    def _threshold_reason(self) -> str:
        img = self.cfg.imaging
        if img.threshold_mode == "pure_noise":
            return (f"{img.threshold_nsigma:g} x sigma_th (absolute, the same for every "
                    f"self-cal image)")
        return f"{img.threshold_factor:g} x off-source RMS of the previous image (legacy)"

    def _make_initial_clean(self) -> None:
        """Run the first CLEAN to establish the model for the first gaincal.

        Operates on ``self._derived['working_vis']`` (the input MS, its
        relabelled copy, or the phase-shifted MS) with ``savemodel='none'``:
        the working MS is never written. The model is predicted into a
        temporary copy at the first self-cal iteration.
        """
        cfg = self.cfg
        assert self.workdir is not None
        working_vis = self._derived["working_vis"]
        interm = self.workdir / "intermediate"
        base = interm / "clean_iter0"
        _safe_rmtree_glob(interm, "clean_iter0.*")

        threshold_jy = self._loop_threshold_jy(self._derived["dirty_rms"])
        # ``usemask_kwargs`` carries everything mask-related INCLUDING the
        # ``interactive`` flag. For mask_mode='interactive', interactive=True
        # is set here; in all other modes (and in subsequent self-cal
        # iterations), interactive=False.
        usemask_kwargs = self._build_usemask_kwargs()
        nterms = self._tclean(working_vis, base, niter=cfg.imaging.niter,
                              threshold_jy=threshold_jy, mask_kwargs=usemask_kwargs, **self._start_model_kwargs())
        # Self-calibration needs this model: stop here, with the reason, if it is empty.
        # niter = 0 is a dirty image (e.g. ASEBI's bootstrap image): no model is expected.
        if int(cfg.imaging.niter) > 0:
            self._check_clean_model(base, nterms, threshold_jy, "initial CLEAN (iteration 0)")

        fits_path = interm / "clean_iter0.fits"
        stats = self._stage_image_stats(base, nterms, fits_path)
        self._refuse_runaway_image(base, stats)

        # Record as iteration 0
        rec = {
            "iteration": 0,
            "label": "no_selfcal",
            "calmode": "-",
            "solint": "-",
            "solint_s": None,
            "peak_jy_beam": stats["peak_jy_beam"],
            "rms_jy_beam": stats["rms_jy_beam"],
            "snr": stats["snr"],
            "dynamic_range": stats["dynamic_range"],
            "bmaj_arcsec": stats["bmaj_arcsec"],
            "bmin_arcsec": stats["bmin_arcsec"],
            "threshold_jy": threshold_jy,
            "n_gaincal_solutions": None,
            "status": "ok",
            "failure_reason": None,
            "image_path": _image_name(base, nterms),
            "image_base": str(base),
            "fits_path": str(fits_path),
            "caltable": None,
            "selfcal_ms": None,
        }
        self.metrics.append(rec)
        self.justification["iterations"].append(rec)
        self._add_stage({
            "stage": 0,
            "peak_tracking": stats.get("peak_tracking"),
            "label": "no_selfcal",
            "status": "ok",
            "data_ms": str(working_vis),
            "stage_ms": None,
            "image_base": str(base),
            "image": _image_name(base, nterms),
            "nterms": nterms,
            "model_image": _model_images(base, nterms),
            "threshold_jy": threshold_jy,
            "threshold_reason": self._threshold_reason(),
            "solve": None,
        })

        # Initial state for the iteration chain. good_vis is the MS whose
        # temporary copy the first gaincal/applycal will run on; its MODEL
        # column does not hold this model yet (the working MS is read-only).
        self._derived["good_vis"] = str(working_vis)
        self._derived["good_vis_model_from"] = None
        self._derived["last_image_base"] = str(base)
        self._derived["last_nterms"] = nterms
        self._derived["last_dr"] = stats["dynamic_range"]
        self._derived["last_rms"] = stats["rms_jy_beam"]
        self._derived["last_peak"] = stats["peak_jy_beam"]
        self._derived["initial_mask_path"] = _image_name(base, nterms, "mask")

        if cfg.verbose:
            print(f"[AJISAI] iter 0 (no selfcal)   : DR={stats['dynamic_range']:.1f}, "
                  f"peak={stats['peak_jy_beam']*1e3:.3f} mJy/bm, "
                  f"RMS={stats['rms_jy_beam']*1e6:.2f} uJy/bm "
                  f"(threshold {threshold_jy*1e6:.2f} uJy)")

    # ----------------------------------------------------------------------
    # _run_iteration: one self-cal iteration
    # ----------------------------------------------------------------------
    def _run_iteration(self, idx: int, step: SelfcalStep) -> None:
        """Run one self-cal iteration with failure detection.

        Data hygiene (the caller's MS and earlier stage MSs are never
        written):

        1. copy the previous stage's MS to a temporary MS;
        2. predict the previous image's model into the copy if the previous
           stage MS does not already carry it (``ft``, checked);
        3. gaincal on the copy; applycal on the copy;
        4. split CORRECTED of the copy -> ``intermediate/selfcal_<idx>.ms``
           (DATA only) and delete the copy;
        5. image ``selfcal_<idx>.ms`` (``savemodel='none'``) and predict that
           image's model into its MODEL column (checked). The stage MS then
           holds DATA + MODEL and is not modified again.
        """
        cfg = self.cfg
        assert self.workdir is not None
        interm = self.workdir / "intermediate"
        caltable = interm / f"sc{idx}.pcal"
        out_vis = interm / f"selfcal_{idx}.ms"
        tmp_vis = interm / f"selfcal_{idx}_applycal.tmp.ms"
        clean_base = interm / f"clean_sc{idx}"
        fits_path = interm / f"clean_sc{idx}.fits"

        # Cleanup any stale files from previous run (safe: only within workdir)
        _safe_rmtree_path(caltable)
        _remove_before_write(out_vis)
        _safe_rmtree_path(tmp_vis)
        _safe_rmtree_glob(interm, f"clean_sc{idx}.*")

        # Resolve solint expression like "6*IT"
        solint_str = self._resolve_solint(step.solint)
        field_id = self._derived["resolved_field_id"]
        refant = self._derived["refant"]
        self._casa_references = []
        # SFG: the model this stage solves with is not one CLEANed in a growth of the mask that was undone
        self._sfg_remake_after_undo(self._last_applied_stage())
        prev_vis = self._derived["good_vis"]
        prev_base = self._derived["last_image_base"]
        prev_nterms = self._derived["last_nterms"]

        if cfg.verbose:
            print(f"[AJISAI] --- iter {idx} ({step.label}) "
                  f"calmode={step.calmode} solint={solint_str} ---")

        # === 1-4. solve and apply on a temporary copy of the previous stage MS ===
        _copy_ms(prev_vis, tmp_vis)
        nu_ref = None
        try:
            if self._derived.get("good_vis_model_from") != prev_base:
                model_info = self._predict_model(tmp_vis, prev_base, prev_nterms)
            else:
                model_info = {"model_image": _model_images(prev_base, prev_nterms),
                              "nterms": prev_nterms,
                              "reffreq_hz": self._derived.get("good_vis_model_reffreq_hz")}

            n_solutions, gaincal_ok = self._run_gaincal(
                input_vis=str(tmp_vis),
                caltable=str(caltable),
                solint=solint_str,
                step=step,
                field_id=field_id,
                refant=refant,
            )
            if not gaincal_ok or n_solutions == 0:
                # No usable solutions: applycal cannot run, no new MS can be made.
                # This is the one case where the iteration is structurally unable
                # to produce output. Record it and move on; next iteration tries
                # with its own solint against the same good_vis.
                self._record_skipped_iteration(
                    idx, step, solint_str,
                    reason=(f"gaincal returned 0 solutions (all below "
                            f"minsnr={cfg.gaincal.minsnr})"),
                )
                return

            common_phase = remove_common_phase([caltable], tmp_vis) if step.calmode != "a" else None

            # === plot the gain table (justification artifact) ===
            self._plot_gain_table(str(caltable), idx, step)

            # a user combine with spw solves the spws together; each
            # EB's reference frequency into the table's label spws (gaincal writes it into the first label only)
            if "spw" in [c.strip() for c in str(cfg.gaincal.combine).split(",")]:
                nu_ref = self._write_fixed_reference_frequencies(str(tmp_vis), str(caltable), field_id)

            # === applycal on the copy, then split corrected -> stage MS ===
            selection = {"refant_id": self._derived.get("refant_id"), "casa_references": self._casa_references}
            if common_phase is not None:
                selection["common_phase"] = common_phase
            spwmap = [int(x) for x in cfg.gaincal.spwmap]
            combined = "spw" in [c.strip() for c in str(cfg.gaincal.combine).split(",")]
            missing = _missing_solutions(prev_vis, [str(caltable)],
                                         lambda o, w: [spwmap[w] if w < len(spwmap) else w],
                                         lambda w: "all" if combined else w, field_id, cfg.gaincal.minblperant)
            if missing:
                selection["missing_observations"] = _missing_record(prev_vis, missing)
                _warn_missing(f"iteration {idx}", selection["missing_observations"])
            _stage_diagnostics(selection, tmp_vis, field_id, [(str(caltable), {"global": cfg.gaincal.spwmap})],
                               cfg.gaincal.applycal_interp, {})
            self._applycal(tmp_vis, caltable, leave=missing)
            _split_ms(
                vis=str(tmp_vis),
                outputvis=str(out_vis),
                datacolumn="corrected",
            )
        finally:
            _safe_rmtree_path(tmp_vis, "applycal receptacle of the stage, removed after its split")

        solution_stats = self._caltable_solution_stats(str(caltable))

        # === 5. image the new stage MS (read-only), then store its model ===
        # Self-cal iterations reuse the mask of the initial CLEAN (or the
        # user's CRTF in mask_mode='user'); interactive=False always.
        threshold_jy = self._loop_threshold_jy(self._derived["last_rms"])
        usemask_kwargs = self._build_usemask_kwargs(
            existing_mask=self._derived.get("initial_mask_path"),
        )
        # (with mask_growth="sfg", a CLEAN that stops while a growth is pending is redone in the mask before it)
        nterms, own_model, stats = self._stage_clean(out_vis, clean_base, fits_path, threshold_jy, usemask_kwargs)
        # === 6. image stats (DR-based) on the tt0 image: computed in _stage_clean ===

        # === 7. anomaly detection (informational only — does NOT alter flow) ===
        is_anomaly, anomaly_reason = self._detect_iter_anomaly(stats, n_solutions)

        # === 8. record metrics and the solve information ===
        g = cfg.gaincal
        solve = build_solve_info(
            table=str(caltable),
            solint=solint_str,
            solint_s=solint_seconds(solint_str, self._derived.get("avg_int_time_sec")),
            combine=self._combine_for_fields(g.combine),
            refant=refant, refant_id=self._derived.get("refant_id"),
            antenna_names=self._derived.get("antenna_names", ()), field=str(field_id),
            calmode=step.calmode,
            gaintype=g.gaintype,
            minsnr=g.minsnr,
            minblperant=g.minblperant,
            solnorm=step.solnorm,
            interp=g.applycal_interp,
            applymode=g.applymode,
            calwt=g.calwt,
            spwmap=g.spwmap,
            model_image=model_info["model_image"],
            model_nterms=model_info["nterms"],
            model_reffreq_hz=model_info.get("reffreq_hz"),
            solved_on=str(prev_vis),
            stage_ms=str(out_vis),
            n_solutions=n_solutions,
            flagged_solution_fraction=solution_stats,
        )
        solve["applycal"]["reference_frequency"] = nu_ref      # None without spw
        rec = {
            "iteration": idx,
            "label": step.label,
            "calmode": step.calmode,
            "solint": solint_str,
            "solint_s": solve["solint_s"],
            "peak_jy_beam": stats["peak_jy_beam"],
            "rms_jy_beam": stats["rms_jy_beam"],
            "snr": stats["snr"],
            "dynamic_range": stats["dynamic_range"],
            "bmaj_arcsec": stats["bmaj_arcsec"],
            "bmin_arcsec": stats["bmin_arcsec"],
            "threshold_jy": threshold_jy,
            "n_gaincal_solutions": n_solutions,
            "status": "anomaly" if is_anomaly else "ok",
            "anomaly_reason": anomaly_reason,
            "image_path": _image_name(clean_base, nterms),
            "image_base": str(clean_base),
            "fits_path": str(fits_path),
            "caltable": str(caltable),
            "selfcal_ms": str(out_vis),
        }
        self.metrics.append(rec)
        self.justification["iterations"].append(rec)
        self._add_stage({
            "stage": idx,
            "peak_tracking": stats.get("peak_tracking"),
            "label": step.label,
            "status": rec["status"],
            "data_ms": str(out_vis),
            "stage_ms": str(out_vis),
            "stage_ms_columns": "DATA + MODEL (model of this stage's image)",
            "image_base": str(clean_base),
            "image": _image_name(clean_base, nterms),
            "nterms": nterms,
            "model_image": own_model["model_image"],
            "threshold_jy": threshold_jy,
            "threshold_reason": self._threshold_reason(),
            "solve": solve,
            "selection": selection,
        })

        # === 9. ALWAYS update good_vis (all iterations complete by design) ===
        # AJISAI design: anomalies are logged but do NOT trigger fallback.
        # The MS chain is always continuous. Best-iteration selection at the
        # end handles cases where an anomaly degraded the result.
        self._derived["good_vis"] = str(out_vis)
        self._derived["good_vis_model_from"] = str(clean_base)
        self._derived["good_vis_model_reffreq_hz"] = own_model.get("reffreq_hz")
        self._derived["last_image_base"] = str(clean_base)
        self._derived["last_nterms"] = nterms
        self._derived["last_dr"] = stats["dynamic_range"]
        self._derived["last_rms"] = stats["rms_jy_beam"]
        self._derived["last_peak"] = stats["peak_jy_beam"]

        if is_anomaly:
            warnings.warn(
                f"[AJISAI] iter {idx} ({step.label}) anomaly detected: "
                f"{anomaly_reason}. Pipeline continues; see justification.json."
            )
            if cfg.verbose:
                print(f"[AJISAI]   → ANOMALY ({anomaly_reason}). "
                      f"Pipeline continues.")
        else:
            if cfg.verbose:
                print(f"[AJISAI]   → ok. DR={stats['dynamic_range']:.1f}, "
                      f"RMS={stats['rms_jy_beam']*1e6:.2f} uJy/bm")

    # ----------------------------------------------------------------------
    # schedule.mode="data": stages and solution intervals from the data
    # ----------------------------------------------------------------------
    def _run_data_driven(self) -> None:
        """Phase self-calibration with data-driven stages.

        Stage 1 solves one phase per execution block; its held-out change
        (G2) is computed and the stage is skipped only below -2 sigma. Each
        later stage measures s, r_i, D_eff and kappa on the current data and
        model, builds the candidate intervals (divisors of the median scan
        length in integrations, the scan, the EB), gates them on the
        predicted solution SNR (G1), predicts V(T), evaluates the predicted
        best, its neighbours and the EB on held-out integrations (G2, numpy,
        no gaincal per candidate), chooses with rules A/B and accepts when
        the corrected improvement exceeds 1 sigma (no floor); gaincal runs
        only for the chosen interval. At most three phase stages; the run
        stops at the first stage that is not accepted. Every accepted stage
        is re-imaged, so the last accepted stage's image is the final
        self-cal image. All quantities, candidates, gates, decisions and
        reasons are recorded under ``stages[k]["selection"]``.
        """
        cfg = self.cfg
        # the spw grouping policy; a configured combine with 'spw' forces
        # the combined solve for every stage (the setting before the rule), recorded as an override
        forced_all = "spw" in [x.strip() for x in cfg.gaincal.combine.split(",")]
        policy = "all" if forced_all else cfg.gaincal.spw_mode
        combine_spw = "all" if policy in ("all", "auto") else "spw"
        self._sc: Dict[str, Any] = {
            "state0": None, "geom": None, "halves": False, "chain": [], "best_iteration": 0,
            "combine_spw": combine_spw, "pending_g3": None, "spwmap": None,
            "spw_policy": policy, "spw_policy_override": ("gaincal.combine includes 'spw'" if forced_all else
                                                          ("gaincal.spw_mode" if policy != "auto" else None)),
            # the ML phase tables of the later stages need the band halves
            # (z_cv); "ml" is cleared (with the reason) when the band cannot be halved
            "ml": cfg.gaincal.phase_solver == "ml", "ml_unavailable": None,
        }
        summary: Dict[str, Any] = {
            "mode": "data",
            "spec": "data-driven phase self-calibration",
            "rules": {
                "g1_snr_min": _solint.G1_SNR_MIN,
                "gaincal_minsnr": float(cfg.gaincal.minsnr),
                "accept": f"corrected held-out improvement > max({_solint.ACCEPT_SIGMA:g} sigma, "
                          f"{_solint.ACCEPT_FLOOR:g}) (phase stages have no floor)",
                "acceptance_mode": cfg.acceptance,
                "stage1_skip": f"corrected held-out improvement < -{_solint.STAGE1_SKIP_SIGMA:g} sigma",
                # Recorded with the other rules
                "dr_veto": (f"from stage {_solint.DR_VETO_FROM_STAGE} on (constants stage and re-solves included) a "
                            f"held-out-accepted stage whose image dynamic range is below the previous applied "
                            f"stage's is not applied (rejected, stop)"),
                "max_phase_stages": _solint.MAX_PHASE_STAGES,
                "resolve_max": _solint.RESOLVE_MAX,    # Re-solves after an accepted constants stage
                "loss_table": {"snr": list(_solint.LOSS_TABLE_SNR),
                               "neg_ln_C": list(_solint.LOSS_TABLE_NEG_LN_C)},
                # the amplitude stage (ASEBI_API 5): its schedule and rules
                "amplitude": dict(_ampstage.rules_record(), schedule=cfg.schedule.amplitude),
                "candidate_step": (f"least common multiple of the integration times (within "
                                   f"{_solint.IT_MATCH_RTOL:.0%}) up to "
                                   f"{_solint.IT_LCM_MAX_FACTOR:g} x the longest, else the "
                                   f"median integration time"),
                "nearest_trigger_two_D_rad2": _solint.NEAREST_TRIGGER_2D,
                "applycal_interp": cfg.gaincal.applycal_interp,
                # ML phase solutions apply to stage 2 and the later short stages.
                "phase_solver": cfg.gaincal.phase_solver,
                "ml_gate": (f"valid and G1 (predicted SNR >= {_solint.G1_SNR_MIN:g}) and z_cv >= "
                            f"{_mlphase.ZCV_MIN:g} (band-half cross-validated in-phase SNR)"),
                "ml_n_iter": _mlphase.N_ITER,
                "ml_loss_table": {"snr": list(_mlphase.ML_LOSS_SNR), "neg_ln_C": list(_mlphase.ML_LOSS_NEG_LN_C)},
                "h3_rule": cfg.gaincal.h3_rule,
                "per_antenna": cfg.gaincal.per_antenna,
                "per_antenna_rule": (f"{_perant.RULE}: each antenna the shortest interval >= the stage's at which "
                                     f"its network Fisher SNR >= {_perant.FISHER_W_MIN:g}; applied when the paired "
                                     f"held-out difference > {_solint.ACCEPT_SIGMA:g} sigma"),
            },
            "combine_spw": combine_spw,
            "spw_policy": policy,
            "spw_policy_override": self._sc["spw_policy_override"],
            "spw_rule": ("stage 1 per spw (and per polarisation when its "
                         "SNR allows), with the spws combined when per spw fails G1 and combined passes "
                         "(stage1_spw_fallback); shorter stages with the spws combined, applied with spwmap and linearPD, "
                         "unless the held-out test adopts a per-baseband or per-spw solve; the per-spw constants "
                         "re-measured after the short stages (constants stage)"),
            "stages": [],
        }
        self.justification["selfcal"] = summary
        stop_reason = f"the limit of {_solint.MAX_PHASE_STAGES} phase stages was reached"
        k_last = 0
        for k in range(1, _solint.MAX_PHASE_STAGES + 1):
            decision, reason = self._data_stage(k)
            summary["stages"].append({"stage": k, "decision": decision, "reason": reason,
                                      "spw_mode": self._sc.get("stage_modes", {}).get(k)})
            k_last = k
            if decision == "stop":
                stop_reason = reason
                break
        # the constants stage: after an accepted short stage, the per-spw constants
        # (one solution per EB per spw) are re-measured on the corrected data and applied only when G2 accepts
        short_accepted = any(st.cand.get("kind") != "eb" for st in self._sc["chain"])
        n_spw = int(np.unique(self._sc["chain"][-1].state.spw).size) if self._sc["chain"] else 0
        if short_accepted and policy == "auto" and n_spw > 1:
            kc = k_last + 1
            decision, reason = self._data_stage(kc, constants=True)
            summary["stages"].append({"stage": kc, "decision": decision, "reason": reason, "constants": True,
                                      "spw_mode": self._sc.get("stage_modes", {}).get(kc)})
            summary["constants_stage"] = {"stage": kc, "decision": decision, "reason": reason}
            summary["resolve_stages"] = self._resolve_stages(kc, decision, summary)
        else:
            summary["constants_stage"] = {"attempted": False,
                                          "reason": ("no short stage was accepted" if not short_accepted else
                                                     "one spectral window" if policy == "auto" else
                                                     f"spw policy {policy!r}")}
            summary["resolve_stages"] = {"attempted": False, "max": _solint.RESOLVE_MAX, "stages": [],
                                         "reason": "no constants stage"}
        self._finish_g3()
        # the amplitude stage comes after the final image (_amplitude_stage); until then
        # the record says why it has not run
        summary["amplitude_stage"] = _ampstage.stage_record(
            "not_attempted",
            ("schedule.amplitude='never'" if cfg.schedule.amplitude == "never"
             else "schedule.amplitude='conditional': tried after the final image"),
            {})
        accepted = [st["stage"] for st in self.stages
                    if st["stage"] > 0 and st.get("status") in ("ok", "anomaly")]
        loop_stop_reason = stop_reason
        # the end of the whole run (the last constants stage or re-solve), not only of the loop
        stop_reason = run_stop_reason(loop_stop_reason, summary["stages"], summary.get("resolve_stages"))
        summary.update({
            "accepted_stages": accepted,
            "best_stage": accepted[-1] if accepted else 0,
            "stop_reason": stop_reason,
            "loop_stop_reason": loop_stop_reason,
            "g2_split": (self._sc["geom"] and _solint.split_mode(self._sc["geom"],
                                                                 self._sc["halves"])),
            "spwmap": self._sc["spwmap"],
            "spwmap_record": self._sc.get("spwmap_record"),
            "split_note": self._sc.get("split_note"),
            "it_step": (dict(self._sc["geom"].it_step_record) if self._sc["geom"] is not None
                        else None),
            # how the integrations were found (INTERVAL)
            "time_geometry": (dict(self._sc["geom"].time_record) if self._sc["geom"] is not None
                              else None),
        })
        summary["ml_unavailable"] = self._sc.get("ml_unavailable")
        self._derived["selfcal_summary"] = summary
        if cfg.verbose:
            print(f"[AJISAI] self-cal (mode='data'): accepted stages {accepted or 'none'}; "
                  f"{stop_reason}")

    def _read_state(self, vis) -> "_solint.VisSummary":
        """Reduce DATA/MODEL/WEIGHT/FLAG of an AJISAI MS once; track its phase to state 0."""
        self._check_antenna_rows(vis)
        sc = self._sc
        fid = self._derived["resolved_field_id"]
        want = bool(sc["halves"] or sc.get("ml"))
        # the sums per hand: after a table per polarisation, and in state 0 when such a stage can come
        per_hand = bool(sc.get("per_polarisation_applied")
                        or (sc["state0"] is None and self.cfg.gaincal.stage1_per_polarisation))
        try:
            st = read_vis_summary(str(vis), fid, band_halves=want, per_hand=per_hand)
        except RuntimeError as e:   # a spw with one channel: no band halves, so no z_cv for the ML gate
            if is_io_failure(e) or sc["halves"] or not sc.get("ml"):
                raise
            sc["ml"] = False
            sc["ml_unavailable"] = (f"the band cannot be halved ({e}): no cross-validated z_cv for the ML gate; "
                                    f"the later stages use gaincal (phase_solver 'casa')")
            warnings.warn(f"[AJISAI] {sc['ml_unavailable']}")
            st = read_vis_summary(str(vis), fid, band_halves=False, per_hand=per_hand)
        if sc["state0"] is None:
            geom = _solint.geometry(st)
            if _solint.split_mode(geom, True) == "band" and st.y_half is not None:
                sc["halves"] = True
            if _solint.split_mode(geom, True) == "band" and not sc["halves"]:
                try:
                    st = read_vis_summary(str(vis), fid, band_halves=True, per_hand=per_hand)
                    sc["halves"] = True
                    geom = _solint.geometry(st)
                except RuntimeError as e:   # a spw with one channel: no band halves
                    if is_io_failure(e):
                        raise
                    sc["split_note"] = (f"scans have fewer than {_solint.BAND_SPLIT_BELOW_NINT} "
                                        f"integrations but the band cannot be halved ({e}); "
                                        f"G2 uses the even/odd split")
                    warnings.warn(f"[AJISAI] {sc['split_note']}")
            st.y_hand = st.y_half_hand = None       # state 0 needs only S_hand, for the later states
            sc["state0"] = st
            sc["geom"] = geom
        else:
            st.track_phase(sc["state0"])
            # Memory: the stages accepted so far keep their states. Share state 0's identical
            # row arrays and drop S, which only phase tracking reads (state 0 keeps its own).
            if st is not sc["state0"]:
                st.share_rows(sc["state0"])
                st.S = None
        return st

    def _data_spwmap(self, state, caltable: str, mode=None, history=None) -> Optional[Dict[str, Any]]:
        """applycal spwmap of a combined-spw table, from the spw labels gaincal wrote in it.

        Per observation, every spw with data is mapped to
        the label gaincal wrote for that observation, read from all rows of the
        table (flagged solutions included). The lowest spw of an observation is
        not always the label (EBs of one setup merged by concat: labels 0, 1, 1;
        a lowest spw without rows in some intervals), and a map built from the
        spws with valid data missed a fully flagged lowest spw that still
        labels the solutions ([0, 1] instead of [0, 0]: no spw-1 row
        corrected). An observation with several labels has its other labels'
        rows relabelled to its lowest label (a direct edit of the table AJISAI
        just wrote, recorded); when no single map serves every observation,
        applycal runs per observation. A configured ``GainCalConfig.spwmap``
        that differs from the table's is warned about and not used. Returns
        None without spw combination; the caller then applies the identity map
        (one solution per spw) and warns when a spwmap is configured.
        """
        g = self.cfg.gaincal
        mode = _solint.spw_mode(self._sc["combine_spw"] if mode is None else mode)
        if mode == "spw":
            return None
        labels = self._caltable_spw_labels(caltable)
        spws: Dict[int, List[int]] = {}
        for o in np.unique(state.obs):
            spws[int(o)] = sorted(int(x) for x in np.unique(state.spw[state.obs == o]))
        nspw = int(self._derived.get("nspw") or (int(state.spw.max()) + 1))
        nspw = max([nspw] + [max(v) + 1 for v in labels.values() if v])
        if mode == "bb":
            rec = _solint.spwmap_from_baseband_labels(labels, spws, state.spw_baseband or {}, nspw)
            rec["labels_by_observation"] = {str(o): list(v) for o, v in sorted(labels.items())}
            rec["mode"] = "bb"
            if rec["relabel"]:
                rec["relabelled_rows"] = self._relabel_caltable_spws(caltable, rec["relabel"], history)
            self._separate_shared_labels(caltable, state, rec, spws, nspw, history)
            rec["reference_frequency"] = self._write_reference_frequencies(caltable, state, rec, spws)
            return rec
        rec = _solint.spwmap_from_labels(labels, spws, nspw)
        rec["labels_by_observation"] = {str(o): list(v) for o, v in sorted(labels.items())}
        if rec["relabel"]:
            rec["relabelled_rows"] = self._relabel_caltable_spws(caltable, rec["relabel"], history)
        self._separate_shared_labels(caltable, state, rec, spws, nspw, history)
        rec["reference_frequency"] = self._write_reference_frequencies(caltable, state, rec, spws)
        if g.spwmap:
            conf = [int(x) for x in g.spwmap]
            agrees = rec["global"] is not None and conf == rec["global"]
            rec["configured"] = conf
            if not agrees:
                msg = (f"GainCalConfig.spwmap {conf} does not match the spw labels in {caltable} "
                       f"(per observation {rec['label']}); the table's map is used "
                       f"({rec['global'] if rec['global'] is not None else rec['per_observation']})")
                rec["configured_warning"] = msg
                warnings.warn(f"[AJISAI] {msg}")
        return rec

    @staticmethod
    def _caltable_spw_labels(caltable: str) -> Dict[int, List[int]]:
        """Observation -> the SPECTRAL_WINDOW_ID values of all rows of a gain table."""
        tb = casatools.table()
        tb.open(str(caltable))
        try:
            if tb.nrows() == 0:
                return {}
            obs = tb.getcol("OBSERVATION_ID")
            spw = tb.getcol("SPECTRAL_WINDOW_ID")
        finally:
            tb.close()
        return {int(o): sorted(set(int(x) for x in spw[obs == o])) for o in np.unique(obs)}

    @staticmethod
    def _relabel_caltable_spws(caltable: str, relabel: Dict[Any, Any], history=None) -> Dict[str, int]:
        """Give the rows of an observation carrying the listed labels its lowest spw label (one label per
        observation, or per baseband of a per-baseband table: keys "observation:baseband").

        A combined-spw solution is one solution for all spws of its interval; its
        label only names the spw whose frequency linearPD scales the phase from
        (a ratio of the spw frequencies, < 1 % across a band). Rows that would
        duplicate an existing (time, antenna) solution of the target label are
        left alone. The table is then rewritten in gaincal's row order
        (spw, time, antenna): applycal reads each spw's solutions in row order,
        and relabelled rows left at the end of the table were mis-interpolated
        (CASA 6.5.1, ``tests/test_casa_spwmap.py``). Returns the number of
        relabelled rows per observation.
        """
        out: Dict[str, int] = {}
        caltable = str(caltable)
        tb = casatools.table()
        tb.open(caltable, nomodify=False)
        try:
            obs = tb.getcol("OBSERVATION_ID")
            spw = tb.getcol("SPECTRAL_WINDOW_ID")
            t = tb.getcol("TIME")
            ant = tb.getcol("ANTENNA1")
            new = spw.copy()
            for key, (labs, target) in relabel.items():
                o = int(str(key).split(":")[0])
                sel = (obs == o) & np.isin(spw, [int(x) for x in labs])
                have = set(zip(np.round(t[(obs == o) & (spw == int(target))], 6).tolist(),
                               ant[(obs == o) & (spw == int(target))].tolist()))
                idx = [i for i in np.flatnonzero(sel)
                       if (round(float(t[i]), 6), int(ant[i])) not in have]
                new[idx] = int(target)
                out[str(key)] = len(idx)
            changed = bool(np.any(new != spw))
            if changed:
                tb.putcol("SPECTRAL_WINDOW_ID", new)
        finally:
            tb.close()
        if changed:
            tmp = caltable.rstrip("/") + ".sorted.tmp"
            _safe_rmtree_path(tmp)
            tb.open(caltable)
            try:
                srt = tb.query("", sortlist="SPECTRAL_WINDOW_ID,TIME,ANTENNA1")
                try:
                    if history is not None:
                        try:
                            history.reorder(srt.rownumbers())
                        except Exception:
                            # Keep the total even if the sort cannot be traced.
                            history.lost()
                    srt.copy(newtablename=tmp, deep=True, valuecopy=True)
                finally:
                    srt.close()
            finally:
                tb.close()
            _safe_rmtree_path(caltable, "gain table replaced by its re-sorted copy")
            os.rename(tmp, caltable)
        return out

    def _separate_shared_labels(self, caltable: str, state, rec: Dict[str, Any], spws: Dict[int, List[int]],
                                nspw: int, history=None) -> None:
        """Move the solutions of the EBs that share a label with EBs of another reference frequency to an unused
        spw of their own, and remake the spwmap record ``rec`` from the relabelled table (in place).

        When concat merges a spw shared by several EBs, gaincal
        can then label the combined solutions of EBs of different spws with
        that one spw, and one CHAN_FREQ cannot hold their reference
        frequencies. ``solint.separate_shared_labels`` chooses the moves (the
        new label is one of the EB's own spws, of its baseband in a
        per-baseband table, whose row in the table has one channel); the rows
        are relabelled with :meth:`_relabel_caltable_spws` (a direct edit of the
        table AJISAI just wrote) and ``global``, ``per_observation`` (and
        ``label`` or ``missing``) are those of the relabelled table, so applycal
        runs per observation where one map cannot serve all. The moves are
        recorded in ``rec["separated"]`` and ``rec["reference_frequency"]
        ["separated"]``; no warning (each EB is then scaled from its own
        nu_ref, as G2 is). Without spw frequencies nothing is done.
        """
        rec["separated"] = []
        if not state.spw_freq_hz:
            return
        labels = self._caltable_spw_labels(caltable)
        sep = _solint.separate_shared_labels(rec["per_observation"], labels, spws, state.spw_freq_hz,
                                             state.spw_bandwidth_hz, self._single_channel_spw_rows(caltable))
        if not sep["moves"]:
            return
        moved = self._relabel_caltable_spws(
            caltable, {f"{m['observation']}:{m['from']}": ([m["from"]], m["to"]) for m in sep["moves"]}, history)
        labels = self._caltable_spw_labels(caltable)
        if rec.get("mode") == "bb":
            new = _solint.spwmap_from_baseband_labels(labels, spws, state.spw_baseband or {}, nspw)
        else:
            new = _solint.spwmap_from_labels(labels, spws, nspw)
        for k in ("global", "per_observation", "label", "missing"):
            if k in new:
                rec[k] = new[k]
        rec["separated"] = [dict(m, rows=int(moved.get(f"{m['observation']}:{m['from']}", 0)))
                            for m in sep["moves"]]
        rec["separation_rule"] = sep["rule"]

    @staticmethod
    def _single_channel_spw_rows(caltable: str) -> List[int]:
        """The spw rows of a gain table's SPECTRAL_WINDOW with one channel (the labels whose CHAN_FREQ can carry a
        reference frequency)."""
        tb = casatools.table()
        tb.open(str(caltable) + "/SPECTRAL_WINDOW")
        try:
            return [i for i in range(tb.nrows())
                    if np.atleast_1d(np.asarray(tb.getcell("CHAN_FREQ", i))).size == 1]
        finally:
            tb.close()

    def _write_reference_frequencies(self, caltable: str, state, rec: Dict[str, Any],
                                     spws: Dict[int, List[int]]) -> Dict[str, Any]:
        """Write each label spw's reference frequency into the combined-spw table (CHAN_FREQ of its row in the
        table's SPECTRAL_WINDOW), the value G2 scales with (``VisSummary.freq_factor``).

        applycal 'linearPD' scales the
        phase of spw ``s`` by ``nu_s / CHAN_FREQ(label)``; REF_FREQUENCY is not
        read (CASA 6.5.6 and 6.7.4). gaincal writes the bandwidth-weighted mean of
        all selected spws into the first label of each call only and leaves the
        other labels at their own spw centre, so a table of several EBs scaled
        the later EBs from the wrong frequency (example observation 12 m: -3.6 % to +6.5 %).
        Each label gets ``solint.label_reference_frequencies`` of the table's
        labels (after any relabelling and the separation of shared labels,
        :meth:`_separate_shared_labels`), the spwmap of each observation and
        the spws with data; the record carries the separation's moves
        (``separated``). A direct edit of the table AJISAI just wrote, recorded
        with the value gaincal had written. A label row with more than one
        channel is left alone and recorded (not met for gaintype T/G tables).
        """
        if not state.spw_freq_hz:
            return {"column": "CHAN_FREQ", "labels": {}, "conflicts": {},
                    "skipped": {"all": "the summary has no spw frequencies"}}
        labels = self._caltable_spw_labels(caltable)
        ref = _solint.label_reference_frequencies(rec["per_observation"], labels, spws, state.spw_freq_hz,
                                                  state.spw_bandwidth_hz)
        out = self._put_reference_frequencies(caltable, ref)
        out["separated"] = [dict(m) for m in rec.get("separated") or []]
        return out

    def _write_fixed_reference_frequencies(self, vis: str, caltable: str, field_id) -> Dict[str, Any]:
        """The fixed schedule's counterpart of :meth:`_write_reference_frequencies`: a table solved by one gaincal
        with ``spw`` in the user's ``GainCalConfig.combine`` gets, in every label spw, the bandwidth-weighted mean
        centre frequency of the spws with data of each observation it serves (``solint.
        combined_solve_reference_frequencies``; ``vis`` is the MS the table was solved on), whichever
        ``GainCalConfig.spwmap`` then applies it.

        Every combined-spw table that AJISAI creates gets the same direct
        edit, record and warnings as the data mode; the table and its spw labels are otherwise unchanged (no
        relabelling: the fixed schedule applies the configured spwmap).
        """
        freq, _ = spectral_window_info(str(vis))
        bw = spectral_window_bandwidths(str(vis))
        spws = spws_with_data(str(vis), field_id)
        ref = _solint.combined_solve_reference_frequencies(self._caltable_spw_labels(caltable), spws, freq, bw)
        return self._put_reference_frequencies(caltable, ref)

    @staticmethod
    def _put_reference_frequencies(caltable: str, ref: Dict[str, Any]) -> Dict[str, Any]:
        """Write ``ref["labels"]`` (``solint.label_reference_frequencies``) into the CHAN_FREQ of the label spw
        rows of ``caltable``'s SPECTRAL_WINDOW (a direct edit of the table AJISAI just wrote), recorded with the
        value gaincal had written; a label row with more than one channel is left alone and recorded (not met for
        gaintype T/G tables). Warns about conflicts and skipped labels."""
        out: Dict[str, Any] = {"column": "CHAN_FREQ", "labels": {}, "conflicts": {}, "skipped": {},
                               "rule": ref["rule"]}
        out["conflicts"] = {str(lab): {str(o): v for o, v in per.items()} for lab, per in ref["conflicts"].items()}
        tb = casatools.table()
        tb.open(str(caltable) + "/SPECTRAL_WINDOW", nomodify=False)
        try:
            for lab, r in sorted(ref["labels"].items()):
                cf = np.atleast_1d(np.asarray(tb.getcell("CHAN_FREQ", int(lab)), dtype=float))
                if cf.size != 1:
                    out["skipped"][str(lab)] = f"the label spw row has {cf.size} channels"
                    continue
                tb.putcell("CHAN_FREQ", int(lab), np.array([float(r["nu_ref_hz"])]))
                out["labels"][str(lab)] = {"nu_ref_hz": float(r["nu_ref_hz"]), "gaincal_hz": float(cf[0]),
                                           "observations": [int(o) for o in r["observations"]],
                                           "spws": [int(x) for x in r["spws"]]}
        finally:
            tb.close()
        for lab, per in out["conflicts"].items():
            warnings.warn(f"[AJISAI] label spw {lab} of {caltable} serves observations whose reference "
                          f"frequencies differ ({per}) and could not be separated (no unused spw of theirs, or "
                          f"the fixed schedule's spwmap); the bandwidth-weighted mean of their spws was written")
        for lab, why in out["skipped"].items():
            warnings.warn(f"[AJISAI] reference frequency of label spw {lab} of {caltable} not written: {why}")
        return out

    def _resolve_stages(self, kc: int, constants_decision: str, summary: Dict[str, Any]) -> Dict[str, Any]:
        """After an accepted constants stage, the per-EB constants are
        re-solved against the newest model (each accepted stage re-images it) while G2 accepts the re-solve (> 1
        sigma, not a no-op), at most ``_solint.RESOLVE_MAX`` times; each re-solve is a constants stage of its own
        (stage numbers after ``kc``, ``selection.resolve_iteration`` = 1, 2, ...). Returns the summary record."""
        out: Dict[str, Any] = {"attempted": constants_decision == "apply", "max": _solint.RESOLVE_MAX, "stages": []}
        if constants_decision != "apply":
            out["reason"] = "the constants stage was not applied"
            return out
        k = kc
        out["reason"] = f"the limit of {_solint.RESOLVE_MAX} re-solves was reached"
        for j in range(1, _solint.RESOLVE_MAX + 1):
            k += 1
            decision, reason = self._data_stage(k, constants=True, resolve=j)
            summary["stages"].append({"stage": k, "decision": decision, "reason": reason, "constants": True,
                                      "resolve": j, "spw_mode": self._sc.get("stage_modes", {}).get(k)})
            out["stages"].append({"stage": k, "iteration": j, "decision": decision, "reason": reason})
            if decision != "apply":
                out["reason"] = f"re-solve {j} not accepted: {reason}"
                break
        return out

    def _data_stage(self, k: int, constants: bool = False, resolve: int = 0) -> Tuple[str, str]:
        """One stage of mode="data"; returns (decision, reason) with decision apply|skip|stop.

        With ``constants=True``, re-measure the constants after the short stages,
        using one solution per EB per spw. G2 decides acceptance as for any other stage.

        When gaincal returns nothing that the G1 gate predicted, or no row for an observation with usable data, the
        stage is made once more from a new copy of the data (:meth:`_check_solutions`).
        """
        before = dict(self._sc)
        try:
            return self._data_stage_once(k, constants, resolve, None)
        except _SolveAgain as again:
            attempt = again.attempt
        # everything read from the first copy goes: the model, the state and the evaluation are made again
        self._sc.clear()
        self._sc.update(before)
        record = self.justification.setdefault("selfcal", {}).setdefault("empty_solves", [])
        n = len(record)
        result = self._data_stage_once(k, constants, resolve, attempt)
        if len(record) == n:
            record.append({"stage": k, "outcome": "evaluated_again"})
            differs = attempt["comparison"]["columns"] + attempt["comparison"]["subtables"]
            warnings.warn(f"[AJISAI] stage {k}: gaincal lost solutions that the data predict; the data were copied and "
                          "evaluated again, and the new evaluation ended the stage without a solve. The first copy "
                          + (f"differed from its source in {', '.join(differs)}" if differs
                             else "equalled its source"))
        return result

    def _data_stage_once(self, k: int, constants: bool, resolve: int, lost: Optional[Dict[str, Any]]
                         ) -> Tuple[str, str]:
        """One attempt of :meth:`_data_stage`; ``lost``: the record of a first attempt that lost solutions."""
        cfg = self.cfg
        sc = self._sc
        policy = sc.get("spw_policy", "auto")
        if policy in ("spw", "all"):
            mode_default, alternatives = policy, None
        else:
            mode_default = "spw" if (k == 1 or constants) else "all"
            alternatives = None if (k == 1 or constants) else ("bb", "spw")
        assert self.workdir is not None
        interm = self.workdir / "intermediate"
        caltable = interm / f"sc{k}.pcal"
        out_vis = interm / f"selfcal_{k}.ms"
        tmp_vis = interm / f"selfcal_{k}_applycal.tmp.ms"
        clean_base = interm / f"clean_sc{k}"
        fits_path = interm / f"clean_sc{k}.fits"
        _safe_rmtree_path(caltable)
        _remove_before_write(out_vis)
        _safe_rmtree_path(tmp_vis)
        _safe_rmtree_glob(interm, f"clean_sc{k}.*")

        field_id = self._derived["resolved_field_id"]
        refant = self._derived["refant"]
        self._casa_references = []
        # SFG: the model this stage solves with is not one CLEANed in a growth of the mask that was undone
        self._sfg_remake_after_undo(self._last_applied_stage())
        prev_vis = self._derived["good_vis"]
        prev_base = self._derived["last_image_base"]
        prev_nterms = self._derived["last_nterms"]
        have_model = self._derived.get("good_vis_model_from") == prev_base
        copied = False
        gate_info: Dict[str, Any] = {}
        try:
            if have_model:
                read_vis = prev_vis
                model_info = {"model_image": _model_images(prev_base, prev_nterms),
                              "nterms": prev_nterms,
                              "reffreq_hz": self._derived.get("good_vis_model_reffreq_hz")}
            else:
                self._stage_copy(k, prev_vis, tmp_vis, lost)
                copied = True
                model_info = self._predict_model(tmp_vis, prev_base, prev_nterms)
                read_vis = tmp_vis
            state = self._read_state(read_vis)
            self._record_pending_g3(state)
            names = state.antenna_names
            refant_idx = self._refant_index(state)
            if int(np.unique(state.spw).size) <= 1:
                mode_default, alternatives = "spw", None      # one spectral window: nothing to combine
            # stage 2 and the later short stages with the ML phase tables
            # (evaluated with the ML loss table) and the configured interval rule; stage 1 and the constants stage as before
            later = k >= 2 and not constants
            ml_stage = bool(later and sc.get("ml"))
            if ml_stage and state.y_half is None:
                ml_stage = False
                if not sc.get("ml_unavailable"):
                    sc["ml_unavailable"] = (
                        "the data summary has no band halves: no cross-validated z_cv for the ML gate; this stage "
                        "uses gaincal (phase_solver 'casa')")
                    # recorded in selection.phase_solver.reason and the summary's ml_unavailable; warned once
                    # (the other fallbacks to gaincal warn too)
                    warnings.warn(f"[AJISAI] stage {k}: {sc['ml_unavailable']}")
            h3 = cfg.gaincal.h3_rule if later else "ajisai"
            with _solint.loss_table(_mlphase.ml_loss if ml_stage else None):
                rec = _solint.evaluate_stage(k, state, sc["chain"], sc["geom"],
                                             combine_spw=mode_default, refant=refant_idx,
                                             minblperant=cfg.gaincal.minblperant, spw_modes=alternatives,
                                             only_eb=constants, h3=h3,
                                             spw_fallback=(policy == "auto"))
            selection = _solint.strip_internal(rec)
            selection["casa_references"] = self._casa_references
            selection["phase_solver"] = {
                "solver": "ml" if ml_stage else "casa",
                "loss_table": "ml" if ml_stage else "casa",
                "reason": ("stage 1 and the constants stage are solved by gaincal" if not later else
                           "gaincal.phase_solver='casa'" if cfg.gaincal.phase_solver == "casa" else
                           sc.get("ml_unavailable") if not ml_stage else
                           "AJISAI ML solve, gate G1 and z_cv >= "
                           f"{_mlphase.ZCV_MIN:g}, written into a gaincal table")}
            selection["data_read_from"] = str(read_vis)
            if sc.get("per_polarisation_applied"):
                # the data were brought back to state 0 with one phase per parallel hand, not one per row
                selection["phase_tracking"] = "per_hand"
            if lost is not None:             # replaced after the solve; stays when the new evaluation ends the stage
                selection["empty_solve"] = {"outcome": "evaluated_again", "attempts": [lost]}
            selection["constants_stage"] = bool(constants)
            selection["resolve_iteration"] = int(resolve)    # 0 = not a re-solve
            same_data = cfg.acceptance == "same_data_snr"
            if same_data:
                # evaluation-only: the held-out test is measured and recorded, but the
                # stage is accepted by the same-data image S/N below. With no chosen candidate (G1 failed: nothing
                # can be solved), or one that cannot be scored, the held-out decision stands.
                would = {"decision": rec["decision"], "reason": selection.get("reason"),
                         "improvement_corr": ((rec["_"].get("chosen") or {}).get("g2") or {}).get("improvement_corr"),
                         "sigma": ((rec["_"].get("chosen") or {}).get("g2") or {}).get("sigma"),
                         "threshold": selection.get("threshold")}
                selection["acceptance"] = {
                    "mode": "same_data_snr", "heldout_would_be": would,
                    "note": ("evaluation-only: the stage is accepted when the image S/N on the data the gains were "
                             "solved from rises (auto_selfcal's rule), not by the held-out test; the interval choice "
                             "(G2) and the per-antenna test still use held-out data")}
                chosen = rec["_"].get("chosen")
                if rec["decision"] != "apply" and chosen is not None and "not_scored" not in (chosen.get("g2") or {}):
                    selection["decision"] = rec["decision"] = "apply"
                    selection["reason"] = (f"held-out acceptance off: the held-out test would have said "
                                           f"{would['decision']} ({would['reason']}); the chosen interval is solved "
                                           f"and judged by the image S/N on the same data")
            mode = rec["_"].get("chosen_mode", mode_default)
            sc.setdefault("stage_modes", {})[k] = mode
            if cfg.verbose:
                self._print_selection(selection)
            if rec["decision"] != "apply":
                self._record_unapplied_stage(k, selection)
                return rec["decision"], selection["reason"]

            cand = rec["_"]["chosen"]
            combine = ",".join(x for x in (cand["time_combine"], "spw" if mode in ("all", "bb") else "") if x)
            # stage 1 and the constants stage per polarisation when the per-polarisation SNR passes G1
            gaintype = cfg.gaincal.gaintype
            per_pol = None
            if (k == 1 or constants) and cfg.gaincal.stage1_per_polarisation:
                snr_pol = float(cand["g1"]["snr_median"]) / math.sqrt(2.0)
                per_pol = {"snr_median_per_polarisation": snr_pol, "used": bool(snr_pol >= _solint.G1_SNR_MIN)}
                gaintype = "G" if per_pol["used"] else "T"
            selection["gaintype"] = gaintype
            selection["per_polarisation"] = per_pol
            bb_groups = self._baseband_groups(state) if mode == "bb" else None
            # the stage's time interpolation: the configured (linear) one, or its nearest
            # form when G2 chose a nearest variant
            stage_interp = _solint.applycal_interp_string(cfg.gaincal.applycal_interp,
                                                          cand.get("interp", "linear"))
            label = f"phase_{cand['label']}"
            step = SelfcalStep("p", cand["gaincal_solint"], label=label)
            if not copied:
                self._stage_copy(k, prev_vis, tmp_vis, lost)
                copied = True

            def solve_casa_table(table, c, minsnr=None):
                if bb_groups:
                    n_s, ok_s = 0, False
                    for i, (bb, spws) in enumerate(sorted(bb_groups.items())):
                        n_b, ok_b = self._run_gaincal(
                            input_vis=str(tmp_vis), caltable=str(table), solint=c["gaincal_solint"],
                            step=step, field_id=field_id, refant=refant, combine=combine, gaintype=gaintype,
                            spw=",".join(str(x) for x in spws), append=(i > 0), minsnr=minsnr)
                        n_s = max(n_s, n_b)          # the count is of the whole (appended) table after each call
                        ok_s = ok_s or ok_b          # a baseband without solutions keeps the previous stage's
                    return n_s, ok_s
                c_combine = ",".join(x for x in (c["time_combine"], "spw" if mode in ("all", "bb") else "") if x)
                return self._run_gaincal(
                    input_vis=str(tmp_vis), caltable=str(table), solint=c["gaincal_solint"],
                    step=step, field_id=field_id, refant=refant, combine=c_combine, gaintype=gaintype,
                    minsnr=minsnr)

            # stage 1 with the common phase removed first (stage1_rule "common_first", off by default)
            cf_ctx: Optional[Dict[str, Any]] = None
            if k == 1 and not constants:
                if cfg.gaincal.stage1_rule == "common_first" and not bb_groups:
                    cf_ctx = self._stage1_common_prepare(tmp_vis, state, rec, cand, field_id, refant, refant_idx,
                                                         step, interm)
                    if cf_ctx.get("_tables") is None:
                        selection["stage1_rule"] = {kk: v for kk, v in cf_ctx.items() if not kk.startswith("_")}
                        cf_ctx = None
                else:
                    selection["stage1_rule"] = {"rule": "per_part", "applied": False,
                                                "reason": ("the configured rule" if cfg.gaincal.stage1_rule == "per_part"
                                                           else "a per-baseband solve: the parts are solved on their own")}
            ml_tables: List[Tuple[str, Optional[Dict[str, Any]]]] = []
            histories = {}
            ml_snr_casa = None
            per_antenna_assign = None
            gaincal_ok = False
            if ml_stage:
                ml_res = self._ml_stage(k, caltable, state, rec, cand, mode, refant_idx, solve_casa_table,
                                        selection)
                if ml_res is not None:
                    n_solutions, gaincal_ok = ml_res["n_solutions"], True
                    n_returned = ml_res["gate_info"]["n_rows"]
                    ml_tables = ml_res["tables"]
                    histories = ml_res["histories"]
                    per_antenna_assign = ml_res["per_antenna_assign"]
                    gate_info = ml_res["gate_info"]
                    ml_snr_casa = ml_res.get("snr_casa")
                else:
                    selection["phase_solver"]["solver"] = "casa"
                    selection["phase_solver"]["reason"] = selection["ml_table"].get("fallback_reason")
            if not ml_tables:
                _safe_rmtree_path(caltable)
                if cf_ctx is not None:
                    n_solutions, gaincal_ok = self._stage1_residual_solve(tmp_vis, caltable, combine, field_id, refant,
                                                                          step, gaintype, cf_ctx, cand)
                else:
                    n_solutions, gaincal_ok = solve_casa_table(caltable, cand)
                n_returned = n_solutions if gaincal_ok else 0
                if gaincal_ok:
                    histories[str(caltable)] = FlagHistory()
                    gate_info = self._gate_caltable(str(caltable), state, cand, rec["_"]["s_rows"], mode,
                                                    per_polarisation=(gaintype == "G"),
                                                    history=histories[str(caltable)])
                    gate_info["per_polarisation"] = bool(gaintype == "G")
                    n_solutions -= int(gate_info.get("n_flagged", 0))
                    if k == 1 or constants:
                        # antennas whose stage-1 parts passed only in part
                        try:
                            selection["stage1_partial"] = self._stage1_partial(str(caltable), names)
                        except Exception as e:  # noqa: BLE001 - a record must not stop the stage
                            if is_io_failure(e):
                                raise
                            selection["stage1_partial"] = {"error": f"{type(e).__name__}: {e}"}
                    if cf_ctx is not None:
                        mrec = write_common_first_table(str(caltable), cf_ctx["common"]["table"], str(tmp_vis),
                                                        cf_ctx["common"]["spwmap"])
                        n_solutions = self._caltable_unflagged_rows(str(caltable))
                        selection["stage1_rule"] = dict({kk: v for kk, v in cf_ctx.items() if not kk.startswith("_")},
                                                        applied=True, merge=mrec)
            if later and "per_antenna" not in selection:
                selection["per_antenna"] = {"applicable": False, "accepted": False, "refant_id": refant_idx,
                                            "reason": "per-antenna intervals require ML phase tables"}
            tables = [t for t, _ in ml_tables] or [str(caltable)]
            missing = self._check_solutions(k, selection, cand, gaintype, mode, bb_groups, tables, n_returned,
                                            ml_stage, prev_vis, tmp_vis, not have_model, field_id, lost)
            if ml_stage and not ml_tables and selection["ml_table"].get("skeleton_empty"):
                warnings.warn(f"[AJISAI] stage {k}: {selection['ml_table']['fallback_reason']}")
            empty = (selection.get("empty_solve") or {}).get("outcome") == "rejected"
            if empty or not gaincal_ok or n_solutions <= 0:
                selection["decision"] = "stop"
                selection["reason"] = (
                    f"gaincal returned no solution for {cand['label']} in two solves although the G1 gate predicted "
                    f"a median SNR of {float(cand['g1']['snr_median']):.3g} (minsnr={cfg.gaincal.minsnr:g}); the data "
                    f"it read equal their source"
                    if empty else
                    f"the ML table keeps no solution for {cand['label']} (G1 and z_cv >= {_mlphase.ZCV_MIN:g})"
                    if ml_tables else
                    f"gaincal returned no usable solution for {cand['label']} "
                    f"(minsnr={cfg.gaincal.minsnr:g} and the G1 gate)")
                if empty:
                    warnings.warn(f"[AJISAI] stage {k}: {selection['reason']}. The stage is not applied")
                self._record_unapplied_stage(k, selection)
                return "stop", selection["reason"]
            selection["common_phase"] = remove_common_phase(tables, tmp_vis,
                                                            combined_spw=_solint.spw_mode(mode) == "all")
            self._plot_gain_table(str(caltable), k, step)
            # Build the spwmap from the labels gaincal wrote, per baseband when applicable.
            maps = self._data_spwmap(state, str(caltable), mode, histories.get(str(caltable)))
            # a per-spw table (no spw combined) has one solution per spw: its only map is the identity, so the
            # configured GainCalConfig.spwmap is not applied to it (warned about, recorded), as for a combined table
            spwmap = maps["global"] if maps else []
            if maps is None and cfg.gaincal.spwmap:
                msg = (f"GainCalConfig.spwmap {[int(x) for x in cfg.gaincal.spwmap]} is not applied to the per-spw table "
                       f"{caltable} (one solution per spw, identity map)")
                selection["configured_spwmap_not_applied"] = msg
                warnings.warn(f"[AJISAI] {msg}")
            per_obs = (maps["per_observation"] if maps and maps["global"] is None else None)
            # sc["spwmap"] / sc["spwmap_record"] (the summary's spwmap) are set only when the stage is applied, after
            # the DR veto: a vetoed stage's table must not stand for the run's spwmap
            if maps is not None:
                selection["spwmap"] = maps
            table_maps = None
            expanded: Dict[str, Dict[str, Any]] = {}
            if len(ml_tables) > 1:
                # the per-antenna tables, each with its own spwmap, in one applycal
                tabs = [(str(caltable), maps)]
                for t_extra, _ in ml_tables[1:]:
                    tabs.append((t_extra, self._data_spwmap(state, t_extra, mode, histories.get(t_extra))))
                table_maps = [m for _, m in tabs]
                selection["per_antenna"]["spwmaps"] = table_maps
            else:
                tabs = [(str(caltable), maps)]
            if cfg.gaincal.phase_apply == "expanded" and any(m is not None for _, m in tabs):
                # each combined-spw table expanded to one row per data spw (phase x nu_s / nu_ref) and
                # applied with 'linear' and the identity map, the same on every CASA version
                ex_tabs = []
                expanded_rows = {}
                for t, m in tabs:
                    if m is None:
                        ex_tabs.append((t, None))
                        continue
                    rec_x = expand_combined_phase_table(t, t + ".expanded", str(tmp_vis), m, expanded_rows)
                    expanded[t] = rec_x
                    ex_tabs.append((rec_x["table"], None))
                selection["phase_apply"] = {"mode": "expanded", "interp": strip_pd(stage_interp),
                                            "tables": [dict(v, factors=v["factors"]) for v in expanded.values()]}
                _stage_diagnostics(selection, tmp_vis, field_id, tabs, strip_pd(stage_interp), histories,
                                   expanded_rows, summary=state)
                self._applycal_tables(tmp_vis, ex_tabs, interp=strip_pd(stage_interp), leave=missing)
            else:
                if any(m is not None for _, m in tabs) and not interp_scales_phase(stage_interp):
                    raise RuntimeError(f"[AJISAI] the combined-spw table of stage {k} would be applied with "
                                       f"{stage_interp!r}, which does not scale its phases with frequency; use "
                                       "gaincal.applycal_interp='linearPDperobs'")
                _stage_diagnostics(selection, tmp_vis, field_id, tabs, stage_interp, histories, summary=state)
                if len(tabs) > 1:
                    self._applycal_tables(tmp_vis, tabs, interp=stage_interp, leave=missing)
                else:
                    if cfg.gaincal.phase_apply == "expanded":
                        selection["phase_apply"] = {"mode": "expanded", "applied_as": "per-spw table (nothing to expand)"}
                    self._applycal(tmp_vis, caltable, spwmap=spwmap, interp=stage_interp,
                                   per_observation=per_obs, leave=missing)
            _split_ms(vis=str(tmp_vis), outputvis=str(out_vis), datacolumn="corrected")
        finally:
            if copied:
                _safe_rmtree_path(tmp_vis, "applycal receptacle of the stage, removed after its split")

        solution_stats = self._caltable_solution_stats(str(caltable))
        threshold_jy = self._loop_threshold_jy(self._derived["last_rms"])
        usemask_kwargs = self._build_usemask_kwargs(
            existing_mask=self._derived.get("initial_mask_path"))
        nterms, own_model, stats = self._stage_clean(out_vis, clean_base, fits_path, threshold_jy, usemask_kwargs)
        is_anomaly, anomaly_reason = self._detect_iter_anomaly(stats, n_solutions)

        g = cfg.gaincal
        solve = build_solve_info(
            table=str(caltable), solint=cand["gaincal_solint"],
            solint_s=None if cand["kind"] == "eb" else float(cand["T_s"]),
            combine=self._combine_for_fields(combine), refant=refant, refant_id=refant_idx,
            antenna_names=state.antenna_names,
            field=str(field_id), calmode="p",
            gaintype=gaintype, minsnr=g.minsnr,
            minblperant=g.minblperant, solnorm=False, interp=stage_interp,
            applymode=g.applymode, calwt=g.calwt,
            spwmap=spwmap,
            spwmap_per_observation=maps["per_observation"] if maps is not None else None,
            model_image=model_info["model_image"], model_nterms=model_info["nterms"],
            model_reffreq_hz=model_info.get("reffreq_hz"), solved_on=str(prev_vis),
            stage_ms=str(out_vis), n_solutions=n_solutions,
            flagged_solution_fraction=solution_stats)
        solve["spw_mode"] = mode
        # the reference frequency written into each label spw
        solve["applycal"]["reference_frequency"] = maps.get("reference_frequency") if maps else None
        solve["spw_groups"] = ({str(bb): [int(x) for x in spws] for bb, spws in sorted(bb_groups.items())}
                               if bb_groups else None)
        solve["constants_stage"] = bool(constants)
        # which solver wrote the table(s); per-antenna tables and their antennas
        solve["phase_solver"] = selection["phase_solver"]["solver"]
        if selection["phase_solver"]["solver"] == "ml":
            solve["minsnr"] = 0.0          # the gaincal skeleton's; the ML table's own gate is solve["gate"]
            solve["gate"] = selection["ml_table"]["gate"]
            # gaincal's in-sample SNR of the applied solutions, read from the skeleton(s) before the ML columns were
            # put (the table's SNR column is z_cv): what ASEBI's eps^2 reads
            solve["snr_casa"] = ml_snr_casa
        # every table of the stage with its own applycal arguments (per-antenna tables applied together in one applycal; a caller
        # that repeats the stage's applycal must apply all of them, each with its spwmap)
        if len(ml_tables) > 1 and table_maps is not None:
            solve["tables"] = [dict(info, table=t, applycal=dict(
                solve["applycal"],
                spwmap=([int(x) for x in m["global"]] if m and m["global"] is not None else []),
                spwmap_per_observation=({str(o): [int(x) for x in v] for o, v in m["per_observation"].items()}
                                        if m else None),
                reference_frequency=(m.get("reference_frequency") if m else None)))
                for (t, info), m in zip(ml_tables, table_maps)]
        elif ml_tables:
            solve["tables"] = [dict(ml_tables[0][1] or {}, table=str(caltable), applycal=dict(solve["applycal"]))]
        else:
            solve["tables"] = [{"table": str(caltable), "candidate": cand["label"], "antennas": "all",
                                "solint": cand["gaincal_solint"], "solint_s": solve["solint_s"],
                                "combine": combine, "applycal": dict(solve["applycal"])}]
        # the expanded tables are what was applied; a caller that repeats the stage applies them the same way
        for entry in solve["tables"]:
            x = expanded.get(str(entry["table"]))
            entry["phase_apply"] = "expanded" if x else "linearPD"
            if x:
                entry["expanded_from"] = entry["table"]
                entry["table"] = x["table"]
                entry["applycal"] = dict(entry["applycal"], spwmap=[], spwmap_per_observation=None,
                                         interp=strip_pd(entry["applycal"].get("interp") or stage_interp))
        selection["g1_gate_applied"] = gate_info
        selection["same_data_diagnostics"] = {
            "peak_jy_beam": stats["peak_jy_beam"], "rms_jy_beam": stats["rms_jy_beam"],
            "dynamic_range": stats["dynamic_range"],
            "note": ("measured on the data the gains were solved from: from stage 2 on used only as a veto (a fall of "
                     "the dynamic range rejects the stage), never as evidence for it"),
        }
        # the stage passed the held-out test; from stage 2 on it is applied only
        # when its image's dynamic range is not below the previous applied stage's (the DR veto)
        if same_data:
            veto = _solint.same_data_snr_decision(k, self._derived.get("last_dr"), stats.get("dynamic_range"))
        else:
            g2c = ((rec["_"].get("chosen") or {}).get("g2") or {})
            imp, sg = g2c.get("improvement_corr"), g2c.get("sigma")
            veto = _solint.dr_veto(
                k, self._derived.get("last_dr"), stats.get("dynamic_range"),
                peak_before=self._derived.get("last_peak"), peak_after=stats.get("peak_jy_beam"),
                rms_before=self._derived.get("last_rms"), rms_after=stats.get("rms_jy_beam"),
                heldout_z=(imp / sg if imp is not None and sg and np.isfinite(sg) and sg > 0 else None),
                n_antennas=int(np.unique(np.concatenate([state.a1, state.a2])).size))
        selection["dr_veto"] = veto
        if veto["veto"]:
            held = selection.get("reason", "")
            reason = (f"{held}; but {veto['reason']}: not applied, {'skipped' if same_data and k == 1 else 'stop'} "
                      f"({'same-data acceptance' if same_data else 'DR veto'})")
            selection["decision"] = "skip" if same_data and k == 1 else "stop"
            selection["reason"] = reason
            metric = {
                "iteration": k, "label": label, "calmode": "p", "solint": cand["label"],
                "solint_s": solve["solint_s"], "peak_jy_beam": stats["peak_jy_beam"],
                "rms_jy_beam": stats["rms_jy_beam"], "snr": stats["snr"],
                "dynamic_range": stats["dynamic_range"], "bmaj_arcsec": stats["bmaj_arcsec"],
                "bmin_arcsec": stats["bmin_arcsec"], "threshold_jy": threshold_jy,
                "n_gaincal_solutions": n_solutions, "status": "rejected", "anomaly_reason": reason,
                "image_path": _image_name(clean_base, nterms), "image_base": str(clean_base),
                "fits_path": str(fits_path), "caltable": str(caltable), "selfcal_ms": None,
            }
            # the stage MS is removed below: the solve record must not name it as the stage's data
            solve["stage_ms_removed"] = solve.get("stage_ms")
            solve["stage_ms"] = None
            self.metrics.append(metric)
            self.justification["iterations"].append(metric)
            self._add_stage({
                "stage": k, "label": label, "status": "rejected", "data_ms": None, "stage_ms": None,
                "peak_tracking": stats.get("peak_tracking"),
                "image_base": str(clean_base), "image": _image_name(clean_base, nterms), "nterms": nterms,
                "model_image": None, "threshold_jy": threshold_jy, "solve": solve, "reason": reason,
                "selection": selection,
            })
            _safe_rmtree_path(out_vis, "stage MS of a stage that was not applied")            # the stage's data are not used; its image and table stay to inspect
            if cfg.verbose:
                print(f"[AJISAI]   -> stage {k} not applied: {reason}")
            return selection["decision"], reason
        metric = {
            "iteration": k, "label": label, "calmode": "p", "solint": cand["label"],
            "solint_s": solve["solint_s"], "peak_jy_beam": stats["peak_jy_beam"],
            "rms_jy_beam": stats["rms_jy_beam"], "snr": stats["snr"],
            "dynamic_range": stats["dynamic_range"], "bmaj_arcsec": stats["bmaj_arcsec"],
            "bmin_arcsec": stats["bmin_arcsec"], "threshold_jy": threshold_jy,
            "n_gaincal_solutions": n_solutions,
            "status": "anomaly" if is_anomaly else "ok", "anomaly_reason": anomaly_reason,
            "image_path": _image_name(clean_base, nterms), "image_base": str(clean_base),
            "fits_path": str(fits_path), "caltable": str(caltable), "selfcal_ms": str(out_vis),
        }
        self.metrics.append(metric)
        self.justification["iterations"].append(metric)
        self._add_stage({
            "stage": k, "label": label, "status": metric["status"],
            "peak_tracking": stats.get("peak_tracking"),
            "data_ms": str(out_vis), "stage_ms": str(out_vis),
            "stage_ms_columns": "DATA + MODEL (model of this stage's image)",
            "image_base": str(clean_base), "image": _image_name(clean_base, nterms),
            "nterms": nterms, "model_image": own_model["model_image"],
            "threshold_jy": threshold_jy, "threshold_reason": self._threshold_reason(),
            "solve": solve, "selection": selection,
        })
        if gaintype == "G":
            sc["per_polarisation_applied"] = True
        sc["chain"].append(_solint.StageSolve(k, cand, state, rec["_"]["s_rows"],
                                              float(rec["_"]["chosen_corr"]), combine_spw=mode,
                                              per_antenna=per_antenna_assign, left=tuple(sorted(missing)),
                                              per_polarisation=gaintype == "G"))
        sc["pending_g3"] = {"stage": k,
                            "before": _solint.g3_short_baseline_ratio(state, s_rows=rec["_"]["s_rows"]),
                            "s": {int(w): v for w, v in rec["measured"]["s"].items()},
                            "vis": str(out_vis)}
        sc["best_iteration"] = len(self.metrics) - 1
        sc["spwmap"] = spwmap if spwmap else None      # None: a per-spw table (identity) or one map per observation
        sc["spwmap_record"] = maps
        self._derived["good_vis"] = str(out_vis)
        self._derived["good_vis_model_from"] = str(clean_base)
        self._derived["good_vis_model_reffreq_hz"] = own_model.get("reffreq_hz")
        self._derived["last_image_base"] = str(clean_base)
        self._derived["last_nterms"] = nterms
        self._derived["last_dr"] = stats["dynamic_range"]
        self._derived["last_rms"] = stats["rms_jy_beam"]
        self._derived["last_peak"] = stats["peak_jy_beam"]
        if is_anomaly:
            warnings.warn(f"[AJISAI] stage {k} ({label}) anomaly detected: {anomaly_reason}. "
                          f"Recorded only; see justification.json.")
        if cfg.verbose:
            print(f"[AJISAI]   -> stage {k} applied ({cand['label']}). "
                  f"DR={stats['dynamic_range']:.1f} (diagnostic), "
                  f"RMS={stats['rms_jy_beam'] * 1e6:.2f} uJy/bm")
        return "apply", selection["reason"]

    def _ml_write_table(self, table: str, state, sol: Dict[str, Any], mode,
                        keep: Optional[Sequence[int]] = None, history=None) -> Dict[str, Any]:
        """:func:`write_ml_caltable` with this run's geometry and reference antenna."""
        return write_ml_caltable(table, state, sol, mode, self._sc["geom"].int_time, self._refant_index(state),
                                 keep=keep, history=history, gaps=True)

    def _refant_index(self, state) -> int:
        idx = self._derived.get("refant_id")
        name = self._derived.get("refant")
        if idx is None:
            raise ValueError("missing initial refant_id")
        if not 0 <= idx < len(state.antenna_names) or state.antenna_names[idx] != name:
            raise ValueError("reference antenna row differs from the selected ANTENNA row")
        return idx

    def _check_antenna_rows(self, vis):
        info = getattr(self, "justification", {}).get("derived", {}).get("refant") or {}
        if "antenna_stations" in info:
            expected = np.column_stack([info["antenna_" + axis] for axis in "xyz"])
            _require_antenna_rows((info["antenna_names"], info["antenna_stations"], expected), vis)

    def _ml_stage(self, k: int, caltable, state, rec: Dict[str, Any], cand: Dict[str, Any], mode,
                  refant_idx: Optional[int], solve_casa_table, selection: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """The ML phase table(s) of a later stage.

        Order: the ML solution of the chosen interval with its gate (``mlphase.solve_candidate``); the gaincal
        skeleton (same solint and combine, minsnr 0) and the write with its checks (:meth:`_ml_write_table`); per-antenna intervals
        (``perant.evaluate``: h_fisher_w_5 assignment, held-out test, stage rule) and, when accepted, one ML table
        per further interval, each unflagged only for its antennas, the stage interval's table only for its own.
        Returns None when the ML table cannot be used (the skeleton fails or a check fails): the caller solves
        with gaincal instead, and ``selection["ml_table"]["fallback_reason"]`` says why.
        """
        cfg = self.cfg
        sc = self._sc
        s_rows = rec["_"]["s_rows"]
        mbl = cfg.gaincal.minblperant
        names = state.antenna_names
        sol = _mlphase.solve_candidate(state, sc["geom"], cand, mode, s_rows, refant_idx, mbl)
        mrec = _mlphase.solution_record(sol, names)
        selection["ml_table"] = mrec
        _, ok = solve_casa_table(caltable, cand, minsnr=0.0)
        if not ok:
            mrec["fallback_reason"] = "the gaincal skeleton of the ML table has no row; gaincal is used"
            mrec["skeleton_empty"] = True          # the caller warns, unless the whole stage is made again
            return None
        skeletons = {str(caltable): _read_skeleton_snr(str(caltable))}   # gaincal's SNR before the ML columns
        histories = {str(caltable): FlagHistory()}
        chk = self._ml_write_table(str(caltable), state, sol, mode, history=histories[str(caltable)])
        mrec["write_check"] = chk
        if not chk["pass"]:
            mrec["fallback_reason"] = (f"the written ML table failed its checks ({chk}); gaincal is used "
                                       f"(minsnr and the G1 gate)")
            warnings.warn(f"[AJISAI] stage {k}: the ML table failed its checks; gaincal is used")
            return None
        def entry(c, ids):
            """One table of the stage: its candidate, antennas and the gaincal arguments it was solved with.
            ``ids`` "all" or the ANTENNA row ids; both the names and the ids are recorded, since a concatenated MS
            can hold one name at several rows (an antenna on another pad in another EB): only the ids say which."""
            antennas = ids if ids == "all" else [names[a] for a in ids]
            out = {"candidate": c["label"], "antennas": antennas}
            if ids != "all":
                out["antenna_ids"] = [int(a) for a in ids]
            out.update({"solint": c["gaincal_solint"],
                        "solint_s": None if c.get("kind") == "eb" else float(c["T_s"]),
                        "combine": ",".join(x for x in (c.get("time_combine") or "",
                                                        "spw" if mode in ("all", "bb") else "") if x)})
            return out

        tables: List[Tuple[str, Dict[str, Any]]] = [(str(caltable), entry(cand, "all"))]
        assign_out = None
        # Per-antenna intervals on the combined-spw ML tables
        if cfg.gaincal.per_antenna != "on":
            b6 = {"applicable": False, "accepted": False, "reason": "gaincal.per_antenna='off'"}
        elif _solint.spw_mode(mode) != "all":
            b6 = {"applicable": False, "accepted": False,
                  "reason": f"the stage solves per {'baseband' if mode == 'bb' else 'spw'} (B6 is defined for the "
                            f"combined-spw solve)"}
        else:
            b6 = _perant.evaluate(state, sc["geom"], sc["chain"], rec["_"]["cands"], cand, s_rows, refant_idx,
                                  mbl, rec["measured"]["g2_split"],
                                  band_correction=cfg.gaincal.per_antenna_band_correction)
        if b6.get("accepted"):
            cands_pa = b6["_"]["cands"]
            assign = b6["_"]["assign"]
            groups: Dict[int, List[int]] = {}
            for a, x in enumerate(assign):
                if x is not None:
                    groups.setdefault(int(x), []).append(a)
            extra: List[Tuple[str, Dict[str, Any]]] = []
            checks = []
            failed = None
            for idx in sorted(groups):
                if idx == 0:
                    continue
                c = cands_pa[idx]
                t_i = _b6_table_name(caltable, idx)
                _safe_rmtree_path(t_i)
                _, ok_i = solve_casa_table(t_i, c, minsnr=0.0)
                if not ok_i:
                    failed = f"the gaincal skeleton at {c['label']} has no row"
                    break
                sol_i = _mlphase.solve_candidate(state, sc["geom"], c, "all", s_rows, refant_idx, mbl)
                skeletons[t_i] = _read_skeleton_snr(t_i)
                histories[t_i] = FlagHistory()
                chk_i = self._ml_write_table(t_i, state, sol_i, "all", keep=groups[idx], history=histories[t_i])
                chk_i["gate"] = _mlphase.solution_record(sol_i, names)
                checks.append(chk_i)
                if not chk_i["pass"]:
                    failed = f"the ML table at {c['label']} failed its checks"
                    break
                extra.append((t_i, entry(c, groups[idx])))
            if failed is None:
                keep0 = groups.get(0, [])
                tb = casatools.table()
                tb.open(str(caltable), nomodify=False)
                try:
                    expected = _mlphase.keep_antennas(tb.getcol("FLAG"), tb.getcol("ANTENNA1"), keep0)
                    tb.putcol("FLAG", expected)
                    histories[str(caltable)].snapshot("assignment", expected)
                finally:
                    tb.close()
                tables[0] = (str(caltable), entry(cand, keep0))
                tables.extend(extra)
                assign_out = [None if x is None else cands_pa[int(x)] for x in assign]
                b6["tables"] = [dict(info, table=t) for t, info in tables]
                b6["write_checks"] = checks
            else:
                for t_i, _ in extra:
                    _safe_rmtree_path(t_i)
                b6["accepted"] = False
                b6["reason"] = f"{b6.get('reason', '')}; not applied: {failed} (the uniform table is kept)"
                b6["write_checks"] = checks
                warnings.warn(f"[AJISAI] stage {k}: per-antenna intervals not applied: {failed}")
        b6["refant_id"] = refant_idx
        b6["applied_by_id"] = ([cand["label"]] * len(names) if assign_out is None else
                               [c["label"] if c is not None else None for c in assign_out])
        selection["per_antenna"] = {kk: v for kk, v in b6.items() if kk != "_"}
        # the counts the caller and the record use
        n_solutions = 0
        n_rows = 0
        n_flag = 0
        snr_parts = []
        assigned = set()
        mrec["membership_checks"] = []
        tb = casatools.table()
        for t, info in tables:
            tb.open(t)
            try:
                fl = tb.getcol("FLAG")
                ant = tb.getcol("ANTENNA1")
                if assign_out is not None and t == str(caltable):
                    # The initial write check preceded the restriction of the uniform table.
                    trow, obs, spw = (tb.getcol(key) for key in ("TIME", "OBSERVATION_ID", "SPECTRAL_WINDOW_ID"))
                    cp = tb.getcol("CPARAM")
                    times = sc["geom"].int_time
                    j, ok, _ = _mlphase.match_rows(sol["units"], times, trow, obs, spw, ant, state.n_ant,
                                                   spws_of_unit=_mlphase.unit_spws(state, sol["units"]),
                                                   coverage=_mlphase.unit_coverage(state, sol["units"])[:2])
                    final = _mlphase.write_checks(j, ok, ant, trow, sol["ph"], sol["good"], sol["valid"], cp,
                                                  fl, state, sol["units"], times, refant_idx, expected_flag=expected,
                                                  left=_mlphase.units_of_missing_groups(sol["units"], j, ok))
                    if not final["pass"] or not np.array_equal(fl, expected):
                        raise ValueError(f"restricted interval table failed readback: {final}")
                    mrec["restricted_write_check"] = final
            finally:
                tb.close()
            check = _mlphase.check_membership(ant, fl, info.get("antenna_ids"), state.n_ant, assigned)
            mrec["membership_checks"].append(dict(check, table=t))
            unfl = (~fl).any(axis=(0, 1))
            n_solutions += int(unfl.sum())
            n_rows += int(unfl.size)
            n_flag += int((~unfl).sum())
            # CASA's in-sample SNR of the applied solutions from the skeleton (the ML table's SNR column is z_cv;
            # the flux-ratio noise correction eps^2
            sk = skeletons[str(t)]
            part = (sk["SNR"], sk["FLAG"], fl, sk["OBSERVATION_ID"], sk["ANTENNA1"])
            snr_parts.append(part)
            info["snr_casa"] = _mlphase.casa_snr_summary([part])
        mrec["write_check"]["snr_casa"] = tables[0][1]["snr_casa"]
        for (t, info) in tables[1:]:
            for c_ in b6.get("write_checks") or []:
                if c_.get("table") == str(t):
                    c_["snr_casa"] = info["snr_casa"]
        if selection["per_antenna"].get("tables"):
            selection["per_antenna"]["tables"] = [dict(info, table=t) for t, info in tables]
        snr_casa = _mlphase.casa_snr_summary(snr_parts)
        gate_info = {"table": str(caltable), "n_rows": n_rows, "n_flagged": n_flag,
                     "unmatched": int(chk["unmatched_rows"]),
                     "unmatched_per_observation": {},    # a table with an unmatched row fails its check and is not used
                     "per_antenna": {nm: v for nm, v in mrec["flagged_fraction_per_antenna"].items() if v > 0},
                     "per_antenna_id": [v["flagged_fraction"] for v in mrec["counts_by_id"]],
                     "per_antenna_is": "flagged fraction of the antenna's valid solutions (ML gate)",
                     "per_polarisation": False,
                     "rule": (f"ML table: a solution is kept iff G1 (predicted SNR >= {_solint.G1_SNR_MIN:g}) and "
                              f"z_cv >= {_mlphase.ZCV_MIN:g}; with applymode='{cfg.gaincal.applymode}' the other "
                              f"antennas and solutions keep the previous stage's correction")}
        return {"n_solutions": n_solutions, "tables": tables, "per_antenna_assign": assign_out,
                "gate_info": gate_info, "snr_casa": snr_casa, "histories": histories}

    @staticmethod
    def _stage_copy(k: int, source, copy, lost: Optional[Dict[str, Any]]) -> None:
        """Copy the MS a stage works on. The copy of a second attempt (``lost``) is compared with its source before
        anything reads it: the evaluation of a damaged copy can end the stage without a solve."""
        _copy_ms(source, copy)
        if lost is not None:
            _require_equal_copy(k, source, compare_ms_copy(source, copy))

    def _check_solutions(self, k: int, selection: Dict[str, Any], cand: Dict[str, Any], gaintype: str, mode,
                         bb_groups, tables: Sequence[str], n_returned: int, ml_stage: bool, source, copy,
                         model_in_copy: bool, field_id, lost: Optional[Dict[str, Any]]) -> Dict[Tuple[int, int], bool]:
        """Compare what gaincal returned with what the data can give; returns the pairs (observation, spw) that are to
        keep the previous stage's correction.

        Two losses count: no solution at all although the predicted median SNR reaches ``minsnr``, and no row for an
        observation (or some of its spws) whose usable data have baselines enough. At the first loss the values of the
        copy are compared with those of its source and :class:`_SolveAgain` starts the stage once more from a new copy.
        That second copy was compared when it was made (:meth:`_stage_copy`) and is compared again after its solve, also
        when it gave all solutions; one that differs stops the run (:class:`MSCopyError`). With an equal copy a second loss is gaincal's answer: ``selection["empty_solve"]``
        ("rejected", the caller rejects the stage) or ``selection["missing_observations"]`` (the stage is applied to
        the other data). Rows whose solutions were returned and then flagged by the gates are no loss.
        """
        g = self.cfg.gaincal
        predicted = float(cand["g1"]["snr_median"]) / (math.sqrt(2.0) if gaintype == "G" else 1.0)
        empty = n_returned <= 0 and predicted >= (0.0 if ml_stage else float(g.minsnr))
        missing: Dict[Tuple[int, int], bool] = {}
        if n_returned > 0:
            basebands = {int(w): (bb, spws) for bb, spws in (bb_groups or {}).items() for w in spws}
            if bb_groups:
                def serves(o, w):
                    return basebands.get(w, (None, [w]))[1]
            elif _solint.spw_mode(mode) == "all":
                def serves(o, w):
                    return None
            else:
                def serves(o, w):
                    return [w]

            def group(w):
                return basebands.get(w, (w,))[0] if bb_groups else "all" if _solint.spw_mode(mode) == "all" else w
            missing = _missing_solutions(source, tables, serves, group, field_id, g.minblperant)
        again = empty or any(missing.values())
        if again or lost is not None:
            comparison = compare_ms_copy(source, copy, skip=("MODEL_DATA", "CORRECTED_DATA") if model_in_copy else ())
        if again:
            def values(ms):
                try:
                    return _usable_values(ms, field_id)
                except RuntimeError as e:             # a copy that cannot be read; the comparison names the columns
                    if is_io_failure(e):
                        raise
                    return {"error": f"{type(e).__name__}: {e}"}

            attempt = {"solutions": int(n_returned),
                       "missing": [{"observation": o, "spw": w} for (o, w), x in missing.items() if x],
                       "comparison": comparison,
                       "copy": values(copy), "source": values(source)}
            if lost is None:
                raise _SolveAgain(attempt)
        if lost is not None:
            _require_equal_copy(k, source, comparison)
            outcome = "rejected" if empty else "partial" if again else "solved_again"
            selection["empty_solve"] = {"outcome": outcome, "attempts": [lost] + ([attempt] if again else [])}
            self.justification.setdefault("selfcal", {}).setdefault("empty_solves", []).append(
                {"stage": k, "outcome": outcome})
            if outcome == "solved_again":
                what = ("no solution" if not lost["missing"] else
                        "no row of observation " + ", ".join(str(o) for o in sorted({p["observation"]
                                                                                   for p in lost["missing"]})))
                differs = lost["comparison"]["columns"] + lost["comparison"]["subtables"]
                warnings.warn(f"[AJISAI] stage {k}: gaincal gave {what} although the data predict solutions; the data "
                              f"were copied and solved again, and the new solutions are used. The first copy "
                              + (f"differed from its source in {', '.join(differs)}" if differs
                                 else "equalled its source"))
        if missing:
            selection["missing_observations"] = _missing_record(copy, missing, 2 if again else 1)
            _warn_missing(f"stage {k}", selection["missing_observations"])
        return missing

    def _baseband_groups(self, state) -> Dict[int, List[int]]:
        """baseband -> the spws (of every observation) in it, from the state's spw_baseband."""
        groups: Dict[int, List[int]] = {}
        for sp in sorted(int(x) for x in np.unique(state.spw)):
            bb = (state.spw_baseband or {}).get(sp)
            if bb is None:
                raise RuntimeError("per-baseband solve without a baseband for every spw")
            groups.setdefault(int(bb), []).append(sp)
        return groups

    def _gate_caltable(self, caltable: str, state, cand: Dict[str, Any], s_rows, mode=None,
                       per_polarisation: bool = False, history=None) -> Dict[str, Any]:
        """G1 per antenna and solution: flag table rows whose predicted SNR is below 5.

        The flagged solutions are not applied
        (applymode 'calonly'), so those antennas keep the previous stage's
        correction. A direct edit of the table AJISAI just wrote; recorded.
        ``per_polarisation``: a gaintype 'G' table: each
        solution has the SNR of one polarisation, the prediction / sqrt 2.
        """
        import dataclasses
        mode = self._sc["combine_spw"] if mode is None else mode
        gt = _solint.gate_table(state, self._sc["geom"], cand, s_rows, mode)
        if per_polarisation:
            setup = self.justification["derived"].get("spectral_setup", {})
            if any(sum(c in _solint.PARALLEL_HANDS for c in row) == 1 for row in setup.get("corr_types", [])):
                warnings.warn("[AJISAI] A single parallel hand is present in at least one data description. "
                              "G1 for a G table assumes two equally sensitive hands (SNR divided by sqrt 2) "
                              "and can reject usable solutions.")
            gt = dataclasses.replace(gt, snr=gt.snr / math.sqrt(2.0))
        tb = casatools.table()
        tb.open(caltable, nomodify=False)
        try:
            if tb.nrows() == 0:
                return {"n_rows": 0, "n_flagged": 0}
            flag = tb.getcol("FLAG")
            if history is not None:
                history.snapshot("solve", flag)
            res = _solint.caltable_gate(gt, tb.getcol("TIME"), tb.getcol("OBSERVATION_ID"),
                                        tb.getcol("SPECTRAL_WINDOW_ID"), tb.getcol("ANTENNA1"),
                                        spw_baseband=(state.spw_baseband if _solint.spw_mode(mode) == "bb"
                                                      else None))
            ant = tb.getcol("ANTENNA1")
            already = flag.reshape(-1, flag.shape[-1]).all(axis=0)
            new = res["flag"] & ~already
            ungated = int((~res["matched"] & ~already).sum())
            if new.any():
                flag[:, :, new] = True
                tb.putcol("FLAG", flag)
            if history is not None:
                history.snapshot("g1", flag)
        finally:
            tb.close()
        if res["unmatched"]:
            where = ", ".join(f"observation {o}: {n}" for o, n in res["unmatched_per_observation"].items())
            warnings.warn(f"[AJISAI] {res['unmatched']} of {res['n_rows']} rows of the gain table {caltable} match no "
                          f"solution interval of the data ({where}). Their predicted SNR is unknown and G1 was not "
                          f"applied to them: {ungated} hold an unflagged solution, which is kept.")
        names = state.antenna_names
        per_ant: Dict[str, int] = {}
        for a in ant[new]:
            nm = names[int(a)] if 0 <= int(a) < len(names) else str(int(a))
            per_ant[nm] = per_ant.get(nm, 0) + 1
        return {
            "table": caltable, "n_rows": res["n_rows"], "n_flagged": int(new.sum()),
            "unmatched": res["unmatched"], "unmatched_per_observation": res["unmatched_per_observation"],
            "per_antenna": per_ant,
            "per_antenna_id": np.bincount(ant[new], minlength=len(names)).tolist(),
            "rule": (f"solutions with a predicted SNR below {_solint.G1_SNR_MIN:g} are flagged; "
                     f"with applymode='{self.cfg.gaincal.applymode}' those antennas keep the "
                     f"previous stage's correction"),
        }

    @staticmethod
    def _caltable_unflagged_rows(caltable: str) -> int:
        tb = casatools.table()
        tb.open(caltable)
        try:
            fl = tb.getcol("FLAG") if tb.nrows() else np.zeros((1, 1, 0), bool)
        finally:
            tb.close()
        return int((~fl).any(axis=(0, 1)).sum())

    def _stage1_common_prepare(self, tmp_vis, state, rec: Dict[str, Any], cand: Dict[str, Any], field_id, refant,
                               refant_idx, step: "SelfcalStep", interm) -> Dict[str, Any]:
        """stage1_rule "common_first": the common EB
        solution (spws and polarisations combined, gaintype 'T', G1 on the combined prediction) and, when G2 on the
        pre-stage data chooses a combined interval shorter than the EB (T_pre, whether or not the stage would be
        accepted), a solution at T_pre. Returns the record and, under ``_tables``, the tables to pre-apply to the
        parts' solve (None: no common solution, the parts are solved on their own)."""
        cfg = self.cfg
        sc = self._sc
        s_rows = rec["_"]["s_rows"]
        out: Dict[str, Any] = {"rule": "common_first", "common": None, "prefix": None, "_tables": None}
        common = Path(interm) / "sc1_common.pcal"
        _safe_rmtree_path(common)
        comb = ",".join(x for x in (cand["time_combine"], "spw") if x)
        n_c, ok_c = self._run_gaincal(input_vis=str(tmp_vis), caltable=str(common), solint=cand["gaincal_solint"],
                                      step=step, field_id=field_id, refant=refant, combine=comb, gaintype="T")
        if not ok_c:
            out.update(applied=False, reason="the common EB solve kept no solution: the parts are solved on their own")
            return out
        g_c = self._gate_caltable(str(common), state, cand, s_rows, "all")
        # pre-applied in the solve of the parts, so before it
        g_c["common_phase"] = remove_common_phase([common], tmp_vis)
        m_c = self._data_spwmap(state, str(common), "all")
        out["common"] = {"table": str(common), "solint": cand["gaincal_solint"], "combine": comb,
                         "n_solutions": int(n_c - g_c.get("n_flagged", 0)), "spwmap": m_c,
                         "common_phase": g_c["common_phase"]}
        tables: List[Tuple[str, Optional[Dict[str, Any]]]] = [(str(common), m_c)]
        c2 = None
        try:
            h3 = cfg.gaincal.h3_rule if cfg.gaincal.h3_rule in _solint.H3_RULES else "ajisai"
            rec2 = _solint.evaluate_stage(2, state, [], sc["geom"], combine_spw="all", refant=refant_idx,
                                          minblperant=cfg.gaincal.minblperant, h3=h3)
            out["refant_id"] = refant_idx
            out["refant_fallbacks"] = rec2.get("refant_fallbacks", [])
            c2 = (rec2.get("_") or {}).get("chosen")
            why = rec2.get("chosen_reason") or rec2.get("reason")
        except Exception as e:  # noqa: BLE001 - without T_pre the common EB solution is the only prefix
            if is_io_failure(e):
                raise
            why = f"G2 on the pre-stage data failed ({type(e).__name__}: {e})"
        if c2 is not None and c2.get("kind") != "eb":
            pre = Path(interm) / "sc1_prefix.pcal"
            _safe_rmtree_path(pre)
            comb2 = ",".join(x for x in (c2["time_combine"], "spw") if x)
            n_p, ok_p = self._run_gaincal(input_vis=str(tmp_vis), caltable=str(pre), solint=c2["gaincal_solint"],
                                          step=step, field_id=field_id, refant=refant, combine=comb2, gaintype="T")
            if ok_p:
                g_p = self._gate_caltable(str(pre), state, c2, s_rows, "all")
                g_p["common_phase"] = remove_common_phase([pre], tmp_vis)
                m_p = self._data_spwmap(state, str(pre), "all")
                tables.append((str(pre), m_p))
                out["prefix"] = {"table": str(pre), "candidate": c2["label"], "solint": c2["gaincal_solint"],
                                 "combine": comb2, "n_solutions": int(n_p - g_p.get("n_flagged", 0)), "spwmap": m_p,
                                 "common_phase": g_p["common_phase"],
                                 "reason": why}
            else:
                out["prefix"] = {"candidate": c2["label"], "table": None, "reason": "the T_pre solve kept no solution"}
        else:
            out["prefix"] = {"candidate": None, "table": None,
                             "reason": f"no combined interval shorter than the EB passes G1 on the pre-stage data ({why})"}
        out["_tables"] = tables
        return out

    def _stage1_residual_solve(self, tmp_vis, caltable, combine: str, field_id, refant, step: "SelfcalStep",
                               gaintype: str, cf_ctx: Dict[str, Any], cand: Dict[str, Any]) -> Tuple[int, bool]:
        """The parts of stage 1 solved on top of the common (and T_pre) solutions, pre-applied in gaincal with their
        label spwmaps and 'linearPD'; one gaincal per observation when a table needs a map per observation."""
        tables = cf_ctx["_tables"]
        it = self.cfg.gaincal.applycal_interp
        if all(m is None or m.get("global") is not None for _, m in tables):
            pre = {"gaintable": [t for t, _ in tables], "interp": [it] * len(tables),
                   "spwmap": [[int(x) for x in (m["global"] if m else [])] for _, m in tables]}
            return self._run_gaincal(input_vis=str(tmp_vis), caltable=str(caltable), solint=cand["gaincal_solint"],
                                     step=step, field_id=field_id, refant=refant, combine=combine, gaintype=gaintype,
                                     pre_apply=pre)
        obs = sorted({int(o) for _, m in tables if m is not None for o in (m.get("per_observation") or {})})
        n, ok = 0, False
        for i, o in enumerate(obs):
            maps = []
            for _, m in tables:
                po = {int(kk): v for kk, v in ((m or {}).get("per_observation") or {}).items()}
                maps.append([int(x) for x in (po.get(o) or (m or {}).get("global") or [])])
            pre = {"gaintable": [t for t, _ in tables], "interp": [it] * len(tables), "spwmap": maps,
                   "observation": str(o)}
            n_o, ok_o = self._run_gaincal(input_vis=str(tmp_vis), caltable=str(caltable),
                                          solint=cand["gaincal_solint"], step=step, field_id=field_id, refant=refant,
                                          combine=combine, gaintype=gaintype, append=(i > 0), pre_apply=pre)
            n, ok = max(n, n_o), ok or ok_o          # the count is of the whole (appended) table
        return n, ok

    @staticmethod
    def _stage1_partial(caltable: str, names: Sequence[str]) -> Dict[str, Any]:
        """:func:`stage1_partial_record` of a gated stage-1 (or constants-stage) table."""
        tb = casatools.table()
        tb.open(caltable)
        try:
            if tb.nrows() == 0:
                return {"n_antenna_observations": 0, "n_partial": 0, "n_b8_type": 0, "antennas": []}
            cols = {c: tb.getcol(c) for c in ("FLAG", "ANTENNA1", "OBSERVATION_ID", "SPECTRAL_WINDOW_ID")}
            snr = tb.getcol("SNR") if "SNR" in tb.colnames() else None
            cpar = tb.getcol("CPARAM") if "CPARAM" in tb.colnames() else None
        finally:
            tb.close()
        return stage1_partial_record(cols["FLAG"], cols["ANTENNA1"], cols["OBSERVATION_ID"],
                                     cols["SPECTRAL_WINDOW_ID"], snr, cpar, names)

    def _record_unapplied_stage(self, k: int, selection: Dict[str, Any]) -> None:
        """A stage that was evaluated but not applied (G1, G2 or no solution)."""
        chosen = selection.get("chosen")
        label = f"phase_{chosen}" if chosen else "phase"
        reason = selection.get("reason", "")
        status = "rejected"
        rec = {
            "iteration": k, "label": label, "calmode": "p", "solint": chosen or "-",
            "solint_s": None, "peak_jy_beam": None, "rms_jy_beam": None, "snr": None,
            "dynamic_range": None, "bmaj_arcsec": None, "bmin_arcsec": None,
            "threshold_jy": None, "n_gaincal_solutions": None, "status": status,
            "anomaly_reason": reason, "image_path": None, "image_base": None,
            "fits_path": None, "caltable": None, "selfcal_ms": None,
        }
        self.metrics.append(rec)
        self.justification["iterations"].append(rec)
        self._add_stage({
            "stage": k, "label": label, "status": status, "data_ms": None, "stage_ms": None,
            "image_base": None, "image": None, "model_image": None, "solve": None,
            "reason": reason, "selection": selection,
        })
        if self.cfg.verbose:
            print(f"[AJISAI]   -> stage {k} not applied: {reason}")

    def _record_pending_g3(self, state) -> None:
        """G3 of the last accepted stage: short-baseline data/model ratio before vs after."""
        pend = self._sc.get("pending_g3")
        if not pend:
            return
        after = _solint.g3_short_baseline_ratio(state, s_rows=_solint._s_rows(state, pend["s"]))
        cmp = _solint.g3_compare(pend["before"], after)
        st = self._stage(pend["stage"])
        if st is not None and st.get("selection") is not None:
            st["selection"]["g3"] = {
                "per_observation": {str(o): v for o, v in cmp.items()},
                "rule": ("data/model flux ratio of the shortest 20% baselines before and after "
                         "the stage; > max(3 sigma, 1%) would reject an amplitude stage and is "
                         "recorded only for phase stages"),
            }
        self._sc["pending_g3"] = None

    def _finish_g3(self) -> None:
        """Read the last accepted stage MS once more for its G3 record, if still pending."""
        pend = self._sc.get("pending_g3")
        if not pend:
            return
        try:
            state = self._read_state(pend["vis"])
        except Exception as e:  # the record is informational; never fail the run on it
            warnings.warn(f"[AJISAI] G3 record of stage {pend['stage']} skipped: {e}")
            self._sc["pending_g3"] = None
            return
        self._record_pending_g3(state)

    def _print_selection(self, sel: Dict[str, Any]) -> None:
        meas = sel.get("measured", {})
        r = meas.get("r", {})
        fit = meas.get("D_fit", {})
        print(f"[AJISAI] --- stage {sel['stage']} (mode='data') ---")
        print(f"[AJISAI]   r median {r.get('median', float('nan')):.3g} s^-1/2 "
              f"(p10 {r.get('p10', float('nan')):.3g}); D_eff fit: "
              + (f"tau0={fit['tau0_s']:.3g} s, beta={fit['beta']:.2f}" if fit.get("significant")
                 else "no significant structure")
              + f"; G2 split: {meas.get('g2_split')}")
        for c in sel.get("candidates", []):
            g2 = c.get("g2") or {}
            line = (f"[AJISAI]   {c['label']:>8s}: G1 {'pass' if c['g1']['pass'] else 'fail'} "
                    f"(SNR {c['g1']['snr_median']:.1f})")
            if "V_pred" in c:
                line += f", V_pred {c['V_pred']:.4f}"
            if g2:
                line += (f", dV_held {g2['dV_raw']:+.4f} +- {g2['sigma']:.4f}, "
                         f"corrected improvement {g2['improvement_corr']:+.4f}")
            print(line)
        ip = sel.get("interpolation") or {}
        if ip.get("computed"):
            print(f"[AJISAI]   adjacent solutions at {ip['candidate']}: 2 D_eff = "
                  f"{ip['two_D_eff']:.3f} rad^2 (raw {ip['two_D_eff_raw']:.3f}) -> "
                  + ("nearest variants evaluated" if ip.get("trigger") else "linear only"))
        print(f"[AJISAI]   rule A {sel.get('rule_A')}, rule B {sel.get('rule_B')} -> "
              f"{sel.get('chosen')}: {sel.get('decision')} ({sel.get('reason')})")

    def selfcal_summary(self) -> Dict[str, Any]:
        """Compact record of the self-calibration (for a calling pipeline, or after :meth:`run`).

        Returns
        -------
        dict
            ``mode`` (the schedule mode), ``best_stage`` (stage number of the
            selected image, or None), ``best_image``, ``best_model`` (model
            image of that stage), ``final_ms``, ``final_image``, ``selfcal``
            (the ``mode="data"`` summary of ``justification.json``, or None)
            and ``stages``: per stage ``stage``, ``label``, ``status``,
            ``stage_ms``, ``image``, ``model_image``, ``solve`` (gain table and
            how it was applied), ``selection`` (decision record), ``reason``
            and, when present, ``peak_tracking``.
        """
        best = self.justification.get("best") or {}
        stages = []
        for st in self.stages:
            stages.append({k: st.get(k) for k in ("stage", "label", "status", "stage_ms", "image",
                                                   "model_image", "solve", "selection", "reason")})
            if st.get("peak_tracking") is not None:
                stages[-1]["peak_tracking"] = st["peak_tracking"]
        best_stage = None
        if best.get("iteration") is not None and 0 <= int(best["iteration"]) < len(self.metrics):
            best_stage = int(self.metrics[int(best["iteration"])]["iteration"])
        st = self._stage(best_stage) if best_stage is not None else None
        return {
            "mode": self.cfg.schedule.mode,
            "best_stage": best_stage,
            "best_image": self.best_image,
            "best_model": (st or {}).get("model_image"),
            "final_ms": self.final_ms,
            "final_image": self.final_image,
            "selfcal": self.justification.get("selfcal"),
            "stages": stages,
        }

    # ----------------------------------------------------------------------
    # Helper methods for iteration
    # ----------------------------------------------------------------------
    def _add_stage(self, stage: Dict[str, Any]) -> None:
        """Append a per-stage record (also to justification.json) and report it as a progress event. With
        ``ImagingConfig.mask_growth="sfg"`` the stage first goes to the SFG grower (the mask copy grows after an
        accepted stage, or an earlier growth is undone); its record is the stage's ``mask_growth`` and, in compact
        form, the event's."""
        if stage.get("stage", 0) and stage.get("solve") is None and "selection" in stage:
            stage["selection"].update(flag_reasons=[], correction_reach=None)
        self.stages.append(stage)
        self.justification["stages"].append(stage)
        event = self._stage_progress(stage)
        if self._mask_growth_on():
            event["mask_growth"] = self._sfg_on_stage(stage, event)
        self._progress("stage", **event)

    # ----------------------------------------------------------------------
    # SFG: stage-wise floor-gated growth of the user mask (ImagingConfig.mask_growth="sfg")
    # ----------------------------------------------------------------------
    def _mask_growth_on(self) -> bool:
        """True when the run grows its user CRTF with SFG (``mask_growth="sfg"``, ``mask_mode="user"``)."""
        img = self.cfg.imaging
        return img.mask_growth == "sfg" and img.mask_mode == "user"

    def _sfg_grower(self):
        """The SFG grower; made at the first call: the user's CRTF is copied to ``intermediate/SFG_MASK_NAME``
        (the copy every tclean of the run reads), replacing a copy and versions of an earlier run."""
        if self._sfg is None:
            from .stage_growth import StageMaskGrower
            assert self.workdir is not None
            self._sfg = StageMaskGrower.from_user_crtf(
                str(self.cfg.imaging.user_mask), str(self.workdir / "intermediate" / SFG_MASK_NAME),
                log=_SfgLog(self.cfg.verbose), candidates=self.cfg.imaging.mask_growth_candidates or None,
                search_factors=tuple(self.cfg.imaging.mask_growth_search or ()),
                reference_dir=str(self.workdir / "intermediate"),
                search_detached_at_level=bool(getattr(self.cfg.imaging, "mask_growth_search_detached_at_level", False)),
                halves=self._halves)
            self.justification["mask_growth"] = self._sfg_summary()
        return self._sfg

    def _sfg_summary(self) -> Dict[str, Any]:
        """``justification["mask_growth"]``: the rule (version and numbers), the user's CRTF and the grower's
        account (the copy, its versions, per stage a compact row, what was undone and why the growth stopped)."""
        from .stage_growth import rule_record
        return dict(mode="sfg", rule=rule_record(), user_mask=str(self.cfg.imaging.user_mask),
                    user_candidates=self.cfg.imaging.mask_growth_candidates or None, **self._sfg.summary())

    def _sfg_on_stage(self, stage: Dict[str, Any], event: Dict[str, Any]) -> Dict[str, Any]:
        """Give one stage record to the SFG grower; the full record goes to ``stage["mask_growth"]``, the compact
        one is returned (for the progress event)."""
        g = self._sfg_grower()
        base = stage.get("image_base")
        nterms = int(stage.get("nterms") or 1)
        ev = {"event": "stage", "stage": stage.get("stage"), "label": stage.get("label"),
              "status": stage.get("status"), "anomaly_reason": event.get("anomaly_reason"),
              "peak_jy_beam": event.get("peak_jy_beam"),
              "image": _image_name(base, nterms, "image") if base else None,
              "residual": _image_name(base, nterms, "residual") if base else None}
        rec = g(ev)
        stage["mask_growth"] = rec
        self.justification["mask_growth"] = self._sfg_summary()
        return g.row(rec)

    def _stage_image_stats(self, base, nterms, fits_path):
        """Give the existing FITS statistics pass the preceding imaged stage, also for a remake."""
        previous = {}
        for st in self.stages:
            if st.get("image_base") == str(base):
                break
            if st.get("image"):
                previous = st
        self._peak_context = {"previous_stage": previous.get("stage"), "previous": previous.get("peak_tracking")}
        try:
            return self._export_and_stats(base, nterms, fits_path)
        finally:
            self._peak_context = None

    def _stage_clean(self, out_vis, clean_base, fits_path, threshold_jy: float,
                     mask_kwargs: Optional[Dict[str, Any]]) -> Tuple[int, Any, Dict[str, Any]]:
        """The CLEAN of a self-cal stage (the watched tclean), its predicted model, its statistics and the runaway
        test of its image; returns (nterms, model, stats). With ``mask_growth="sfg"``, a CLEAN that stops (the
        watch's or the runaway test's RuntimeError "CLEAN of ... stopped") while a growth is in the mask (pending,
        or confirmed and not undone: the newest) is redone once in the mask before that growth: the grower writes
        the previous CRTF back and stops growing, the stopped CLEAN's products are removed, and the record says so.
        Only the CLEAN is made again: the stage's gains were solved before it and are not solved again, also when
        they were solved with the model of the undone growth (the grower marks them on an anomaly stage; on an
        accepted stage they stay as gains accepted by the stage's acceptance: the held-out test, or with the
        evaluation-only ``acceptance="same_data_snr"`` the rise of the image S/N on the same data, which uses no
        held-out data). Any other error, or a second stop, ends the run as before."""
        cfg = self.cfg

        def once():
            n = self._tclean(out_vis, clean_base, niter=cfg.imaging.niter, threshold_jy=threshold_jy,
                             mask_kwargs=mask_kwargs)
            model = self._predict_model(out_vis, clean_base, n)
            st = self._stage_image_stats(clean_base, n, fits_path)
            self._refuse_runaway_image(clean_base, st)
            return n, model, st

        try:
            out = once()
        except RuntimeError as ex:
            if not self._sfg_undo_for_redo(clean_base, ex):
                raise
            out = once()
        if self._sfg is not None and self._mask_growth_on():
            with open(self._sfg.crtf_path) as f:
                self._sfg_mask_of[str(clean_base)] = f.read()
        return out

    def _sfg_undo_for_redo(self, clean_base, ex: BaseException) -> bool:
        """True when SFG undid a pending growth for a redo of the stopped CLEAN of ``clean_base`` (see
        ``_stage_clean``); its products are removed and the stop's checks are marked as redone."""
        if self._sfg is None or not self._mask_growth_on():
            return False
        text = str(ex)
        if "CLEAN of" not in text or "stopped" not in text:
            return False
        rec = self._sfg.undo_for_redo(f"the CLEAN of {clean_base} stopped ({text[:200]})")
        if not rec:
            return False
        base = str(clean_base)
        self._remove_clean_products(base, "SFG: products of a CLEAN that stopped in a grown mask, redone in the mask "
                                          "before")
        for c in self.justification.get("checks", []):
            if c.get("kind") == "clean_stall" and str(c.get("image_base", "")).startswith(base):
                c["redone_without_growth"] = True
        self.justification.setdefault("checks", []).append(
            {"kind": "sfg_redo", "image_base": base, "ok": True, "problems": [text[:300]],
             "reason": rec.get("reason")})
        self.justification["mask_growth"] = self._sfg_summary()
        return True

    @staticmethod
    def _remove_clean_products(base: str, why: str) -> None:
        """Remove every product ``<base>.*`` of one CLEAN (its images and its FITS file)."""
        folder = os.path.dirname(base) or "."
        stem = os.path.basename(base)
        for name in sorted(os.listdir(folder)):
            if name.startswith(stem + "."):
                _remove_before_write(os.path.join(folder, name), why)

    def _sfg_remake_after_undo(self, stage: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """SFG: ``stage`` is the applied stage whose image is read next (its model for
        the next stage's gains; the selected stage for the final MS and the final image). When that image was CLEANed
        in a growth of the mask that has since been undone, its CLEAN is made again once in the mask written back:
        the first products are removed, the stage MS gets the new model, and the stage record, its metrics and (for
        the last applied stage) the values the next stage compares with are those of the new image. The stage's gains
        and its acceptance stay as they are. Returns the grower's record, or None when nothing was remade. A CLEAN
        that stops here is handled as any stage CLEAN (``_stage_clean``)."""
        if stage is None or self._sfg is None or not self._mask_growth_on():
            return None
        base = stage.get("image_base")
        vis = stage.get("data_ms")
        if not base or not vis or not self._sfg.undone(self._sfg_mask_of.get(str(base))):
            return None
        metric = next((m for m in self.metrics if m.get("image_base") == str(base)), None)
        if metric is None:
            return None
        keys = ("peak_jy_beam", "rms_jy_beam", "snr", "dynamic_range", "bmaj_arcsec", "bmin_arcsec")
        before = {k: metric.get(k) for k in keys}
        threshold_jy = float(stage.get("threshold_jy") or metric.get("threshold_jy"))
        self._remove_clean_products(str(base), "SFG: products of a stage CLEAN made in a growth of the mask that was "
                                               "undone, made again in the mask written back")
        mask_kwargs = self._build_usemask_kwargs(existing_mask=self._derived.get("initial_mask_path"))
        nterms, own_model, stats = self._stage_clean(vis, Path(str(base)), Path(str(metric["fits_path"])),
                                                     threshold_jy, mask_kwargs)
        metric.update({k: stats[k] for k in keys}, image_path=_image_name(base, nterms))
        stage.update(nterms=nterms, image=_image_name(base, nterms), model_image=own_model["model_image"])
        stage["peak_tracking"] = stats.get("peak_tracking")
        for later in self.stages:
            tracking = later.get("peak_tracking")
            if tracking and tracking.get("previous_stage") == stage["stage"]:
                tracking.update(previous_xy_pix=None, at_previous_jy_beam=None,
                                change="undetermined", reason="previous image remade")
        if self._derived.get("last_image_base") == str(base):
            self._derived["good_vis_model_reffreq_hz"] = own_model.get("reffreq_hz")
            self._derived["last_nterms"] = nterms
            self._derived["last_dr"] = stats["dynamic_range"]
            self._derived["last_rms"] = stats["rms_jy_beam"]
            self._derived["last_peak"] = stats["peak_jy_beam"]
        best = self.justification.get("best")
        if best and self.metrics[int(best["iteration"])] is metric:
            self.best_image = metric.get("image_path")
            self.best_metric_value = metric.get(best["metric_key"])
            best.update(value=self.best_metric_value, image=self.best_image)
        rec = self._sfg.remade(stage.get("stage"), before, {k: stats[k] for k in keys})
        stage["mask_growth_remade"] = rec
        self.justification["mask_growth"] = self._sfg_summary()
        return rec

    def _stage(self, index: int) -> Optional[Dict[str, Any]]:
        for st in self.stages:
            if st["stage"] == index:
                return st
        return None

    def _last_applied_stage(self) -> Optional[Dict[str, Any]]:
        """The stage record whose image is ``_derived["last_image_base"]``: the model the next stage solves with."""
        base = self._derived.get("last_image_base")
        return next((st for st in self.stages if st.get("image_base") == base), None) if base else None

    def _applycal(self, vis, caltable, spwmap=None, interp: Optional[str] = None,
                  per_observation: Optional[Dict[int, List[int]]] = None, leave=()) -> None:
        """applycal of one self-cal table on an AJISAI-owned temporary MS.

        ``spwmap`` overrides ``GainCalConfig.spwmap`` (mode="data" derives it
        from the table's spw labels when spws are combined); ``interp``
        overrides ``GainCalConfig.applycal_interp`` (mode="data": the stage's
        own interpolation, nearest when G2 chose it). ``per_observation`` (observation -> spwmap): one applycal per
        observation, selected with ``observation=``, when no single spwmap
        serves every observation. Flagged solutions leave the data uncorrected (calonly), but data
        without any row in the table would get the solutions of another observation with the same spw
        number and antennas: ``leave`` names those pairs (observation, spw), and they are not selected.
        """
        g = self.cfg.gaincal
        kw = dict(vis=str(vis), gaintable=[str(caltable)], calwt=g.calwt,
                  interp=g.applycal_interp if interp is None else interp, applymode=g.applymode)
        kw["field"] = self._derived.get("resolved_field_id", "")
        _prepare_corrected(vis, kw["field"], leave)
        maps = {int(o): [int(x) for x in m] for o, m in (per_observation or {}).items()}
        spwmap = [int(x) for x in (g.spwmap if spwmap is None else spwmap)]
        for chosen, o in _applycal_selections(vis, maps or None, leave, kw["field"]):
            m = maps[o] if maps else spwmap
            casatasks.applycal(spwmap=[m] if m or maps else [], **chosen, **kw)

    def _applycal_tables(self, vis, tables: List[Tuple[str, Optional[Dict[str, Any]]]],
                         interp: Optional[str] = None, leave=()) -> None:
        """One applycal of several self-cal tables of one stage with per-antenna intervals. Each antenna is unflagged in exactly one table, so 'calonly' applies that table's
        solution to it. ``tables``: (table, its spwmap record from :meth:`_data_spwmap` or None); when some table
        needs a map per observation, one applycal per observation with each table's map of that observation.
        ``leave``: as in :meth:`_applycal`."""
        g = self.cfg.gaincal
        it = g.applycal_interp if interp is None else interp
        kw = dict(vis=str(vis), gaintable=[str(t) for t, _ in tables], calwt=[g.calwt] * len(tables),
                  interp=[it] * len(tables), applymode=g.applymode)
        kw["field"] = self._derived.get("resolved_field_id", "")
        _prepare_corrected(vis, kw["field"], leave)
        single = all(m is None or m.get("global") is not None for _, m in tables)
        obs = None if single else {int(o) for _, m in tables if m is not None for o in m["per_observation"]}
        for chosen, o in _applycal_selections(vis, obs, leave, kw["field"]):
            maps = []
            for _, m in tables:
                own = None if m is None or single else {int(k): v for k, v in m["per_observation"].items()}.get(o)
                maps.append([int(x) for x in (own or (m or {}).get("global") or [])])      # []: a per-spw table
            casatasks.applycal(spwmap=maps, **chosen, **kw)

    @staticmethod
    def _caltable_solution_stats(caltable: str) -> List[Dict[str, Any]]:
        """Flagged-solution fraction per observation and spw of a gain table."""
        tb = casatools.table()
        tb.open(caltable)
        try:
            if tb.nrows() == 0:
                return []
            obs = tb.getcol("OBSERVATION_ID")
            spw = tb.getcol("SPECTRAL_WINDOW_ID")
            flag = tb.getcol("FLAG")
            snr = tb.getcol("SNR") if "SNR" in tb.colnames() else None
            cpar = tb.getcol("CPARAM") if "CPARAM" in tb.colnames() else None
        finally:
            tb.close()
        return flagged_solution_fractions(obs, spw, flag, snr, cpar)

    def _resolve_solint(self, solint: str) -> str:
        """Resolve solint expressions: '6*IT' → '36.300s' (6 * avg integration time)."""
        m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*\*\s*IT\s*$", solint)
        if m:
            mult = float(m.group(1))
            it = self._derived.get("avg_int_time_sec")
            if it is None:
                raise RuntimeError("solint uses 'IT' but avg_int_time_sec not computed yet")
            return f"{mult * it:.3f}s"
        return solint  # pass-through (e.g., "inf", "60s")

    def _run_gaincal(
        self,
        input_vis: str,
        caltable: str,
        solint: str,
        step: SelfcalStep,
        field_id: str,
        refant: str,
        combine: Optional[str] = None,
        gaintype: Optional[str] = None,
        spw: str = "*",
        append: bool = False,
        minsnr: Optional[float] = None,
        pre_apply: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, bool]:
        """Run gaincal and return (n_solutions, success).

        ``pre_apply`` (stage1_rule "common_first"): tables applied on the fly before solving, a dict of
        ``gaintable``, ``spwmap`` and ``interp`` lists and an ``observation`` selection.

        ``combine`` overrides ``GainCalConfig.combine`` (mode="data" chooses
        the time combination per stage); ``gaintype`` overrides the configured
        one (stage 1 per polarisation); ``spw`` and ``append``
        solve one baseband's spws into a table that holds the other basebands (a new table when none of
        them has solutions yet: gaincal cannot append to a table that does not exist).
        ``minsnr`` overrides the configured one (0: the skeleton of an ML phase
        table, every solution kept).
        """
        cfg = self.cfg
        self._check_antenna_rows(input_vis)
        held = os.path.exists(caltable)
        if held and not append:                 # the callers remove it; its solutions must not be taken for new ones
            raise StorageError(errno.EIO, f"[AJISAI] the gain table of an earlier solve could not be removed: {caltable}")
        append = held                           # an earlier part without solutions wrote no table
        names = self._derived["antenna_names"]
        requested = self._derived["refant_id"]
        selector = _solint.gaincal_refant(refant, requested, names)
        try:
            solve = gaincal_every_observation(
                vis=input_vis,
                caltable=caltable,
                spw=spw,
                field=field_id,
                selectdata=True,
                combine=self._combine_for_fields(cfg.gaincal.combine if combine is None else combine),
                timerange="",
                observation=str((pre_apply or {}).get("observation", "")),
                spwmap=[list(m) for m in (pre_apply or {}).get("spwmap", [])],
                solint=solint,
                refant=selector,
                minblperant=cfg.gaincal.minblperant,
                minsnr=cfg.gaincal.minsnr if minsnr is None else float(minsnr),
                gaintype=cfg.gaincal.gaintype if gaintype is None else gaintype,
                calmode=step.calmode,
                interp=(list(pre_apply["interp"]) if pre_apply else cfg.gaincal.gaincal_interp),
                append=append,
                solnorm=step.solnorm,
                **({"gaintable": [str(t) for t in pre_apply["gaintable"]]} if pre_apply else {}),
            )
        except Exception as e:
            if is_io_failure(e):   # a full or read-only disk is not the data's answer
                raise
            warnings.warn(f"gaincal raised: {e}")
            return 0, False

        # Count the number of solutions in the resulting caltable
        if not os.path.exists(caltable):
            return 0, False
        self._check_antenna_rows(caltable)
        tb = casatools.table()
        tb.open(caltable)
        try:
            n_rows = tb.nrows()
            flags = tb.getcol("FLAG") if n_rows else None
            audit = _solint.casa_references(tb, names, requested, flags, calmode=step.calmode)
            if append and self._casa_references and self._casa_references[-1]["table"] == str(caltable):
                # Replace only the preceding part of this solve, keeping earlier skeletons.
                solves = self._casa_references.pop()["solves"] + [solve]
            else:
                solves = [solve]
            self._casa_references.append(dict(audit, table=str(caltable), gaincal_refant=selector, solves=solves))
            if n_rows > 0:
                # Some rows may be all-flagged; count un-flagged solutions
                n_unflagged = int((~flags).any(axis=(0, 1)).sum()) if flags.size > 0 else n_rows
            else:
                n_unflagged = 0
        finally:
            tb.close()
        return n_unflagged, n_unflagged > 0

    def _plot_gain_table(self, caltable: str, idx: int, step: SelfcalStep) -> None:
        """Save a per-iteration gain plot for the justification log."""
        assert self.workdir is not None
        if casaplotms is None:
            if not self._derived.get("warned_no_casaplotms"):
                warnings.warn("[AJISAI] casaplotms is not importable; gain-table plots "
                              "are skipped")
                self._derived["warned_no_casaplotms"] = True
            return
        if not _display_available():
            # plotms needs an X display: without one it does not fail, it waits for ever.
            # Skip before calling it.
            if not self._derived.get("warned_no_display"):
                warnings.warn("[AJISAI] gain-table plots are skipped: no X display (plotms would hang)")
                self._derived["warned_no_display"] = True
            return
        diag_dir = self.workdir / "diagnostics"
        diag_dir.mkdir(exist_ok=True)
        try:
            self._plotms_gain_table(caltable, idx, step, diag_dir)
        except Exception as e:  # a diagnostic plot must not fail the run (e.g. no DISPLAY)
            if not self._derived.get("warned_plotms_failed"):
                warnings.warn(f"[AJISAI] gain-table plots are skipped: plotms failed ({e})")
                self._derived["warned_plotms_failed"] = True

    def _plotms_gain_table(self, caltable: str, idx: int, step: SelfcalStep, diag_dir) -> None:
        phase_png = diag_dir / f"iter{idx}_{step.label}_phasegain.png"
        casaplotms.plotms(
            vis=caltable,
            xaxis="time",
            yaxis="phase",
            iteraxis="antenna",
            gridrows=9, gridcols=9,
            coloraxis="scan",
            plotrange=[0, 0, -180, 180],
            showgui=False,
            overwrite=True,
            height=2500, width=3000,
            plotfile=str(phase_png),
        )
        if step.calmode == "a":
            amp_png = diag_dir / f"iter{idx}_{step.label}_ampgain.png"
            casaplotms.plotms(
                vis=caltable,
                xaxis="time",
                yaxis="amp",
                iteraxis="antenna",
                gridrows=9, gridcols=9,
                coloraxis="scan",
                plotrange=[0, 0, 0.5, 1.5],
                showgui=False,
                overwrite=True,
                height=2500, width=3000,
                plotfile=str(amp_png),
            )

    # ----------------------------------------------------------------------
    # tclean, model prediction and their consistency checks
    # ----------------------------------------------------------------------
    def _tclean(
        self,
        vis,
        imagename,
        *,
        niter: int,
        threshold_jy: float,
        mask_kwargs: Optional[Dict[str, Any]] = None,
        savemodel: str = "none",
        dirty: bool = False,
        check: bool = True,
        on_stall: str = "raise",
        **extra,
    ) -> int:
        """Every tclean of a run goes through here.

        With ``ImagingConfig.stall_check`` the CLEAN runs in chunks of ``stall_chunk_niter`` iterations
        (:meth:`_tclean_watched`) and the limit cycle of :mod:`ajisai.convergence` stops it: ``on_stall='raise'``
        raises RuntimeError (an image that feeds self-calibration), ``'stop'`` returns with the diagnosis in
        ``self._last_stall`` (the final image records it).

        Uses the run's cell, imsize, weighting, gridder and the
        deconvolver/nterms/scales of ``ImagingConfig`` (``mtmfs`` when
        ``nterms > 1``), and ``reffreq`` for ``mtmfs`` only; ``dirty=True`` makes a ``hogbom`` niter=0 image.
        ``savemodel`` defaults to ``'none'``: tclean never writes to the MS
        (models are predicted explicitly by :meth:`_predict_model`). After
        the call the image is checked (:meth:`_check_imaging_consistency`).
        Returns the number of Taylor terms of the products (1 or nterms).
        """
        cfg = self.cfg
        img = cfg.imaging
        kw: Dict[str, Any] = dict(
            vis=str(vis),
            imagename=str(imagename),
            datacolumn="data",
            specmode="mfs",
            niter=int(niter),
            gain=img.gain,
            threshold=f"{threshold_jy}Jy",
            gridder=img.gridder,
            cyclefactor=img.cyclefactor,
            imsize=list(self._derived["imsize"]),
            cell=self._derived["cell"],
            weighting=img.weighting,
            robust=img.robust,
            uvtaper=list(img.uvtaper),
            pbcor=img.pbcor,
            savemodel=savemodel,
            parallel=img.parallel,
            field=self._derived["resolved_field_id"],
            interactive=False,
        )
        if img.phasecenter:                  # the image centre the caller gives (a mosaic)
            kw["phasecenter"] = str(img.phasecenter)
        if dirty:
            kw["deconvolver"] = "hogbom"
        else:
            kw.update(_deconvolver_kwargs(img.deconvolver, img.nterms,
                                          self._derived.get("scales")))
        # reffreq only where it means something: the Taylor expansion of mtmfs. tclean centres the
        # image's frequency axis on it, so with an off-centre reffreq the range check of an image
        # sees only the far edge; nterms = 1 images and the dirty image
        # keep the axis on the data's band.
        if img.reffreq and kw.get("deconvolver") == "mtmfs":
            kw["reffreq"] = img.reffreq
        kw.update(mask_kwargs or {})
        kw.update(extra)
        if kw.get("interactive") and cfg.caller == "asebi":
            raise ValueError("tclean(interactive=True) is refused when caller='asebi' "
                             "(viewer-free operation)")
        self._last_stall = None
        if int(kw.get("niter") or 0) > 0:
            self._count_clean(kw)
        if dirty or int(niter) <= 0 or not img.stall_check:
            casatasks.tclean(**kw)
        else:
            self._tclean_watched(kw, on_stall=on_stall)
        nterms = int(kw.get("nterms", 1)) if kw.get("deconvolver") == "mtmfs" else 1
        if check:
            weighting = str(kw.get("weighting") or "natural")
            if any(str(t) for t in (kw.get("uvtaper") or [])):
                weighting += "+uvtaper"        # a taper scales the weights: no sumwt relation
            self._check_imaging_consistency(
                imagename, nterms, vis=str(vis), reffreq_hz=_freq_quantity_hz(kw.get("reffreq")),
                weighting=weighting, stokes=str(kw.get("stokes") or "I"))
        return nterms

    def _count_clean(self, kw: Dict[str, Any]) -> None:
        """Number the CLEANs of an image name, from 1: one count per CLEAN, not per tclean call.

        A tclean call that iterates and computes the residual anew starts a CLEAN; one with ``calcres=False``
        continues the CLEAN before it under that name (the watch's later chunks never come here; a deeper step of
        the final image does) and is counted only when the name has no CLEAN yet. A stage CLEAN made again under
        its name (a stopped CLEAN redone, an image made again after an undone growth) is therefore the next
        number. Every ``clean_stall`` record has the number as ``attempt`` (:meth:`_clean_attempt`), so that a
        caller that watches the same tclean calls can tell which CLEAN of a name was stopped."""
        counts = self.__dict__.setdefault("_clean_attempts", {})
        name = str(kw["imagename"])
        if name not in counts or kw.get("calcres", True) is not False:
            counts[name] = counts.get(name, 0) + 1

    def _clean_attempt(self, imagebase) -> Optional[int]:
        """The number of the newest CLEAN of this image name (:meth:`_count_clean`); None when it had none."""
        return self.__dict__.get("_clean_attempts", {}).get(str(imagebase))

    def _tclean_watched(self, kw: Dict[str, Any], on_stall: str = "raise") -> None:
        """tclean in chunks, the log of each chunk checked for a limit cycle (ajisai.convergence).

        Every chunk is one tclean call that continues the same images (``calcpsf=False, calcres=False``; a mask
        given by name is dropped once the run's .mask image exists, as tclean refuses it on a restart). A chunk
        ends with a major cycle, so the residual it leaves is the true one and the next chunk's minor cycle
        starts from it: nothing is computed twice. The watch costs one restore per chunk.

        The residual the last call left (tclean's log line after its last major cycle) is judged by the runaway
        test; when the log does not give it, it is read from the .residual image inside the .mask at the end of
        the CLEAN (:meth:`_residual_peak_in_mask`). The ``clean_watch`` record holds it with its source, the stop
        code of the last call and the reference peaks of the runaway test.
        """
        from . import convergence as _conv
        img = self.cfg.imaging
        total = int(kw["niter"])
        chunk = max(int(img.stall_chunk_niter), 1)
        logpath = _casa_log_path()
        history: List[Dict[str, Any]] = []
        done = 0
        first = True
        calls = 0
        unread: List[str] = []                # why the minor cycles of a call could not be read (one per call)
        imagename = str(kw["imagename"])
        nterms = int(kw.get("nterms", 1)) if kw.get("deconvolver") == "mtmfs" else 1
        # the CLEAN's first start peak is a reference of the runaway test only when its first minor cycle starts
        # from the dirty image of the data: not when it continues another CLEAN's images (calcres=False; the final
        # image) or starts from a model (startmodel)
        from_data = kw.get("calcres", True) is not False and not kw.get("startmodel")
        dirty_peak = self._derived.get("dirty_peak")
        stopcode: Optional[int] = None
        last_peak: Optional[float] = None               # the residual the last call left, from the log
        while done < total:
            k = dict(kw, niter=min(chunk, total - done))
            if not first:
                k.update(calcpsf=False, calcres=False)
                k.pop("startmodel", None)
                if k.get("mask") and os.path.isdir(imagename + ".mask"):
                    k["mask"] = ""
            offset = os.path.getsize(logpath) if logpath and os.path.exists(logpath) else 0
            ret = casatasks.tclean(**k)
            first = False
            calls += 1
            cycles: List[Dict[str, Any]] = []
            lines: Optional[List[str]] = None           # None: the log of this call could not be read
            if logpath and os.path.exists(logpath):
                try:
                    with open(logpath, errors="replace") as fh:
                        fh.seek(offset)
                        lines = fh.read().splitlines()
                except OSError:
                    lines = None
            if lines is not None:
                cycles = _conv.minor_cycles(lines, imagename)
            history.extend(cycles)
            chunk_done = int(sum(int(c.get("iters_done", 0)) for c in cycles))
            if isinstance(ret, dict) and ret.get("iterdone") is not None:
                chunk_done = int(ret["iterdone"])
            done += chunk_done
            if not cycles:
                # no minor cycle was read. That is as it should be when tclean did no iteration and the log was
                # read; otherwise the watch has nothing to judge this call by, and the record must say so
                if lines is None:
                    if not (isinstance(ret, dict) and ret.get("iterdone") is not None and chunk_done == 0):
                        unread.append("the CASA log could not be read" if logpath else "there is no CASA log file")
                elif chunk_done > 0:
                    unread.append(f"tclean did {chunk_done} iterations and the CASA log has no minor-cycle "
                                  "summary of this image")
            code = ret.get("stopcode") if isinstance(ret, dict) else None
            stopcode = None if code is None else int(code)
            last_peak = _conv.final_peak(lines, imagename) if (cycles and lines is not None) else None
            floor = self._stall_floor_jy(k)
            diag = _conv.limit_cycle(history, window=int(img.stall_window), floor_jy=floor)
            if diag is None:
                diag = _conv.casa_stop_pathology(stopcode, history, floor_jy=floor)
            if diag is None:
                # a call that used all its iterations returns stopcode 1 and tclean starts its own divergence
                # tests anew in every call: the residual is compared with the reference peak here
                # (with the residual the call's last major cycle left: after the last call nothing else reads it)
                diag = _conv.residual_runaway(history, dirty_peak, stopcode=stopcode, final_peak_jy=last_peak,
                                              first_start_peak_jy=self._first_start_peak(history, from_data))
            if diag is None and (chunk_done < k["niter"] or (stopcode is not None and int(stopcode) != 1)):
                break                                   # threshold reached (or nothing left to clean)
            if diag:
                self._stop_watched_clean(diag, imagename, nterms, done, chunk, on_stall)
                break
        peak_source = "log" if last_peak is not None else None
        if last_peak is None:
            # the log did not give the residual the CLEAN left (no log, no line after the last summary, a call that
            # did no iteration): read it from the residual image inside the mask
            last_peak = self._residual_peak_in_mask(imagename, nterms)
            if last_peak is not None:
                peak_source = "residual_image"
                if self._last_stall is None:
                    diag = _conv.residual_runaway(history, dirty_peak, stopcode=stopcode, final_peak_jy=last_peak,
                                                  first_start_peak_jy=self._first_start_peak(history, from_data))
                    if diag:
                        self._stop_watched_clean(dict(diag, final_peak_source="residual_image"), imagename, nterms,
                                                 done, chunk, on_stall)
        start_peak = float(history[0]["peak_before"]) if history else None
        dirty = _conv.runaway_reference(dirty_peak, None)["ref_peak_jy"]

        def ratio(a: Optional[float], b: Optional[float]) -> Optional[float]:
            if a is None or b is None or not (math.isfinite(b) and b > 0):
                return None
            return abs(float(a)) / b
        record: Dict[str, Any] = {
            "kind": "clean_watch", "image_base": imagename, "ok": self._last_stall is None,
            "major_cycles": len(history), "iterations": done,
            "problems": [] if self._last_stall is None else [self._last_stall["reason"]],
            "tclean_calls": calls, "stopcode": stopcode,
            "final_peak_jy": last_peak, "final_peak_read": last_peak is not None, "final_peak_source": peak_source,
            "dirty_peak_jy": dirty, "first_start_peak_jy": start_peak, "first_start_from_data": bool(from_data),
            "final_peak_over_dirty_peak": ratio(last_peak, dirty),
            "final_peak_over_first_start_peak": ratio(last_peak, abs(start_peak) if start_peak is not None else None)}
        taylor = history[-1].get("taylor_flux_jy") if history else None
        if taylor is not None:
            record["taylor_flux_jy"] = list(taylor)
        if unread:
            # the CLEAN (or a part of it) was not judged: "ok" must not say that it passed
            reason = (f"the convergence watch could not read the minor cycles of {len(unread)} of the {calls} tclean "
                      f"call(s) of this CLEAN ({unread[0]}): the CLEAN was not judged for a limit cycle or a "
                      "runaway" + ("" if len(unread) == calls else " in those calls"))
            if not history and last_peak is not None:
                reason += (" (only the residual it left, read from the residual image, was compared with "
                           f"{_conv.IMAGE_RUNAWAY_FACTOR:g}x the dirty image's peak)")
            record.update(judged=False, not_judged_reason=reason, tclean_calls=calls, calls_not_read=len(unread))
            if self._last_stall is None:
                record["ok"] = None
            if not getattr(self, "_watch_not_judged_warned", False):
                self._watch_not_judged_warned = True
                warnings.warn(f"[AJISAI] CLEAN of {imagename}: {reason}. The run goes on (the images of the "
                              "self-cal loop and the final image are still judged by their peak and rms). This "
                              "warning is given once per run; every such CLEAN is recorded as clean_watch with "
                              "judged = false")
        self.justification.setdefault("checks", []).append(record)

    @staticmethod
    def _first_start_peak(history: Sequence[Dict[str, Any]], from_data: bool) -> Optional[float]:
        """The CLEAN's first start peak as a reference of the runaway test: only when it starts from the data."""
        if not (from_data and history):
            return None
        return float(history[0]["peak_before"])

    def _stop_watched_clean(self, diag: Dict[str, Any], imagename: str, nterms: int, done: int, chunk: int,
                            on_stall: str) -> None:
        """Stop a watched CLEAN on a diagnosis: record it (``clean_stall``, ``self._last_stall``) and raise the
        RuntimeError of a stopped CLEAN (``on_stall='raise'``) or warn (``'stop'``).

        For a runaway the model images are read (``model_flux_on_disk_jy``, one sum per Taylor term; None when they
        cannot be read): the model flux of the minor-cycle summary is the minor cycle's own figure, which in mtmfs
        is not the model tclean wrote to disk."""
        diag = dict(diag, imagename=imagename, iterations=done,
                    chunk_niter=chunk, rule=("tclean in chunks of stall_chunk_niter iterations; the "
                                             "per-minor-cycle log checked for a limit cycle after each "
                                             "(ajisai.convergence)"))
        if diag.get("kind") == "residual_runaway":
            try:
                on_disk: Optional[List[float]] = [float(np.nansum(_read_image_plane(p)))
                                                  for p in _model_images(imagename, nterms)]
            except Exception:  # noqa: BLE001 - a model that cannot be read is recorded as not read
                on_disk = None
            diag["model_flux_on_disk_jy"] = on_disk
            if on_disk:
                diag["reason"] = (f"{diag['reason']}; the model images on disk sum to {on_disk[0]:.3g} Jy"
                                  + (" (Taylor term 0)" if len(on_disk) > 1 else ""))
        self._last_stall = diag
        self.justification.setdefault("checks", []).append(
            {"kind": "clean_stall", "attempt": self._clean_attempt(imagename), "image_base": imagename, "ok": False,
             "problems": [diag["reason"]], "stall": diag})
        msg = (f"[AJISAI] CLEAN of {imagename} stopped after {diag['cycles']} major cycles "
               f"({done} iterations): {diag['kind']}: {diag['reason']}")
        if on_stall == "raise":
            raise RuntimeError(msg)
        warnings.warn(msg)

    def _residual_peak_in_mask(self, imagebase, nterms: int) -> Optional[float]:
        """The peak |residual| (Taylor term 0) inside the CLEAN mask, read from the images at the end of a CLEAN.

        The fallback of the watch when the CASA log does not give the residual after the last major cycle. The
        pixels with mask > 0.5 of ``<base>.mask`` are taken (the whole image when there is no mask image of the same
        shape); an infinite pixel makes the peak infinite, NaN pixels are left out. None when the images cannot be
        read (no CASA, no residual image) or hold no finite or infinite value.
        """
        try:
            res = _read_image_plane(_image_name(imagebase, nterms, "residual"))
        except Exception:  # noqa: BLE001 - not readable: the peak is not read
            return None
        sel = np.ones(res.shape, dtype=bool)
        mask_path = _image_name(imagebase, nterms, "mask")
        if os.path.isdir(mask_path):
            try:
                m = _read_image_plane(mask_path) > 0.5
                if m.shape == res.shape and m.any():
                    sel = m
            except Exception:  # noqa: BLE001 - no readable mask: the whole image
                pass
        vals = np.abs(np.asarray(res, dtype=float)[sel])
        vals = vals[~np.isnan(vals)]
        if vals.size == 0:
            return None
        return float(vals.max())

    def _stall_floor_jy(self, kw: Dict[str, Any]) -> float:
        """The watch's noise floor (ajisai.convergence.noise_floor): sigma_th and the number
        N of independent beams in the CLEAN mask, N = the mask's pixels (the .mask image of this CLEAN) / the beam
        volume in pixels (:meth:`_stall_beam_pix`). N = 1 when there is no mask image yet; 0 when sigma_th is
        unknown (the watch then judges every cycle)."""
        from . import convergence as _conv
        try:
            sig = float(self._derived.get("sigma_th") or 0.0)       # a float in Jy/beam (set by the noise step)
        except (TypeError, ValueError):
            sig = 0.0
        if sig <= 0:
            return 0.0
        mask_img = str(kw["imagename"]) + ".mask"
        n_beams = 1.0
        try:
            m = _read_image_plane(mask_img)
            n_beams = float((m > 0.5).sum()) / self._stall_beam_pix()
        except Exception:  # noqa: BLE001 - no mask image yet: a single beam
            n_beams = 1.0
        return _conv.noise_floor(sig, n_beams, self.cfg.imaging.stall_false_rate)

    def _stall_beam_pix(self) -> float:
        """Volume of one independent beam in pixels for the watch's noise floor.

        :func:`beam_area_pix` of the beam fitted to the dirty image's PSF
        (``derived.dirty_image``: the run's weighting and taper) on the run's
        cell. Only when that beam is unknown, ``1.1331 x 5^2`` (5 pixels per
        FWHM; the default cell 1/(5 u_max) puts 5 pixels across lambda/B_max,
        which the synthesized beam exceeds: 10-15 pixels at robust 0.5 on
        an observed data set, so this fallback overestimates N).
        """
        dirty = self.justification.get("derived", {}).get("dirty_image") or {}
        try:
            bmaj = float(dirty.get("bmaj_arcsec") or 0.0)
            bmin = float(dirty.get("bmin_arcsec") or 0.0)
            cell = float(self._derived.get("cell_arcsec") or 0.0)
        except (TypeError, ValueError):
            bmaj = bmin = cell = 0.0
        if bmaj > 0 and bmin > 0 and cell > 0:
            return beam_area_pix(bmaj, bmin, cell)
        return 1.1331 * 5.0 ** 2

    def _image_runaway(self, imagebase, stats: Dict[str, Any],
                       flux: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """The image test of a CLEAN that ran away: the diagnosis ``image_runaway``, or None.

        An image ran away when its peak or rms is infinite, its peak exceeds
        ``ajisai.convergence.IMAGE_RUNAWAY_FACTOR`` (1000) times the dirty image's peak, or its rms exceeds
        ``IMAGE_RUNAWAY_RMS_FACTOR`` (1e6) times the dirty image's rms (the reasons at the constants); a peak or rms
        that is NaN or None was not measured and is left alone. ``flux`` (the last depth step of the final image)
        adds its aperture flux: ``f_model_jy`` or ``f_corr_jy`` not finite, or above the step's ``f_max_jy``
        (:func:`final_depth_decision`). Nothing is recorded or raised here.
        """
        from . import convergence as _conv

        def _num(v) -> float:
            try:
                return float(v)
            except (TypeError, ValueError):
                return float("nan")                     # not measured: not judged
        peak, rms = _num(stats.get("peak_jy_beam")), _num(stats.get("rms_jy_beam"))
        ref = abs(_num(self._derived.get("dirty_peak")))
        ref_rms = abs(_num(self._derived.get("dirty_rms")))
        has_ref = math.isfinite(ref) and ref > 0
        has_ref_rms = math.isfinite(ref_rms) and ref_rms > 0
        found: List[str] = []
        if math.isinf(peak):
            found.append(f"its peak is {peak:.3g} Jy/beam")
        elif has_ref and abs(peak) > _conv.IMAGE_RUNAWAY_FACTOR * ref:
            found.append(f"its peak {peak:.3g} Jy/beam is more than {_conv.IMAGE_RUNAWAY_FACTOR:g}x the dirty "
                         f"image's ({ref:.3g} Jy/beam)")
        if math.isinf(rms):
            found.append(f"its rms is {rms:.3g} Jy/beam")
        elif has_ref_rms and abs(rms) > _conv.IMAGE_RUNAWAY_RMS_FACTOR * ref_rms:
            found.append(f"its rms {rms:.3g} Jy/beam is more than {_conv.IMAGE_RUNAWAY_RMS_FACTOR:g}x the dirty "
                         f"image's ({ref_rms:.3g} Jy/beam)")
        if flux:
            f_max = flux.get("f_max_jy")
            for key, name in (("f_model_jy", "F_model"), ("f_corr_jy", "F_corr")):
                v = flux.get(key)
                if v is None:
                    continue
                v = _num(v)
                if not math.isfinite(v):
                    found.append(f"its aperture flux {name} is {v}")
                elif f_max is not None and abs(v) > float(f_max):
                    found.append(f"its aperture flux {name} = {v:.3g} Jy is more than the bound {float(f_max):.3g} "
                                 "Jy")
        if not found:
            return None
        base = str(imagebase)
        watch = next((c for c in reversed(self.justification.get("checks") or [])
                      if c.get("kind") == "clean_watch" and c.get("image_base") == base), None)
        if watch is None:
            cleaned = ("the CLEAN was not watched (ImagingConfig.stall_check is False, or niter was 0): its major "
                       "cycles were not counted")
        elif watch.get("judged") is False:
            cleaned = (f"the watch could not read the minor cycles of {watch.get('calls_not_read')} of its "
                       f"{watch.get('tclean_calls')} tclean call(s) ({watch.get('major_cycles')} major cycles read, "
                       f"{watch.get('iterations')} iterations)")
        else:
            cleaned = f"{watch.get('major_cycles')} major cycles, {watch.get('iterations')} iterations"
        return {"kind": "image_runaway", "cycles": None if watch is None else int(watch.get("major_cycles") or 0),
                "iterations": None if watch is None else int(watch.get("iterations") or 0),
                "watched": watch is not None, "judged": None if watch is None else watch.get("judged", True),
                "imagename": base, "peak_jy_beam": peak, "rms_jy_beam": rms,
                "dirty_peak_jy": ref if has_ref else None, "dirty_rms_jy": ref_rms if has_ref_rms else None,
                "factor": _conv.IMAGE_RUNAWAY_FACTOR, "rms_factor": _conv.IMAGE_RUNAWAY_RMS_FACTOR,
                "flux": ({k: flux.get(k) for k in ("f_model_jy", "f_corr_jy", "f_max_jy")} if flux else None),
                "cleaned": cleaned,
                "reason": (f"the image ran away from the data: {'; '.join(found)} (peak {peak:.3g} Jy/beam, rms "
                           f"{rms:.3g} Jy/beam; {cleaned})")}

    def _refuse_runaway_image(self, imagebase, stats: Dict[str, Any]) -> None:
        """An image of the self-cal loop whose statistics show a CLEAN that ran away is not used.

        The second line behind the watch (:meth:`_tclean_watched`), for a CLEAN the watch could not judge
        (``stall_check=False``, no readable CASA log): :meth:`_image_runaway` and, when it finds the image ran away,
        the record ``clean_stall`` and the RuntimeError of a stopped CLEAN (its text keeps "CLEAN of <image> stopped
        after ... major cycles", which ASEBI reads as CleanStalled; a CLEAN that was not watched says so instead of
        a count). The final image uses the same test in :meth:`_make_final_image` and records the result without raising.
        """
        diag = self._image_runaway(imagebase, stats)
        if diag is None:
            return
        base = str(imagebase)
        self.justification.setdefault("checks", []).append(
            {"kind": "clean_stall", "attempt": self._clean_attempt(base), "image_base": base, "ok": False,
             "problems": [diag["reason"]], "stall": diag})
        if diag["watched"]:
            done = f"{diag['cycles']} major cycles ({diag['iterations']} iterations)"
        else:
            done = "an unknown number of major cycles (the CLEAN was not watched)"
        raise RuntimeError(f"[AJISAI] CLEAN of {base} stopped after {done}: {diag['kind']}: {diag['reason']}")

    def _check_clean_model(self, imagebase, nterms: int, threshold_jy: float, label: str) -> None:
        """A CLEAN whose model feeds self-calibration must not leave an empty model.

        Run right after the tclean, before anything uses the model; raises
        RuntimeError with the reason (:func:`empty_model_problem`) and records
        the check.
        """
        models = [_read_image_plane(p) for p in _model_images(imagebase, nterms)]
        n_model = int(sum(np.count_nonzero(np.isfinite(m) & (m != 0.0)) for m in models))
        problem = None
        if n_model == 0:
            mask_path = _image_name(imagebase, nterms, "mask")
            problem = empty_model_problem(
                models, _read_image_plane(_image_name(imagebase, nterms, "residual")),
                _read_image_plane(mask_path) if os.path.isdir(mask_path) else None,
                threshold_jy, self._derived.get("scales"), _casa_log_path())
        self.justification["checks"].append({
            "kind": "clean_model",
            "label": label,
            "image_base": str(imagebase),
            "n_model_pixels": n_model,
            "threshold_jy": float(threshold_jy),
            "ok": problem is None,
            "problems": [problem] if problem else [],
        })
        if problem:
            raise RuntimeError(f"[AJISAI] {label} of {imagebase}: {problem}")

    def _check_imaging_consistency(self, imagebase, nterms: int, vis: Optional[str] = None,
                                   reffreq_hz: Optional[float] = None,
                                   weighting: Optional[str] = None, stokes: str = "I") -> None:
        """Post-tclean check (ASEBI's ``check_imaging`` rule).

        The frequency axis is finite and is exactly what tclean writes for the
        data (:func:`axis_problems`: the data's range without reffreq, which
        sees a drop at either edge; ``reffreq +- max|edge - reffreq|`` with
        it, which sees only the far edge); sumwt > 0 and, for a natural-weighted
        Stokes I image of ``vis``, equal to the data's Stokes I weight sum
        (:func:`sumwt_problems`). Raises RuntimeError on failure (an image made
        from a subset of the channels, or from no data, must never feed a
        self-cal solve).
        """
        image = _image_name(imagebase, nterms, "image")
        sumwt_image = _image_name(imagebase, nterms, "sumwt")
        ref_hz, width_hz = _image_spectral_axis(image)
        sumwt = float(np.nansum(_read_image_plane(sumwt_image)))
        expected = None
        if vis is not None and str(stokes).upper() == "I" and str(weighting).lower() == "natural":
            expected = self._expected_sumwt(vis)
        problems = imaging_consistency_problems(
            ref_hz, width_hz, sumwt,
            self._derived.get("data_fmin_hz"), self._derived.get("data_fmax_hz"),
            reffreq_hz=reffreq_hz, exact_axis=True, expected_sumwt=expected,
        )
        rec = {
            "kind": "tclean",
            "image": image,
            "vis": vis,
            "ref_freq_hz": ref_hz,
            "width_hz": width_hz,
            "reffreq_hz": reffreq_hz,
            "axis_check": ("exact about reffreq (sees the far edge only)" if reffreq_hz else
                           "exact: the data's range (no reffreq)"),
            "data_fmin_hz": self._derived.get("data_fmin_hz"),
            "data_fmax_hz": self._derived.get("data_fmax_hz"),
            "stokes": stokes,
            "weighting": weighting,
            "sumwt": sumwt,
            "expected_sumwt": expected,
            "sumwt_ratio": sumwt / expected if expected else None,
            "ok": not problems,
            "problems": problems,
        }
        self.justification["checks"].append(rec)
        if problems:
            raise RuntimeError(f"[AJISAI] imaging consistency check failed for {image}: "
                               + "; ".join(problems))

    def _expected_sumwt(self, vis) -> float:
        """The data's Stokes I weight sum of the run's field in ``vis`` (cached per MS)."""
        cache = self._derived.setdefault("expected_sumwt", {})
        key = os.path.abspath(str(vis).rstrip("/"))
        if key not in cache:
            cache[key] = stokes_i_weight_sum(str(vis), self._derived["resolved_field_id"])
        return float(cache[key]["expected_sumwt"])

    def _check_reference_image(self) -> None:
        """The reffreq-free check of the working MS: range and sumwt.

        The same rule as ASEBI's ``check_ms_imaging``: a dirty Stokes I image of
        the field (niter 0, natural weighting, nterms 1, no reffreq, no uv taper,
        the run's cell and gridder, at most 128 pixels) whose axis must be the
        data's range (two-sided) and whose sumwt must equal the data's Stokes I
        weight sum. An image made with an off-centre reffreq tests only the far
        edge of the band and a Briggs image's sumwt has no relation to the data's
        weights; this image tests both. Every stage MS and the final MS are
        splits of the working MS with its channels, weights and flags, so the
        check is made once; with natural weighting every image of the run is
        also compared (:meth:`_check_imaging_consistency`). Recorded as checks
        kind ``"reference"``; raises RuntimeError on failure.
        """
        assert self.workdir is not None
        img = self.cfg.imaging
        vis = str(self._derived["working_vis"])
        base = self.workdir / "intermediate" / "imaging_check"
        _safe_rmtree_glob(self.workdir / "intermediate", "imaging_check.*")
        n = int(min(int(self._derived["imsize"][0]), 128))
        if ((self._derived.get("mosaic") or {}).get("pointings") or 1) > 1:
            # a mosaic: the mosaic gridder grids only the pointings whose primary beam the image covers (a 128-pixel
            # image about the centre held one pointing of three, sumwt 1/3), so the reference image has the run's size
            n = int(self._derived["imsize"][0])
        kw: Dict[str, Any] = dict(
            vis=vis, imagename=str(base), datacolumn="data", specmode="mfs", niter=0,
            deconvolver="hogbom", gridder=img.gridder, imsize=[n, n], cell=self._derived["cell"],
            weighting="natural", stokes="I", field=self._derived["resolved_field_id"],
            pbcor=False, savemodel="none", interactive=False)
        if img.phasecenter:
            kw["phasecenter"] = str(img.phasecenter)
        if img.gridder == "mosaic":
            kw["mosweight"] = True
        casatasks.tclean(**kw)
        self._check_imaging_consistency(base, 1, vis=vis, reffreq_hz=None, weighting="natural")
        rec = self.justification["checks"][-1]
        cached = self._derived["expected_sumwt"][os.path.abspath(vis.rstrip("/"))]
        rec.update(kind="reference", weights={k: cached[k] for k in (
            "n_rows", "n_samples", "weight_column", "per_spw")},
                   rule=("natural-weighted dirty image without reffreq: axis = the data's range, "
                         "sumwt = sum of w_p + w_q over the unflagged parallel hands"))

    def _predict_model(self, vis, imagebase, nterms: int) -> Dict[str, Any]:
        """Write the model of ``imagebase`` into MODEL_DATA of an AJISAI-owned MS.

        Standard gridder: ``ft`` of the Taylor model images with ``nterms`` and
        the model's reference frequency. Other gridders (e.g. mosaic, which
        needs the primary beam that ``ft`` does not apply): tclean prediction
        from the existing model (``niter=0``, ``calcres=calcpsf=False``,
        ``savemodel='modelcolumn'``). Then :meth:`_check_model_column`.
        """
        cfg = self.cfg
        models = _model_images(imagebase, nterms)
        reffreq_hz = _image_spectral_axis(models[0])[0] if nterms > 1 else None
        cover: Optional[Dict[str, Any]] = None
        if cfg.imaging.gridder == "standard":
            ft_models, cover = _models_covering_data(models, vis)
            try:
                casatasks.ft(
                    vis=str(vis),
                    field=self._derived["resolved_field_id"],
                    model=ft_models if nterms > 1 else ft_models[0],
                    nterms=int(nterms),
                    reffreq=f"{reffreq_hz}Hz" if reffreq_hz else "",
                    usescratch=True,
                )
            finally:
                for m in ft_models:
                    if m not in models:
                        _safe_rmtree_path(m)
            method = "ft"
        else:
            self._tclean(vis, imagebase, niter=0, threshold_jy=0.0, savemodel="modelcolumn",
                         calcpsf=False, calcres=False, check=False)
            method = "tclean(savemodel='modelcolumn')"
        problems = self._check_model_column(vis)
        self.justification["checks"].append({
            "kind": "model_prediction",
            "vis": str(vis),
            "method": method,
            "model_image": models,
            "nterms": int(nterms),
            "reffreq_hz": reffreq_hz,
            "spectral_cover": cover,
            "ok": not problems,
            "problems": problems,
        })
        if problems:
            raise RuntimeError(f"[AJISAI] model prediction check failed for {vis}: "
                               + "; ".join(problems))
        return {"model_image": models, "nterms": int(nterms), "reffreq_hz": reffreq_hz,
                "method": method}

    def _check_model_column(self, vis) -> List[str]:
        """MODEL_DATA must be non-zero on every unflagged channel of the field (:func:`model_column_problems`)."""
        return model_column_problems(vis, self._field_int())

    def _export_and_stats(self, imagebase, nterms: int, fits_path, rms_method: Optional[str] = None) -> Dict[str, Any]:
        """Export the (tt0) restored image to FITS and compute its statistics."""
        fits_path = Path(fits_path)
        if fits_path.exists():
            fits_path.unlink()
        casatasks.exportfits(imagename=_image_name(imagebase, nterms),
                             fitsimage=str(fits_path), history=False)
        stats = self.compute_image_stats(str(fits_path), rms_method=rms_method)
        info = stats.get("rms_info") or {}
        if info.get("below_min_beams"):
            # With rms_min_beams set, too few beam areas outside the exclusion circle: the residual image
            res = _image_name(imagebase, nterms, "residual")
            fb: Dict[str, Any] = {"residual": str(res)}
            if os.path.exists(res):
                rf = Path(str(fits_path).replace(".fits", ".residual.fits"))
                if rf.exists():
                    rf.unlink()
                casatasks.exportfits(imagename=res, fitsimage=str(rf), history=False)
                img = load_fits_image(str(rf))
                fb.update(residual_image_rms(img["data2d"], img["beam_pix"] or 0.0, self.cfg.rms_sigma,
                                             self.cfg.rms_maxiters, float(self.cfg.rms_min_beams)))
                _safe_rmtree_path(rf, "FITS of the residual measured for the image rms")
            else:
                fb.update(rms=float("nan"), reason="no residual image (a dirty image): the rms is not measured")
            rms = fb.get("rms", float("nan"))
            info["rms"] = rms
            info["n_kept"] = int(fb.get("n_kept", 0))
            info["justification"] = dict(info.get("justification") or {}, fallback="residual", residual=fb)
            stats["rms_jy_beam"] = rms
            ok = rms is not None and np.isfinite(rms) and rms > 0
            stats["snr"] = stats["peak_jy_beam"] / rms if ok else float("nan")
            stats["dynamic_range"] = stats["snr"]
        return stats

    def _build_usemask_kwargs(self, existing_mask: Optional[str] = None) -> Dict[str, Any]:
        """Construct tclean mask kwargs based on cfg.imaging.mask_mode.

        Returns a dict that is splatted into tclean() and includes the
        ``interactive`` flag. For all non-interactive modes ``interactive``
        is False; only the FIRST call in ``mask_mode='interactive'`` returns
        ``interactive=True`` -- subsequent iterations always receive a
        pre-made mask via ``existing_mask`` and run non-interactively.
        """
        cfg = self.cfg
        mode = cfg.imaging.mask_mode
        # A user mask (CRTF region file or mask image) is passed as it is to
        # every tclean: initial CLEAN, each iteration and the final image.
        # mask_growth="sfg": the run's copy of the CRTF instead, which grows after the accepted stages.
        if mode == "user":
            if not cfg.imaging.user_mask:
                raise ValueError("mask_mode='user' but user_mask is None")
            mask = self._sfg_grower().crtf_path if self._mask_growth_on() else cfg.imaging.user_mask
            return {"mask": mask, "usemask": "user",
                    "interactive": False}
        # If a mask file already exists from a previous step (e.g. the
        # initial CLEAN saved one), reuse it as a user mask. This branch
        # also covers the second-and-later iterations of mask_mode='interactive'.
        if existing_mask and os.path.exists(existing_mask):
            return {"mask": existing_mask, "usemask": "user", "interactive": False}

        if mode == "auto-multithresh":
            return {
                "usemask": "auto-multithresh",
                "interactive": False,
                "sidelobethreshold": cfg.imaging.sidelobethreshold,
                "noisethreshold": cfg.imaging.noisethreshold,
                "lownoisethreshold": cfg.imaging.lownoisethreshold,
                "minbeamfrac": cfg.imaging.minbeamfrac,
                "growiterations": cfg.imaging.growiterations,
            }
        elif mode == "interactive":
            if cfg.caller == "asebi":
                raise ValueError("mask_mode='interactive' is refused when caller='asebi' "
                                 "(viewer-free operation)")
            # First tclean call only: open the CASA viewer for the user to
            # draw a mask. tclean saves it as <imagebase>.mask, which we
            # then reuse for every subsequent self-cal iteration via the
            # existing_mask branch above.
            #
            # Requires CASA <= 6.6: the casaviewer GUI was removed in CASA
            # 6.7+, making interactive tclean non-functional. Users on
            # CASA 6.7+ should use 'auto-multithresh' (default) or
            # 'user' with a pre-made mask file.
            if cfg.verbose:
                print("[AJISAI] mask_mode='interactive': opening CASA viewer "
                      "for mask drawing. Requires CASA <= 6.6.")
            return {"usemask": "user", "interactive": True}
        elif mode == "none":
            return {"mask": "", "usemask": "user", "interactive": False}
        else:
            raise ValueError(
                f"unknown mask_mode: {mode!r}. "
                f"Valid values: 'auto-multithresh', 'interactive', 'user', 'none'."
            )

    def _detect_iter_anomaly(
        self,
        stats: Dict[str, Any],
        n_solutions: int,
    ) -> Tuple[bool, Optional[str]]:
        """Flag anomalous iteration outcomes for the justification log.

        AJISAI runs all iterations to completion (deterministic fixed schedule).
        This method does NOT alter pipeline flow — it only marks iterations
        whose outcome looks unusual, so the user can inspect them after the run.

        Anomaly conditions (any one triggers the flag):
            1. RMS / peak / DR is non-finite (numerical pathology in tclean)
            2. DR drops to < 50% of the previous good iteration's DR
               (catastrophic, e.g. solint too short for available SNR)

        Note: small fluctuations (e.g. DR slightly worse) are NOT anomalies.
        ALMA phase selfcal often plateaus before amp selfcal recovers, which is
        normal behavior and would produce false positives if we flagged it.
        """
        new_dr = stats["dynamic_range"]
        if not np.isfinite(new_dr) or not np.isfinite(stats["rms_jy_beam"]):
            return True, "non-finite DR/RMS (tclean numerical pathology?)"
        prev_dr = self._derived.get("last_dr", 0)
        if prev_dr > 0 and new_dr < 0.5 * prev_dr:
            return True, (f"catastrophic DR drop: {new_dr:.1f} < 0.5 × "
                          f"{prev_dr:.1f} (previous iteration)")
        return False, None

    def _record_skipped_iteration(
        self,
        idx: int,
        step: SelfcalStep,
        solint: str,
        reason: str,
    ) -> None:
        """Record an iteration that produced no output (gaincal failed entirely).

        This is the ONLY case where an iteration produces no image. The MS
        state (good_vis) is not advanced because no new MS exists; the next
        iteration tries again from the same MS with its own solint. This is
        a structural consequence of gaincal failing, not a 'fallback' policy.
        """
        rec = {
            "iteration": idx,
            "label": step.label,
            "calmode": step.calmode,
            "solint": solint,
            "peak_jy_beam": None,
            "rms_jy_beam": None,
            "snr": None,
            "dynamic_range": None,
            "bmaj_arcsec": None,
            "bmin_arcsec": None,
            "n_gaincal_solutions": 0,
            "status": "skipped",
            "anomaly_reason": reason,
            "image_path": None,
            "fits_path": None,
        }
        self.metrics.append(rec)
        self.justification["iterations"].append(rec)
        self._add_stage({
            "stage": idx,
            "label": step.label,
            "status": "skipped",
            "data_ms": None,
            "stage_ms": None,
            "image_base": None,
            "image": None,
            "model_image": None,
            "selection": {"refant_id": self._derived.get("refant_id"), "casa_references": self._casa_references},
            "solve": None,
            "reason": reason,
        })
        warnings.warn(f"[AJISAI] iter {idx} ({step.label}) SKIPPED: {reason}. "
                      f"Pipeline continues to next iteration.")

    def _select_best(self) -> None:
        """Pick best iteration and set best_image / best_fits / best_metric_value.

        ``schedule.mode="data"``: the last accepted stage (the image statistics
        are diagnostics only). ``mode="fixed"``:
        :meth:`select_best_iteration` (``quality_metric``).
        """
        if not self.metrics:
            warnings.warn("_select_best called with empty metrics list; nothing to choose.")
            return
        data_mode = self.cfg.schedule.mode == "data"
        if data_mode:
            best_i = int(getattr(self, "_sc", {}).get("best_iteration", 0))
            rule = ("last accepted stage (schedule.mode='data'); peak, RMS and dynamic range "
                    "are diagnostics, the dynamic range only vetoes a stage from stage 2 on")
        else:
            best_i = int(self.select_best_iteration())
            rule = f"highest {self.cfg.quality_metric} over all iterations (schedule.mode='fixed')"
            if best_i < 0 and not self.cfg.schedule.steps:
                best_i, rule = 0, "the only image (no self-calibration step in the schedule)"
            if best_i < 0:
                reason = (f"no iteration has a finite {self.cfg.quality_metric} (its image rms could not be measured): no "
                          "stage is selected and no final product is made")
                self.justification["best"] = {
                    "iteration": None, "rule": rule, "reason": reason,
                    "metric_key": "dynamic_range" if self.cfg.quality_metric == "dynamic_range" else "snr",
                    "value": None, "image": None, "all_iterations": self.metrics}
                old = [n for n in ("final_selfcal.ms", "final.image", "final.fits")
                       if self.workdir is not None and (self.workdir / n).exists()]
                if old:
                    self.justification["best"]["products_of_an_earlier_run"] = old
                    reason += f"; {', '.join(old)} in {self.workdir} are of an earlier run"
                warnings.warn(f"[AJISAI] {reason}")
                return
        best_metric = self.metrics[best_i]
        self.best_image = best_metric.get("image_path")
        self.best_fits = best_metric.get("fits_path")
        metric_key = "dynamic_range" if self.cfg.quality_metric == "dynamic_range" else "snr"
        self.best_metric_value = best_metric.get(metric_key)
        self.justification["best"] = {
            "iteration": best_i,
            "rule": rule,
            "metric_key": metric_key,
            "value": self.best_metric_value,
            "image": self.best_image,
            "all_iterations": self.metrics,
        }
        if self.cfg.verbose:
            print(f"[AJISAI] best iteration: #{best_i}, "
                  f"{metric_key} = {self.best_metric_value}")

    # ----------------------------------------------------------------------
    # Final products: DATA-only MS of the selected stage, final deep image
    # ----------------------------------------------------------------------
    def _selected_stage(self) -> Optional[Dict[str, Any]]:
        """The stage record of the iteration chosen by :meth:`select_best_iteration`."""
        best = (self.justification.get("best") or {}).get("iteration")
        if best is None or not 0 <= int(best) < len(self.metrics):
            return None
        return self._stage(int(self.metrics[int(best)]["iteration"]))

    def _write_final_ms(self) -> None:
        """Split the selected stage's DATA into ``<results_dir>/final_selfcal.ms``.

        The product holds the self-calibrated visibilities in DATA only (no
        MODEL/CORRECTED); for stage 0 it is a DATA-only copy of the working MS.
        """
        assert self.workdir is not None
        stage = self._selected_stage()
        if stage is None or not stage.get("data_ms"):
            self.justification["final_ms"] = {
                "path": None,
                "reason": "no stage with an image was selected; no final MS written",
            }
            return
        src = stage["data_ms"]
        out = self.workdir / "final_selfcal.ms"
        _remove_before_write(out)
        _split_ms(vis=str(src), outputvis=str(out), datacolumn="data")
        self.final_ms = str(out)
        self.justification["final_ms"] = {
            "path": str(out),
            "stage": stage["stage"],
            "source_ms": str(src),
            "columns": "DATA",
            "reason": ("DATA column of the selected stage (self-calibrated visibilities), "
                       "split without MODEL/CORRECTED"),
        }
        if self.cfg.verbose:
            print(f"[AJISAI] final MS              : {out} (stage {stage['stage']}, DATA only)")

    def _make_final_image(self, vis=None, base_name: str = "final_clean",
                          start_models: Optional[Sequence[str]] = None, record_key: str = "final_image") -> None:
        """One deeper CLEAN of the selected stage's data, with a flux stop rule.

        Made on ``final_selfcal.ms`` with the run's imaging rules (cell,
        imsize, nterms, reffreq, scales, mask). The threshold steps through
        ``ImagingConfig.final_depth`` x sigma_th (default 3, 2, 1, 0.5),
        continuing the same CLEAN (no new PSF). After each step, inside the
        aperture (the CLEAN mask, part by part: ``aperture_flux_terms``):
        ``F_corr = F_model + F_unc`` with ``F_unc = sum_k S_k / Omega_R,k``
        over the parts with a measurable F_unc; stop when ``|F_unc| <=
        max(3 sigma_F, 0.01 F_corr)`` or ``F_corr`` changed by no more than
        that since the previous step (:func:`final_depth_decision`; with no
        measurable part only the change of ``F_corr = F_model`` counts). The
        restored-flux bias ``sum_k F_unc,k (Omega_R,k/Omega_clean - 1)`` is
        recorded and warned about when it exceeds the same width, and the
        parts left out are warned about. The
        self-cal loop images are never CLEANed deeper than
        ``threshold_nsigma x sigma_th``.

        The remake after the amplitude stage: ``vis`` (default
        ``final_selfcal.ms``), ``base_name`` (default ``final_clean``) and ``start_models`` (the pre-stage final
        model, passed to the first tclean as ``startmodel`` instead of continuing the selected stage's CLEAN); the
        record goes to ``justification[record_key]`` and only the default key sets ``final_image``/``final_fits``.
        """
        cfg = self.cfg
        depth = tuple(cfg.imaging.final_depth)
        vis = self.final_ms if vis is None else str(vis)
        if not depth or vis is None:
            self.justification[record_key] = {
                "made": False,
                "reason": ("ImagingConfig.final_depth is empty" if not depth
                           else "no stage was selected"),
            }
            return
        assert self.workdir is not None
        interm = self.workdir / "intermediate"
        base = interm / base_name
        _safe_rmtree_glob(interm, f"{base_name}.*")
        sigma = float(self._derived["sigma_th"])
        mask_kwargs = self._build_usemask_kwargs(
            existing_mask=self._derived.get("initial_mask_path"),
        )
        if start_models:
            models = [str(m) for m in start_models]
            started_from = {"restarted": False, "startmodel": models,
                            "rule": "the first tclean starts from the given model (startmodel)"}
        else:
            models = []
            started_from = self._start_final_from_selected_stage(base)
        steps: List[Dict[str, Any]] = []
        prev_f_corr: Optional[float] = None
        nterms = 1
        converged = False
        for k, nsig in enumerate(depth):
            thr = float(nsig) * sigma
            restart = {} if (k == 0 and not started_from["restarted"]) else {"calcpsf": False, "calcres": False}
            step_mask = mask_kwargs
            if (k > 0 or started_from["restarted"]) and mask_kwargs and mask_kwargs.get("mask") \
                    and (Path(str(base) + ".mask")).exists():
                # tclean refuses a restart that supplies a mask while the run's .mask image already
                # exists; the first step wrote the same mask into that image, so reuse it
                step_mask = dict(mask_kwargs, mask="")
            first = {"startmodel": models if len(models) > 1 else models[0]} if (models and k == 0) else {}
            nterms = self._tclean(vis, base, niter=cfg.imaging.niter,
                                  threshold_jy=thr, mask_kwargs=step_mask, on_stall="stop", **restart, **first)
            stall = getattr(self, "_last_stall", None)
            terms = self._final_flux_terms(base, nterms)
            decision = final_depth_decision(terms["f_model_jy"], terms["f_unc_jy"],
                                            terms["sigma_f_jy"], prev_f_corr, f_max_jy=self._final_flux_bound(terms))
            steps.append({"nsigma": float(nsig), "threshold_jy": thr, **terms, **decision, "stall": stall})
            if stall:
                if cfg.verbose:
                    print(f"[AJISAI] final image {nsig:g} sigma : CLEAN stopped after {stall['cycles']} major "
                          f"cycles ({stall['kind']}); not converged")
                break
            if cfg.verbose:
                f_unc_txt = ("not measurable" if terms["f_unc_jy"] is None
                             else f"{terms['f_unc_jy'] * 1e3:.3f}")
                print(f"[AJISAI] final image {nsig:g} sigma : F_model={terms['f_model_jy']*1e3:.3f}, "
                      f"F_unc={f_unc_txt}, F_corr={decision['f_corr_jy']*1e3:.3f} mJy "
                      f"-> {'stop' if decision['stop'] else 'continue'} ({decision['reason']})")
            if decision["flux_runaway"]:
                break                       # no deeper CLEAN of a model that ran away (judged below as the image)
            prev_f_corr = decision["f_corr_jy"]
            if decision["stop"]:
                converged = True
                break
        last = steps[-1]
        stall = last.get("stall")
        fits_path = self.workdir / "intermediate" / f"{base_name}.fits"
        stats = self._export_and_stats(base, nterms, fits_path)
        # the image test of the self-cal loop's images, here recorded and not raised: it judges the
        # CLEAN also when the watch could not (stall_check=False, no readable CASA log) and adds the aperture flux
        image_runaway = self._image_runaway(base, stats, flux=last)
        if image_runaway is not None:
            self.justification.setdefault("checks", []).append(
                {"kind": "clean_stall", "attempt": self._clean_attempt(base), "image_base": str(base), "ok": False,
                 "problems": [image_runaway["reason"]], "stall": image_runaway})
            stall = stall or image_runaway
            converged = False
        # a final image that ran away is not delivered: with record_key "final_image", final.image and
        # final.fits are then the selected stage's image (as with final_depth=()); a remade image is not used
        runaway = image_runaway is not None or (stall or {}).get("kind") in _RUNAWAY_KINDS
        warnings_list: List[str] = []
        if stall:
            warnings_list.append(_final_stall_warning(last["nsigma"], stall, runaway, record_key))
        if image_runaway is not None and image_runaway is not stall:
            warnings_list.append(f"final image: the image also ran away (image_runaway: {image_runaway['reason']})")
        if not converged and not stall:
            warnings_list.append(
                f"final image: the aperture flux did not converge at the deepest step "
                f"({depth[-1]:g} sigma_th): {last['reason']}")
        if not runaway and abs(last["restored_bias_jy"]) > last["width_jy"]:
            warnings_list.append(
                f"final image: the restored image over-counts the residual flux by "
                f"{last['restored_bias_jy'] * 1e3:.3g} mJy (sum over the CLEAN-mask parts of "
                f"F_unc,k x (Omega_R,k/Omega_clean - 1)), "
                f"more than max(3 sigma_F, 1% F_corr) = {last['width_jy'] * 1e3:.3g} mJy; "
                f"use F_corr = {last['f_corr_jy'] * 1e3:.4g} mJy for the flux")
        # parts of the CLEAN mask without a measurable F_unc (the mask is the same at every step: the last
        # step's texts)
        for w in last.get("aperture_warnings") or []:
            warnings_list.append(f"final image: {w}")
        for w in warnings_list:
            warnings.warn(f"[AJISAI] {w}")

        if record_key == "final_image" and not runaway:
            self.final_image = _image_name(base, nterms)
            self.final_fits = str(fits_path)
        products = {name: _image_name(base, nterms, name)
                    for name in ("image", "model", "residual", "psf", "pb", "mask")}
        if nterms > 1:
            products.update({"image_tt1": _image_name(base, nterms, "image", 1),
                             "alpha": _image_name(base, nterms, "alpha"),
                             "alpha_error": _image_name(base, nterms, "alpha.error")})
            # the higher Taylor-term models: a later image-only run starts from all of them
            products.update({f"model_tt{t}": _image_name(base, nterms, "model", t) for t in range(1, nterms)})
        self.justification[record_key] = {
            "made": not runaway,
            "stage": (self._selected_stage() or {}).get("stage"),
            "started_from": started_from,
            "vis": vis,
            "image_base": str(base),
            "image": None if runaway else _image_name(base, nterms),
            "fits": None if runaway else str(fits_path),
            "products": products,
            "nterms": nterms,
            "sigma_th_jy": sigma,
            "depth_schedule": [float(d) for d in depth],
            "steps": steps,
            "converged": converged,
            "stall": stall,
            "image_runaway": image_runaway,
            "stop_nsigma": last["nsigma"],
            "aperture": self._derived.get("final_aperture"),
            "stats": stats,
            "warnings": warnings_list,
            "rule": ("stop when |F_unc| <= max(3 sigma_F, 0.01 F_corr) or |Delta F_corr| <= "
                     "the same width; the aperture (the CLEAN mask) is taken part by part (its 4-connected "
                     "parts): F_corr = F_model + sum_k S_k/Omega_R,k with S_k the residual summed over part k "
                     "and Omega_R,k the PSF summed over the part with its peak on the part's centre (centroid, "
                     "or the deepest pixel nearest to it when the centroid falls outside the part), over the "
                     "parts with Omega_R,k > 1/2 Omega_clean,k (the others are left out and warned; none "
                     "measured: F_corr = F_model and only its change counts); sigma_F is the noise of F_unc = "
                     "sum_k w_k S_k (w = 1/Omega_R,k) taken from the residual's own noise autocorrelation C(lag) "
                     "over the pixels with data outside the mask grown by 3 beam FWHMs, sigma_F^2 = sum_lag C(lag) "
                     "A_w(lag) (each step's sigma_f_method is 'noise_acf'); only "
                     "when the autocorrelation cannot be measured (fewer than 10 Omega_beam noise pixels, or a "
                     "variance <= 0; warned, sigma_f_method 'beam_formula') the one-beam formula sigma_F^2 = sum_k "
                     "sigma^2 N_k min(N_k, Omega_beam)/Omega_R,k^2 is used, with sigma the residual rms outside the "
                     "aperture (3-sigma clipped std / 0.98485); the pixels with data only (masked exact zeros, the "
                     "mosaic gridder's cut at pblimit, left out)"),
        }
        if runaway:
            self.justification[record_key].update(
                not_delivered={"image": _image_name(base, nterms), "fits": str(fits_path)},
                reason=(f"the final CLEAN ran away ({stall['kind']}): its image is not delivered"
                        + ("; final.image and final.fits are the selected stage's image" if record_key == "final_image"
                           else "")))

    def _amplitude_stage(self) -> None:
        """The conditional amplitude stage of mode="data", after the final image (``schedule.amplitude= "conditional"``).

        Precondition 1 is the final image's depth rule (``final_image.converged``). In a standalone run the final
        mask stays fixed. :func:`selfcal_amplitude` on ``final_selfcal.ms`` with the final model and the final image's peak SNR
        decides the stage (precondition 2, E1-E3, G2a, G3 with the model held fixed) and writes the stage MS. The final
        image is then remade from the pre-stage final model on the stage's data (``final_image_amplitude``, the same
        mask and depth rule) and the checks after the stage that AJISAI measures are made: the closure with the remade
        model (:func:`amplitude_closure_after`), the DR veto (the remade image's dynamic range may not fall; with
        ``acceptance="same_data_snr"`` its S/N must rise instead, the held-out decision being recorded) and F_corr
        (:func:`amplitude_f_corr_check`); the flux network, the point-symmetric residual and the weight ratios are
        ASEBI's checks (recorded as not measured). All pass: the stage's DATA become ``final_selfcal_amplitude.ms``
        and the remade image the final image (``final_image_before_amplitude`` keeps the earlier record). Otherwise the
        product and the final image stay, the stage MS is removed and its table and image stay to inspect. Records:
        ``selfcal.amplitude_stage`` (the keys of ASEBI's schema) and ``selfcal.amplitude_stage_engine``.
        """
        cfg = self.cfg
        summary = self.justification.get("selfcal")
        if not isinstance(summary, dict) or cfg.schedule.amplitude != "conditional":
            return
        fi = self.justification.get("final_image") or {}
        if not fi.get("made") or not self.final_ms:
            summary["amplitude_stage"] = _ampstage.stage_record(
                "not_attempted", f"no final image ({fi.get('reason', 'not made')})", {})
            self._progress("amplitude_stage", decision="not_attempted")
            return
        assert self.workdir is not None
        products = fi.get("products") or {}
        nterms = int(fi.get("nterms") or 1)
        models = [str(products["model"])] + [str(products[f"model_tt{t}"]) for t in range(1, nterms)]
        reffreq = _image_spectral_axis(models[0])[0] if nterms > 1 else None
        stats_before = fi.get("stats") or {}
        out_dir = self.workdir / "amplitude"
        field = str(self._derived["resolved_field_id"])
        self._check_antenna_rows(self.final_ms)
        res = selfcal_amplitude(
            str(self.final_ms), model_images=models, results_dir=str(out_dir), nterms=nterms, reffreq_hz=reffreq,
            field=field, refant=self._derived.get("refant"), refant_id=self._derived.get("refant_id"),
            peak_snr=stats_before.get("snr"),
            depth_rule_met=bool(fi.get("converged")), acceptance=cfg.acceptance, gaincal=cfg.gaincal,
            verbose=cfg.verbose, gridder=cfg.imaging.gridder, cell=self._derived.get("cell"),
            imsize=self._derived.get("imsize"))
        record = res["record"]
        summary["amplitude_stage_engine"] = res["engine"]
        record["products"]["final_image_before"] = fi.get("image")
        if record["decision"] != "apply" or not res["stage_ms"]:
            summary["amplitude_stage"] = record
            self._progress("amplitude_stage", decision=record["decision"])
            return
        stage_ms = str(res["stage_ms"])
        self._make_final_image(vis=stage_ms, base_name="final_clean_amplitude", start_models=models,
                               record_key="final_image_amplitude")
        after = self.justification.get("final_image_amplitude") or {}
        checks = dict(record.get("checks") or {})
        failed: List[str] = []
        if not after.get("made"):
            failed.append(f"the final image could not be remade ({after.get('reason')})")
        else:
            try:
                self._predict_model(stage_ms, after["image_base"], int(after.get("nterms") or 1))
                checks["closure_after"] = amplitude_closure_after(stage_ms, results_dir=str(out_dir), field=field)
            except Exception as ex:  # noqa: BLE001 -- a check that cannot be made does not pass
                if is_io_failure(ex):
                    raise
                checks["closure_after"] = {"pass": False, "reason": f"not measured: {type(ex).__name__}: {ex}"}
            sa = after.get("stats") or {}
            if cfg.acceptance == "same_data_snr":
                checks["dr_veto"] = _solint.same_data_snr_decision(_solint.DR_VETO_FROM_STAGE,
                                                                   stats_before.get("snr"), sa.get("snr"))
            else:
                checks["dr_veto"] = _solint.dr_veto(_solint.DR_VETO_FROM_STAGE, stats_before.get("dynamic_range"),
                                                    sa.get("dynamic_range"))
            checks["f_corr"] = amplitude_f_corr_check((fi.get("steps") or [{}])[-1], (after.get("steps") or [{}])[-1])
            if checks["closure_after"].get("pass") is False:
                failed.append(f"closure ({checks['closure_after'].get('reason') or checks['closure_after']['per_eb']})")
            if checks["dr_veto"].get("veto"):
                failed.append(f"{'image S/N' if cfg.acceptance == 'same_data_snr' else 'DR'} "
                              f"({checks['dr_veto']['reason']})")
            if not checks["f_corr"]["pass"]:
                failed.append(f"F_corr ({checks['f_corr']['reason']})")
        for k in ("flux_network", "symmetric_residual", "weights_ratio"):
            checks.setdefault(k, {"measured": False,
                                  "reason": "post-stage check performed by the calling pipeline"})
        record["checks"] = checks
        record["products"]["final_image_after"] = after.get("image")
        if failed:
            record["decision"] = "reject"
            record["reason"] = f"{record['reason']}; but the checks after the stage failed: {'; '.join(failed)}"
            record["products"]["ms_after"] = None
            _safe_rmtree_path(stage_ms, "stage MS of an amplitude stage that was not applied (table and image stay)")
        else:
            out = self.workdir / "final_selfcal_amplitude.ms"
            _remove_before_write(out)
            _split_ms(vis=stage_ms, outputvis=str(out), datacolumn="data")
            before_ms = self.final_ms
            self.final_ms = str(out)
            self.final_image = after.get("image")
            self.final_fits = after.get("fits")
            self.justification["final_image_before_amplitude"] = fi
            self.justification["final_image"] = after
            self.justification["final_ms"] = {
                "path": str(out), "stage": "amplitude", "source_ms": stage_ms, "columns": "DATA",
                "before_amplitude": before_ms,
                "reason": ("DATA of the amplitude stage (applied: G2a and the checks after the stage passed), split "
                           "without MODEL/CORRECTED; the phase-only product stays in before_amplitude")}
            record["reason"] = f"{record['reason']}; the checks after the stage passed: applied"
            record["products"]["ms_after"] = str(out)
        summary["amplitude_stage"] = record
        if cfg.verbose:
            print(f"[AJISAI] amplitude stage: {record['decision']} ({record['reason']})")
        self._progress("amplitude_stage", decision=record["decision"])

    def _start_model_kwargs(self) -> Dict[str, Any]:
        """``startmodel`` for the first CLEAN from ``ImagingConfig.startmodel``: the model
        images must exist, be as many as the Taylor terms, and have the run's image size; otherwise none is used and
        ``derived["startmodel"]`` says why. ``_tclean_watched`` passes the start model
        to the first chunk only."""
        models = [str(m) for m in (self.cfg.imaging.startmodel or ())]
        rec: Dict[str, Any] = {"requested": models, "used": False}
        self._derived["startmodel"] = rec
        self.justification["derived"]["startmodel"] = rec      # the record ASEBI and the tests read
        if not models:
            return {}
        nterms = int(self.cfg.imaging.nterms)
        if len(models) != nterms:
            rec["reason"] = f"{len(models)} model image(s) for nterms {nterms}"
            warnings.warn(f"[AJISAI] start model ignored: {rec['reason']}")
            return {}
        missing = [m for m in models if not os.path.isdir(m)]
        if missing:
            rec["reason"] = f"missing: {missing}"
            warnings.warn(f"[AJISAI] start model ignored: {rec['reason']}")
            return {}
        try:
            ia = casatools.image()
            shapes = []
            for m in models:
                ia.open(m)
                try:
                    shapes.append([int(x) for x in ia.shape()[:2]])
                finally:
                    ia.close()
            want = [int(x) for x in self._derived["imsize"]]
            bad = [m for m, sh in zip(models, shapes) if sh != want]
            if bad:
                rec["reason"] = f"image size {shapes} differs from the run's {want}"
                warnings.warn(f"[AJISAI] start model ignored: {rec['reason']}")
                return {}
        except Exception as ex:  # noqa: BLE001
            if is_io_failure(ex):
                raise
            rec["reason"] = f"could not read the model images ({ex})"
            warnings.warn(f"[AJISAI] start model ignored: {rec['reason']}")
            return {}
        rec["used"] = True
        return {"startmodel": models if nterms > 1 else models[0]}

    #: image products copied from the selected stage's CLEAN to start the final image
    _RESTART_PRODUCTS = ("image", "model", "residual", "psf", "pb", "sumwt", "weight", "mask")

    def _start_final_from_selected_stage(self, base) -> Dict[str, Any]:
        """Start the final image from the selected stage's CLEAN instead of from scratch.

        The final image is made from ``final_selfcal.ms``, a DATA-only copy of the selected stage's MS, with the
        same cell, image size, nterms, reference frequency, scales and mask as that stage's image: the first depth
        step (``threshold_nsigma x sigma_th``) would repeat that CLEAN exactly (one example: 7734 iterations, 7 h,
        twice). So the stage's image set (model, residual, psf, pb, mask, ...) is copied to ``final_clean.*`` and
        tclean continues from it (``calcpsf=False, calcres=False``, as between the depth steps). When the stage's
        image, model, residual or psf is missing, the final image starts from scratch, and the record says so.
        """
        import shutil
        st = self._selected_stage() or {}
        src = st.get("image_base")
        nterms = int(st.get("nterms") or self._derived.get("last_nterms") or 1)
        rec: Dict[str, Any] = {"restarted": False, "stage": st.get("stage"), "image_base": src, "nterms": nterms,
                               "copied": [],
                               "rule": ("the final image continues the selected stage's CLEAN (same data, geometry, "
                                        "nterms, scales and mask); from scratch only when its products are missing")}
        if not src:
            rec["reason"] = "no selected stage image"
            return rec

        def terms_of(product: str) -> List[int]:
            if nterms <= 1 or product not in _TAYLOR_PRODUCTS:
                return [0]
            return list(range(2 * nterms - 1 if product in ("psf", "sumwt", "weight") else nterms))
        products = self._RESTART_PRODUCTS
        if self._mask_growth_on():
            # SFG: the selected stage's mask image is not copied, so that the first tclean makes the final image's
            # mask from the run's CRTF copy as it is now (the growths kept after the selected stage included)
            products = tuple(p for p in products if p != "mask")
            rec["mask"] = ("not copied (mask_growth 'sfg'): the first tclean reads the current copy of the user CRTF, "
                           f"{self._sfg_grower().crtf_path}")
        pairs = [(product, t, _image_name(src, nterms, product, t), _image_name(base, nterms, product, t))
                 for product in products for t in terms_of(product)]
        missing = [p[2] for p in pairs if p[0] in ("image", "model", "residual", "psf") and not os.path.isdir(p[2])]
        if missing:
            rec["reason"] = f"stage products missing: {missing[:3]}"
            return rec
        for product, term, s_path, d_path in pairs:
            if os.path.isdir(s_path):
                _safe_rmtree_path(d_path)
                shutil.copytree(s_path, d_path)
                rec["copied"].append(os.path.basename(d_path))
        rec["restarted"] = True
        return rec

    def _final_flux_terms(self, imagebase, nterms: int) -> Dict[str, Any]:
        """Aperture flux bookkeeping of the final image after one depth step.

        The residual's pixels without data (masked and exactly 0: the mosaic
        gridder's cut at pblimit) are NaN (:func:`no_data_to_nan`), so that
        the residual rms counts only pixels with data, as in ASEBI's casa
        engine; the aperture sums are unchanged by it (a zero adds nothing).
        The CLEAN mask is taken part by part (``aperture_flux_terms``):
        a part whose Omega_R,k is not above half of Omega_clean,k (negative
        included) is recorded and left out, never raised on, so that a mask
        of separate parts (a binary, a core with the coarse EBs' extended
        regions) does not stop the run after the whole production self-cal.
        """
        model = _read_image_plane(_image_name(imagebase, nterms, "model"))
        residual = _read_image_plane(_image_name(imagebase, nterms, "residual"), no_data_nan=True)
        psf = _read_image_plane(_image_name(imagebase, nterms, "psf"))
        geom = _image_beam_cell(_image_name(imagebase, nterms, "image"))
        aperture = self._final_aperture(imagebase, nterms, residual.shape, geom)
        # sigma = the residual rms outside the aperture, pixels with data only
        return aperture_flux_terms(model, residual, psf, aperture, geom["cell_arcsec"],
                                   geom["bmaj_arcsec"], geom["bmin_arcsec"])

    def _final_flux_bound(self, terms: Dict[str, Any]) -> Optional[float]:
        """The largest aperture flux a CLEAN of these data can reach (:func:`final_depth_decision`).

        ``IMAGE_RUNAWAY_FACTOR`` (1000) x the dirty image's peak x the aperture's area in restoring beams
        (``aperture_npix / omega_clean_pix``): a model brighter on average over the aperture than 1000 times the
        dirty image's peak is the image test's runaway spread over the aperture. None when either is unknown.
        """
        from . import convergence as _conv
        ref = _conv.runaway_reference(self._derived.get("dirty_peak"), None)["ref_peak_jy"]
        try:
            n_beams = float(terms.get("aperture_npix") or 0.0) / float(terms.get("omega_clean_pix") or 0.0)
        except (TypeError, ValueError, ZeroDivisionError):
            return None
        if ref is None or not (math.isfinite(n_beams) and n_beams > 0):
            return None
        return _conv.IMAGE_RUNAWAY_FACTOR * ref * n_beams

    def _final_aperture(self, imagebase, nterms: int, shape, geom: Dict[str, Any]) -> np.ndarray:
        """Aperture for the final-image flux: explicit radius, CLEAN mask, or 5 beams."""
        cfg = self.cfg
        cell = geom["cell_arcsec"]
        mask_path = _image_name(imagebase, nterms, "mask")
        if cfg.imaging.final_aperture_arcsec is None and os.path.isdir(mask_path):
            region = _read_image_plane(mask_path) > 0.5
            if region.shape == tuple(shape) and region.any():
                self._derived["final_aperture"] = {
                    "kind": "clean_mask", "path": mask_path, "npix": int(region.sum())}
                return region
        if cfg.imaging.final_aperture_arcsec is not None:
            radius_as = float(cfg.imaging.final_aperture_arcsec)
            kind = "final_aperture_arcsec"
        else:
            beam = math.sqrt(geom["bmaj_arcsec"] * geom["bmin_arcsec"])
            radius_as = cfg.rms_exclude_beam_factor * beam
            kind = f"circle of rms_exclude_beam_factor ({cfg.rms_exclude_beam_factor:g}) x beam"
        cx, cy = geom["refpix"]
        ix, iy = np.indices(tuple(shape))
        region = np.hypot(ix - cx, iy - cy) <= radius_as / cell
        self._derived["final_aperture"] = {"kind": kind, "radius_arcsec": radius_as,
                                           "npix": int(region.sum())}
        return region

    def _write_summary(self) -> None:
        """Write metrics CSV, summary and gallery PNGs, and copy the final image to the workdir."""
        if not self.metrics or self.workdir is None:
            return

        # --- metrics.csv ---
        df = pd.DataFrame(self.metrics)
        df.to_csv(self.workdir / "metrics.csv", index=False)

        # --- summary plot (DR, peak, RMS, beam over iterations) ---
        self._plot_summary(df)

        self._copy_final()

        # --- gallery of the CLEAN image of every iteration ---
        try:
            self._plot_images(df)
        except Exception as e:  # a plotting problem must not fail the run
            warnings.warn(f"Could not write selfcal_images.png: {e}")

    def _copy_final(self) -> None:
        """Copy the final image (or, without one, the best iteration's image) to the top-level workdir for easy
        access (tt0 for mtmfs). A copy that fails is warned about, except a full or read-only disk
        (:func:`is_io_failure`), which stops the run."""
        src_fits = self.final_fits or self.best_fits
        src_image = self.final_image or self.best_image
        if src_fits is not None and os.path.exists(src_fits):
            try:
                final_fits = self.workdir / "final.fits"
                if os.path.lexists(final_fits):
                    final_fits.unlink()
                shutil.copy2(src_fits, final_fits)
            except Exception as e:
                if is_io_failure(e):    # a full or read-only disk stops the run
                    raise
                warnings.warn(f"Could not copy final FITS: {e}")
        if src_image is not None and os.path.exists(src_image):
            try:
                final_image = self.workdir / "final.image"
                if os.path.lexists(final_image):
                    _remove_before_write(final_image, "final image of an earlier attempt, replaced by the copy of the stage image")
                shutil.copytree(src_image, final_image)
            except Exception as e:
                if is_io_failure(e):    # a full or read-only disk stops the run
                    raise
                warnings.warn(f"Could not copy final image: {e}")

    def _plot_summary(self, df: pd.DataFrame) -> None:
        """4-panel plot: DR / peak / RMS / beam over iterations (selfcal_summary.png)."""
        if self.workdir is None or df.empty:
            return
        fig = plot_selfcal_summary(
            df,
            best_iteration=(self.justification.get("best") or {}).get("iteration"),
            projname=self._derived.get("projname", "AJISAI"),
            outpath=self.workdir / "selfcal_summary.png",
        )
        plt.close(fig)

    def _plot_images(self, df: pd.DataFrame) -> None:
        """Gallery of the CLEAN image of every iteration (selfcal_images.png)."""
        if self.workdir is None or df.empty:
            return
        panels = panels_from_metrics(df)
        if not any(p["fits"] is not None for p in panels):
            return
        opts = self.cfg.plots
        fig = plot_selfcal_images(
            panels,
            fov_radius_arcsec=opts.images_fov_radius_arcsec,
            fov_beam_factor=opts.images_fov_beam_factor,
            cmap=opts.images_cmap,
            gamma=opts.images_gamma,
            gamma2=opts.images_gamma2,
            center=opts.images_center,
            best_iteration=(self.justification.get("best") or {}).get("iteration"),
            projname=self._derived.get("projname", "AJISAI"),
            outpath=self.workdir / "selfcal_images.png",
        )
        plt.close(fig)

    def _write_justification_json(self) -> None:
        if self.workdir is None:
            return
        # Make justification JSON-serializable (numpy types, paths)
        def _convert(obj):
            if isinstance(obj, np.bool_):
                return bool(obj)
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, Path):
                return str(obj)
            if isinstance(obj, dict):
                return {k: _convert(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_convert(v) for v in obj]
            return obj
        # Create exclusively with the user's umask. Preserve a private
        # record's permissions before writing any data to its replacement.
        dest = self.workdir / "justification.json"
        part = self.workdir / f"justification.json.{uuid.uuid4().hex}.part"
        stream = open(part, "x")
        try:
            with stream as f:
                if dest.is_file() and not dest.is_symlink():
                    os.fchmod(f.fileno(), dest.stat().st_mode & 0o777)
                json.dump(_convert(self.justification), f, indent=2)
            os.replace(part, dest)
        finally:
            part.unlink(missing_ok=True)


# ============================================================================
# Entry point for a calling pipeline's measurement self-calibration (ASEBI)
# ============================================================================

def _read_skeleton_snr(table: str) -> Dict[str, np.ndarray]:
    """SNR, FLAG, OBSERVATION_ID and ANTENNA1 of a gaincal skeleton as gaincal wrote them (read before
    :func:`write_ml_caltable` puts the ML columns: its SNR column becomes z_cv). For ``mlphase.casa_snr_summary``."""
    tb = casatools.table()
    tb.open(str(table))
    try:
        return {c: tb.getcol(c) for c in ("SNR", "FLAG", "OBSERVATION_ID", "ANTENNA1")}
    finally:
        tb.close()


def write_ml_caltable(table: str, state, sol: Dict[str, Any], mode, int_time: Dict[int, float],
                      refant_idx: Optional[int], keep: Optional[Sequence[int]] = None,
                      history=None, gaps: bool = False) -> Dict[str, Any]:
    """Write an ML phase solution into the gaincal table ``table`` and check it.

    ``table`` is the skeleton gaincal made with the solution's solint and combine (minsnr 0); ``sol`` comes from
    ``mlphase.solve_candidate`` on the summary ``state`` of the same data. Each row is matched to its solution unit
    (``mlphase.match_rows``, the G1 gate's rule); CPARAM e^{i phi}, FLAG = not (valid and G1 and
    z_cv >= 2), SNR = z_cv, PARAMERR = 1/max(SNR, 1e-6) on the rows of valid solutions, CASA's placeholder elsewhere
    (``mlphase.table_columns``). ``keep``: only these antennas stay unflagged (the per-antenna tables). The
    columns are read back and checked (``mlphase.write_checks``); ``pass`` False means the table must not be used.
    ``gaps``: an observation, or one of its spws or basebands, without any row in ``table`` is no failure; the
    caller must then not apply the table to those data (:func:`_missing_solutions`).
    A direct edit of a table AJISAI just wrote, recorded.
    """
    tb = casatools.table()
    tb.open(str(table), nomodify=False)
    try:
        t = tb.getcol("TIME")
        obs = tb.getcol("OBSERVATION_ID")
        spw = tb.getcol("SPECTRAL_WINDOW_ID")
        ant = tb.getcol("ANTENNA1")
        shape = tb.getcol("CPARAM").shape
        j, ok, _ = _mlphase.match_rows(sol["units"], int_time, t, obs, spw, ant, state.n_ant,
                                       spw_baseband=(state.spw_baseband if _solint.spw_mode(mode) == "bb"
                                                     else None),
                                       spws_of_unit=_mlphase.unit_spws(state, sol["units"]),
                                       coverage=_mlphase.unit_coverage(state, sol["units"])[:2])
        cols = _mlphase.table_columns(j, ok, ant, sol["ph"], sol["good"], sol["valid"], sol["z"], shape)
        if history is not None:
            # The replacement solution discards the skeleton's flags. Both
            # gates are written together, so retain the intermediate mask.
            history.snapshot("other", lambda: ~cols["solution"])
            history.snapshot("g1", lambda: ~cols["solution"] | ~sol["parts"]["g1"][np.where(ok, j, 0), ant])
            history.snapshot("zcv", cols["FLAG"])
        flag = cols["FLAG"] if keep is None else _mlphase.keep_antennas(cols["FLAG"], ant, keep)
        if history is not None and keep is not None:
            history.snapshot("assignment", flag)
        tb.putcol("CPARAM", cols["CPARAM"])
        tb.putcol("FLAG", flag)
        tb.putcol("SNR", cols["SNR"])
        tb.putcol("PARAMERR", cols["PARAMERR"])
    finally:
        tb.close()
    tb.open(str(table))
    try:
        cp2 = tb.getcol("CPARAM")
        fl2 = tb.getcol("FLAG")
    finally:
        tb.close()
    chk = _mlphase.write_checks(j, ok, ant, t, sol["ph"], sol["good"], sol["valid"], cp2, fl2, state,
                                sol["units"], int_time, refant_idx, expected_flag=flag,
                                left=_mlphase.units_of_missing_groups(sol["units"], j, ok) if gaps else None)
    chk.update({"table": str(table), "candidate": sol["cand"]["label"], "spw_mode": sol["mode"],
                "n_unflagged_rows": int((~fl2).any(axis=(0, 1)).sum()),
                "keep_antenna_ids": None if keep is None else [int(a) for a in keep],
                "keep_antennas": (None if keep is None else [state.antenna_names[a] for a in keep])})
    return chk


def model_column_problems(vis, field_id: Optional[int]) -> List[str]:
    """MODEL_DATA must be non-zero on an unflagged parallel hand of a cross-correlation in each usable channel of ``field_id``
    (None: every field). Returns
    the problems found (empty: every channel has a model value somewhere; single rows are not checked). The pipeline runs this check after every model
    prediction (:func:`predict_model_column`)."""
    fid = field_id
    tb = casatools.table()
    tb.open(str(vis) + "/DATA_DESCRIPTION")
    try:
        dd_spw = tb.getcol("SPECTRAL_WINDOW_ID")
        pol_of = tb.getcol("POLARIZATION_ID")
    finally:
        tb.close()
    tb.open(str(vis) + "/POLARIZATION")
    try:
        hands = {p: _solint.solved_hands(tb.getcell("CORR_TYPE", int(p)))
                 for p in np.unique(pol_of)}
    finally:
        tb.close()
    problems: List[str] = []
    tb.open(str(vis))
    try:
        if "MODEL_DATA" not in tb.colnames():
            return ["no MODEL_DATA column after the model prediction"]
        any_model = False
        for dd in range(len(dd_spw)):
            sub = tb.query(f"DATA_DESC_ID=={dd} && ANTENNA1!=ANTENNA2 && !FLAG_ROW"
                           + ("" if fid is None else f" && FIELD_ID=={int(fid)}"),
                           columns="MODEL_DATA,FLAG")
            try:
                nrow = sub.nrows()
                if nrow == 0:
                    continue
                npol, nchan = np.asarray(sub.getcell("FLAG", 0)).shape
                chunk = max(1, _CHUNK_SAMPLES // max(1, npol * nchan))
                absmax = np.zeros(nchan)
                count = np.zeros(nchan, dtype=np.int64)
                for start in range(0, nrow, chunk):
                    nr = min(chunk, nrow - start)
                    amp = np.abs(sub.getcol("MODEL_DATA", start, nr))
                    unflagged = ~np.asarray(sub.getcol("FLAG", start, nr), dtype=bool)
                    unflagged &= hands[pol_of[dd]][:, None, None]
                    amp = np.where(np.isfinite(amp), amp, 0.0)
                    absmax = np.maximum(absmax, np.where(unflagged, amp, 0.0).max(axis=(0, 2)))
                    count += unflagged.sum(axis=(0, 2))
                any_model = any_model or bool((absmax > 0).any())
                bad = model_zero_channels(absmax, count)
                if bad:
                    problems.append(f"spw {int(dd_spw[dd])} (data description {dd}): "
                                    f"MODEL_DATA = 0 on unflagged channels {bad}")
            finally:
                sub.close()
    finally:
        tb.close()
    if problems and not any_model:
        problems.insert(0, "the model is empty (the CLEAN left no component: no emission "
                           "above the threshold, or a minor cycle that did not run; see the "
                           "CASA log); self-calibration needs a model")
    return problems


# ============================================================================
# The amplitude stage (ASEBI_API 5)
# ============================================================================

#: The time interpolation of the amplitude table:
#: linear, never across an observation; no
#: 'PD' (the table's phase is 0).
AMP_APPLYCAL_INTERP = "linearperobs"
#: The files of the stage in its results directory:
#: the receiving copy (removed after its split), the table, the
#: stage MS (DATA only) and the summary before the stage (for :func:`amplitude_closure_after`).
AMP_FILES = {"receiving": "amplitude_receiving.ms", "table": "amplitude.acal", "stage_ms": "amplitude_stage.ms",
             "before": "amplitude_before_summary.npz", "after_receiving": "amplitude_after_receiving.ms",
             "predict": "amplitude_predict"}


def _amp_own_files(results_dir: str) -> List[str]:
    """The files :func:`selfcal_amplitude` writes or removes under ``results_dir``."""
    # predict_model_column picks another prefix if any matching file exists.
    return [os.path.join(results_dir, v) for k, v in AMP_FILES.items() if k != "predict"]


def _ft_model(vis, field_id: Optional[int], model_images: Sequence[str], nterms: int,
              reffreq_hz: Optional[float]) -> Dict[str, Any]:
    """MODEL_DATA of an AJISAI-owned MS from the Taylor model images with ``ft`` (the standard gridder's branch of
    :meth:`AJISAI._predict_model`, with the spectral cover of :func:`_models_covering_data`)."""
    models = [str(m) for m in model_images]
    ft_models, cover = _models_covering_data(models, vis)
    try:
        casatasks.ft(vis=str(vis), field="" if field_id is None else str(field_id),
                     model=ft_models if int(nterms) > 1 else ft_models[0], nterms=int(nterms),
                     reffreq=f"{reffreq_hz}Hz" if reffreq_hz else "", usescratch=True)
    finally:
        for m in ft_models:
            if m not in models:
                _safe_rmtree_path(m)
    return {"method": "ft", "model_image": models, "nterms": int(nterms), "reffreq_hz": reffreq_hz,
            "spectral_cover": cover}


def _model_image_grid(path) -> Dict[str, Any]:
    """tclean's grid of a model image: its cell, image size and centre direction (the pixel (nx//2, ny//2), the
    phase centre tclean gives an image), so that a startmodel on this grid is used without regridding."""
    ia = casatools.image()
    qa = casatools.quanta()
    ia.open(str(path))
    try:
        shape = [int(x) for x in ia.shape()]
        cs = ia.coordsys()
        try:
            inc = cs.increment(format="q", type="direction")["quantity"]
            cell = abs(float(qa.convert(inc["*1"], "arcsec")["value"]))
            frame = str(cs.referencecode("direction")[0])
            pix = [float(x) for x in cs.referencepixel()["numeric"]]
            pix[0], pix[1] = float(shape[0] // 2), float(shape[1] // 2)
            world = cs.toworld(pix, format="n")["numeric"]
        finally:
            cs.done()
    finally:
        ia.close()
    return {"cell": f"{cell}arcsec", "imsize": shape[:2],
            "phasecenter": f"{frame} {float(world[0])}rad {float(world[1])}rad"}


def predict_model_column(vis, field_id: Optional[int], model_images: Sequence[str], nterms: int = 1,
                         reffreq_hz: Optional[float] = None, gridder: str = "standard", cell=None,
                         imsize: Optional[Sequence[int]] = None, phasecenter: Optional[str] = None,
                         workdir=None) -> Dict[str, Any]:
    """MODEL_DATA of an AJISAI-owned MS from Taylor model images, by the gridder of the product.

    ``gridder == "standard"``: CASA ``ft``. Any other gridder (mosaic, awproject: ``ft`` applies no
    primary beam): a fresh tclean with the model images as ``startmodel``, ``niter=0``, ``calcres=False`` (tclean then
    runs its predict step, ``imager.predictModel()``), ``calcpsf=True`` (the mosaic normalisation needs the weight
    image) and ``savemodel='modelcolumn'``, on the product's ``cell``, ``imsize`` and ``phasecenter``; each defaults
    to the model image's own grid, which avoids regridding the model. The temporary image
    products (``AMP_FILES["predict"]`` under ``workdir``, default the MS's directory) are removed. ``vis`` must be a
    copy the caller owns: the prediction writes into it. Returns the record of the prediction.
    """
    models = [str(m) for m in model_images]
    if str(gridder) == "standard":
        return _ft_model(vis, field_id, models, nterms, reffreq_hz)
    grid = _model_image_grid(models[0]) if (cell is None or imsize is None or phasecenter is None) else {}
    cell_q = grid["cell"] if cell is None else (f"{float(cell)}arcsec" if isinstance(cell, (int, float)) else str(cell))
    size = [int(x) for x in (grid["imsize"] if imsize is None else imsize)]
    centre = grid["phasecenter"] if phasecenter is None else str(phasecenter)
    parent = Path(workdir) if workdir is not None else Path(str(vis)).parent
    name = AMP_FILES["predict"]
    # The parent can be a caller's MS directory, with unrelated files.
    if any(parent.glob(f"{name}.*")):
        name += "_" + uuid.uuid4().hex
    _safe_rmtree_glob(parent, f"{name}.*")
    kw: Dict[str, Any] = dict(vis=str(vis), imagename=str(parent / name),
                              field="" if field_id is None else str(field_id), datacolumn="data", specmode="mfs",
                              gridder=str(gridder), imsize=size, cell=cell_q, phasecenter=centre,
                              startmodel=models if int(nterms) > 1 else models[0], niter=0, calcres=False,
                              calcpsf=True, savemodel="modelcolumn", restoration=False, pbcor=False,
                              interactive=False)
    if int(nterms) > 1:
        kw.update(deconvolver="mtmfs", nterms=int(nterms), reffreq=f"{reffreq_hz}Hz" if reffreq_hz else "")
    else:
        kw["deconvolver"] = "hogbom"
    try:
        casatasks.tclean(**kw)
    finally:
        for p in parent.glob(f"{name}.*"):      # a product that stays is a warning, not the end of the run
            _safe_rmtree_path(p)
    return {"method": "tclean(niter=0, calcres=False, savemodel='modelcolumn', startmodel)", "gridder": str(gridder),
            "cell": cell_q, "imsize": size, "phasecenter": centre, "model_image": models, "nterms": int(nterms),
            "reffreq_hz": reffreq_hz, "grid_from_model": sorted(k for k, v in (("cell", cell), ("imsize", imsize),
                                                                              ("phasecenter", phasecenter))
                                                                if v is None)}


def _require_antenna_rows(expected, vis):
    """Require identical ANTENNA rows before interpreting solution ids."""
    names, stations, xyz = get_antenna_rows(str(vis))
    if names != expected[0] or stations != expected[1] or not np.array_equal(xyz, expected[2]):
        raise ValueError(f"ANTENNA row order, station or position differs in {vis}")


def _observation_labels(vis, observations) -> List[Dict[str, Any]]:
    """The observations of ``vis`` by number, with the UTC start and the ExecBlock uid where OBSERVATION has them."""
    start: Dict[int, str] = {}
    uid: Dict[int, str] = {}
    if len(observations):
        tb = casatools.table()
        tb.open(str(vis) + "/OBSERVATION")
        try:
            for o in observations:
                t0 = float(np.asarray(tb.getcell("TIME_RANGE", int(o)), dtype=float).ravel()[0])
                if t0 > 0:
                    start[o] = (datetime(1858, 11, 17) + timedelta(seconds=t0)).strftime("%Y-%m-%dT%H:%M:%S")
                try:
                    words = " ".join(str(x) for x in np.asarray(tb.getcell("SCHEDULE", int(o))).ravel())
                except RuntimeError:        # an empty cell: a simulated or edited MS
                    words = ""
                m = re.search(r"ExecBlock\s+(\S+)", words)
                if m:
                    uid[o] = m.group(1)
        finally:
            tb.close()
    return [{"observation": int(o), "start": start.get(o), "execblock": uid.get(o)} for o in observations]


def _solution_counts(table) -> Dict[Tuple[int, int], Tuple[int, bool, int]]:
    """Per (observation, spw label) of a gain table: (the number of unflagged solutions, rows x polarizations;
    gaincal measured an SNR; the number of rows).

    Rows of antennas without data are flagged with SNR 0; a solution that gaincal rejected keeps its SNR.
    """
    tb = casatools.table()
    tb.open(str(table))
    try:
        n = tb.nrows()
        if not n:
            return {}
        good = (~np.asarray(tb.getcol("FLAG"), bool)).reshape(-1, n).sum(axis=0)
        obs = np.asarray(tb.getcol("OBSERVATION_ID"))
        spw = np.asarray(tb.getcol("SPECTRAL_WINDOW_ID"))
        snr = (np.nan_to_num(np.asarray(tb.getcol("SNR"), float)).reshape(-1, n) > 0).any(axis=0)
    finally:
        tb.close()
    out = {}
    for o, w in sorted(set(zip(obs.tolist(), spw.tolist()))):
        m = (obs == o) & (spw == w)
        out[int(o), int(w)] = (int(good[m].sum()), bool(snr[m].any()), int(m.sum()))
    return out


def _remove_observation(table, observation: int, spws) -> None:
    """Remove the rows of one observation with the spw labels ``spws`` from a gain table."""
    tb = casatools.table()
    tb.open(str(table), nomodify=False)
    try:
        rows = (np.asarray(tb.getcol("OBSERVATION_ID")) == observation) & np.isin(
            np.asarray(tb.getcol("SPECTRAL_WINDOW_ID")), list(spws))
        tb.removerows([int(i) for i in np.flatnonzero(rows)])
        tb.flush()
    finally:
        tb.close()


def _replace_table(table: str, new: str, folder: str) -> None:
    """Put the table ``new`` in the place of ``table`` by two renames; the old one goes to ``folder``.

    All three are on one file system. A table still open elsewhere can be renamed but not always removed, so nothing
    is removed before the new table is in place. When a rename fails or is interrupted, the old table is put back; if
    that fails too, it stays in ``folder`` (``replaced``). A failed rename raises :class:`TableReplaceError`, whatever
    its errno.
    """
    aside = os.path.join(folder, "replaced")
    try:
        os.rename(table, aside)
        os.rename(new, table)
    except BaseException as e:
        where = table
        if os.path.exists(aside):
            try:
                if os.path.exists(table):
                    os.rename(table, new)
                os.rename(aside, table)
            except OSError:
                where = aside
        text = f"the gain table {table} could not be replaced; the original table is {where}"
        if isinstance(e, OSError):
            raise TableReplaceError(e.errno, f"{text} ({e})") from e
        if where != table:
            warnings.warn(f"[AJISAI] {text}")
        raise


def gaincal_every_observation(run=None, record: Optional[Dict[str, Any]] = None, **kwargs) -> Dict[str, Any]:
    """gaincal in one call; an observation whose solutions that call lost is solved once more on its own.

    gaincal refers every solution of a spw number to one reference antenna. When the next observation with that
    number shares no antenna with the previous one (12 m and 7 m arrays at the same fixed frequencies, or two 12 m
    configurations with other antennas), CASA flags all its solutions without a warning. The same call restricted to
    one observation chooses a substitute there.

    The first call is gaincal with ``kwargs`` as given. An observation has lost solutions when a spw number of its rows
    has a measured SNR and no unflagged solution. When the call solved several observations, each such observation is
    solved again: in a copy of the table its rows are replaced by those of the same call with ``observation`` set to
    it. The copy is taken when it has more solutions of the lost kind and nowhere fewer: for every pair (observation,
    spw), or for every observation when ``combine`` contains spw, the number of unflagged solutions (rows x
    polarizations) does not fall, and at least one pair (observation) that had lost solutions has more. Otherwise (for
    example when only the SNR is too low) the rows of the first call stay. The rows of all other observations are those
    of the first call in every case. At most three tables exist at a time: the first, the best so far and the one
    being tried.

    Parameters
    ----------
    run : callable, optional
        Called as ``run(**kwargs)`` in place of ``casatasks.gaincal`` (a caller with its own task wrapper).
    record : dict, optional
        Filled in place and returned. ``recovered`` is set as soon as the table is replaced, so the caller knows
        which calls made the table also when an exception follows.
    **kwargs
        The arguments of gaincal; ``vis`` and ``caltable`` are needed. With ``append=True`` only the pairs
        (observation, spw) that the table does not hold yet are checked and replaced (gaincal sorts the rows of the
        whole table, so the rows of a call have no place of their own). A call that adds rows to a pair the table
        already holds is not checked: no observation is solved again, and ``reason`` says so.

    Returns
    -------
    dict
        ``table`` ("one call", or "per observation" when the rows of at least one observation come from a call of its
        own), ``calls`` (the number of gaincal calls: 1 + the observations solved again), ``recovered`` (what has
        solutions now, or more of them, through a call of its own) and ``without_solution`` (lists of
        ``{"observation", "spw"}``; ``spw`` None when spws are combined), ``observations_without_solution`` (number,
        UTC start and ExecBlock uid of each observation with no solution in this call) and ``reason``. An observation
        whose data are all flagged has no row in the table of the first call and is not listed. Recovered and missing
        observations give a warning.

    Exceptions of the first call are raised. When a repeated call fails, the rows of the first call stay and the
    failure is in ``reason``; a failure of the disk is raised, and so is a table that cannot be replaced
    (:class:`TableReplaceError`).
    """
    def call(**kw):
        return casatasks.gaincal(**kw) if run is None else run(**kw)

    vis, table = str(kwargs["vis"]), str(kwargs["caltable"])
    combined = "spw" in [x.strip().lower() for x in str(kwargs.get("combine", "")).split(",")]
    rec: Dict[str, Any] = {} if record is None else record
    rec.update(table="one call", calls=0, recovered=[], without_solution=[], observations_without_solution=[],
               reason="every observation has a solution")

    def key(o, w):      # the label of a combined solution can differ between the calls
        return (o, None) if combined else (o, w)

    def totals(counts):
        out: Dict[Tuple[int, Optional[int]], int] = {}
        for k, (n, _, _) in counts.items():
            out[key(*k)] = out.get(key(*k), 0) + n
        return out

    def listed(pairs):
        return [{"observation": o, "spw": w} for o, w in sorted(pairs, key=lambda x: (x[0], x[1] or 0))]

    def named(pairs):
        return ", ".join(f"observation {o} spw {w}" for o, w in sorted(pairs))

    before = ({k: rows for k, (_, _, rows) in _solution_counts(table).items()}
              if kwargs.get("append", False) and os.path.exists(table) else {})

    def counted(path):
        """The counts of the pairs that only this call solved; the older pairs whose rows it changed."""
        found = _solution_counts(path)
        return ({k: v for k, v in found.items() if k not in before},
                {k for k, rows in before.items() if k not in found or found[k][2] != rows})

    rec["calls"] = 1
    call(**kwargs)
    if not os.path.exists(table):
        rec["reason"] = "gaincal wrote no table"
        return rec
    counts, mixed = counted(table)
    unknown = {o for o, _ in mixed}
    now = totals({k: v for k, v in counts.items() if not (combined and k[0] in unknown)})
    lost = {k for k, (n, measured, _) in counts.items() if measured and not n}
    if min(now.values(), default=1) == 0:
        rec["reason"] = "no solution above the limits of this solve"
    if mixed:
        rec["reason"] = ("not checked: this call also wrote solutions of pairs that the table held before "
                         f"({named(mixed)}), so its rows cannot be told from the older ones and no observation is "
                         "solved on its own")
        lost = set()
    several = len({o for o, _ in counts}) > 1
    folder = tempfile.mkdtemp(prefix=".gaincal_", dir=str(Path(table).parent)) if lost and several else None
    current, gained, installed, failed = table, set(), False, {}
    n_deleted = len(_DELETIONS)
    try:
        for o in sorted({o for o, _ in lost}) if folder else ():
            attempt = os.path.join(folder, str(o), Path(table).name)
            try:
                shutil.copytree(current, attempt)
                _remove_observation(attempt, o, [w for x, w in counts if x == o])
                rec["calls"] += 1
                call(**dict(kwargs, caltable=attempt, observation=str(o), append=True))
                own, moved = counted(attempt)
            except Exception as e:
                if is_io_failure(e):
                    raise
                failed[o] = f"observation {o}: {type(e).__name__}: {e}"
            else:
                then = totals(own)
                more = {key(*k) for k in lost if k[0] == o and then.get(key(*k), 0) > now[key(*k)]}
                if moved:
                    failed[o] = ("its solutions came under a spw number that the table held before this call "
                                 f"({named(moved)})")
                elif more and all(then.get(k, 0) >= n for k, n in now.items()):
                    current, attempt, now = attempt, current, {**now, **then}
                    gained |= more
            if attempt != table:        # rejected, or no longer the best
                _safe_rmtree_path(attempt)
        reasons = []
        if gained:
            reasons.append("one call for all observations left an observation without its solutions")
        if failed:
            reasons.append("solving on its own failed, so the rows of the one call stay ("
                           + "; ".join(failed.values()) + ")")
        kept = sorted({o for o, _ in lost} - {o for o, _ in gained} - set(failed)) if folder else []
        if kept:
            reasons.append("solving on its own recovers no solution, or loses one, so the rows of the one call "
                           "stay: observation " + ", ".join(map(str, kept)))
        without = {k for k, n in now.items() if n == 0}
        none = {o for o, _ in without} - {o for (o, _), n in now.items() if n} - unknown
        # read before the table is replaced: whatever fails until then leaves the table of the first call
        names = {d["observation"]: d for d in _observation_labels(vis, sorted({o for o, _ in without | gained}))}
        rec.update(without_solution=listed(without), observations_without_solution=[names[o] for o in sorted(none)],
                   reason="; ".join(reasons) or rec["reason"])
        if gained:
            size = _path_bytes(Path(table))
            _replace_table(table, current, folder)
            installed = True
            rec.update(table="per observation", recovered=listed(gained))
    finally:
        # the folder can hold the only copy of the original table
        if folder and os.path.exists(table) and (installed or not os.path.exists(os.path.join(folder, "replaced"))):
            _safe_rmtree_path(folder)
            del _DELETIONS[n_deleted:]          # made and removed here; the table that was replaced is recorded below
            if os.path.exists(folder):
                warnings.warn(f"[AJISAI] could not remove the working folder {folder}")
            elif installed:
                _DELETIONS.append({"path": str(Path(table).resolve()), "bytes": size,
                                   "reason": "gain table of one call, replaced by the one with an observation solved "
                                             "on its own"})
    _warn_observations(table, rec, names)
    return rec


def _warn_observations(table, rec, names) -> None:
    """Name the observations that needed a solve of their own and those left without a solution. ``names``: the
    observations by number (:func:`_observation_labels`)."""
    def text(pairs):
        spws: Dict[int, List[int]] = {}
        for p in pairs:
            spws.setdefault(p["observation"], [])
            if p["spw"] is not None:
                spws[p["observation"]].append(p["spw"])
        out = []
        for o in sorted(spws):
            d = names[o]
            more = [x for x in (d["execblock"], d["start"], "spw " + ",".join(map(str, spws[o])) if spws[o] else None)
                    if x]
            out.append(f"observation {o}" + (f" ({', '.join(more)})" if more else ""))
        return "; ".join(out)

    name = Path(table).name
    if rec["recovered"]:
        warnings.warn(f"[AJISAI] {name}: one gaincal call for all observations lost the solutions of "
                      f"{text(rec['recovered'])}; they come from a call of their own")
    if rec["without_solution"]:
        warnings.warn(f"[AJISAI] {name}: gaincal kept no solution of {text(rec['without_solution'])}")


#: Main-table rows read at once from the ID columns.
_ID_BLOCK = 5_000_000


def _data_pairs(vis, field_id=None) -> set:
    """The pairs (observation, spw) with rows in the main table of an MS (of one field; None or "" for all)."""
    tb = casatools.table()
    tb.open(os.path.join(str(vis), "DATA_DESCRIPTION"))
    try:
        spw_of = np.asarray(tb.getcol("SPECTRAL_WINDOW_ID"), int)
    finally:
        tb.close()
    out: set = set()
    tb.open(str(vis))
    try:
        n = tb.nrows()
        for start in range(0, n, _ID_BLOCK):
            m = min(_ID_BLOCK, n - start)
            obs = np.asarray(tb.getcol("OBSERVATION_ID", start, m), np.int64)
            ddid = np.asarray(tb.getcol("DATA_DESC_ID", start, m), np.int64)
            if field_id not in (None, ""):
                keep = np.asarray(tb.getcol("FIELD_ID", start, m)) == int(field_id)
                obs, ddid = obs[keep], ddid[keep]
            for x in np.unique(obs * spw_of.size + ddid):
                out.add((int(x) // spw_of.size, int(spw_of[int(x) % spw_of.size])))
    finally:
        tb.close()
    return out


def _baseline_sets(vis, field_id, pairs) -> Tuple[Dict[Tuple[int, int], set], Dict[Tuple[int, int], set]]:
    """Per pair (observation, spw) the baselines (antenna 1 < antenna 2) with an unflagged sample of positive
    weight: that of WEIGHT_SPECTRUM where its cell is defined, else of WEIGHT, as in the visibility summary. First
    those with such a sample in any correlation, then those with one in a parallel hand, from which gaincal solves."""
    out: Dict[Tuple[int, int], set] = {p: set() for p in pairs}
    parallel: Dict[Tuple[int, int], set] = {p: set() for p in pairs}
    tb = casatools.table()
    tb.open(os.path.join(str(vis), "DATA_DESCRIPTION"))
    try:
        spw_of = np.asarray(tb.getcol("SPECTRAL_WINDOW_ID"), int)
        pol_of = np.asarray(tb.getcol("POLARIZATION_ID"), int)
    finally:
        tb.close()
    tb.open(os.path.join(str(vis), "POLARIZATION"))
    try:
        hands = {int(p): np.isin(np.asarray(tb.getcell("CORR_TYPE", int(p))).ravel(), _solint.PARALLEL_HANDS)
                 for p in np.unique(pol_of)}
    finally:
        tb.close()
    tb.open(str(vis))
    try:
        for o, w, d in sorted((o, w, int(d)) for o, w in out for d in np.flatnonzero(spw_of == w)):
            where = f"OBSERVATION_ID=={o} && DATA_DESC_ID=={d} && ANTENNA1!=ANTENNA2 && !FLAG_ROW"
            where += "" if field_id in (None, "") else f" && FIELD_ID=={int(field_id)}"
            for query, column in weight_column_queries(tb.colnames(), where):
                sel = tb.query(query)
                try:
                    for start, n in _row_blocks([sel], ["FLAG", column]):
                        weight = np.asarray(sel.getcol(column, start, n), float)
                        if weight.ndim == 2:                                             # (polarization, row)
                            weight = weight[:, None, :]
                        use = ~np.asarray(sel.getcol("FLAG", start, n), bool)
                        use = (use & np.isfinite(weight) & (weight > 0)).any(axis=1)     # (polarization, row)
                        a1, a2 = (np.asarray(sel.getcol(c, start, n)) for c in ("ANTENNA1", "ANTENNA2"))
                        for sets, rows in ((out, use.any(axis=0)), (parallel, use[hands[int(pol_of[d])]].any(axis=0))):
                            sets[o, w].update(zip(np.minimum(a1, a2)[rows].tolist(), np.maximum(a1, a2)[rows].tolist()))
                finally:
                    sel.close()
    finally:
        tb.close()
    return out, parallel


def _solvable(baselines, minblperant: int) -> bool:
    """True when some antennas keep ``minblperant`` baselines among themselves. Pure."""
    left = set(baselines)
    while left:
        count: Dict[int, int] = {}
        for pair in left:
            for a in pair:
                count[a] = count.get(a, 0) + 1
        few = {a for a, n in count.items() if n < minblperant}
        if not few:
            return True
        left = {p for p in left if not few & set(p)}
    return False


def _missing_solutions(vis, tables: Sequence[str], serves: Callable[[int, int], Any], group: Callable,
                       field_id, minblperant: int) -> Dict[Tuple[int, int], bool]:
    """The pairs (observation, spw) with usable data for which a gain table holds no row at all. applycal gives an
    observation without any row the solutions of another one with the same spw number and antennas, with every
    interpolation, and with "linear" also a single spw without rows.

    Parameters
    ----------
    vis
        The MS whose rows, flags and weights say which data are usable (the source of a working copy).
    tables
        The tables applied together; each must hold rows for a pair.
    serves
        ``serves(observation, spw)``: the spw labels whose rows are the solutions of these data; None for any label.
    group
        ``group(spw)``: spws with one value are solved together.

    Returns
    -------
    dict
        Pair -> whether the parallel hands of its data have baselines enough for a solution (``minblperant``). A row that is flagged counts
        as a row, and data that are all flagged or have no weight are not listed. Only ID columns are read when every
        pair has rows.
    """
    pairs = _data_pairs(vis, field_id)
    without: set = set()
    for table in tables:
        labels = AJISAI._caltable_spw_labels(str(table))
        for o, w in pairs:
            have, want = set(labels.get(o, ())), serves(o, w)
            if not (have if want is None else have & set(want)):
                without.add((o, w))
    if not without:
        return {}
    baselines, parallel = _baseline_sets(vis, field_id, without)
    together: Dict[Tuple[int, Any], set] = {}
    for (o, w), b in parallel.items():
        together.setdefault((o, group(w)), set()).update(b)
    return {(o, w): _solvable(together[o, group(w)], minblperant)
            for (o, w), b in sorted(baselines.items()) if b}


def _missing_record(vis, missing: Dict[Tuple[int, int], bool], solves: int = 1) -> List[Dict[str, Any]]:
    """``missing_observations`` of a stage: per observation its spws without rows, start, ExecBlock and reason."""
    out = []
    for d in _observation_labels(vis, sorted({o for o, _ in missing})):
        spws = sorted(w for o, w in missing if o == d["observation"])
        if any(missing[d["observation"], w] for w in spws):
            why = "no row of the table belongs to these data" + (f" after {solves} solves" if solves > 1 else "")
        else:
            why = "too few baselines for a solution"
        out.append({"observation": d["observation"], "spws": spws, "start": d["start"], "execblock": d["execblock"],
                    "reason": why})
    return out


def _warn_missing(what: str, record: List[Dict[str, Any]]) -> None:
    """One warning for all data of a stage that keep the previous stage's correction."""
    text = "; ".join(f"observation {r['observation']} ("
                     + ", ".join([x for x in (r["execblock"], r["start"]) if x]
                                 + ["spw " + ",".join(map(str, r["spws"]))]) + f"): {r['reason']}" for r in record)
    warnings.warn(f"[AJISAI] {what}: the gain table has no solution of {text}. These data are left as they were")


def _prepare_corrected(vis, field, leave):
    """Seed an existing scratch column from DATA before a partial applycal.

    split reads CORRECTED_DATA for *all* rows. Unselected fields and missing
    observations must keep this stage's input, even on a copy with old scratch data.
    An absent column is initialised by applycal itself.
    """
    if field in (None, "") and not leave:
        return
    tb = casatools.table()
    tb.open(str(vis), nomodify=False)
    try:
        if "CORRECTED_DATA" in tb.colnames():
            for start, n in _row_blocks([tb], ["DATA"]):
                tb.putcol("CORRECTED_DATA", tb.getcol("DATA", start, n), start, n)
    finally:
        tb.close()


def _applycal_selections(vis, observations=None, leave=(), field=None) -> List[Tuple[Dict[str, str], Optional[int]]]:
    """The applycal calls of one stage: (selection arguments, observation or None for all).

    ``observations``: one call per observation listed, or None when one spwmap serves all. ``leave``: pairs
    (observation, spw) that must not be corrected; then every call names its observation, and its spws where some of
    that observation's are left out."""
    if not leave:
        if observations is None:
            return [({}, None)]
        return [({"observation": str(int(o))}, int(o)) for o in sorted(observations)]
    pairs, leave = _data_pairs(vis, field), set(leave)
    out: List[Tuple[Dict[str, str], Optional[int]]] = []
    for o in sorted({o for o, _ in pairs}):
        if observations is not None and o not in {int(x) for x in observations}:
            continue
        spws = sorted(w for x, w in pairs if x == o)
        apply = [w for w in spws if (o, w) not in leave]
        if apply:
            chosen = {"observation": str(o)}
            if apply != spws:
                chosen["spw"] = ",".join(map(str, apply))
            out.append((chosen, o))
    return out


def _make_amplitude_skeleton(recv, table, fid, combine, gc, expected, reference):
    """Keep the CASA solve mode and the correction written to this table together."""
    spec = {"path": table, "kind": "antenna_amplitude", "calmode_solved": "ap",
            "applied": "amplitude only", "gaintype": "T", "solint": "inf", "combine": combine}
    solve = gaincal_every_observation(
        vis=str(recv), caltable=table, field="" if fid is None else str(fid), spw="", selectdata=True,
        solint=spec["solint"], combine=combine, refant=reference["gaincal_refant"], minblperant=int(gc.minblperant),
        minsnr=0.0, gaintype=spec["gaintype"], calmode=spec["calmode_solved"], solnorm=False, append=False)
    _audit_amplitude_skeleton(spec, expected, reference)
    reference["casa_references"]["solves"] = [solve]
    return spec


def _audit_amplitude_skeleton(spec, expected, reference):
    table = spec["path"]
    _require_antenna_rows(expected, table)
    tb = casatools.table()
    tb.open(str(table))
    try:
        audit = _solint.casa_references(tb, expected[0], reference["refant_id"],
                                        calmode=spec["calmode_solved"], applied=spec["applied"])
        reference["casa_references"] = dict(audit, calmode_solved=spec["calmode_solved"], applied=spec["applied"])
    finally:
        tb.close()


def write_amplitude_caltable(table, state, sol: Dict[str, Any], int_time: Dict[int, float],
                             history=None, gaps: bool = False) -> Dict[str, Any]:
    """Write an amplitude solution into the gaincal skeleton ``table`` and check it.

    ``table``: the skeleton gaincal made with the solution's solint and combine (calmode 'ap', gaintype 'T', minsnr
    0); ``sol``: ``ampstage.solve_amplitudes`` on the summary ``state`` of the same data. Each row is matched to its
    unit (``mlphase.match_rows``); ``ampstage.table_columns`` gives CPARAM (the applied amplitude, phase 0), FLAG (not
    applied), SNR (predicted) and PARAMERR; the columns are read back and checked (``ampstage.write_checks``); ``pass``
    False means the table must not be applied. ``gaps``: as in :func:`write_ml_caltable`. A direct edit of a table AJISAI just wrote, recorded.
    """
    tb = casatools.table()
    tb.open(str(table), nomodify=False)
    try:
        if tb.nrows() == 0:
            return {"pass": False, "table": str(table), "reason": "the gaincal skeleton has no row"}
        t = tb.getcol("TIME")
        obs = tb.getcol("OBSERVATION_ID")
        spw = tb.getcol("SPECTRAL_WINDOW_ID")
        ant = tb.getcol("ANTENNA1")
        shape = tb.getcol("CPARAM").shape
        j, ok, _ = _mlphase.match_rows(sol["units"], int_time, t, obs, spw, ant, state.n_ant,
                                       spws_of_unit=_mlphase.unit_spws(state, sol["units"]),
                                       coverage=_mlphase.unit_coverage(state, sol["units"])[:2])
        cols = _ampstage.table_columns(j, ok, ant, sol["amplitude"], sol["good"], sol["valid"], sol["snr"], shape)
        if history is not None:
            history.snapshot("other", lambda: ~cols["solution"])
            history.snapshot("g1", lambda: ~cols["solution"] | sol["gated_snr"][np.where(ok, j, 0), ant])
            history.snapshot("other", cols["FLAG"])
        for c in ("CPARAM", "FLAG", "SNR", "PARAMERR"):
            tb.putcol(c, cols[c])
    finally:
        tb.close()
    tb.open(str(table))
    try:
        cp2 = tb.getcol("CPARAM")
        fl2 = tb.getcol("FLAG")
    finally:
        tb.close()
    chk = _ampstage.write_checks(j, ok, ant, cp2, fl2, sol["amplitude"], sol["good"], sol["valid"], cols["FLAG"],
                                 left=_mlphase.units_of_missing_groups(sol["units"], j, ok) if gaps else None)
    chk.update({"table": str(table), "n_unflagged_rows": int((~fl2).any(axis=(0, 1)).sum())})
    return chk


def _amplitude_spwmap(caltable, state, mode: str, history=None) -> Optional[Dict[str, Any]]:
    """applycal spwmap of a combined-spw amplitude table, from the labels gaincal wrote.
    It uses the phase-table mapping rule without the 'linearPD' reference frequencies. An
    observation with several labels is relabelled to its lowest (a recorded edit). None for a per-spw table
    (identity)."""
    if _solint.spw_mode(mode) == "spw":
        return None
    labels = AJISAI._caltable_spw_labels(str(caltable))
    spws = {int(o): sorted(int(x) for x in np.unique(state.spw[state.obs == o])) for o in np.unique(state.obs)}
    nspw = max([int(state.spw.max()) + 1] + [max(v) + 1 for v in labels.values() if v])
    rec = _solint.spwmap_from_labels(labels, spws, nspw)
    rec["labels_by_observation"] = {str(o): list(v) for o, v in sorted(labels.items())}
    if rec["relabel"]:
        rec["relabelled_rows"] = AJISAI._relabel_caltable_spws(str(caltable), rec["relabel"], history)
    return rec


def _amplitude_combine(vis, field_id: Optional[int], combine: str) -> str:
    """The gaincal ``combine`` of an amplitude table: the candidate's, with 'field' added when the selection holds rows
    of more than one field (a mosaic's pointings), as the phase stages do (:meth:`AJISAI._combine_for_fields`). gaincal never combines fields by itself: on a mosaic observed one pointing per scan the skeleton of the EB
    candidate has one row per scan instead of one per EB, which is not the solution AJISAI solved for."""
    if field_id is not None or _fields_with_rows(vis) <= 1:
        return combine
    parts = [x.strip() for x in str(combine or "").split(",") if x.strip()]
    if "field" not in parts:
        parts.append("field")
    return ",".join(parts)


def _fields_with_rows(vis) -> int:
    """The number of distinct FIELD_IDs in the main table of ``vis``."""
    tb = casatools.table()
    tb.open(str(vis))
    try:
        return int(np.unique(tb.getcol("FIELD_ID")).size)
    finally:
        tb.close()


def _apply_amplitude_table(vis, table, spwmap_rec: Optional[Dict[str, Any]], leave=(), field=None) -> Dict[str, Any]:
    """applycal of the amplitude table on the receiving copy: calonly, calwt False, 'linearperobs'; one applycal per
    observation when no single spwmap serves every observation. ``leave``: pairs (observation, spw) without rows in
    the table, not selected (see :meth:`AJISAI._applycal`). Returns the spwmap(s) applied."""
    _prepare_corrected(vis, field, leave)
    kw = dict(vis=str(vis), gaintable=[str(table)], interp=[AMP_APPLYCAL_INTERP], calwt=[False],
              applymode="calonly", field="" if field is None else str(field))
    po = None if spwmap_rec is None else {int(o): [int(x) for x in m]
                                          for o, m in sorted(spwmap_rec["per_observation"].items())}
    single = spwmap_rec is None or spwmap_rec.get("global") is not None
    one = [] if spwmap_rec is None or not single else [int(x) for x in spwmap_rec["global"]]
    for chosen, o in _applycal_selections(vis, None if single else po, leave, field):
        m = one if single else po[o]
        casatasks.applycal(spwmap=[m] if m else [], **chosen, **kw)
    return {"spwmap": one if single else None,
            "spwmap_per_observation": None if po is None else {str(o): m for o, m in po.items()}}


def _save_summary(path: str, vs, s_map: Dict[int, Dict[str, Any]]) -> None:
    """The summary before the stage, for the closure check after the remake (:func:`amplitude_closure_after`)."""
    uv = vs.uvdist_m if vs.uvdist_m is not None else np.zeros(vs.n_rows)
    spw_ids = np.array(sorted(int(k) for k in s_map), dtype=np.int64)
    np.savez(str(path), time=vs.time, obs=vs.obs, scan=vs.scan, spw=vs.spw, a1=vs.a1, a2=vs.a2, y=vs.y, P=vs.P,
             uvdist_m=uv, antenna_names=np.array(list(vs.antenna_names), dtype=str), s_spw=spw_ids,
             s_val=np.array([float(s_map[int(k)]["s"]) for k in spw_ids], dtype=float))


def _load_summary(path: str):
    with np.load(str(path), allow_pickle=False) as d:
        vs = _solint.VisSummary(time=d["time"], obs=d["obs"], scan=d["scan"], spw=d["spw"], a1=d["a1"], a2=d["a2"],
                                y=d["y"], P=d["P"], antenna_names=[str(x) for x in d["antenna_names"]],
                                uvdist_m=d["uvdist_m"])
        s_map = {int(k): {"s": float(v)} for k, v in zip(d["s_spw"], d["s_val"])}
    return vs, s_map


def _amplitude_reference(vis, names, refant, refant_id, field=None):
    """Resolve only an external request. An inherited row must agree with its label."""
    if refant_id is None and isinstance(refant, (int, np.integer)):
        refant_id, refant = int(refant), None
    if refant_id is None and refant:
        matches = [a for a, name in enumerate(names) if name == refant]
        if not matches:
            raise ValueError(f"unknown reference antenna {refant!r}")
        if len(matches) > 1:
            info = select_refant(str(vis), strategy="manual", manual=refant, field=field)
            refant_id = info["refant_id"]
            reason = info["reason"]
        else:
            refant_id = matches[0]
            reason = "unique manual name"
    else:
        reason = "specified row" if refant_id is not None else "CASA default"
    if refant_id is not None:
        if not 0 <= refant_id < len(names) or (refant and names[refant_id] != refant):
            raise ValueError("amplitude reference row differs from selected antenna")
        refant = names[refant_id]
    return {"refant": refant, "refant_id": refant_id, "reason": reason,
            "gaincal_refant": _solint.gaincal_refant(refant, refant_id, names)}


@_keeps_inputs("the amplitude stage", _amp_own_files, "vis", "model_images", "mask")
def selfcal_amplitude(
    vis: str,
    *,
    model_images: Sequence[str],
    results_dir: str,
    nterms: int = 1,
    reffreq_hz: Optional[float] = None,
    field: Optional[str] = None,
    refant: Optional[Union[str, int]] = None,
    refant_id: Optional[int] = None,
    peak_snr: Optional[float] = None,
    eb_weights: Optional[Dict[int, float]] = None,
    excluded: Optional[Dict[int, str]] = None,
    eb_names: Optional[Dict[int, str]] = None,
    depth_rule_met: Optional[bool] = None,
    mask_growth_stopped: Optional[bool] = None,
    mask: Optional[str] = None,
    acceptance: str = "heldout",
    gaincal: Optional[GainCalConfig] = None,
    verbose: bool = False,
    gridder: str = "standard",
    cell=None,
    imsize: Optional[Sequence[int]] = None,
    phasecenter: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate, and when it passes apply, one amplitude self-calibration stage on a copy of ``vis``.

    The amplitude stage of ``SelfcalSchedule(amplitude="conditional")``, exposed for a calling pipeline that
    makes its own final image. ``vis`` (the final product, DATA only) is only read. Under ``results_dir``
    (file names in :data:`AMP_FILES`): a receiving copy gets the final model (:func:`predict_model_column`) and
    is reduced once; sigma_a and snr_eb per EB are measured from the even and odd integrations; precondition 2
    (the peak SNR above the combined coherent limit, and an EB with sigma_a x snr_eb > 2), the closure tests
    E1-E3, the held-out test G2a over the candidates (:func:`ajisai.ampstage.evaluate_stage`) and the
    short-baseline flux test G3 with the model held fixed (:func:`ajisai.ampstage.g3_stage`) decide the stage.
    When the stage is applied: a gaincal skeleton (calmode 'ap', gaintype 'T', solint 'inf', the chosen
    candidate's combine, with 'field' when the data hold several fields, minsnr 0) on the receiving copy, the
    normalised amplitudes written into it with phase 0 (:func:`write_amplitude_caltable`), applycal (calonly,
    calwt False, 'linearperobs', the label spwmap) and split of CORRECTED into the stage MS (DATA only); the
    receiving copy is removed either way. Remaking the final image and the checks after it
    (:func:`amplitude_closure_after`) are the caller's.

    Parameters
    ----------
    vis : str
        The self-calibrated product (DATA only; only read).
    model_images : list or tuple
        The final model, one image path (str) per Taylor term.
    results_dir : str
        Directory of the stage's files (created if needed).
    nterms : int, optional
        Number of Taylor terms of ``model_images`` (default 1).
    reffreq_hz : float, optional
        Taylor reference frequency of the model in Hz.
    field : str, optional
        Field ID or name; None selects every field (e.g. every pointing of a mosaic).
    refant, refant_id : str or int, optional
        Reference antenna of the amplitude solve, by name (or row) and by ANTENNA row; when both are given
        they must name the same antenna. Neither: CASA's default.
    peak_snr : float, optional
        Peak SNR of the final image, compared with the combined coherent limit (precondition 2).
    eb_weights : dict, optional
        ``{observation_id: w_k}`` weights of the combined limit; default: AJISAI's own weight fractions.
    excluded : dict, optional
        ``{observation_id: reason}`` execution blocks the caller excludes from the E2 test.
    eb_names : dict, optional
        ``{observation_id: name}`` labels of the per-EB records (default: the observation ID as a string).
    depth_rule_met, mask_growth_stopped : bool, optional
        Precondition 1, the caller's: recorded, and False stops the stage (``"not_attempted"``).
    mask : str, optional
        Recorded only.
    acceptance : str, optional
        ``"heldout"`` (default) or ``"same_data_snr"`` (evaluation only: the chosen candidate is applied when
        it has a solution even if the held-out test says reject, and the caller accepts it by the image S/N
        of the remade final image; the held-out decision is recorded).
    gaincal : GainCalConfig, optional
        Only ``minblperant`` is used (default ``GainCalConfig()``).
    verbose : bool, optional
        Print the decision.
    gridder, cell, imsize, phasecenter : optional
        Model prediction: ``ft`` for the standard ``gridder``; tclean with this gridder and image geometry
        for any other (e.g. a mosaic).

    Returns
    -------
    dict
        ``record`` (the stage record, as stored at ``selfcal.amplitude_stage`` of a full run;
        ``record["decision"] == "apply"`` means the stage MS is ready for the caller's checks after the
        remake), ``stage_ms`` and ``table`` (paths or None), ``applycal`` (the arguments the table was applied
        with, or None), ``engine`` (sigma_a records, precondition 2, the full stage record, the write check,
        the acceptance mode) and ``files`` (the paths of :data:`AMP_FILES`).

    Raises
    ------
    ValueError
        An unknown ``acceptance``, an unknown reference antenna, or ``refant`` and ``refant_id`` that differ.
    RuntimeError
        CASA is not available, or the predicted model column fails its check.
    """
    _require_casa()
    if acceptance not in _solint.ACCEPTANCE_MODES:
        raise ValueError(f"acceptance must be one of {_solint.ACCEPTANCE_MODES}; got {acceptance!r}")
    gc = gaincal if gaincal is not None else GainCalConfig()
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {k: str(out_dir / v) for k, v in AMP_FILES.items()}
    for k in ("receiving", "table", "stage_ms"):
        _remove_before_write(paths[k])
    names = {int(k): str(v) for k, v in (eb_names or {}).items()}
    excl = {int(k): str(v) for k, v in (excluded or {}).items()}
    pre: Dict[str, Any] = {"depth_rule_met": depth_rule_met, "mask_growth_stopped": mask_growth_stopped,
                           "peak_snr": None if peak_snr is None else float(peak_snr), "dr_lim_coherent": None,
                           "dr_lim_incoherent": None, "limiting": "coherent"}
    products: Dict[str, Any] = {"ms_before": str(vis), "ms_after": None, "final_image_before": None,
                                "final_image_after": None}
    engine: Dict[str, Any] = {"mask": mask, "acceptance": {"mode": acceptance}, "rules": _ampstage.rules_record()}
    engine["selection"] = {"flag_reasons": [], "correction_reach": None}
    result: Dict[str, Any] = {"record": None, "stage_ms": None, "table": None, "applycal": None, "engine": engine,
                              "files": paths}

    def finish(decision: str, reason: str, rec=None, table=None, checks=None) -> Dict[str, Any]:
        if verbose:
            print(f"[AJISAI] amplitude stage: {decision} ({reason})")
        result["record"] = _ampstage.stage_record(decision, reason, pre, rec, table, checks, products)
        return result

    if depth_rule_met is False or mask_growth_stopped is False:
        return finish("not_attempted", (f"precondition 1: the final image does not meet the depth rule or the mask "
                                        f"still grew (depth_rule_met {depth_rule_met}, mask_growth_stopped "
                                        f"{mask_growth_stopped})"))
    fid = _field_id_for(str(vis), field)
    recv = paths["receiving"]
    try:
        expected = get_antenna_rows(str(vis))
        _copy_ms(vis, recv)
        _require_antenna_rows(expected, recv)
        engine["model"] = predict_model_column(recv, fid, model_images, nterms, reffreq_hz, gridder=gridder,
                                               cell=cell, imsize=imsize, phasecenter=phasecenter, workdir=out_dir)
        problems = model_column_problems(recv, fid)
        if problems:
            raise RuntimeError("[AJISAI] amplitude stage: model prediction check failed: " + "; ".join(problems))
        try:
            vs = read_vis_summary(recv, fid, band_halves=True)
        except RuntimeError as ex:      # a spw with one channel: no band halves (the even/odd split is used)
            if is_io_failure(ex):
                raise
            vs = read_vis_summary(recv, fid, band_halves=False)
        geom = _solint.geometry(vs)
        s_map = _solint.noise_scale(vs, geom)
        s_rows = _solint._s_rows(vs, s_map)
        reference = _amplitude_reference(recv, vs.antenna_names, refant, refant_id, field=fid)
        engine["reference"] = reference
        _save_summary(paths["before"], vs, s_map)
        scatter = _ampstage.even_odd_scatter(vs, geom, s_rows, gc.minblperant)
        weights = ({int(k): float(v) for k, v in eb_weights.items()} if eb_weights
                   else _ampstage.eb_weight_fractions(vs))
        pc = _ampstage.precondition_effect(scatter, _ampstage.antennas_per_observation(vs), weights, peak_snr)
        pre.update(dr_lim_coherent=pc["dr_lim_coherent"], dr_lim_incoherent=pc["dr_lim_incoherent"])
        engine.update({"precondition_2": pc, "eb_weights": {str(k): v for k, v in weights.items()},
                       "sigma_a": {names.get(int(o), str(int(o))): r for o, r in scatter.items()}})
        if not pc["pass"]:
            per = {names.get(int(o), str(int(o))): {
                "sigma_a": r.get("sigma_a"), "snr_eb": r.get("snr_eb"),
                "sigma_a_times_snr": r.get("sigma_a_times_snr"), "measurable": bool(r.get("significant")),
                "excluded": excl.get(int(o)), "dr_limit": pc["dr_limit_per_eb"].get(int(o)), "observation_id": int(o)}
                for o, r in scatter.items()}
            return finish("not_attempted", pc["reason"], {"per_eb": per})
        rec = _ampstage.evaluate_stage(vs, geom, excluded=excl, eb_names=names, minblperant=gc.minblperant,
                                       scatter=scatter, s_rows=s_rows)
        engine["stage"] = _ampstage.strip_internal(rec)
        if not rec["attempted"]:
            return finish("not_attempted", rec["reason"], rec)
        decision, reason = rec["decision"], rec["reason"]
        sol, ccand = rec["_"]["solution"], rec["_"]["candidate"]
        if acceptance == "same_data_snr":
            engine["acceptance"] = {"mode": "same_data_snr", "heldout_would_be": {"decision": decision,
                                                                                  "reason": reason},
                                    "note": ("evaluation-only: the chosen candidate is applied and "
                                             "the caller accepts it when the image S/N of the remade final image "
                                             "on the same data rises; the held-out test is recorded")}
            if decision != "apply" and sol is not None and bool(np.any(sol["good"])):
                decision = "apply"
                reason = (f"held-out acceptance off: the held-out test would have said {rec['decision']} "
                          f"({rec['reason']}); the chosen candidate is applied and judged by the image S/N")
        checks: Dict[str, Any] = {"closure_after": None}
        if decision == "apply":
            g3 = _ampstage.g3_stage(vs, sol, s_rows, names)
            checks["g3"] = g3
            if g3["exceeds"]:
                bad = [eb for eb, v in g3["per_eb"].items() if v["exceeds"]]
                decision = "reject"
                unknown = [eb for eb in bad if not g3["per_eb"][eb].get("evaluable", True)]
                moved = [eb for eb in bad if eb not in unknown]
                what = "; ".join(x for x in (
                    f"the short-baseline flux of {', '.join(moved)} moved by more than max(3 sigma, 1 %) with the "
                    f"model held fixed" if moved else "",
                    f"the short-baseline flux of {', '.join(unknown)} cannot be evaluated" if unknown else "") if x)
                reason = f"{reason}; but G3: {what}: not applied"
        table_rec = None
        if decision == "apply":
            table = paths["table"]
            combine = _amplitude_combine(recv, fid, ccand["gaincal"]["combine"])
            try:
                spec = _make_amplitude_skeleton(recv, table, fid, combine, gc, expected, reference)
                history = FlagHistory()
                chk = write_amplitude_caltable(table, vs, sol, geom.int_time, history, gaps=True)
            except Exception as ex:  # noqa: BLE001 -- no table is no stage; a full or read-only disk is an error
                if is_io_failure(ex):
                    raise
                chk = {"pass": False, "table": table, "reason": f"{type(ex).__name__}: {ex}"}
            engine["write_check"] = chk
            if not chk["pass"]:
                decision = "reject"
                reason = f"{reason}; but the written table failed its checks ({chk}): not applied"
            else:
                maps = _amplitude_spwmap(table, vs, ccand["mode"], history)
                combined = _solint.spw_mode(ccand["mode"]) == "all"
                missing = _missing_solutions(str(vis), [table], lambda o, w: None if combined else [w],
                                             lambda w: "all" if combined else w, fid, gc.minblperant)
                if missing:
                    engine["selection"]["missing_observations"] = _missing_record(vis, missing)
                    _warn_missing("amplitude stage", engine["selection"]["missing_observations"])
                _stage_diagnostics(engine["selection"], recv, fid, [(table, maps)], AMP_APPLYCAL_INTERP,
                                   {table: history}, summary=vs)
                applied = _apply_amplitude_table(recv, table, maps, leave=missing, field=fid)
                _split_ms(vis=str(recv), outputvis=paths["stage_ms"], datacolumn="corrected")
                result.update({"stage_ms": paths["stage_ms"], "table": table})
                products["ms_after"] = paths["stage_ms"]
                table_rec = {**spec, "interp": AMP_APPLYCAL_INTERP,
                             "applymode": "calonly", "calwt": False, "spwmap": applied["spwmap"],
                             "spwmap_per_observation": applied["spwmap_per_observation"]}
                result["applycal"] = dict(table_rec, spwmap_record=maps)
        return finish(decision, reason, rec, table_rec, checks)
    finally:
        _safe_rmtree_path(recv, "receiving copy of the amplitude stage, removed after its split")


@_keeps_inputs("the closure check after the amplitude stage",
               lambda d: [os.path.join(d, AMP_FILES["after_receiving"])], "vis_after", "model_images")
def amplitude_closure_after(vis_after: str, *, results_dir: str, field: Optional[str] = None,
                            eb_names: Optional[Dict[int, str]] = None,
                            model_images: Optional[Sequence[str]] = None, nterms: int = 1,
                            reffreq_hz: Optional[float] = None, gridder: str = "standard", cell=None,
                            imsize: Optional[Sequence[int]] = None,
                            phasecenter: Optional[str] = None) -> Dict[str, Any]:
    """The closure check after the amplitude stage: E_cl with the remade model against E_cl before.

    ``vis_after`` is only read. Without ``model_images`` it must hold the remade final model in MODEL_DATA (the
    caller predicted it). With ``model_images`` a copy of ``vis_after`` under ``results_dir`` gets that model by
    :func:`predict_model_column` and is removed after the read. The summary before the stage is the one
    :func:`selfcal_amplitude` saved in ``results_dir``. The change is measured per EB by
    :func:`ajisai.ampstage.closure_change` (paired antenna jackknife; a rise beyond 3 sigma fails).

    Parameters
    ----------
    vis_after : str
        The stage's data (``stage_ms`` of :func:`selfcal_amplitude`).
    results_dir : str
        The ``results_dir`` of the :func:`selfcal_amplitude` call.
    field : str, optional
        Field ID or name; None selects every field.
    eb_names : dict, optional
        ``{observation_id: name}`` keys of ``per_eb`` (default: the observation ID as a string).
    model_images : list or tuple, optional
        The remade model's Taylor terms (image paths); None: use the MODEL_DATA of ``vis_after``.
    nterms : int, optional
        Number of Taylor terms of ``model_images`` (default 1).
    reffreq_hz : float, optional
        Taylor reference frequency of the model in Hz.
    gridder, cell, imsize, phasecenter : optional
        Model prediction: ``ft`` for the standard ``gridder``; tclean with this gridder and image geometry
        for any other.

    Returns
    -------
    dict
        ``per_eb`` (the closure change per EB, with ``observation_id``), ``pass`` (True when every EB
        passes), ``rule`` and ``model`` (the prediction record, or None).

    Raises
    ------
    RuntimeError
        CASA is not available, or the predicted model column fails its check.
    """
    _require_casa()
    before, s_map = _load_summary(str(Path(results_dir) / AMP_FILES["before"]))
    names = {int(k): str(v) for k, v in (eb_names or {}).items()}
    fid = _field_id_for(str(vis_after), field)
    model_rec = None
    if model_images:
        copy = str(Path(results_dir) / AMP_FILES["after_receiving"])
        _safe_rmtree_path(copy)
        try:
            _copy_ms(vis_after, copy)
            model_rec = predict_model_column(copy, fid, model_images, nterms, reffreq_hz, gridder=gridder,
                                             cell=cell, imsize=imsize, phasecenter=phasecenter,
                                             workdir=results_dir)
            problems = model_column_problems(copy, fid)
            if problems:
                raise RuntimeError("[AJISAI] amplitude closure check: model prediction check failed: "
                                   + "; ".join(problems))
            after = read_vis_summary(copy, fid, band_halves=False)
        finally:
            _safe_rmtree_path(copy, "copy of the stage's data with the remade model, removed after its read")
    else:
        after = read_vis_summary(str(vis_after), fid, band_halves=False)
    cc = _ampstage.closure_change(before, after, s_map=s_map)
    return {"per_eb": {names.get(int(o), str(int(o))): dict(r, observation_id=int(o)) for o, r in cc.items()},
            "pass": bool(all(r["pass"] for r in cc.values())),
            "rule": (f"E_cl with the remade model may not rise by more than {_ampstage.CLOSURE_AFTER_NSIGMA:g} sigma "
                     f"(paired antenna jackknife) over E_cl before the stage"),
            "model": model_rec}


#: The files of the line re-solve of the amplitude stage in its results directory (the receiving copy is removed).
AMP_LINE_FILES = {"receiving": "amplitude_line_receiving.ms", "table": "amplitude_line.acal"}


@_keeps_inputs("the amplitude line re-solve", lambda d: [os.path.join(d, v) for v in AMP_LINE_FILES.values()],
               "vis", "engine_table", "model_images")
def amplitude_resolve(vis: str, *, engine_table: str, candidate: str, model_images: Sequence[str], results_dir: str,
                      nterms: int = 1, reffreq_hz: Optional[float] = None, field: Optional[str] = None,
                      refant: Optional[Union[str, int]] = None, refant_id: Optional[int] = None,
                      eb_names: Optional[Dict[int, str]] = None,
                      gridder: str = "standard", cell=None, imsize: Optional[Sequence[int]] = None,
                      phasecenter: Optional[str] = None, gaincal: Optional[GainCalConfig] = None,
                      verbose: bool = False) -> Dict[str, Any]:
    """Re-solve the amplitude stage on line data. Copy the engine table's gate flags and solve and normalise only the values.

    ``vis``: the production self-cal data made again with every line cut-out flagged and the phase stages applied
    (the caller's; only read). Under ``results_dir`` a receiving copy gets ``model_images`` (the final model the stage
    was solved against; :func:`predict_model_column` with the product's ``gridder``, ``cell``, ``imsize`` and
    ``phasecenter``) and is reduced once; the units of the engine's chosen ``candidate`` ("EB", "scan", "EB_per_spw",
    :func:`ajisai.ampstage.amplitude_candidates`) are made on it, the rows of ``engine_table`` (the stage's applied table)
    are matched to them (:func:`ajisai.mlphase.match_rows`) and give the solutions to apply
    (:func:`ajisai.ampstage.engine_gate_mask`); :func:`ajisai.ampstage.resolve_amplitudes` solves and normalises; a gaincal skeleton
    of the same solint and combine (with 'field' when the data hold several fields; minsnr 0) on the receiving copy
    gets the values (:func:`write_amplitude_caltable`) and its label spwmap. Nothing is
    applied: the caller applies the table (calonly, calwt False, ``AMP_APPLYCAL_INTERP``). The receiving copy is
    removed.

    Returns ``table`` (None when the written table failed its checks: then it must not be applied), ``applycal``
    (interp, calwt, applymode, spwmap, spwmap_per_observation, spw_mode), ``record`` (per EB: solutions present,
    applied, lost, the normalisation, the applied amplitudes; the gate rows matched), ``write_check``, ``model`` and
    ``files``.
    """
    _require_casa()
    gc = gaincal if gaincal is not None else GainCalConfig()
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {k: str(out_dir / v) for k, v in AMP_LINE_FILES.items()}
    for k in ("receiving", "table"):
        _remove_before_write(paths[k])
    names = {int(k): str(v) for k, v in (eb_names or {}).items()}
    fid = _field_id_for(str(vis), field)
    recv = paths["receiving"]
    out: Dict[str, Any] = {"table": None, "applycal": None, "record": {}, "write_check": None, "model": None,
                           "files": paths}
    try:
        expected = get_antenna_rows(str(vis))
        _copy_ms(vis, recv)
        _require_antenna_rows(expected, recv)
        out["model"] = predict_model_column(recv, fid, model_images, nterms, reffreq_hz, gridder=gridder, cell=cell,
                                            imsize=imsize, phasecenter=phasecenter, workdir=out_dir)
        problems = model_column_problems(recv, fid)
        if problems:
            raise RuntimeError("[AJISAI] amplitude line re-solve: model prediction check failed: " + "; ".join(problems))
        vs = read_vis_summary(recv, fid, band_halves=False)
        geom = _solint.geometry(vs)
        s_rows = _solint._s_rows(vs, _solint.noise_scale(vs, geom))
        cands = {c["label"]: c for c in _ampstage.amplitude_candidates(vs, geom)}
        if candidate not in cands:
            raise ValueError(f"[AJISAI] amplitude line re-solve: unknown candidate {candidate!r} "
                             f"(the stage's are {sorted(cands)})")
        ccand = cands[candidate]
        units = _solint.solution_units(vs, geom, ccand["cand"], ccand["mode"])
        tb = casatools.table()
        _require_antenna_rows(expected, engine_table)
        tb.open(str(engine_table))
        try:
            t = tb.getcol("TIME")
            obs = tb.getcol("OBSERVATION_ID")
            spw = tb.getcol("SPECTRAL_WINDOW_ID")
            ant = tb.getcol("ANTENNA1")
            flag = np.asarray(tb.getcol("FLAG"), bool)
        finally:
            tb.close()
        j, ok, _ = _mlphase.match_rows(units, geom.int_time, t, obs, spw, ant, vs.n_ant,
                                       spws_of_unit=_mlphase.unit_spws(vs, units),
                                       coverage=_mlphase.unit_coverage(vs, units)[:2])
        good_e, gate_rec = _ampstage.engine_gate_mask(j, ok, ant, flag.all(axis=(0, 1)), units.time.size, vs.n_ant)
        sol = _ampstage.resolve_amplitudes(vs, geom, ccand["cand"], ccand["mode"], good_e, s_rows, gc.minblperant,
                                           units=units)
        reference = _amplitude_reference(recv, vs.antenna_names, refant, refant_id, field=fid)
        out["record"] = {"reference": reference, "candidate": candidate, "spw_mode": ccand["mode"], "gates_from": str(engine_table),
                         "gate_rows": gate_rec,
                         "per_eb": {names.get(int(o), str(int(o))): dict(_ampstage.resolve_summary(sol, int(o)),
                                                                         observation_id=int(o))
                                    for o in np.unique(np.asarray(units.obs))},
                         "rule": ("the engine's table's intervals, solved spw groups and gate flags; the values solved "
                                  "again on these data and normalised per EB and solved spw group (W = sum w|M|^2)")}
        table = paths["table"]
        combine = _amplitude_combine(recv, fid, ccand["gaincal"]["combine"])
        try:
            _make_amplitude_skeleton(recv, table, fid, combine, gc, expected, reference)
            chk = write_amplitude_caltable(table, vs, sol, geom.int_time)
        except Exception as ex:  # noqa: BLE001 -- no table is no correction; a full or read-only disk is an error
            if is_io_failure(ex):
                raise
            chk = {"pass": False, "table": table, "reason": f"{type(ex).__name__}: {ex}"}
        out["write_check"] = chk
        if chk.get("pass"):
            maps = _amplitude_spwmap(table, vs, ccand["mode"])
            if maps is not None and maps.get("global") is None:
                smap: List[int] = []
                po = {str(o): [int(x) for x in m] for o, m in sorted(maps["per_observation"].items())}
            else:
                smap = [] if maps is None else [int(x) for x in maps["global"]]
                po = ({} if maps is None else
                      {str(o): [int(x) for x in m] for o, m in sorted(maps["per_observation"].items())})
            out["table"] = table
            out["applycal"] = {"interp": AMP_APPLYCAL_INTERP, "calwt": False, "applymode": "calonly", "spwmap": smap,
                               "spwmap_per_observation": po, "spw_mode": ccand["mode"],
                               "combine": combine, "spwmap_record": maps}
    finally:
        _safe_rmtree_path(recv, "receiving copy of the amplitude line re-solve, removed after its table was written")
    if verbose:
        print(f"[AJISAI] amplitude line re-solve: table {out['table']} ({candidate})")
    return out


#: The files of the re-solve of the last accepted stage (:func:`phase_resolve`) in its results directory (the receiving
#: copy is removed).
PHASE_RESOLVE_FILES = {"receiving": "phase_resolve_receiving.ms", "table": "phase_resolve.pcal"}

#: Two solutions of two gaincal runs on the same rows (same key, same rank in time) correspond when their times differ
#: by less than this fraction of the gap to the engine's neighbouring solutions of the key (any shift when there is one).
PHASE_RESOLVE_PAIR_GAP_FRACTION = 0.5


def _stage_resolve_unsupported(solve: Dict[str, Any], selection: Dict[str, Any]) -> Optional[str]:
    """Why a stage's table cannot be written again by one gaincal call (None when it can)."""
    solver = (selection.get("phase_solver") or {}).get("solver", "casa")
    if solver != "casa":
        return f"the stage was solved by the {solver!r} phase solver, not by gaincal"
    if (selection.get("per_antenna") or {}).get("accepted"):
        return "the stage assigns intervals per antenna"
    if _solint.spw_mode(selection.get("chosen_combine_spw", "spw")) != "spw":
        return ("the stage combined spws: the production relabelling of the table's spw labels and of their reference "
                "frequencies (and the expanded phase apply) is not repeated by the re-solve")
    if (selection.get("stage1_rule") or {}).get("applied"):
        return "the stage removed the common phase first (stage1_rule 'common_first')"
    if str(solve.get("calmode", "p")) != "p":
        return f"the stage's calmode is {solve.get('calmode')!r}, not 'p'"
    return None


def _gain_rows(tb) -> Tuple[Dict[Tuple[int, int, int, int], List[Tuple[float, int]]], np.ndarray]:
    """Solutions of an open gain table grouped by (observation, spw, antenna, field), each (time, row); and FLAG."""
    groups: Dict[Tuple[int, int, int, int], List[Tuple[float, int]]] = {}
    cols = [tb.getcol(c) for c in ("OBSERVATION_ID", "SPECTRAL_WINDOW_ID", "ANTENNA1", "FIELD_ID", "TIME")]
    for i, (o, s, a, f, t) in enumerate(zip(*cols)):
        groups.setdefault((int(o), int(s), int(a), int(f)), []).append((float(t), i))
    return groups, np.asarray(tb.getcol("FLAG"), bool)


def _copy_gate_flags(new_table: str, engine_table: str) -> Dict[str, Any]:
    """Keep the engine's gates in a re-solved table: every flag of the engine's solution (per polarisation and
    channel) is set in the matching solution of ``new_table``: same observation, spw, antenna and field, the k-th
    solution in time of either table, and the two times closer than ``PHASE_RESOLVE_PAIR_GAP_FRACTION`` of the gap to
    the engine's neighbouring solutions of that key, so no solution is nearer another partner. The times need not
    agree exactly: a solution's time is not fixed by the interval alone and moves with the model (up to 7.5 s in a
    replay on real data; 0.01 s was too narrow in the CASA test). gaincal's own new flags stay. The tables must
    correspond one to one: a solution of either table without a partner, or two partners, makes ``one_to_one`` False
    and the caller must not apply the table (nothing is flagged then)."""
    tb = casatools.table()
    tb.open(str(engine_table))
    try:
        eng, flag_e = _gain_rows(tb)
    finally:
        tb.close()
    tb = casatools.table()
    tb.open(str(new_table), nomodify=False)
    try:
        new, flag = _gain_rows(tb)
        pairs: List[Tuple[int, int]] = []
        problems: List[str] = []
        dt_max = 0.0
        for key in sorted(set(eng) | set(new)):
            te, tn = sorted(eng.get(key, [])), sorted(new.get(key, []))
            if len(te) != len(tn):
                problems.append(f"{key}: {len(te)} engine and {len(tn)} new solutions")
                continue
            times = [t for t, _ in te]
            for k, ((t_e, i_e), (t_n, i_n)) in enumerate(zip(te, tn)):
                gaps = [abs(times[j] - t_e) for j in (k - 1, k + 1) if 0 <= j < len(times)]
                limit = PHASE_RESOLVE_PAIR_GAP_FRACTION * min(gaps) if gaps else float("inf")
                if not abs(t_e - t_n) < limit:
                    problems.append(f"{key}: times {t_e:.3f} and {t_n:.3f} (pairing limit {limit:.3f} s)")
                    break
                dt_max = max(dt_max, abs(t_e - t_n))
                pairs.append((i_n, i_e))
        out: Dict[str, Any] = {"rows_new": int(flag.shape[2]), "rows_engine": int(flag_e.shape[2]),
                               "one_to_one": not problems, "problems": problems[:10],
                               "n_problems": len(problems),
                               "unflagged_engine": int((~flag_e).any(axis=(0, 1)).sum()),
                               "max_time_shift_s": float(dt_max),
                               "rule": ("each flag of the engine's solution (per polarisation and channel) is set in "
                                        "the matching re-solved solution; gaincal's new flags stay")}
        if problems:
            out["unflagged_new"] = int((~flag).any(axis=(0, 1)).sum())
            return out
        if flag.shape[:2] != flag_e.shape[:2]:
            out.update(one_to_one=False, problems=[f"FLAG shapes {flag.shape[:2]} and {flag_e.shape[:2]}"],
                       n_problems=1, unflagged_new=int((~flag).any(axis=(0, 1)).sum()))
            return out
        n_gate = n_partial = n_new = 0
        for i_n, i_e in pairs:
            before = flag[:, :, i_n].copy()
            flag[:, :, i_n] |= flag_e[:, :, i_e]
            changed = bool((flag[:, :, i_n] != before).any())
            if changed and flag_e[:, :, i_e].all():
                n_gate += 1
            elif changed:
                n_partial += 1
            if before.any() and not flag_e[:, :, i_e].any():
                n_new += 1
        tb.putcol("FLAG", flag)
        out.update(flagged_by_engine_gate=n_gate, partly_flagged_by_engine=n_partial, flagged_by_new_solve=n_new,
                   unflagged_new=int((~flag).any(axis=(0, 1)).sum()))
        return out
    finally:
        tb.close()


def _resolve_candidate(label: str, geom) -> Tuple[Dict[str, Any], str]:
    """The stage's chosen candidate among the geometry's, with its interpolation: a ``*_nearest`` variant is the
    linear candidate of the same interval applied with 'nearest' (as the stage evaluation makes it)."""
    cands = {c["label"]: c for c in _solint.geometry_candidates(geom)}
    interp = "linear"
    base = label
    if label.endswith("_nearest"):
        base, interp = label[:-len("_nearest")], "nearest"
    if base not in cands:
        raise ValueError(f"[AJISAI] stage re-solve: the stage's candidate {label!r} is not among {sorted(cands)} on "
                         f"these data")
    return dict(cands[base], interp=interp), interp


def _resolve_reference(refant, refant_id, names) -> Tuple[Optional[int], Optional[List[int]]]:
    """The ANTENNA row the stage re-solve compares with, and the rows that share its name.

    A recorded ``refant_id`` is used as it is; without one, a number selects that row and a name its one row. A
    name that several rows share (a concatenation in which an antenna stood on another pad in another execution
    block) gives the first of those rows, the one CASA tries first for the name; the reference only fixes the phase
    of each solution interval, and the solver moves to the antenna with the most baselines where that row has no
    data. The rows of the name are returned in that case (otherwise None), and gaincal then gets the name, as the
    stage's own solve did, so that it tries the same rows in the same order.
    """
    if refant_id is not None or refant in (None, ""):
        return refant_id, None
    if str(refant).isdigit():
        return int(refant), None
    rows = [i for i, n in enumerate(names) if n == str(refant)]
    if not rows:
        raise ValueError(f"[AJISAI] stage re-solve: reference antenna {refant!r} is not in ANTENNA")
    return rows[0], (rows if len(rows) > 1 else None)


def _resolve_gaincal_refant(refant, ref_idx, shared, names) -> str:
    """The reference gaincal gets in the stage re-solve: the name of a row shared by several rows (as the stage's
    own solve), otherwise :func:`ajisai.solint.gaincal_refant` of the row, or the request as given without one."""
    if ref_idx is None or shared is not None:
        return str(refant or "")
    return _solint.gaincal_refant(str(refant or ""), ref_idx, names)


@_keeps_inputs("the stage re-solve", lambda d: [os.path.join(d, v) for v in PHASE_RESOLVE_FILES.values()],
               "vis", "engine_table", "model_images_old", "model_images_new")
def phase_resolve(vis: str, *, stage: int, solve: Dict[str, Any], selection: Dict[str, Any], engine_table: str,
                  model_images_old: Sequence[str], model_images_new: Sequence[str], results_dir: str,
                  nterms: int = 1, reffreq_hz: Optional[float] = None,
                  nterms_old: Optional[int] = None, reffreq_old_hz: Optional[float] = None,
                  field: Optional[str] = None, refant: Optional[Union[str, int]] = None,
                  refant_id: Optional[int] = None, gridder: str = "standard", cell=None,
                  imsize: Optional[Sequence[int]] = None, phasecenter: Optional[str] = None,
                  minblperant: Optional[int] = None, write_table: bool = True,
                  verbose: bool = False) -> Dict[str, Any]:
    """The last accepted phase stage solved once more against a later (final) model for the SFG gate.

    ``vis``: the data the stage was solved on (its ``solved_on``; only read). A receiving copy under ``results_dir``
    gets ``model_images_old`` (the model the stage was solved against; ``nterms_old`` and ``reffreq_old_hz``, default
    ``nterms`` and ``reffreq_hz``) and then ``model_images_new`` (:func:`predict_model_column` with the product's
    ``gridder``, ``cell``, ``imsize`` and ``phasecenter``); each state is reduced once
    (``ajisai.ms_utils.read_vis_summary``). ``ajisai.solint.model_resolve_compare`` solves the stage's chosen
    candidate (``selection["chosen"]``, its spw mode and interpolation) against both models on the G2 training rows,
    with the old model's G1 eligibility, and decides on the held-out rows; the comparison is conditional on the
    earlier stages (applied as solved, not re-solved). ``field``, ``refant`` and ``refant_id`` default to the stage's
    recorded ones (``solve["field"]``, ``solve["refant"]``, ``solve["refant_id"]``). When the decision is "apply" and
    ``write_table``, gaincal solves the stage again on the receiving copy against the final model with the stage's
    own parameters (``solve``: solint, combine, gaintype, minsnr, minblperant, refant) and the engine's gate flags are
    copied (a table that does not correspond one to one with the engine's is not returned). A stage that one
    gaincal call cannot write again (ML, per-antenna, combined-spw, common-first or not phase-only stages) is
    compared and recorded, and gets no table. Nothing is applied: the caller applies the table with the stage's ``solve["applycal"]`` in
    place of the engine's table. The receiving copy is removed.

    Returns ``table`` (None: keep the engine's table), ``applycal``, ``record`` (the comparison, the decision and its
    reason, the gate rows), ``model`` (the two predictions) and ``files``.
    """
    _require_casa()
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {k: str(out_dir / v) for k, v in PHASE_RESOLVE_FILES.items()}
    for k in ("receiving", "table"):
        _remove_before_write(paths[k])
    if field is None:
        field = solve.get("field")
    if refant is None:
        refant = solve.get("refant")
    if refant_id is None and solve.get("refant_id") is not None:
        refant_id = int(solve["refant_id"])
    fid = _field_id_for(str(vis), None if field is None else str(field))
    recv = paths["receiving"]
    label = str(selection.get("chosen"))
    combine_spw = selection.get("chosen_combine_spw", "spw")
    out: Dict[str, Any] = {"table": None, "applycal": None, "record": {}, "model": {}, "files": paths}
    unsupported = _stage_resolve_unsupported(solve, selection)
    mbl = int(solve.get("minblperant", 4) if minblperant is None else minblperant)
    try:
        expected = get_antenna_rows(str(vis))
        _copy_ms(vis, recv)
        _require_antenna_rows(expected, recv)
        summaries = {}
        for key, images, nt, rf in (("old", model_images_old, nterms if nterms_old is None else nterms_old,
                                     reffreq_hz if reffreq_old_hz is None else reffreq_old_hz),
                                    ("new", model_images_new, nterms, reffreq_hz)):
            out["model"][key] = predict_model_column(recv, fid, images, nt, rf, gridder=gridder, cell=cell,
                                                     imsize=imsize, phasecenter=phasecenter, workdir=out_dir)
            problems = model_column_problems(recv, fid)
            if problems:
                raise RuntimeError(f"[AJISAI] stage re-solve: {key} model prediction check failed: "
                                   + "; ".join(problems))
            try:
                summaries[key] = read_vis_summary(recv, fid, band_halves=True)
            except RuntimeError as ex:  # a spw with one channel: no band halves (the even/odd split is used)
                if is_io_failure(ex):
                    raise
                summaries[key] = read_vis_summary(recv, fid, band_halves=False)
        vs_old, vs_new = summaries["old"], summaries["new"]
        geom = _solint.geometry(vs_new)
        cand, interp = _resolve_candidate(label, geom)
        names = list(vs_new.antenna_names)
        ref_idx, shared = _resolve_reference(refant, refant_id, names)
        cmp_rec = _solint.model_resolve_compare(vs_old, vs_new, cand, combine_spw, refant=ref_idx,
                                                minblperant=mbl, per_polarisation=solve.get("gaintype", "G") == "G")
        rec = {"stage": int(stage), "candidate": label, "spw_mode": _solint.spw_mode(combine_spw),
               "interp": interp, "solved_on": str(vis), "engine_table": str(engine_table),
               "field_id": fid, "refant": None if refant is None else str(refant), "refant_id": ref_idx,
               "compare": cmp_rec, "decision": cmp_rec["decision"], "reason": cmp_rec["acceptance"]["reason"]}
        if shared is not None:
            rec.update(refant_rows=shared, refant_id_from="first row of the name")
        if cmp_rec["decision"] == "apply" and unsupported is not None:
            rec["decision"] = "keep"
            rec["reason"] = (f"the held-out test favours the re-solve ({cmp_rec['acceptance']['reason']}), but "
                             f"{unsupported}: no table is written, the engine's table is kept")
        elif cmp_rec["decision"] == "apply" and not write_table:
            rec["reason"] = cmp_rec["acceptance"]["reason"] + "; table not written (write_table False)"
        elif cmp_rec["decision"] == "apply":
            table = paths["table"]
            selector = _resolve_gaincal_refant(refant, ref_idx, shared, names)
            rec["solves"] = [gaincal_every_observation(
                vis=recv, caltable=table, field="" if fid is None else str(fid), spw="*", selectdata=True,
                combine=_amplitude_combine(recv, fid, str(solve.get("combine", ""))),
                solint=str(solve.get("solint", "inf")), refant=selector, minblperant=mbl,
                minsnr=float(solve.get("minsnr", 3.0)), gaintype=str(solve.get("gaintype", "G")), calmode="p",
                solnorm=bool(solve.get("solnorm", False)), append=False)]
            rec["gaincal_refant"] = selector
            if not os.path.exists(table):
                rec["decision"] = "keep"
                rec["reason"] = cmp_rec["acceptance"]["reason"] + "; gaincal wrote no table: the engine's table is kept"
            else:
                _require_antenna_rows(expected, table)
                _require_antenna_rows(expected, engine_table)
                gates = _copy_gate_flags(table, engine_table)
                rec["gate_rows"] = gates
                why = None
                if not gates["one_to_one"]:
                    why = ("the re-solved table's solutions do not correspond one to one with the engine's "
                           f"({gates['n_problems']} problems)")
                elif gates["unflagged_new"] <= 0:
                    why = "the re-solved table keeps no solution"
                if why is not None:
                    rec["decision"] = "keep"
                    rec["reason"] = cmp_rec["acceptance"]["reason"] + f"; {why}: the engine's table is kept"
                    _safe_rmtree_path(table)
                else:
                    rec["common_phase"] = remove_common_phase([table], vis)
                    out["table"] = table
                    out["applycal"] = dict(solve.get("applycal") or {})
        if unsupported is not None:
            rec["table_not_writable"] = unsupported
        out["record"] = rec
    finally:
        _safe_rmtree_path(recv, "receiving copy of the stage re-solve, removed after the comparison")
    if os.path.exists(recv):
        out["record"]["receiving_left"] = recv
        warnings.warn(f"[AJISAI] stage re-solve: the receiving copy {recv} could not be removed")
    if verbose:
        print(f"[AJISAI] stage re-solve: stage {stage} {label}: {out['record'].get('decision')} "
              f"({out['record'].get('reason')})")
    return out


def amplitude_f_corr_check(before_step: Dict[str, Any], after_step: Dict[str, Any]) -> Dict[str, Any]:
    """F_corr of the final image before and after the stage: the stage
    fails when F_corr moves by more than max(3 sigma_F, 1 % F_corr) (the larger width of the two last depth steps).
    Not measurable (no F_corr) passes, recorded. Pure."""
    fb, fa = before_step.get("f_corr_jy"), after_step.get("f_corr_jy")
    width = max(float(before_step.get("width_jy") or 0.0), float(after_step.get("width_jy") or 0.0))
    if fb is None or fa is None:
        return {"pass": True, "measured": False, "f_corr_before_jy": fb, "f_corr_after_jy": fa,
                "reason": "F_corr not measured in one of the images"}
    change = float(fa) - float(fb)
    ok = abs(change) <= width
    return {"pass": bool(ok), "measured": True, "f_corr_before_jy": float(fb), "f_corr_after_jy": float(fa),
            "change_jy": change, "limit_jy": width,
            "reason": (f"F_corr {float(fb):.6g} -> {float(fa):.6g} Jy (change {change:+.3g} "
                       f"{'<=' if ok else '>'} max(3 sigma_F, 1 % F_corr) = {width:.3g})")}


def selfcal_measurement(
    vis: str,
    *,
    results_dir: str,
    field: Optional[str] = None,
    imaging: Optional[ImagingConfig] = None,
    gaincal: Optional[GainCalConfig] = None,
    refant: Optional[Union[str, int]] = None,
    projname: Optional[str] = None,
    verbose: bool = False,
    halves: Optional[StageHalfReader] = None,
    **options: Any,
) -> "AJISAI":
    """Phase self-calibration of a measurement set (one or several execution blocks) with the data-driven rules.

    The entry point for a calling pipeline that uses the same self-calibration
    rules for its measurements as for its products: ``schedule.mode="data"``
    with no amplitude stage, run on ``vis`` (only read) under ``results_dir``.
    Defaults that suit a calling pipeline: ``caller="asebi"`` (viewer-free),
    ``relabel_j2000_to_icrs=False`` (the products stay in the input frame), no
    banner, and ``ImagingConfig(final_depth=())`` when ``imaging`` is not given
    (the image of the last accepted stage, CLEANed to the loop threshold, is
    the result; pass an ``ImagingConfig`` with the caller's cell, imsize,
    nterms, reffreq and CRTF mask).

    Parameters
    ----------
    vis : str
        Measurement set (only read).
    results_dir : str
        Output directory of the run (``AJISAIConfig.results_dir``).
    field : str, optional
        Field ID or name (``AJISAIConfig.field``).
    imaging : ImagingConfig, optional
        Default ``ImagingConfig(final_depth=())``.
    gaincal : GainCalConfig, optional
        Default ``GainCalConfig()``.
    refant : str or int, optional
        ANTENNA row or name (``refant_strategy="manual"``); None or ``""``
        selects automatically.
    projname : str, optional
        ``AJISAIConfig.projname``.
    verbose : bool, optional
        Print progress (default False).
    halves : StageHalfReader, optional
        Split-data residuals and PSFs for the stage-growth tests, as in
        :class:`AJISAI`.
    **options
        Further :class:`AJISAIConfig` fields; they override the defaults above
        (e.g. ``schedule=SelfcalSchedule(mode="data", amplitude="conditional")``).

    Returns
    -------
    AJISAI
        The finished run; :meth:`AJISAI.selfcal_summary` gives the per-stage
        decisions, gain tables (with their applycal arguments), stage MSs, the
        best stage's image and model and the DATA-only ``final_selfcal.ms``.

    Raises
    ------
    ValueError
        ``options`` give a schedule whose mode is not ``"data"``, or the
        configuration is invalid (as in :meth:`AJISAI.run`).
    TypeError
        ``options`` name a field that :class:`AJISAIConfig` does not have.
    """
    kw: Dict[str, Any] = dict(
        vis=vis,
        results_dir=results_dir,
        field=field,
        projname=projname,
        imaging=imaging if imaging is not None else ImagingConfig(final_depth=()),
        gaincal=gaincal if gaincal is not None else GainCalConfig(),
        schedule=SelfcalSchedule(mode="data", amplitude="never"),
        caller="asebi",
        relabel_j2000_to_icrs=False,
        show_banner=False,
        verbose=verbose,
    )
    if refant is not None and refant != "":
        kw.update(refant_strategy="manual", refant_manual=refant)
    kw.update(options)
    if kw["schedule"].mode != "data":
        raise ValueError("selfcal_measurement uses schedule.mode='data'")
    return AJISAI(AJISAIConfig(**kw), halves=halves).run()


# ============================================================================
# Module-level helpers
# ============================================================================

def _casa_version_string() -> str:
    if not _HAS_CASA:
        return "not-installed"
    try:
        return casatasks.version_string()
    except Exception:
        return "unknown"


def _casa_log_path() -> Optional[str]:
    """The file the CASA logger writes to (None without CASA)."""
    if not _HAS_CASA:
        return None
    try:
        return str(casatasks.casalog.logfile())
    except Exception:
        return None


def _copy_ms(src, dst) -> None:
    """Exact copy of an MS directory (all columns and subtables, no reindexing).

    The names and sizes of the files are compared afterwards: casacore reads a truncated data file as zeros without an
    error, and gaincal then returns fewer solutions or none. :class:`MSCopyError` when the copy fails or differs. A
    file of the right size with wrong contents is not found here (:func:`compare_ms_copy`)."""
    try:
        # Preserve local relative links. Absolute links and links going up
        # may share a writable table with the original MS after relocation.
        follow = any(os.path.isabs(target) or ".." in Path(target).parts
                     for base, dirs, files in os.walk(str(src)) for name in dirs + files
                     for path in [os.path.join(base, name)] if os.path.islink(path)
                     for target in [os.readlink(path)])
        shutil.copytree(str(src), str(dst), symlinks=not follow)
    except OSError as e:
        number = e.errno
        if number is None:                 # copytree collects the errors of the files as text
            found = _ERRNO_IN_TEXT.search(str(e))
            number = int(found.group(1)) if found else errno.EIO
        raise MSCopyError(number, f"[AJISAI] {src} could not be copied to {dst}: {e}") from e
    a, b = _file_sizes(src, follow=follow), _file_sizes(dst)
    wrong = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    if wrong:
        text = "; ".join(f"{k}: {a.get(k, 'missing')} in the source, {b.get(k, 'missing')} in the copy"
                         for k in wrong[:5])
        more = f"; and {len(wrong) - 5} more" if len(wrong) > 5 else ""
        raise MSCopyError(errno.EIO, f"[AJISAI] the copy {dst} of {src} differs from it: {text}{more}")


def _file_sizes(folder, follow=False) -> Dict[str, str]:
    """Relative path -> size of a file, target of a link or "folder"; the lock files of casacore are left out."""
    out: Dict[str, str] = {}
    for base, dirs, files in os.walk(str(folder), followlinks=follow):
        for name in dirs + files:
            path = os.path.join(base, name)
            if name == "table.lock":
                continue
            if not follow and os.path.islink(path):
                what = f"link to {os.readlink(path)}"
            elif name in dirs:
                what = "folder"
            else:
                what = f"{os.path.getsize(path)} bytes"
            out[os.path.relpath(path, str(folder))] = what
    return out


#: Columns whose unusable values are counted when a solve loses solutions that were predicted. gaincal takes the
#: weights from SIGMA_SPECTRUM or SIGMA, the prediction from WEIGHT_SPECTRUM or WEIGHT.
_CHECKED_COLUMNS = ("DATA", "MODEL_DATA", "WEIGHT", "WEIGHT_SPECTRUM", "SIGMA", "SIGMA_SPECTRUM")
#: Array elements read at once by the comparison of a copy with its source.
_COMPARE_BLOCK = 4_000_000
#: Rows whose cell shapes are read at once.
_SHAPE_BLOCK = 100_000


def _row_blocks(tables, columns) -> Iterator[Tuple[int, int]]:
    """(first row, number of rows) of blocks whose rows have one shape, or no value, in every array column of
    ``columns`` in each of the ``tables`` (of equal length)."""
    n = tables[0].nrows()
    arrays = [(t, c) for t in tables for c in columns if not t.isscalarcol(c)]
    part = _SHAPE_BLOCK if arrays else _COMPARE_BLOCK
    for start in range(0, n, part):
        m = min(part, n - start)
        edges, size = {0, m}, 1
        for t, c in arrays:
            try:
                shapes = t.getcolshapestring(c, start, m)
            except RuntimeError as e:               # cells without a value
                if is_io_failure(e):
                    raise
                shapes = [t.getcolshapestring(c, i, 1)[0] if t.iscelldefined(c, i) else ""
                          for i in range(start, start + m)]
            # one entry for all rows when the column has a fixed shape
            edges.update(i for i in range(1, len(shapes)) if shapes[i] != shapes[i - 1])
            for x in set(shapes):
                size = max(size, int(np.prod([int(v) for v in re.findall(r"\d+", x)] or [1])))
        step = max(1, _COMPARE_BLOCK // size)
        ends = sorted(edges)
        for a, b in zip(ends, ends[1:]):
            for i in range(a, b, step):
                yield start + i, min(step, b - i)


def _cells(tb, column: str, start: int, n: int):
    """The values of a block of rows; None where the cells are undefined."""
    if not tb.iscelldefined(column, start):
        return None
    return np.asarray(tb.getcol(column, start, n))


def _same_values(x: np.ndarray, y: np.ndarray) -> bool:
    """Equal shapes and values; NaN equals NaN, for complex values in each part. Pure."""
    if x.shape != y.shape:
        return False
    if x.dtype.kind not in "fc":
        return bool(np.array_equal(x, y))
    return all(bool(np.all((p == q) | (np.isnan(p) & np.isnan(q)))) for p, q in ((x.real, y.real), (x.imag, y.imag)))


def _differing_columns(src, dst, skip=()) -> List[str]:
    """Columns of two tables that do not hold the same values. NaN equals NaN; a column that cannot be read differs,
    but a failure of the disk (:func:`is_io_failure`) is raised."""
    a, b = casatools.table(), casatools.table()
    a.open(str(src))
    try:
        b.open(str(dst))
    except RuntimeError as e:
        columns = [c for c in a.colnames() if c not in skip]
        a.close()
        if is_io_failure(e):
            raise
        return sorted(columns)
    try:
        ca, cb = set(a.colnames()) - set(skip), set(b.colnames()) - set(skip)
        if a.nrows() != b.nrows():
            return sorted(ca | cb)
        out = ca ^ cb
        for c in sorted(ca & cb):
            try:
                for start, n in _row_blocks([a, b], [c]):
                    x, y = _cells(a, c, start, n), _cells(b, c, start, n)
                    if not (y is None if x is None else y is not None and _same_values(x, y)):
                        out.add(c)
                        break
            except RuntimeError as e:
                if is_io_failure(e):
                    raise
                out.add(c)
        return sorted(out)
    finally:
        a.close()
        b.close()


def _require_equal_copy(k: int, source, comparison: Dict[str, Any]) -> None:
    """:class:`MSCopyError` when the copy made for the second attempt of stage ``k`` differs from its source."""
    if not comparison["same"]:
        raise MSCopyError(errno.EIO, (
            f"[AJISAI] stage {k}: gaincal lost solutions that the data predict, and the copy made for the second "
            f"solve differs from its source {source} in " + ", ".join(comparison["columns"] + comparison["subtables"])))


def compare_ms_copy(src, dst, skip: Sequence[str] = ()) -> Dict[str, Any]:
    """Compare the values of a copied measurement set with those of its source.

    Reads every column of the main table and of the subtables. HISTORY (each CASA task that writes to an MS adds rows
    to it), lock files and time stamps do not count, and NaN equals NaN. The system may answer from its file cache, so
    that this does not test the disk itself.

    Parameters
    ----------
    src, dst : str
        The source and its copy; both are only read.
    skip : sequence of str, optional
        Columns of the main table left out (e.g. MODEL_DATA when the model was written into the copy).

    Returns
    -------
    dict
        ``same`` (bool), ``columns`` (columns of the main table that differ or cannot be read) and ``subtables``
        (names of the subtables that differ, are missing or were added).
    """
    _require_casa()
    columns = _differing_columns(src, dst, skip)

    def subtables(ms):
        return {n for n in os.listdir(str(ms))
                if n != "HISTORY" and os.path.exists(os.path.join(str(ms), n, "table.dat"))}

    a, b = subtables(src), subtables(dst)
    changed = sorted((a ^ b) | {n for n in a & b
                                if _differing_columns(os.path.join(str(src), n), os.path.join(str(dst), n))})
    return {"same": not columns and not changed, "columns": columns, "subtables": changed}


def _usable_values(vis, field_id=None) -> Dict[str, Any]:
    """What a gaincal could use of an MS: ``usable_rows`` (cross-correlations with an unflagged sample) and, per
    column, the fractions of the values that are zero or not finite."""
    tb = casatools.table()
    tb.open(str(vis))
    query = None
    try:
        t = tb
        if field_id not in (None, ""):
            query = t = tb.query(f"FIELD_ID=={int(field_id)}")
        present = [c for c in _CHECKED_COLUMNS if c in t.colnames()]
        rows, sums = 0, {c: [0, 0, 0] for c in present}
        unreadable = set()
        for start, n in _row_blocks([t], ["FLAG"] + present):
            use = ~np.asarray(t.getcol("FLAG", start, n), bool).reshape(-1, n).all(axis=0)
            use &= ~np.asarray(t.getcol("FLAG_ROW", start, n), bool)
            use &= np.asarray(t.getcol("ANTENNA1", start, n)) != np.asarray(t.getcol("ANTENNA2", start, n))
            rows += int(use.sum())
            for c in present:
                try:
                    x = _cells(t, c, start, n)
                except RuntimeError as e:
                    if is_io_failure(e):
                        raise
                    x = None
                if x is None:
                    unreadable.add(c)
                    continue
                sums[c][0] += x.size
                sums[c][1] += int((x == 0).sum())
                sums[c][2] += int((~np.isfinite(x)).sum())
    finally:
        if query is not None:
            query.close()
        tb.close()
    columns = {c: {"zero": z / n if n else None, "not_finite": bad / n if n else None}
               for c, (n, z, bad) in sums.items()}
    for c in unreadable:
        columns[c]["unreadable"] = True
    return {"usable_rows": rows, "columns": columns}


def _ms_needs_relabel(msfile: str) -> bool:
    """Read-only check: would :func:`relabel_J2000_to_ICRS` change ``msfile``?

    Reads the per-row frames of the FIELD direction columns and of
    SOURCE.DIRECTION from their MEASINFO keywords (codes mapped through
    TabRefTypes/TabRefCodes).
    """
    _require_casa()
    tb = casatools.table()
    tb.open(msfile + "/FIELD")
    try:
        field_frames = [_column_frames(tb, c) for c in ("PHASE_DIR", "DELAY_DIR", "REFERENCE_DIR")
                        if c in tb.colnames()]
    finally:
        tb.close()
    source_frames: List[str] = []
    if os.path.isdir(msfile + "/SOURCE"):
        tb.open(msfile + "/SOURCE")
        try:
            if "DIRECTION" in tb.colnames():
                source_frames = _column_frames(tb, "DIRECTION")
        finally:
            tb.close()
    return _relabel_needed(field_frames, source_frames)


def _observation_telescopes_and_start(msfile: str) -> Tuple[List[str], Optional[float]]:
    """TELESCOPE_NAME values and the earliest TIME_RANGE start (MJD seconds) of OBSERVATION."""
    _require_casa()
    path = msfile + "/OBSERVATION"
    if not os.path.isdir(path):
        return [], None
    tb = casatools.table()
    tb.open(path)
    try:
        if tb.nrows() == 0:
            return [], None
        names = [str(n) for n in tb.getcol("TELESCOPE_NAME")]
        tr = np.asarray(tb.getcol("TIME_RANGE"), dtype=float)
    finally:
        tb.close()
    starts = tr[0][tr[0] > 0] if tr.ndim == 2 else np.asarray([])
    return names, (float(starts.min()) if starts.size else None)


def _read_image_plane(path, no_data_nan: bool = False) -> np.ndarray:
    """Pixel values of a CASA image with degenerate axes dropped ([x, y] for a plane).

    ``no_data_nan``: the pixels outside the image's pixel mask that hold
    exactly 0 (no data: the mosaic gridder's cut at pblimit) are NaN
    (:func:`no_data_to_nan`), for statistics that must not count them.
    """
    _require_casa()
    ia = casatools.image()
    ia.open(str(path))
    try:
        arr = np.asarray(ia.getchunk(dropdeg=True), dtype=float)
        if no_data_nan:
            arr = no_data_to_nan(arr, np.asarray(ia.getchunk(dropdeg=True, getmask=True), dtype=bool))
    finally:
        ia.close()
    while arr.ndim > 2:
        arr = arr[..., 0]
    return arr


def _image_spectral_axis(path) -> Tuple[float, float]:
    """(reference frequency, increment) of a CASA image's spectral axis, in Hz."""
    _require_casa()
    ia = casatools.image()
    ia.open(str(path))
    try:
        cs = ia.coordsys()
        try:
            names = list(cs.names())
            units = list(cs.units())
            i = names.index("Frequency")
            ref = float(cs.referencevalue()["numeric"][i])
            inc = float(cs.increment()["numeric"][i])
            scale = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}.get(units[i], 1.0)
        finally:
            cs.done()
    finally:
        ia.close()
    return ref * scale, inc * scale


def _freq_quantity_hz(value) -> Optional[float]:
    """A CASA frequency quantity ('225.1GHz', '2.251e11Hz', 2.251e11; None or '' -> None) in Hz."""
    if value is None or value == "" or value == []:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    m = re.match(r"^\s*([+-]?[0-9.]+(?:[eE][+-]?\d+)?)\s*([kMGT]?Hz)?\s*$", str(value))
    if not m:
        return None
    scale = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9, "THz": 1e12, None: 1.0}[m.group(2)]
    return float(m.group(1)) * scale


def _data_frequency_edges(vis) -> Tuple[float, float]:
    """(lowest, highest) channel-edge frequency (Hz, the MS's own frame) of the spws that hold rows."""
    _require_casa()
    tb = casatools.table()
    tb.open(str(vis))
    try:
        ddids = sorted(set(int(x) for x in np.unique(tb.getcol("DATA_DESC_ID"))))
    finally:
        tb.close()
    tb.open(str(vis) + "/DATA_DESCRIPTION")
    try:
        spws = sorted(set(int(tb.getcell("SPECTRAL_WINDOW_ID", d)) for d in ddids))
    finally:
        tb.close()
    tb.open(str(vis) + "/SPECTRAL_WINDOW")
    try:
        lo, hi = math.inf, -math.inf
        for s in spws:
            f = np.asarray(tb.getcell("CHAN_FREQ", s), dtype=float)
            w = np.abs(np.asarray(tb.getcell("CHAN_WIDTH", s), dtype=float))
            lo = min(lo, float(np.min(f - 0.5 * w)))
            hi = max(hi, float(np.max(f + 0.5 * w)))
    finally:
        tb.close()
    return lo, hi


def _models_covering_data(models: List[str], vis) -> Tuple[List[str], Optional[Dict[str, Any]]]:
    """Model images for ``ft`` whose spectral range covers every channel of ``vis``.

    When the model's range does not cover the data (see
    :func:`spectral_cover_increment`), temporary copies with only the spectral
    increment widened are returned; the originals are never changed (tclean
    restarts and callers re-solving a stage read them). Returns the paths for
    ``ft`` and a record of the check.
    """
    ref, inc = _image_spectral_axis(models[0])
    lo, hi = _data_frequency_edges(vis)
    new_inc = spectral_cover_increment(ref, inc, lo, hi)
    rec: Dict[str, Any] = {"image_ref_hz": ref, "image_increment_hz": inc,
                           "data_lo_hz": lo, "data_hi_hz": hi, "widened_increment_hz": new_inc}
    if new_inc is None:
        return list(models), rec
    out: List[str] = []
    ia = casatools.image()
    with contextlib.ExitStack() as cleanup:
        for m in models:
            path = Path(m)
            tmp = tempfile.mkdtemp(prefix=path.name + ".ft_cover.", dir=str(path.parent))
            cleanup.callback(_safe_rmtree_path, tmp, "incomplete spectral cover")
            shutil.copytree(str(m), tmp, dirs_exist_ok=True)
            ia.open(tmp)
            try:
                cs = ia.coordsys()
                try:
                    names = list(cs.names())
                    i = names.index("Frequency")
                    incs = cs.increment()
                    scale = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}.get(list(cs.units())[i], 1.0)
                    incs["numeric"][i] = new_inc / scale
                    cs.setincrement(incs)
                    ia.setcoordsys(cs.torecord())
                finally:
                    cs.done()
            finally:
                ia.close()
            out.append(tmp)
        cleanup.pop_all()  # the caller removes the returned copies after ft
    rec["note"] = ("the model's spectral range did not cover the data; ft used copies with the spectral "
                   "increment widened (values unchanged)")
    return out, rec


def models_covering_data(models: List[str], vis) -> Tuple[List[str], Optional[Dict[str, Any]]]:
    """Model images for ``ft`` whose spectral range covers every channel of ``vis``, for callers that run ``ft``.

    When the model's spectral range does not cover the data (see
    :func:`spectral_cover_increment`), temporary sibling copies (``<model>.ft_cover.*``)
    with only the spectral increment widened are returned; the originals are
    never changed. Requires CASA.

    Parameters
    ----------
    models : list
        Model image paths (str), one per Taylor term (the first one's spectral axis is
        checked).
    vis : str
        Measurement set whose channel range the models must cover.

    Returns
    -------
    tuple
        ``(paths, record)``: the images to pass to ``ft`` (``models`` itself
        when they already cover the data) and a record of the check (image
        reference and increment, data edges, the widened increment or None).
        The caller removes the returned paths that are not among ``models``
        after ``ft``.
    """
    return _models_covering_data(list(models), vis)


def _image_beam_cell(path) -> Dict[str, Any]:
    """Restoring beam (arcsec), cell (arcsec) and reference pixel of a CASA image."""
    _require_casa()
    ia = casatools.image()
    qa = casatools.quanta()
    ia.open(str(path))
    try:
        beam = ia.restoringbeam()
        if "major" not in beam and "beams" in beam:      # per-plane beams: take the first
            beam = beam["beams"]["*0"]["*0"]
        cs = ia.coordsys()
        try:
            inc = cs.increment(format="q", type="direction")["quantity"]
            cell = abs(float(qa.convert(inc["*1"], "arcsec")["value"]))
            refpix = [float(x) for x in cs.referencepixel()["numeric"][:2]]
        finally:
            cs.done()
    finally:
        ia.close()
    return {
        "bmaj_arcsec": float(qa.convert(beam["major"], "arcsec")["value"]),
        "bmin_arcsec": float(qa.convert(beam["minor"], "arcsec")["value"]),
        "cell_arcsec": cell,
        "refpix": refpix,
    }


# ============================================================================
# CLI / debugging entry point
# ============================================================================
if __name__ == "__main__":  # pragma: no cover
    # Minimal smoke test: instantiate Config classes and print their fields.
    cfg = AJISAIConfig(vis="example.ms")
    print("AJISAIConfig fields:")
    for k, v in asdict(cfg).items():
        print(f"  {k:<20s} = {v}")
    print(f"\nAJISAI version: {__version__}")
    print(f"CASA available: {_HAS_CASA}")
