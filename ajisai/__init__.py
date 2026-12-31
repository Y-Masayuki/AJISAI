"""
AJISAI - Automated Justification-based Imaging and Self-calibration for ALMA Infrastructure
============================================================================================

AJISAI is a fully automated, reproducible, and explainable self-calibration
pipeline for ALMA continuum data. It is designed around three principles:

    1. Fire-and-forget:    minimal user input; sensible defaults for all parameters.
    2. Justification-based: the main decisions are logged to ``justification.json`` with
                           the reasons and the numbers behind them, so the pipeline
                           is auditable and a published reduction can be repeated.
    3. Deterministic and data-driven:
                           the phase self-cal stages and their solution intervals
                           are decided from quantities measured in the data and
                           checked on held-out integrations (schedule.mode="data",
                           default); the same data, config, masks and software
                           versions give the same stages; the fixed ladder is available as
                           schedule.mode="fixed".

The input MS is never written: every stage works on copies, and each accepted
stage's MS is kept.

Quick start
-----------
Run from within CASA (or a Python environment with modular CASA installed)::

    from ajisai import AJISAI, AJISAIConfig

    cfg = AJISAIConfig(vis="/path/to/data.ms")
    aj = AJISAI(cfg).run()

    print(aj.best_image)              # image of the last accepted stage
    print(aj.justification)           # full structured rationale

Multi-field workflow
--------------------
For measurement sets containing multiple target fields (field names can
repeat, so the field ID is part of each project name and every run gets
its own work directory)::

    from ajisai import AJISAI, AJISAIConfig, list_target_fields

    vis = "/path/to/multi_field.ms"
    for f in list_target_fields(vis):
        cfg = AJISAIConfig(vis=vis, field=f["id"],
                           projname=f"run_{f['id']}_{f['name']}")
        AJISAI(cfg).run()

License: MIT
Author:  Masayuki Yamaguchi (Kyushu Univ./NAOJ) and the AJISAI development team
"""
# Re-exports from the implementation modules. Names live here in __init__.py
# so that ``from ajisai import X`` works regardless of the underlying file.
from .core import (
    # Main class and config
    AJISAI,
    AJISAIConfig,
    ImagingConfig,
    GainCalConfig,
    SelfcalStep,
    SelfcalSchedule,
    PlotConfig,
    FIXED_SCHEDULE_STEPS,
    # Entry point for a calling pipeline's measurement self-cal (ASEBI)
    selfcal_measurement,
    selfcal_amplitude,
    amplitude_closure_after,
    # gaincal that keeps the solutions of observations without a common antenna
    gaincal_every_observation,
    # MS helpers that the orchestrator uses internally
    list_target_fields,
    # Image / RMS helpers
    load_fits_image,
    compute_rms,
    compute_image_stats,
    # Refant selection
    select_refant,
    # Coordinate frame utility
    relabel_J2000_to_ICRS,
    # Self-cal bookkeeping and the final-image depth rule (pure functions)
    SOLVE_INFO_KEYS,
    final_depth_decision,
    aperture_flux_terms,
)
# The common phase of the phase tables, removed before applycal.
from .commonphase import remove_common_phase
# Data-driven solution intervals (pure numpy; see ajisai.solint).
from . import solint
# ML phase tables and per-antenna intervals of the later phase stages (pure numpy).
from . import mlphase  # noqa: E402
from . import perant  # noqa: E402
# The amplitude self-calibration stage of mode="data" (pure numpy).
from . import ampstage  # noqa: E402
# Diagnostic figures (CASA-independent; see ajisai.plotting).
from .plotting import (
    plot_refant_selection,
    plot_selfcal_summary,
    plot_selfcal_images,
    plot_from_workdir,
)

# Helpers re-exported directly from ms_utils for advanced use.
from .ms_utils import (
    get_array_info,
    get_on_source_time,
    get_median_frequency,
    get_baseline_at_percentile,
    get_baseline_lengths,
    get_antenna_positions,
    get_antenna_flag_stats,
    get_dish_diameter_m,
    get_uv_max,
    cell_from_umax,
    pick_cell_imsize,
    rad_to_radec_from_imfit,
    icrs_to_j2000,
)

#: The AJISAI version string.
__version__ = "0.3.4"
# ASEBI_API: the compatibility number of the interface an external calling pipeline (ASEBI) checks (see core.py).
from .core import ASEBI_API  # noqa: E402

__all__ = [
    "AJISAI",
    "AJISAIConfig",
    "ImagingConfig",
    "GainCalConfig",
    "SelfcalStep",
    "SelfcalSchedule",
    "PlotConfig",
    "FIXED_SCHEDULE_STEPS",
    "selfcal_measurement",
    "selfcal_amplitude",
    "amplitude_closure_after",
    "gaincal_every_observation",
    "remove_common_phase",
    "solint",
    "mlphase",
    "perant",
    "ampstage",
    "list_target_fields",
    "get_array_info",
    "get_on_source_time",
    "get_median_frequency",
    "get_baseline_at_percentile",
    "get_baseline_lengths",
    "get_antenna_positions",
    "get_antenna_flag_stats",
    "get_dish_diameter_m",
    "get_uv_max",
    "cell_from_umax",
    "pick_cell_imsize",
    "rad_to_radec_from_imfit",
    "icrs_to_j2000",
    "load_fits_image",
    "compute_rms",
    "compute_image_stats",
    "select_refant",
    "plot_refant_selection",
    "plot_selfcal_summary",
    "plot_selfcal_images",
    "plot_from_workdir",
    "relabel_J2000_to_ICRS",
    "SOLVE_INFO_KEYS",
    "final_depth_decision",
    "aperture_flux_terms",
    "__version__",
    "ASEBI_API",
]
