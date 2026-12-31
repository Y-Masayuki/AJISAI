"""
Full configuration template for AJISAI.

Set ``vis`` to run with the defaults. Change the settings you need.
Optional mask growth arguments appear in comments with their defaults.
See https://ajisai.readthedocs.io/en/latest/configuration.html

Run with the Python that has CASA (monolithic CASA's python3, or a Python with
modular CASA), or from inside the CASA prompt with
``exec(open("full_config_template.py").read())``.
"""
from ajisai import (
    AJISAI,
    AJISAIConfig,
    GainCalConfig,
    ImagingConfig,
    PlotConfig,
    SelfcalSchedule,
    SelfcalStep,
)

# --- Input data -------------------------------------------------------------
vis = "/path/to/data.ms"       # REQUIRED: a continuum-ready measurement set
field = None                   # Lowest populated ID. Set an ID, name or "*" for all fields.
projname = None                # MS stem plus _field<field> or _mosaic for explicit selectors
results_dir = None             # None = ./ajisai_<projname>/

# --- Imaging (tclean) -------------------------------------------------------
# Science CLEANs share the image geometry. Dirty images use one term.
# Restarts can reuse an existing CASA mask.
imaging = ImagingConfig(
    weighting="briggs",
    robust=0.5,
    uvtaper=(),                # e.g. ("1arcsec",), ("100klambda",), ("2arcsec", "0.5arcsec", "30deg")
    # Image geometry: None = derived from the data.
    cell=None,                 # e.g. "0.0062arcsec" or "6.2mas"
    imsize=None,               # N or (Nx, Ny); None = primary beam (smallest dish) down to 20%
    phasecenter=None,          # image centre, e.g. "ICRS 16h00m00s -30d00m00s"
                               # None = tclean's default (the first selected field's phase centre)
    cell_rule="umax",          # 1/(5 u_max), u_max = longest usable baseline x highest usable
                               # frequency / c, the largest over the windows
                               # "percentile" uses the predicted beam divided by cellpix
    cellpix=10,                # pixels per beam; cell_rule="percentile" only
    deconvolver="multiscale",  # "mtmfs" is used automatically when nterms > 1
    nterms=1,                  # > 1: mtmfs; statistics on .image.tt0
    reffreq=None,              # e.g. "227.0GHz"; None = middle of the frequency range
    scales=None,               # pixels; None = (0, b, 3b) from the measured beam b, whatever the mask
    gridder="standard",
    pbcor=False,
    parallel=False,            # mpicasa
    niter=50000,               # total budget at each requested CLEAN depth
    gain=0.1,
    cyclefactor=1.5,
    # CLEAN depth of the self-cal images:
    #   "pure_noise" uses threshold_nsigma x sigma_th from Q or V, falling back to dirty I RMS.
    #   "image_rms" (legacy v0.2): threshold_factor x off-source RMS of the previous image
    threshold_mode="pure_noise",
    threshold_nsigma=3.0,
    threshold_factor=1.0,
    # "subtract_i" fits the leakage of I into Q or V where |I| exceeds 5 times
    # its MAD-based standard deviation. "none" uses the raw Q or V MAD estimate.
    noise_leakage="subtract_i",
    # Final image of the best iteration: CLEAN 3 -> 2 -> 1 -> 0.5 sigma_th until the aperture
    # flux converges; () = no final image (final.* = best iteration's image, as in v0.2).
    final_depth=(3.0, 2.0, 1.0, 0.5),
    final_aperture_arcsec=None,     # None = the CLEAN mask region (5 beams without a mask)
    # The watch checks for oscillation, CASA divergence and runaway residuals.
    stall_check=True,
    stall_chunk_niter=1500,    # maximum iterations between checks (at least 1)
    stall_window=6,            # six qualifying increments need seven model flux samples
    stall_false_rate=0.01,     # upper limit on the noise exceedance probability inside the mask
    # Model images (one per Taylor term) the first CLEAN starts from (tclean startmodel), for an
    # image-only run after a small change of the data; ignored, with the reason recorded, when
    # their number or image size in pixels does not match. Cell and centre are not checked. () = none.
    startmodel=(),
    # "auto-multithresh" is the default on supported CASA versions (6.5+).
    # "interactive" needs a viewer. "user" needs a CRTF or mask image. "none" disables masking.
    mask_mode="auto-multithresh",
    user_mask=None,
    # "sfg" enables stage-wise growth with a user CRTF in data mode.
    # Observational validation is limited.
    mask_growth="off",
    # Optional ImagingConfig arguments for "sfg"
    # mask_growth_candidates=None,                 # CRTF or mapping by origin
    # mask_growth_search=(),                       # search scales in beams, e.g. (3, 9)
    # mask_growth_search_detached_at_level=False,  # classify at the higher level
    # auto-multithresh tunables (ALMA pipeline values for continuum)
    sidelobethreshold=2.0,
    noisethreshold=4.25,
    lownoisethreshold=1.5,
    minbeamfrac=0.3,
    growiterations=75,
)

# --- Gain calibration (gaincal / applycal) ----------------------------------
gaincal = GainCalConfig(
    gaintype="T",              # "T" averages the parallel hands for SNR | "G" (mode="fixed" only)
    minsnr=3.0,                # CASA gaincal floor. ML uses a table skeleton with minsnr=0.
                               # ML requires a valid solution, predicted SNR >= 5 and z_cv >= 2.
    minblperant=4,
    combine="scan",            # Data mode sets scan grouping by stage. "spw" forces combined windows.
                               # Both modes add "field" for joint multi-field solves.
    gaincal_interp="linear,linear",
    applycal_interp="linearPDperobs",  # "perobs": never interpolate across observations
    applymode="calonly",       # flagged solutions never flag the visibilities
    calwt=False,               # self-cal tables never change WEIGHT
    spwmap=(),                 # e.g. (0, 0, 0, 0) when combine includes "spw"
    # The rules of mode="data":
    spw_mode="auto",           # Stage 1 prefers separate windows and retries combined if G1 fails.
                               # Shorter stages start combined and test available alternatives.
                               # | "spw" | "all": that grouping for every stage (recorded as an override)
    stage1_per_polarisation=True,  # stage 1 and the constants stage per polarisation (gaintype "G")
                               # when the per-polarisation predicted SNR still passes G1; "T" otherwise
    phase_solver="ml",         # Eligible short stages use maximum likelihood. Constants use CASA.
                               # | "casa" (gaincal "p" with minsnr and the G1 gate)
    h3_rule="walk_ab",         # interval of a later stage: "walk_ab" (window walk on the held-out
                               # curve) | "ajisai" (rules A/B on the initial window)
    per_antenna="on",          # "on": each antenna gets the shortest interval at which its network
                               # Fisher SNR reaches 5, when the paired held-out test accepts it
                               # | "off": one interval for every antenna
    per_antenna_band_correction="one_sided",  # loss correction of the band-split held-out test of the
                               # per-antenna table: "one_sided" | "two_sided"
    phase_apply="linearPD",    # how a combined-spw phase table is applied: "linearPD" | "expanded"
                               # Expanded rows include frequency scaling. Keep linear or nearest timing.
    stage1_rule="per_part",    # "per_part": stage 1 solves the window groups (and hands, if G1 allows) on their own
                               # | "common_first": first one EB solution with spws and polarisations combined
)

# --- Self-calibration stages -------------------------------------------------
# Data mode refuses other steps than the default ones below. It tries up to three main phase stages, starting with
# one solution per EB. An accepted short stage with automatic grouping and multiple
# windows enables a constants stage and up to five re-solves. See docs/design.md.
# The default uses held-out data. Falling dynamic range can veto stages from stage 2.
# amplitude="conditional" tests amplitude gains after final imaging. "never" skips them.
# Fixed mode attempts each step and selects by quality_metric.
#   calmode: "p" (phase) | "a" (amplitude; phase is preserved) | "ap" (both)
#   solint accepts CASA intervals or "N*IT" (mean integration time, median INTERVAL fallback).
#   solnorm: True for amplitude steps, to limit changes of the flux scale
schedule = SelfcalSchedule(
    mode="data",
    amplitude="never",
    steps=(                    # mode="fixed" only (this is the v0.2 ladder)
        SelfcalStep("p", "inf",  label="phase_inf"),
        SelfcalStep("p", "6*IT", label="phase_6IT"),
        SelfcalStep("p", "3*IT", label="phase_3IT"),
        SelfcalStep("a", "inf",  solnorm=True, label="amp_inf"),
    ),
)

# --- Diagnostic figures (selfcal_images.png) --------------------------------
plots = PlotConfig(
    images_cmap="inferno",
    images_gamma=1.0,          # top row: power-law stretch (1 = linear)
    images_gamma2=0.3,         # second row; None draws one row only
    images_fov_beam_factor=10.0,    # half-width of the field shown = N x beam
    images_fov_radius_arcsec=None,  # overrides images_fov_beam_factor
    images_center="phase",     # "phase" (phase center) | "peak" (brightest pixel)
)

cfg = AJISAIConfig(
    vis=vis,
    field=field,
    projname=projname,
    results_dir=results_dir,
    imaging=imaging,
    gaincal=gaincal,
    schedule=schedule,
    plots=plots,
    # Phase shift (off by default). With phase_center=None the brightest pixel of the
    # dirty image becomes the phase center; or give (ra, dec, frame), frame "ICRS" or
    # "J2000", e.g. ("16:25:45.0", "-24:12:23.0", "ICRS") or
    # ("16h25m45.0s", "-24d12m23.0s", "ICRS"). Use colons, spaces or h/m/s
    # for RA in hours. Dec in degrees also accepts dots and uses d/m/s.
    # Both accept explicit deg or rad units.
    phase_shift=False,
    phase_center=None,
    # Reference antenna: "hybrid" (default) | "geometric_center" | "flag_stats"
    #                    | "manual" (set refant_manual)
    refant_strategy="hybrid",
    refant_manual=None,
    refant_flag_threshold=0.25,     # hybrid: nearest to the centre below this fraction (or of all with data, if none)
    # Off-source RMS: "sigma_clip_excl" (default) | "sigma_clip" | "mad"
    #                 | "annulus" (legacy; requires rms_target_radius_arcsec)
    rms_method="sigma_clip_excl",
    rms_exclude_beam_factor=5.0,    # sigma_clip_excl: exclude a central circle of N x beam
    rms_target_radius_arcsec=None,  # annulus: inner radius in arcsec (must enclose the source)
    rms_sigma=3.0,
    rms_maxiters=5,
    rms_min_beams=None,             # None = the 100-pixel minimum of sigma_clip_excl; a number (e.g. 10)
                                    # counts the outside of the exclusion circle in beam areas and,
                                    # below it, measures the residual image instead
    # Best iteration of mode="fixed": "dynamic_range" (default) | "peak_snr"
    # Data mode uses the last accepted stage, or the initial CLEAN if none pass.
    quality_metric="dynamic_range",
    on_iter_anomaly="log_only",     # the only value: an anomaly is recorded and warned about
    # For eligible pre-Cycle-3 ALMA data with J2000 codes, relabel a copy
    # as ICRS. The coordinates and the input MS stay unchanged.
    relabel_j2000_to_icrs=True,
    caller="user",                  # "user" | "asebi" (refuses interactive masking)
    # Evaluation only: how a stage of mode="data" is accepted. "heldout" (default) | "same_data_snr"
    # (applied when the image S/N of the data the gains were solved from rises; for benchmarks,
    # never a recommended setting)
    acceptance="heldout",
    verbose=True,
    show_banner=True,
)

aj = AJISAI(cfg).run()
print(aj.best_image, aj.best_metric_value)
print(aj.final_image, aj.final_ms)
