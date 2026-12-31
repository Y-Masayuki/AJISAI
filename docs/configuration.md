# Configuration reference

Use [`AJISAIConfig`](#ajisaiconfig) to set the input measurement set
and any options. Only `vis` is required. The example shows the defaults
for imaging, calibration, scheduling and plotting.

```python
from ajisai import (
    AJISAI, AJISAIConfig, ImagingConfig, GainCalConfig, SelfcalSchedule, SelfcalStep, PlotConfig,
)

cfg = AJISAIConfig(
    vis="/path/to/data.ms",
    imaging=ImagingConfig(),
    gaincal=GainCalConfig(),
    schedule=SelfcalSchedule(),
    plots=PlotConfig(),
)
AJISAI(cfg).run()
```

Only a fixed schedule needs `SelfcalStep` (see
[`SelfcalSchedule`](#selfcalschedule)).
See the [API reference](api/index.rst) for entry points and helpers.

For a first run, check `field` and `results_dir`. The default phase
schedule uses two tests. **G1** predicts the signal-to-noise ratio (SNR)
of antenna solutions from the model and visibility weights. CASA's
`minsnr` applies to its own solve. **G2** tests trial gains on data left
out of the fit. Its σ measures uncertainty in the change in log loss.
CLEAN uses a separate image noise estimate in Jy/beam.
See [how AJISAI chooses an interval](design.md#how-long-should-a-phase-solution-last).

## Full configuration template

Set `vis` in `examples/full_config_template.py` to run with the defaults.
The comments show alternatives, including three optional mask growth
arguments. Uncomment them inside `ImagingConfig` to customise the search.

```{literalinclude} ../examples/full_config_template.py
:language: python
```

## `AJISAIConfig`

### Required

`vis: str`
:   Path to a flagged, continuum-ready CASA MS directory with calibrated
    visibilities in `DATA`. See [Quickstart](quickstart.md) if they are
    in `CORRECTED_DATA`.

### Recommended (auto-derived if None)

`field: Optional[str] = None`
:   Use a field ID as a string or a field name. `None` selects the lowest
    populated `FIELD_ID` and warns if several are present. `"*"` selects
    all populated fields jointly. For multiple pointings, use
    `ImagingConfig(gridder="mosaic")`.

`projname: Optional[str] = None`
:   The default project name is the basename of `vis` without a
    trailing `.ms`; a `.ms` inside the name stays.
    An explicit selector adds `_field<field>`, or `_mosaic` for `"*"`.
    Include the field ID in custom names if field names repeat, and
    select such a field by its ID. A name selects the first match only.

`results_dir: Optional[str] = None`
:   Output directory. If `None`, AJISAI uses
    `./ajisai_<projname>/` under the current working directory.
    A run replaces the products of an earlier run there with its own;
    those it does not make itself can stay (see `best` in
    [Output artifacts](outputs.md)). It raises
    `ValueError`, before anything is written, when an input (`vis`,
    `startmodel`, `user_mask` or a file of `mask_growth_candidates`) is a
    file the run writes or removes, holds one or lies inside one; links are
    followed. `vis` may not lie in `intermediate/`, `diagnostics/` or
    `amplitude/` there, whatever its name. To self-calibrate the `final_selfcal.ms` of an earlier run,
    give another `results_dir`.

### Phase shift (off by default)

`phase_shift: bool = False`
:   Shift a single selected field to centre the target before self-calibration.
    Joint multi-field runs require `phase_shift=False`.

`phase_center: Optional[Tuple[str, str, str]] = None`
:   For `phase_shift=True`, supply `(ra, dec, frame)` to override the
    dirty-image peak. Use `"ICRS"` or `"J2000"`. Sexagesimal RA uses
    hours with colons, spaces or `h/m/s`. Dec uses degrees with colons,
    spaces, dots or `d/m/s`. Only Dec accepts dots between components.
    Both angles accept explicit units such as `"241.4deg"` or `"-0.42rad"`.

    ```python
    phase_center=("16:25:45.0", "-24:12:23.0", "ICRS")
    phase_center=("16h25m45.0s", "-24d12m23.0s", "J2000")
    ```

    The strings are converted to radians when the configuration is
    validated, and CASA receives only radians: CASA itself would read a
    `:`-separated declination as a time (`-24:12:23.0` as -363.1 deg, i.e.
    Dec -3.1 deg).

    :::{note}
    How the shift is done: the target is converted (with
    `casatools.measures`) into the frame of the field's `PHASE_DIR` in the
    working MS, `phaseshift` shifts the data and computes UVW, and then
    FIELD `PHASE_DIR`, `DELAY_DIR`, `REFERENCE_DIR` and `SOURCE.DIRECTION`
    are written with the target, each converted into its own frame
    (`ajisai.ms_utils.write_field_direction`). A SOURCE row shared with a
    field that was not shifted is left as it is. `fixplanets` is not used
    and no frame label is changed, so the written directions agree with the
    target to well below 0.01 mas for ICRS data and for genuine J2000 data
    alike. This says nothing about the accuracy of the target itself. The
    read-back offsets are recorded in `justification.json`
    (`derived.phase_shift.readback_offset_mas`).
    :::

### Strategy switches

`refant_strategy: str = "hybrid"`
:   Reference-antenna selection method. One of:

    - `"hybrid"` prefers antennas with a flagged fraction strictly below
      `refant_flag_threshold`. It chooses the one nearest the three-dimensional
      centroid of the antennas with data. If none pass, it uses geometry alone.
    - `"geometric_center"` uses distance to that centroid.
    - `"flag_stats"` selects the lowest flagged fraction.
    - `"manual"` uses `refant_manual`.

`refant_flag_threshold: float = 0.25`
:   Flagged fraction threshold for the hybrid rule.

`refant_manual: Optional[Union[str, int]] = None`
:   Give an antenna name or integer row ID for manual selection. When a
    name matches several rows, AJISAI applies the hybrid rule to those
    with data.

`rms_method: str = "sigma_clip_excl"`
:   Controls image statistics, dynamic range and the previous-image
    RMS used by `threshold_mode="image_rms"`. The default `"pure_noise"`
    threshold uses `threshold_nsigma × sigma_th`. The default RMS method
    clips pixels outside a central exclusion circle. Alternatives are
    `"sigma_clip"`, `"annulus"` and `"mad"`.

`rms_target_radius_arcsec: Optional[float] = None`
:   For `"annulus"`, give a positive inner radius enclosing the source.
    The outer radius is 0.4 times the image width. AJISAI uses the standard
    deviation of finite pixels in this annulus. With fewer than 100 it
    falls back to the MAD-based standard deviation of all finite pixels.
    Other methods ignore the radius and issue a warning. The radius appears
    in `input_config` and in RMS details where available.

`rms_exclude_beam_factor: float = 5.0`
:   For `rms_method="sigma_clip_excl"`: the radius, in beams, of the circle
    about the image centre that is left out before the clipping. The same
    circle is the aperture of the final image's flux test when there is no
    CLEAN mask (see `final_aperture_arcsec`).

`rms_sigma: float = 3.0`
:   Clipping threshold in standard deviations for `"sigma_clip_excl"`
    and `"sigma_clip"`. Above √3, AJISAI divides the clipped standard
    deviation by a Gaussian correction factor (0.98485 at 3). At or below
    √3 the factor is 1. See `clip_correction` in the RMS details.

`rms_maxiters: int = 5`
:   Maximum number of clipping iterations of `"sigma_clip_excl"` and
    `"sigma_clip"`.

`rms_min_beams: Optional[float] = None`
:   Minimum size of the region `"sigma_clip_excl"` measures. `None`
    (default): at least 100 pixels outside the exclusion circle, otherwise
    the MAD of every finite pixel (source included) is used and the reason
    recorded. A number (10 is the design's value) counts the outside of the
    circle in beam areas instead and, below it, measures the residual image;
    when that is too small as well the RMS is NaN, so the image has no
    dynamic range and the DR veto does not act on it.

`quality_metric: str = "dynamic_range"`
:   Fixed mode maximises `"dynamic_range"` (peak divided by off-source
    RMS) or `"peak_snr"` (also `"snr"`), the peak over the same RMS. When no
    stage has a finite value, AJISAI selects none, records the reason in
    `best` and writes no final products. A fixed schedule without steps
    selects stage 0 even if its metric is unavailable. Data mode uses the last accepted stage, or
    stage 0 if none pass. From stage 2, a strictly lower image dynamic
    range than the previous applied stage vetoes acceptance when both
    measurements are finite.

`on_iter_anomaly: str = "log_only"`
:   Controls anomaly reporting. `"log_only"`, the only value, records the
    anomaly and warns; any other value raises `ValueError`. Independent rules can stop the run for missing solutions, veto a
    stage or undo pending mask growth.

### Data hygiene

`relabel_j2000_to_icrs: bool = True`
:   AJISAI never writes to the input MS. When this is `True` and the input
    carries J2000 frame codes, a copy (`intermediate/input_icrs.ms`) is
    relabelled J2000 -> ICRS (the frame code only; coordinates are not
    converted) and used as the working MS, but only for ALMA data observed
    before Cycle 3 (2015-10-01), whose J2000 label sits on ICRS numbers
    (ALMA knowledgebase). The earliest observation decides
    for the whole MS, so do not rely on it for an MS that joins data from
    before and after that date. Any other J2000 label (not ALMA, observed on or
    after 2015-10-01, or with an unknown start) is taken as genuine J2000: it is
    kept, the input is read directly, and AJISAI warns and records why
    (`derived.working_vis.relabel_caveat`); relabelling genuine J2000
    numbers as ICRS would move them by the frame bias (up to about 23 mas).
    Set `False` to disable relabelling.

`caller: str = "user"`
:   Who drives the run: `"user"` (standalone) or `"asebi"` (the ASEBI
    pipeline). With `"asebi"`, `mask_mode="interactive"` and any
    `tclean(interactive=True)` are refused (viewer-free operation).

### Evaluation-only switch

`acceptance: str = "heldout"`
:   How a stage of `SelfcalSchedule(mode="data")` is accepted. `"heldout"`
    (default): the held-out rule described under
    [`SelfcalSchedule`](#selfcalschedule). `"same_data_snr"`: a stage is
    applied when the image S/N of the data the gains were solved from
    rises; the held-out decision is still computed and recorded
    (`selection["acceptance"]["heldout_would_be"]`). Only the
    acceptance changes: the choice of the interval (G2) and the per-antenna
    test still use held-out data. The same-data S/N is biased upwards by
    noise fitting, so this is a setting for benchmarks, never a recommended
    one. `mode="fixed"` has no held-out test and accepts only `"heldout"`.

### Misc

`verbose: bool = True`
:   Print progress to stdout while running.

`show_banner: bool = True`
:   Print the AJISAI ASCII banner at the start of `run()`. Disable for
    batch jobs that loop over many fields.

## `ImagingConfig`

### CLEAN parameters

`robust: float = 0.5`
:   Briggs robust parameter (passed to `tclean`).

`weighting: str = "briggs"`
:   Visibility weighting scheme.

`niter: int = 50000`
:   Total CLEAN iteration budget at one requested depth. The convergence
    watch divides it into calls of at most `stall_chunk_niter` iterations.

`startmodel: Tuple[str, ...] = ()`
:   Initial model images for the first CLEAN, one per Taylor term.
    These allow re-imaging after a small change in the data. If the
    image size or term count differs, AJISAI ignores the models and
    records why in `derived.startmodel`. The default supplies no model.

`stall_chunk_niter: int = 1500`
:   Maximum iterations per call when watching convergence. Smaller chunks
    allow earlier detection at the cost of more restarts. At least 1.

`stall_check: bool = True`
:   With the watch enabled, AJISAI reads the CASA minor-cycle log after
    each chunk. It checks for oscillating model flux, CASA divergence
    stops and runaway residuals. A stopped self-calibration CLEAN normally
    raises `RuntimeError`. When mask growth caused the stop, AJISAI can undo
    the growth and retry once. A final CLEAN stops with a warning and
    records the diagnosis. Disabling the watch allows one call per depth.

    When the log gives readable cycles, the residual test compares peak
    residuals across calls. The reference
    is the larger of the dirty peak and the first starting peak when the
    CLEAN starts from the data. A nonfinite residual or one above ten
    times the reference stops the CLEAN. The test includes the last major
    cycle of a call. Nonfinite model or Taylor-term flux in the log can
    also signal a runaway. If a call iterates without readable cycles,
    the watch can report `judged: false` and a reason. When AJISAI can read
    the final residual peak, it also checks that peak, against 1000 times
    the dirty peak if no cycle of the whole CLEAN was readable, otherwise
    against ten times the reference.

    Each final depth step checks the aperture flux and any watch result.
    After the depth loop, AJISAI checks the exported image for runaway
    even if the watch was disabled. It checks for infinite peak or RMS,
    a peak above 1000 times the dirty peak or RMS above a million times
    the dirty RMS. The [flux checks](outputs.md) also catch nonfinite
    fluxes and excessive absolute model or corrected flux.
    A runaway final image has `made: false`. The top-level `final.image`
    and `final.fits` then use the selected stage image. A limit cycle or
    CASA divergence stop alone can leave a delivered image marked
    unconverged. See `final_image.stall`.

`stall_window: int = 6`
:   Number of consecutive qualifying increments in total model flux.
    With the default, six increments from seven samples must alternate
    in sign. Each must reach 12% of the largest absolute flux in the window.

`stall_false_rate: float = 0.01`
:   Upper limit on the probability that noise alone exceeds the peak
    threshold inside the mask, for independent Gaussian beams. Only cycles
    starting at or above this floor count in the oscillation test. The separate
    CASA divergence test ignores a stop if the lowest starting peak fell below
    this floor. The residual runaway test has no noise floor.

`gain: float = 0.1`
:   CLEAN loop gain. The default is 0.1.

`cyclefactor: float = 1.5`
:   tclean cycle factor.

`threshold_mode: str = "pure_noise"`
:   `"pure_noise"` sets the initial and iteration thresholds to
    `threshold_nsigma × sigma_th`. AJISAI estimates `sigma_th` once
    from dirty Q, `(XX-YY)/2`, or dirty V, `(RR-LL)/2`, with the selected
    leakage correction. Unless every window has XX and YY, or every
    window RR and LL, it uses the
    RMS of dirty Stokes I measured with `rms_method`, which can include
    source emission and sidelobes.
    `"image_rms"` uses `threshold_factor` times the previous image RMS.

`threshold_nsigma: float = 3.0`
:   Multiple of sigma_th for `threshold_mode="pure_noise"`. CLEANing the
    self-calibration models deeper puts noise into the model, which the next
    gain solve then fits.

`threshold_factor: float = 1.0`
:   Multiple of the previous image's RMS for `threshold_mode="image_rms"`.

`noise_leakage: str = "subtract_i"`
:   The Stokes I leakage in the image of sigma_th. When the amplitude
    scales of the two parallel hands differ (`XX = (1 + a) I`,
    `YY = (1 - a) I`), `(XX-YY)/2` holds `a` times the Stokes I dirty image
    with all its sidelobes, and its MAD exceeds the noise (TW Hya demo data:
    `a = 0.107`, 2.33 against about 1.4–1.5 mJy/beam, so without the
    correction a 3 sigma_th CLEAN would stop near 5 times the noise).
    `"subtract_i"` (default): the copy is measured as `a_hat = sum(Q
    I)/sum(I^2)` where the absolute dirty Stokes I value exceeds five times its
    MAD-based standard deviation on the same grid. There the source dominates,
    so noise that is correlated between I and Q (hands of different gains or
    different system temperatures) has little weight in `a_hat`. With fewer than
    50 such pixels the copy is not measured and sigma_th is the MAD of Q (a weak
    source leaves too little copy to matter; no warning). Otherwise, with
    `d` the MAD-based std of `Q - a_hat I`, the noise is estimated as
    `d/sqrt(1 + a_hat^2)` (the hands differ in their signal only and have
    independent noise of the same size) or as
    `d sqrt(1 + a_hat^2)/(1 - a_hat^2)` (the hands' gains differ and scale
    their noise too). sigma_th is the second, the larger one (a higher
    sigma_th CLEANs less deep), and never above the MAD of Q. Another noise
    ratio of the hands can put the noise outside this band. The band is
    1.023 wide at `a_hat = 0.107` (TW Hya demo data: 1.549 to
    1.585 mJy/beam, sigma_th 1.585 mJy/beam). Without leakage `a_hat` is
    near 0 and the value is the MAD of Q (within 0.05 % in two observed
    data sets). The raw MAD, `a_hat`, the number of pixels it was
    fitted on, both estimates and the value used are recorded in
    `justification.json["derived"]["sigma_th"]["leakage"]` (see
    [Output artifacts](outputs.md)); when no I image of the same grid is
    available or `a_hat` is not a finite value between -1 and 1, the raw
    MAD is used, the reason recorded and a warning given. A leakage that
    differs between antennas or with time, a difference image made by flags
    in one hand only, and polarised emission of another shape than I, are
    not removed. `"none"` uses the raw MAD estimate of dirty Q or V.

`final_depth: Tuple[float, ...] = (3.0, 2.0, 1.0, 0.5)`
:   Final CLEAN thresholds in units of `sigma_th`. The first final image
    uses `final_selfcal.ms`. Conditional amplitude calibration can trigger
    another final CLEAN on the amplitude-stage MS. An empty tuple disables
    final imaging and uses the selected stage image for `final.*`.

    Each depth measures `F_corr = F_model + F_unc`. The correction sums
    residual flux divided by the integrated dirty beam for each measurable
    aperture part. AJISAI estimates `sigma_F` from the residual noise
    autocorrelation outside the aperture expanded by three beam FWHMs.
    If this fails, it warns and uses the one-beam formula. See
    [Output artifacts](outputs.md) for the estimates and fallback.

    The convergence width is `max(3 sigma_F, 0.01 × abs(F_corr))`.
    CLEAN can stop at the first depth if `abs(F_unc)` is within this width.
    It also stops if the absolute change in `F_corr` is within the width.
    With no measurable part, only the change in `F_model` counts and the
    width is 1% of its magnitude. AJISAI warns if the last depth fails
    to converge or the absolute restored-flux bias exceeds the width.

`final_aperture_arcsec: Optional[float] = None`
:   Radius (arcsec, about the phase center) of the aperture for the final
    image's flux test. `None`: the CLEAN mask region, or a circle of
    `rms_exclude_beam_factor` beams when there is no mask.

`deconvolver: str = "multiscale"`
:   Science CLEANs with `nterms > 1` use `"mtmfs"`. They retain the
    chosen scales for `"multiscale"` and `"mtmfs"`. Other choices use
    `[0]` for multi-term imaging. With one term, `"mtmfs"` runs as
    `"multiscale"` and the image has no Taylor-term suffix.

`gridder: str = "standard"`
:   tclean gridder.

`pbcor: bool = False`
:   Whether tclean also makes a primary-beam corrected image. The
    statistics, the reported fluxes and `final.*` always use the uncorrected
    image.

`parallel: bool = False`
:   Run tclean in parallel mode (mpicasa).

`uvtaper: Tuple[str, ...] = ()`
:   uvtaper passed to tclean, e.g. `("1arcsec",)`, `("100klambda",)`,
    `("2arcsec", "0.5arcsec", "30deg")`. Tapering changes the predicted
    beam. Only `cell_rule="percentile"` uses that beam to derive the cell.
    See [Output artifacts](outputs.md) for the beam check.

`nterms: int = 1`
:   Number of Taylor terms for science CLEANs. Multi-term imaging uses
    `"mtmfs"` and measures statistics on `.image.tt0`. Dirty and reference
    images use one term. Standard gridding predicts the model with `ft`
    using all terms. Other gridders use `tclean(savemodel="modelcolumn")`.

`reffreq: Optional[str] = None`
:   Set the Taylor expansion frequency for `mtmfs`, e.g. `"227.0GHz"`.
    CASA defaults to the middle of the frequency range. Dirty images
    and single-term science images keep the data band as their axis.

### Image geometry

`cell: Optional[str] = None`
:   Pixel size for science imaging, e.g. `"0.0062arcsec"` or `"6.2mas"`.
    With `None`, AJISAI uses `cell_rule`.

`imsize: Optional[Tuple[int, ...]] = None`
:   Give `N` or `(Nx, Ny)` in pixels. The default covers the smallest
    dish's primary beam to 20% response (80% attenuation). AJISAI rounds
    up to an even 5-smooth size and uses 12 m as the fallback dish size.

`phasecenter: Optional[str] = None`
:   Set the image centre with a CASA direction string such as
    `"ICRS 16h00m00s -30d00m00s"`. By default, `tclean` uses the phase
    centre of the first selected field. Set an explicit centre for a
    mosaic if the first pointing is off centre.

`cell_rule: str = "umax"`
:   The default `"umax"` uses `cell = 1/(5 u_max)` radians. Within each
    spectral window, convert the longest usable projected UV distance to
    wavelengths at its highest unflagged frequency. Take the largest
    result across windows. AJISAI truncates the cell to four significant
    figures and sizes the image at the lowest frequency. `"percentile"` (legacy,
    v0.2): the synthesized beam from the 90th-percentile baseline at the
    median frequency (tapered by `uvtaper`), divided by `cellpix` and rounded
    to 2 significant figures. With a strong `uvtaper` the `"umax"` cell
    still samples the untapered `u_max`; use `"percentile"` or an explicit
    `cell` for heavily tapered images.

`cellpix: int = 10`
:   Number of pixels per synthesized beam for `cell_rule="percentile"`.

`scales: Optional[Tuple[int, ...]] = None`
:   Scales in pixels for `"multiscale"` or `"mtmfs"`. Other configured
    deconvolvers use `[0]` when forced to multi-term CLEAN. `None` selects
    `[0, 1, 3] x b` with `b` the dirty-image beam FWHM in pixels. Which
    scales serve a source best depends on its structure; a caller that knows
    the source gives its own (e.g. `ajisai.core.multiscale_scales`, the ladder
    `0, b, 3b, 9b, ...` up to the largest scale that fits a mask region; CASA
    ignores scales too large for the mask). Then, given or derived,
    every scale whose scale-PSF (the dirty PSF convolved twice with CASA's
    component) does not peak at the component's own position is dropped.
    This happens when the uv coverage hardly sees the scale. When its
    largest sidelobe is negative, CASA's multiscale minor cycle refuses to
    start and the CLEAN leaves no component. Dropped scales are recorded
    (`derived.scales.psf_check`); a dropped given scale is warned about.
    The test does not measure the shortest baseline, and a scale that passes
    can still be poorly constrained.

### Masking

`mask_mode: str = "auto-multithresh"`
:   How AJISAI builds the CLEAN mask.

    `"auto-multithresh"`
    :   Automatic threshold-based masking is the default on supported
        CASA versions (6.5 and later).

    `"interactive"`
    :   After noninteractive dirty imaging, the initial CLEAN requests
        the CASA viewer. Later iterations can reuse the saved mask.
        Interactive mode always issues a compatibility warning. Check
        the reported version. The viewer was removed in CASA 6.7.
        Refused (`ValueError`) when `AJISAIConfig.caller="asebi"`.

    `"user"`
    :   Give `user_mask` a CRTF region file starting with `#CRTF` or a
        CASA mask image. This initialises science CLEANs. Dirty imaging
        and prediction have different requirements. A restart can reuse
        an existing CASA `.mask` image.

    `"none"`
    :   No mask at all. Rarely useful.

`user_mask: Optional[str] = None`
:   Path to a CRTF region file or a CASA mask image. Required when
    `mask_mode="user"`.

`mask_growth: str = "off"`
:   Growth of the user mask during self-calibration. Simulations without
    detectable emission showed no growth. On one observed execution block,
    the mask grew onto real emission and gave the same imaging results.

    `"off"`
    :   Use the original mask to initialise applicable CLEANs.

    `"sfg"`
    :   Stage-wise floor-gated mask growth (SFG) requires `mask_mode="user"`,
        a CRTF file and `SelfcalSchedule(mode="data")`. AJISAI copies
        the CRTF to `intermediate/user_mask_sfg.crtf`. Science CLEANs can
        start with that copy and reuse a CASA mask on restart.
        After each accepted stage (stage k >= 1
        with status `"ok"`) it reads that stage's residual
        (`clean_sc<k>.residual`, `.tt0` for mtmfs, in the units tclean
        writes, with the restoring beam of `clean_sc<k>.image`; only its
        pixels inside the residual's pixel mask, tclean's pblimit cut, count).
        Without a search, the attached-growth rule looks for persistent
        emission touching the current mask. It uses the following tests.

        * at 1 and 3 restoring beams (the scales of the self-calibration's
          multiscale CLEAN), the residual smoothed to that beam;
          `sigma_f` its robust rms outside the mask grown by one beam;
        * the level `max(3, |min_f| + 1) sigma_f`, with `min_f` the most
          negative smoothed value, in units of `sigma_f`, in a band of 3
          smoothed beams around the mask (calibration errors leave negative and
          positive artefacts of the same size near a bright source);
        * an attached part must cover at least half a smoothed beam.
          This rule excludes detached parts. Explicit candidates undergo
          separate validation even when the search is off.
        * **persistence**: a part is added only when it overlaps a part
          found at the previous accepted stage; **settled calibration**: no
          part is added while the stage image's peak changed by 2 % or more
          from the previous accepted stage;
        * a part found at 1 beam is grown by one beam; a part found at 3
          beams is added as found (its smoothed contour already lies
          outside the emission); nothing is added where the residual has no
          data.

        Later CLEANs can start with the grown copy. A growth is **confirmed**
        only when a later stage whose gains were solved with the grown model
        is accepted (the second accepted stage after the growth: the first
        one's gains still came from the model before the growth); no other
        growth is made while one is pending. When a stage is not accepted
        while a growth is pending (`"rejected"`, `"anomaly"`, `"skipped"`),
        when the stage loop ends (before the final image) or the run stops,
        the pending growth is undone and the mask does not grow again in
        that run. When a stage CLEAN stops (the CLEAN watch or the runaway
        test) in a grown mask (pending or confirmed), the copy is written
        back and that CLEAN is redone once in the previous mask (`checks`
        entry `sfg_redo`). Every version is kept (`user_mask_sfg.crtf.orig`,
        `user_mask_sfg.crtf.stage<k>`). Each stage record in
        `justification.json` has `mask_growth` (per scale sigma,
        `min_sigma`, `level_sigma` and the parts; the gates; added beams;
        mask beams before and after; confirmed, reverted and why; the
        CRTF against the mask the stage's CLEAN used) and the `stage`
        progress event a compact copy; `justification["mask_growth"]` holds
        the rule, the versions, what was confirmed or undone and why the
        growth stopped.

`mask_growth_search: Tuple[int, ...] = ()`
:   With SFG, give smoothing factors in restoring beams, such as `(3, 9)`.
    An empty tuple disables the search. When active, the search replaces
    the attached-growth rule. It looks for parts touching the mask above
    `max(3, |min| + 1)` times the noise. Detached peaks must
    exceed the negative floor `|min| + 1` and reach `T_f`, both in noise units.
    With `N` the searched area in smoothed beams and `u = sqrt(2 ln N)`, `T_f`
    is the largest of 3, `u + 3π/(sqrt(3) u)` and the highest absolute value of
    the smoothed noise image outside the mask grown by one beam. For `N` of 1
    or less `T_f` is infinite. Each region grows by one beam. The `search` record
    gives the noise, minimum, floor, threshold and regions for each factor.

    After clipping, each part needs variance support. At one and three
    beams, compute `z_s = (mean((r_s / sigma_s)^2) - 1) × sqrt(N_s / 2)`.
    Here `N_s` is the area in smoothed beams, at least one. The noise
    estimate excludes search pixels. The larger score must reach 3.
    Growth waits until after the first accepted stage, until the image
    peak settles and until any pending growth is resolved.

`mask_growth_search_detached_at_level: bool = False`
:   A component at 3σ may touch the mask while a part at the higher
    threshold does not. Set this option to test that part as detached.
    It must pass the peak and floor tests.
    A detached part has no minimum size at this step. The record identifies
    the rule as `attached`, `detached` or `detached_at_level` and gives
    totals in `taken_by_rule`.

`mask_growth_candidates: Optional[Any] = None`
:   Supply a CRTF of candidate regions or a `dict` `{origin: CRTF}`.
    Each origin's parts face clipping, variance support and validation
    separately. This works with or without a search. The default supplies
    no candidates.

**Candidate clipping**

AJISAI smooths the restored image to three beams, selects pixels at
or above twice the noise and grows the region by one beam. It estimates
noise from the matching smoothed Q or V reference outside the mask grown
by one beam. The residual can replace a missing restored image or noise
reference. The clipping record identifies the inputs used.

Each remaining 8-connected piece is tested separately. Records include
`n_pix_before_clip`, `clip_k` and, for removed parts, `clipped_away`.
The `added_crtfs` record lists `user_mask_sfg.crtf.stage<k>.added_<origin>.crtf`
files by origin, including `sfg` for attached growth, `search` for search
results and `holes` for filled holes.

### Stage-growth validation

AJISAI ranks search and caller-supplied parts that pass
the clip and variance-excess support test by local significance. A
detached part must reach 4.5 times the local RMS in the full residual.
The split-data test distributes the execution blocks of each array
configuration between two halves. For a configuration with one execution
block, it splits the scans by time. When that block has only one scan,
standalone AJISAI records the reason and skips the detached part.
Each half must have a peak of at least
2.5 times its local RMS inside the part and within one smoothed-beam FWHM
of the full-data peak.
The two integrated fluxes must agree within three combined standard
errors. Attached parts require variance support.

A calling pipeline such as ASEBI can supply the stage halves through
`AJISAI(config, halves=...)` or `selfcal_measurement(..., halves=...)`.
The callable takes the stage image path and a temporary directory and returns
`(residual_a, residual_b, psf_paths)`. Both D−M planes use the stage image's
grid and beam area. The three PSF paths are in full-data, half A, half B
order and remain available through the stage's retests.

AJISAI subtracts an accepted detached part. It subtracts an accepted
attached part only when more candidates need testing. For subtraction,
it first fits a point at the native full-residual peak.
If the remaining positive peak or integrated residual within the accepted
part reaches local significance 4.5, it fits a nonnegative sky model on that
footprint through the measured full-image PSF. It subtracts the shared shape
through each image’s own PSF from the full residual and both half-data
residuals. Each image supplies its own amplitude at the shared peak for a
point or its own fitted scale for a resolved source. AJISAI repeats any stage search, reapplies the clip and
repeats the support tests before reranking the remaining candidates on
the updated residuals. Caller-supplied regions keep their input footprints
and are tested again. If PSF subtraction fails, the remaining candidates
are rejected. The candidate records include the `detached_gate` or
`psf_retest` decision and the reason for any rejection.

This retest takes place within one stage's growth decision. A change to
the CRTF remains pending until the gains solved with the grown model are
accepted, as described under `mask_growth`.

### auto-multithresh tunables

AJISAI passes these five settings to CASA's auto-multithresh. The defaults
follow the ALMA pipeline recommendations for continuum imaging.

`sidelobethreshold: float = 2.0`
:   Multiple of the sidelobe level.

`noisethreshold: float = 4.25`
:   Multiple of the image noise.

`lownoisethreshold: float = 1.5`
:   Multiple of the noise down to which a mask can grow.

`minbeamfrac: float = 0.3`
:   Smallest region kept, as a fraction of the beam area.

`growiterations: int = 75`
:   Largest number of growth iterations.

## `GainCalConfig`

`minblperant: int = 4`
:   Minimum number of baselines required per antenna for a gain solution.

`minsnr: float = 3.0`
:   SNR floor for CASA `gaincal` solutions. Data mode also flags individual
    solutions below the predicted SNR threshold of 5 (G1). For maximum
    likelihood (ML), `gaincal` builds the table with `minsnr=0`. ML keeps
    valid solutions with predicted SNR ≥ 5 and `z_cv ≥ 2`. Flag fractions
    are available for measured solutions. An unsuccessful attempt can
    lack a solve record. With `applymode="calonly"`, a flagged gain contributes
    no correction and does not flag the data. CASA then applies the solution
    of the other antenna of the baseline alone. The held-out test treats a
    baseline with one solved antenna the same way.

`gaintype: str = "T"`
:   gaincal gain type. `"T"` averages parallel-hand polarizations for
    improved SNR; `"G"` solves them independently. `mode="data"` requires
    `"T"` here; it solves stage 1 and the constants stage per polarisation
    (`"G"`) by itself when the per-polarisation SNR passes G1
    (`stage1_per_polarisation`).

`combine: str = "scan"`
:   Fixed mode uses this combination in `gaincal`. Data mode combines
    scans for a solution per execution block (EB) and keeps them separate
    for scan and shorter intervals. Including `"spw"` forces combined
    spectral windows and overrides `spw_mode`. In both modes AJISAI appends
    `field` when solving several fields jointly.

    One call solves all EBs. gaincal can flag every solution of an EB
    that shares its window numbers but no antenna with the previous EB
    (12 m and 7 m arrays at the same frequencies). For a multi-observation
    solve, AJISAI retries only observations with a window label that has
    measured SNR and no unflagged solution. It replaces that observation's
    rows only if it recovers solutions without losing any in the counts
    per observation and window (per observation for combined windows).
    See `calls` and `recovered` under `casa_references` in the
    [stage records](outputs.md). A loss confined to some scans of a
    window with other usable solutions can still go unrecovered.

    In data mode, AJISAI derives the application map from the window
    labels in each observation's gain table, including flagged rows.
    If no single map works, it applies the gains per observation.
    Fixed mode uses the configured `spwmap`.

`spw_mode: str = "auto"`
:   In data mode, automatic grouping separates instrumental offsets from
    atmospheric phase changes. Stage 1 prefers one solution per EB per
    window. If no such candidate passes G1, AJISAI retries G1 with all
    windows combined. It uses the combined solve if that passes and
    records the test in `selection.stage1_spw_fallback`.

    Shorter stages start with the windows combined. At the chosen interval,
    AJISAI scores available per-window and per-baseband alternatives on
    the same held-out data. It skips the baseband test if the basebands
    are unknown or there is only one. Each alternative first has to pass
    G1 with its own solutions. A replacement requires an increase
    in corrected coherence over the combined solution greater than
    `max(2σ, 0.001)` with a finite positive paired uncertainty; if both
    alternatives pass, the larger increase is used. The separate phase
    acceptance rule still applies.

    With multiple windows and an accepted short stage, automatic grouping
    tries one constants stage (one solution per EB per window). After an
    accepted constants stage, AJISAI can re-solve those constants up to
    five times against successive updated models. A failed re-solve
    ends this sequence. `"spw"` forces separate windows without a stage-1
    fallback, as long as `combine` does not include `"spw"`. `"all"` forces
    combined windows.

    In a combined table the reference frequency is the bandwidth-weighted
    mean centre frequency of the windows with data in each EB and group.
    AJISAI writes this to `CHAN_FREQ` for the label window in
    `SPECTRAL_WINDOW`. The held-out evaluation and `linearPD` scale phase
    by `nu_s / nu_ref`. A combined phase table therefore needs an
    `applycal_interp` with `PD` or `phase_apply="expanded"`.

`stage1_per_polarisation: bool = True`
:   (`mode="data"`) Solve stage 1 and the constants stage with
    `gaintype="G"` (one phase per polarisation: the instrumental offsets
    differ between polarisations) when the per-polarisation predicted SNR
    (the combined SNR divided by sqrt 2) still passes G1; `"T"` otherwise.
    This approximation assumes two equally sensitive parallel hands.
    Even if only one hand is recorded, a G table is gated at the
    combined prediction divided by sqrt 2, which can reject usable solutions.
    AJISAI warns in this case. The short stages use `"T"`.

`phase_solver: str = "ml"`
:   In data mode, eligible later short stages use ML phase solutions.
    The solver runs up to 200 iterations and stops early when its maximum
    change falls below the tolerance. A solution that reaches the limit is
    used as it is. On extended sources, where few baselines link the inner
    and the outer antennas, this can concern many solutions; in our tests
    on held-out data they were no worse than solutions iterated to
    convergence. The solver uses the ML loss table and
    writes unit phasors, flags and cross-validated SNR into a CASA table.
    Each band half is tested with phases from the other half. See `minsnr`
    for the gates. AJISAI checks the table against the solutions and
    can fall back to CASA if the check fails.

    `"casa"` uses phase-only `gaincal` with `minsnr` and G1. Stage 1 and
    all constants solves use CASA. If the band cannot be split for ML,
    AJISAI uses CASA and records the reason in `selfcal.ml_unavailable`.

`h3_rule: str = "walk_ab"`
:   In later data-mode stages, rule A chooses the largest corrected
    improvement. Rule B starts with the lowest uncorrected held-out
    loss among the candidates with a usable score and moves one interval
    shorter if possible.

    `"walk_ab"` starts near the predicted best interval. It also considers
    the EB and rule B's candidate. If rule A picks an edge of the tested
    intervals, AJISAI tries the next interval in that direction. It
    checks longer intervals first, then shorter ones. `"ajisai"` keeps
    the initial set. AJISAI takes the longer of the two rules' choices,
    or rule A if the split cannot score rule B's choice. See `selection.h3`.
    Acceptance requires a corrected gain greater than 1σ with finite σ ≥ 10⁻¹⁰.
    The loss table starts at an SNR of 2. A candidate is not scored, and
    not applied, when solutions of its training data below that SNR would
    change the loss correction by more than 0.001. An antenna without a
    solution is not corrected and does not count.

`per_antenna: str = "on"`
:   Later ML stages with combined windows can assign a different
    interval to each antenna. Starting at the stage interval, AJISAI
    tries longer candidates up to the scan. It takes the shortest one
    whose median network Fisher SNR (`fisher_w`) is at least 5. This SNR uses
    model power and weights. An antenna that never passes keeps the
    previous correction. The reference antenna keeps the stage interval.

    AJISAI compares this assignment with a uniform interval on held-out
    data. Both the corrected difference and σ must be finite, with σ
    positive. The difference must exceed 1σ. There is no absolute floor.
    For an accepted assignment, AJISAI applies one ML table per interval
    together with `calonly`, in one `applycal` call unless observations need
    separate calls. Each table has unflagged
    solutions only for its assigned antennas. See `selection.per_antenna`
    and `solve.tables`. Use `"off"` for a uniform interval.

`per_antenna_band_correction: str = "one_sided"`
:   The band split requires a median scan shorter than four integrations
    and available frequency halves. For antennas that changed interval,
    `"one_sided"` corrects only the new table's terms for training loss.
    `"two_sided"` also corrects the uniform table's terms. The one-sided form
    can slightly favour the new intervals. This split compares whole windows,
    so an EB with a single window keeps the uniform interval. AJISAI records
    both differences and uses the configured one. The time split always
    corrects both tables.

`phase_apply: str = "linearPD"`
:   (`mode="data"`) How a combined-spw phase table is applied. `"linearPD"`
    (default): the table with the label `spwmap` and `linearPD`, whose phase
    interpolation depends on the CASA version (6.7.4 unwraps each antenna's
    solutions in time; 6.5.x and 6.7.0 interpolate the wrapped difference).
    `"expanded"`: the table is expanded to one row per data spw with the
    phase scaled by `nu_s / nu_ref`. AJISAI uses the identity map and
    keeps the selected time interpolation (linear or nearest). It removes
    `PD` to avoid scaling twice. See `solve.tables` for the expanded tables.
    The scaled phases are written between -180 and 180 degrees. Where two
    adjacent solutions lie on either side of that limit, a window can
    interpolate the other way round than the combined table.

    With `"linearPD"` in CASA 6.7.4, a jump of more than 180 degrees between
    adjacent solutions of an antenna adds or removes one turn. That turn stays
    in all its later solutions of the same observation until another jump
    cancels it. In window `s` each turn shifts the applied phase by
    `360 |nu_s / nu_ref - 1|` degrees, for example 23 degrees in a window
    15.5 GHz from a reference frequency of 240 GHz. `"expanded"` applies the
    same phase in CASA 6.5.6 and 6.7.4 and does not accumulate turns. The
    [implementation notes](implementation_notes.md) give the measured size
    and the limits of `"expanded"`.

`stage1_rule: str = "per_part"`
:   (`mode="data"`, stage 1) `"per_part"` (default): each selected
    window group is solved on its own, and each polarisation too when its
    predicted SNR passes G1 (`stage1_per_polarisation`). `"common_first"`: first
    one solution per EB and antenna with the spws and polarisations combined
    and, when G2 finds a shorter combined interval on the data before the stage,
    a solution at that interval; the parts are then solved on top of both, and
    the stage's table holds, per part, `nu_s / nu_ref` x the common phase
    plus the part's own residual (the common phase alone where the residual
    is flagged). The shorter-interval solution is not applied to the data.
    For basebands, and when the common solve returns no unflagged solution
    before G1, the stage uses `"per_part"`.

`gaincal_interp: str = "linear,linear"`
:   Interpolation in time and frequency passed to `gaincal` when it has no
    prior tables. The residual solves of `stage1_rule="common_first"` apply
    the common table with `applycal_interp`.

`applycal_interp: str = "linearPDperobs"`
:   `"linearPD"` scales phase by frequency. Phase interpolation depends
    on the CASA version. `perobs` keeps time interpolation from crossing an observation
    (execution block) boundary of a concatenated MS. CASA ignores `perobs`
    (with a log warning) when the table has one observation. `mode="data"`
    requires a linear interpolation: its predictions and held-out
    evaluation model applycal's linear interpolation between solutions. A
    stage switches to the nearest form of this string (`nearestPDperobs`)
    only if the noise-corrected mean square change of adjacent baseline
    phases at the predicted interval exceeds 1 rad². At the chosen
    interval nearest must then beat linear in held-out coherence by
    more than the larger of two paired standard errors and 10⁻⁹.

    A value without `PD` applies the phase of a combined table unscaled to
    every window, while the held-out test assumes the scaling. AJISAI
    raises `ValueError` before the run for a setting that can do so, also
    when the data have one window: use `"linearPDperobs"`. Without `PD`, data mode with
    `stage1_rule="per_part"` runs with `phase_apply="expanded"`, or with
    `spw_mode="spw"` and no `"spw"` in `combine`. Fixed mode with phase
    steps runs without `"spw"` in `combine`.

`applymode: str = "calonly"`
:   applycal mode. `"calonly"` ensures that flagged solutions do NOT
    propagate to flagging the visibilities themselves — important for
    preserving data on low-SNR antennas. Required by `mode="data"`: the
    solutions below the G1 gate are flagged so that those antennas keep the
    previous stage's correction (a flagged solution is not interpolated:
    the span between its good neighbours passes uncorrected).

`calwt: bool = False`
:   Calibrate the weights when applying. The conditional amplitude stage
    always uses `False`. `False` (v0.3 default; v0.2: `True`): the
    self-calibration tables never change WEIGHT, so an amplitude step cannot
    rescale the weights by |g|².

`spwmap: Tuple[int, ...] = ()`
:   spwmap passed to applycal for every gain table with `mode="fixed"`, e.g.
    `(0, 0, 0, 0)` when `combine` includes `"spw"`. `()`: identity. With
    `mode="data"` AJISAI derives maps from the table labels. The ordinary
    comparison warns if a configured map disagrees. The baseband path
    returns its derived map without that comparison.

## `SelfcalSchedule`

`mode: str = "data"`
:   How the self-calibration stages are chosen.

    `"data"` (default)
    :   Try up to three main phase stages. Stage 1 fits one solution per
        EB. Later candidates start with divisors of the median scan length.
        AJISAI inserts intervals where adjacent durations differ by more
        than a factor of two and includes the scan and EB when distinct.
        Nominal intervals follow integration boundaries. CASA receives
        `int`, `inf` or adjusted seconds, with a separate calculation for
        mixed integration times.

        AJISAI predicts residual phase variance and screens candidates
        by the median of positive predicted antenna SNRs across
        solution units (G1 ≥ 5). Each mosaic field must also pass.
        G2 tests promising candidates on held-out integrations
        or available frequency halves for median scans shorter than four
        integrations. Both score and σ must be finite.
        Stage 1 requires a corrected change ≥ −2σ. A G2 skip allows
        the loop to continue. A stop ends
        the main loop. Later stages require a corrected improvement
        strictly greater than 1σ, finite σ ≥ 10⁻¹⁰ and no decline in
        dynamic range when both images have finite measurements.

        Automatic multi-window runs with an accepted short stage can add
        a constants stage and up to five re-solves. The last accepted
        stage wins, or stage 0 if none pass. See [Design](design.md).

    `"fixed"`
    :   Attempt each configured step. A solve without usable solutions
        can be skipped. Select the highest available `quality_metric`.

`steps: Tuple[SelfcalStep, ...]`
:   The steps of `mode="fixed"`. With `mode="data"` any other value than
    the default raises `ValueError`. With `mode="fixed"`, an empty tuple
    skips the gain solves. The final CLEAN still runs by default.
    The default is the v0.2 ladder `ajisai.FIXED_SCHEDULE_STEPS`:

    ```python
    from ajisai import SelfcalSchedule, SelfcalStep

    schedule = SelfcalSchedule(mode="fixed", steps=(
        SelfcalStep("p", "inf",  label="phase_inf"),
        SelfcalStep("p", "6*IT", label="phase_6IT"),
        SelfcalStep("p", "3*IT", label="phase_3IT"),
        SelfcalStep("a", "inf",  solnorm=True, label="amp_inf"),
    ))
    ```

    `"N*IT"` multiplies the mean integration time from the observation
    metadata by N. If missing, AJISAI uses the median `INTERVAL` of the
    selected field when available, otherwise the overall median.

    For the initial CLEAN alone, disable both the gain solves and final CLEAN:

    ```python
    from ajisai import AJISAIConfig, ImagingConfig, SelfcalSchedule

    cfg = AJISAIConfig(
        vis="/path/to/data.ms",
        schedule=SelfcalSchedule(mode="fixed", steps=()),
        imaging=ImagingConfig(final_depth=()),
    )
    ```

`amplitude: str = "never"`
:   `"never"` disables amplitude calibration in data mode. With
    `"conditional"`, AJISAI can try one amplitude stage on `final_selfcal.ms`
    after the phase-only image meets its depth rule. At least one EB must
    have `sigma_a × SNR_EB > 2`. Each EB's coherent limit is
    `DR_k = sqrt(N_k) / sigma_a,k`. Combine measured limits using
    `1/DR² = sum_k (w_k / DR_k)²` with normalised weights. The combined
    limit must exist. If peak SNR is available, it must exceed that limit.

    Closure tests check for a mismatch consistent with antenna gains.
    The default held-out test requires a corrected improvement above 2σ.
    Solutions can span an EB, a scan or an EB and window. AJISAI normalises
    log amplitudes by model-power weights per EB and solved group. It
    applies only amplitudes, leaving the weights unchanged. The short-baseline
    flux test (G3, with the noise of each window) and checks of closure, dynamic range and corrected flux
    after re-imaging determine whether to keep the result. See
    `selfcal.amplitude_stage` in [Output artifacts](outputs.md).
    For a scheduled amplitude step use `mode="fixed"`.

    **Known limits** (CASA 6.7.4 and 6.5.6 simulations with 16 ALMA 12 m antennas at 230 GHz,
    3 % antenna amplitude errors, a model CLEANed to 2 sigma inside
    a 6" mask, on one pointing and on a mosaic of three pointings 12" apart):

    - *At a high S/N, E3b refuses the stage, on a single field as on a mosaic.* E3b's variance is thermal only, so
      any structure of the data/model ratio in |uv| that antenna gains cannot represent refuses the stage once the
      data detect it, the structure of a CLEAN model included. A 3" Gaussian (1.3 beams) CLEANed with multiscale was
      refused at every S/N at which E1 admits the stage, down to a peak/sigma_th of 314 (D = 44 to 22800 against
      chi2_0.999(7) = 24.5 (Wilson-Hilferty approximation); at 93 E3b passed and the held-out test rejected the stage).
      A point source CLEANed with Högbom was refused from a peak/sigma_th of about 3600 (D = 72 on one pointing, 77 on
      the mosaic at 3900) and applied at 1200 to 1300 (D = 10 and 6.5). The mosaic is not needed for the refusal: D per
      (peak/sigma_th)^2 on the mosaic is 0.9 to 1.1 times that on one pointing for the point source, 0.9 to 2.5 times
      for the Gaussian. Where E3b refused, the image's own peak/rms was 190 to 870 (limited by the antenna errors).
      With E3b off (evaluation only) the stage would have applied in each of the 15 refused cases tried (2 to 20 mJy),
      with amplitudes of 72 to 94 % of the injected errors (inside its mask a deep CLEAN takes part of the antenna errors' pattern into the model): 22 to
      42 % of the error would be left, a bias 2 to 85 times the solutions' noise. A model of the point source CLEANed
      to 10 sigma only (one component) passed E3b (D = 4.9) with unbiased amplitudes.
    - *One pointing per scan.* Per-scan amplitudes can absorb a model whose flux scale differs between pointings, and
      neither E3 nor E3b sees it (both fit per-scan gains). When the scan candidate wins, its common-mode test refuses
      it if the common variation exceeds 3 times its noise, and the EB candidate applies the antenna errors without
      bias: a 1 % to 5 % error in one pointing at a peak/sigma_th of about 10^4. Below that (0.2 % to 0.5 % there)
      the scan candidate is applied and rescales that pointing's data toward the model by about the error.

`SelfcalStep`
:   A single step of `mode="fixed"`. Fields:

    - `calmode`: `"p"` for phase, `"a"` for amplitude (the phases stay as
      they are) or `"ap"` for both, as in `gaincal`. Any other value raises
      `ValueError`.
    - `solint`: solution interval, e.g. `"inf"`, `"60s"`, or `"6*IT"`.
    - `solnorm`: when `True` (default `False`), the gain solutions are
      normalized to unit mean. Set this for amplitude self-cal
      to limit changes of the flux scale, and check the flux against an
      independent reference. Unit mean gain alone does not guarantee it.
    - `label`: human-readable name used in the justification log and
      output filenames (default `None`).

To run a custom fixed schedule:

```python
from ajisai import AJISAIConfig, SelfcalSchedule, SelfcalStep

custom_schedule = SelfcalSchedule(mode="fixed", steps=(
    SelfcalStep("p", "inf",  label="phase_inf"),
    SelfcalStep("p", "30s",  label="phase_30s"),
    SelfcalStep("a", "inf",  solnorm=True, label="amp_inf"),
))

cfg = AJISAIConfig(vis="...", schedule=custom_schedule)
```

### Measurement self-calibration for a calling pipeline

`ajisai.selfcal_measurement(vis, *, results_dir, field=None, imaging=None, gaincal=None, refant=None, projname=None, verbose=False, halves=None, **options)`
returns the finished `AJISAI` instance. It requires data mode and accepts
data-mode overrides (`options` are further `AJISAIConfig` fields). It
defaults to amplitude disabled, `caller="asebi"`, no frame relabelling and
no banner. Without an imaging configuration it uses
`ImagingConfig(final_depth=())`. There is no single-EB restriction.
Use `AJISAI.selfcal_summary()` for decisions and product paths.

`ajisai.selfcal_amplitude` reads the supplied MS and returns the stage
decision in `result["record"]`. For an applied stage the result also
contains `stage_ms`, `table` and `applycal`. Use
`ajisai.amplitude_closure_after` after remaking the final image. A full
pipeline run stores its amplitude record at `selfcal.amplitude_stage`.
`ajisai.gaincal_every_observation(run=None, record=None, **kwargs)` is
the gaincal call of every stage: `kwargs` are the arguments of gaincal,
`run` replaces `casatasks.gaincal` for a caller with its own task
wrapper, and the dict `record` is filled in place and returned.
`ajisai.remove_common_phase(tables, vis)` removes the common phase from
tables a caller solved itself. For differing intervals or contributors
it first fits constant antenna offsets across tables. Pass all
tables that one `applycal` applies to different antennas in one call, after
the last change of their flags. With several tables solved with all
windows combined, add `combined_spw=True`: gaincal can give the solutions
of one time different window labels in two tables. The result gives the
rms of the removed phase per table and observation.
These entry points belong to the interface numbered by `ajisai.ASEBI_API`
(17 in this version; see [Versioning](versioning.md)). The
[API reference](api/ajisai.rst) lists their arguments, return values and
exceptions.

## `PlotConfig`

These settings control the [image gallery](outputs.md).
AJISAI draws the reference-antenna figure during MS inspection.
It writes the summary and gallery at the end of `run()`.

`images_cmap: str = "inferno"`
:   Matplotlib colour map of the gallery.

`images_gamma: float = 1.0`
:   Power-law stretch of the top row (`1` = linear; values below 1 bring
    up faint emission).

`images_gamma2: Optional[float] = 0.3`
:   Stretch of a second row drawn below the first, with its own colour
    bar. `None` draws the top row only.

`images_fov_beam_factor: float = 10.0`
:   Half-width of the field shown, in units of the geometric-mean beam.

`images_fov_radius_arcsec: Optional[float] = None`
:   Half-width of the field shown in arcsec; a positive value overrides
    `images_fov_beam_factor`.

`images_center: str = "phase"`
:   `"phase"` centres the panels on the phase center (the reference
    pixel); `"peak"` on the brightest pixel of the last available image.

```python
from ajisai import AJISAIConfig, PlotConfig

cfg = AJISAIConfig(vis="...", plots=PlotConfig(images_gamma2=0.5, images_fov_beam_factor=15))
```

A finished run can be re-plotted with other options, without CASA, using
`ajisai.plot_from_workdir("ajisai_<projname>", gamma2=0.5, fov_beam_factor=15)`.
