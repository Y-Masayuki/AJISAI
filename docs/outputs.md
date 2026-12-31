# Output artifacts

AJISAI writes to `cfg.results_dir` or, by default, `./ajisai_<projname>/`.
The following example includes optional files. Check `final_ms` and
`final_image` in `justification.json` to identify the delivered products.

Use a fresh directory for each run. If you reuse one, AJISAI warns and
lists the top-level run products it found in `preexisting_products`.
It appends to `progress.jsonl`, replaces some products as it goes and
can leave others untouched. For example, a previous
`final_selfcal_amplitude.ms` can remain after a phase-only run.
A failure can leave a mix of old and partial files. Use the returned
paths from a successful run. If writing the record fails, even
`justification.json` may be absent or belong to a previous run.

```text
ajisai_<projname>/
├── final.image                    delivered CASA image
├── final.fits                     FITS export
├── final_selfcal.ms               selected iteration's DATA
├── final_selfcal_amplitude.ms     successful conditional amplitude calibration only
├── amplitude/                     conditional amplitude work files
├── metrics.csv                    initial CLEAN and iteration attempts
├── progress.jsonl                 one event per line
├── selfcal_summary.png            four-panel summary
├── selfcal_images.png             available images and status placeholders
├── justification.json             configuration, measurements and decisions
├── ajisai_refant_selection.png     reference antenna
├── intermediate/
│   ├── dirty.image, dirty.fits
│   ├── noise_Q.* or noise_V.*     dirty difference image when available
│   ├── clean_iter0.*              initial CLEAN
│   ├── clean_sc<N>.*              imaged attempts
│   ├── selfcal_<N>.ms             retained stage DATA and model
│   ├── sc<N>.pcal                 primary calibration table
│   ├── final_clean.*              final CLEAN of the selected iteration
│   ├── final_clean_amplitude.*    optional amplitude re-imaging
│   ├── input_icrs.ms              eligible frame relabelling
│   ├── user_mask_sfg.crtf         working mask for stage-wise growth
│   └── phaseshifted.ms            optional phase shift
└── diagnostics/                   optional gain plots
```

AJISAI reads the input MS and applies gains to temporary copies. It
removes the copies after use. With relabelling enabled, eligible pre-Cycle-3
ALMA data with J2000 codes get an ICRS-labelled copy. Mask growth uses a
copy of the user CRTF to initialise science CLEANs. Restarts can use an
existing CASA mask. Undoing growth can replace a retained stage's CLEAN
products and model while keeping its calibrated data.

## Trace a decision in `justification.json`

For the default schedule, use the stage numbers in the
[summary plot](#selfcal_summarypng) to find the corresponding entries.

1. Start with `selfcal.accepted_stages` and `selfcal.best_stage`.
   Compare `loop_stop_reason` and `stop_reason` under `selfcal`.
   A main-loop stop can still be followed by a test of constant offsets.
2. In the top-level `stages` list find the entry with the matching
   `stage` number. Stage 0 is the initial CLEAN. For a later attempt
   read `selection.decision` and `selection.reason`. The separate list
   under `selfcal.stages` summarises the decisions.
3. Match `selection.chosen`, if present, to a `label` in
   `selection.candidates`. Check `g1.pass` for predicted signal and
   `g2.improvement_corr` against `g2.sigma` for the held-out score
   and its uncertainty. An unevaluated candidate has no such score.
   The log calls the predicted variance `V_pred` and the raw change
   `dV_held` (`g2.dV_raw` in the record). A negative raw change favours
   the new gains. For corrected improvement, positive favours them.
   When present, `selection.h3.pick` gives the interval after the
   search of neighbouring candidates, before any switch to nearest
   interpolation.
4. Check `selection.dr_veto` for an imaged trial. A dynamic-range veto
   keeps the image and drops the trial MS. Rejection before imaging
   leaves a grey panel. [Design](design.md) explains the tests.
5. Follow `final_ms.path` for the delivered data. Check `final_image.made`
   to see whether a separate final CLEAN was selected for delivery and
   `final_image.converged` for convergence. When there are depth steps, inspect
   the last entry in `final_image.steps` for `reason` and compare it with any
   `stall`.

## `final.image` / `final.fits`

These files contain the delivered image. In data mode the selected phase
stage is the last accepted one, or stage 0 if none passed.
The final CLEAN follows `ImagingConfig.final_depth`
(default 3, 2, 1 and 0.5 times `sigma_th`). It can converge at the first
threshold, reach a stopping condition or exhaust the schedule.

If conditional amplitude calibration succeeds, `final.*` contains the
remade image. Otherwise the phase result stands. For `nterms > 1` the
delivered files contain Taylor term 0. `final_image.products` gives
the expected paths of the model, residual, PSF, mask, `image_tt1`, `alpha`
and its error. Check which of them were written.

With `ImagingConfig(final_depth=())` no final image is made and `final.*`
is the best stage's image, as in v0.2. The same holds when the final CLEAN
ran away from the data (`final_image.made` false; see `final_image.stall`
and `final_image.image_runaway` for the reason; the image stays in
`intermediate/final_clean.*` to inspect, named in
`final_image.not_delivered`).

The image is not corrected for the primary beam, whatever `pbcor` is.
This is the primary deliverable. Use as you would any CASA image: open in
CARTA, run `imstat` on it, etc.

## `final_selfcal.ms`

The selected iteration's MS is split with `datacolumn="data"`.
The result has DATA without MODEL or CORRECTED scratch columns. Stage 0
gives a DATA-only copy of the working MS. In data mode this is the
phase product. If conditional amplitude calibration succeeds, AJISAI
keeps this MS and sets `final_ms.path` to `final_selfcal_amplitude.ms`.
It is not written when no stage could be selected (see `best`).

For a single field selected from a multi-field MS without a phase shift,
the other fields are retained with their original DATA. Select the
calibrated field explicitly when making another image from this product.

## `metrics.csv`

There is one row for the initial CLEAN and one for each iteration attempt.
Conditional amplitude results appear separately in `selfcal.amplitude_stage`
in the JSON record. Paths follow the work directory and can be relative
or absolute. Unavailable values can be empty.

| Column                | Meaning                                           |
| --------------------- | ------------------------------------------------- |
| `iteration` | 0 for the initial CLEAN. Data mode can reach 9 (three main attempts, one constants stage and five re-solves). Fixed mode follows `steps`, four by default. |
| `label` | `no_selfcal`, `phase_EB`, `phase_<interval>`, `phase` without a choice, or the fixed step label |
| `calmode`             | `"p"`, `"a"` or `"ap"` (or `"-"` for iteration 0)  |
| `solint` | Chosen interval such as `EB`, `scan` or `12.1s`, resolved fixed interval, or `-` without a selection |
| `peak_jy_beam`        | image peak in Jy/beam                              |
| `rms_jy_beam` | Image noise from the configured estimator, off source by default |
| `snr`                 | peak / rms                                         |
| `dynamic_range`       | also peak / rms (same numerator/denominator)      |
| `bmaj_arcsec` / `bmin_arcsec` | synthesized beam axes                     |
| `solint_s` | Nominal duration in seconds when available. Can be empty for unbounded intervals or incomplete solves. |
| `threshold_jy`        | CLEAN threshold of that image, given to tclean in Jy (per beam) |
| `n_gaincal_solutions` | Gain table rows with a usable solution after applicable gates, including ML tables, when available. A row with one good hand counts once. |
| `status`              | `"ok"`, `"anomaly"`, `"skipped"` (gaincal gave no solution, `mode="fixed"`) or `"rejected"` (evaluated but not applied, `mode="data"`) |
| `failure_reason` | Nullable failure field, empty in the initial record |
| `anomaly_reason` | Explanation for an anomaly, skip or rejection, including G1, G2, missing solutions or a dynamic-range veto |
| `image_path` | Path to the image (`.image.tt0` for multiple terms) |
| `image_base` | Image name without the product suffix |
| `fits_path` | Path to the FITS export |
| `caltable` | Primary table. Use `solve.tables` where available for the actual application list, including multiple ML or expanded tables. |
| `selfcal_ms` | Stage MS when retained |

Useful for plotting your own trends or comparing AJISAI runs across data
sets.

## `selfcal_summary.png`

Read the four panels together to see how image quality changed.

1. **Dynamic range** is peak divided by the RMS of `metrics.csv`. From stage 2
   in the default schedule, a decline from the previous applied stage vetoes
   acceptance when both values are finite.
2. **Peak** shows the image maximum in mJy/beam.
3. **RMS** shows the noise estimate in μJy/beam. Check both panels to
   see which quantity drove a change in dynamic range.
4. **Beam** shows the geometric mean in milliarcseconds. The panel
   keeps a minimum y range of 2% of the beam, so a sub-percent change
   is not drawn as a large jump.

The x axis labels each round with its type and interval when available.
Seconds round to the nearest whole second. Intervals that would round
to zero keep three significant digits.

Point colours show `status`.

- **Purple** (`#280a69`) marks `ok`.
- **Orange** marks an `anomaly`. The warning alone does not undo a stage.
- **Red** in the legend stands for a `skipped` round. It has no usable
  solutions, no image and therefore no point.
- **Grey** marks a rejected attempt. A dynamic-range veto leaves an image
  and a point outside the connected series. Rejection before imaging
  leaves no image.

A purple dashed vertical line in every panel marks the selected stage
(`best`). The legend names that round. The separate final CLEAN has
its own [flux and convergence record](#justificationjson).

## `selfcal_images.png`

The gallery follows the order of `selfcal_summary.png`. It displays
available CLEAN images and grey status panels for missing images.

- All panels share one colour scale (`inferno`, 0 to the highest value in the
  cutout, which reaches one pixel beyond the field shown), so the rounds are
  directly comparable.
- Two rows by default: the top row is linear (`gamma = 1`), the second row
  uses a power-law stretch with `gamma = 0.3` to bring up the faint
  emission and the noise pattern. Each row has its own colour bar.
- The field shown is a square of half-width 10 × beam, centred on the
  phase center.
- Each image panel shows the synthesized beam (bottom left), dynamic range
  and off-source RMS of that round, and the round's label as title. The
  panel of the `best` iteration is framed in light purple.

The colour map, the two `gamma` values, the field of view, and the centring
(`"phase"` or the source `"peak"`) are set with
[`PlotConfig`](configuration.md#plotconfig), e.g.
`AJISAIConfig(vis=..., plots=PlotConfig(images_gamma2=0.5))`.

### Re-plotting a finished run

The three PNGs are drawn from `metrics.csv`, `justification.json`, and the
per-iteration FITS images, so they can be regenerated without CASA, for
example with a different stretch or a wider field:

```python
from ajisai import plot_from_workdir

plot_from_workdir("ajisai_<projname>", gamma2=0.5, fov_beam_factor=15)
```

Other keyword arguments of `ajisai.plotting.plot_selfcal_images` can be
given too, except those the function sets itself (`panels`,
`best_iteration`, `projname` and `outpath`). See
the [API reference](api/plotting.rst).

## `justification.json`

This file records the configuration, measured quantities and principal
decisions. A quantity that could not be measured can be `NaN`, which
Python reads and strict JSON does not allow. For a strict reader, write
it as `null`:

```python
import json

def strict(v):
    if isinstance(v, dict):
        return {k: strict(x) for k, x in v.items()}
    if isinstance(v, list):
        return [strict(x) for x in v]
    return None if isinstance(v, float) and v - v != 0 else v

with open("ajisai_<projname>/justification.json") as f:
    record = json.load(f)
print(json.dumps(strict(record), allow_nan=False, indent=2))
```

The main keys are listed below.

`error`
:   Only after a failure: `type` and `message` of the exception that ended
    the run. The other keys hold what was measured and decided until then.
    A run refused by the checks of the input and the configuration writes
    no `justification.json`.

`ajisai_version`, `casa_version`
:   Software versions used.

`casa_log`
:   The file the CASA logger wrote to during the run.

`started_at`, `finished_at`
:   ISO 8601 timestamps in UTC.

`deleted_files`
:   The working files and directories AJISAI removed during the run (the
    applycal receptacles of the stages, stage MSs of stages that were not
    applied, stale files replaced before they are written again), each
    `{"path", "bytes", "reason"}`.

`input_config`
:   Configuration snapshot. To reconstruct it, convert the nested mappings
    to `ImagingConfig`, `GainCalConfig`, `SelfcalSchedule` and `PlotConfig`
    before creating `AJISAIConfig`. Rebuild each schedule step as a
    `SelfcalStep`. Restore tuple fields such as `steps`, `final_depth` and
    a supplied `phase_center` from JSON arrays.

`mask_growth`
:   For `mask_growth="sfg"`, the rule version, mask copies, growth history,
    confirmations and reversions. Each stage's `mask_growth` record includes
    `candidates.parts` when candidate regions were tested. A part's
    `detached_gate` records its local significance and split-data decision
    when measured. `psf_retest` records the decision for an attached part.
    The decision includes the model type (`subtraction_model`, `point` or
    `extended`), the native peak position and per-image amplitudes when
    measured, or the reason the corresponding test failed. See
    [Stage-growth validation](configuration.md#stage-growth-validation).

`derived`
:   Derived settings and supporting measurements include the following.

    - `refant`: chosen antenna, strategy, flag thresholds, full candidate
      list with positions and flag fractions. When `antenna_row_counts` is
      null the flag fractions were not measured and their zeros mean nothing.
    - `working_vis`: the MS the pipeline read (the input, or its relabelled
      copy) and why; with a relabel, what was relabelled (`relabel`) and,
      for data other than pre-Cycle-3 ALMA data, the warning
      `relabel_caveat`.
    - `cellsize`, `imsize`, `dish_diameter`: cell size (rule, u_max) and
      image size with the formula used; the dish diameter from
      `ANTENNA/DISH_DIAMETER`, or 12 m if it has none (see its `source`).
    - `spectral_setup`: spws, frequency range and correlations of the field.
    - `sigma_th` records `value_jy_beam`, `stokes`, `image` and `reason`.
      With a parallel-hand pair, `noise_Q.*` or `noise_V.*` is the raw
      dirty difference image and `rms_info` describes its measurement.
      The leakage correction is numerical. Without a pair common to
      all windows, AJISAI uses the dirty Stokes I RMS and omits
      `rms_info`.
      The `leakage` record includes `rule` (`ImagingConfig.noise_leakage`),
      `value_jy_beam` (the value used), `applied` (removing the copy of
      Stokes I lowered the value), `measured` (`a_hat` was fitted),
      `raw_jy_beam` (the MAD-based standard deviation of the Q or V dirty
      image), `a_hat` (the
      least-squares ratio of that image to the Stokes I dirty image over
      the fit pixels), `explained_fraction` (the fraction of the sum of
      squares of Q over the fit pixels that `a_hat I` explains),
      `corrected_equal_noise_jy_beam` and `corrected_gain_scale_jy_beam`
      (the estimates for two noise models: hands with independent noise of the
      same size, and hands whose gains scale their noise),
      `corrected_jy_beam` (the value when `a_hat` was fitted: the
      gain-scale estimate, or the raw one where that is lower; null when it
      is not usable), `n_pix` (pixels
      with data in both images), `n_fit_pix` (pixels where `|I|` exceeds
      `source_nsigma` times its MAD-based std), `source_nsigma` (5),
      `few_source_pixels` (fewer than 50 fit pixels: the copy not
      measured, the raw MAD used), `fallback_reason` (why the raw MAD was
      used, or null), `i_image` (the Stokes I dirty image used) and, for
      `"subtract_i"` with a Q or V image, `formula`.
    - `scales.candidates` contains user scales or `[0, b, 3b]` with `b` the
      measured beam in pixels. The default is independent of the mask.
      `scales.psf_check` records unsupported scales and the PSF test.
    - `mrs_arcsec`: estimated maximum recoverable scale (`value`, in arcsec),
      0.983 λ/B₅ with B₅ the 5th percentile of the antenna separations.
      Each pair of distinct antenna names counts once, even if its data are
      flagged or absent. For a repeated name, the last position in the
      ANTENNA table counts.
    - `avg_int_time_sec`, `onsource_time_sec`, `median_freq_hz`: MS
      properties relevant to imaging and self-cal.
    - `beam_check` contains `predicted_effective_beam_arcsec`,
      `actual_beam_arcsec`, `ratio_actual_over_predicted` and
      `mismatch_warning`. A mismatch over 20% adds `mismatch_pct`.
    - `dirty_image`: peak/RMS/DR of the dirty image.
    - `phase_shift`: whether applied; the target (strings and radians,
      with its frame); the frame of the field's `PHASE_DIR` and the
      `phasecenter` passed to `phaseshift`; the field id before and after
      (phaseshift renumbers the selected field); what was written to FIELD
      and SOURCE (`field_source_write`) and the read-back offsets from the
      target in mas (`readback_offset_mas`).

`iterations`
:   Metric records corresponding to the CSV rows. Look for `rms_info`
    in applicable imaging records, such as `derived.sigma_th` for a Q
    or V estimate. Ordinary iteration records omit it.

`selfcal`
:   Data-mode summary. `rules` describes the selection thresholds.
    `combine_spw`, `spw_policy`, `spw_policy_override` and `spw_rule`
    describe grouping. `stages` lists decisions and reasons.
    `constants_stage` and `resolve_stages` describe the constants attempt
    and any re-solves. Compare `loop_stop_reason` for the main loop with
    `stop_reason` for the whole phase sequence. `accepted_stages` lists
    applied stages and `best_stage` gives the selection.

    `g2_split` distinguishes `time` from `band`. `time_geometry` describes
    integration timing. `spwmap` is the latest applied stage's single map
    when available. It can be null with separate windows or per-observation
    maps. `spwmap_record` gives the labels, maps and reference frequencies.
    `amplitude_stage` records the optional amplitude decision separately.

`stages`
:   Stage 0 records the initial CLEAN, its model images and the working
    `data_ms`. It has null `stage_ms` and `solve` and no `selection`.
    Later records can include `stage_ms`, `image`, `image_base`,
    `nterms`, `model_image` and `threshold_jy`. A fixed step can be
    skipped. Its `selection` can hold reference and table diagnostics
    without a data-driven interval decision. Unavailable products and
    solves can be null.

    `ajisai.SOLVE_INFO_KEYS` lists common solve fields. These include the
    primary `table`, interval, `combine`, `field`, `calmode`, `gaintype`,
    `minsnr`, `minblperant`, `solnorm`, `refant`, `refant_id` and
    `gaincal_refant`. The last two identify the ANTENNA row and the
    reference string sent to CASA. See `n_solutions` and
    `flagged_solution_fraction` for solution counts and flag fractions.

    `casa_references` in `selection` has one entry per gain table. Its
    `solves` lists the gaincal solves of the table (one per window group)
    as `ajisai.gaincal_every_observation` returns them. `table` is
    `"one call"`, or `"per observation"` when the rows of at least one
    observation come from a gaincal call of its own, because the one call
    lost its solutions and that call recovered them (`recovered`). `calls`
    is 1 plus the number of observations solved again. The rows of all
    other observations are those of the one call. `without_solution` lists
    the pairs of observation and window that stay without one, and `observations_without_solution`
    the observations with none at all, with their UTC start and ExecBlock
    uid. A warning names both kinds. A re-solve by `phase_resolve` has
    `solves` in its own record.

    `applycal` records interpolation, mode, weight handling and maps.
    For combined windows, `reference_frequency` gives the frequency
    written to `CHAN_FREQ` of the label window in `SPECTRAL_WINDOW`.
    This is the bandwidth-weighted mean centre frequency of the windows
    with data in that EB and group. If necessary, look for separate
    maps in `spwmap_per_observation`. Data-driven solves can add
    `spw_mode`, `spw_groups`, `constants_stage` and `tables`. Each entry
    in `tables` has its own application parameters.

    Keep the source MS in `solve.solved_on`, the models in `solve.model_image`
    and their term count and reference frequency. `phase_resolve` can
    compare models and write a replacement table for compatible CASA
    phase stages. A single `gaincal` call cannot reproduce ML, per-antenna,
    combined-window or common-first tables. The comparison itself applies
    no gains.

    In data mode `solve.solint` is the CASA argument. For uniform
    integrations of length `IT` and a bounded interval of `n > 1`
    integrations, the nominal duration is `n × IT`. CASA gets
    `n × IT - IT/(4M)` seconds, with `M` chunks in the longest scan.
    One integration uses `int`. Scan and EB solves use `inf` with different
    scan combinations. For mixed durations AJISAI chooses adjusted seconds
    from the interval boundaries common to the EBs when possible.

    Each numbered data-driven attempt has a `selection` record. A
    pre-imaging rejection has no image or stage MS. A dynamic-range veto
    keeps the image, FITS and calibration table but removes the stage MS.
    Available selection fields include the following.

    - `missing_observations`: the data without a row in the gain table,
      which keep the previous stage's correction. One entry per
      observation with `observation`, `spws`, `start`, `execblock` and
      `reason`. Absent when every observation has its rows. Also written for
      fixed stages. That of the conditional amplitude stage is in
      `selfcal.amplitude_stage_engine.selection`.
    - `empty_solve`: present when the stage was made twice, because
      gaincal returned no solution, or none for one observation, although
      the data predict them. `outcome` is `"solved_again"`, `"partial"`
      (applied without the data in `missing_observations`), `"rejected"`
      (no solution in the second solve either) or `"evaluated_again"`
      (the new evaluation ended the stage before a solve). `attempts`
      has one record per solve that lost solutions, with the number of
      `solutions`, the `missing` pairs, the `comparison` of the copy with
      its source and the fractions of zero and non-finite values in the
      columns of `copy` and `source`. The copy made for the second solve is
      compared in every case, as soon as it is made, and one that differs
      from its source stops the run. `justification["selfcal"]["empty_solves"]`
      lists the stages.
    - `measured`: `s` per spw (noise scale from adjacent integrations, with
      its sigma and number of pairs; without pairs `s` is 1, sigma null and
      `method` `"assumed (no adjacent integrations)"`), `r` (solution-SNR rate
      per antenna, median, 10th percentile, per spw), `D_eff` (`tau_s`, `C`,
      `D`, `sigma_D`, `n_pairs` of the lag structure function) and `D_fit`
      (`tau0_s`, `beta`, significance), `T_star_closed_s` (the closed-form
      optimum, a diagnostic), `int_time_s`, `scan_nint_median`, `g2_split`;
    - `candidates`: per candidate `label`, `kind` (`int`, `scan`, `eb`),
      `n_int`, `T_s`, `gaincal_solint`, `g1` (`pass`, `snr_median`,
      `snr_p10`, `solution_pass_fraction`, `failing_antennas`,
      `antenna_snr_median`), `V_pred`
      (`V_atm` + `V_th`), `kappa_full`, `evaluated` and, when evaluated,
      `g2`: `V_held` and `V_ref` (held-out `-ln C` of the candidate and the
      reference), `dV_raw` and its paired jackknife `sigma`, the loss
      correction (`thermal_held`, `thermal_full`, `corr`, `kappa_held`),
      `improvement_corr`, `two_sided`, `correction_cand`, `correction_ref`.
      `held_extrapolated` is the part of the correction beyond the lower edge
      of the loss table: for training solutions below an SNR of 2, their loss
      minus the loss at 2. It is present only when there are such solutions.
      Above 0.001 the candidate is not scored;
    - `spw_mode`: the default and the chosen grouping of the spectral
      windows and, under `alternatives`, the test of each other grouping:
      `scored`, `g1_snr_median`, the corrected difference `delta_corr` from
      the default, its `sigma_delta`, and the `reason` when it was not
      scored. If an alternative is chosen, `g1` and `g2` of the candidate
      are its values and `g1_default_mode` and `g2_default_mode` those of
      the default;
    - `previous` (the stage the correction refers to), `T_pred`, `rule_A`,
      `rule_B`, `chosen`, `chosen_reason`, `decision` (`apply`, `skip` for
      stage 1, `stop`), `reason`, `threshold`, `sigma_unusable` (true when the held-out sigma was
      not finite: the gate did not use it and the stage was not applied);
    - `g1_gate_applied` records table flags (`n_flagged` counts the rows the
      gate flagged in a CASA table, but all flagged rows of the ML tables); `unmatched` counts the rows that
      match no predicted solution, which the gate leaves alone, and
      `unmatched_per_observation` gives them per observation.
      `same_data_diagnostics` contains peak, RMS and dynamic range. A finite decline in dynamic
      range can veto the stage from stage 2 onward. See `dr_veto`.
    - `common_phase` records the phase removed before application. `rule`
      describes the reference and `cross_hands` says whether the two
      polarisations share it. For one table or matching solution times and
      contributors, the removed phase is the ordinary circular mean in each
      solution. For differing tables it is the mean of the fitted antenna
      offsets for the observation and window group plus that solution's
      mean residual. Each table follows its own averaging time, so the
      correction can change on baselines joining tables.
      Each entry of `tables` names the `table`. `n_intervals` counts intervals
      with a reference in either hand, including those where only the
      fitted constant was subtracted. `moved_rms_rad` and `moved_max_rad`
      give the rms and maximum absolute value of the net rotation in
      radians, wrapped to ±π, over intervals and hands with a reference.
      `moved_rms_rad_per_observation` gives the same rms per observation.
      `n_antennas_median` is the median nonzero count of contributors per
      interval and hand, including known phases excluded from application
      when fitting offsets. Empty statistics are null. `fit` is present when
      offsets were fitted: `passes` (the most of any group),
      `largest_change_rad` of the last pass and `converged`. A fit that
      stops at 200 passes also gives a warning. Also written for
      fixed stages that solve for phase, in `stage1_rule.common` and
      `stage1_rule.prefix`, and by `phase_resolve`.
    - Phase `g3` compares the data/model flux ratio of the rows with the
      shortest 20% of the UV distances in each EB before and after calibration.
      This is diagnostic for phase. For amplitude, a relative change whose
      magnitude exceeds `max(3 × relative σ, 1%)` in any EB rejects the
      correction of all EBs. σ uses
      the noise scale of the rows of that EB, measured per spectral window
      (EBs that share a window number are measured together). A ratio that cannot be
      evaluated (`evaluable` false) also rejects it if the solution corrects
      that EB.

`checks`
:   Applicable `tclean` checks cover frequency range and positive `sumwt`.
    Only untapered, naturally weighted Stokes I imaging gets the comparison
    with the data weight sum. Other entries cover the reference image,
    initial CLEAN model and model predictions. A prediction can bypass
    the imaging checks and test `MODEL_DATA` directly. Fatal consistency
    errors raise `RuntimeError`.

    `clean_watch` can report cycle and iteration counts, calls, the last
    stop code, residual peaks and Taylor-term fluxes. If cycles could
    not be read, see `judged` and `not_judged_reason`. A `clean_stall`
    entry carries the diagnosis in `stall` and the attempt number for
    that image name. A fatal stall can raise before `clean_watch` is
    written. Final CLEAN stalls warn and stop the depth loop. See the
    [convergence watch](configuration.md#clean-parameters) for retries
    after mask growth.

`best`
:   `iteration`, `image` and `rule` identify the selected stage.
    `metric_key` is `dynamic_range` or `snr`. The corresponding `value`
    can be missing or nonfinite. With `mode="fixed"` and no stage with a
    finite metric, `iteration` is `null` and `reason` says why; the run
    then makes no final MS and no final image (a fixed schedule without
    steps always selects stage 0), and
    `products_of_an_earlier_run` lists any `final_selfcal.ms`, `final.image`
    and `final.fits` already in the directory. Look for an old
    `final_selfcal_amplitude.ms` yourself.

`final_ms`
:   Path, stage, source MS and columns of the delivered MS when available.
    Successful conditional calibration changes `stage` to `"amplitude"`,
    sets `path` to `final_selfcal_amplitude.ms` and keeps the phase path
    in `before_amplitude`. The remade `final_image_amplitude` becomes
    `final_image`. The previous record is `final_image_before_amplitude`.

`final_image`
:   Check `made` first. When imaging runs, records include `vis`,
    `image`, `products`, `sigma_th_jy`,
    `depth_schedule` and one entry per CLEAN depth step in `steps`
    (`nsigma`, `threshold_jy`, `f_model_jy`, `f_unc_jy`, `f_corr_jy`,
    `sigma_f_jy`, `residual_rms_jy`, `width_jy`, `omega_r_pix`,
    `omega_clean_pix`, `aperture_npix`, `aperture_centre_pix`,
    `aperture_shift_pix`, `aperture_parts`, `aperture_warnings`,
    `restored_bias_jy`, `stop`, `reason`), `converged`, `stop_nsigma`, the
    `aperture` used, and `warnings`.

    **Aperture and flux.** An explicit `final_aperture_arcsec` selects
    a circle. Otherwise AJISAI uses a nonempty CLEAN mask on the image
    grid, falling back to a circle of `rms_exclude_beam_factor` beams.
    `aperture_parts` lists the 4-connected regions. `F_model` is the
    CLEAN model flux inside the aperture. The residual correction is
    `F_unc = sum_k S_k / Omega_R,k`, where `S_k` is the residual sum
    and `Omega_R,k` the dirty beam summed over part k with its peak
    centred on that part. Only parts with a dirty-beam sum above half
    the corresponding CLEAN-beam sum contribute. Other parts have
    `measured: false` and a warning. Quote `F_corr = F_model + F_unc`
    together with the aperture and the parts that were measured. If none
    was, it is the model flux alone and has no residual uncertainty
    estimate. The fluxes are not corrected for the primary beam.

    **Uncertainty.** With `sigma_f_method="noise_acf"`, AJISAI measures
    residual noise autocorrelation `C` outside the aperture grown by three
    beam FWHMs. The variance is `sum_lag C(lag) A_w(lag)`, where `A_w`
    is the autocorrelation of the aperture weights `1/Omega_R,k`.
    If too few noise pixels remain or the variance is nonpositive,
    AJISAI warns and uses `sigma_f_method="beam_formula"`. This fallback
    uses `sigma_F² = sum_k sigma² N_k min(N_k, Omega_beam) / Omega_R,k²`.
    Here `N_k` counts pixels, `Omega_beam` is the restoring beam area
    in pixels and `sigma` is the off-aperture residual RMS. The estimate
    divides the 3σ-clipped standard deviation by 0.98485 and excludes
    masked zeros. With fewer than ten finite pixels outside the aperture,
    the beam formula uses the standard deviation of the whole residual
    image. The record then has `sigma_f_fallback="whole_image_std"`.
    `sigma_f_jy` is the value used. `sigma_f_beam_formula_jy` is kept for
    comparison only.

    **Convergence.** The width is `max(3 sigma_F, 0.01 × abs(F_corr))`.
    Missing or nonfinite `sigma_F` contributes zero. CLEAN can stop when
    `abs(F_unc)` or the absolute change in `F_corr` is within the width.
    Without a measurable part, `f_unc_jy` and `sigma_f_jy` are null,
    `F_corr = F_model` and only the change counts. `converged` then means
    only that the model flux of successive depths agrees. The signed bias
    `restored_bias_jy` is `sum_k F_unc,k (Omega_R,k/Omega_clean - 1)`
    with `Omega_clean` the whole restoring beam. At the last depth, a
    magnitude above the width gives a warning, unless the CLEAN was stopped
    as a runaway, which has its own warning.

    **Runaway checks.** Each step records `flux_runaway` and `f_max_jy`.
    Nonfinite `F_model`, `F_unc` or `F_corr` stops the loop. So does an
    absolute model or corrected flux above the available bound of 1000
    times the dirty peak times the aperture area in restoring beams.
    The exported image also gets a runaway check after the loop.
    A `stall` means the image did not converge. After a runaway of the residual
    or the image (see also `image_runaway`), `made` is false, `image` and `fits`
    are null and `not_delivered` gives the paths.

Keep the run record together with the data, masks and software versions.

## `ajisai_refant_selection.png`

Square scatter plot (same scale on both axes) showing why AJISAI chose its
reference antenna:

- Each antenna is plotted at its XY position (meters from the array
  geometric center). The selection uses the 3-D distance.
- Color encodes the fraction of fully flagged rows in bins (`Purples`
  colormap; 0.25 wide with the default `refant_flag_threshold`, which is
  also marked on the colour bar). Without row counts in the record the
  zeros are placeholders.
- Grey crosses mark flagged fractions at or above the hybrid threshold.
  The geometric fallback can still choose one of these antennas. Other
  strategies use their own selection rules.
- The chosen refant is ringed in light purple.
- The array geometric center is marked with a black "+".

This is intended as a justification artifact suitable for supplementary
material in publications.

## `intermediate/` — keep or delete

This directory holds retained MSs, images, models and tables. Temporary
and superseded products may be removed during the run. Keep it with the
original inputs if you need to investigate a stage, replot images or
compare models. The delivered top-level MSs and images are independent
copies. See `stages` above for the limits on re-solving.

## `diagnostics/` — per-iteration gain plots

These optional PNGs show antenna phase versus time. Fixed steps with
`calmode="a"` can also produce amplitude plots. Plotting requires `casaplotms`
and, on Linux, a usable X display. AJISAI skips gain plots if either is
unavailable or plotting fails.
