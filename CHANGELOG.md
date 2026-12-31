# Changelog

All notable changes to AJISAI are documented in this file. The format is
based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0] - 2026-12-31

Less memory, a better phase correction on the baselines of antennas without a solution, a fix in how the rows of a gain
table are matched to the solutions of the data, and fixes in the held-out test. Per-antenna solution intervals can
also change the correction of baselines with two corrected ends (see Changed).
This is a minor release: the phase tables have a new zero point and there are new public functions, so the intervals,
the accepted stages and the images can differ from those of 0.3. The configuration fields and their defaults are those
of 0.3.4, and `ajisai.ASEBI_API` stays 17.

### Changed

- Reading the visibility summary of a large measurement set needs less memory: the per-row reduction works in place,
  the summary columns are assembled one at a time, and the states of later stages share the row arrays of the first
  state. For the same selected data every value, solution and image is unchanged.
- The phase tables are referred to the mean phase of the corrected antennas instead of the reference antenna. An
  antenna without a usable solution is left uncorrected, and on its baselines the phase error of the reference antenna
  lowered the coherent amplitude. In simulations with 20 to 50 % of the antennas without a solution the mean amplitude
  on these baselines rises from 0.80 to 0.90 in mild and from 0.42 to 0.59 in strong phase noise. Phase differences
  within one solution stay the same. Wrapping at ±180 degrees can affect interpolation and frequency scaling.
  On a baseline joining two tables each end follows its own averaging time. The correction can change even when
  both ends are corrected. Measurements found smaller errors on average than with the reference antenna at zero,
  though individual baselines can get worse. The held-out tests use the same rule, so the
  interval of a stage and its acceptance can change. The stage record gives the rule and summary
  statistics of the removed phase (`common_phase`). The mean is the worse choice where the antennas without a solution
  stand around the reference antenna; the implementation notes give the size and how rarely this occurs.
- An automatic project name drops only a trailing `.ms` of the input, so that `a.ms.b.ms` and `a.b.ms` no longer share a
  results directory.

### Added

- Warnings for a results directory with products of an earlier run (`preexisting_products` in the record) and for a solve
  per polarisation on data with one parallel hand, where G1 assumes two.
- `ajisai.gaincal_every_observation`: the gaincal call of every stage as a public function, for a calling pipeline that
  solves its own tables by the same rule.
- `gaps` argument of `write_ml_caltable` and `write_amplitude_caltable`: rows of an observation or window group may be
  missing. `per_hand` argument of `read_vis_summary` and `reduce_visibilities`: sums per hand.
- `ajisai.remove_common_phase`: the same step for phase tables that a calling pipeline solved itself.
- `ajisai.core.StorageError` and its subclasses `ajisai.core.MSCopyError` and `ajisai.core.TableReplaceError`: failures
  of the disk that stop the run, for a calling pipeline to tell apart from other errors. `ajisai.core.compare_ms_copy` compares the values of a copied
  measurement set with those of its source.

### Fixed

- A run on one field of a measurement set with several leaves the DATA of the other fields as they were in
  `final_selfcal.ms`. `applycal` had no field selection and gave them the gains of the chosen field. Observations without
  a solution also keep their DATA when the input has an old `CORRECTED_DATA` column. They got the values of that column.
- A measurement set whose tables are links to files outside it is copied with these tables. The working copy shared them
  with the input, so relabelling its frame could change the input.
- A stage for which only the candidates of one integration pass G1 stops with that reason. The even/odd test cannot
  score them, and the run ended with an error.
- `g1_per_field` uses the `threshold` it is given. The reason of a stage without a candidate names the field that failed.
- `phase_resolve` compares the two models with the G1 rule of the table it replaces (S/N divided by sqrt 2 for a solve
  per polarisation). A run does not use this function.
- The automatic choice of the reference antenna uses the antennas with rows of the selected field and their centre.
- The checks of the data skip fully flagged rows with undefined weights, rows flagged by `FLAG_ROW` and the cross hands.
  Such rows made the noise estimate undefined or stopped a run whose model was complete. Data without any parallel
  hand are read without their cross hands.
- The check of the maximum-likelihood phase table fails on zero or undefined gains. It took them for the phases written.
- The baseline-length test of the amplitude stage finds the rank of an array with missing baselines. A sparse array could
  show a trend that antenna gains explain.
- A file that cannot be removed gives a warning and is not listed in `deleted_files`. The run stops where the new product
  would have been written over it.
- `justification.json` is replaced only by a complete record. A second `run()` of the same object starts a new record.
- The spectral copies of the start models get new names, and temporary images no longer remove files of the same prefix.
- `correction_reach` counts the data left without a solution as not corrected.
- The TW Hya tutorial no longer removes an existing `twhya_continuum.ms`, and the demo script makes its
  download, extraction and split under temporary names, so that an interrupted one is not reused. An incomplete MS
  left by an older script is not detected.
- Different interval tables could shift a baseline even for constant antenna phases when different antennas
  contributed to the means. The stage now fits constant antenna offsets across all tables and scans of each
  observation and spectral-window group before taking each solution's residual mean. A single table and tables with
  matching times and contributors need no such fit. The record gives the
  passes of the fit and whether it converged (`common_phase.fit`).
- An execution block that shares its spw numbers but no antenna with the previous one keeps its gain solutions (12 m and
  7 m arrays at the same fixed frequencies, or two 12 m configurations with other antennas). gaincal refers the solutions
  of a spw number to one antenna and flagged all solutions of such a block without a warning. Such a block is now
  solved once more on its own, for the phase stages, the re-solve of a stage and the amplitude table, and its rows are
  replaced when that recovers solutions and loses none. The rows of all other blocks stay as they are. Where no block
  is lost there is one gaincal call and the table is unchanged. The record (`casa_references[].solves`) says what was
  solved again, and a warning names every observation without a solution.
- A failed write that CASA reports only by its error number (`[Errno 28]`, `errno=28`) stops the run, as one reported
  by its message does. It was taken for a gaincal without solutions. An input/output error, by its
  number (errno 5) or its message, counts as such a failure, also while the two halves of the band are read.
- A failed or full disk also stops the run while the Stokes I noise image, the user mask on the image grid, the frame
  labels of the working copy or a grown mask are written, and while a start model is read. The run went on with a
  warning and another noise estimate, no mask bound for the scales, the old labels, the mask as it was, or no start model.
- Data of an observation without a row in the gain table keep the previous stage's correction. `applycal` gave them the
  solutions of another observation with the same spw number and antennas, without a warning. gaincal leaves out an
  execution block whose noise column (`SIGMA_SPECTRUM` or `SIGMA`) is unusable although its `WEIGHT` is positive. The
  phase tables, the tables with per-antenna intervals and the amplitude table follow the rule. The stage record names
  the observation and its spws (`missing_observations`), and a warning gives the reason. The other observations get
  the solutions they would have had: such a gap no longer makes the maximum-likelihood table or the amplitude table
  fail its check.
- A gain table of an earlier solve that cannot be removed stops the run. Its solutions could be read as those of the
  new solve.
- In data mode, a phase stage that gets no solution, or none for one observation, although the data predict them is made
  once more from a new copy of the measurement set. The record (`empty_solve`) holds a comparison of the copy with its
  source. The run stops when the second copy differs from its source, before that copy is evaluated or solved; with
  equal copies the stage is rejected, or applied to the other observations. A copy that had been damaged ended the
  self-calibration as if the data had decided it.
- The names and file sizes of a copied measurement set are compared with those of the source, and a difference stops
  the run. casacore reads a truncated file as zeros without an error.
- A solve per baseband is used when any baseband has solutions. It was rejected when the last one had none, and gaincal
  stopped when the first one had none.
- Rows of a gain table over several scans are matched to the solution whose data cover their time. gaincal writes such
  a solution at a mean time in which a scan with a fainter model weighs less. With short scans spread over a long time
  that lay farther from the predicted time than the matching allowed: the G1 gate left the rows alone without a
  warning, and the maximum-likelihood phase table failed its check and was not used. The gate and the
  maximum-likelihood tables now share one rule (`ajisai.solint.match_solution_units`), and the gate also uses the
  spw a row is labelled with to tell solutions of the same times in different scans apart.
- Rows the G1 gate cannot match to a solution give a warning with the observation and the number of rows. The stage
  record gives them per observation (`g1_gate_applied.unmatched_per_observation`).
- The held-out test corrects a baseline with one solved antenna by that antenna's phase, as `applycal` with
  `applymode="calonly"` does. It left such a baseline uncorrected and counted no solution noise for it, so the stage
  was judged on other data than the ones imaged. The per-antenna test and the uniform test now follow one rule.
- A candidate is not scored and not applied when training solutions below the range of the loss table (S/N 2) change its
  loss correction by more than 0.001, and the record says why. Such a candidate could win by an extrapolated
  correction, or stop the run with an `OverflowError`. The check also holds for the re-solve of a stage against a later
  model, whose decision is then `"keep"`, and with `acceptance="same_data_snr"`. Rule B looks for its minimum
  among the candidates with a finite score.
- After a stage solved per polarisation (stage 1 by default, and the constants stage) the held-out test uses the data
  before any correction again. It brought the data of a row back with one phase for both parallel hands although their
  corrections differed. For rows of S/N 3 whose hands differ by 0.1 rad that changed the held-out sums by 1 % in the
  median and by more than 5 % in one row of twenty. Each hand is now brought back by its own phase. The repeated solve
  of such a stage also leaves out the antennas that the S/N of one hand left out of its table. The interval of a
  later stage and its acceptance can change; the stages up to the first per-polarisation one, and runs without one, are
  unchanged. The record of a stage evaluated this way says `phase_tracking: "per_hand"`.
- The loss correction no longer counts an antenna without a solution. Such an antenna is not corrected, so it gets no
  solution noise. Its assumed loss favoured the stage: with several of them a stage that only fitted noise could be
  applied.
- The maximum-likelihood phase solver removes antennas below `minblperant` until the set no longer changes, instead of in
  at most three passes.
- A stage compares every other grouping of the spectral windows with the default grouping, and each has to pass G1 with
  its own solutions. The second alternative was compared with the first one when that had passed, and G1 was that of
  the default grouping. The record of the chosen candidate gives the values of the chosen grouping.
- The short-baseline flux test (G3) uses the noise scale of the rows of each EB, measured per spectral window, instead
  of the median over all rows. EBs that share a window number are measured together. An amplitude correction whose flux
  ratio cannot be evaluated is rejected.
- The amplitude corrections are normalised as they are applied, interpolated in time and with the ends without a solution
  at 1. When antennas had a solution in part of the intervals only, their geometric mean differed from 1 (by up to 0.7 %
  in a test case).
- Real `DATA` with a complex model no longer stops the reading of the visibilities.
- `import ajisai` works when casatools fails at import with an error other than `ImportError` (for example when its
  runtime data cannot be found or downloaded). CASA then counts as unavailable, and the `RuntimeError` of a run or a
  main function includes the original import error.
- The default project name no longer comes out empty when `vis` ends with a slash.
- A run no longer deletes its input when that is a product of an earlier run in the same results directory, such as
  `final_selfcal.ms`. An input (the MS, start models, mask, candidate regions) that is a file the run writes or removes,
  holds one or lies inside one, also through a link, is refused before anything is written, and the functions that
  remove working files refuse to remove an input. The measurement and amplitude functions follow the same rule. An MS
  inside `intermediate/`, `diagnostics/` or `amplitude/` of the results directory is refused whatever its name.
- An `applycal_interp` without `PD` is refused where a phase table solved from several windows would be applied with it.
  The phases were then applied without the frequency scaling that the held-out test assumes. The check reads the
  configuration only, so `spw_mode="auto"` with such an `applycal_interp` is refused for data with one window too.
  Without `PD`, use `stage1_rule="per_part"` with `phase_apply="expanded"`, or with `spw_mode="spw"` and no `"spw"` in
  `combine`.
- `mode="fixed"` makes no final products when no stage has a finite quality metric. It delivered the initial image as
  the best one. The record gives the reason and names `final_selfcal.ms`, `final.image` and `final.fits` of an earlier
  run that are still there. A schedule
  without steps (`steps=()`) delivers its only image as before.
- After a failure AJISAI writes the exception to `justification.json` under `error`, if the disk allows it. A run that
  the checks of the input and the configuration refuse writes no record.
- `n_kept` in the RMS records is the number of pixels after the clipping; it was the number before it. No RMS or
  decision changes.
- Settings that had no effect or failed later are refused with a `ValueError`: an `on_iter_anomaly` other than
  `"log_only"`, a `SelfcalStep.calmode` other than `"p"`, `"a"` and `"ap"`, and a `stall_chunk_niter` below 1.
- An unknown `quality_metric` is refused with a `ValueError` instead of being read as `"peak_snr"`.
- The check that no input lies inside a file of the run follows the links inside the input. An input whose tables are
  links into a results directory lost them when that directory was cleared for a new run.
- `justification.json` keeps its file mode when it is replaced. Another file with the name of the temporary record is no
  longer overwritten.
- The solution-noise loss of a band split is weighted by the model power of the half it is evaluated on, as the
  coherence is. The two halves differ for an odd number of channels, so the interval of a stage can change.
- Two integrations of short scans can no longer share a cell of the time grid when both start half an integration off it.
- The antennas of the jackknife are those with weight on the evaluated rows. Fully flagged antennas were counted.
- Per-antenna intervals: antennas without a baseline path to the reference antenna get no S/N and no part in the mean
  phase. Rounding could give them a finite S/N.
- The check of the model column looks at cross-correlations only.
- A failed `split` stops the run instead of recording the incomplete MS as a result, and an MS of an earlier attempt that
  cannot be removed is no longer used in its place.
- Links left by an earlier run at the names of the final image and FITS file are found and replaced, also when their
  target is gone.
- The on-source time counts the field that is used when the field is chosen automatically or its name is shared.
- The amplitude stage run on its own finds a reference antenna given by name among the antennas of the selected field.
- When only one field fails with the spectral windows combined, the reason names that field.

### Documentation

- The API reference covers the entry points, every configuration field and selected helper functions, with parameters,
  returns and main exceptions. Outdated statements are corrected: several execution blocks per run, the stage count
  of the data schedule, and the names that give the same quality metric.
- The multi-field examples write each field to its own directory.
- The installation guide lists which Python goes with which CASA version.
- The paper's references give the author lists of Blackburn et al. (2019) and Pesce et al. (2024) as published.
- The TW Hya example shows the output of this version with a CASA version that is on PyPI. The tutorial gives the run
  time, memory and disk space, and how to compare a run with the reference. Compared with the example of 0.3.1 shown
  before, stage 2 takes a nominal interval of 72.58 s instead of 42.34 s. The final image has a dynamic range of 218.03
  instead of 217.79 and an RMS of
  1593.44 uJy/beam instead of 1597.24.
- The README shows only the default schedule.
- A new page, "How AJISAI works", explains the method with figures and equations. The design page is shorter and
  explains the decision rules. Its table operations and special cases moved to a new page of implementation notes.
- The example of a fixed schedule in the configuration guide runs as it stands, and the output guide shows how to read
  the record with a strict JSON reader.

## [0.3.4] - 2026-12-18

A metadata release. The code is that of 0.3.3: the same data and configuration give the same results.
`ajisai.ASEBI_API` stays 17.

### Documentation

- The package summary on PyPI gives the full name, "Automated Justification-based Imaging and Self-calibration for
  ALMA Infrastructure", as in the README, `CITATION.cff` and the Zenodo archive.
- The README images use absolute addresses, so that they also show on the PyPI page.

## [0.3.3] - 2026-12-18

A packaging and maintenance release. The computations are those of 0.3.2: the same data and configuration give the same
results. `ajisai.ASEBI_API` stays 17.

### Fixed

- The `casa` extra installs `six`. The `casatasks` 6.7.0 wheels on PyPI import it without declaring it, so
  `import casatasks` failed in a clean environment and every CASA test was skipped.

### Added

- AJISAI is published on PyPI: `pip install ajisai`, or `pip install "ajisai[casa]"` with modular CASA. Each GitHub
  release builds and checks the package and uploads it with trusted publishing.
- Continuous integration runs the CASA tests with modular CASA from PyPI. The job fails if CASA does not import.
- A code of conduct, an issue template for questions, and a section in `CONTRIBUTING.md` on support, maintenance and
  decisions.

### Documentation

- How to fetch the runtime data of modular CASA, and how to run the CASA tests.
- The links in the README point to the repository, so that they also work on PyPI.
- `LICENSE` keeps the copyright notice on one line, so that the MIT text is recognised.
- Paper: related tools and why AJISAI is a separate package, the cost of testing on held-out data, funding and
  competing interests.

## [0.3.2] - 2026-12-17

This first public 0.3 release covers changes since 0.2.1. The companion API version is `ajisai.ASEBI_API = 17`.

### Changes that alter results of 0.2 runs

- `SelfcalSchedule(mode="data")` now chooses up to three main phase stages and their solution intervals from the data.
  AJISAI selects the last accepted stage, or the initial image and data if no stage passes.
- `SelfcalSchedule(mode="fixed")` restores the 0.2 sequence of phase at `inf`, `6*IT`, `3*IT`, then amplitude at `inf`.
  Fixed mode selects by `AJISAIConfig.quality_metric` and accepts custom `steps` in place of `FIXED_SCHEDULE_STEPS`.
- `SelfcalSchedule.amplitude="never"` makes data mode phase-only by default. Fixed mode follows `steps`.
- Data mode requires `gaintype="T"`, `applymode="calonly"`, `applycal_interp` starting with `linear` and only `scan` or `spw` in `combine`.
- `GainCalConfig` now defaults to `minsnr=3.0` (was 1.5) and `calwt=False` (was `True`), preserving visibility weights.
  `applycal_interp="linearPDperobs"` replaces `"linearPD"` to keep interpolation within each observation.
- `ImagingConfig.cell_rule="umax"` sets `cell` to `1/(5 u_max)` using the longest unflagged projected
  baseline in wavelengths. `cell_rule="percentile"` restores the 90th-percentile rule with `cellpix`.
- The default `imsize` covers the primary beam down to 20% at the lowest frequency, using the smallest dish (12 m fallback).
  AJISAI rounds up to an even 5-smooth size (prime factors 2, 3 and 5 only). Set `cell` and `imsize` to fix the grid.
- `ImagingConfig.gain` rises from 0.05 to 0.1. Default `scales` are now 0, 1 and 3 times the measured
  dirty beam width in pixels. Use `gain=0.05` and `scales=(0, 10, 30)` for the old defaults.
- `ImagingConfig.threshold_mode="pure_noise"` sets the same CLEAN threshold for every round at three times
  the thermal noise (`threshold_nsigma=3`). `threshold_mode="image_rms"` uses `threshold_factor` times the previous RMS.
- `ImagingConfig.final_depth=(3, 2, 1, 0.5)` continues the selected CLEAN at successively lower multiples
  of thermal noise until flux converges or the steps run out. `final_depth=()` keeps the selected image.
- `rms_method="sigma_clip_excl"` and `"sigma_clip"` correct for clipping. At `rms_sigma=3`, dividing by
  0.98485 raises RMS about 1.5% and lowers S/N and dynamic range by about 1.5% on the same image.
- AJISAI leaves the input measurement set (`AJISAIConfig.vis`) read-only. Allow extra disk space for copies.
  Read calibrated visibilities from `DATA` in `final_selfcal.ms`. AJISAI no longer adds `CORRECTED_DATA` to the input.
- `refant_strategy="hybrid"` uses 3-D distances to the centroid of antennas with data. Flag counts,
  reference selection and per-antenna intervals distinguish repeated names by zero-based `ANTENNA` row.

### Added

- `mode="data"` first tests one solution per execution block (EB). AJISAI ranks intervals using the noise scale,
  solution S/N rate and phase structure function. Candidates need a median predicted S/N of at least 5.
- `AJISAIConfig.acceptance="heldout"` tests gains on alternate integrations or, for short scans, band halves.
  Stage 1 tolerates a loss of up to 2σ. Later stages need more than 1σ improvement after noise correction
  and are rejected if dynamic range falls, the uncertainty is unusable or the solution repeats with negligible change.
- For benchmarks, `acceptance="same_data_snr"` requires S/N to rise on the fitted data. AJISAI still selects intervals on held-out data.
- `GainCalConfig.spw_mode="auto"` starts with separate windows (SPWs). If stage 1 fails the S/N test, it
  retries with combined windows. `"spw"` keeps windows separate. Either `"all"` or `combine="scan,spw"` combines them.
- In `spw_mode="auto"`, shorter stages combine windows unless separate basebands or windows test better.
  After an accepted short stage, AJISAI can refit per-window constants and repeat the fit up to five times.
- `stage1_per_polarisation=True` separates polarisations when S/N permits. `stage1_rule="common_first"`
  fits a common phase before the offsets. The default `"per_part"` fits each part independently.
- Later short stages use `phase_solver="ml"` for maximum-likelihood (ML) phases with cross-validated S/N ≥ 2.
  `phase_solver="casa"` selects `gaincal`, also used when the band cannot be split or an ML table fails validation.
- `h3_rule="walk_ab"` searches neighbouring intervals on held-out data. `"ajisai"` limits the search.
  For rapid phase changes, `applycal_interp` can switch to nearest if it beats linear by more than 2σ.
- `per_antenna="on"` lets combined ML solves use different intervals if they beat a common interval by over 1σ.
  Use `per_antenna="off"` to keep one interval. `applied_by_id` lists the intervals assigned to each antenna row.
  `per_antenna_band_correction="two_sided"` corrects both tables for noise loss in band comparisons (default `"one_sided"`).
- `phase_apply="expanded"` scales phases per window before interpolation. The default `"linearPD"` leaves scaling to CASA.
- `SelfcalSchedule(amplitude="conditional")` can fit amplitudes after the final image converges. AJISAI tests
  gains per EB, per scan or per EB and window, checks for baseline trends and common variations across antennas,
  and normalises gains per EB and window group. The default held-out test requires more than 2σ improvement.
  If closure, image quality and corrected flux checks pass, AJISAI keeps `final_selfcal_amplitude.ms` alongside the phase data.
- `AJISAIConfig.field="*"` combines all fields with rows for phase and amplitude solves. Data mode checks S/N
  per field. Multiple fields require `phase_shift=False`. For multiple pointings use a gridder such as `gridder="mosaic"`.
- `ImagingConfig.phasecenter` sets the image centre. `startmodel` supplies an initial model per Taylor term.
  `mask_mode="user"` accepts a CRTF region file or CASA mask image through `user_mask`.
- `ImagingConfig.mask_growth="sfg"` grows a copy of a user CRTF in data mode. Once the peak changes by
  less than 2%, it can add attached emission seen in successive accepted stages. Growth defaults to `"off"`.
- `mask_growth_search` sets smoothing scales in beams to search for both attached and detached emission.
  `mask_growth_search_detached_at_level=True` also tests peaks that separate at a higher threshold.
- `mask_growth_candidates` accepts a CRTF or a mapping of names to files. AJISAI clips and tests each region
  for excess residual variance, saves additions by origin and fills holes smaller than a beam.
- Detached regions need local significance and support in both data halves. `AJISAI(config, halves=...)` can
  supply residuals and point spread functions. AJISAI subtracts accepted sources before retesting the rest.
- `mask_growth="sfg"` undoes additions that no accepted gain solve confirms. A stalled stage CLEAN retries
  once without the newest addition. AJISAI remakes affected images and models while retaining the gains.
- `ImagingConfig.stall_check=True` monitors CLEAN in chunks of `stall_chunk_niter` iterations for flux
  oscillations, CASA divergence and runaway residuals. `stall_window` and `stall_false_rate` tune the checks.
- `final_aperture_arcsec` overrides the mask for flux measurements. `final_image.steps` records flux and bias by depth.
  AJISAI measures each mask component and estimates errors from noise correlations. CLEAN stops when residual flux
  or the change in corrected flux falls within the larger of three standard errors and 1% of corrected flux.
- `AJISAI(config, progress=callback)` reports events also saved in `progress.jsonl`. `AJISAI.stages` and
  `justification.json` record decisions in `selection` and gain tables, models and settings in `solve` (`ajisai.SOLVE_INFO_KEYS`).
- `selection.flag_reasons` explains solution flags. `selection.correction_reach` shows the weight receiving
  direct, interpolated or previous corrections by window, antenna row and projected baseline length (12 logarithmic bins).
- `selection.phase_sums.best_fraction` estimates how much of the predicted phase fits held-out data.
  On matching grids, `ajisai.peaks` records a stationary peak, a swap in brightness rank or a shared shift in `peak_tracking`.
- `ajisai.selfcal_measurement`, `selfcal_amplitude` and `amplitude_closure_after` expose individual steps to
  pipelines. `AJISAI.selfcal_summary()` returns stages and products. `caller="asebi"` disables interactive masking.
- `ajisai.core.amplitude_resolve` refits line data with the original flags. `ajisai.core.phase_resolve` can return a new
  CASA table if the final model improves a per-window phase fit by over 1σ on held-out data. Neither applies its table.

### Changed

- `ImagingConfig.noise_leakage="subtract_i"` fits and removes Stokes I leakage from dirty Q or V when at least
  50 pixels have |I| above 5σ. `"none"` uses raw Q or V noise. Without paired hands AJISAI uses the dirty image RMS.
- `nterms>1` selects `mtmfs` with optional `reffreq`. Statistics, FITS exports and plots use term zero.
  With `gridder="standard"`, `ft` predicts the model from all Taylor terms. Other gridders use `tclean`.
- With `refant_strategy="manual"`, `refant_manual` accepts a row or name. Repeated names use the hybrid rule
  among matches with data. `refant_id`, `gaincal_refant` and `casa_references` show the choice and any substitutions.
- `results_dir` keeps `intermediate/selfcal_<N>.ms` with calibrated data and model for each applied round.
  `metrics.csv` adds `image_base`, `threshold_jy`, `solint_s` and `caltable`. `deleted_files` records cleanup.
- `selfcal_summary.png` and `selfcal_images.png` mark rejections. AJISAI skips gain plots without `casaplotms` or a display.

### Fixed

- `phase_shift=True` uses the exact dirty image peak or reads colon-separated `phase_center` declinations as degrees.
  It follows renumbered fields and updates FIELD and SOURCE in their own frames. `icrs_to_j2000` now requires CASA.
- `relabel_j2000_to_icrs=True` changes J2000 labels only on copies of ALMA data from before Cycle 3.
- `rms_method="annulus"` requires a positive `rms_target_radius_arcsec`. Below 100 off-source pixels, it and
  `sigma_clip_excl` use the whole-image MAD by default. `rms_min_beams` lets `sigma_clip_excl` fall back to residuals.
- `uvtaper` accepts unitless widths in wavelengths and a position angle. With `nterms=1`, `mtmfs` runs as multiscale CLEAN.
- AJISAI filters unsupported `scales` and stops on an empty initial CLEAN when `niter>0`. It checks frequency
  coverage, image weights and model channels. `ft` uses temporary copies to cover Doppler-shifted band edges.
- Even with `stall_check=False`, a runaway final CLEAN falls back to the selected stage for `final.image` and `final.fits`.
- `GainCalConfig.spwmap` controls fixed runs. Data mode derives maps from gain-table labels per observation
  and maps separate windows to themselves. Combined gains use bandwidth-weighted reference frequencies.
- `get_on_source_time` separates scans by observation. Integration time follows `field`. Data mode accounts for
  flagged scan starts and time averaging, aligns mixed integration times when possible and falls back to `WEIGHT` per row.
- Full disks, exceeded quotas and read-only errors during `gaincal` or final copies in `results_dir` now stop the run.

### Removed

- AJISAI no longer writes `intermediate/selfcal_<N>_avg.ms` or the `selfcal_avg_ms` column in `metrics.csv`.

## [0.2.1]

### Added

- `selfcal_images.png`: the CLEAN image of every self-calibration round in
  one row, left to right in the same order as the summary plot, on a shared
  `inferno` colour scale. Two rows by default (linear, and a `gamma = 0.3`
  power-law stretch that brings up faint emission), each with its own
  colour bar; the field shown is 10 beams wide by default; the best round
  is framed. A run that stopped early simply has fewer panels.
- `PlotConfig` (`AJISAIConfig(plots=PlotConfig(...))`) with the gallery
  options: colour map, the two `gamma` values, field of view (in beams or
  arcsec), and centring on the phase center or the source peak.
- `ajisai.plotting` module holding the figure code, and
  `plot_from_workdir(workdir,...)` to regenerate the three PNGs from an
  existing output directory without CASA, e.g. with a different `gamma`.

### Changed

- `selfcal_summary.png`: one tick per round, labelled with what the round
  did (`no self-cal`, `1st: phase / inf`, `2nd: phase / 36 s`,...)
  instead of fractional iteration numbers; the best round is marked in
  every panel and named in the legend; integer tick labels; the beam panel
  keeps a minimum y range so that a sub-percent beam change is not drawn as
  a jump; `ok` points and the best line are drawn in AJISAI purple.
- `ajisai_refant_selection.png`: square frame with the same X/Y scale and
  a colour bar of the same height; flagged fraction in 0.25-wide bins of
  the `Purples` colour map centred on the flag threshold; excluded antennas
  crossed out in grey; the chosen antenna ringed in light purple.
- All figures use a serif font (Times New Roman where installed, with
  fallbacks) and inward ticks, and are saved at 150 dpi (was 120). The
  style is applied per figure and does not change the caller's matplotlib
  settings.
- `plot_refant_selection()` moved to `ajisai.plotting` (still importable
  from `ajisai`); `outpath` is now optional and the figure is returned.

## [0.2.0]

### Added

- Each self-calibration iteration now also writes a channel-averaged copy of
  its measurement set, `intermediate/selfcal_<idx>_avg.ms`, in which every
  spectral window is averaged to a single channel. The copy is meant for
  quick inspection and downstream continuum analysis and is not fed back
  into the self-calibration loop; its path is recorded as `selfcal_avg_ms`
  in the per-iteration metrics and in `justification.json`.
- **TW Hya demo validated end-to-end on real CASA.** The pipeline ran on
  the public ALMA TW Hya Band 7 dataset (Project 2011.0.00340.S) with all
  defaults and completed all 4 self-cal iterations with `status="ok"`.
  Reference results:
  - Dynamic range: 81.06 (iter 0) -> 246.49 (iter 4), a **3.04x improvement**.
  - Off-source RMS: 4115.18 -> 1443.90 uJy/beam, a **2.85x reduction**.
  - Peak: 333.59 -> 355.91 mJy/beam (+22.32 mJy, +6.7%).
  - Beam: 482.8 -> 480.1 mas (essentially unchanged).
  - Hybrid refant selection chose DA42 after filtering out 7 of 26 antennas
    with flagged fraction >= 25% (19 antennas passed the filter).
  - Pipeline-derived parameters: median freq 372.65 GHz, integration time
    6.048 s, on-source 30.64 min, cellsize 0.066", imsize [375, 375],
    MRS 4.51".
- `docs/_static/selfcal_summary.png`, `docs/_static/ajisai_refant_selection.png`:
  reference figures from the TW Hya demo run, embedded in README and tutorial.
- `docs/_static/metrics.csv`, `docs/_static/justification.json`: reference
  outputs from the demo run committed to the repo for byte-by-byte
  comparison against users' own runs.
- TW Hya tutorial updated with precise reference numbers, per-iteration
  metrics table, and embedded figures.
- README has a new "Example results: TW Hya Band 7 demo" section.
- Community files: `CONTRIBUTING.md` (development setup, tests, lint,
  pull-request workflow, and design policy), GitHub issue templates for bug
  reports and feature requests, a pull-request template, and a "Support and
  contributing" section in the README.
- Citation metadata: `CITATION.cff`, `.zenodo.json`, and a Zenodo DOI badge
  in the README. The README citation section points to the published ApJ
  paper and the Zenodo record.
- Project logo and the name and design rationale in the README.

### Changed

- The design page of the documentation describes AJISAI's design on its own
  terms; its comparison table was replaced by an "At a glance" table.
- Installation instructions install from GitHub; a PyPI release is planned.

### Fixed

- `phase_shift=True` no longer crashes on ICRS datasets. `icrs_to_j2000`
  now accepts CASA's declination format with `.` separators
  (e.g. `-34.17.38.348`) as well as the space-separated form, and writes the
  J2000 declination in a form that CASA `fixplanets` parses as an angle.
- `.zenodo.json` described the final image as the one with the highest peak
  signal-to-noise ratio; it now says dynamic range, matching the default
  `quality_metric`.
- `examples/run_twhya_demo.py`: SSL verification failure on some monolithic
  CASA distributions (`CERTIFICATE_VERIFY_FAILED`) is now avoided by using
  `certifi`'s CA bundle when available.
- `examples/run_twhya_demo.py`: switched plotms invocation from
  `casatasks.plotms` to `casaplotms.plotms` to match modern CASA where
  `plotms` was moved out of `casatasks`.
- `examples/run_twhya_demo.py`: made the demo runnable from inside a CASA
  interactive prompt (`exec(open(...).read())`) without losing the
  `prepare_data` entry point.

### Added (test/CI infrastructure)

- pytest test suite under `tests/` with 93 unit tests covering:
  - `ms_utils` pure-math helpers (`_smallest_5_smooth_at_least`,
    `_round_to_sig_figs`, `_baars_taper_factor`,
    `_parse_uvtaper_to_image_fwhm`, etc.)
  - `pick_cell_imsize` math reproducing the V883 Ori golden output
  - `AJISAIConfig` validation (defaults, immutability, phase_center
    3-tuple semantics, mask_mode validation, rms_method warnings)
  - FITS loader (`load_fits_image`) on a synthetic CASA-style image
  - RMS estimators (`compute_rms`) on noise-only and source+noise
    synthetic FITS images
  - the channel-averaged MS step and the RA/Dec string parsing used by
    `icrs_to_j2000`
- `tests/conftest.py` with reusable synthetic FITS fixtures and a
  `@pytest.mark.casa` marker that auto-skips when CASA is unavailable.
- GitHub Actions CI workflow (`.github/workflows/ci.yml`):
  - pytest matrix across Python 3.10, 3.11, 3.12
  - Sphinx HTML build sanity check
  - ruff lint job (advisory only in v0.1)
- pyproject.toml `[tool.pytest.ini_options]` and `[tool.coverage]`
  configuration.
- CI status badge in README.

## [0.1.0]

Initial public release.

### Added

- `ajisai` package with class-based architecture:
  - `AJISAI` orchestrator class
  - `AJISAIConfig` hierarchy (`ImagingConfig`, `GainCalConfig`,
    `SelfcalStep`, `SelfcalSchedule`)
- Native MS-query utilities in `ajisai.ms_utils` that replace seven
  `analysisUtils` functions: `get_array_info`, `get_on_source_time`,
  `get_median_frequency`, `get_baseline_at_percentile`,
  `pick_cell_imsize`, `rad_to_radec`, `icrs_to_j2000`. Validated against
  the analysisUtils golden output `[0.0081, [4800, 4800]]` for the
  V883 Ori 232 GHz test case.
- Sigma-clipping + center exclusion as the default off-source RMS
  estimator (`rms_method="sigma_clip_excl"`), validated to agree with
  the legacy annulus method within 1% on G204SW_TM12.
- Hybrid reference-antenna selection (flag-fraction filter + nearest to
  geometric center) with single-panel justification PNG.
- Phase shift functionality (off by default). Supports auto-detection
  via `imstat` max pixel and manual `phase_center=(ra, dec, frame)`
  with `"ICRS"` or `"J2000"` frames; ICRS inputs are converted to
  J2000 for `fixplanets` and the MS frame label is restored to ICRS
  afterwards.
- uvtaper-aware cell size: `pick_cell_imsize` computes the predicted
  effective beam as the quadrature sum of the untapered beam and the
  taper image-domain FWHM. After `_make_dirty_image`, AJISAI compares
  the actual beam against the prediction and warns if they differ by
  more than 20%.
- CLEAN mask modes: `auto-multithresh` (default), `interactive` (CASA
  ≤ 6.6 only), `user` (pre-made mask file), `none`.
- Structured `justification.json` output recording every parameter
  choice and its rationale.
- Four-panel self-cal summary plot (`selfcal_summary.png`).
- Per-iteration gain diagnostics under `diagnostics/`.
- Multi-field workflow via `list_target_fields()` helper.
- ASCII banner displayed at the start of `run()`; controllable via
  `cfg.show_banner`.
- Standalone TW Hya demo (`examples/run_twhya_demo.py`) that performs
  download, pre-processing, and AJISAI run end-to-end.
- Standalone RMS-method comparison tool (`tools/sigma_clip_rms_test.py`).
- Sphinx documentation with installation, quickstart, tutorial,
  configuration reference, output artifacts, design philosophy, and
  auto-generated API reference. ReadTheDocs configuration included.

### Design decisions

- Deterministic fixed schedule (3 phase + 1 amp by default); all
  iterations run to completion. Best image is selected by dynamic range
  at the end. Anomalies are logged but never alter pipeline flow.
- Pixel-accurate phase center via `imstat` max pixel (no Gaussian fit).
- ALMA continuum focus; line/mosaic/spectral-scan support is out of scope
  for v0.1.

### Removed / Replaced

- `analysisUtils` runtime dependency. AJISAI no longer requires the
  110,000-line analysisUtils source code.
- `imdata` runtime dependency. FITS image loading is implemented
  directly on top of astropy.

[0.4.0]: https://github.com/Y-Masayuki/AJISAI/compare/v0.3.4...v0.4.0
[0.3.4]: https://github.com/Y-Masayuki/AJISAI/compare/v0.3.3...v0.3.4
[0.3.3]: https://github.com/Y-Masayuki/AJISAI/compare/v0.3.2...v0.3.3
[0.3.2]: https://github.com/Y-Masayuki/AJISAI/compare/v0.2.1...v0.3.2
[0.2.1]: https://github.com/Y-Masayuki/AJISAI/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/Y-Masayuki/AJISAI/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Y-Masayuki/AJISAI/releases/tag/v0.1.0
