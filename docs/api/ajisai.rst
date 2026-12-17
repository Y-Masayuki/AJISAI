``ajisai`` — main package
=========================

.. py:module:: ajisai

AJISAI 0.3.2 records the run configuration, measurements and reasons
for principal decisions. Reproducing automated decisions requires the
same data, configuration, software and masks. The input measurement
set (MS) stays unchanged. Accepted stages keep their MSs. Rejected
attempts keep the diagnostics available at rejection.

Import the main classes from ``ajisai``. For independent fields include
the ID in each project name because names can repeat.

.. code-block:: python

   from ajisai import AJISAI, AJISAIConfig, list_target_fields

   vis = "data.ms"
   for f in list_target_fields(vis):
       cfg = AJISAIConfig(vis=vis, field=f["id"],
                          projname=f"run_{f['id']}_{f['name']}")
       AJISAI(cfg).run()

.. py:module:: ajisai.core

Main class and configuration
----------------------------

.. py:class:: AJISAI(config, progress=None, halves=None)

   Prepare a run with an :class:`AJISAIConfig`. An optional ``progress``
   callback receives a dictionary for each event. The ``halves`` callback
   supplies split residuals and PSFs for candidate validation.

   .. py:method:: run()

      Run the pipeline and return this instance. Derive default scales
      from the measured beam and check them against the PSF. Make the
      initial CLEAN, follow the schedule and write the :doc:`../outputs`.
      Data mode allows three main attempts, one eligible constants stage
      and up to five re-solves. Conditional amplitude calibration can
      replace the delivered image and add a separate final MS.

   .. py:method:: select_refant()

      Return the reference antenna record using the configured strategy.

   .. py:method:: compute_image_stats(fitsfile, rms_method=None)

      Measure peak, RMS, signal-to-noise ratio and dynamic range.
      The optional RMS method overrides the configured estimator.

   .. py:method:: select_best_iteration()

      Return the index with the largest finite configured metric.
      Fixed mode uses this method. Data mode selects the last accepted
      stage or the initial CLEAN.

   .. py:method:: selfcal_summary()

      Return available stage decisions, solves, models and product paths.

.. autoclass:: ajisai.core.AJISAIConfig
   :members:
   :exclude-members: __init__

.. py:class:: ImagingConfig(robust=0.5, weighting="briggs", niter=50000, gain=0.1, cyclefactor=1.5, deconvolver="multiscale", gridder="standard", pbcor=False, parallel=False, uvtaper=(), nterms=1, cell=None, imsize=None, phasecenter=None, cell_rule="umax", cellpix=10, reffreq=None, scales=None, threshold_mode="pure_noise", threshold_nsigma=3.0, threshold_factor=1.0, noise_leakage="subtract_i", final_depth=(3.0, 2.0, 1.0, 0.5), final_aperture_arcsec=None, stall_check=True, stall_chunk_niter=1500, stall_window=6, startmodel=(), stall_false_rate=0.01, mask_mode="auto-multithresh", user_mask=None, mask_growth="off", mask_growth_candidates=None, mask_growth_search=(), mask_growth_search_detached_at_level=False, sidelobethreshold=2.0, noisethreshold=4.25, lownoisethreshold=1.5, minbeamfrac=0.3, growiterations=75)

   Science CLEANs share the configured geometry. Dirty images use one
   term. A restart can reuse an existing mask. See :doc:`../configuration`
   for masking, convergence and final imaging.

.. autoclass:: ajisai.core.GainCalConfig
   :members:
   :exclude-members: __init__

.. autoclass:: ajisai.core.SelfcalStep
   :members:
   :exclude-members: __init__

.. py:class:: SelfcalSchedule(steps=FIXED_SCHEDULE_STEPS, mode="data", amplitude="never")

   Data mode starts with one solution per execution block (EB).
   Candidates include scan divisors, extra intervals to fill gaps over
   a factor of two, the scan and the EB. A stage-1 skip can continue.
   A stop ends the main loop of up to three attempts. With automatic
   grouping, multiple windows and an accepted short stage, AJISAI tries
   per-window constants. Acceptance allows up to five more re-solves.

   Fixed mode attempts the supplied steps and maximises the configured
   quality metric. See :doc:`../design` for acceptance and :doc:`ampstage`
   for the optional amplitude stage.

.. py:class:: PlotConfig(images_cmap="inferno", images_gamma=1.0, images_gamma2=0.3, images_fov_beam_factor=10.0, images_fov_radius_arcsec=None, images_center="phase")

   Control the field of view, centring, colour map and stretches of the
   image gallery. Missing images have status panels.

.. autodata:: ajisai.core.FIXED_SCHEDULE_STEPS

Calling the pipeline
--------------------

.. py:function:: selfcal_measurement(vis, *, results_dir, field=None, imaging=None, gaincal=None, refant=None, projname=None, verbose=False, halves=None, **options)

   Run measurement self-calibration and return the completed :class:`AJISAI`.
   Data mode is required. Amplitude calibration defaults to off. The default
   imaging configuration disables the final CLEAN. Pass a schedule or an
   imaging configuration to override those defaults.

.. py:function:: selfcal_amplitude(vis, *, model_images, results_dir, nterms=1, reffreq_hz=None, field=None, refant=None, refant_id=None, peak_snr=None, eb_weights=None, excluded=None, eb_names=None, depth_rule_met=None, mask_growth_stopped=None, mask=None, acceptance="heldout", gaincal=None, verbose=False, gridder="standard", cell=None, imsize=None, phasecenter=None)

   Evaluate an amplitude stage on a copy using the supplied model images.
   Read ``result["record"]`` for its decision. If applied, ``stage_ms``,
   ``table`` and ``applycal`` describe the correction. The caller remakes the
   image and checks closure with the new model.

.. autofunction:: ajisai.core.amplitude_closure_after

.. py:function:: phase_resolve(vis, *, stage, solve, selection, engine_table, model_images_old, model_images_new, results_dir, nterms=1, reffreq_hz=None, nterms_old=None, reffreq_old_hz=None, field=None, refant=None, refant_id=None, gridder="standard", cell=None, imsize=None, phasecenter=None, minblperant=None, write_table=True, verbose=False)

   Compare the last accepted phase solve under the original and updated
   models. Supply the original ``solved_on`` data and stage records.
   A replacement table can be written for a compatible CASA phase solve.
   ML, per-antenna, combined-window and common-first stages support
   comparison only. This function applies no gains.

.. py:function:: amplitude_resolve(vis, *, engine_table, candidate, model_images, results_dir, nterms=1, reffreq_hz=None, field=None, refant=None, refant_id=None, eb_names=None, gridder="standard", cell=None, imsize=None, phasecenter=None, gaincal=None, verbose=False)

   Re-solve an amplitude candidate on other channels of the same observations.
   Use the supplied table's gates and the new model images.

.. py:function:: amplitude_f_corr_check(before_step, after_step)

   Compare corrected fluxes using the larger of the two final depth widths.
   An unavailable flux gives an unmeasured result.

Images and reference antennas
-----------------------------

.. autofunction:: ajisai.core.load_fits_image

.. py:function:: compute_rms(fitsfile, method="sigma_clip_excl", exclude_factor=5.0, sigma=3.0, maxiters=5, target_radius_arcsec=None, min_beams=None)

   Return the off-source RMS and estimator details. The default excludes
   a central circle before clipping. Clipping bias is corrected for
   ``sigma > sqrt(3)``. The annulus method requires a positive radius and
   uses the MAD fallback below 100 finite pixels.

.. autofunction:: ajisai.core.compute_image_stats

.. autofunction:: ajisai.core.select_refant

.. py:function:: refant_geometry(positions, present=None)

   Return the centroid of the antenna rows with data and each row's
   three-dimensional distance from that centroid in metres.

.. autofunction:: ajisai.core.relabel_J2000_to_ICRS

.. py:function:: mosaic_pointing_groups(directions, tol_arcsec=MOSAIC_POINTING_TOL_ARCSEC)

   Group field directions in radians into pointings using an angular
   tolerance in arcseconds.

See :doc:`ms_utils` for :func:`list_target_fields` and :doc:`plotting` for
the reference figure made during inspection and the summary and gallery
made at the end of the run.

Solve records and gain tables
-----------------------------

.. py:data:: SOLVE_INFO_KEYS

   Common fields of a stage solve. Additional fields depend on the
   solver and application mode. See :doc:`../outputs` for ``solve.tables``.

.. py:function:: build_solve_info(*, table, solint, solint_s, combine, refant, calmode, gaintype, minsnr, minblperant, solnorm, interp, applymode, calwt, spwmap, model_image, model_nterms, model_reffreq_hz, solved_on, stage_ms, n_solutions, flagged_solution_fraction, field="", spwmap_per_observation=None, refant_id=None, antenna_names=())

   Build the common solve record, including the input data, model,
   reference antenna, gain table and application arguments.

.. autofunction:: ajisai.core.solint_seconds

.. autofunction:: ajisai.core.placeholder_rows

.. autofunction:: ajisai.core.flagged_solution_fractions

.. py:function:: expanded_phase_rows(spw_label, obs, cparam, maps, nu_centre, nu_ref)

   Expand a combined table into rows for the mapped data windows. Scale
   each phase by the ratio of window centre to label reference frequency,
   wrap the result and preserve the amplitude.

.. py:function:: expand_combined_phase_table(caltable, out, vis, maps, expanded_rows=None)

   Write expanded rows to ``out`` and return row counts and scale factors.
   Use the identity map and remove ``PD`` from the chosen interpolation
   because the rows already contain the frequency scaling.

.. autofunction:: ajisai.core.strip_pd

.. py:function:: stage1_partial_record(flag, ant, obs, spw, snr=None, cparam=None, names=None)

   Report antennas with only some window and polarisation solutions in
   stage 1. Exclude empty rows. Distinguish missing parts that most other
   antennas pass from weak windows shared across the array.

.. autofunction:: ajisai.core.merge_common_residual

.. py:function:: write_common_first_table(residual, common, vis, common_map)

   Merge common phases into the residual table in place. Match by
   observation, antenna and mapped window. Scale the common phase from
   the table reference frequency to the data window centre.

.. py:function:: write_ml_caltable(table, state, sol, mode, int_time, refant_idx, keep=None, history=None)

   Write and verify ML phases, flags and cross-validated SNR in a CASA
   table. For per-antenna interval tables, ``keep`` restricts the rows
   that may remain unflagged. A failed check makes the table unusable.

.. py:function:: write_amplitude_caltable(table, state, sol, int_time, history=None)

   Populate a CASA table with amplitudes at zero phase and verify the
   written values and flags.

.. py:function:: run_stop_reason(loop, stages, resolve_stages=None)

   Return the reason the phase sequence ended, including the outcome
   of any constants stage and re-solves.

Imaging helpers
---------------

The ``core`` module coordinates :doc:`solint`, :doc:`mlphase`, :doc:`perant`,
:doc:`ampstage` and :doc:`convergence`. These helpers expose individual
calculations and checks.

.. autofunction:: ajisai.core.scale_ladder

.. autofunction:: ajisai.core.multiscale_scales

.. autofunction:: ajisai.core.casa_scale_kernel

.. autofunction:: ajisai.core.scale_psf_response

.. autofunction:: ajisai.core.psf_supported_scales

.. py:function:: leakage_corrected_noise(q, i=None, source_nsigma=LEAKAGE_SOURCE_NSIGMA, min_fit_pix=LEAKAGE_MIN_FIT_PIX)

   Estimate thermal noise from dirty Q or V. Fit the copy of I where
   ``abs(I)`` exceeds ``source_nsigma`` times the MAD-based standard deviation.
   With too few usable pixels, use the raw Q or V MAD estimate.

.. autofunction:: ajisai.core.spectral_cover_increment

.. py:function:: axis_problems(ref_freq_hz, width_hz, data_fmin_hz, data_fmax_hz, tolerance=2e-4, *, reffreq_hz=None, exact=False)

   List frequency-axis discrepancies between an image and the channel edges.

.. py:function:: imaging_consistency_problems(ref_freq_hz, width_hz, sumwt, data_fmin_hz, data_fmax_hz, tolerance=2e-4, *, reffreq_hz=None, exact_axis=False, expected_sumwt=None)

   Return frequency coverage and weight-sum problems for a synthesis image.

.. py:function:: sumwt_problems(sumwt, expected=None, rtol=SUMWT_RTOL)

   Check for a positive weight sum and compare it to the expected sum
   when supplied.

.. autofunction:: ajisai.core.model_zero_channels

.. autofunction:: ajisai.core.empty_model_problem

.. autofunction:: ajisai.core.model_column_problems

.. py:function:: predict_model_column(vis, field_id, model_images, nterms=1, reffreq_hz=None, gridder="standard", cell=None, imsize=None, phasecenter=None, workdir=None)

   Predict Taylor model images into a writable MS copy. Use ``ft`` for
   standard gridding or model-column prediction with ``tclean`` otherwise.

.. autofunction:: ajisai.core.models_covering_data

Final image and noise
---------------------

.. py:function:: psf_volume_within(psf, radius_pix)

   Sum the normalised PSF within the given radius of its peak.

.. py:function:: clipped_std_ratio(nsigma=3.0)

   Return the ratio of the iteratively clipped Gaussian standard deviation
   to the original standard deviation.

.. py:function:: residual_rms(residual, exclude=None, nsigma=3.0, maxiter=10)

   Estimate noise from finite residual pixels outside the exclusion mask
   with iterative clipping about the median.

.. autofunction:: ajisai.core.residual_image_rms

.. py:function:: no_data_to_nan(pixels, good)

   Mark exact zeros outside the pixel mask as missing values.

.. autofunction:: ajisai.core.beam_area_pix

.. py:function:: aperture_sigma_f(sigma, n_pix, beam_pix, omega_r_pix)

   Compute the one-beam fallback uncertainty for an aperture part.

.. py:function:: aperture_noise_sigma(residual, aperture, pixsets, omega_r, beam_pix)

   Estimate residual flux uncertainty from noise autocorrelation outside
   the aperture expanded by three beam FWHMs. Report failure when there
   is insufficient noise area or the variance is nonpositive.

.. py:function:: aperture_flux_terms(model, residual, psf, aperture, cell_arcsec, bmaj_arcsec, bmin_arcsec, sigma_jy=None, centre=None)

   Measure the model and residual contributions in connected aperture
   parts. Prefer the residual autocorrelation estimate of uncertainty.
   Use the one-beam estimate with a warning if necessary.

.. py:function:: final_depth_decision(f_model_jy, f_unc_jy, sigma_f_jy, prev_f_corr_jy=None, f_max_jy=None)

   Stop when the residual correction or change in corrected flux is
   within ``max(3 sigma_F, 0.01 × abs(F_corr))``. Nonfinite fluxes and
   excessive absolute model or corrected flux override convergence.

File handling and constants
---------------------------

.. autofunction:: ajisai.core.is_io_failure

.. autodata:: ajisai.core.IO_FAILURE_ERRNOS

.. autodata:: ajisai.core.IO_FAILURE_MESSAGES

.. autodata:: ajisai.core.SELFCAL_MODES

.. autodata:: ajisai.core.MASK_GROWTH_MODES

.. autodata:: ajisai.core.SFG_MASK_NAME

.. autodata:: ajisai.core.NOISE_LEAKAGE_RULES

.. autodata:: ajisai.core.LEAKAGE_SOURCE_NSIGMA

.. autodata:: ajisai.core.LEAKAGE_MIN_FIT_PIX

.. autodata:: ajisai.core.AMP_FILES

.. autodata:: ajisai.core.AMP_LINE_FILES

.. autodata:: ajisai.core.PHASE_RESOLVE_FILES

.. autodata:: ajisai.core.PHASE_RESOLVE_PAIR_GAP_FRACTION

.. py:data:: AMPLITUDE_SCHEDULES

   Data mode accepts ``"never"`` or ``"conditional"``.

.. py:data:: SUMWT_RTOL

   Relative weight-sum tolerance for untapered natural Stokes I imaging (10⁻⁵).

.. py:data:: PHASE_APPLY_MODES

   Use frequency scaling during application or expand the table first.

.. py:data:: STAGE1_PARTIAL_COMMON_SHARE

   A missing part is common among peers if at least 80% of antennas pass it.

.. py:data:: STAGE1_RULES

   Solve per part or fit a common EB phase first.

.. py:data:: AMP_APPLYCAL_INTERP

   Interpolate amplitudes linearly within each observation.
