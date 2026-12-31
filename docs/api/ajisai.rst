``ajisai`` — main package
=========================

.. py:module:: ajisai

AJISAI records the run configuration, measurements and reasons
for principal decisions. Reproducing automated decisions requires the
same data, configuration, software and masks. The input measurement
set (MS) stays unchanged. Accepted stages keep their MSs. Rejected
attempts keep the diagnostics available at rejection.

Import the main classes from ``ajisai``. For independent fields include
the ID in each project name because names can repeat. Check the returned
fields before the loop (see :func:`~ajisai.core.list_target_fields`).

.. code-block:: python

   from ajisai import AJISAI, AJISAIConfig, list_target_fields

   vis = "data.ms"
   for f in list_target_fields(vis):
       cfg = AJISAIConfig(vis=vis, field=f["id"],
                          projname=f"run_{f['id']}_{f['name']}")
       AJISAI(cfg).run()

The names listed in ``ajisai.__all__`` are the usual entry points. Selected
helper functions of :mod:`ajisai.core` (documented below as
``ajisai.core.<name>``) expose individual calculations and checks of a run
for advanced use; names that start with an underscore are internal.
Until version 1.0 the interface may change between minor versions (see
:doc:`../versioning`).

.. py:data:: __version__
   :type: str

   The AJISAI version string (e.g. ``"0.4.0"``).

.. py:data:: ASEBI_API
   :type: int

   Compatibility number of the interface used by an external calling
   pipeline (ASEBI): its entry points (:func:`~ajisai.core.selfcal_measurement`,
   :func:`~ajisai.core.selfcal_amplitude`,
   :func:`~ajisai.core.amplitude_closure_after` and
   ``AJISAI(cfg).run()`` with ``SelfcalSchedule(mode="data")``), the
   configuration fields it sets and the records it reads. A pipeline built
   against this interface requires this exact number and a minimum
   :data:`__version__`; the number is raised whenever the interface changes
   incompatibly. Standalone use does not need it. See :doc:`../versioning`.

.. py:module:: ajisai.core

Main class and configuration
----------------------------

.. py:class:: AJISAI(config, progress=None, halves=None)

   Prepare a run with an :class:`AJISAIConfig`; no data are read or files
   written until :meth:`run`. An optional ``progress`` callback receives a
   dictionary for each event (``start``, ``noise``, ``stage``, ``best``,
   ``final_image``, ``amplitude_stage``, ``end``). Once the work directory
   exists, the events are also appended to ``progress.jsonl`` when it can be
   written. ``final_image`` comes before an optional amplitude stage, which
   can still replace the image. The ``halves`` callback (a
   :data:`StageHalfReader`) supplies split residuals and PSFs for candidate
   validation.

   .. py:method:: run()

      Run the pipeline and return this instance. Derive default scales
      from the measured beam and check them against the PSF. Make the
      initial CLEAN, follow the schedule and write the :doc:`../outputs`.
      Data mode allows three main attempts, one eligible constants stage
      and up to five re-solves. Conditional amplitude calibration can
      replace the delivered image and add a separate final MS.

      Raises ``FileNotFoundError`` when ``vis`` does not exist,
      ``ValueError`` for an invalid configuration and ``RuntimeError`` when
      a step fails, e.g. a self-calibration CLEAN stopped by the convergence
      watch. The input and the configuration are checked first: a run
      refused there writes and removes nothing, so there is no
      ``justification.json``. After a later failure ``justification.json``
      holds what was measured and decided until then, with the type and the
      message of the exception under ``error``, and the exception
      propagates.

   .. py:method:: select_refant()

      Return the reference antenna record using the configured strategy.

   .. py:method:: compute_image_stats(fitsfile, rms_method=None)

      Measure peak, RMS, signal-to-noise ratio and dynamic range.
      The optional RMS method overrides the configured estimator.

   .. py:method:: select_best_iteration()

      Return the index (into :attr:`metrics`) with the largest finite
      configured metric, or -1 when no iteration has a finite value.
      Fixed mode uses this method; -1 leaves the run without final products,
      unless the schedule has no step, in which case stage 0 is selected.
      Data mode selects the last accepted
      stage or the initial CLEAN.

   .. py:method:: selfcal_summary()

      Return a dictionary with ``mode``, ``best_stage``, ``best_image``,
      ``best_model``, ``final_ms``, ``final_image``, ``selfcal`` (the data
      mode summary) and ``stages`` (per stage: ``stage``, ``label``,
      ``status``, ``stage_ms``, ``image``, ``model_image``, ``solve``,
      ``selection``, ``reason`` and, when present, ``peak_tracking``).

   The results of a run are available as attributes once :meth:`run` has
   returned:

   .. py:attribute:: cfg

      The :class:`AJISAIConfig` of the run.

   .. py:attribute:: workdir

      Output directory (``pathlib.Path``), set by :meth:`run`.

   .. py:attribute:: best_image

      CLEAN image of the selected stage (``.image.tt0`` for several Taylor
      terms).

   .. py:attribute:: best_fits

      FITS export of :attr:`best_image`.

   .. py:attribute:: best_metric_value

      Value of the configured metric of that image (dynamic range by
      default).

   .. py:attribute:: metrics

      One dictionary for the initial CLEAN and each stage attempt,
      including attempts without an image (the rows of ``metrics.csv``).

   .. py:attribute:: stages

      Per-stage records (stage 0 = no self-calibration), each with the
      stage MS, image and model and, from stage 1, the solve record
      (:data:`SOLVE_INFO_KEYS`). See :doc:`../outputs`.

   .. py:attribute:: final_ms

      The delivered DATA-only measurement set (``final_selfcal.ms``, or
      ``final_selfcal_amplitude.ms`` after an applied amplitude stage).

   .. py:attribute:: final_image

      The delivered image, or None.

   .. py:attribute:: final_fits

      FITS export of :attr:`final_image`.

   .. py:attribute:: justification

      The record written to ``justification.json``.

.. py:data:: StageHalfReader

   Type of the ``halves`` argument of :class:`AJISAI` and
   :func:`selfcal_measurement`: a callable
   ``halves(image_path, tmpdir) -> (residual_a, residual_b, psf_paths)``.
   It takes the path of a stage image and a temporary directory and returns
   the two D−M residual planes of the split data (``numpy`` arrays on the
   stage image's grid and beam area) and the three PSF paths in full-data,
   half A, half B order. AJISAI calls it for the split-data test of
   mask-growth candidates; a failure is recorded in the candidate's growth
   decision. Standalone runs leave it None and split the data themselves.

.. autoclass:: ajisai.core.AJISAIConfig
   :members:
   :exclude-members: __init__

.. autoclass:: ajisai.core.ImagingConfig
   :members:
   :exclude-members: __init__

.. autoclass:: ajisai.core.GainCalConfig
   :members:
   :exclude-members: __init__

.. autoclass:: ajisai.core.SelfcalStep
   :members:
   :exclude-members: __init__

.. autoclass:: ajisai.core.SelfcalSchedule
   :members:
   :exclude-members: __init__

   See :doc:`../design` for acceptance and :doc:`ampstage` for the optional
   amplitude stage.

.. autoclass:: ajisai.core.PlotConfig
   :members:
   :exclude-members: __init__

   Missing images have status panels in the gallery.

.. autodata:: ajisai.core.FIXED_SCHEDULE_STEPS

Calling the pipeline
--------------------

.. autofunction:: ajisai.core.selfcal_measurement

.. autofunction:: ajisai.core.selfcal_amplitude

.. autofunction:: ajisai.core.amplitude_closure_after

.. autofunction:: ajisai.core.gaincal_every_observation

.. autofunction:: ajisai.commonphase.remove_common_phase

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

.. autofunction:: ajisai.core.compute_rms

.. autofunction:: ajisai.core.compute_image_stats(fitsfile, rms_method="sigma_clip_excl", **rms_kwargs)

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

   Common fields of a stage solve (``AJISAI.stages[i]["solve"]``), a stable
   interface for callers that re-use the solutions. Additional fields depend
   on the solver and application mode. See :doc:`../outputs` for
   ``solve.tables``.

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

.. py:function:: write_ml_caltable(table, state, sol, mode, int_time, refant_idx, keep=None, history=None, gaps=False)

   Write ML phases, flags and cross-validated SNR to a CASA table, then
   read the phases and flags back. For per-antenna interval tables, ``keep``
   restricts the rows that may remain unflagged. A failed check makes the
   table unusable. With ``gaps=True`` the table may lack the rows of an
   observation or window group. Do not apply it to those data.

.. py:function:: write_amplitude_caltable(table, state, sol, int_time, history=None, gaps=False)

   Populate a CASA table with amplitudes at zero phase and verify the
   written values and flags. ``gaps`` is that of
   :func:`~ajisai.core.write_ml_caltable`.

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
   With too few usable pixels, or without a usable corrected value, use the
   raw Q or V MAD-based estimate.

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

.. autofunction:: ajisai.core.aperture_flux_terms

.. autofunction:: ajisai.core.final_depth_decision

File handling and constants
---------------------------

.. autofunction:: ajisai.core.is_io_failure

.. autoexception:: ajisai.core.StorageError

.. autoexception:: ajisai.core.MSCopyError

.. autoexception:: ajisai.core.TableReplaceError

.. autofunction:: ajisai.core.compare_ms_copy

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
