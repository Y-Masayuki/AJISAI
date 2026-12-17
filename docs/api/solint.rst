``ajisai.solint`` — data-driven solution intervals
==================================================

.. py:module:: ajisai.solint

This NumPy module measures solution quality and chooses phase intervals.
The pipeline tests promising intervals on held-out rows. It uses even
and odd integrations unless the median scan has fewer than four
integrations and frequency halves are available. See :doc:`../design`
for the phase schedule and :doc:`../outputs` for the selection records.

Selection rules
---------------

.. py:data:: G1_SNR_MIN

   The median predicted solution SNR must reach 5. In a mosaic each
   field must also pass. Individual solutions below 5 are flagged.

.. py:data:: STAGE1_SKIP_SIGMA

   Stage 1 requires a corrected change of at least −2σ and finite σ.
   A failed held-out test skips the stage. Failure to find any G1
   candidate stops the main loop.

.. py:data:: ACCEPT_SIGMA

   Later stages require a corrected improvement strictly greater than 1σ.

.. py:data:: ACCEPT_FLOOR

   Zero for phase acceptance. The separate window grouping comparison
   requires an advantage greater than ``max(2σ, 0.001)``.

.. py:data:: NOOP_SIGMA

   Later stages stop if σ is nonfinite or below 10⁻¹⁰.

.. py:data:: DR_VETO_FROM_STAGE

   From stage 2 the pipeline rejects a strict decrease in image dynamic
   range on the solve data when both values are finite.

.. py:data:: MAX_PHASE_STAGES

   The main loop allows three attempts, including stage 1.

.. py:data:: RESOLVE_MAX

   Automatic grouping with several windows and an accepted short stage
   adds a constants attempt. If accepted, up to five re-solves follow
   against updated models. These attempts fall outside the main loop.

Solver loss and analytic estimates
----------------------------------

.. py:data:: LOSS_TABLE_SNR

   True SNR grid for the CASA phase loss measurements.

.. autodata:: ajisai.solint.LOSS_TABLE_NEG_LN_C

.. py:function:: casa_loss(snr)

   Return the CASA phase loss ``-ln C`` at the given SNR.

.. py:function:: phase_loss(snr)

   Return the active solver loss. The default is :func:`casa_loss`.

.. py:class:: loss_table(fn)

   Temporarily select a loss function in a context manager. Pass
   ``None`` for CASA or :func:`ajisai.mlphase.ml_loss` for ML. Exiting
   restores the previous function.

.. py:function:: box_coefficient(beta)

   Compute the atmospheric coefficient for nearest interpolation.

.. py:function:: atmospheric_coefficient(beta, interp="linear", n_sub=400, n_eval=201)

   Compute the atmospheric variance coefficient for the chosen interpolation.

.. py:function:: residual_variance_closed(T, tau0, beta, r, a, kappa=2/3)

   Estimate residual variance per antenna as ``a (T/tau0)^beta + kappa/(r² T)``.

.. py:function:: optimal_solint(tau0, beta, r, a=None, kappa=2/3, interp="linear")

   Minimise the analytic variance estimate. This gives a diagnostic duration.

.. py:function:: variance_ratio(x, beta)

   Return the analytic variance at ``x`` times the optimum divided by the minimum.

Visibility and time summaries
-----------------------------

.. py:class:: VisSummary(time, obs, scan, spw, a1, a2, y, P, antenna_names, S=None, uvdist_m=None, y_half=None, P_half=None, phi0=None, source="", interval=None, w=None, scan_bounds=None, spw_freq_hz=None, spw_baseband=None, spw_bandwidth_hz=None, field=None)

   One row per baseline, time and window. Store the weighted cross sum
   ``y`` and model power ``P`` with row identifiers. Optional arrays
   describe band halves, timing, window metadata and mosaic fields.

   .. py:method:: y0(half=None)

      Return cross sums of the original data against the current model.

   .. py:method:: track_phase(state0)

      Set the tracked phase relative to the initial visibility summary.

.. py:function:: reduce_visibilities(data, model, flag, weight, flag_row=None, corr_types=None, halves=False)

   Reduce a visibility chunk to weighted data–model cross sums, model
   powers and data sums on usable channels and parallel hands.

.. py:class:: Geometry(int_time, it_ref, k_in_scan, scan_nint, scan_nint_median, n_scans, max_scans_per_obs, obs_span, utimes, tgrid, cache=..., it_step=0.0, it_step_record=..., scan_nstep=None, scan_nstep_median=0.0, scan_nstep_max=0, slot_time=None, scan_origin=..., time_record=..., slots_from_interval=...)

   Integration times, scan lengths, time slots and candidate spacing for
   a run. Use :func:`geometry` to construct the record.

.. py:function:: geometry(vs)

   Find the timing of each observation and the even and odd slots within scans.

.. py:function:: noise_scale(vs, geom)

   Estimate the noise scale of each window from adjacent integrations.

.. py:function:: snr_rates(vs, s_map, geom, combine_spw=False)

   Predict SNR as ``r_i sqrt(T)`` from model power and weights per antenna.

.. py:function:: lag_structure_function(vs, s_map, geom, batch=256)

   Measure phase variation from model-weighted lag correlation. The numerator avoids additive thermal noise bias.

.. autofunction:: ajisai.solint.fit_structure_function

.. py:function:: kappa_geometry(eval_times, sol_times, interp="linear")

   Average the sum of squared interpolation weights over evaluation times.

Candidates and predicted variance
---------------------------------

.. py:function:: candidate_solints(scan_nint_median, it_ref, scans_per_obs=2, eb_span_s=None, scan_nint_max=None, int_times=None)

   Start with divisors of the median scan length in integration steps.
   Insert intermediate intervals wherever adjacent durations differ by
   more than a factor of two. Include the scan and EB when distinct.
   Return candidates ordered from shortest to longest.

.. autoclass:: ajisai.solint.Units
   :no-members:

.. py:function:: solution_units(vs, geom, cand, combine_spw, rows=None)

   Map selected rows to the solution units for a candidate interval and window grouping.

.. py:function:: g1_gate(snr, threshold=G1_SNR_MIN)

   Return the median predicted SNR test and individual solution eligibility.

.. autoclass:: ajisai.solint.GateTable
   :no-members:

.. py:function:: caltable_gate(gt, cal_time, cal_obs, cal_spw, cal_ant, threshold=G1_SNR_MIN, spw_baseband=None)

   Identify calibration table rows to flag using the predicted solution SNR.

.. py:function:: predict_residual_variance(vs, geom, cand, dfun, r_unit, combine_spw)

   Compute atmospheric and thermal variance using the measured time geometry, interpolation weights and active loss table.

Held-out evaluation
-------------------

.. py:function:: solve_phases(Y, Q, refant=None, minblperant=4, n_iter=200, tol=1e-10, reference_ids=None)

   Solve antenna phases for the solution units. The default limit is 200
   iterations. Stop earlier when the maximum change drops below ``tol``.

.. autoclass:: ajisai.solint.Split
   :no-members:

.. py:function:: make_splits(vs, geom, mode)

   Construct both training and validation directions for ``time`` or
   ``band``. Band splitting requires both half-band summaries.

.. py:class:: StageSolve(stage, cand, state, s_rows, corr, combine_spw=None, per_antenna=None)

   An accepted stage and its model for rebuilding the held-out reference.

.. py:function:: holdout_coherence(vs, geom, cand, bases, splits, s_rows, combine_spw, refant=None, minblperant=4, gate=True, keep_sums=False)

   Compare a candidate against the reference re-solved on training rows.
   Sum the magnitudes of the held-out cross sums across both directions
   and divide by the sum of model powers.

.. py:function:: loss_correction(vs, geom, cand, splits, s_rows, combine_spw, gate_from=None)

   Estimate the thermal loss difference between half-data and full-data solves.

.. py:function:: corrected_improvement(dV_raw, corr_cand, T_cand, T_prev, corr_prev=0.0)

   Correct the raw change for solution loss. Include the previous correction when the candidate interval is no longer than the previous one.

.. py:function:: rule_a(evaluated)

   Choose the candidate with the largest corrected improvement.

.. py:function:: rule_b(evaluated, passing)

   Choose one passing interval shorter than the raw optimum, or the shortest if already there.

.. py:function:: choose_solint(a, b, T_of)

   Return the longer available answer from rules A and B.

.. py:function:: window_walk(entry, W0, ladder, T_of, kind_of)

   Expand the evaluated interval window when the corrected optimum lies at its edge.

.. py:function:: walk_ab(entry, W0, ladder, passing, T_of, kind_of)

   Apply rules A and B to the expanded window and return the choice and the search record.

.. py:function:: acceptance(stage, improvement_corr, sigma)

   Return the held-out decision and threshold using the stage-specific uncertainty rules above.

.. py:function:: evaluate_stage(stage, state, chain, geom, *, combine_spw=False, refant=None, minblperant=4, split=None, spw_modes=None, only_eb=False, h3="ajisai", spw_fallback=True)

   Measure the current state, screen candidates and return the held-out
   choice with its evidence. Automatic grouping can retry stage 1 with
   combined windows if separate windows fail G1. The pipeline applies
   the image dynamic-range veto after imaging.

.. py:function:: combine_spw_decision(snr_per_spw, snr_combined, threshold=G1_SNR_MIN)

   Compare predicted SNRs for separate and combined windows. The current pipeline uses the grouping tests in :func:`evaluate_stage`.

.. py:function:: g3_short_baseline_ratio(vs, fraction=0.2)

   Measure the data/model flux ratio per EB on the shortest baseline fraction (20% by default).
