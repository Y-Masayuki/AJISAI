``ajisai.ampstage`` — the amplitude stage
=========================================

.. py:module:: ajisai.ampstage

The amplitude stage uses NumPy to evaluate gains against a final model.
It is disabled by default. With ``SelfcalSchedule(amplitude="conditional")``,
the pipeline calls :func:`ajisai.core.selfcal_amplitude` after final
imaging. See :doc:`../configuration` for eligibility and :doc:`../outputs`
for the retained products.

Rules
-----

.. py:data:: AMP_ACCEPT_SIGMA

   Corrected held-out improvement must exceed two thermal standard errors.

.. py:data:: AMP_SELECT_SIGMA

   An alternative with more parameters needs a paired advantage above 2σ.

.. py:data:: AMP_SIGMA

   Selection and acceptance use the parametric thermal uncertainty.

.. py:data:: AMP_GATE

   The predicted SNR times the EB amplitude scatter must reach 2.

.. py:data:: AMP_OUTLIER

   Exclude provisional amplitudes more than five scatter units from unity.

.. py:data:: AMP_SCALE_FLOOR

   The flux scale comparison uses a floor of 0.001. Acceptance has no absolute floor.

.. py:data:: SCATTER_SIGNIFICANCE

   The product of amplitude scatter and EB SNR must exceed 2.

.. py:data:: SCATTER_OUTLIER_NSIGMA

   Use a five-sigma outlier threshold in the scatter estimate.

.. py:data:: CLOSURE_SNR_MIN

   Closure fitting requires a predicted cell SNR of at least 5.

.. py:data:: CLOSURE_NSIGMA

   Require a gain-like excess above three standard deviations.

.. py:data:: CLOSURE_AFTER_NSIGMA

   A closure excess increase above three paired standard errors rejects the stage.

.. py:data:: UV_TREND_BINS

   Start with eight logarithmic baseline bins per EB.

.. py:data:: UV_TREND_MIN_BASELINES

   Merge bins containing fewer than three baselines.

.. py:data:: UV_TREND_ALPHA

   The thermal false rejection probability for the baseline trend is 0.001 per EB.

.. py:data:: UV_TREND_TEST

   The baseline trend test is enabled by default.

.. py:data:: COMMON_MODE_REFUSE_NSIGMA

   Reject a scan candidate if common time variation exceeds three times its noise.

.. py:function:: rules_record()

   Return the amplitude stage settings for the run record.

Solving a candidate
-------------------

.. py:function:: solve_gains(Y, Q, minblperant=4, n_iter=N_ITER, tol=TOL)

   Fit complex antenna gains per solution unit and return the gains and validity mask.

.. py:function:: solve_units_ap(vs, units, y, P, rows, minblperant=4, batch=256)

   Solve each unit on the selected rows. The subsequent correction uses only the amplitudes.

.. py:function:: information_weights(vs, units, rows=None, P=None)

   Sum weighted model power for each antenna and solution unit.

.. py:function:: normalise(amp, applied, W, units)

   Set the information-weighted mean log amplitude to zero in each EB
   and solved window group. Unapplied solutions contribute unity.

.. py:function:: correction_means(vs, units, values, rows=None, P=None)

   Return model-power-weighted geometric and arithmetic means of the baseline corrections.

.. py:function:: gate_solutions(amp_prov, valid, snr, sigma_a_unit)

   Apply the validity, predicted SNR and amplitude outlier tests.

.. py:function:: solve_amplitudes(vs, geom, cand, mode, sigma_a, s_rows, rows=None, half=None, obs=None, minblperant=4)

   Fit a candidate, normalise provisionally, gate the solutions and repeat normalisation.

.. py:function:: engine_gate_mask(j, ok, ant, flagged, n_units, n_ant)

   Map applied calibration table rows to a mask indexed by solution unit and antenna.

.. py:function:: resolve_amplitudes(vs, geom, cand, mode, good_engine, s_rows=None, minblperant=4, units=None)

   Re-solve on other channels of the same observations using the existing solution gates.

.. autofunction:: ajisai.ampstage.resolve_summary

Execution block checks
----------------------

.. py:function:: amplitude_scatter(g_even, g_odd, snr=None, distance_m=None, antennas=None)

   Estimate antenna amplitude scatter beyond thermal noise from two sets of gains.

.. autofunction:: ajisai.ampstage.eb_candidate

.. py:function:: even_odd_scatter(vs, geom, s_rows=None, minblperant=4, minsnr=3.0, distance_m=None)

   Solve even and odd integrations separately to estimate scatter and SNR in each EB.

.. py:function:: closure_cells(vs, s_rows, obs, rows=None)

   Combine windows and form scan-averaged data/model ratios per baseline.

.. py:function:: closure_decomposition(vs, s_rows=None, geom=None, obs=None)

   Separate the gain-like component of the data/model mismatch from the closure residual.

.. py:function:: uv_trend_test(vs, s_rows=None, geom=None, obs=None, n_bins=UV_TREND_BINS, min_baselines=UV_TREND_MIN_BASELINES, alpha=UV_TREND_ALPHA)

   Test for residual structure with baseline length that antenna gains cannot explain.

.. py:function:: eb_conditions(scatter, closure, excluded=None)

   Return eligibility and reasons for each EB from scatter, closure and exclusions.

Held-out comparison
-------------------

.. py:function:: row_amplitudes(vs, units, values, good, var=None)

   Interpolate antenna amplitudes and return the baseline product and variance for each row.

.. py:function:: heldout_residual(vs, geom, cand, mode, splits, s_rows, sigma_a, obs=None, minblperant=4)

   Measure residual improvement relative to unit amplitudes on held-out data in both split directions.

.. py:function:: paired_difference(a, b)

   Compare two candidates on the same held-out rows and estimate difference uncertainty.

.. py:function:: acceptance(dE_corr, sigma)

   Accept a corrected improvement strictly above two thermal standard errors.

.. py:function:: amplitude_candidates(vs, geom, obs=None)

   Build available EB, scan and per-window EB candidates.

.. py:function:: select_candidate(results, base="EB")

   Prefer the simpler solution unless a more complex one passes the paired comparison.

.. py:function:: solution_summary(sol, obs, antenna_names)

   Summarise solutions, gates, normalisation and applied corrections by EB.

.. py:function:: common_mode_excess(sol, obs)

   Check whether scan solutions share excessive time variation.

.. py:function:: evaluate_stage(vs, geom, *, excluded=None, eb_names=None, split=None, minblperant=4, distance_m=None, scatter=None, s_rows=None, uv_trend=None)

   Check EB eligibility and baseline trends, score the candidates on
   held-out data and return the selection and decision. The caller handles
   the CASA table and post-calibration checks.

Tables and final checks
-----------------------

.. autodata:: ajisai.ampstage.TABLE_ROUNDTRIP_MAX

.. py:function:: table_columns(j, ok, ant, amplitude, good, valid, snr, shape)

   Construct amplitude-only CASA gain, flag, SNR and error columns at zero phase.

.. py:function:: write_checks(j, ok, ant, cparam, flag, amplitude, good, valid, expected_flag)

   Verify row matches, amplitudes, phases and flags after writing the table.

.. autofunction:: ajisai.ampstage.corrected_summary

.. py:function:: g3_stage(vs, sol, s_rows=None, eb_names=None)

   Compare the data/model flux ratio on the shortest 20% of baselines
   before and after correction. With the model fixed, a relative change
   above ``max(3 × relative σ, 1%)`` in magnitude fails G3.

.. py:function:: closure_change(before, after, s_map=None, geom=None, obs=None)

   Compare closure excess before and after re-imaging using a paired antenna jackknife.

Preconditions and records
-------------------------

.. py:function:: dr_limits(n_ant, sigma_a)

   Return the coherent and incoherent limits for one EB, ``sqrt(N)/sigma_a`` and ``N/sigma_a``.

.. py:function:: combined_dr_limit(per_eb, weights)

   Combine EB limits as ``1/DR² = sum_k (w_k / DR_k)²``. Normalise
   weights over EBs with measured scatter. Zero scatter contributes
   weight but no inverse variance.

.. py:function:: eb_weight_fractions(vs)

   Return the fractional data weight of each EB, falling back to model power if needed.

.. autofunction:: ajisai.ampstage.antennas_per_observation

.. py:function:: precondition_effect(scatter, n_ant, weights, peak_snr)

   Require significant scatter in at least one EB and a combined coherent limit. Compare peak SNR with the limit when available.

.. py:data:: RECORD_KEYS

   Fields of the decision record, including preconditions, per-EB results, candidates, table, checks and products.

.. autodata:: ajisai.ampstage.PRECONDITION_KEYS

.. py:function:: stage_record(decision, reason, preconditions, rec=None, table=None, checks=None, products=None)

   Build the stage record for ``apply``, ``reject`` or ``not_attempted`` with the reason and available evidence.

.. autofunction:: ajisai.ampstage.strip_internal
