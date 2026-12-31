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

   Floor 0.001 of a flux-scale check after the stage,
   ``|Δln A| ≤ max(3σ_D, 0.001)``. AJISAI does not make this comparison: the
   value is only written to the stage rules of the record for a calling
   pipeline that checks its flux network. AJISAI's own stage acceptance has
   no absolute floor.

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

   The nominal thermal false rejection probability for the baseline trend is
   0.001 per EB.

.. py:data:: UV_TREND_TEST

   The baseline trend test is enabled by default.

.. py:data:: COMMON_MODE_REFUSE_NSIGMA

   Reject a scan candidate if common time variation exceeds three times its noise.

.. autofunction:: ajisai.ampstage.rules_record

Solving a candidate
-------------------

.. autodata:: ajisai.ampstage.N_ITER

.. autodata:: ajisai.ampstage.TOL

.. autofunction:: ajisai.ampstage.solve_gains

.. autofunction:: ajisai.ampstage.solve_units_ap

.. autofunction:: ajisai.ampstage.information_weights

.. autofunction:: ajisai.ampstage.normalise

.. autofunction:: ajisai.ampstage.correction_means

.. autofunction:: ajisai.ampstage.gate_solutions

.. autofunction:: ajisai.ampstage.solve_amplitudes

.. autofunction:: ajisai.ampstage.engine_gate_mask

.. autofunction:: ajisai.ampstage.resolve_amplitudes

.. autofunction:: ajisai.ampstage.resolve_summary

Execution block checks
----------------------

.. autofunction:: ajisai.ampstage.amplitude_scatter

.. autofunction:: ajisai.ampstage.eb_candidate

.. autofunction:: ajisai.ampstage.even_odd_scatter

.. autofunction:: ajisai.ampstage.closure_cells

.. autofunction:: ajisai.ampstage.closure_decomposition

.. autofunction:: ajisai.ampstage.uv_trend_test

.. autofunction:: ajisai.ampstage.eb_conditions

Held-out comparison
-------------------

.. autofunction:: ajisai.ampstage.row_amplitudes

.. autofunction:: ajisai.ampstage.heldout_residual

.. autofunction:: ajisai.ampstage.paired_difference

.. autofunction:: ajisai.ampstage.acceptance

.. autofunction:: ajisai.ampstage.amplitude_candidates

.. autofunction:: ajisai.ampstage.select_candidate

.. autofunction:: ajisai.ampstage.solution_summary

.. autofunction:: ajisai.ampstage.common_mode_excess

.. autofunction:: ajisai.ampstage.evaluate_stage

Tables and final checks
-----------------------

.. autodata:: ajisai.ampstage.TABLE_ROUNDTRIP_MAX

.. autofunction:: ajisai.ampstage.table_columns

.. autofunction:: ajisai.ampstage.write_checks

.. autofunction:: ajisai.ampstage.corrected_summary

.. autofunction:: ajisai.ampstage.g3_stage

.. autofunction:: ajisai.ampstage.closure_change

Preconditions and records
-------------------------

.. autofunction:: ajisai.ampstage.dr_limits

.. autofunction:: ajisai.ampstage.combined_dr_limit

.. autofunction:: ajisai.ampstage.eb_weight_fractions

.. autofunction:: ajisai.ampstage.antennas_per_observation

.. autofunction:: ajisai.ampstage.precondition_effect

.. py:data:: RECORD_KEYS

   Fields of the decision record, including preconditions, per-EB results, candidates, table, checks and products.

.. autodata:: ajisai.ampstage.PRECONDITION_KEYS

.. autofunction:: ajisai.ampstage.stage_record

.. autofunction:: ajisai.ampstage.strip_internal
