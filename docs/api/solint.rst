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
   field must also pass. Individual solutions below 5 are flagged in the
   calibration table; with applymode ``'calonly'`` they contribute no
   correction. A valid solution at the other end of a baseline still applies.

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

.. autofunction:: ajisai.solint.casa_loss

.. autofunction:: ajisai.solint.phase_loss

.. autoclass:: ajisai.solint.loss_table
   :no-members:

.. autofunction:: ajisai.solint.box_coefficient

.. autofunction:: ajisai.solint.atmospheric_coefficient

.. autofunction:: ajisai.solint.residual_variance_closed

.. autofunction:: ajisai.solint.optimal_solint

.. autofunction:: ajisai.solint.variance_ratio

Visibility and time summaries
-----------------------------

.. autoclass:: ajisai.solint.VisSummary

.. autofunction:: ajisai.solint.reduce_visibilities

.. autoclass:: ajisai.solint.Geometry
   :no-members:

.. autofunction:: ajisai.solint.geometry

.. autofunction:: ajisai.solint.noise_scale

.. autofunction:: ajisai.solint.snr_rates

.. autofunction:: ajisai.solint.lag_structure_function

.. autofunction:: ajisai.solint.fit_structure_function

.. autofunction:: ajisai.solint.kappa_geometry

Candidates and predicted variance
---------------------------------

.. autofunction:: ajisai.solint.candidate_solints

.. autoclass:: ajisai.solint.Units
   :no-members:

.. autofunction:: ajisai.solint.solution_units

.. autofunction:: ajisai.solint.g1_gate

.. autoclass:: ajisai.solint.GateTable
   :no-members:

.. autofunction:: ajisai.solint.match_solution_units
.. autofunction:: ajisai.solint.unit_spws
.. autofunction:: ajisai.solint.unit_coverage
.. autofunction:: ajisai.solint.caltable_gate

.. autofunction:: ajisai.solint.predict_residual_variance

Held-out evaluation
-------------------

.. autofunction:: ajisai.solint.solve_phases

.. autoclass:: ajisai.solint.Split
   :no-members:

.. autofunction:: ajisai.solint.make_splits

.. autoclass:: ajisai.solint.StageSolve
   :no-members:

.. autofunction:: ajisai.solint.holdout_coherence

.. autofunction:: ajisai.solint.loss_correction

.. autofunction:: ajisai.solint.corrected_improvement

.. autofunction:: ajisai.solint.rule_a

.. autofunction:: ajisai.solint.rule_b

.. autofunction:: ajisai.solint.choose_solint

.. autofunction:: ajisai.solint.window_walk

.. autofunction:: ajisai.solint.walk_ab

.. autofunction:: ajisai.solint.acceptance

.. autodata:: ajisai.solint.H3_RULES

.. autofunction:: ajisai.solint.spw_mode

.. autofunction:: ajisai.solint.evaluate_stage

.. autofunction:: ajisai.solint.combine_spw_decision

.. autofunction:: ajisai.solint.g3_short_baseline_ratio

.. autofunction:: ajisai.solint.g3_compare
