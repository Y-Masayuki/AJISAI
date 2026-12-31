``ajisai.mlphase`` — maximum-likelihood phase tables
=====================================================

.. py:module:: ajisai.mlphase

Eligible short stages use maximum-likelihood phase solutions. Each
solution must be valid, have predicted SNR of at least 5 and reach
``z_cv >= 2`` on the band-half cross-validation test. When antennas
use different intervals, each table serves its assigned antennas.

Rules
-----

.. py:data:: ML_LOSS_SNR

   SNR grid for the maximum-likelihood loss table.

.. autodata:: ajisai.mlphase.ML_LOSS_NEG_LN_C

.. autodata:: ajisai.mlphase.ZCV_MIN

.. py:data:: N_ITER

   The phase solver runs up to 200 iterations. It stops earlier when
   the largest change falls below the convergence tolerance. The value is
   written to the solution record; the solver itself uses the default
   ``n_iter`` of :func:`ajisai.solint.solve_phases`.

.. autodata:: ajisai.mlphase.ROUNDTRIP_MAX_RAD

.. autodata:: ajisai.mlphase.PHASE_SOLVERS

.. autofunction:: ajisai.mlphase.ml_loss
.. autofunction:: ajisai.mlphase.loss_of

Solve and gate
--------------

.. autofunction:: ajisai.mlphase.solve
.. autofunction:: ajisai.mlphase.zcv
.. autofunction:: ajisai.mlphase.den_rows
.. autofunction:: ajisai.mlphase.rescale_train_z
.. autofunction:: ajisai.mlphase.gate
.. autofunction:: ajisai.mlphase.gate_counts
.. autofunction:: ajisai.mlphase.solve_candidate
.. autofunction:: ajisai.mlphase.solution_record
.. autofunction:: ajisai.mlphase.wrap

The table
---------

.. autofunction:: ajisai.mlphase.unit_spws
.. autofunction:: ajisai.mlphase.match_rows
.. autofunction:: ajisai.mlphase.unit_coverage
.. autofunction:: ajisai.mlphase.outside_coverage
.. autofunction:: ajisai.mlphase.units_of_missing_groups
.. autofunction:: ajisai.mlphase.table_columns
.. autofunction:: ajisai.mlphase.keep_antennas
.. autofunction:: ajisai.mlphase.write_checks
.. autofunction:: ajisai.mlphase.casa_snr_summary
