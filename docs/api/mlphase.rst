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
   the largest change falls below the convergence tolerance.

.. autofunction:: ajisai.mlphase.ml_loss

Solve and gate
--------------

.. autofunction:: ajisai.mlphase.solve
.. autofunction:: ajisai.mlphase.zcv
.. autofunction:: ajisai.mlphase.rescale_train_z
.. autofunction:: ajisai.mlphase.gate
.. autofunction:: ajisai.mlphase.solve_candidate

The table
---------

.. autofunction:: ajisai.mlphase.match_rows
.. autofunction:: ajisai.mlphase.table_columns
.. py:function:: keep_antennas(flag, ant, keep)

   Copy the flags and flag rows outside ``keep``. The per-antenna
   solution tables use this to restrict each interval to the assigned
   antennas.

.. autofunction:: ajisai.mlphase.write_checks
