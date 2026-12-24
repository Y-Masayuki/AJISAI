``ajisai.perant`` — per-antenna solution intervals
====================================================

.. py:module:: ajisai.perant

For eligible ML stages with combined windows, compare a per-antenna
interval assignment with the uniform one on held-out data. Each antenna
takes the shortest qualifying interval at least as long as the stage
interval. An antenna without a qualifying interval keeps its previous
correction. The reference antenna stays at the stage interval.

Rules
-----

.. py:data:: FISHER_W_MIN

   The network Fisher SNR must reach 5 for assignment. Individual
   solutions still need to pass the ML gates in :doc:`mlphase`.

.. autodata:: ajisai.perant.RULE

.. autodata:: ajisai.perant.PER_ANTENNA_SWITCH

.. autodata:: ajisai.perant.BAND_CORRECTIONS

.. autodata:: ajisai.perant.LOSS_MASKS

Assignment
----------

.. autofunction:: ajisai.perant.information_matrices

.. autofunction:: ajisai.perant.fisher_snr

.. autofunction:: ajisai.perant.antenna_fisher_w

.. autofunction:: ajisai.perant.antenna_median_snr

.. autofunction:: ajisai.perant.assign_first_pass

Held-out test
-------------

.. autoclass:: ajisai.perant.G2Pair
   :members: pair, loss, row_phase, train_z, sums

.. autofunction:: ajisai.perant.spw_halves

.. autofunction:: ajisai.perant.spw_heldout

.. autofunction:: ajisai.perant.global_delta

.. autofunction:: ajisai.perant.accept

.. autofunction:: ajisai.perant.evaluate
