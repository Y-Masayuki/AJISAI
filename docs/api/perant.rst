``ajisai.perant`` — per-antenna solution intervals
====================================================

.. py:module:: ajisai.perant

For eligible ML stages with combined windows, compare a per-antenna
interval assignment with the uniform one on held-out data. Each antenna
takes the shortest qualifying interval at least as long as the stage
interval. An antenna without a qualifying interval keeps its previous
correction. The reference antenna stays at the stage interval.

.. py:data:: FISHER_W_MIN

   The network Fisher SNR must reach 5 for assignment. Individual
   solutions still need to pass the ML gates in :doc:`mlphase`.

.. autofunction:: ajisai.perant.fisher_snr

.. autofunction:: ajisai.perant.antenna_fisher_w

.. autofunction:: ajisai.perant.assign_first_pass

.. py:class:: G2Pair(vs, geom, splits, bases, s_rows, cands, refant, minblperant, loss=ml_loss, zstar=2.0, full_gate="g1")

   Cache solutions for each candidate and time split. Each end of a
   baseline uses the training solution for its assigned interval.

   .. py:method:: pair(assign_pa, assign_u, rule="antenna", variant="Bt")

      Compare assignments using corrected held-out coherence. Return
      the difference, paired jackknife uncertainty and component scores.

.. autofunction:: ajisai.perant.spw_heldout

.. py:function:: global_delta(banks, corr, s_new, s_base, nant, use_corr=True, correction="one_sided")

   Calculate the array-wide change in held-out coherence. The band correction can include only moved antennas or both assignments.

.. py:function:: accept(delta, sigma)

   Accept a finite corrected difference strictly above 1σ with finite positive σ. Otherwise keep the uniform table.

.. py:function:: evaluate(vs, geom, chain, cands_all, base, s_rows, refant, minblperant, g2_split, band_correction="one_sided")

   Check eligibility, assign intervals and return the paired decision and its supporting measurements.
