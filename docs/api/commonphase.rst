``ajisai.commonphase`` — the common phase of the solutions
==========================================================

.. py:module:: ajisai.commonphase

Phases from self-calibration are known up to one phase common to all
antennas of an interval. AJISAI removes the common phase in both the
applied tables and the training solutions of the held-out tests. When
tables differ in times or contributors, it first fits constant antenna
offsets across tables. See :doc:`../design` for the reason and
:func:`ajisai.commonphase.remove_common_phase` in :doc:`ajisai` for the tables.

.. autodata:: ajisai.commonphase.SHARE_MIN

.. autofunction:: ajisai.commonphase.common_phase

.. autofunction:: ajisai.commonphase.centered

.. autofunction:: ajisai.commonphase.stage_antennas

.. autofunction:: ajisai.commonphase.centered_stage

.. autofunction:: ajisai.commonphase.unit_keys

.. autofunction:: ajisai.commonphase.has_cross_hands
