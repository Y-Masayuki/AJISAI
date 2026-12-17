``ajisai.convergence`` — CLEAN convergence watch
================================================

.. py:module:: ajisai.convergence

With the convergence watch enabled, AJISAI checks the CASA log between
CLEAN chunks. The default oscillation test uses six alternating increments
from seven qualifying flux samples. The divergence check uses the lowest
starting peak. The runaway test is independent of the noise floor.
See :doc:`../configuration` for the settings and :doc:`../outputs` for
the records.

.. autofunction:: ajisai.convergence.noise_floor
.. autofunction:: ajisai.convergence.minor_cycles
.. autofunction:: ajisai.convergence.final_peak
.. autofunction:: ajisai.convergence.limit_cycle
.. autodata:: ajisai.convergence.CASA_DIVERGENCE_STOPCODES
.. autofunction:: ajisai.convergence.casa_stop_pathology
.. autodata:: ajisai.convergence.RUNAWAY_PEAK_FACTOR
.. autodata:: ajisai.convergence.IMAGE_RUNAWAY_FACTOR
.. autodata:: ajisai.convergence.IMAGE_RUNAWAY_RMS_FACTOR
.. autofunction:: ajisai.convergence.runaway_reference
.. autofunction:: ajisai.convergence.residual_runaway
