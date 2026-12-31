AJISAI
======

**Automated Justification-based Imaging and Self-calibration for ALMA Infrastructure**

AJISAI 0.4.0 automates imaging and self-calibration of ALMA continuum
data with CASA. By default it chooses the solution intervals from your
data and tests every phase correction on data that the trial solution has not
seen. After a pass it solves again on all the data. It stops when a later
round no longer helps.

.. figure:: _static/how_loop.svg
   :alt: Interval choice and image checks in phase stages 2 and 3
   :target: how_it_works.html
   :width: 100%

   Main phase stages 2 and 3. :doc:`how_it_works` explains each step with
   figures and equations.

New here? Read :doc:`installation` for setup, :doc:`quickstart` for a
first run and :doc:`how_it_works` for the method.
:doc:`tutorials/index` has a complete reduction of public data.

Before the first run, check that ``DATA`` contains calibrated
visibilities, flag bad data and exclude unwanted line channels. Check the
field ID as well. By default AJISAI uses the lowest populated ID.

How AJISAI tests a phase correction
-----------------------------------

1. AJISAI makes an initial CLEAN model. It uses the model and the
   visibility weights to predict which solution intervals have enough
   signal.
2. It solves on one half of the integrations and measures how well the
   gains align the other half with the model. Then it swaps the halves.
   Short scans can use frequency halves. The model uses both halves.
3. The loss-corrected score estimates the gain in coherent signal. It
   allows for the extra noise of solving on half the data.
   Stage 1 allows a small loss. Later phase stages require an improvement
   exceeding its uncertainty. From stage 2 a fall in peak/RMS vetoes
   the correction when both measurements are finite.

See :doc:`design` for the decision rules. Use :doc:`outputs` to match a
stage in ``selfcal_summary.png`` to its reason in ``justification.json``.
Keep the data, configuration, software environment and masks together
to repeat a reduction.


Minimal example
---------------

.. code-block:: python

   from ajisai import AJISAI, AJISAIConfig

   cfg = AJISAIConfig(vis="/path/to/data.ms")
   aj = AJISAI(cfg).run()

   print(aj.best_image)              # selected stage, including stage 0
   print(aj.best_metric_value)       # dynamic range with the default settings
   print(aj.justification)           # run record


.. toctree::
   :maxdepth: 2
   :caption: Getting started

   installation
   quickstart
   how_it_works

.. toctree::
   :maxdepth: 2
   :caption: User guide

   tutorials/index
   configuration
   outputs

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api/index
   implementation_notes
   versioning

.. toctree::
   :maxdepth: 1
   :caption: Background

   design


Indices and tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`


Citation
--------

If AJISAI helps your work, please cite both the paper describing the method
and the specific version of the software you used.

**Paper** (the self-calibration procedure is described in Appendix B):
Yamaguchi, M., Machida, M. N., Tominaga, R. T., et al. 2026, ApJ, 1006, 232,
`doi:10.3847/1538-4357/ae819b <https://doi.org/10.3847/1538-4357/ae819b>`_

**Software**: Yamaguchi, M. 2026, AJISAI 0.4.0, Zenodo,
`doi:10.5281/zenodo.25829692 <https://doi.org/10.5281/zenodo.25829692>`_ (see also ``CITATION.cff``).

The `concept DOI <https://doi.org/10.5281/zenodo.23053992>`_ covers all archived
releases, and its page lists the DOI of each one. Cite the version-specific DOI of the release you used (for
example, `v0.2.1 <https://doi.org/10.5281/zenodo.23094438>`_).

License
-------

AJISAI is released under the MIT License. See the ``LICENSE`` file in the
repository for the full text.
