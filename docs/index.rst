AJISAI
======

**Automated Justification-based Imaging and Self-calibration for ALMA Infrastructure**

AJISAI 0.3.5 automates imaging and self-calibration of ALMA continuum
data with CASA. It measures the solution intervals from your data, tests
every correction on data that the solution has not seen, and stops when a
round no longer helps.

.. figure:: _static/how_loop.png
   :alt: The steps of one self-calibration stage in AJISAI
   :target: how_it_works.html
   :width: 100%

   One stage of AJISAI. :doc:`how_it_works` explains each step with
   figures and equations.

New here? Read :doc:`installation` for setup, :doc:`quickstart` for a
first run and :doc:`how_it_works` for the method.

1. Supply the measurement set path in ``vis``. AJISAI combines fixed
   defaults with settings derived from the data.
2. Review the configuration, measurements and reasons for key decisions
   in ``justification.json``.
3. By default, trial phase gains are tested on the other half of the
   integrations, or of the band when available for short scans. The sky
   model uses both halves. The loss-corrected score must reach −2σ in
   stage 1 and exceed 1σ in later stages, with finite uncertainty.
   From stage 2, a drop in dynamic range vetoes the correction when both
   images have a finite measurement.

For reproducible decisions, keep the data, configuration, software
environment and masks fixed. See :doc:`design` for the selection rules
and the alternative ``SelfcalSchedule(mode="fixed")``.


Minimal example
---------------

.. code-block:: python

   from ajisai import AJISAI, AJISAIConfig

   cfg = AJISAIConfig(vis="/path/to/data.ms")
   aj = AJISAI(cfg).run()

   print(aj.best_image)              # CLEAN image of the last accepted stage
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

**Software**: Yamaguchi, M. 2026, AJISAI 0.3.5, Zenodo,
`doi:10.5281/zenodo.23053992 <https://doi.org/10.5281/zenodo.23053992>`_ (see also ``CITATION.cff``).

This DOI covers all archived releases, and its page lists the DOI of
each one. Cite the version-specific DOI of the release you used (for
example, `v0.2.1 <https://doi.org/10.5281/zenodo.23094438>`_).

License
-------

AJISAI is released under the MIT License. See the ``LICENSE`` file in the
repository for the full text.
