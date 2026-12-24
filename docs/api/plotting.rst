``ajisai.plotting`` — diagnostic figures
========================================

.. py:module:: ajisai.plotting

``run()`` draws the reference-antenna figure during MS inspection.
It creates the summary and image gallery when writing the final outputs.
Missing images have status panels. The top-level ``ajisai`` package
also exports :func:`plot_selfcal_summary`, :func:`plot_refant_selection`,
:func:`plot_selfcal_images` and :func:`plot_from_workdir`.
See :doc:`../outputs` for what each figure shows and
:class:`~ajisai.core.PlotConfig` for the options that ``run()`` passes through.


Figures written by ``run()``
----------------------------

.. autofunction:: ajisai.plotting.plot_selfcal_summary

.. autofunction:: ajisai.plotting.plot_refant_selection

.. autofunction:: ajisai.plotting.plot_selfcal_images


Gallery panels
--------------

.. autofunction:: ajisai.plotting.panels_from_metrics

.. autofunction:: ajisai.plotting.panels_from_fits_dir


Re-plotting an existing run
---------------------------

.. autofunction:: ajisai.plotting.plot_from_workdir


Lower-level pieces
------------------

.. autofunction:: ajisai.plotting.draw_refant_selection

.. autofunction:: ajisai.plotting.round_labels

.. autofunction:: ajisai.plotting.format_solint

.. autodata:: ajisai.plotting.PLOT_RC
   :no-value:

.. autodata:: ajisai.plotting.STATUS_COLORS
