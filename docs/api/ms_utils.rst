``ajisai.ms_utils`` — measurement set queries
=============================================

.. py:module:: ajisai.ms_utils

The metadata queries use CASA. The numerical helpers use NumPy.
See :doc:`../installation` for the math-only self-check.


MS metadata
-----------

.. autofunction:: ajisai.ms_utils.get_array_info

.. autofunction:: ajisai.ms_utils.get_on_source_time

.. autofunction:: ajisai.ms_utils.get_median_frequency


Baseline statistics
-------------------

.. autofunction:: ajisai.ms_utils.get_baseline_lengths

.. autofunction:: ajisai.ms_utils.get_baseline_at_percentile


Cell size and image size
------------------------

.. py:function:: pick_cell_imsize(vis, npix_per_beam=10, max_baseline_percentile=90.0, pb_level=0.2, intent="OBSERVE_TARGET#ON_SOURCE", diameter_m=None, obscuration_m=ALMA_DISH_OBSCURATION_M, taper_db=ALMA_DEFAULT_TAPER_DB, uvtaper=(), rule="umax", field=None, samples_per_umax=CELL_SAMPLES_PER_UMAX)

   Return ``cell_arcsec``, ``imsize_xy``, beam estimates and supporting
   measurements. The default cell is ``1/(5 u_max)`` radians. The image
   covers the smallest dish's primary beam to 20% response. Tapering
   changes the predicted beam and affects the derived cell only under
   the percentile rule.

.. py:function:: get_uv_max(vis, field=None)

   Return the maximum usable projected UV distance in wavelengths.
   Within each window, use its longest unflagged projected distance
   and highest usable frequency. Then take the maximum across windows.

.. autofunction:: ajisai.ms_utils.cell_from_umax

.. autofunction:: ajisai.ms_utils.uv_max_from_maxima

.. autofunction:: ajisai.ms_utils.max_uv_of_unflagged_rows

.. autofunction:: ajisai.ms_utils.get_dish_diameter_m

.. autofunction:: ajisai.ms_utils.smallest_dish_diameter

.. py:function:: test_pick_cell_imsize(vis, verbose=True)

   Run the percentile sizing rule on a reference MS and return the
   result. Verbose mode prints comparisons with the reference values.
   These checks are meaningful only for the matching reference data.


Antenna queries
---------------

.. autofunction:: ajisai.ms_utils.get_antenna_positions

.. autofunction:: ajisai.ms_utils.get_antenna_flag_stats


Coordinate utilities
--------------------

.. autofunction:: ajisai.ms_utils.rad_to_radec

.. autofunction:: ajisai.ms_utils.rad_to_radec_from_imfit

.. autofunction:: ajisai.ms_utils.icrs_to_j2000

.. autofunction:: ajisai.ms_utils.parse_ra_dec

.. autofunction:: ajisai.ms_utils.parse_ra

.. autofunction:: ajisai.ms_utils.parse_dec

.. autofunction:: ajisai.ms_utils.format_ra

.. autofunction:: ajisai.ms_utils.format_dec

.. autofunction:: ajisai.ms_utils.casa_direction_string

.. autofunction:: ajisai.ms_utils.convert_direction


Directions in the FIELD and SOURCE tables
-----------------------------------------

.. autofunction:: ajisai.ms_utils.direction_frames

.. autofunction:: ajisai.ms_utils.frame_of_code

.. autofunction:: ajisai.ms_utils.code_of_frame

.. autofunction:: ajisai.ms_utils.field_direction_frame

.. autofunction:: ajisai.ms_utils.field_id_by_name

.. autofunction:: ajisai.ms_utils.write_field_direction

.. autofunction:: ajisai.ms_utils.field_direction_offsets


Module-level helper for users
-----------------------------

.. currentmodule:: ajisai.core

.. py:function:: list_target_fields(vis, intent="OBSERVE_TARGET#ON_SOURCE")

   Return target fields as dictionaries with string ``id`` and ``name``
   entries, for example ``{"id": "0", "name": "target"}``. Names can repeat.
   Include the ID in the project name for independent runs.

   .. code-block:: python

      from ajisai import AJISAI, AJISAIConfig, list_target_fields

      vis = "data.ms"
      for f in list_target_fields(vis):
          cfg = AJISAIConfig(vis=vis, field=f["id"],
                             projname=f"run_{f['id']}_{f['name']}")
          AJISAI(cfg).run()
