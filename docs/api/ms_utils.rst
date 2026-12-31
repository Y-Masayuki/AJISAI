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

.. autofunction:: ajisai.ms_utils.pick_cell_imsize

.. autofunction:: ajisai.ms_utils.get_uv_max

.. autofunction:: ajisai.ms_utils.cell_from_umax

.. autofunction:: ajisai.ms_utils.uv_max_from_maxima

.. autofunction:: ajisai.ms_utils.max_uv_of_unflagged_rows

.. autofunction:: ajisai.ms_utils.get_dish_diameter_m

.. autofunction:: ajisai.ms_utils.smallest_dish_diameter

.. autofunction:: ajisai.ms_utils.test_pick_cell_imsize


Antenna queries
---------------

.. autofunction:: ajisai.ms_utils.get_antenna_positions

.. autofunction:: ajisai.ms_utils.get_antenna_flag_stats

.. autofunction:: ajisai.ms_utils.get_antenna_rows

.. autofunction:: ajisai.ms_utils.get_antenna_ids_with_rows

.. autofunction:: ajisai.ms_utils.get_antennas_with_rows

.. autofunction:: ajisai.ms_utils.get_antenna_flag_counts

.. autofunction:: ajisai.ms_utils.flag_counts_by_id

.. autofunction:: ajisai.ms_utils.flag_fractions_by_id

.. autofunction:: ajisai.ms_utils.flag_fractions_by_name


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

.. autofunction:: ajisai.ms_utils.angular_offset_mas


Directions in the FIELD and SOURCE tables
-----------------------------------------

.. autofunction:: ajisai.ms_utils.direction_frames

.. autofunction:: ajisai.ms_utils.frame_of_code

.. autofunction:: ajisai.ms_utils.code_of_frame

.. autofunction:: ajisai.ms_utils.field_direction_frame

.. autofunction:: ajisai.ms_utils.field_id_by_name

.. autofunction:: ajisai.ms_utils.write_field_direction

.. autofunction:: ajisai.ms_utils.field_direction_offsets


Visibility summaries and weights
--------------------------------

These readers serve the held-out evaluation and the imaging checks of the
pipeline.

.. autofunction:: ajisai.ms_utils.read_vis_summary

.. autofunction:: ajisai.ms_utils.spectral_window_info

.. autofunction:: ajisai.ms_utils.spectral_window_bandwidths

.. autofunction:: ajisai.ms_utils.spws_with_data

.. autofunction:: ajisai.ms_utils.stokes_i_weight_sum

.. autofunction:: ajisai.ms_utils.weight_column_queries

.. autofunction:: ajisai.ms_utils.visibility_weight_blocks

.. autofunction:: ajisai.ms_utils.uv_klambda


Module-level helper for users
-----------------------------

.. currentmodule:: ajisai.core

.. py:function:: list_target_fields(vis, intent="OBSERVE_TARGET#ON_SOURCE")

   Return target fields as dictionaries with string ``id`` and ``name``
   entries, for example ``{"id": "0", "name": "target"}``. The list is empty
   when no field has the intent. If the intents cannot be read it holds every
   field with scans, calibrators included, so check it first. Names can repeat.
   Include the ID in the project name for independent runs.

   .. code-block:: python

      from ajisai import AJISAI, AJISAIConfig, list_target_fields

      vis = "data.ms"
      for f in list_target_fields(vis):
          cfg = AJISAIConfig(vis=vis, field=f["id"],
                             projname=f"run_{f['id']}_{f['name']}")
          AJISAI(cfg).run()
