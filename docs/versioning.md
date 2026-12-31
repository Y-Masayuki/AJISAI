# Versions and compatibility

**AJISAI 0.4.0** is the current release. AJISAI 0.3.2, the first public
release in the 0.3 series, introduced data-driven phase intervals, automatic window grouping,
CLEAN convergence checks and optional conditional amplitude calibration.
To use the older fixed schedule, set `SelfcalSchedule(mode="fixed")`.
See the [configuration guide](configuration.md) for the imaging defaults.

## API compatibility

ASEBI drives AJISAI through its Python API. The interface number
`ajisai.ASEBI_API` is separate from the package version.

| Public AJISAI release | `ASEBI_API` |
| --- | --- |
| 0.3.2 | 17 |
| 0.3.3 | 17 |
| 0.3.4 | 17 |
| 0.4.0 | 17 |

The interface covers entry points, configuration and output records.
See [stage-growth validation](configuration.md#stage-growth-validation)
and the [API reference](api/index.rst).

## Version policy

AJISAI follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Before 1.0, a minor release can change configuration fields, entry points,
the layout of output files or the structure of `justification.json`; the
CHANGELOG says which changes do. Version 1.0.0 will declare the public
interface stable: after it, a change that breaks a script needs version 2.0.
Record the AJISAI and CASA versions with your results. Pin the release
when reproducing a run.
