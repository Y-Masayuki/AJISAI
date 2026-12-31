# Contributing to AJISAI

Thank you for your interest in AJISAI. This document explains how to set up a
development environment, run the checks, and submit changes. Please also read
the [design policy](#design-policy) below before proposing new features.

## Reporting bugs and asking questions

Please use [GitHub Issues](https://github.com/Y-Masayuki/AJISAI/issues). For
bug reports, use the issue template and attach `justification.json` from
the affected run. Before posting, check
that it is the record of that run, and remove paths, target names and
coordinates that you do not want to publish. The record helps trace decisions.
Recomputing them may require the original visibilities and models.

## Development setup

```bash
git clone --branch v0.4.0 https://github.com/Y-Masayuki/AJISAI
cd AJISAI
python -m pip install -e ".[dev]"
```

The base installation includes SciPy. The `dev` extra adds `pytest`,
`pytest-cov` and `ruff`. AJISAI requires Python 3.8 or newer. CI tests
Python 3.10, 3.11 and 3.12.

### Is CASA required?

- **Unit tests** run without CASA in CI. Pytest skips tests marked
  `@pytest.mark.casa` when `casatools` or `casatasks` cannot
  be imported.
- **For running the pipeline on real data: yes.** AJISAI needs CASA at
  runtime, either a monolithic CASA distribution or modular CASA
  (`pip install -e ".[casa]"`, which installs `casatools` and `casatasks`).
  If your change touches code that calls CASA tasks, please run the relevant
  part of the pipeline in a CASA environment (for example the TW Hya demo in
  `examples/run_twhya_demo.py`) and mention the CASA version in your pull
  request.

## Running the tests

```bash
pytest
```

Useful variations:

```bash
pytest tests/test_config.py       # a single file
pytest -m "not slow"              # skip slow tests
pytest --cov=ajisai               # with coverage
```

Available markers are `casa`, `slow`, and `integration` (see `pyproject.toml`).
New behavior should come with tests, and bug fixes should come with a
regression test where practical.

## Linting

We use [ruff](https://docs.astral.sh/ruff/); the configuration lives in
`pyproject.toml` (line length 100, pyflakes rules, target Python 3.8).

```bash
ruff check .
```

Please make sure this passes before opening a pull request.

## Branches and pull requests

1. Fork the repository and create a topic branch from `main`
   (for example `fix/phaseshift-dec-parsing` or `feat/short-description`).
2. Make focused changes; keep unrelated refactoring out of the same PR.
3. Run `pytest` and `ruff check .` locally.
4. Update `CHANGELOG.md` for any user-visible change,
   and update the documentation in `docs/` if behavior or options change.
5. Open a pull request against `main` and fill in the PR template.
   CI runs pytest and builds the documentation. The Ruff check is advisory.

## Commit messages

Follow the style of the existing history (`git log --oneline`): a short,
imperative summary line, optionally prefixed with a
[Conventional Commits](https://www.conventionalcommits.org/)-style type and
scope. Examples from the log:

```
feat(selfcal): also emit channel-averaged selfcal_<idx>_avg.ms (1 ch/spw)
fix(phaseshift): parse CASA dec format in icrs_to_j2000
docs: incorporate TW Hya demo results into README, tutorial, CHANGELOG
fix(lint): clean up ruff F401/F541/F841 issues
```

Common types are `feat`, `fix`, `docs`, `test`, and `chore`. Put the detail
and rationale in the commit body when the summary is not enough.

## Design policy

Keep automated decisions reproducible for fixed data, configuration,
masks and software. Record the inputs and the evidence for principal
decisions in `justification.json`.

The default schedule selects solution intervals using held-out data.
From stage 2, a decrease in dynamic range on the solve data can veto
a phase stage. Fixed mode selects the best configured image metric.
The `same_data_snr` acceptance option is for benchmark comparisons only.

For changes to these rules, explain the measurement or precision limit
behind each threshold. Include tests that demonstrate the effect on
acceptance and update the [design guide](docs/design.md) and run records.

Contributions that fit the design are welcome, for example:

- Bug fixes and robustness improvements.
- Better data-derived defaults, provided the derivation is deterministic and
  recorded in `justification.json`.
- Additional diagnostics, documentation, tests, and tutorials.
- Support for additional data layouts that the rules can handle.

Review and test every change. Disclose any assistance in the pull request
description and check that the contribution fits the design.

If you are unsure whether an idea fits, please open an issue to discuss it
before investing time in an implementation.

## Support, maintenance and governance

- **Questions and support.** Ask on
  [GitHub Issues](https://github.com/Y-Masayuki/AJISAI/issues) with the
  question template. Support is best effort; the maintainer usually replies
  within one to two weeks.
- **Maintenance.** AJISAI is maintained by Masayuki Yamaguchi. Releases follow
  the [versioning policy](docs/versioning.md); each release has a
  `CHANGELOG.md` entry and a Zenodo archive. Publishing a GitHub release
  builds the package and uploads it to PyPI
  (`.github/workflows/release.yml`); the tag must be `v` followed by the
  version in `pyproject.toml`.
- **Decisions.** Changes are proposed in issues and made through pull requests
  that pass CI. A change to a decision rule or a threshold needs the measurement
  or precision limit behind it, tests and an updated design guide (see the
  design policy above). The maintainer decides on merges and releases and
  explains a refusal in the issue or pull request.
- **Code of conduct.** Everyone taking part in the project follows the
  [code of conduct](CODE_OF_CONDUCT.md).

## License

By contributing, you agree that your contributions will be licensed under the
MIT License that covers this project (see [LICENSE](LICENSE)).
