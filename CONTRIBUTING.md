# Contributing

Bug reports and pull requests are welcome through the GitHub issue tracker.

- Install in editable mode with `pip install -e ".[test]"` and run `python -m pytest -q`.
- Do not edit `src/uavwindsim/_vendor/wind_mtsos.py` or `bernstein_bounds.py`: they are
  vendored solver files checked by SHA-256. Adapt behaviour in
  `uavwindsim/mtsos.py` or `uavwindsim/reference.py` instead.
- New features need a test and a line in `CHANGELOG.md`.
