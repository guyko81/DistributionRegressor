# Contributing to DistributionRegressor

Thanks for your interest in improving DistributionRegressor! Contributions of
all kinds are welcome: bug reports, feature requests, documentation, and code.

## Reporting bugs and requesting features

Please use the [GitHub issue tracker](https://github.com/guyko81/DistributionRegressor/issues).

When reporting a bug, include:

- what you expected to happen and what actually happened,
- a minimal code snippet that reproduces the problem,
- your operating system and the versions of Python, `distribution-regressor`,
  `lightgbm`, `numpy`, and `scikit-learn` (e.g. `pip freeze`).

## Getting help / support

For usage questions that are not bugs, please open a
[GitHub Discussion](https://github.com/guyko81/DistributionRegressor/discussions)
or an issue with the `question` label. See the
[documentation](https://guyko81.github.io/DistributionRegressor/) and the
[`examples/`](examples/) directory for worked usage.

## Development setup

```bash
git clone https://github.com/guyko81/DistributionRegressor.git
cd DistributionRegressor
pip install -e ".[dev]"
```

## Running the tests

```bash
pytest                 # run the full suite
pytest --cov=distribution_regressor   # with coverage
```

Please make sure the test suite passes before opening a pull request, and add
tests for any new behaviour.

## Code style

- Format code with `black` and lint with `flake8` (both included in the `dev`
  extras).
- Follow the existing scikit-learn-style estimator conventions: parameters are
  stored unmodified in `__init__`, fitted attributes end with a trailing
  underscore (e.g. `model_`), and `fit` returns `self`.

## Pull request process

1. Fork the repository and create a feature branch.
2. Make your change, add or update tests, and update the documentation.
3. Ensure `pytest`, `black`, and `flake8` all pass.
4. Open a pull request describing the change and linking any related issue.

By contributing, you agree that your contributions will be licensed under the
project's [MIT License](LICENSE).
