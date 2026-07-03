"""
Test suite for DistributionRegressor.

Covers the public scikit-learn-style API of the default CDF-based estimator:
fitting, point predictions, quantiles/intervals, and the full predicted
distribution. Assertions focus on properties that must hold for *any* valid
distributional regressor (valid CDF/PMF, monotone quantiles, non-negative
density) rather than on exact numbers, so the tests are robust to small
implementation changes.
"""

import numpy as np
import pytest
from sklearn.base import clone

from distribution_regressor import DistributionRegressor


RNG = np.random.default_rng(0)


@pytest.fixture(scope="module")
def data():
    """A simple heteroscedastic regression problem."""
    n = 400
    X = RNG.uniform(-2.0, 2.0, size=(n, 3))
    # mean depends on X[:, 0]; noise scale depends on X[:, 1]
    noise = (0.3 + 0.4 * np.abs(X[:, 1])) * RNG.standard_normal(n)
    y = 2.0 * X[:, 0] + 0.5 * X[:, 2] ** 2 + noise
    X_train, X_test = X[:300], X[300:]
    y_train, y_test = y[:300], y[300:]
    return X_train, y_train, X_test, y_test


@pytest.fixture(scope="module")
def model(data):
    X_train, y_train, _, _ = data
    m = DistributionRegressor(n_bins=40, n_estimators=50, random_state=0)
    m.fit(X_train, y_train)
    return m


# --------------------------------------------------------------------------- #
# Fitting / basic prediction
# --------------------------------------------------------------------------- #

def test_fit_returns_self(data):
    X_train, y_train, _, _ = data
    m = DistributionRegressor(n_bins=20, n_estimators=20, random_state=0)
    assert m.fit(X_train, y_train) is m


def test_predict_shape_and_finiteness(model, data):
    _, _, X_test, _ = data
    preds = model.predict(X_test)
    assert preds.shape == (len(X_test),)
    assert np.all(np.isfinite(preds))


def test_predict_is_reasonable(model, data):
    """Mean predictions should correlate with the true target."""
    _, _, X_test, y_test = data
    preds = model.predict(X_test)
    corr = np.corrcoef(preds, y_test)[0, 1]
    assert corr > 0.5


# --------------------------------------------------------------------------- #
# Full distribution: valid PMF and CDF
# --------------------------------------------------------------------------- #

def test_predict_distribution_pmf_is_valid(model, data):
    _, _, X_test, _ = data
    grids, pmf, offsets = model.predict_distribution(X_test)
    n, b = len(X_test), model.n_bins
    assert grids.shape == (n, b)
    assert pmf.shape == (n, b)
    assert offsets.shape == (n,)
    # PMF must be non-negative and sum to ~1 per sample
    assert np.all(pmf >= -1e-9)
    np.testing.assert_allclose(pmf.sum(axis=1), 1.0, atol=1e-6)


def test_predict_distribution_cdf_is_monotone(model, data):
    _, _, X_test, _ = data
    grids, cdf, _ = model.predict_distribution(X_test, cumulative=True)
    # CDF within [0, 1] and non-decreasing along the grid
    assert np.all(cdf >= -1e-9) and np.all(cdf <= 1.0 + 1e-9)
    diffs = np.diff(cdf, axis=1)
    assert np.all(diffs >= -1e-9), "CDF must be non-decreasing (monotone constraint)"
    # Grids must be strictly increasing
    assert np.all(np.diff(grids, axis=1) > 0)


# --------------------------------------------------------------------------- #
# Quantiles / intervals
# --------------------------------------------------------------------------- #

def test_quantiles_are_monotone_in_q(model, data):
    _, _, X_test, _ = data
    q10 = model.predict_quantile(X_test, 0.1)
    q50 = model.predict_quantile(X_test, 0.5)
    q90 = model.predict_quantile(X_test, 0.9)
    assert np.all(q10 <= q50 + 1e-9)
    assert np.all(q50 <= q90 + 1e-9)


def test_predict_quantile_vectorized(model, data):
    _, _, X_test, _ = data
    scalar = model.predict_quantile(X_test, 0.5)
    assert scalar.shape == (len(X_test),)
    multi = model.predict_quantile(X_test, [0.25, 0.5, 0.75])
    assert multi.shape == (len(X_test), 3)


def test_predict_interval(model, data):
    _, _, X_test, _ = data
    interval = model.predict_interval(X_test, confidence=0.8)
    assert interval.shape == (len(X_test), 2)
    lower, upper = interval[:, 0], interval[:, 1]
    assert np.all(lower <= upper + 1e-9)


def test_interval_coverage_is_approximately_calibrated(model, data):
    """A nominal 80% interval should cover roughly 80% of held-out points."""
    _, _, X_test, y_test = data
    interval = model.predict_interval(X_test, confidence=0.8)
    covered = (y_test >= interval[:, 0]) & (y_test <= interval[:, 1])
    coverage = covered.mean()
    assert 0.6 <= coverage <= 0.95


# --------------------------------------------------------------------------- #
# Density / std / likelihood helpers
# --------------------------------------------------------------------------- #

def test_predict_std_non_negative(model, data):
    _, _, X_test, _ = data
    std = model.predict_std(X_test)
    assert std.shape == (len(X_test),)
    assert np.all(std >= 0.0)


def test_pdf_non_negative_and_logpdf_consistent(model, data):
    _, _, X_test, y_test = data
    dens = model.pdf(X_test, y_test)
    assert np.all(dens >= 0.0)
    np.testing.assert_allclose(model.logpdf(X_test, y_test), np.log(dens), rtol=1e-6)


def test_cdf_within_unit_interval(model, data):
    _, _, X_test, y_test = data
    c = model.cdf(X_test, y_test)
    assert np.all(c >= 0.0) and np.all(c <= 1.0)


def test_nll_is_finite_scalar(model, data):
    _, _, X_test, y_test = data
    val = model.nll(X_test, y_test)
    assert np.isscalar(val) and np.isfinite(val)


# --------------------------------------------------------------------------- #
# scikit-learn compatibility
# --------------------------------------------------------------------------- #

def test_get_params_and_clone():
    m = DistributionRegressor(n_bins=30, n_estimators=25, random_state=1)
    params = m.get_params()
    assert params["n_bins"] == 30
    cloned = clone(m)  # requires get_params/set_params to round-trip
    assert cloned.n_bins == 30


def test_pandas_input(data):
    pd = pytest.importorskip("pandas")
    X_train, y_train, X_test, _ = data
    df_train = pd.DataFrame(X_train, columns=["a", "b", "c"])
    df_test = pd.DataFrame(X_test, columns=["a", "b", "c"])
    m = DistributionRegressor(n_bins=20, n_estimators=20, random_state=0)
    m.fit(df_train, y_train)
    assert m.predict(df_test).shape == (len(df_test),)
