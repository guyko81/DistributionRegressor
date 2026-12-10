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


# =========================================================================== #
# Statistical / mathematical correctness
#
# These go beyond structural validity: they check that the estimated
# distribution recovers known quantities of the data-generating process
# (moments, calibration, multimodality) on well-specified problems.
# =========================================================================== #

@pytest.fixture(scope="module")
def gaussian():
    """Well-specified homoscedastic Gaussian: y = f(x) + N(0, sigma)."""
    rng = np.random.default_rng(1)
    sigma = 1.0
    n = 2500
    X = rng.uniform(-2.0, 2.0, size=(n, 2))
    mean_fn = 1.5 * X[:, 0] - 1.0 * X[:, 1]
    y = mean_fn + sigma * rng.standard_normal(n)
    ntr = 1700
    m = DistributionRegressor(n_bins=50, n_estimators=150,
                              learning_rate=0.1, random_state=0)
    m.fit(X[:ntr], y[:ntr])
    return {
        "model": m, "sigma": sigma,
        "X_test": X[ntr:], "y_test": y[ntr:], "mean_test": mean_fn[ntr:],
    }


def test_recovers_conditional_mean(gaussian):
    """E[Y|X] should track the true mean function f(x)."""
    g = gaussian
    pred_mean = g["model"].predict_mean(g["X_test"])
    corr = np.corrcoef(pred_mean, g["mean_test"])[0, 1]
    rmse = np.sqrt(np.mean((pred_mean - g["mean_test"]) ** 2))
    assert corr > 0.9
    assert rmse < 0.5 * g["sigma"]  # well below the irreducible noise level


def test_recovers_noise_scale(gaussian):
    """Predicted std should recover the true (constant) noise sigma."""
    g = gaussian
    std = g["model"].predict_std(g["X_test"])
    median_std = np.median(std)
    assert 0.65 * g["sigma"] <= median_std <= 1.5 * g["sigma"]


def test_mean_equals_median_for_symmetric_noise(gaussian):
    """Gaussian noise is symmetric, so mean ~= median per sample."""
    g = gaussian
    mean = g["model"].predict_mean(g["X_test"])
    median = g["model"].predict_quantile(g["X_test"], 0.5)
    assert np.median(np.abs(mean - median)) < 0.35 * g["sigma"]


def test_probability_integral_transform_is_uniform(gaussian):
    """
    PIT: for a well-specified model, U = F(Y|X) ~ Uniform(0, 1).
    Check both the mean (~0.5) and level-wise coverage P(U <= q) ~ q.
    """
    g = gaussian
    u = g["model"].cdf(g["X_test"], g["y_test"])
    assert 0.42 <= u.mean() <= 0.58
    for q in (0.25, 0.5, 0.75):
        empirical = np.mean(u <= q)
        assert abs(empirical - q) < 0.1


def test_interval_coverage_across_levels(gaussian):
    """Nominal central intervals should be approximately calibrated."""
    g = gaussian
    for confidence in (0.5, 0.8, 0.95):
        lo, hi = g["model"].predict_interval(g["X_test"], confidence=confidence).T
        coverage = np.mean((g["y_test"] >= lo) & (g["y_test"] <= hi))
        assert abs(coverage - confidence) < 0.12


@pytest.fixture(scope="module")
def heteroscedastic():
    """Zero-mean target whose noise scale depends strongly on |x0|."""
    rng = np.random.default_rng(3)
    n = 2500
    X = rng.uniform(-2.0, 2.0, size=(n, 2))  # x1 is an irrelevant feature
    scale = 0.4 + 1.8 * np.abs(X[:, 0])
    y = scale * rng.standard_normal(n)
    ntr = 1800
    m = DistributionRegressor(n_bins=50, n_estimators=150,
                              learning_rate=0.1, random_state=0)
    m.fit(X[:ntr], y[:ntr])
    return {"model": m, "X_test": X[ntr:], "scale_test": scale[ntr:]}


def test_input_dependent_uncertainty(heteroscedastic):
    """
    Predicted std should track the true input-dependent noise scale sigma(x),
    i.e. the model captures heteroscedasticity rather than a global variance.
    """
    h = heteroscedastic
    std = h["model"].predict_std(h["X_test"])
    corr = np.corrcoef(std, h["scale_test"])[0, 1]
    assert corr > 0.4


def test_pmf_is_normalized_derivative_of_cdf(model, data):
    """
    The PMF must be the (clamped, normalized) difference of the CDF, so its
    cumulative sum equals the CDF rescaled to end at 1. This is an exact
    internal-consistency identity, not a statistical estimate.
    """
    _, _, X_test, _ = data
    _, pmf, _ = model.predict_distribution(X_test, cumulative=False)
    _, cdf, _ = model.predict_distribution(X_test, cumulative=True)
    cdf_normalized = cdf / cdf[:, [-1]]
    np.testing.assert_allclose(np.cumsum(pmf, axis=1), cdf_normalized, atol=1e-6)


def test_quantile_cdf_roundtrip(gaussian):
    """cdf(quantile(q)) ~= q (inverse-function consistency, up to grid mass)."""
    g = gaussian
    for q in (0.2, 0.5, 0.8):
        yq = g["model"].predict_quantile(g["X_test"], q)
        u = g["model"].cdf(g["X_test"], yq)
        # quantile snaps to a grid point and cdf() interpolates, so per-point
        # values wobble by a bin's mass; the average round-trip must recover q.
        assert abs(u.mean() - q) < 0.1


@pytest.fixture(scope="module")
def bimodal():
    """Two well-separated modes at -3 and +3, independent of X."""
    rng = np.random.default_rng(2)
    n = 3000
    X = rng.uniform(-1.0, 1.0, size=(n, 2))
    component = rng.integers(0, 2, size=n)  # 0 -> -3, 1 -> +3
    centers = np.where(component == 1, 3.0, -3.0)
    y = centers + 0.6 * rng.standard_normal(n)
    ntr = 2200
    m = DistributionRegressor(n_bins=60, n_estimators=120,
                              learning_rate=0.1, random_state=0)
    m.fit(X[:ntr], y[:ntr])
    return {"model": m, "X_test": X[ntr:]}


def _avg_density_at(model, X, value):
    """Average predicted density evaluated at a fixed target value."""
    return np.mean(model.pdf(X, np.full(len(X), value)))


def test_recovers_bimodal_shape(bimodal):
    """Density at the two modes should clearly exceed the density at the trough."""
    m, X = bimodal["model"], bimodal["X_test"]
    d_left = _avg_density_at(m, X, -3.0)
    d_mid = _avg_density_at(m, X, 0.0)
    d_right = _avg_density_at(m, X, 3.0)
    assert d_left > 1.2 * d_mid
    assert d_right > 1.2 * d_mid


def test_mode_lands_on_a_peak_not_the_mean(bimodal):
    """
    predict_mode should sit on one of the peaks (|mode| ~ 3), while the mean
    collapses toward the (empty) center ~0 -- illustrating why a point
    estimate is inadequate for multimodal targets.
    """
    m, X = bimodal["model"], bimodal["X_test"]
    modes = m.predict_mode(X)
    means = m.predict_mean(X)
    assert np.mean(np.abs(modes) > 1.5) > 0.8      # most modes out on the peaks
    assert abs(np.mean(means)) < 0.6               # mean pulled to the center


# --------------------------------------------------------------------------- #
# Production modes: OOF residual base model, Monte Carlo resampling,
# atom-preserving CDF smoothing, sample weights, and parameter validation
# --------------------------------------------------------------------------- #

def test_use_base_model_residual_mode(data):
    """Residual mode (use_base_model=True) must produce valid PMFs and accurate means."""
    X_train, y_train, X_test, y_test = data
    m = DistributionRegressor(
        n_bins=30, n_estimators=40, use_base_model=True, random_state=0
    )
    m.fit(X_train, y_train)
    grids, pmf, offsets = m.predict_distribution(X_test)
    assert grids.shape == (len(X_test), 30)
    assert np.all(pmf >= -1e-9)
    np.testing.assert_allclose(pmf.sum(axis=1), 1.0, atol=1e-6)
    assert np.any(offsets != 0.0)
    corr = np.corrcoef(m.predict_mean(X_test), y_test)[0, 1]
    assert corr > 0.6


def test_monte_carlo_training_and_resampling(data):
    """Monte Carlo threshold sampling with periodic resampling yields valid distributions."""
    X_train, y_train, X_test, y_test = data
    m = DistributionRegressor(
        n_bins=30,
        n_estimators=50,
        monte_carlo_training=True,
        mc_samples=5,
        mc_resample_freq=25,
        random_state=0,
    )
    m.fit(X_train, y_train)
    _, pmf, _ = m.predict_distribution(X_test)
    assert np.all(pmf >= -1e-9)
    np.testing.assert_allclose(pmf.sum(axis=1), 1.0, atol=1e-6)
    corr = np.corrcoef(m.predict_mean(X_test), y_test)[0, 1]
    assert corr > 0.5


def test_output_smoothing_preserves_discrete_atom():
    """Atom-preserving Gaussian CDF smoothing retains an interior discrete point mass at y=0."""
    rng = np.random.default_rng(7)
    n = 1200
    X = rng.uniform(-1.0, 1.0, size=(n, 2))
    is_zero = rng.random(n) < 0.45
    y = np.where(is_zero, 0.0, np.clip(0.5 * X[:, 0] + rng.normal(0.0, 1.5, size=n), -4.0, 4.0))
    # Anchor endpoints to [-4.0, 4.0] so y=0.0 lands exactly on grid index 20 (with n_bins=41)
    y[0], y[1] = -4.0, 4.0
    X_tr, y_tr, X_te = X[:900], y[:900], X[900:]

    m = DistributionRegressor(n_bins=41, n_estimators=60, random_state=0)
    m.fit(X_tr, y_tr)

    grids, pmf_raw, _ = m.predict_distribution(X_te)
    atom_col = int(np.argmin(np.abs(grids[0] - 0.0)))
    assert abs(grids[0, atom_col] - 0.0) < 1e-12

    m.set_output_smoothing(output_smoothing=2.5, atom_values=0.0)
    _, pmf_atom, _ = m.predict_distribution(X_te)
    m.set_output_smoothing(output_smoothing=2.5, atom_values=None)
    _, pmf_no_atom, _ = m.predict_distribution(X_te)

    assert np.all(pmf_atom >= -1e-9)
    np.testing.assert_allclose(pmf_atom.sum(axis=1), 1.0, atol=1e-6)
    # Preserving the atom at 0.0 keeps substantially more mass at the atom bin than blind smoothing
    assert pmf_atom[:, atom_col].mean() > 1.5 * pmf_no_atom[:, atom_col].mean()
    assert abs(pmf_atom[:, atom_col].mean() - pmf_raw[:, atom_col].mean()) < abs(
        pmf_no_atom[:, atom_col].mean() - pmf_raw[:, atom_col].mean()
    )


def test_sample_weight_support(data):
    """Passing sample_weight should succeed and return valid distributions."""
    X_train, y_train, X_test, _ = data
    weights = np.linspace(0.5, 2.0, len(y_train))
    m = DistributionRegressor(n_bins=20, n_estimators=25, random_state=0)
    m.fit(X_train, y_train, sample_weight=weights)
    _, pmf, _ = m.predict_distribution(X_test)
    assert np.all(pmf >= -1e-9)
    np.testing.assert_allclose(pmf.sum(axis=1), 1.0, atol=1e-6)


def test_ppf_matches_predict_quantile(model, data):
    _, _, X_test, _ = data
    np.testing.assert_allclose(
        model.ppf(X_test, [0.1, 0.5, 0.9]),
        model.predict_quantile(X_test, [0.1, 0.5, 0.9]),
    )


def test_invalid_n_bins_raises(data):
    X_train, y_train, _, _ = data
    with pytest.raises(ValueError, match="n_bins"):
        DistributionRegressor(n_bins=1).fit(X_train, y_train)



