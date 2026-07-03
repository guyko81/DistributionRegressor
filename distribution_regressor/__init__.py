"""
DistributionRegressor: Nonparametric distributional regression using LightGBM.

The package exposes the CDF-based estimator as ``DistributionRegressor``. It
learns the conditional CDF F(tau|x) = P(Y <= tau | X = x) with a single
LightGBM model under logistic loss and recovers the PMF by differencing.

Alternative / experimental approaches (soft-target, random-forest, and the
original boosted implementations) are kept for reference in the top-level
``alternatives/`` directory and are not part of the installed package.
"""

from .distribution_regressor_CDF import DistributionRegressorCDF as DistributionRegressor

__version__ = "2.1.1"
__all__ = ["DistributionRegressor"]
