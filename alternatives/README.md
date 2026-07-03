# Alternative / experimental estimators

This directory preserves earlier and experimental approaches to distributional
regression that are **not** part of the installed `distribution_regressor`
package. They are kept for research and reference; the package ships only the
CDF-based `DistributionRegressor` (see [`../distribution_regressor/regressor.py`](../distribution_regressor/regressor.py)).

Each file is self-contained (it only depends on numpy/pandas/scikit-learn/
LightGBM, not on the package or on the other files here). To try one, run it
from this directory or add it to your `PYTHONPATH` and import the class
directly.

| File | Class | Idea |
|------|-------|------|
| `distribution_regressor_soft_target.py` | `DistributionRegressorSoftTarget` | Kernel "soft" targets on a grid, learned with cross-entropy. |
| `distribution_regressor_soft_target_v2.py` | `DistributionRegressorSoftTargetV2` | Soft-target variant (experimental). |
| `distribution_regressor_soft_target_v3.py` | `DistributionRegressorSoftTargetV3` | Soft-target variant (experimental). |
| `distribution_regressor_soft_target_normalized.py` | `DistributionRegressorSoftTargetNormalized` | Per-observation normalized soft targets. |
| `distribution_regressor_soft_target_lgbm_baseline.py` | `DistributionRegressorSoftTargetLGBMBaseline` | Soft targets around a base LGBM prediction. |
| `distribution_regressor_boosted.py` | `DistributionRegressor` (boosted) | Original boosted implementation. |
| `distribution_regressor_rf.py` | random-forest based | Random-forest distributional estimator. |
| `distribution_regressor_rf_single.py` | random-forest based | Single-tree/forest variant. |
| `legacy_regressor.py` | `DistributionRegressor` (legacy) | The original v1 estimator, kept for reference. |

> Note: the experimental soft-target `*_v2`, `*_v3`, `*_normalized`, and
> `*_lgbm_baseline` files are kept locally but excluded from version control via
> `.git/info/exclude`. Remove those lines if you want to commit them.
