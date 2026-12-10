---
title: 'DistributionRegressor: Nonparametric distributional regression with gradient-boosted trees'
tags:
  - Python
  - machine learning
  - distributional regression
  - conditional density estimation
  - uncertainty quantification
  - gradient boosting
authors:
  - name: Gabor Gulyas
    orcid: 0009-0004-8100-6857
    affiliation: 1
affiliations:
  - name: G-Square AI (Independent Research), Edinburgh, United Kingdom
    index: 1
date: 10 December 2026
bibliography: paper.bib
---

# Summary

Most supervised regression models output a single point summary - typically the
conditional mean $\mathbb{E}[Y \mid X = x]$ or a fixed quantile - discarding the
remainder of the conditional distribution $p(y \mid x)$. Yet high-stakes
quantitative decisions in credit-loss modelling, insurance pricing, retail
demand forecasting, and scientific uncertainty quantification routinely depend
on skewness, heavy tails, multimodality, discrete point masses (such as zero
inflation), and input-dependent heteroscedasticity.

`DistributionRegressor` is an MIT-licensed Python package for nonparametric
distributional regression on tabular data using gradient-boosted decision
trees. Built on LightGBM [@ke2017lightgbm] and exposing a familiar
scikit-learn-compatible estimator interface [@pedregosa2011scikit], it predicts
complete, coherent conditional probability distributions over continuous or
mixed discrete–continuous targets while providing point summaries (mean, mode,
arbitrary quantiles, prediction intervals, standard deviation) and
`scipy.stats`-style distribution queries (`pdf`, `logpdf`, `cdf`, `ppf`, and
negative log-likelihood `nll`).

# Statement of need

Tabular problems with mixed numerical and categorical features remain the
domain where gradient-boosted decision trees excel, yet practitioners needing
full predictive distributions face a recurring gap. Point estimators obscure
tail risk and collapse multimodal outcomes toward low-density regions between
modes; independently fitted quantile models can cross and do not directly yield
a normalized probability density; and parametric probabilistic boosters require
specifying a distributional family in advance, which can fail on bounded,
bimodal, or zero-inflated targets.

`DistributionRegressor` addresses this need by recasting nonparametric
conditional distribution estimation as a single binary-classification problem
over target thresholds $\tau_1, \dots, \tau_B$. For each observation
$(x_i, y_i)$ and threshold $\tau_j$, the model learns the conditional
cumulative distribution function (CDF)
$F(\tau \mid x) = P(Y \le \tau \mid X = x)$ from binary indicators
$z_{ij} = \mathbf{1}\{y_i \le \tau_j\}$ under logistic (cross-entropy) loss - a
strictly proper scoring rule [@gneiting2007strictly] whose population minimizer
is the exact conditional CDF $F^\star(\tau \mid x)$ at every threshold without
requiring a density-bandwidth parameter. Enforcing LightGBM's native
monotonicity constraint on the threshold feature guarantees a valid,
non-crossing CDF by construction, from which the conditional probability mass
function (PMF) is recovered by finite differencing.

# State of the field

Several mature open-source packages provide probabilistic predictions with tree
ensembles, each with distinct trade-offs:

- **Parametric distributional boosting:** NGBoost [@duan2020ngboost] and
  XGBoostLSS [@marz2019xgboostlss] fit gradient-boosted trees to the parameters
  of a user-chosen parametric distribution (e.g., Normal, LogNormal, Gamma, or
  Student-$t$). While highly effective when the parametric family is well
  specified, they constrain predicted shapes to that family and require manual
  family selection or custom score derivations for complex multimodal or
  bounded targets.
- **Quantile tree methods:** Quantile Regression Forests
  [@meinshausen2006quantile] and LightGBM's built-in quantile objective estimate
  individual conditional quantiles rather than a coherent joint CDF/PMF; fitting
  separate models per quantile increases training overhead and can produce
  quantile crossing.
- **Modular probabilistic interfaces:** Frameworks such as `skpro` provide
  unified tabular probabilistic interfaces and wrappers around base learners,
  whereas `DistributionRegressor` implements a dedicated, self-contained
  single-model nonparametric CDF estimator.

Rather than extending a parametric boosting library whose architecture assumes
fixed parameter vectors, building a standalone estimator allows
`DistributionRegressor` to maintain a minimal dependency footprint (`numpy`,
`pandas`, `scipy`, `scikit-learn`, `lightgbm`) and provide CDF-native
guarantees (monotonicity, atom preservation, residual grids) out of the box.

# Software design

`DistributionRegressor` is structured around a single, auditable estimator
class (`distribution_regressor.DistributionRegressor`) inheriting from
`sklearn.base.BaseEstimator` and `RegressorMixin`, ensuring seamless
interoperability with `clone`, `get_params`/`set_params`, pipelines, and
cross-validation utilities. Four architectural choices define the library:

1. **Single-model monotone CDF learning:** Expanding $(x_i, \tau_j)$ with
   LightGBM's native `monotone_constraints` set to `+1` on the threshold column
   trains one boosted tree ensemble with logistic loss. Because the logistic
   Hessian $F(1-F)$ concentrates split gain in the active transition region of
   the CDF rather than flat $0$/$1$ tails, tree capacity is allocated where
   conditional density mass actually lives. Because logistic outputs lie
   strictly in $(0, 1)$ and tree splits are monotone along $\tau$, predicted
   CDFs are valid by construction; a lightweight cumulative-maximum guard
   removes any floating-point rounding jitter before differencing into a
   normalized PMF.
2. **Optional out-of-fold residual mode (`use_base_model=True`):** When targets
   span a wide dynamic range driven by strong mean structure, a base
   `LGBMRegressor` predicts the conditional trend and 5-fold out-of-fold
   residuals define per-sample bounded residual grids clamped to the empirical
   support $[y_{\min}, y_{\max}]$. This concentrates grid resolution around
   each sample's local uncertainty rather than spreading bins thinly across the
   global target range.
3. **Scalable Monte Carlo threshold resampling (`monte_carlo_training=True`):**
   For large tabular datasets where full $n \times B$ grid expansion would
   exceed memory budgets, the estimator subsamples $K \ll B$ random thresholds
   per observation and periodically resamples fresh thresholds every
   `mc_resample_freq` trees via LightGBM's `init_model` continuation, trading
   memory linearly while preserving full-domain coverage.
4. **Atom-preserving Gaussian CDF smoothing (`output_smoothing`, `atom_values`):**
   Optional post-training Gaussian smoothing reduces discrete-grid staircase
   artifacts without retraining (`set_output_smoothing`). For mixed
   discrete–continuous targets - such as zero-inflated insurance claims or
   loss-given-default distributions with point masses at $0$ and $1$ - users can
   specify `atom_values`. The smoother temporarily subtracts the CDF step jump
   at each atom, smooths only the continuous component, and restores the exact
   discrete jump afterward.

Automated tests in `tests/test_distribution_regressor.py` verify both software
contracts (API compatibility, pandas/NumPy support, cloning, sample weights,
parameter validation) and statistical correctness (mean and noise-scale
recovery, Probability Integral Transform uniformity, heteroscedastic scale
tracking, bimodal density and mode recovery, residual and Monte Carlo modes,
and discrete atom preservation).

# Research impact statement

`DistributionRegressor` is distributed on the Python Package Index (PyPI) as
`distribution-regressor` (currently `v2.2.0`), with over 11,800 cumulative
downloads and public online documentation
(`https://guyko81.github.io/DistributionRegressor/`) featuring worked notebooks
and examples across public benchmarks (California Housing, Rossmann store
sales, income modelling, insurance claims, and credit loss-given-default). The
package provides applied researchers, quantitative analysts, and data
scientists with a low-friction, nonparametric baseline for tabular uncertainty
quantification and distributional forecasting.

# Acknowledgements

We thank the maintainers and contributors of LightGBM, scikit-learn, NumPy, and
SciPy, upon which this package builds, as well as early users for feedback and
issue reports.

# References
