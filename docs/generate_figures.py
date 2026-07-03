"""
Generate all figures for the DistributionRegressor documentation site.

Run from the project root:
    python docs/generate_figures.py

Produces PNGs in docs/img/:
  - rossmann_timeseries.png   (zoomed to last 5 weeks of test)
  - rossmann_densities.png    (open days only - promo vs normal)
  - california_ngboost.png    (DistReg vs NGBoost Normal on California Housing)
  - baseline_comparison.png   (calibration + RMSE)
  - baseline_multimodal.png   (direct vs baseline on California Housing)
  - mc_comparison.png         (full grid vs MC)
  - prop_valid_distribution.png (monotone CDF -> normalized PMF)
  - prop_mean_recovery.png      (predicted vs true conditional mean)
  - prop_calibration.png        (interval coverage vs nominal)
  - prop_heteroscedastic.png    (predicted std per noise regime)
  - prop_multimodal.png         (bimodal density: mode vs mean)
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from sklearn.model_selection import train_test_split
from distribution_regressor import DistributionRegressor

IMG_DIR = os.path.join(os.path.dirname(__file__), 'img')
os.makedirs(IMG_DIR, exist_ok=True)

plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
})

BLUE = '#2563eb'
RED = '#ef4444'
GREEN = '#22c55e'
ORANGE = '#f59e0b'


# ===================================================================
# HELPERS
# ===================================================================
def load_rossmann():
    data_path = os.path.join(os.path.dirname(__file__), '..', 'examples', 'data', 'train.csv')
    df = pd.read_csv(data_path, dayfirst=True)
    df = df[df['Store'] == 1].copy()
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['Dayofweek'] = df['Date'].dt.dayofweek
    df['Dayofyear'] = df['Date'].dt.dayofyear
    df['Weekofyear'] = df['Date'].dt.isocalendar().week
    df['Closed'] = df['Dayofweek'] == 6

    features = ['Store', 'Dayofweek', 'Dayofyear', 'Weekofyear', 'Year', 'Month',
                'Day', 'Promo', 'StateHoliday', 'SchoolHoliday', 'Closed']
    target = 'Sales'

    df['train_mask'] = df['Date'] < pd.to_datetime('2015-06-01')
    train = df[df['train_mask']]
    test = df[~df['train_mask']]
    return df, train, test, features, target


def load_california():
    from sklearn.datasets import fetch_california_housing
    data = fetch_california_housing()
    X, y = data.data, data.target
    # Target is median house value in $100k (sklearn default)
    # Keep original scale for comparable NLL values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test


def plot_density(ax, grids, dists, idx=0):
    """Helper to plot a single density from grid/dist arrays."""
    g = grids[idx]
    d = dists[idx]
    bw = g[1] - g[0]
    density = d / bw
    return g, density


# ===================================================================
# 1. ROSSMANN TIME SERIES (zoomed to last 5 weeks of test)
# ===================================================================
def fig_rossmann_timeseries(model, df, test, features, target):
    print("Generating rossmann_timeseries.png ...")

    # Zoom to last 5 weeks of test data
    test_sorted = test.sort_values('Date')
    end_date = test_sorted['Date'].max()
    start_date = end_date - pd.Timedelta(weeks=5)
    zoom = test_sorted[test_sorted['Date'] >= start_date]

    p10 = model.predict_quantile(zoom[features], 0.1)
    p25 = model.predict_quantile(zoom[features], 0.25)
    p50 = model.predict_quantile(zoom[features], 0.5)
    p75 = model.predict_quantile(zoom[features], 0.75)
    p90 = model.predict_quantile(zoom[features], 0.9)

    fig, ax = plt.subplots(figsize=(14, 5.5))
    dates = zoom['Date'].values

    ax.fill_between(dates, p10, p90, alpha=0.12, color=RED, label='10th-90th pctile')
    ax.fill_between(dates, p25, p75, alpha=0.25, color=RED, label='25th-75th pctile')
    ax.plot(dates, p50, color=RED, linewidth=2, label='Median', alpha=0.85)
    ax.plot(dates, zoom[target].values, color=BLUE, linewidth=2.5, label='Actual Sales', alpha=0.9)

    ax.set_xlabel('Date')
    ax.set_ylabel('Sales')
    ax.set_title('Rossmann Store #1 - Predicted Sales Distribution (Test Period)')
    ax.legend(loc='upper right', fontsize=10)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:,.0f}'))

    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, 'rossmann_timeseries.png'), dpi=150, bbox_inches='tight')
    plt.close()


# ===================================================================
# 2. ROSSMANN DENSITIES (includes closed day + promo + normal)
# ===================================================================
def fig_rossmann_densities(model, test, features, target):
    print("Generating rossmann_densities.png ...")

    # Mix: 1 closed (Sunday), 2 promo, 3 normal
    closed_test = test[test['Closed'] == True]
    open_test = test[test['Closed'] == False].copy()
    promos = open_test[open_test['Promo'] == 1]
    normals = open_test[open_test['Promo'] == 0]

    sample_indices = []
    if len(closed_test) > 0:
        sample_indices.append(closed_test.index[0])
    if len(promos) >= 2:
        sample_indices.extend(promos.index[:2].tolist())
    if len(normals) >= 3:
        sample_indices.extend(normals.index[:3].tolist())
    sample_indices = sample_indices[:6]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    model.set_output_smoothing(output_smoothing=1, atom_values=0)

    for ax, idx in zip(axes.flat, sample_indices):
        row = test.loc[[idx]]
        grids, dists, offsets = model.predict_distribution(row[features])
        true_y = row[target].values[0]
        date_str = row['Date'].dt.strftime('%Y-%m-%d').values[0]
        is_promo = row['Promo'].values[0]
        is_closed = row['Closed'].values[0]

        g, density = plot_density(ax, grids, dists)

        ax.fill_between(g, density, alpha=0.3, color=BLUE)
        ax.plot(g, density, color=BLUE, linewidth=1.5)
        ax.axvline(true_y, color=RED, linestyle='--', linewidth=1.5, alpha=0.8)

        if is_closed:
            label = date_str + ' (Closed)'
        elif is_promo:
            label = date_str + ' (Promo)'
        else:
            label = date_str
        ax.set_title(label, fontsize=10)
        ax.set_xlabel('Sales')
        ax.set_ylabel('Density')
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:,.0f}'))

    model.set_output_smoothing(output_smoothing=0)

    plt.suptitle('Predicted p(Sales | x) for Selected Test Days', fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, 'rossmann_densities.png'), dpi=150, bbox_inches='tight')
    plt.close()


# ===================================================================
# 3. California Housing: DistReg vs NGBoost Normal
# ===================================================================
def fig_california_ngboost():
    print("Generating california_ngboost.png ...")
    X_train, X_test, y_train, y_test = load_california()

    # Fit DistributionRegressor
    dr = DistributionRegressor(
        n_bins=200, n_estimators=1000, learning_rate=0.05,
        subsample=0.8, random_state=42, use_base_model=False,
    )
    dr.fit(X_train, y_train)

    # Fit NGBoost Normal
    from ngboost import NGBRegressor
    from ngboost.distns import Normal
    from scipy.stats import norm

    ngb = NGBRegressor(
        Dist=Normal, n_estimators=1000, learning_rate=0.05,
        minibatch_frac=0.8, random_state=42, verbose=False,
    )
    ngb.fit(X_train, y_train)
    ngb_dists = ngb.pred_dist(X_test)

    np.random.seed(42)
    sample_idx = np.random.choice(len(y_test), 6, replace=False)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    dr.set_output_smoothing(output_smoothing=1)

    for ax, idx in zip(axes.flat, sample_idx):
        X_i = X_test[idx:idx+1]
        true_y = y_test[idx]

        # DistReg density
        grids, dists, _ = dr.predict_distribution(X_i)
        g, density = plot_density(ax, grids, dists)
        ax.fill_between(g, density, alpha=0.25, color=BLUE)
        ax.plot(g, density, color=BLUE, linewidth=1.8, label='DistReg')

        # NGBoost Normal density
        ngb_loc = ngb_dists.params['loc'][idx]
        ngb_scale = ngb_dists.params['scale'][idx]
        y_plot = np.linspace(g.min(), g.max(), 500)
        ngb_pdf = norm.pdf(y_plot, loc=ngb_loc, scale=ngb_scale)
        ax.plot(y_plot, ngb_pdf, color=GREEN, linewidth=1.8, linestyle='--', label='NGBoost (Normal)')

        ax.axvline(true_y, color=RED, linestyle=':', linewidth=1.5, alpha=0.7,
                   label=f'true = {true_y:.2f}')
        ax.set_title(f'Test sample {idx}', fontsize=10)
        ax.set_xlabel('House Value ($100k)')
        ax.set_ylabel('Density')
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:.1f}'))

    dr.set_output_smoothing(output_smoothing=0)

    axes.flat[0].legend(fontsize=8)
    plt.suptitle('DistributionRegressor vs NGBoost (Normal) on California Housing', fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, 'california_ngboost.png'), dpi=150, bbox_inches='tight')
    plt.close()


# ===================================================================
# 4. BASELINE COMPARISON (Calibration + RMSE) - Rossmann
# ===================================================================
def fig_baseline_comparison():
    print("Generating baseline_comparison.png ...")
    _, train, test, features, target = load_rossmann()

    common = dict(n_bins=100, n_estimators=1000, learning_rate=0.01,
                  random_state=42)

    model_direct = DistributionRegressor(use_base_model=False, **common)
    model_direct.fit(train[features], train[target])

    model_baseline = DistributionRegressor(use_base_model=True, **common)
    model_baseline.fit(train[features], train[target])

    y_true = test[target].values
    X_test = test[features]

    levels = np.arange(0.1, 1.0, 0.1)
    cov_direct = []
    cov_baseline = []

    for lvl in levels:
        iv = model_direct.predict_interval(X_test, confidence=lvl)
        cov_direct.append(((y_true >= iv[:, 0]) & (y_true <= iv[:, 1])).mean())
        iv = model_baseline.predict_interval(X_test, confidence=lvl)
        cov_baseline.append(((y_true >= iv[:, 0]) & (y_true <= iv[:, 1])).mean())

    from sklearn.metrics import mean_squared_error
    rmse_direct = np.sqrt(mean_squared_error(y_true, model_direct.predict(X_test)))
    rmse_baseline = np.sqrt(mean_squared_error(y_true, model_baseline.predict(X_test)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Perfect')
    ax1.plot(levels, cov_direct, 'o-', color=BLUE, linewidth=2, markersize=6,
             label='Direct (no baseline)')
    ax1.plot(levels, cov_baseline, 's-', color=ORANGE, linewidth=2, markersize=6,
             label='With baseline')
    ax1.set_xlabel('Nominal Coverage')
    ax1.set_ylabel('Empirical Coverage')
    ax1.set_title('Calibration Plot')
    ax1.legend(fontsize=9)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_aspect('equal')

    bars = ax2.bar(['Direct\n(no baseline)', 'With\nbaseline'], [rmse_direct, rmse_baseline],
                   color=[BLUE, ORANGE], width=0.5, alpha=0.85)
    for bar, val in zip(bars, [rmse_direct, rmse_baseline]):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                 f'{val:.0f}', ha='center', fontsize=11, fontweight='bold')
    ax2.set_ylabel('RMSE')
    ax2.set_title('Point Prediction Accuracy')
    ax2.set_ylim(0, max(rmse_direct, rmse_baseline) * 1.15)

    plt.suptitle('Baseline vs Direct Mode - Rossmann Test Set', fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, 'baseline_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()


# ===================================================================
# 5. BASELINE COMPARISON on California Housing - distribution shape
# ===================================================================
def fig_baseline_multimodal():
    print("Generating baseline_multimodal.png ...")
    X_train, X_test, y_train, y_test = load_california()

    common = dict(n_bins=200, n_estimators=1000, learning_rate=0.05,
                  subsample=0.8, random_state=42)

    model_direct = DistributionRegressor(use_base_model=False, **common)
    model_direct.fit(X_train, y_train)

    model_baseline = DistributionRegressor(use_base_model=True, **common)
    model_baseline.fit(X_train, y_train)

    np.random.seed(42)
    sample_idx = np.random.choice(len(y_test), 6, replace=False)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    model_direct.set_output_smoothing(output_smoothing=1)
    model_baseline.set_output_smoothing(output_smoothing=1)

    for ax, idx in zip(axes.flat, sample_idx):
        X_i = X_test[idx:idx+1]
        true_y = y_test[idx]

        # Direct model
        grids_d, dists_d, _ = model_direct.predict_distribution(X_i)
        g_d, dens_d = plot_density(ax, grids_d, dists_d)
        ax.plot(g_d, dens_d, color=BLUE, linewidth=1.8, label='Direct')
        ax.fill_between(g_d, dens_d, alpha=0.2, color=BLUE)

        # Baseline model
        grids_b, dists_b, _ = model_baseline.predict_distribution(X_i)
        g_b, dens_b = plot_density(ax, grids_b, dists_b)
        ax.plot(g_b, dens_b, color=ORANGE, linewidth=1.8, linestyle='--', label='Baseline')

        ax.axvline(true_y, color=RED, linestyle=':', linewidth=1.2, alpha=0.7)
        ax.set_title(f'Test sample {idx}', fontsize=10)
        ax.set_xlabel('House Value ($100k)')
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:.1f}'))

    model_direct.set_output_smoothing(output_smoothing=0)
    model_baseline.set_output_smoothing(output_smoothing=0)

    axes.flat[0].legend(fontsize=9)
    plt.suptitle('Direct vs Baseline Mode - California Housing', fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, 'baseline_multimodal.png'), dpi=150, bbox_inches='tight')
    plt.close()


# ===================================================================
# 6. MONTE CARLO vs FULL GRID
# ===================================================================
def fig_mc_comparison():
    print("Generating mc_comparison.png ...")
    _, train, test, features, target = load_rossmann()

    base_params = dict(n_bins=100, n_estimators=1000, learning_rate=0.01,
                       random_state=42, use_base_model=False)

    configs = [
        ('Full grid', dict(monte_carlo_training=False)),
        ('MC freq=100', dict(monte_carlo_training=True, mc_samples=20, mc_resample_freq=100)),
        ('MC freq=10', dict(monte_carlo_training=True, mc_samples=20, mc_resample_freq=10)),
    ]
    colors = [BLUE, ORANGE, GREEN]

    models = {}
    for label, kw in configs:
        m = DistributionRegressor(**{**base_params, **kw})
        m.fit(train[features], train[target])
        m.set_output_smoothing(output_smoothing=1, atom_values=0)
        models[label] = m

    np.random.seed(123)
    open_test = test[test['Closed'] == False]
    sample_indices = open_test.index[np.random.choice(len(open_test), 6, replace=False)]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    for ax, idx in zip(axes.flat, sample_indices):
        row = test.loc[[idx]]
        true_y = row[target].values[0]
        date_str = row['Date'].dt.strftime('%Y-%m-%d').values[0]

        for (label, m), color in zip(models.items(), colors):
            grids, dists, _ = m.predict_distribution(row[features])
            g, dens = plot_density(ax, grids, dists)
            ax.plot(g, dens, color=color, linewidth=1.2, label=label, alpha=0.85)

        ax.axvline(true_y, color=RED, linestyle=':', linewidth=1.2, alpha=0.6)
        ax.set_title(date_str, fontsize=10)
        ax.set_xlabel('Sales')
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:,.0f}'))

    for m in models.values():
        m.set_output_smoothing(output_smoothing=0)

    axes.flat[0].legend(fontsize=9)
    plt.suptitle('Full Grid vs MC Resampling (K=20)', fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, 'mc_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()


# ===================================================================
# 7. STATISTICAL PROPERTIES (synthetic data with known ground truth)
# ===================================================================
def fig_statistical_properties():
    """One figure per documented property, saved as prop_*.png."""
    print("Generating statistical-property figures (prop_*.png) ...")
    # Each section gets its own generator so edits to one figure can never
    # shift the random data of another.
    rng = np.random.default_rng(1)

    # --- Gaussian problem: y = f(x) + N(0, sigma) ---
    sigma = 1.0
    n = 3800
    Xg = rng.uniform(-2, 2, size=(n, 2))
    mean_fn = 1.5 * Xg[:, 0] - 1.0 * Xg[:, 1]
    yg = mean_fn + sigma * rng.standard_normal(n)
    ntr = 3000
    mg = DistributionRegressor(n_bins=50, n_estimators=200, learning_rate=0.08,
                               random_state=0)
    mg.fit(Xg[:ntr], yg[:ntr])
    Xte, yte = Xg[ntr:], yg[ntr:]
    mean_te = mean_fn[ntr:]
    pred_mean = mg.predict_mean(Xte)

    levels = np.arange(0.1, 1.0, 0.1)
    coverage_raw = []
    for lvl in levels:
        iv = mg.predict_interval(Xte, confidence=lvl)
        coverage_raw.append(((yte >= iv[:, 0]) & (yte <= iv[:, 1])).mean())

    # (1) Valid distribution by construction: monotone CDF -> normalized PMF
    grids_c, cdf, _ = mg.predict_distribution(Xte[:1], cumulative=True)
    grids_p, pmf, _ = mg.predict_distribution(Xte[:1], cumulative=False)
    fig, (axc, axp) = plt.subplots(1, 2, figsize=(11, 4.3))
    axc.plot(grids_c[0], cdf[0], color=BLUE, linewidth=2)
    axc.set_ylim(-0.02, 1.02)
    axc.set_xlabel('y')
    axc.set_ylabel('F(y|x)')
    axc.set_title('Learned CDF  F($\\tau$|x)  -  monotone, in [0, 1]')
    axp.fill_between(grids_p[0], pmf[0], alpha=0.3, color=BLUE)
    axp.plot(grids_p[0], pmf[0], color=BLUE, linewidth=2)
    axp.set_xlabel('y')
    axp.set_ylabel('probability mass')
    axp.set_title(f'Differenced PMF  -  non-negative, sums to {pmf[0].sum():.2f}')
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, 'prop_valid_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # (2) Recovers the conditional mean
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(mean_te, pred_mean, s=10, alpha=0.3, color=BLUE)
    lims = [min(mean_te.min(), pred_mean.min()), max(mean_te.max(), pred_mean.max())]
    ax.plot(lims, lims, 'k--', alpha=0.5, label='y = x')
    ax.set_xlabel('True conditional mean  f(x)')
    ax.set_ylabel('Predicted mean  E[Y|X]')
    ax.set_title('Recovers the conditional mean')
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, 'prop_mean_recovery.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # (3) Interval coverage vs nominal level (shown honestly: the raw model
    # runs slightly below the diagonal; see Known Limitations)
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Perfect')
    ax.plot(levels, coverage_raw, 'o-', color=BLUE, linewidth=2.2, markersize=6,
            label='DistributionRegressor')
    ax.set_xlabel('Nominal coverage')
    ax.set_ylabel('Empirical coverage')
    ax.set_title('Interval coverage')
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, 'prop_calibration.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # (4) Heteroscedasticity: smooth input-dependent noise sigma(x).
    # Scatter of per-sample predicted std against the true sigma(x), with a
    # bucketed (quantile-binned) average overlaid. The deviations from y = x
    # at both ends are real and documented in Known Limitations - shown,
    # not hidden.
    rng = np.random.default_rng(2)
    nh = 6000
    Xh = rng.uniform(-2, 2, size=(nh, 2))
    scale = 0.5 + 1.0 * np.abs(Xh[:, 0])
    yh = scale * rng.standard_normal(nh)
    ntrh = 4500
    mh = DistributionRegressor(n_bins=150, n_estimators=300, learning_rate=0.05,
                               subsample=0.8, random_state=0)
    mh.fit(Xh[:ntrh], yh[:ntrh])
    std_pred = mh.predict_std(Xh[ntrh:])
    scale_te = scale[ntrh:]
    r = np.corrcoef(scale_te, std_pred)[0, 1]

    # bucketed averages: mean of true sigma and of predicted std per bucket
    nbin = 12
    edges = np.quantile(scale_te, np.linspace(0, 1, nbin + 1))
    bin_true, bin_pred = [], []
    for i in range(nbin):
        upper = scale_te <= edges[i + 1] if i == nbin - 1 else scale_te < edges[i + 1]
        msk = (scale_te >= edges[i]) & upper
        if msk.sum() > 0:
            bin_true.append(scale_te[msk].mean())
            bin_pred.append(std_pred[msk].mean())

    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    ax.scatter(scale_te, std_pred, s=9, alpha=0.15, color=GREEN)
    lims = [0, max(scale_te.max(), std_pred.max()) * 1.05]
    ax.plot(lims, lims, 'k--', alpha=0.5, label='y = x')
    ax.plot(bin_true, bin_pred, 'o-', color='#0f766e', linewidth=2.2,
            markersize=6, label=f'bucketed average  (r = {r:.2f})')
    ax.set_xlabel('True noise scale  $\\sigma(x)$')
    ax.set_ylabel('Predicted std')
    ax.set_title('Predicted uncertainty tracks the noise scale')
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.legend(fontsize=9, loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, 'prop_heteroscedastic.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # (5) Multimodal: two separated modes at -3 and +3
    rng = np.random.default_rng(3)
    nb = 3500
    Xb = rng.uniform(-1, 1, size=(nb, 2))
    comp = rng.integers(0, 2, size=nb)
    centers = np.where(comp == 1, 3.0, -3.0)
    yb = centers + 0.6 * rng.standard_normal(nb)
    ntrb = 2500
    mb = DistributionRegressor(n_bins=70, n_estimators=200, learning_rate=0.08,
                               random_state=0)
    mb.fit(Xb[:ntrb], yb[:ntrb])
    mb.set_output_smoothing(output_smoothing=1)
    grids, dists, _ = mb.predict_distribution(Xb[ntrb:ntrb + 1])
    g, density = plot_density(None, grids, dists)
    mode_val = mb.predict_mode(Xb[ntrb:ntrb + 1])[0]
    mean_val = mb.predict_mean(Xb[ntrb:ntrb + 1])[0]
    mb.set_output_smoothing(output_smoothing=0)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.hist(yb, bins=60, density=True, color='0.85', label='Data')
    ax.fill_between(g, density, alpha=0.3, color=BLUE)
    ax.plot(g, density, color=BLUE, linewidth=2, label='Predicted density')
    ax.axvline(mode_val, color=GREEN, linewidth=2, label=f'mode = {mode_val:.1f}')
    ax.axvline(mean_val, color=RED, linestyle='--', linewidth=2,
               label=f'mean = {mean_val:.1f}')
    ax.set_xlabel('y')
    ax.set_ylabel('Density')
    ax.set_title('Multimodal: mode on a peak, mean in the trough')
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, 'prop_multimodal.png'), dpi=150, bbox_inches='tight')
    plt.close()


# ===================================================================
# MAIN
# ===================================================================
if __name__ == '__main__':
    print("=" * 60)
    print("Generating documentation figures")
    print("=" * 60)

    # Train Rossmann model once, reuse for timeseries + densities
    _, train, test, features, target = load_rossmann()
    df, _, _, _, _ = load_rossmann()

    print("Training Rossmann model (default settings) ...")
    rossmann_model = DistributionRegressor(
        n_bins=100, n_estimators=1000, learning_rate=0.01,
        random_state=42,
    )
    rossmann_model.fit(train[features], train[target])

    fig_rossmann_timeseries(rossmann_model, df, test, features, target)
    fig_rossmann_densities(rossmann_model, test, features, target)
    fig_baseline_comparison()
    fig_mc_comparison()
    fig_california_ngboost()
    fig_baseline_multimodal()
    fig_statistical_properties()

    print("=" * 60)
    print(f"All figures saved to {IMG_DIR}")
    print("=" * 60)
