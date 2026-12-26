"""Q10 trailing estimates and conditional, next-month factor explanations."""
import numpy as np
import pandas as pd

from src.estimators.helpers import run_asset_regression
from .Regression_models import ModelType, RegressionConfig
from .returns_helpers import active_history, align_monthly, holdout_metrics


def prepare_panel(returns, factors, holdout=12, benchmark="OEF"):
    """Screen and determine starting dates using only observations before the holdout."""
    returns, factors = align_monthly(returns, factors)
    if "RF" not in factors or not 0 < holdout <= len(returns) - 12:
        raise ValueError("Need RF, a full first year and a separate holdout")
    if benchmark is not None:
        returns = returns.drop(columns=benchmark)
    history = returns.iloc[:-holdout]
    active = active_history(history, len(history) - 11)
    if active.empty:
        raise ValueError("No first-year activity")
    panel = pd.concat([active, returns.iloc[-holdout:][active.columns]])
    return panel.sub(factors.RF, axis=0), factors


def check_design(features, intercept):
    design = features.to_numpy()
    if intercept:
        design = np.column_stack([np.ones(len(features)), design])
    if len(design) <= design.shape[1] or np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("Insufficient observations or rank-deficient regression")


def rolling_regression(asset, asset_returns, factor_returns, factor_names, model_type,
                       regression_config, window=60):
    """Label each exposure by the final month included in the regression."""
    returns, factors = align_monthly(asset_returns.to_frame(), factor_returns[factor_names])
    if not isinstance(window, int) or not 0 < window <= len(returns):
        raise ValueError("Expected at least one complete trailing window")
    loadings_list, residuals_list = [], []
    for start in range(len(returns) - window + 1):
        end = start + window
        ar_window = returns.iloc[start:end, 0]
        fr_window = factors.iloc[start:end]
        check_design(fr_window, regression_config.fit_intercept)
        res = run_asset_regression(asset, ar_window, fr_window, factor_names, model_type,
                                   regression_config=regression_config)
        loadings_list.append(res["loadings"].iloc[0])
        residuals_list.append(res["residual_std"])
    dates = returns.index[window-1:]
    return pd.DataFrame(loadings_list, index=dates), pd.Series(residuals_list, index=dates)


def evaluate_asset(asset, excess, factors, names, test_start, window=60):
    """Freeze the full calibration fit, then compare with monthly trailing fits."""
    panel, x = align_monthly(excess.to_frame(), factors[names])
    y = panel.iloc[:, 0]
    cutoff = y.index.get_loc(pd.Timestamp(test_start))
    if cutoff < window or window < 1:
        raise ValueError("Insufficient calibration history")
    config = RegressionConfig(fit_intercept=True, print_loadings=False)
    check_design(x.iloc[:cutoff], True)
    fixed = run_asset_regression(asset, y.iloc[:cutoff], x.iloc[:cutoff], names,
                                 ModelType.OLS, regression_config=config)["loadings"].iloc[0]
    # First evaluation uses the preceding window. Never fit on the last test row.
    past = slice(cutoff - window, -1)
    beta, _ = rolling_regression(asset, y.iloc[past], x.iloc[past], names,
                                 ModelType.OLS, config, window)
    test = x.iloc[cutoff:].copy()
    test.insert(0, "Alpha", 1.)
    result = pd.DataFrame({"actual": y.iloc[cutoff:], "frozen": test @ fixed,
                           "fit_through": beta.index})
    result["rolling"] = (test.to_numpy() * beta.loc[:, test.columns].to_numpy()).sum(axis=1)
    metrics = pd.DataFrame({k: holdout_metrics(result.actual, result[k])
                            for k in ("frozen", "rolling")}).T
    return result, metrics
