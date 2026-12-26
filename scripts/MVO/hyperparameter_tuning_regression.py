"""Replay the historical XLK research grid offline, without replacing stored results."""
import argparse
import json
from pathlib import Path
import sys
import time
import warnings
from sklearn.exceptions import ConvergenceWarning

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.MVO.data_split import DATA, split_snapshot
from src.estimators.returns_estimators.Regression_models import ModelType, RegressionModel
from src.estimators.returns_estimators.config_factory import RegressionConfigFactory


# RF is deliberately retained as a regressor to reproduce the archived study.
FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
MODELS = {"ridge": ModelType.RIDGE, "lasso": ModelType.LASSO,
          "elastic_net": ModelType.ELASTIC_NET}


def fold_groups(returns, train, historical):
    """Group stocks with the same usable history. Never inspect validation returns."""
    if historical:
        return [(train, np.arange(returns.shape[1]))]
    observed = returns.iloc[train].ne(0).to_numpy()
    # Apply the original first-year screen only to months already available.
    eligible = observed[:12].any(axis=0)
    first = observed.argmax(axis=0)
    groups = [(train[start:], np.flatnonzero(eligible & (first == start)))
              for start in np.unique(first[eligible])]
    if not groups or any(len(rows) < 2 for rows, _ in groups):
        raise ValueError("Insufficient active history within this fold")
    return groups


def cross_validate_model(model, X, y, cv_params, raw, *, historical):
    """Equal weight per asset within each fold, then equal weight across folds."""
    model._check_inputs(X, y)
    if raw.empty or not np.isfinite(raw.to_numpy()).all():
        raise ValueError("Expected finite raw returns")
    if not raw.index.equals(X.index) or not raw.columns.equals(y.columns):
        raise ValueError("Mismatched activity panel")
    search = model._search(cv_params)
    if search.scoring != "neg_mean_squared_error":
        raise ValueError("This research grid requires mean squared error")
    folds = [(fold_groups(raw, train, historical), valid)
             for train, valid in search.cv.split(X)]
    features, targets = X.to_numpy(), y.to_numpy()
    grid = list(ParameterGrid(search.param_grid))
    errors = {}
    for params in grid:
        estimator = clone(search.estimator).set_params(**params)
        if not historical and model.model_type != ModelType.RIDGE:
            # Short active histories may need more coordinate descent iterations.
            estimator.set_params(max_iter=100000)
        losses = []
        for groups, valid in folds:
            asset_errors = []
            for rows, columns in groups:
                # These estimators solve a separate regression for each target.
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    estimator.fit(features[rows], targets[np.ix_(rows, columns)])
                fitted = estimator.predict(features[valid]).reshape(len(valid), len(columns))
                residual = fitted - targets[np.ix_(valid, columns)]
                asset_errors.extend(np.mean(residual**2, axis=0))
            losses.append(np.mean(asset_errors))
        key = tuple(map(float, params.values())) if len(params) > 1 else float(params["alpha"])
        errors[str(key)] = float(np.mean(losses))
    if not np.isfinite(list(errors.values())).all():
        raise ValueError("Non-finite calibration scores")
    best = grid[np.argmin(list(errors.values()))]
    return {"best_params": {k: float(v) for k, v in best.items()}, "error_grid": errors}


def tune_all_models(frames, *, historical):
    config, params, cv = RegressionConfigFactory.get_configs_for_analysis("research")
    if set(frames["train_factors"]) != set(FACTORS):
        raise ValueError("Expected the historical XLK factor specification")
    features = frames["train_factors"][FACTORS]
    if not config.fit_intercept:
        raise ValueError("Historical XLK specification requires an intercept")
    return {
        name: cross_validate_model(RegressionModel(kind, params, config), features,
                                   frames["train_excess_returns"], cv,
                                   frames["train_returns"], historical=historical)
        for name, kind in MODELS.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--snapshot", default="20251029")
    parser.add_argument("--input-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mode", choices=["historical", "active"], default="historical",
                        help="Replay padded data or screen activity within each training fold")
    args = parser.parse_args()
    if args.dry_run:
        print("XLK", args.snapshot, args.mode, FACTORS, "60 calibration months")
        return
    if not args.output_dir or args.output_dir.exists():
        parser.error("Supply a new --output-dir")
    start = time.perf_counter()
    frames = split_snapshot("XLK", args.snapshot, root=args.input_dir,
                            date_min="2000-01-01", date_max="2025-09-15")
    dates = frames["train_returns"].index
    if (dates[0], dates[-1]) != (pd.Timestamp("2000-01-31"), pd.Timestamp("2004-12-31")):
        raise ValueError("Expected the historical XLK calibration interval")
    split_time = time.perf_counter() - start
    results = tune_all_models(frames, historical=args.mode == "historical")
    if set(results) != set(MODELS):
        raise ValueError("Incomplete calibration")
    metrics = dict(mode=args.mode, snapshot=args.snapshot, factors=FACTORS, fit_intercept=True,
                   split_time_sec=split_time, crossval_time_sec=time.perf_counter()-start-split_time)
    payload = json.dumps(results, indent=2, allow_nan=False)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    suffix = f"{dates[0].date()}_{dates[-1].date()}.json"
    (args.output_dir / ("XLK_perfmetrics_" + suffix)).write_text(json.dumps(metrics, indent=2))
    (args.output_dir / ("XLK_hyperparams_" + suffix)).write_text(payload)
    print({name: value["best_params"] for name, value in results.items()})


if __name__ == "__main__":
    main()
