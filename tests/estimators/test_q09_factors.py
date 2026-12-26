"""AI-generated regression cases for Q09. All data are synthetic or stored locally."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from src.estimators.helpers import get_regime_data
from src.estimators.returns_estimators.Regression_models import (
    CVParams, ModelType, RegressionConfig, RegressionModel,
)
from src.estimators.returns_estimators.returns_helpers import (
    active_history, align_monthly, analyze_ticker_comprehensive, holdout_metrics,
)

DATA = Path(__file__).resolve().parents[2] / "data"
MODELS = {ModelType.OLS: LinearRegression, ModelType.LASSO: Lasso,
          ModelType.RIDGE: Ridge, ModelType.ELASTIC_NET: ElasticNet}


@pytest.fixture
def panel():
    rng = np.random.default_rng(124)
    dates = pd.date_range("2000-01-31", periods=48, freq="ME")
    x = pd.DataFrame(rng.normal(size=(48, 2)), index=dates, columns=["Mkt-RF", "SMB"])
    y = 1.7 + x @ np.array([0.85, -0.6]) + rng.normal(0, 0.2, len(x))
    return x, y


def tuning(kind):
    cv = CVParams()
    opts = cv.get_params(kind)
    opts.update(n_jobs=1, n_folds=3, scoring="neg_mean_absolute_error")
    key = "lambda" if kind == ModelType.RIDGE else "lambda_hat"
    opts["n_" + key] = 3
    opts["max_" + key] = 0.1
    grid = {"alpha": np.logspace(-6, -1, 3)}
    if kind == ModelType.ELASTIC_NET:
        opts.update(n_l1_ratio=2, max_l1_ratio=0.9)
        grid["l1_ratio"] = [0.1, 0.9]
    return cv, grid


@pytest.mark.parametrize("kind", MODELS)
@pytest.mark.parametrize("intercept", [False, True])
def test_fit_and_cv_match_sklearn(panel, kind, intercept):
    x, y = panel
    model = RegressionModel(kind, config=RegressionConfig(fit_intercept=intercept))
    model.fit_with_stats(x, y)
    params = {} if kind == ModelType.OLS else {"alpha": 1 if kind == ModelType.RIDGE else 1e-5}
    direct = MODELS[kind](fit_intercept=intercept, **params).fit(x, y)
    np.testing.assert_allclose(model.predict(x), direct.predict(x))
    if kind != ModelType.OLS:
        cv, grid = tuning(kind)
        ref = GridSearchCV(MODELS[kind](fit_intercept=intercept), grid,
                           cv=TimeSeriesSplit(3), scoring="neg_mean_absolute_error").fit(x, y)
        results = model.cross_validate_parameters(x, y, cv)
        assert results["best_params"] == ref.best_params_
        direct = ref.best_estimator_
        assert model.get_model_info()["parameters"]["alpha"] == direct.alpha
        assert np.isnan(model.get_fit_statistics()["unbiased_residual_variance"])
    np.testing.assert_allclose(model.coef_, direct.coef_)
    assert model.intercept_ == pytest.approx(direct.intercept_)
    np.testing.assert_allclose(model.predict(x), direct.predict(x))
    assert ("Alpha" in model.get_factor_loadings(list(x))) == intercept
    assert model.get_fit_statistics()["r2"] == pytest.approx(r2_score(y, direct.predict(x)))


@pytest.mark.parametrize("kind", [ModelType.LASSO, ModelType.RIDGE, ModelType.ELASTIC_NET])
@pytest.mark.parametrize("intercept", [False, True])
def test_global_cv_scores(panel, kind, intercept):
    x, y = panel
    cv, grid = tuning(kind)
    targets = pd.DataFrame({"A": y, "B": 2 * y - 1})
    model = RegressionModel(kind, config=RegressionConfig(fit_intercept=intercept))
    result = model.cross_validate_global_parameters(x, targets, cv)
    scores = []
    for col in targets:
        ref = GridSearchCV(MODELS[kind](fit_intercept=intercept), grid,
                           cv=TimeSeriesSplit(3), scoring="neg_mean_absolute_error").fit(x, targets[col])
        scores.append(ref.cv_results_["mean_test_score"])
    loss = -np.mean(scores, axis=0)
    np.testing.assert_allclose(list(result["error_grid"].values()), loss)
    assert result["best_params"] == ref.cv_results_["params"][loss.argmin()]


@pytest.mark.parametrize("intercept", [False, True])
def test_ols_rank_and_statistics(panel, intercept):
    x, y = panel
    x["duplicate"] = x.SMB
    design = np.column_stack([x, np.ones(len(x))]) if intercept else x.to_numpy()
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ beta
    model = RegressionModel(config=RegressionConfig(fit_intercept=intercept))
    for features, actual in [(x, y), (x.to_numpy(), y.to_numpy())]:
        model.fit_with_stats(features, actual)
        stats = model.get_fit_statistics()
        assert stats["design_rank"] == rank
        mse = residual @ residual / (len(y) - rank)
        assert stats["unbiased_residual_variance"] == pytest.approx(mse)
        baseline = y.var() if intercept else np.mean(y**2)
        assert stats["adj_r2"] == pytest.approx(1 - mse / baseline)
        assert stats["residual_std"] == pytest.approx(residual.std(ddof=1))


def test_undefined_and_insufficient(panel):
    x, y = panel
    model = RegressionModel()
    model.fit_with_stats(x, y * 0)
    assert np.isnan(model.get_fit_statistics()["r2"])
    model.fit_with_stats(x.iloc[:2], y.iloc[:2])
    assert np.isnan(model.get_fit_statistics()["unbiased_residual_variance"])
    with pytest.raises(ValueError):
        RegressionModel(ModelType.RIDGE).cross_validate_parameters(x.iloc[:2], y.iloc[:2])
    with pytest.raises(ValueError):
        model.fit_with_stats(x, y.iloc[::-1])


def test_month_labels_and_regimes(panel):
    x, y = panel
    f = x.set_axis(x.index.to_period("M").to_timestamp())
    r, aligned = align_monthly(y.to_frame(), f.iloc[::-1])
    pd.testing.assert_frame_equal(x, aligned, check_freq=False)
    for regime, mask in [("all", np.ones(len(x), bool)), ("crash", x["Mkt-RF"] <= 0),
                         ("expansion", x["Mkt-RF"] >= 0)]:
        a, b = get_regime_data(x, y, regime)
        assert a.equals(x.loc[mask]) and b.equals(y.loc[mask])


@pytest.mark.parametrize("fault", ["missing", "duplicate", "nonfinite", "gap"])
def test_bad_inputs(panel, fault):
    x, y = panel
    r = y.to_frame()
    if fault == "missing":
        x = x.iloc[1:]
    elif fault == "duplicate":
        x = pd.concat([x, x.iloc[-1:]])
    elif fault == "nonfinite":
        x.iloc[1, 0] = np.inf
    else:
        r, x = r.drop(r.index[2]), x.drop(x.index[2])
    with pytest.raises(ValueError):
        align_monthly(r, x)


def test_metrics():
    a = np.array([-1., 2., 0., 0.25])
    p = np.array([1., 1., 0., 0.1234567])
    assert holdout_metrics(a, p) == pytest.approx(dict(
        MAE=mean_absolute_error(a, p), RMSE=root_mean_squared_error(a, p),
        OOS_R2=r2_score(a, p), Bias=(p-a).mean(), Directional_Accuracy=0.75))
    assert np.isnan(holdout_metrics(a*0, p)["OOS_R2"])


def test_activity_screen():
    frame = pd.DataFrame({"eligible": [0, 1, 0, 2], "late": [0, 0, 1, 2]})
    result = active_history(frame, 3)
    assert list(result) == ["eligible"]
    assert np.isnan(result.iloc[0, 0]) and result.iloc[2, 0] == 0


def test_holdout_isolation(panel, monkeypatch):
    from src.estimators.returns_estimators.config_factory import RegressionConfigFactory
    original = RegressionConfigFactory.get_configs_for_analysis

    def small_grid(preset):
        config, params, cv = original(preset)
        for kind in list(MODELS)[1:]:
            cv.get_params(kind).update(tuning(kind)[0].get_params(kind))
        return config, params, cv

    monkeypatch.setattr(RegressionConfigFactory, "get_configs_for_analysis", small_grid)
    x, y = panel
    names = list(x)
    f = x.assign(RF=np.linspace(0, 0.01, len(x)))
    r = (y + f.RF).to_frame("A")
    def run(start):
        return analyze_ticker_comprehensive("A", r.iloc[:36], r.iloc[start:],
                                            f.iloc[:36], f.iloc[start:], names)
    with pytest.raises(ValueError):
        run(35)
    before = run(36)
    np.testing.assert_allclose(before[4].Actual, y.iloc[36:])
    for col in before[3]:
        assert before[3][col].to_dict() == pytest.approx(
            holdout_metrics(y.iloc[36:], before[4][col + "_Pred"]))
    r.iloc[36:] += 10
    f.iloc[36:] *= -2
    after = run(36)
    for i in range(3):
        pd.testing.assert_frame_equal(before[i], after[i])
    assert not before[3].equals(after[3])


def test_snapshots_and_cutoffs():
    folder = DATA / "processed/returns/us_equities/XLE/20250923"
    r = pd.read_pickle(folder / "us_equities_XLE_M_total_returns.pkl").loc["2005":"2024"]
    f = pd.read_pickle(DATA / "raw/fama_french_5f_monthly.pkl").loc["2005":"2024"]
    aligned, factors = align_monthly(r, f)
    train = active_history(aligned.loc[:"2024-04"], 180)
    assert train.shape == (232, 16)
    assert train.XOM.iloc[-1] == r.loc["2024-04-30", "XOM"]
    assert factors.index[232] == pd.Timestamp("2024-05-31")
    folder = DATA / "mvo_data/XLK_monthly_20251029"
    r, f = align_monthly(pd.read_pickle(folder / "returns.pkl"),
                         pd.read_pickle(folder / "fama_french_factors.pkl"))
    assert active_history(r.iloc[:-12], 284).shape == (295, 44)
    assert f.index[-12] == pd.Timestamp("2024-08-31")


@pytest.mark.parametrize("k,expected", [(3, 0.3646453271), (5, 0.3738957898)])
def test_energy_contemporaneous_fit(k, expected):
    folder = DATA / "processed/returns/us_equities/XLE/20250923"
    r = pd.read_pickle(folder / "us_equities_XLE_M_total_returns.pkl").loc["2005":"2024-04"]
    f = pd.read_pickle(DATA / "raw/fama_french_5f_monthly.pkl").loc["2005":"2024-04"]
    returns, factors = align_monthly(r, f)
    y = active_history(returns, 180).sub(factors.RF, axis=0)
    design = np.column_stack((np.ones(len(y)), factors.iloc[:, :k]))
    fitted = design @ np.linalg.lstsq(design, y, rcond=None)[0]
    assert np.median(r2_score(y, fitted, multioutput="raw_values")) == pytest.approx(expected)


def test_xlk_production_scores_and_precision():
    folder = DATA / "mvo_data/XLK_monthly_20251029"
    r = pd.read_pickle(folder / "returns.pkl")
    f = pd.read_pickle(folder / "fama_french_factors.pkl")
    names = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
    slopes, _, _, metrics, results = analyze_ticker_comprehensive(
        "HPQ", r.iloc[:-12], r.iloc[-12:], f.iloc[:-12], f.iloc[-12:], names, cv_jobs=1)
    np.testing.assert_allclose(metrics.loc["OOS_R2"], [-1.752769, -1.41105, -0.830993, -0.831393],
                               atol=1e-6)
    for model in slopes:
        np.testing.assert_allclose(f[names].iloc[-12:] @ slopes[model], results[model + "_Pred"])
