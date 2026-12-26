"""AI-generated checks for Q10, using stored inputs and disposable outputs."""
import ast
import json
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit

from scripts.MVO import data_split as split
from scripts.MVO import hyperparameter_tuning_regression as tuning
from scripts.MVO.data_freezer import save_mvo_data, trim_and_align_data
from src.estimators.returns_estimators.Regression_models import (
    CVParams, ModelType, RegressionConfig, RegressionModel,
)
from src.estimators.returns_estimators.rolling_regression import (
    evaluate_asset, prepare_panel, rolling_regression,
)


@pytest.fixture(scope="module")
def xlk():
    return split.split_snapshot("XLK", "20251029")


@pytest.mark.parametrize("name,start,end,months,days", [
    ("train", "2000-01-03", "2004-12-31", 60, 1256),
    ("validation", "2005-01-03", "2005-12-30", 12, 252),
    ("oos", "2006-01-03", "2025-07-31", 235, 4925),
])
def test_economic_partitions(xlk, name, start, end, months, days):
    m, d = xlk[name + "_returns"], xlk[name + "_returns_daily"]
    assert m.shape == (months, 44) and d.shape == (days, 44)
    assert d.index[0] == pd.Timestamp(start) and d.index[-1] == pd.Timestamp(end)
    assert m.columns.equals(d.columns)
    assert d.index.to_period("M").unique().equals(m.index.to_period("M"))
    for suffix in ["", "_daily"]:
        r = xlk[name + "_returns" + suffix]
        f = xlk[name + "_factors" + suffix]
        assert f.index.equals(r.index)
        pd.testing.assert_frame_equal(xlk[name + "_excess_returns" + suffix], r.sub(f.RF, axis=0))


def test_preserve_and_export(xlk, tmp_path):
    target = tmp_path / "experiment"
    split.save_splits(xlk, target, "XLK", "20251029")
    meta = json.loads((target / "metadata.json").read_text())
    assert meta["frames"]["validation_returns_daily"]["rows"] == 252
    before = (target / "train_returns.pkl").read_bytes()
    with pytest.raises(FileExistsError):
        split.save_splits(xlk, target, "XLK", "20251029")
    assert (target / "train_returns.pkl").read_bytes() == before


def test_freezer_and_loader(tmp_path):
    r, f = split.load_snapshot(split.DATA, "SP100", "20251106", "monthly")
    args = (r, f, "SP100", "2000-01-01", "2025-08-31", "monthly", tmp_path)
    folder = save_mvo_data(*args)
    with pytest.raises(FileExistsError):
        save_mvo_data(*args)
    vintage = folder.name.split("_")[-1]
    pd.testing.assert_frame_equal(split.load_snapshot(tmp_path, "SP100", vintage, "monthly")[1], f)
    with pytest.raises(ValueError):
        trim_and_align_data(r, f.drop(columns="Momentum").drop(f.index[20]),
                            f[["Momentum"]], r.index[0], r.index[-1])
    f.to_pickle(folder / "fama_french_factors.pkl")
    with pytest.raises(ValueError):
        split.load_snapshot(tmp_path, "SP100", vintage, "monthly")
    with pytest.raises(FileNotFoundError):
        split.load_snapshot(tmp_path, "SP100", "19000101", "monthly")


@pytest.mark.parametrize("fault", ["gap", "reorder", "duplicate", "columns", "missing_day",
                                    "missing_month", "overlap", "empty", "nan", "short"])
def test_bad_splits(xlk, fault):
    r, f, d, df = [xlk["full_history_" + k].copy() for k in
                   ("returns", "factors", "returns_daily", "factors_daily")]
    opts = {}
    if fault == "gap":
        r, f = r.drop(r.index[2]), f.drop(f.index[2])
    elif fault == "reorder":
        f = f.iloc[::-1]
    elif fault == "duplicate":
        d = pd.concat([d, d.tail(1)])
    elif fault == "columns":
        d = d.iloc[:, :-1]
    elif fault == "missing_day":
        df = df.iloc[1:]
    elif fault == "missing_month":
        d, df = d.loc["2000-02":], df.loc["2000-02":]
    elif fault == "overlap":
        opts["val_end"] = 50
    elif fault == "empty":
        opts["val_end"] = len(r)
    elif fault == "short":
        opts["train_end"] = 59
    else:
        r.iloc[-1, 0] = np.nan
    with pytest.raises(ValueError):
        split.partition((r, f), (d, df), **opts)


def test_cli_boundaries(monkeypatch, tmp_path):
    args = ["split", "--universe", "XLK", "--snapshot", "20251029",
            "--output-dir", str(tmp_path / "out"), "--validation-months", "10"]
    monkeypatch.setattr(sys, "argv", args + ["--oos-start", "55"])
    with pytest.raises(SystemExit):
        split.main()
    monkeypatch.setattr(sys, "argv", args)
    split.main()
    assert len(pd.read_pickle(tmp_path / "out/validation_returns.pkl")) == 10


@pytest.fixture(scope="module")
def sp():
    r, f = split.load_snapshot(split.DATA, "SP100", "20251106", "monthly")
    er, f = prepare_panel(r, f)
    assert er.shape == (308, 81) and "OEF" not in er
    assert er.iloc[0].isna().all()
    return er, f, list(f.drop(columns="RF"))


@pytest.mark.parametrize("asset", ["AAPL", "ISRG", "MET", "MSFT"])
def test_trailing_and_holdout(sp, asset):
    er, f, names = sp
    y = er[asset].dropna()
    x = f.loc[y.index]
    design = np.column_stack([np.ones(len(y)), x[names]])
    beta, risk = rolling_regression(asset, y.iloc[:-12], x.iloc[:-12], names,
                                    ModelType.OLS, RegressionConfig(fit_intercept=True))
    assert beta.index.equals(y.index[59:-12])
    for j in (0, len(beta)//2, len(beta)-1):
        rows = slice(j, j+60)
        ref = np.linalg.lstsq(design[rows], y.iloc[rows], rcond=None)[0]
        np.testing.assert_allclose(beta.iloc[j], ref, atol=1e-12)
        assert risk.iloc[j] == pytest.approx(np.std(y.iloc[rows] - design[rows] @ ref, ddof=1))
    path, metrics = evaluate_asset(asset, y, x, names, y.index[-12])
    assert path.fit_through.to_list() == list(y.index[-13:-1])
    for label in ["frozen", "rolling"]:
        estimates = []
        for j in range(len(y)-12, len(y)):
            rows = slice(None, -12) if label == "frozen" else slice(j-60, j)
            estimates.append(design[j] @ np.linalg.lstsq(design[rows], y.iloc[rows], rcond=None)[0])
        np.testing.assert_allclose(estimates, path[label], atol=1e-12)
        err = path.actual.values - estimates
        assert metrics.loc[label, "RMSE"] == pytest.approx(np.mean(err**2)**0.5)
        assert metrics.loc[label, "MAE"] == pytest.approx(np.abs(err).mean())
        assert metrics.loc[label, "OOS_R2"] == pytest.approx(1 - (err @ err) / (12*path.actual.var(ddof=0)))


def test_no_future_information(sp):
    er, f, names = sp
    y = er.AAPL.dropna()
    x = f.loc[y.index]
    def explain(y, x):
        return evaluate_asset("AAPL", y, x, names, y.index[-12])[0]
    original = explain(y, x)
    changed = y.copy()
    changed.iloc[-6] += 1
    result = explain(changed, x)
    np.testing.assert_allclose(original.frozen, result.frozen)
    np.testing.assert_allclose(original["rolling"].iloc[:7], result["rolling"].iloc[:7])
    assert not np.isclose(original["rolling"].iloc[7], result["rolling"].iloc[7])
    future = x.copy()
    future.iloc[-4:] += 5
    pd.testing.assert_frame_equal(original.iloc[:-4], explain(y, future).iloc[:-4])


@pytest.mark.parametrize("fault", ["singular", "short", "gap", "zero"])
def test_ineligible_windows(sp, fault):
    er, f, names = sp
    y = er.AAPL.iloc[1:61]
    x = f.loc[y.index].copy()
    if fault == "singular":
        x["Momentum"] = x.SMB
    if fault == "gap":
        x = x.drop(x.index[4])
    with pytest.raises(ValueError):
        rolling_regression("AAPL", y, x, names, ModelType.OLS, RegressionConfig(fit_intercept=True),
                           {"zero": 0, "short": 61}.get(fault, 60))


def test_eligibility_uses_only_fold_history():
    raw = pd.DataFrame({"A": [0, 1, 0, 4, 3], "B": [0, 0, 0, 1, 1]})
    def screen():
        return [(i.tolist(), j.tolist()) for i, j in tuning.fold_groups(raw, np.arange(3), False)]
    assert screen() == [([1, 2], [0])]
    raw.iloc[3:] = 0
    assert screen() == [([1, 2], [0])]


@pytest.mark.parametrize("historical", [True, False])
def test_equal_weight_fold_scores(xlk, historical):
    raw = xlk["train_returns"]
    x, y = xlk["train_factors"], xlk["train_excess_returns"]
    cv = CVParams()
    cv.ridge.update(n_lambda=3, n_folds=5)
    model = RegressionModel(ModelType.RIDGE, config=RegressionConfig(fit_intercept=True))
    result = tuning.cross_validate_model(model, x, y, cv, raw, historical=historical)
    for key, value in result["error_grid"].items():
        loss = []
        for i, j in TimeSeriesSplit(5).split(x):
            assert i[-1] < j[0]
            predictions = []
            for symbol in y:
                first = 0 if historical else np.flatnonzero(raw[symbol].iloc[i])[0]
                obs = i[first:]
                fit = Ridge(alpha=float(key)).fit(x.iloc[obs], y[symbol].iloc[obs])
                predictions.append(np.mean((fit.predict(x.iloc[j])-y[symbol].iloc[j])**2))
            loss.append(np.mean(predictions))
        assert value == pytest.approx(np.mean(loss))


def test_historical_grid(xlk):
    path = split.DATA / "XLK_hyperparams_2000-01-31_2004-12-31.json"
    original = path.read_bytes()
    saved = json.loads(original)
    result = tuning.tune_all_models(xlk, historical=True)
    for name, size in [("ridge", 50), ("lasso", 50), ("elastic_net", 500)]:
        assert result[name]["best_params"] == pytest.approx(saved[name]["best_params"], rel=1e-10)
        grid = result[name]["error_grid"]
        assert len(grid) == len(saved[name]["error_grid"]) == size
        for key, score in saved[name]["error_grid"].items():
            normalized = str(ast.literal_eval(key.replace("np.float64", "")))
            tolerance = 8e-6 if name == "elastic_net" else 1e-12
            assert abs(grid[normalized] - score) < tolerance
        assert min(grid.values()) == pytest.approx(min(saved[name]["error_grid"].values()), abs=1e-12)
    assert path.read_bytes() == original


def test_failed_tuning_has_no_output(monkeypatch, tmp_path):
    target = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["tune", "--output-dir", str(target)])
    def fail(*args, **kwargs):
        raise RuntimeError("failed fit")
    monkeypatch.setattr(tuning, "cross_validate_model", fail)
    with pytest.raises(RuntimeError, match="failed fit"):
        tuning.main()
    assert not target.exists()
    target.mkdir()
    with pytest.raises(SystemExit):
        tuning.main()


def test_snapshot_isolation_and_future_screen():
    frames = split.split_snapshot("SP100", "20251106", benchmark="OEF")
    assert frames["train_returns"].shape == (60, 81)
    assert "OEF" not in frames["train_returns_daily"]
    monthly, daily = [split.load_snapshot(split.DATA, "SP100", "20251106", freq)
                      for freq in ("monthly", "daily")]
    monthly[0].iloc[60:] += 0.1
    monthly[1].iloc[60:] -= 0.1
    altered = split.partition(monthly, daily, benchmark="OEF")
    for name in frames:
        if name.startswith("train_"):
            pd.testing.assert_frame_equal(frames[name], altered[name])


def test_no_active_fold_borrowing(xlk):
    raw = xlk["train_returns"].copy()
    rows = np.arange(10)
    baseline = tuning.fold_groups(raw, rows, False)
    raw.iloc[10:] = 0
    for (dates, assets), (new_dates, new_assets) in zip(
            baseline, tuning.fold_groups(raw, rows, False), strict=True):
        np.testing.assert_array_equal(dates, new_dates)
        np.testing.assert_array_equal(assets, new_assets)
    assert any(list(dates) == [5, 6, 7, 8, 9] for dates, _ in baseline)
