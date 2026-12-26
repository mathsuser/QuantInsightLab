"""AI-generated Q11 checks using independent accounting fixtures and the Q08 snapshot."""
import numpy as np
import pandas as pd
import pytest
from joblib import parallel_backend

from scripts.MVO.data_split import DATA, load_snapshot
from src.portfolio import weights_schemes as rules
from src.portfolio.RollingBacktester import RollingBacktester
from src.portfolio.core import compute_enc, compute_enbc


def panel(n=13):
    rng = np.random.default_rng(1101)
    dates = pd.date_range("2010-01-31", periods=12+n, freq="ME")
    factors = pd.DataFrame(rng.normal(0, .03, (len(dates), 2)), index=dates, columns=["SMB", "Mkt-RF"])
    r = pd.DataFrame(rng.normal(0, .01, factors.shape), index=dates, columns=["A", "B"])
    return r.add(factors["Mkt-RF"], axis=0), factors


def engine(r, f=None, step=1, estimator="Sample", **kwargs):
    return RollingBacktester(r, f, ["SMB", "Mkt-RF"] if f is not None else [],
                             estimator, 12, step, r.index[12], **kwargs)


def run(bt):
    bt.run_backtest()
    return bt.get_results()


@pytest.mark.parametrize("step", [1, 3, 6, 12])
def test_schedule_and_holdings(step):
    r, _ = panel(25)
    out = run(engine(r, step=step, weight_scheme=rules.weight_equal))
    end = 12 + 25//step * step
    assert out.meta["excluded_dates"] == list(r.index[end:])
    assert out.weights.index.equals(r.index[12:end:step])
    assert out.returns.index.equals(r.index[11+step:end:step])
    assert out.monthly_returns.index.equals(r.index[12:end])
    # Track dollar amounts rather than portfolio returns.
    dollars = np.zeros(2)
    wealth, value = [], 100.
    for i in range(12, end):
        if (i-12) % step == 0:
            expected = np.abs(dollars/value - .5).sum()/2
            if i > 12:
                assert out.turnover.loc[r.index[i]] == pytest.approx(expected)
            dollars[:] = value/2
        dollars *= 1 + r.iloc[i].to_numpy()
        value = dollars.sum()
        wealth.append(value)
    np.testing.assert_allclose(100*out.wealth, wealth)
    np.testing.assert_allclose((1+out.returns).cumprod(), out.wealth.iloc[step-1::step])
    assert out.realised_vol == pytest.approx(np.std(out.monthly_returns, ddof=1))
    if step == 1:
        assert out.vol.isna().all()
    else:
        assert out.vol.iloc[0] == pytest.approx(out.monthly_returns.iloc[:step].std())


def test_overlapping_blocks_and_drift():
    r, _ = panel(6)
    r.iloc[12:] = .1
    q = run(engine(r, step=3, weight_scheme=rules.weight_equal))
    assert len(q.returns) == 2
    assert q.wealth.iloc[-1] == pytest.approx(1.1**6)
    r.iloc[12:] = 0.
    r.iloc[12:14, 0] = .2
    q = run(engine(r, step=2, weight_scheme=rules.weight_equal))
    assert q.wealth.iloc[-1] == pytest.approx(1.22)
    assert q.turnover.iloc[1] == pytest.approx(72/122 - .5)
    assert r.index[13] not in q.turnover.index


def test_future_inputs_and_repeat():
    r, f = panel(8)
    bt = engine(r, f, 2, "OLS")
    with parallel_backend("threading", n_jobs=1):
        before = run(bt)
        repeat = run(bt)
        pd.testing.assert_series_equal(before.turnover, repeat.turnover)
        assert np.isnan(repeat.turnover.iloc[0])
        r.iloc[14:] += .25
        f.iloc[14:] *= -1
        after = run(bt)
    pd.testing.assert_frame_equal(before.weights.iloc[:2], after.weights.iloc[:2])
    pd.testing.assert_series_equal(before.turnover.iloc[:2], after.turnover.iloc[:2])
    pd.testing.assert_series_equal(before.monthly_returns.iloc[:2], after.monthly_returns.iloc[:2])
    assert before.wealth.iloc[2] != after.wealth.iloc[2]


def test_total_return_inputs():
    r, _ = panel(4)
    total = r.copy()
    total.iloc[12:] = [.2, 0.]
    z = run(engine(r, investment_returns=total.iloc[::-1, ::-1], weight_scheme=rules.weight_equal))
    np.testing.assert_allclose(z.monthly_returns, .1)
    np.testing.assert_allclose(z.turnover.iloc[1:], 60/110 - .5)


def test_coverage_change():
    r, _ = panel(2)
    cov = {date: pd.DataFrame([[.01]], index=[a], columns=[a]) for date, a in zip(r.index[12:], r)}
    out = run(engine(r, covariance_dict=cov, weight_scheme=rules.weight_equal))
    assert out.turnover.iloc[1] == pytest.approx(1.)
    np.testing.assert_equal(out.weights.values, np.eye(2))


def test_covariance_availability():
    r, _ = panel(2)
    first = r.index[12]
    matrix = r.iloc[:12].cov()
    supplied = {first: matrix}
    with pytest.raises(ValueError, match="No supplied"):
        run(engine(r, covariance_dict=supplied))
    matrix.attrs["as_of"] = first
    with pytest.raises(ValueError, match="unavailable"):
        run(engine(r, covariance_dict=supplied, covariance_fallback=True))
    matrix.attrs["as_of"] = r.index[11]
    z = run(engine(r, covariance_dict=supplied, covariance_fallback=True))
    assert [v[0] for v in z.meta["sources"].values()] == ["supplied", "estimated"]


def test_cap_timing_and_bounds():
    r, _ = panel(2)
    cap = pd.DataFrame([[.4, .6], [.1, .9], [.75, .25], [.8, .2]],
                       index=r.index[[0, 11, 12, 13]], columns=r.columns)
    kwargs = {"cap_weights": cap}
    z = run(engine(r, weight_scheme=rules.weight_cap, weight_scheme_kwargs=kwargs))
    np.testing.assert_allclose(z.weights, [[.1, .9], [.75, .25]])
    kwargs["max_cw_mult"] = 2
    z = run(engine(r, weight_scheme=rules.weight_ew, weight_scheme_kwargs=kwargs))
    np.testing.assert_allclose(z.weights, [[.2, .8], [.5, .5]])
    with pytest.raises(ValueError):
        rules.weight_ew(r, cap, max_cw_mult=.9)
    with pytest.raises(ValueError):
        rules.weight_cap(r.iloc[:12], cap, rebalance_date=r.index[-1])
    with pytest.raises(ValueError):
        rules.weight_cap(r, cap, microcap_threshold=.95)
    np.testing.assert_allclose(rules.weight_cap(r, cap, microcap_threshold=.3), [1, 0])


def test_beta_parity():
    r, _ = panel(2)
    b = pd.DataFrame([[-1., 1.], [1., 2.]], columns=r.columns, index=r.index[11:13])
    z = run(engine(r, weight_scheme=rules.weight_beta_parity, weight_scheme_kwargs={"betas": b}))
    np.testing.assert_allclose(z.weights, [[0, 1], [2/3, 1/3]])
    with pytest.raises(ValueError):
        rules.weight_beta_parity(np.array([0, -1]))


@pytest.mark.parametrize("scheme,expected", [(rules.weight_inverse_vol, 2/3),
                                              (rules.weight_inverse_variance, .8)])
def test_covariance_drives_rule(scheme, expected):
    r, _ = panel(1)
    cov = pd.DataFrame(np.diag([4., 1.]), index=["B", "A"], columns=["B", "A"])
    z = run(engine(r, covariance_dict={r.index[-1]: cov}, weight_scheme=scheme))
    assert z.weights.A.iloc[0] == pytest.approx(expected)


@pytest.mark.parametrize("strategy,expected", [("gmv", .8), ("equal_risk_contributions", 2/3),
                                              ("diversification_ratio", 2/3), ("beta_risk_ratio", 2/3)])
def test_objectives(strategy, expected):
    r, f = panel(1)
    r["A"], r["B"] = f["Mkt-RF"], 2*f["Mkt-RF"]
    cov = pd.DataFrame(np.diag([1., 4.]), index=r.columns, columns=r.columns)
    z = run(engine(r, f, aprior=strategy, covariance_dict={r.index[-1]: cov}))
    assert z.weights.A.iloc[0] == pytest.approx(expected, abs=1e-5)


def test_diagnostics():
    r, _ = panel(1)
    cov = pd.DataFrame(np.diag([.01, .04]), index=r.columns, columns=r.columns)
    z = run(engine(r, weight_scheme=rules.weight_equal, covariance_dict={r.index[-1]: cov}))
    assert z.enc.iloc[0] == pytest.approx(2)
    assert z.enbc.iloc[0] == pytest.approx(1/(.2**2+.8**2))
    assert z.ex_ante_vol.iloc[0] == pytest.approx(np.sqrt(.0125))
    assert np.isnan(compute_enbc(z.weights.iloc[0], cov*0))
    assert compute_enc(pd.Series([1., 0.])) == 1


@pytest.mark.parametrize("name", ["Sample", "OLS", "Ridge", "LASSO", "ElasticNet", "Ridge_CV",
                                 "LASSO_CV", "ElasticNet_CV", "PCA", "Scaled_Identity",
                                 "Constant_Correlation", "Shrinkage"])
def test_estimator_paths(name):
    r, f = panel(1)
    with parallel_backend("threading", n_jobs=1):
        z = run(engine(r, f.iloc[::-1], estimator=name, n_components=1))
    w = z.weights.iloc[0]
    assert np.isclose(w.sum(), 1) and (w >= 0).all()
    assert z.returns.iloc[0] == pytest.approx(w @ r.iloc[-1])
    cov = z.covariances[r.index[-1]].values
    assert np.linalg.eigvalsh(cov).min() >= -1e-12
    if name == "OLS":
        ref = np.linalg.lstsq(f.iloc[:-1], r.iloc[:-1], rcond=None)[0].T
        np.testing.assert_allclose(z.betas[r.index[-1]], ref, atol=1e-10)


@pytest.mark.parametrize("fault", ["gap", "duplicate", "short", "step", "nan", "factors",
                                    "negative", "empty_cov", "missing_asset", "loss"])
def test_fail_closed(fault):
    r, f = panel(4)
    bt = engine(r, f)
    if fault == "gap":
        bt.MVO_er = r.drop(r.index[3])
    elif fault == "duplicate":
        bt.MVO_er = pd.concat([r, r.tail(1)])
    elif fault == "short":
        bt.rolling_window = 13
    elif fault == "step":
        bt.step_size = 0
    elif fault == "nan":
        r.iloc[-1, 0] = np.nan
    elif fault == "factors":
        bt.factors_monthly = f.iloc[1:]
    elif fault == "negative":
        bt.weight_scheme = lambda x: pd.Series([-1., 2.], index=x.columns)
    elif fault == "empty_cov":
        bt.covariance_dict = {r.index[12]: pd.DataFrame()}
    elif fault == "missing_asset":
        bt.investment_returns = r[["A"]]
    elif fault == "loss":
        r.iloc[-1] = -1.
    with pytest.raises(ValueError):
        bt.run_backtest()
    assert bt.get_results().weights.empty


def test_q08_reference():
    r, f = load_snapshot(DATA, "XLK", "20251029", "monthly")
    r = r.loc[:, r.iloc[:12].ne(0).any()].iloc[72:]
    excess = r.sub(f.loc[r.index, "RF"], axis=0)
    z = run(RollingBacktester(excess, f, [], "Sample", 96, 1, "2017-07-31",
                              investment_returns=r))
    assert z.weights.shape == (97, 44)
    observations = r.loc[z.weights.index]
    monthly = (observations*z.weights).sum(axis=1)
    drift = (1+observations)*z.weights
    drift = drift.div(drift.sum(axis=1), axis=0)
    np.testing.assert_allclose(z.monthly_returns, monthly, atol=1e-12)
    np.testing.assert_allclose(z.turnover.iloc[1:], (z.weights-drift.shift()).abs().sum(axis=1).iloc[1:]/2)
    np.testing.assert_allclose([z.wealth.iloc[-1], np.sqrt(12)*z.realised_vol, z.turnover.mean()],
                               [3.65758559, .18284589, .06603331], atol=1e-6)


def test_risk_labels_and_cap_exclusions():
    r, _ = panel(2)
    cov = pd.DataFrame([[1., 0], [0, 4.]], index=r.columns, columns=r.columns)
    np.testing.assert_allclose(rules.weight_inverse_vol(r, cov.iloc[::-1]), [2/3, 1/3])
    with pytest.raises(ValueError):
        rules.weight_inverse_variance(r, cov.rename(index={"B": "C"}))
    cap = pd.DataFrame([[.1, .9]], index=r.index[-1:], columns=r.columns)
    np.testing.assert_allclose(rules.weight_ew(r, cap, microcap_threshold=.2), [0., 1.])


def test_unavailable_factors_and_ignored_tail():
    r, f = panel(5)
    # Only dates up to the last calibration are needed for beta estimation.
    bt = engine(r, f.iloc[:14], step=2, aprior="beta_risk_ratio")
    before = run(bt)
    r.iloc[-1] = np.nan
    after = run(bt)
    pd.testing.assert_series_equal(before.wealth, after.wealth)
    assert after.meta["excluded_dates"] == [r.index[-1]]
