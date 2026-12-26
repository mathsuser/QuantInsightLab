"""AI-generated Q06 regression tests for the two existing MVO engines."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.portfolio import MVO, core, mean_var_utils as original
from src.strategy.buy_and_hold.static_buy_and_hold import run_static_backtest_v1

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/mvo_data/index_etfs_monthly_20251108'
ENGINES = [original, MVO]


@pytest.fixture(scope="module")
def sample():
    returns, factors = [pd.read_csv(DATA / name, index_col='Date', parse_dates=True)
                        for name in ('returns.csv', 'factors.csv')]
    assert returns.index.equals(factors.index)
    return returns, factors


@pytest.mark.parametrize("engine", ENGINES)
def test_analytical_weights(engine):
    mu = np.array([.04, .10])
    cov = np.diag([.01, .04])
    np.testing.assert_allclose(engine.gmv(cov), [.8, .2], atol=1e-6)
    np.testing.assert_allclose(engine.minimize_vol(.08, mu, cov), [1/3, 2/3], atol=1e-8)
    tangency = np.linalg.solve(cov, mu - .01)
    tangency /= tangency.sum()
    np.testing.assert_allclose(engine.msr(.01, mu, cov), tangency, atol=2e-6)
    np.testing.assert_allclose(engine.msr_timevarying_rf(mu-.01, cov), tangency, atol=2e-6)
    np.testing.assert_allclose(engine.minimize_vol(.04, np.full(2, .04), cov), [.8, .2], atol=1e-6)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("cov", [np.zeros((2, 2)), np.ones((2, 3)), [[1, 2], [2, 1]],
                                 [[1, 0], [1, 1]], [[np.nan, 0], [0, 1]]])
def test_invalid_covariance(engine, cov):
    with pytest.raises(ValueError):
        engine.gmv(np.asarray(cov))


@pytest.mark.parametrize("engine", ENGINES)
def test_infeasible_and_misaligned(engine, sample):
    r = sample[0].loc['2007-12':'2022']
    m, c = r.mean()*12, r.cov()*12
    with pytest.raises(ValueError):
        engine.minimize_vol(.20, m, c)
    with pytest.raises(ValueError):
        engine.msr(.01, m.iloc[::-1], c)
    with pytest.raises(ValueError):
        engine.msr(np.nan, m, c)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("success,w", [(False, [.5, .5]), (True, [.3, .3]),
                                       (True, [-.2, 1.2]), (True, [.5, .5])])
def test_solver_status_budget_bounds_target(engine, monkeypatch, success, w):
    result = SimpleNamespace(success=success, x=np.array(w), fun=1., message='test')
    monkeypatch.setattr(engine, 'minimize', lambda *args, **kwargs: result)
    with pytest.raises(RuntimeError):
        engine.minimize_vol(.08, np.array([.04, .1]), np.eye(2))


@pytest.mark.parametrize("start,end,benchmark", [
    ('2007-12', '2022', .0413777100551), ('2007-12', '2020', .0362616436962),
    ('2014-11', '2024', .0466580640667)])
def test_historical_optima(sample, start, end, benchmark):
    r = sample[0].loc[start:end]
    m, c = r.mean()*12, r.cov()*12
    rf = sample[1].RF.loc[r.index].mean()*12
    for engine in ENGINES:
        w = engine.gmv(c)
        variance = w @ c @ w
        assert np.sqrt(variance) == pytest.approx(benchmark, abs=1e-8)
        # No transfer toward any individual asset can lower variance at the minimum.
        assert (c.values @ w >= variance - 1e-7).all()
        if start == '2014-11':
            assert w[0] == pytest.approx(.68768238, abs=1e-5)
    for name, args in [('minimize_vol', (.08, m, c)), ('msr', (rf, m, c)),
                       ('msr_timevarying_rf', (m-rf, c))]:
        a, b = [getattr(engine, name)(*args) for engine in ENGINES]
        np.testing.assert_allclose(a, b, atol=1e-5)
    erc = MVO.erc(c)
    shares = erc * (c.values @ erc) / (erc @ c @ erc)
    np.testing.assert_allclose(shares, 1/9, atol=.0001)


def test_full_boundary_and_efficient_branch(sample):
    import matplotlib.pyplot as plt
    r = sample[0].loc['2007-12':'2020']
    m, c = r.mean()*12, r.cov()*12
    for engine in ENGINES:
        w = np.array(engine.optimal_weights(100, m, c))
        np.testing.assert_allclose(w.sum(axis=1), 1, atol=1e-8, rtol=0)
        assert w.min() >= -1e-8
        np.testing.assert_allclose(w @ m.values, np.linspace(m.min(), m.max(), 100), atol=1e-8, rtol=0)
    original.plot_ef(25, m, c)
    top, bottom = plt.gca().lines
    turning = original.gmv(c) @ m
    assert top.get_ydata().min() == pytest.approx(turning)
    assert bottom.get_ydata().max() == pytest.approx(turning)
    plt.close()


def test_drifting_sleeves():
    r = pd.DataFrame({'A': [1., 0.], 'B': [0., 1.]}, index=pd.date_range('2020-01-31', periods=2, freq='ME'))
    w = np.array([.5, .5])
    result = original.buy_and_hold(r, w, *r.index, return_all=True)
    assert result['Final Wealth'] == 2.0  # Monthly rebalancing would give 2.25
    np.testing.assert_allclose(result['Final Weights'], w)
    summary, paths = original.run_scenarios(r, [('A/B', w, *r.index)])
    assert summary.iloc[0]['Final Wealth'] == paths['A/B'].iloc[-1] == 2.0


@pytest.mark.parametrize("strategy,expected", [('target', 141.98), ('msr', 110.41),
                                               ('gmv', 99.39), ('ew', 129.31)])
def test_investment(sample, strategy, expected):
    r, factors = sample
    history, m, c = original.calibrate_params(r, '2007-12-31', '2020-12-31')
    future = r.loc['2021-01':'2025-08']
    assert len(history) == 157 and len(future) == 56 and history.index.max() < future.index.min()
    rf = factors.RF.loc[history.index].mean()*12
    w = {'target': original.minimize_vol(.08, m, c), 'msr': original.msr(rf, m, c),
         'gmv': original.gmv(c), 'ew': np.ones(9)/9}[strategy]
    dates = future.index[0], future.index[-1]
    result = original.buy_and_hold(future, w, *dates, return_all=True)
    reference = run_static_backtest_v1(df=future, weights=pd.Series(w, index=r.columns),
                                          start_date=dates[0], end_date=dates[1], strategy='basic',
                                          track_weights=True, periods_per_year=12)
    # Q03 includes the opening account value. Q06 returns month-end observations.
    assert reference['Wealth Path'].iloc[0] == 1
    assert reference['Wealth Path'].index[1:].equals(future.index)
    np.testing.assert_allclose(result['Wealth Path'], reference['Wealth Path'].loc[future.index], atol=1e-10)
    np.testing.assert_allclose(result['Final Weights'], reference['Weights'].iloc[-1], atol=1e-10)
    assert result['Final Wealth']*100 == pytest.approx(expected, abs=.005)
    assert result['CAGR'] == pytest.approx((expected/100)**(12/56)-1, abs=.00002)


def test_scenario_inputs_and_statistics(sample):
    cells = json.loads((ROOT/'notebooks/portfolio/MVO_walkthrough.ipynb').read_text())['cells']
    env = dict(rets_monthly=sample[0], factors_monthly=sample[1], pd=pd, np=np,
               portfolio_vol=core.portfolio_vol, calibrate_params=original.calibrate_params,
               minimize_vol=original.minimize_vol, msr=original.msr, gmv=original.gmv)
    # Evaluate the notebook function without any baseline portfolio statistics in scope.
    exec(''.join(cells[36]['source']), env)
    for drop in [None, 'GSG']:
        metrics, weights = env['get_weights_summary']('2014-11-30', '2024-12-31', asset_to_drop=drop)
        r = sample[0].loc['2014-11':'2024', weights.index] @ weights
        ret, vol = r.mean()*12, r.std()*np.sqrt(12)
        rf = sample[1].RF.loc[r.index].mean()*12
        np.testing.assert_allclose(metrics.values, [ret, vol, (ret-rf)/vol], atol=1e-10)
        assert len(weights) == (8 if drop else 9)


def test_full_precision_summary(sample):
    r, factors = sample
    windows = pd.DataFrame([{'Start Date': '2007-12-31', 'End Date': '2020-12-31'}])
    inputs = original.calculate_inputs(r, windows)
    rf = factors.RF.loc['2007-12':'2020'].mean()*12
    stats, weights = original.apply_mean_var(rf, inputs)
    portfolio = r.loc['2007-12':'2020'] @ weights.iloc[0]
    ret, vol = portfolio.mean()*12, portfolio.std()*np.sqrt(12)
    assert abs(weights.iloc[0].sum()-1) < 1e-8
    np.testing.assert_allclose(stats.iloc[0], [ret, vol, (ret-rf)/vol], atol=1e-12, rtol=0)


def test_missing_month(sample):
    r = sample[0].iloc[[0, 2]]
    with pytest.raises(ValueError):
        original.buy_and_hold(r, np.ones(9)/9, *r.index)
