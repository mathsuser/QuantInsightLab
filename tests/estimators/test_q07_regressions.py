"""AI-generated regression checks for the existing Q07 objectives and S&P 100 study."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import nnls, root

from src.estimators.AgnosticOptimizer import AgnosticOptimizer
from src.estimators.CovarianceEstimator import CovarianceEstimator
from src.portfolio import MVO, mean_var_utils
from src.portfolio.core import risk_contribution
from src.portfolio.weights_schemes import weight_equal
from src.strategy.buy_and_hold.static_buy_and_hold import run_static_backtest_v1

METHODS = ['global_min_variance', 'maximize_diversification_ratio',
           'maximize_beta_risk_ratio', 'equal_risk_contributions']


@pytest.fixture(scope='module')
def study():
    folder = Path(__file__).resolve().parents[2] / 'data/mvo_data/SP100_monthly_20251106'
    r, f = [pd.read_csv(folder / name, index_col='Date', parse_dates=True)
            for name in ('returns.csv', 'factors.csv')]
    assert r.index.equals(f.index)
    assert r.index.equals(pd.date_range('2000-01-31', '2025-08-31', freq='ME'))
    r = r.drop(columns='OEF')
    r = r.loc[:, r.iloc[:12].ne(0).any()]
    assert r.shape == (308, 81) and r.iloc[0].eq(0).all()
    excess = r.sub(f.RF, axis=0)
    train = excess.iloc[:-24]
    assert len(train) == 284 and train.index.max() < r.index[-24]
    cov = CovarianceEstimator(train.values).sample_covariance()
    np.testing.assert_allclose(cov, train.cov())
    assert np.linalg.matrix_rank(cov) == 81
    opt = AgnosticOptimizer(cov, returns_df=train, factors_df=f.iloc[:-24], market_factor_name='Mkt-RF')
    portfolios = [getattr(opt, method)() for method in METHODS] + [weight_equal(train)]
    return r, f, excess, opt, portfolios


@pytest.mark.parametrize('method', METHODS)
def test_precision_and_scale(method):
    c = np.diag([.03, .08, .15, .24]) + .01
    def solve(scale):
        opt = AgnosticOptimizer(c*scale, betas=[1, .8, 1.2, 1.1])
        return getattr(opt, method)()
    w = solve(1)
    assert abs(w.sum()-1) <= 1e-8 and min(w) >= -1e-8
    np.testing.assert_allclose(w, solve(12), atol=1e-6)


@pytest.mark.parametrize('kwargs', [
    dict(max_weight=.30), dict(min_weight=.4), dict(min_weight=-1),
    dict(volatilities=[1, 0, 1]), dict(betas=[1, 1]), dict(betas=[1, np.nan, 1])])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        AgnosticOptimizer(np.eye(3), **kwargs)


@pytest.mark.parametrize('c', [np.eye(2, 3), [[1, 2], [2, 1]], [[1, 1], [0, 1]],
                               np.diag([0, 1]), np.diag([np.inf, 1])])
def test_invalid_covariance(c):
    with pytest.raises(ValueError):
        AgnosticOptimizer(c)


@pytest.mark.parametrize('success,w', [(False, [.5, .5]), (True, [.3, .4]), (True, [1.1, -.1])])
def test_reject_solver_failure(success, w):
    result = SimpleNamespace(success=success, message='test', x=np.array(w), fun=.1)
    with patch('src.estimators.AgnosticOptimizer.minimize', return_value=result):
        with pytest.raises(RuntimeError):
            AgnosticOptimizer(np.eye(2)).global_min_variance()


def test_constrained_risk_parity():
    c = np.diag([.01, .04, .09])
    np.testing.assert_allclose(AgnosticOptimizer(c).equal_risk_contributions(),
                               np.array([6, 3, 2])/11, atol=1e-6)
    with pytest.warns(RuntimeWarning, match='Approximate risk parity'):
        w = AgnosticOptimizer(c, min_weight=.1, max_weight=.4).equal_risk_contributions()
    assert w.min() >= .1-1e-8 and w.max() <= .4+1e-8
    assert abs(w.sum()-1) < 1e-8


def test_labelled_inputs():
    returns = pd.DataFrame({'A': [1, 2], 'B': [2, 3]})
    cov = returns.cov()
    with pytest.raises(ValueError):
        AgnosticOptimizer(cov, returns_df=returns[['B', 'A']])
    opt = AgnosticOptimizer(cov, betas=pd.Series({'B': .4, 'A': .8}))
    np.testing.assert_allclose(opt.betas, [.8, .4])


@pytest.mark.parametrize('market', [[1, 1, 1], [1, 2], [1, 2, np.nan]])
def test_invalid_market(market):
    opt = AgnosticOptimizer(np.eye(1), factors_df=pd.DataFrame({'M': market}),
                            market_factor_name='M', returns_df=pd.DataFrame({'A': [1, 2, 3]}))
    with pytest.raises(ValueError):
        opt.maximize_beta_risk_ratio()


def test_market_alignment(study):
    _, f, e, opt, _ = study
    train = e.iloc[:-24]
    design = np.column_stack([np.ones(len(train)), f.loc[train.index, 'Mkt-RF']])
    expected = np.linalg.lstsq(design, train, rcond=None)[0][1]
    reversed_dates = AgnosticOptimizer(opt.Sigma, factors_df=f.iloc[::-1],
                                       market_factor_name='Mkt-RF', returns_df=train)
    for result in [opt.betas, reversed_dates.betas]:
        np.testing.assert_allclose(result, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize('i', [0, 1, 2])
def test_independent_ratio_solution(study, i):
    _, _, _, opt, weights = study
    c = opt.Sigma
    y = [np.ones(len(c)), np.sqrt(c.diagonal()), opt.betas][i]
    # Solve the equivalent nonnegative quadratic problem, then normalise.
    L = np.linalg.cholesky(c)
    z = nnls(L.T, np.linalg.solve(L, y))[0]
    w = weights[i].values
    np.testing.assert_allclose(w, z/z.sum(), atol=4e-6)
    if i == 0:
        for v in [w, MVO.gmv(c), mean_var_utils.gmv(c)]:
            assert np.sqrt(12*v@c@v) == pytest.approx(.101394845, abs=1e-8)
        assert weights[i]['SO'] == pytest.approx(.199772, abs=1e-5)
    else:
        assert (y@w)/np.sqrt(w@c@w) == pytest.approx([0, 2.386766, 21.254920][i], abs=1e-6)


def test_independent_risk_budget(study):
    _, _, _, opt, weights = study
    c = opt.Sigma
    solution = root(lambda z: z*(c@z)-1, np.ones(len(c))/np.sqrt(c.sum()/len(c)))
    assert solution.success and solution.x.min() > 0
    np.testing.assert_allclose(weights[3], solution.x/solution.x.sum(), atol=1e-6)
    np.testing.assert_allclose(risk_contribution(weights[3].values, c), 1/81, atol=1e-4)


@pytest.mark.parametrize('i,terminal', list(enumerate([141.12, 143.50, 142.63, 137.34, 143.46])))
def test_backtest_and_risk_windows(study, i, terminal):
    r, f, e, opt, portfolios = study
    t = r.iloc[-24:]
    w = portfolios[i]
    assert w.index.equals(t.columns) and abs(w.sum()-1) < 1e-8
    result = run_static_backtest_v1(df=t, weights=w, start_date=t.index.min(), end_date=t.index.max(),
                                    strategy='basic', rf_series=f.RF.iloc[-24:], return_summary=True,
                                    track_weights=True, periods_per_year=12)
    holdings = (1+t).cumprod()*w
    total = holdings.sum(axis=1)
    np.testing.assert_allclose(result['Wealth Path'].loc[t.index], total)
    final = holdings.iloc[-1]/total.iloc[-1]
    np.testing.assert_allclose(result['Weights'].iloc[-1], final)
    assert total.iloc[-1]*100 == pytest.approx(terminal, abs=.005)
    assert result['Summary']['Annualized Return'].iloc[0] == pytest.approx(total.iloc[-1]**.5-1, abs=.000051)
    for window, allocation in [(e.iloc[:-24], w), (e.iloc[24:], final)]:
        # Direct time-series covariances with the portfolio give the same risk shares.
        portfolio = window @ allocation
        expected = allocation * window.apply(lambda asset: asset.cov(portfolio)) / portfolio.var()
        c = CovarianceEstimator(window.values).sample_covariance()
        shares = risk_contribution(allocation.values, c)
        np.testing.assert_allclose(shares, expected, atol=1e-12)
        assert abs(shares.sum()-1) < 1e-10
