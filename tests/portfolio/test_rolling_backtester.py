import numpy as np
import pandas as pd
import pytest
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.portfolio.RollingBacktester import RollingBacktester
from src.portfolio.weights_schemes import weight_equal

def make_synthetic_data(n_dates=100, n_assets=5):
    rng = np.random.default_rng(110)
    dates = pd.date_range('2020-01-01', periods=n_dates, freq='ME')
    assets = [f'A{i}' for i in range(n_assets)]
    returns = pd.DataFrame(rng.standard_normal((n_dates, n_assets)) * 0.01, index=dates, columns=assets)
    factors = pd.DataFrame(rng.standard_normal((n_dates, 2)), index=dates, columns=['F1', 'F2'])
    return returns, factors

def test_equal_weight_scheme():
    returns, factors = make_synthetic_data()
    bt = RollingBacktester(
        MVO_er=returns,
        factors_monthly=factors,
        factor_names=[],
        estimator='Sample',
        rolling_window=20,
        step_size=1,
        oos_start_date=returns.index[20],
        weight_scheme=weight_equal
    )
    bt.run_backtest()
    result = bt.get_results()
    assert isinstance(result.weights, pd.DataFrame)
    assert np.allclose(result.weights.sum(axis=1), 1.0, atol=1e-6)

def test_optimizer_sample():
    returns, factors = make_synthetic_data()
    bt = RollingBacktester(
        MVO_er=returns,
        factors_monthly=factors,
        factor_names=[],
        estimator='Sample',
        rolling_window=20,
        step_size=1,
        oos_start_date=returns.index[20]
    )
    bt.run_backtest()
    result = bt.get_results()
    assert isinstance(result.weights, pd.DataFrame)
    assert result.weights.notnull().all().all()

def test_edge_empty_returns():
    returns = pd.DataFrame()
    factors = pd.DataFrame()
    bt = RollingBacktester(
        MVO_er=returns,
        factors_monthly=factors,
        factor_names=[],
        estimator='Sample',
        rolling_window=5,
        step_size=1,
        oos_start_date='2020-01-01'
    )
    bt.run_backtest()
    result = bt.get_results()
    assert result.weights.empty


from unittest.mock import patch

def test_custom_overrides_used():
    returns, factors = make_synthetic_data()
    custom_overrides = {"model_params": {"ridge": {"lambda": 0.5}}}
    bt = RollingBacktester(
        MVO_er=returns,
        factors_monthly=factors,
        factor_names=['F1', 'F2'],
        estimator='Ridge',
        rolling_window=20,
        step_size=1,
        oos_start_date=returns.index[20],
        custom_overrides=custom_overrides
    )
    with patch('src.estimators.CovarianceEstimator.CovarianceEstimator.fit_factor_model_via_reg', autospec=True) as mock_fit, \
         patch('src.estimators.CovarianceEstimator.CovarianceEstimator.factor_model_covariance', autospec=True) as mock_cov:
        # Set up the mock to assign factor_loadings attribute to the CovarianceEstimator instance
        def fit_side_effect(self,*args, **kwargs):
            #self is the CovarianceEstimator instance
            self.factor_loadings = np.ones((returns.shape[1], len(bt.factor_names)))
        mock_fit.side_effect = fit_side_effect
        mock_cov.return_value = np.eye(returns.shape[1])
        bt.run_backtest()
        mock_fit.assert_called()
        _, kwargs = mock_fit.call_args
        assert kwargs['custom_overrides'] == custom_overrides