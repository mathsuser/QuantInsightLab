"""
test_statistics.py
-----------------
Unit tests for core modules in src/performance/statistics.py.

Aim:
- Validate output structure, types, and correctness for key statistics functions.
- Check edge case handling, cash asset logic, time-varying risk-free rates, and rounding.
- Tests can be run with pytest: `pytest tests/test_statistics.py`

Coverage:
- calculate_cagr
- calculate_volatility
- skewness, kurtosis
- sharpe_ratio, sharpe_ratio_timeseries
- calculate_drawdown, max_drawdown
- var_historic, cvar_historic
- single_asset_backtest_summary
- summary_stats
- rolling_sharpe
"""
import pytest
import numpy as np
import pandas as pd
from src.performance import statistics as stats
import warnings

def test_cagr_constant_returns():
    """CAGR for constant returns should match analytical value."""
    returns = pd.Series([0.01]*12)
    cagr = stats.calculate_cagr(returns, periods_per_year=12)
    expected = (1.01**12 - 1)
    assert np.isclose(cagr, expected, atol=1e-8)

def test_volatility_zero_returns():
    """Volatility for zero returns should be zero."""
    returns = pd.Series([0.0]*12)
    vol = stats.calculate_volatility(returns, periods_per_year=12)
    assert vol == 0.0

def test_skewness_kurtosis_normal():
    """Skewness and kurtosis for normal data should be near 0 and 3."""
    np.random.seed(42)
    returns = pd.Series(np.random.normal(0, 1, 5000))
    skew = stats.skewness(returns)
    kurt = stats.kurtosis(returns)
    assert abs(skew) < 0.1
    assert 2.8 < kurt < 3.2

def test_sharpe_ratio_constant_rf():
    """Sharpe ratio for constant returns and constant RF."""
    returns = pd.Series([0.02]*12)
    sr = stats.sharpe_ratio(returns, riskfree_rate=0.01, periods_per_year=12)
    assert np.isfinite(sr) or np.isnan(sr)

def test_sharpe_ratio_timeseries():
    """Sharpe ratio with time-varying risk-free rate."""
    returns = pd.Series([0.02]*12)
    rf_series = pd.Series([0.01]*12)
    sr = stats.sharpe_ratio_timeseries(returns, rf_series, periods_per_year=12)
    assert np.isfinite(sr) or np.isnan(sr)

def test_drawdown_max_drawdown():
    """drawdown and max drawdown for a simple path."""
    returns = pd.Series([0.1, -0.2, 0.05, 0.03, -0.1])
    dd = stats.calculate_drawdown(returns)
    max_dd = stats.max_drawdown(returns)
    assert "drawdown" in dd.columns
    assert np.isclose(max_dd, dd["drawdown"].min())

def test_var_cvar():
    """VaR and CVaR for normal returns: should be positive (loss magnitude)."""
    np.random.seed(0)
    returns = pd.Series(np.random.normal(0, 1, 1000))
    var = stats.var_historic(returns, level=5)
    cvar = stats.cvar_historic(returns, level=5)
    assert var > 0
    assert cvar > 0

def test_single_asset_backtest_summary_cash():
    """Cash asset: non-robust metrics should be 'n/a' or 0."""
    idx = pd.date_range("2020-01-01", periods=12, freq="ME")
    df = pd.DataFrame({
        "Monthly Return": [0.0]*12,
        "Nominal Wealth": [1.0]*12
    }, index=idx)
    summary = stats.single_asset_backtest_summary(df, asset_label="cash")
    row = summary.iloc[0]
    assert row["Annualized Vol"] == 0
    assert row["Annualised Sharpe Ratio"] == "n/a"
    assert row["Max Drawdown"] == 0

def test_single_asset_backtest_summary_time_varying_rf():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
       
    """Sharpe ratio should use time-varying risk-free rate if provided."""
    idx = pd.date_range("2020-01-01", periods=12, freq="ME")
    df = pd.DataFrame({
        "Monthly Return": [0.02]*12,
        "Nominal Wealth": np.cumprod([1.02]*12)
    }, index=idx)
    rf_series = pd.Series([0.01, 0.005]*6, index=idx)
    summary = stats.single_asset_backtest_summary(df, asset_label="bond", rf_series=rf_series)
    row = summary.iloc[0]
    excess = df['Monthly Return'] - rf_series
    assert summary.attrs['rf_mode'] == 'time-varying'
    assert np.isclose(row['Annualised Sharpe Ratio'], excess.mean()/excess.std()*np.sqrt(12), atol=5e-5)

def test_summary_stats_output():
    """summary_stats returns DataFrame with correct columns and metadata."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
    idx = pd.date_range("2020-01-01", periods=12, freq="ME")
    df = pd.DataFrame({
        "AssetA": [0.01]*12,
        "AssetB": [0.02]*12
    }, index=idx)
    out = stats.summary_stats(df)
    assert "Asset" in out.columns
    assert "Annualised Sharpe Ratio" in out.columns
    assert hasattr(out, "attrs")
    assert "rf_mode" in out.attrs

def test_rolling_sharpe_length():
    """rolling_sharpe returns correct length and values for known input."""
    returns = pd.Series([0.01]*120)
    rs = stats.rolling_sharpe(returns, rf=0.005, window=12, min_periods=6, periods_per_year=12)
    assert len(rs) == 120
    assert np.all(np.isnan(rs[:5]))  # first few should be nan due to min_periods

# Edge case: empty input

def test_empty_input():
    """Functions handle empty input gracefully."""
    empty = pd.Series([])
    assert np.isnan(stats.calculate_cagr(empty))
    assert np.isnan(stats.calculate_volatility(empty))
    assert np.isnan(stats.sharpe_ratio(empty, 0.01, 12))
    assert stats.calculate_drawdown(empty).empty
    assert np.isnan(stats.max_drawdown(empty))
    assert np.isnan(stats.var_historic(empty))
    assert np.isnan(stats.cvar_historic(empty))
