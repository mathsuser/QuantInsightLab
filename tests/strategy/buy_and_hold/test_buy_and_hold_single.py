"""
Test suite for single-asset buy-and-hold engine and helpers.

This file provides direct, independent, and walkthrough-style tests for all single-asset logic in the buy-and-hold backtest engine. It covers:
- Single-asset accumulated, basic, and total return strategies
- Wealth, principal, accumulated cashflow, and yield calculations
- Real returns, CPI deflation, and summary/metadata contracts
- Explicit walkthroughs and error handling for all core engine paths

These tests ensure robust, reproducible, and contract-driven validation of all single-asset logic, including edge cases and summary outputs.

Author: Fatima Ezzahra Jabiri
Created: 2025-09-08
Updated: 2025-09-19

Tests passed: 2025-09-19
"""

import pytest
import numpy as np
import pandas as pd
from src.strategy.buy_and_hold.static_buy_and_hold import _run_single_asset_accumulated_strategy
from src.strategy.buy_and_hold.static_buy_and_hold import run_static_backtest_v1 as run_static_backtest

def test_run_single_asset_accumulated_strategy_equity():
    # Create a simple DataFrame for an equity asset with periodic dividends
    idx = pd.date_range('2024-01-31', periods=3, freq='ME')
    df = pd.DataFrame({
        'Price Monthly Return': [0.01, 0.02, 0.03],
        'Price Index': [50, 51, 52],
        'Price': [50.5, 51.51, 53.0553],
        'Dividend': [0, 1, 1],
    }, index=idx)
    initial_wealth = 100.0
    initial_price = df['Price Index'].iloc[0]
    num_shares = initial_wealth / initial_price
    result = _run_single_asset_accumulated_strategy(df, initial_wealth, asset_type='equity', yield_basis='sleeve')

    # Principal path: 100 * (1+0.01) = 101, 101 * (1+0.02) = 103.02, 103.02 * (1+0.03) = 106.1106
    expected_principal = np.array([101.0, 103.02, 106.1106])
    # Accumulated cashflow: cumsum of periodic dividends, scaled by num_shares
    expected_acc_cashflow = np.array([0, 1, 2]) * num_shares
    expected_wealth = expected_principal + expected_acc_cashflow
    np.testing.assert_allclose(result['Principal Path'].values, expected_principal, rtol=1e-6)
    np.testing.assert_allclose(result['Wealth Path'].values, expected_wealth, rtol=1e-6)
    np.testing.assert_allclose(result['Accumulated Cashflow'].values, expected_acc_cashflow, rtol=1e-6)
    assert 'Per Asset Yield (sleeve-basis)' in result
    assert 'Portfolio Yield (sleeve-basis)' in result
    assert result['Per Asset Yield (sleeve-basis)'].shape[1] == 1
    assert result['Portfolio Yield (sleeve-basis)'].shape[0] == 3
    assert result['Metadata']['Asset Type'] == 'equity'
    assert result['Metadata']['Strategy'] == 'accumulated'
    assert result['Metadata']['Initial Wealth'] == initial_wealth

def test_run_single_asset_accumulated_strategy_fixed_income():
    # Create a simple DataFrame for a fixed income asset with periodic coupons
    idx = pd.date_range('2024-01-31', periods=3, freq='ME')
    df = pd.DataFrame({
        'Principal Monthly Return': [0.01, 0.02, 0.03],
        'Principal Index': [100, 101, 103],
        'Monthly Coupon Income ($)': [0, 1, 1],
    }, index=idx)
    initial_wealth = 200.0
    initial_price = df['Principal Index'].iloc[0]
    num_units = initial_wealth / initial_price
    result = _run_single_asset_accumulated_strategy(df, initial_wealth, asset_type='fixed_income', yield_basis='sleeve')
    # Principal path: 200 * (1+0.01) = 202, 202 * (1+0.02) = 206.04, 206.04 * (1+0.03) = 212.2212
    expected_principal = np.array([202.0, 206.04, 212.2212])
    # Accumulated cashflow: cumsum of periodic coupons, scaled by num_units
    expected_acc_cashflow = np.array([0, 1, 2]) * num_units
    expected_wealth = expected_principal + expected_acc_cashflow
    np.testing.assert_allclose(result['Principal Path'].values, expected_principal, rtol=1e-6)
    np.testing.assert_allclose(result['Wealth Path'].values, expected_wealth, rtol=1e-6)
    np.testing.assert_allclose(result['Accumulated Cashflow'].values, expected_acc_cashflow, rtol=1e-6)
    assert result['Metadata']['Asset Type'] == 'fixed_income'
    assert result['Metadata']['Strategy'] == 'accumulated'
    assert result['Metadata']['Initial Wealth'] == initial_wealth

def test_run_single_asset_accumulated_strategy_cash():
    # Create a simple DataFrame for a cash asset with periodic interest income
    idx = pd.date_range('2024-01-31', periods=3, freq='ME')
    df = pd.DataFrame({
        'Principal Monthly Return': [0.0, 0.0, 0.0],
        'Principal Index': [10, 10, 10],
        'Monthly Interest Income ($)': [0, 0.5, 0.5],
    }, index=idx)
    initial_wealth = 50.0
    initial_price = df['Principal Index'].iloc[0]
    num_units = initial_wealth / initial_price
    result = _run_single_asset_accumulated_strategy(df, initial_wealth, asset_type='cash', yield_basis='sleeve')
    # Principal path: always 50
    expected_principal = np.array([50.0, 50.0, 50.0])
    # Accumulated cashflow: cumsum of periodic interest, scaled by num_units
    expected_acc_cashflow = np.array([0, 0.5, 1.0]) * num_units
    expected_wealth = expected_principal + expected_acc_cashflow
    np.testing.assert_allclose(result['Principal Path'].values, expected_principal, rtol=1e-6)
    np.testing.assert_allclose(result['Wealth Path'].values, expected_wealth, rtol=1e-6)
    np.testing.assert_allclose(result['Accumulated Cashflow'].values, expected_acc_cashflow, rtol=1e-6)
    assert result['Metadata']['Asset Type'] == 'cash'
    assert result['Metadata']['Strategy'] == 'accumulated'
    assert result['Metadata']['Initial Wealth'] == initial_wealth


def test_run_static_backtest_basic_equity_returns():
    dates = pd.date_range(start='2024-01-31', periods=4, freq='ME')
    df = pd.DataFrame({
        'Price Monthly Return': [0.02, 0.01, -0.01, 0.03],
        'Price Index': [100, 102, 103.02, 101.9898]
    }, index=dates)
    result = run_static_backtest(df, initial_wealth=100, return_summary=True)
    expected_wealth = 100 * (1 + df['Price Monthly Return']).cumprod()
    pd.testing.assert_series_equal(result['Wealth Path'], expected_wealth, check_names=False)
    # Summary checks
    assert 'Summary' in result
    summary = result['Summary']
    assert isinstance(summary, pd.DataFrame)
    # Only require a subset of key columns to be present for robustness
    # summary helper now emits 'Annualised Sharpe Ratio' (british spelling)
    required_cols = {"Asset", "Max Drawdown", "Annualised Sharpe Ratio"}
    assert required_cols.issubset(set(summary.columns))
    # Metadata checks
    assert 'Metadata' in result
    meta = result['Metadata']
    assert meta["Asset Info"]["Strategy"] == "basic"
    assert meta["Configuration"]["Initial Wealth"] == 100

def test_run_static_backtest_accumulated_equity():
    dates = pd.date_range(start='2024-01-31', periods=3, freq='ME')
    df = pd.DataFrame({
        'Price Monthly Return': [0.01, 0.02, 0.03],
        'Price Index': [100, 101, 103.02],
        'Price': [101, 103.02, 106.1106][:len(dates)],
        'Dividend': [0, 1, 1],
        'Price+Div Nominal Wealth ($)': [100, 102, 105]
    }, index=dates)
    result = run_static_backtest(df, initial_wealth=100, return_summary=True)
    principal_path = 100 * (1 + df['Price Monthly Return']).cumprod()
    expected_acc_cashflow = df['Dividend'].cumsum()
    expected_wealth = principal_path + expected_acc_cashflow
    pd.testing.assert_series_equal(result['Wealth Path'], expected_wealth, check_names=False)
    # Summary checks
    assert 'Summary' in result
    summary = result['Summary']
    assert isinstance(summary, pd.DataFrame)
    # Only require a subset of key columns to be present for robustness
    # summary helper now emits 'Annualised Sharpe Ratio' (british spelling)
    required_cols = {"Asset", "Max Drawdown", "Annualised Sharpe Ratio"}
    assert required_cols.issubset(set(summary.columns))
    # Metadata checks
    assert 'Metadata' in result
    meta = result['Metadata']
    assert meta["Asset Info"]["Strategy"] == "accumulated"
    assert meta["Configuration"]["Initial Wealth"] == 100
    # Accumulated-specific meta block
    assert "Strategy Details" in meta
    details = meta["Strategy Details"]
    assert details["Principal/Price Path"] in ("Variable", "Constant")
    assert details["Payment Type"] in ("Dividends", "Coupons", "Interest")
    # Optionally, check correct mapping for asset type
    if meta.get("Asset Info", {}).get("Type") == "equity":
        assert details["Payment Type"] == "Dividends"
    elif meta.get("Asset Info", {}).get("Type") == "fixed_income":
        assert details["Payment Type"] == "Coupons"
    elif meta.get("Asset Info", {}).get("Type") == "cash":
        assert details["Payment Type"] == "Interest"

def test_run_static_backtest_total_return_equity():
    dates = pd.date_range(start='2024-01-31', periods=3, freq='ME')
    df = pd.DataFrame({
        'Total Monthly Return': [0.01, 0.02, 0.03],
        'Total Return Index': [100, 101, 103.02]
    }, index=dates)
    result = run_static_backtest(df, initial_wealth=100, return_summary=True)
    expected_wealth = 100 * (1 + df['Total Monthly Return']).cumprod()
    pd.testing.assert_series_equal(result['Wealth Path'], expected_wealth, check_names=False)
    # Summary checks
    assert 'Summary' in result
    summary = result['Summary']
    assert isinstance(summary, pd.DataFrame)
    # Only require a subset of key columns to be present for robustness
    required_cols = {"Asset", "Max Drawdown", "Annualised Sharpe Ratio"}
    assert required_cols.issubset(set(summary.columns))
    # Metadata checks
    assert 'Metadata' in result
    meta = result['Metadata']
    # v3-style metadata block
    assert meta["Asset Info"]["Strategy"] == "total_return"
    assert meta["Configuration"]["Initial Wealth"] == 100

def test_run_static_backtest_real_returns_with_cpi():
    dates = pd.date_range(start='2024-01-31', periods=3, freq='ME')
    returns = [0.01, 0.02, 0.03]
    cpi = pd.Series([100, 102, 104], index=dates)
    df = pd.DataFrame({
        'Price Monthly Return': returns,
        'Price Index': [100, 101, 103.02],
        'CPI': cpi
    }, index=dates)
    result = run_static_backtest(df, initial_wealth=100, real_returns=True, real_base='end', return_summary=True)
    nominal_wealth = 100 * (1 + df['Price Monthly Return']).cumprod()
    cpi_factor = cpi / cpi.iloc[-1]
    expected_real_wealth = nominal_wealth / cpi_factor
    pd.testing.assert_series_equal(result['Wealth Path'], nominal_wealth, check_names=False)
    pd.testing.assert_series_equal(result['Real Wealth Path'], expected_real_wealth, check_names=False)
    # Summary checks
    assert 'Summary' in result
    summary = result['Summary']
    assert isinstance(summary, pd.DataFrame)
    # Metadata checks
    assert 'Metadata' in result
    meta = result['Metadata']
    assert meta['Real Returns']['Base Period'] == 'end'


def test_run_static_backtest_invalid_input():
    # NOTE: This test is retained because semantic contract (required column names)
    # is enforced at the engine level (run_static_backtest), not in the helpers.
    # It ensures the engine raises on missing or wrong columns, as expected.
    #df = pd.DataFrame({'Random': [1, 2, 3]}, index=pd.date_range('2024-01-31', periods=3, freq='ME'))
    #with pytest.raises(ValueError):
     #   run_static_backtest(df)
    # Empty DataFrame
    with pytest.raises(ValueError):
        run_static_backtest(pd.DataFrame())
    # Series without datetime index
    s = pd.Series([0.01, 0.02, 0.03])
    with pytest.raises((TypeError, ValueError)):
        run_static_backtest(s)
    # DataFrame with wrong column names
    df2 = pd.DataFrame({'Price': [100, 101, 102], 'Return': [0.01, 0.02, 0.03]}, index=pd.date_range('2024-01-31', periods=3, freq='ME'))
    with pytest.raises(ValueError):
        run_static_backtest(df2)


def test_run_static_backtest_summary_and_metadata_contract():
    dates = pd.date_range(start='2025-01-31', periods=2, freq='ME')
    df = pd.DataFrame({
        'Price Monthly Return': [0.01, 0.02],
        'Price Index': [100, 101]
    }, index=dates)
    result = run_static_backtest(df, initial_wealth=100, return_summary=True)
    # Summary contract
    assert 'Summary' in result
    assert isinstance(result['Summary'], pd.DataFrame)
    assert not result['Summary'].empty
    # Metadata contract
    assert 'Metadata' in result
    meta = result['Metadata']
    for key in ['Asset Info', 'Time Range', 'Configuration', 'Data Quality', 'Validation']:
        assert key in meta

# --- TEST: v3 Accumulated Single-Asset Metadata Contract ---
def test_run_static_backtest_accumulated_single_asset_metadata():
    dates = pd.date_range(start='2025-01-31', periods=2, freq='ME')
    df = pd.DataFrame({
        'Price Monthly Return': [0.01, 0.02],
        'Price Index': [100, 101],
        'Price': [101, 103.02, 106.1106][:len(dates)],
        'Dividend': [0, 1],
        'Price+Div Nominal Wealth ($)': [100, 102]
    }, index=dates)
    from src.strategy.buy_and_hold.buy_and_hold import run_static_backtest
    result = run_static_backtest(df, initial_wealth=100, return_summary=True)
    meta = result['Metadata']
    assert 'Strategy Details' in meta
    details = meta['Strategy Details']
    assert details['Principal/Price Path'] in ('Variable', 'Constant')
    assert details['Payment Type'] in ('Dividends', 'Coupons', 'Interest')




# --- TEST: Accumulated Strategy Cashflow Reset Logic ---
def test_run_static_backtest_accumulated_resets_cashflow():
    # Simulate a slice from a larger dataset: periodic dividends start at 10, 1, 2
    dates = pd.date_range(start='2024-01-31', periods=3, freq='ME')
    df = pd.DataFrame({
        'Price Monthly Return': [0.01, 0.02, 0.03],
        'Price Index': [100, 101, 103.02],
        'Price': [101, 103.02, 106.1106][:len(dates)],
        'Dividend': [10, 1, 2],
    }, index=dates)
    result = run_static_backtest(df, initial_wealth=100, strategy='accumulated', return_summary=True)
    # Principal path: 100 * (1+0.01) = 101, 101 * (1+0.02) = 103.02, 103.02 * (1+0.03) = 106.1106
    expected_principal = np.array([101.0, 103.02, 106.1106])
    # Accumulated cashflow should be [10, 11, 13] (cumsum of input)
    expected_cashflow = np.array([10, 11, 13])
    expected_wealth = expected_principal + expected_cashflow
    np.testing.assert_allclose(result['Principal Path'].values, expected_principal, rtol=1e-6)
    np.testing.assert_allclose(result['Wealth Path'].values, expected_wealth, rtol=1e-6)
    np.testing.assert_array_equal(result['Accumulated Cashflow'].values, expected_cashflow)
