"""

Test suite for multi-asset buy-and-hold engine and helpers.


This file provides direct, independent, and walkthrough-style tests for all multi-asset logic in the buy-and-hold backtest engine. It covers:
- Multi-asset sleeve and accumulated strategies
- Portfolio-level wealth, weights, contributions, and yield decomposition
- Real returns, CPI deflation, and summary/metadata contracts
- Explicit walkthroughs and decomposition checks for all core engine paths

These tests ensure robust, reproducible, and contract-driven validation of all multi-asset portfolio logic, including edge cases and summary outputs.

Author: Fatima Ezzahra Jabiri
Created: 2025-09-08
Updated: 2025-09-19
"""

import numpy as np
import pandas as pd
import pytest
from src.strategy.buy_and_hold.static_buy_and_hold import run_static_backtest_v1, _run_multi_asset_sleeve_strategy, _run_multi_asset_accumulated_strategy

def sample_multi_asset_data():
    # Create a simple 3-asset, 4-period monthly return DataFrame
    dates = pd.date_range("2020-01-31", periods=4, freq="ME")
    data = {
        'AssetA': [0.01, 0.02, -0.01, 0.03],
        'AssetB': [0.00, 0.01, 0.01, 0.00],
        'AssetC': [-0.02, 0.00, 0.02, 0.01],
    }
    returns_df = pd.DataFrame(data, index=dates)
    return returns_df

# --- Test for _run_multi_asset_sleeve_strategy ---
def test_run_multi_asset_sleeve_strategy_total_return():
    returns_df = sample_multi_asset_data()
    weights = pd.Series([0.5, 0.3, 0.2], index=returns_df.columns)
    initial_wealth = 1000.0
    # Run the helper
    result = _run_multi_asset_sleeve_strategy(
        returns_df,
        weights,
        initial_wealth,
        strategy_label="total_return"
    )
    # Engine outputs
    wealth = result['Wealth Path']
    weights_df = result['Weights']
    port_rets = result['Portfolio Returns']
    contribs = result['Contributions']

    # --- Independent walkthrough calculation ---
    dates = returns_df.index
    n_assets = returns_df.shape[1]
    asset_names = list(returns_df.columns)
    anchor_date = dates[0] - pd.offsets.MonthEnd(1)
    all_dates = [anchor_date] + list(dates)

    # Initialize containers
    wealth_walk = [initial_wealth]
    weights_walk = [weights.values.copy()]
    port_rets_walk = [0.0]
    contribs_walk = [np.zeros(n_assets)]

    for t, date in enumerate(dates):
        prev_wealth = wealth_walk[-1]
        prev_weights = weights_walk[-1]
        asset_rets = returns_df.loc[date].values
        port_ret = np.dot(prev_weights, asset_rets)
        new_wealth = prev_wealth * (1 + port_ret)
        contrib = prev_weights * asset_rets
        numer = prev_weights * (1 + asset_rets)
        denom = 1 + port_ret
        new_weights = numer / denom

        wealth_walk.append(new_wealth)
        weights_walk.append(new_weights)
        port_rets_walk.append(port_ret)
        contribs_walk.append(contrib)

    # Convert to pandas objects for comparison
    wealth_walk = pd.Series(wealth_walk, index=all_dates)
    weights_walk = pd.DataFrame(weights_walk, index=all_dates, columns=asset_names)
    port_rets_walk = pd.Series(port_rets_walk, index=all_dates)
    contribs_walk = pd.DataFrame(contribs_walk, index=all_dates, columns=asset_names)

    # Compare helper and walkthrough for wealth and weights
    np.testing.assert_allclose(wealth.values, wealth_walk.values, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(weights_df.values, weights_walk.values, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(port_rets.values, port_rets_walk.values, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(contribs.values, contribs_walk.values, rtol=1e-10, atol=1e-10)

    # Check output shapes and anchor
    assert wealth.shape[0] == 5  # 4 periods + anchor
    assert weights_df.shape == (5, 3)
    assert port_rets.shape[0] == 5
    assert contribs.shape == (5, 3)
    # Check anchor values
    np.testing.assert_allclose(wealth.iloc[0], initial_wealth)
    np.testing.assert_allclose(weights_df.iloc[0].values, weights.values)
    np.testing.assert_allclose(port_rets.iloc[0], 0.0)
    np.testing.assert_allclose(contribs.iloc[0].values, np.zeros(3))
    # Check that wealth increases or decreases as expected
    assert wealth.iloc[1] > 0
    assert isinstance(wealth.index, pd.DatetimeIndex)


# --- Test for _run_multi_asset_accumulated_strategy ---
def test_run_multi_asset_accumulated_strategy():
    # Sample returns and cashflows for 3 assets, 4 periods
    dates = pd.date_range("2020-01-31", periods=4, freq="ME")
    returns_data = {
        'AssetA': [0.01, 0.02, -0.01, 0.03],
        'AssetB': [0.00, 0.01, 0.01, 0.00],
        'AssetC': [-0.02, 0.00, 0.02, 0.01],
    }
    # Simulate cashflows (e.g., dividends/coupons):
    cashflows_data = {
        'AssetA': [1.0, 1.0, 1.0, 1.0],
        'AssetB': [0.5, 0.5, 0.5, 0.5],
        'AssetC': [0.2, 0.2, 0.2, 0.2],
    }
    returns_df = pd.DataFrame(returns_data, index=dates)
    cashflows_df = pd.DataFrame(cashflows_data, index=dates)
    weights = pd.Series([0.5, 0.3, 0.2], index=returns_df.columns)
    initial_wealth = 1000.0
    # Run accumulated strategy
    result = _run_multi_asset_accumulated_strategy(
        returns_df,
        cashflows_df,
        weights,
        initial_wealth,
        strategy_label="accumulated",
        yield_basis="sleeve"
    )
    # Check main outputs exist and shapes
    assert "Wealth Path" in result
    assert "Weights" in result
    assert "Portfolio Returns" in result
    assert "Contributions" in result
    assert any("Portfolio Yield" in k for k in result)
    assert any("Per Asset Yield" in k for k in result)
    assert "Period Cashflow" in result
    assert "Cumulative Cash" in result
    assert "Portfolio Capital" in result
    assert "Portfolio Income" in result
    assert "Per Asset Capital" in result
    assert "Per Asset Income" in result
    # Wealth path shape: 5 (anchor + 4 periods)
    wealth = result["Wealth Path"]
    assert wealth.shape[0] == 5
    # Weights shape: (5, 3)
    weights_df = result["Weights"]
    assert weights_df.shape == (5, 3)
    # Portfolio returns shape: 5
    port_rets = result["Portfolio Returns"]
    assert port_rets.shape[0] == 5
    # Contributions shape: (5, 3)
    contribs = result["Contributions"]
    assert contribs.shape == (5, 3)
    # Check anchor values
    np.testing.assert_allclose(wealth.iloc[0], initial_wealth)
    np.testing.assert_allclose(weights_df.iloc[0].values, weights.values)
    np.testing.assert_allclose(port_rets.iloc[0], 0.0)
    np.testing.assert_allclose(contribs.iloc[0].values, np.zeros(3))
    # Check that wealth increases or decreases as expected
    assert wealth.iloc[1] > 0
    # Check yield output: all periods present, anchor is zero
    ykey = [k for k in result if k.startswith("Portfolio Yield")][0]
    portfolio_yield = result[ykey]
    assert portfolio_yield.shape[0] == 5
    assert np.isclose(portfolio_yield.iloc[0], 0.0)
    # Per-asset yield shape
    ykey2 = [k for k in result if k.startswith("Per Asset Yield")][0]
    per_asset_yield = result[ykey2]
    assert per_asset_yield.shape == (5, 3)
    # Check decomposition: capital and income add up to wealth (within tolerance)
    capital = result["Portfolio Capital"]
    income = result["Portfolio Income"]
    np.testing.assert_allclose((capital + income).values, wealth.values, rtol=1e-10, atol=1e-10)
    # Per-asset capital + income = per-asset wealth sleeves
    per_asset_cap = result["Per Asset Capital"]
    per_asset_inc = result["Per Asset Income"]
    sleeves = per_asset_cap + per_asset_inc
    # Their sum across assets = wealth
    np.testing.assert_allclose(sleeves.sum(axis=1).values, wealth.values, rtol=1e-10, atol=1e-10)
    # Check metadata
    meta = result["Metadata"]
    assert meta["Strategy"] == "accumulated"
    assert meta["Initial Wealth"] == initial_wealth
    assert meta["Yield Basis"] == "sleeve"

    # --- Manual walkthrough for accumulated strategy (step-by-step) ---
    # This validates the engine output by explicit for-loop calculation
    n_assets = len(weights)
    asset_names = list(returns_df.columns)
    anchor_date = dates[0] - pd.offsets.MonthEnd(1)
    all_dates = [anchor_date] + list(dates)

    # Initialize principal and cash per asset
    principal = weights.values * initial_wealth  # initial principal per asset
    cum_cash = np.zeros(n_assets)
    principal_sleeves = [principal.copy()]
    cum_cash_sleeves = [cum_cash.copy()]
    wealth_walk = [principal.sum()]
    # Step through each period
    for t, date in enumerate(dates):
        prev_principal = principal_sleeves[-1]
        prev_cum_cash = cum_cash_sleeves[-1]
        asset_rets = returns_df.loc[date].values
        asset_cf = cashflows_df.loc[date].values
        # Update principal sleeve
        new_principal = prev_principal * (1 + asset_rets)
        # Update cumulative cash
        new_cum_cash = prev_cum_cash + asset_cf
        # Asset wealth = principal + cumulative cash
        asset_wealth = new_principal + new_cum_cash
        # Portfolio wealth = sum(asset_wealth)
        port_wealth = asset_wealth.sum()
        principal_sleeves.append(new_principal)
        cum_cash_sleeves.append(new_cum_cash)
        wealth_walk.append(port_wealth)

    # Convert to DataFrames/Series for comparison
    principal_sleeves = np.array(principal_sleeves)
    cum_cash_sleeves = np.array(cum_cash_sleeves)
    asset_wealth_sleeves = principal_sleeves + cum_cash_sleeves
    wealth_walk = np.array(wealth_walk)
    # Compare to engine output
    np.testing.assert_allclose(result["Wealth Path"].values, wealth_walk, rtol=1e-10, atol=1e-10)
    # Per-asset sleeves (principal + cum cash) should match per-asset capital+income
    sleeves_df = pd.DataFrame(asset_wealth_sleeves, index=all_dates, columns=asset_names)
    per_asset_cap = result["Per Asset Capital"]
    per_asset_inc = result["Per Asset Income"]
    np.testing.assert_allclose((per_asset_cap + per_asset_inc).values, sleeves_df.values, rtol=1e-10, atol=1e-10)


def test_buy_and_hold_multi_total_return():
    returns_df = sample_multi_asset_data()
    weights = pd.Series([0.5, 0.3, 0.2], index=returns_df.columns)
    initial_wealth = 1000.0
    # Use v3 engine
    result = run_static_backtest_v1(
        returns_df,
        weights=weights,
        initial_wealth=initial_wealth,
        strategy='total_return',
        track_weights=True,  # ensure Weights table is present
        return_summary=True
    )
    # Engine outputs
    wealth = result['Wealth Path']
    weights_df = result['Weights']
    port_rets = result['Portfolio Returns']
    contribs = result['Contributions']

    # --- Walkthrough calculation using the old for-loop method ---
    dates = returns_df.index
    n_assets = returns_df.shape[1]
    asset_names = list(returns_df.columns)
    anchor_date = dates[0] - pd.offsets.MonthEnd(1)
    all_dates = [anchor_date] + list(dates)

    # Initialize containers
    wealth_walk = [initial_wealth]
    weights_walk = [weights.values.copy()]
    port_rets_walk = [0.0]
    contribs_walk = [np.zeros(n_assets)]

    for t, date in enumerate(dates):
        prev_wealth = wealth_walk[-1]
        prev_weights = weights_walk[-1]
        asset_rets = returns_df.loc[date].values
        port_ret = np.dot(prev_weights, asset_rets)
        new_wealth = prev_wealth * (1 + port_ret)
        contrib = prev_weights * asset_rets
        numer = prev_weights * (1 + asset_rets)
        denom = 1 + port_ret
        new_weights = numer / denom

        wealth_walk.append(new_wealth)
        weights_walk.append(new_weights)
        port_rets_walk.append(port_ret)
        contribs_walk.append(contrib)

    # Convert to pandas objects for comparison
    wealth_walk = pd.Series(wealth_walk, index=all_dates)
    weights_walk = pd.DataFrame(weights_walk, index=all_dates, columns=asset_names)
    port_rets_walk = pd.Series(port_rets_walk, index=all_dates)
    contribs_walk = pd.DataFrame(contribs_walk, index=all_dates, columns=asset_names)

    # Compare engine and walkthrough for wealth and weights
    np.testing.assert_allclose(wealth.values, wealth_walk.values, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(weights_df.values, weights_walk.values, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(port_rets.values, port_rets_walk.values, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(contribs.values, contribs_walk.values, rtol=1e-10, atol=1e-10)

    # Check output shapes and anchor
    assert wealth.shape[0] == 5  # 4 periods + anchor
    assert weights_df.shape == (5, 3)
    assert port_rets.shape[0] == 5
    assert contribs.shape == (5, 3)
    # Check anchor values
    np.testing.assert_allclose(wealth.iloc[0], initial_wealth)
    np.testing.assert_allclose(weights_df.iloc[0].values, weights.values)
    np.testing.assert_allclose(port_rets.iloc[0], 0.0)
    np.testing.assert_allclose(contribs.iloc[0].values, np.zeros(3))
    # Check that wealth increases or decreases as expected
    assert wealth.iloc[1] > 0
    assert isinstance(wealth.index, pd.DatetimeIndex)

    # --- New: Check summary and metadata for v3 ---
    assert 'Summary' in result
    summary = result['Summary']
    # summary_stats returns a DataFrame with expected columns
    assert isinstance(summary, pd.DataFrame)
    # Check for key columns from summary_stats
    for col in ["Asset", "Annualized Return", "Annualized Vol", "Annualised Sharpe Ratio", "Max Drawdown"]:
        assert col in summary.columns
    # Check that the asset label is present (should be 'Portfolio' by default)
    assert summary["Asset"].iloc[0] == "Portfolio"
    assert 'Metadata' in result
    meta = result['Metadata']
    assert meta['Strategy'] == 'total_return'
    assert meta['Initial Wealth'] == initial_wealth
    assert 'Initial Weights' in meta
    assert meta['Initial Weights'] == weights.to_dict()


# --- TEST: v3 Multi-Asset Metadata Contract ---
def test_run_static_backtest_multi_asset_metadata():
    dates = pd.date_range(start='2025-01-31', periods=2, freq='ME')
    df = pd.DataFrame({
        'AssetA': [0.01, 0.02],
        'AssetB': [0.03, 0.04]
    }, index=dates)
    weights = pd.Series({'AssetA': 0.5, 'AssetB': 0.5}, index=df.columns)
    result = run_static_backtest_v1(df, weights=weights, initial_wealth=100, return_summary=True)
    meta = result['Metadata']
    assert 'Initial Weights' in meta
    assert 'Asset Names' in meta
    assert meta['Asset Info']['Type'] == 'multi_asset'
    assert meta['Asset Info']['Strategy'] in ('basic', 'total_return')

# --- TEST: v3 Multi-Asset Accumulated Strategy with Real Returns ---
def test_run_static_backtest_multi_asset_accumulated_real_returns():
    import pandas as pd
    dates = pd.date_range("2025-01-31", periods=3, freq="ME")
    returns_df = pd.DataFrame({
        'AssetA': [0.01, 0.02, 0.03],
        'AssetB': [0.00, 0.01, 0.01]
    }, index=dates)
    cashflows_df = pd.DataFrame({
        'AssetA': [1.0, 1.0, 1.0],
        'AssetB': [0.5, 0.5, 0.5]
    }, index=dates)
    cpi = pd.Series([100, 102, 104], index=dates)
    weights = pd.Series({'AssetA': 0.6, 'AssetB': 0.4})
    initial_wealth = 1000.0

    result = run_static_backtest_v1(
        returns_df,
        weights=weights,
        initial_wealth=initial_wealth,
        strategy='accumulated',
        cashflows_df=cashflows_df,
        real_returns=True,
        cpi_series=cpi,
        return_summary=True
    )
    # Check nominal and real wealth path exist and are aligned
    assert "Wealth Path" in result
    assert "Real Wealth Path" in result
    nominal = result["Wealth Path"]
    real = result["Real Wealth Path"]
    assert nominal.shape == real.shape
    assert all(nominal.index == real.index)
    # Check metadata
    meta = result["Metadata"]
    assert meta["Asset Info"]["Type"] == "multi_asset"
    assert meta["Asset Info"]["Strategy"] == "accumulated"
    assert meta["Real Returns"]["CPI Source"] in ("External Series", "DataFrame Column")
    # Check summary layers in Summary TS
    summary_ts = result.get("Summary TS")
    assert summary_ts is not None
    # Should include at least these columns
    expected_cols = {"Monthly Return", "Nominal Wealth ($)", "Real Monthly Return"}
    # Accept either 'Real Wealth ($)' or any column starting with 'Real Wealth ($'
    real_wealth_cols = [col for col in summary_ts.columns if col.startswith("Real Wealth ($")]
    assert real_wealth_cols, "Missing real wealth column in summary TS"
    assert expected_cols.issubset(set(summary_ts.columns)), f"Missing expected summary columns: {expected_cols - set(summary_ts.columns)}"
    # Check that real monthly return is computed and not all zero/NaN
    assert summary_ts["Real Monthly Return"].notna().any()

    # Check portfolio summary tables
    summary = result.get("Summary")
    assert summary is not None, "Portfolio summary missing"
    assert not summary.empty, "Portfolio summary is empty"
    # If real returns, check real summary as well
    if "Summary (Real)" in result:
        real_summary = result["Summary (Real)"]
        assert not real_summary.empty, "Real portfolio summary is empty"




# --- TEST: Accumulated Strategy Cashflow Reset Logic (Multi-Asset) ---
def test_run_static_backtest_multi_asset_accumulated_resets_cashflow():
    # Simulate a slice from a larger dataset: accumulated cashflows start at nonzero values
    dates = pd.date_range(start='2024-01-31', periods=3, freq='ME')
    returns_df = pd.DataFrame({
        'AssetA': [0.01, 0.02, 0.03],
        'AssetB': [0.00, 0.01, 0.01]
    }, index=dates)
    # Accumulated cashflows start at 10 and 5, should be reset to [0, 1, 3] and [0, 0.5, 1.5]
    cashflows_df = pd.DataFrame({
        'AssetA': [10, 11, 13],
        'AssetB': [5, 5.5, 6.5]
    }, index=dates)
    weights = pd.Series({'AssetA': 0.6, 'AssetB': 0.4})
    initial_wealth = 1000.0
    result = run_static_backtest_v1(
        returns_df,
        weights=weights,
        initial_wealth=initial_wealth,
        strategy='accumulated',
        cashflows_df=cashflows_df,
        return_summary=True, 
        cashflows_cumulative=True
    )
    # Principal path for each asset
    expected_principal_A = initial_wealth * weights['AssetA'] * (1 + returns_df['AssetA']).cumprod().values
    expected_principal_B = initial_wealth * weights['AssetB'] * (1 + returns_df['AssetB']).cumprod().values
    # Accumulated cashflows should be reset to [0, 1, 3] and [0, 0.5, 1.5]
    expected_cashflow_A = np.array([0, 1, 3])
    expected_cashflow_B = np.array([0, 0.5, 1.5])
    # Wealth per asset
    expected_wealth_A = expected_principal_A + expected_cashflow_A
    expected_wealth_B = expected_principal_B + expected_cashflow_B
    # Portfolio wealth is sum of asset wealths
    expected_portfolio_wealth = expected_wealth_A + expected_wealth_B
    # The engine pads an anchor at the start, so prepend initial wealth
    expected_portfolio_wealth = np.insert(expected_portfolio_wealth, 0, initial_wealth)
    np.testing.assert_allclose(result['Wealth Path'].values, expected_portfolio_wealth, rtol=1e-6)


def test_rf_series_alignment_metadata_multi_asset():
    # Monthly returns
    dates = pd.date_range("2020-01-31", periods=4, freq="ME")
    returns_df = pd.DataFrame({'A':[0.01,0.02,0.0,0.01],'B':[0.0,0.01,0.01,0.0]}, index=dates)
    weights = pd.Series({'A':0.6,'B':0.4})
    initial_wealth = 1000.0
    # Provide a yearly RF series (coarser frequency) to exercise alignment
    rf_dates = pd.to_datetime(['2020-12-31'])
    rf_series = pd.Series([0.02], index=rf_dates)

    result = run_static_backtest_v1(
        returns_df,
        weights=weights,
        initial_wealth=initial_wealth,
        strategy='total_return',
        return_summary=True,
        rf_series=rf_series, 
        rf_allow_impute=True
    )

    # Metadata should indicate an aligned RF series was used in the multi-asset branch
    meta = result['Metadata']
    assert meta.get('RF Series Aligned', False) is True
    # Summary must be present and non-empty
    assert 'Summary' in result and not result['Summary'].empty


def test_cpi_provenance_external_series_multi_asset():
    # Monthly returns and quarterly CPI (coarser than monthly)
    dates = pd.date_range("2021-01-31", periods=3, freq="ME")
    returns_df = pd.DataFrame({'A':[0.01,0.02,0.03],'B':[0.00,0.01,0.01]}, index=dates)
    weights = pd.Series({'A':0.6,'B':0.4})
    initial_wealth = 1000.0
    # Quarterly CPI: indexes not matching returns_df
    cpi = pd.Series([100,102,104], index=pd.date_range('2021-03-31', periods=3, freq='QE'))

    # When CPI series does not cover the target dates and the caller
    # requests imputation, the engine should raise a clear ValueError
    # explaining CPI coverage / imputation is required. This keeps the
    # library conservative by default and requires explicit user action
    # to allow extrapolation/backfill in future.
    with pytest.raises(ValueError) as exc:
        run_static_backtest_v1(
            returns_df,
            weights=weights,
            initial_wealth=initial_wealth,
            strategy='accumulated',
            cashflows_df=pd.DataFrame({'A':[0.5,0.5,0.5],'B':[0.2,0.2,0.2]}, index=dates),
            real_returns=True,
            cpi_series=cpi,
            allow_cpi_impute=True,
            return_summary=True
        )

    msg = str(exc.value)
    # Error should mention CPI and either impute or coverage so users can
    # quickly understand the root cause.
    assert 'CPI' in msg
    assert ('imput' in msg.lower()) or ('coverage' in msg.lower())


def test_daily_returns_monthly_cpi_ffill_impute():
    """Daily returns with monthly CPI: request forward-fill imputation and
    verify the engine's real-wealth equals manual deflation using a
    manual reindex+ffill of the CPI series.
    """
    # Daily returns spanning two weeks
    rets_idx = pd.date_range('2020-01-01', periods=10, freq='D')
    returns_df = pd.DataFrame({'A': [0.001, 0.002, -0.001, 0.0, 0.003, 0.001, 0.0, -0.002, 0.002, 0.001]}, index=rets_idx)

    # Monthly CPI (month-ends) that covers the returns period
    cpi_idx = pd.date_range('2019-11-30', periods=3, freq='ME')
    cpi = pd.Series([100.0, 101.0, 102.0], index=cpi_idx, name='CPI')

    weights = pd.Series({'A': 1.0})

    result = run_static_backtest_v1(
        returns_df,
        weights=weights,
        initial_wealth=100.0,
        strategy='total_return',
        real_returns=True,
        cpi_series=cpi,
        cpi_resample_method='ffill',
        allow_cpi_impute=True,
        return_summary=False,
    )

    # Engine produced nominal and real wealth
    assert 'Wealth Path' in result
    assert 'Real Wealth Path' in result
    nominal = result['Wealth Path']
    real = result['Real Wealth Path']

    # Manual CPI mapping: reindex CPI to nominal index via forward-fill
    manual_cpi = cpi.reindex(nominal.index, method='ffill')
    # Manual real wealth: deflate nominal by CPI factor relative to start
    cpi_factor = manual_cpi / manual_cpi.iloc[0]
    expected_real = nominal / cpi_factor

    # Values should be equal (allow small numerical tolerance); ignore name metadata
    pd.testing.assert_series_equal(real, expected_real, check_names=False)