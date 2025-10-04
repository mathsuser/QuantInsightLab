
"""
Test suite for buy_and_hold_helpers.py.

This file provides direct, granular, and independent tests for all core helper functions used in the buy-and-hold backtest engine. It covers:
- Return strategy detection and validation
- Input alignment and contract enforcement for single- and multi-asset cases
- Return series extraction and error handling
- All edge cases and error paths for helper logic

These tests ensure that all input validation, alignment, and extraction logic is robust, reproducible, and independent of the top-level engine.

Author: Fatima Ezzahra Jabiri
Created: 2025-08-21
Updated: 2025-09-17
"""
import pytest
import sys
import pandas as pd
import numpy as np
from datetime import datetime
from src.strategy.buy_and_hold.helpers import (
    detect_return_strategy,
    validate_single_asset_columns,
    extract_return_series,
    STRATEGY_COLUMNS
)
from src.strategy.buy_and_hold.helpers import (
    validate_and_align_single_asset_input,
    validate_and_align_multi_asset_inputs, _infer_frequency_v1
)
from src.strategy.buy_and_hold.helpers import validate_and_align_multi_asset_inputs_v2 as validate_and_align_multi_asset_inputs_v1
from src.strategy.buy_and_hold.bnh_result import BnHVecResult
from src.strategy.buy_and_hold.static_buy_and_hold import run_static_backtest_v1



# === 1) _infer_frequency_v1 tests ===
def make_series(dates, vals=None):
    if vals is None:
        vals = np.zeros(len(dates))
    return pd.Series(vals, index=pd.DatetimeIndex(dates))


def test_infer_frequency_daily():
    idx = pd.date_range('2025-01-01', periods=10, freq='B')
    s = make_series(idx)
    assert _infer_frequency_v1(s) == 252


def test_infer_frequency_weekly():
    idx = pd.date_range('2025-01-05', periods=8, freq='W')
    s = make_series(idx)
    assert _infer_frequency_v1(s) == 52


def test_infer_frequency_monthly():
    idx = pd.date_range('2020-01-31', periods=12, freq='ME')
    s = make_series(idx)
    assert _infer_frequency_v1(s) == 12


def test_infer_frequency_quarterly():
    idx = pd.date_range('2018-03-31', periods=8, freq='QE')
    s = make_series(idx)
    assert _infer_frequency_v1(s) == 4


def test_infer_frequency_yearly():
    idx = pd.date_range('2000-12-31', periods=5, freq='YE')
    s = make_series(idx)
    assert _infer_frequency_v1(s) == 1


def test_infer_frequency_short_series_defaults_monthly():
    idx = pd.DatetimeIndex([pd.Timestamp('2025-01-31')])
    s = make_series(idx)
    print(_infer_frequency_v1(s))
    assert _infer_frequency_v1(s) == 12


def test_infer_frequency_irregular():
    # Irregular schedule with approx 3 days spacing -> should infer daily
    dates = [pd.Timestamp('2025-01-01'), pd.Timestamp('2025-01-03'), pd.Timestamp('2025-01-06')]
    s = make_series(dates)
    print(_infer_frequency_v1(s))
    # average delta ~2.5 days -> daily bucket
    assert _infer_frequency_v1(s) == 252


def test_infer_frequency_unsorted_index():
    idx = pd.date_range('2025-01-01', periods=5, freq='W')
    idx = idx[::-1]  # reverse order
    s = make_series(idx)
    assert _infer_frequency_v1(s) == 52

# 2)=== Risk Free rate alignment tests ===

from src.strategy.buy_and_hold.helpers import downsample_rf_compound, upsample_rf_log_interp

def test_downsample_rf_compound_simple():
    # daily rf for 4 days, target is 2-day periods
    idx = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"])
    rf = pd.Series([0.001, 0.002, -0.0005, 0.0015], index=idx)

    target = pd.to_datetime(["2020-01-02", "2020-01-04"])
    out = downsample_rf_compound(rf, target)

    # manual compounding
    f1 = (1 + 0.001) * (1 + 0.002) - 1
    f2 = (1 - 0.0005) * (1 + 0.0015) - 1

    assert np.allclose(out.iloc[0], f1)
    assert np.allclose(out.iloc[1], f2)


def test_upsample_rf_log_interp_simple():
    # monthly rf (first of month), upsample to daily (3 days) using log interp
    src_idx = pd.to_datetime(["2020-01-01", "2020-02-01"])
    # monthly effective rates
    rf = pd.Series([0.01, 0.012], index=src_idx)

    target = pd.to_datetime(["2020-01-01", "2020-01-16", "2020-02-01"])  # three sample points
    out = upsample_rf_log_interp(rf, target, allow_extrapolate=False)

    # check shapes
    assert len(out) == 3
    # basic sanity: rates should be finite and > -1
    assert (out > -1).all()
    assert out.notnull().all()


@pytest.fixture
def sample_basic_returns():
    """Create sample DataFrame with basic return strategy columns."""
    dates = pd.date_range('2024-01-01', periods=3, freq='ME')
    return pd.DataFrame({
        'Price Monthly Return': [0.01, 0.02, 0.03],
        'Price Index': [100, 102, 105],
        'Real Price Index': [98, 99, 101],
        'CPI': [1.0, 1.02, 1.03]
    }, index=dates)

@pytest.fixture
def sample_accumulated_returns():
    """Create sample DataFrame with accumulated return strategy columns."""
    dates = pd.date_range('2024-01-01', periods=3, freq='ME')
    return pd.DataFrame({
        'Price Monthly Return': [0.01, 0.02, 0.03],
        'Dividend': [0, 1, 2],
        'Price Index': [100, 102, 105],
        'Price+Div Nominal Wealth ($)': [100, 102, 105],
        'CPI': [1.0, 1.02, 1.03]
    }, index=dates)

@pytest.fixture
def sample_total_returns():
    """Create sample DataFrame with total return strategy columns."""
    dates = pd.date_range('2024-01-01', periods=3, freq='ME')
    return pd.DataFrame({
        'Total Monthly Return': [0.011, 0.022, 0.033],
        'Total Return Index': [100, 102, 105],
        'Real Total Return Index': [98, 99, 101],
        'CPI': [1.0, 1.02, 1.03]
    }, index=dates)

def test_detect_return_strategy(
    sample_basic_returns,
    sample_accumulated_returns,
    sample_total_returns
):
    """Test return strategy detection."""
    # Test basic strategy detection
    assert detect_return_strategy(sample_basic_returns) == 'basic'
    
    # Test accumulated strategy detection
    assert detect_return_strategy(sample_accumulated_returns) == 'accumulated'
    
    # Test total return strategy detection
    assert detect_return_strategy(sample_total_returns) == 'total_return'
    
    # Test strategy precedence (should return most complete strategy)
    combined_df = sample_total_returns.copy()
    combined_df['Price Monthly Return'] = 0.01
    combined_df['Price Index'] = 100
    assert detect_return_strategy(combined_df) == 'total_return'
    
    # Test invalid input
    invalid_df = pd.DataFrame({'Wrong Column': [1, 2, 3]})
    with pytest.raises(ValueError, match="No valid return strategy detected"):
        detect_return_strategy(invalid_df)

def test_detect_return_strategy_no_false_positive_on_substring():
    """Test detection logic does not have false positives on substrings."""
    # Column 'Pricey' should not match 'Price Monthly Return'
    df = pd.DataFrame({'Pricey': [0.01, 0.02, 0.03]}, index=pd.date_range('2024-01-01', periods=3, freq='ME'))
    with pytest.raises(ValueError, match="No valid return strategy detected"):
        detect_return_strategy(df)
    # Column 'TotalReturn' should not match 'Total Monthly Return'
    df2 = pd.DataFrame({'TotalReturn': [0.01, 0.02, 0.03]}, index=pd.date_range('2024-01-01', periods=3, freq='ME'))
    with pytest.raises(ValueError, match="No valid return strategy detected"):
        detect_return_strategy(df2)

def test_validate_single_asset_columns(
    sample_basic_returns,
    sample_accumulated_returns,
    sample_total_returns
):
    """Test column validation for each strategy."""
    # Test basic strategy validation
    is_valid, missing = validate_single_asset_columns(
        sample_basic_returns, 'basic'
    )
    assert is_valid
    assert not missing
    
    # Test accumulated strategy validation
    is_valid, missing = validate_single_asset_columns(
        sample_accumulated_returns, 'accumulated'
    )
    assert is_valid
    assert not missing
    
    # Test total return strategy validation
    is_valid, missing = validate_single_asset_columns(
        sample_total_returns, 'total_return'
    )
    assert is_valid
    assert not missing
    
    # Test with missing columns
    incomplete_df = sample_basic_returns.drop(columns=['Price Index'])
    is_valid, missing = validate_single_asset_columns(
        incomplete_df, 'basic'
    )
    assert not is_valid
    assert 'Price Index' in missing
    
    # Test with require_real=True
    is_valid, missing = validate_single_asset_columns(
        incomplete_df, 'basic', require_real=True
    )
    assert not is_valid
    # Only columns in STRATEGY_COLUMNS['equity']['basic']['required'] and ['optional'] with 'Real' in name are checked
    assert 'Price-Only Real Wealth ($)' in missing
    
    # Test invalid strategy
    with pytest.raises(ValueError, match="Unknown strategy"):
        validate_single_asset_columns(sample_basic_returns, 'invalid')

def test_extract_return_series(

    sample_basic_returns,
    sample_accumulated_returns,
    sample_total_returns
):
    """Test return series extraction."""
    # Test basic returns
    basic_rets = extract_return_series(sample_basic_returns, 'basic')
    assert isinstance(basic_rets, pd.Series)
    assert len(basic_rets) == 3
    np.testing.assert_array_almost_equal(
        basic_rets.values,
        sample_basic_returns['Price Monthly Return'].values
    )
    
    # Test accumulated returns (should combine price and principal)
    acc_rets = extract_return_series(sample_accumulated_returns, 'accumulated')
    expected_acc = (
        sample_accumulated_returns['Price Monthly Return']
    )
    np.testing.assert_array_almost_equal(
        acc_rets.values,
        expected_acc.values
    )
    
    # Test total returns
    total_rets = extract_return_series(sample_total_returns, 'total_return')
    np.testing.assert_array_almost_equal(
        total_rets.values,
        sample_total_returns['Total Monthly Return'].values
    )
    
    # Test auto-detection
    auto_rets = extract_return_series(sample_total_returns)
    assert isinstance(auto_rets, pd.Series)
    np.testing.assert_array_almost_equal(
        auto_rets.values,
        sample_total_returns['Total Monthly Return'].values
    )
    
    # Test real returns
    real_rets = extract_return_series(
        sample_total_returns,
        'total_return',
        real_returns=True
    )
    assert isinstance(real_rets, pd.Series)
    # Verify real return calculation
    nominal_rets = sample_total_returns['Total Monthly Return']
    cpi = sample_total_returns['CPI']
    cpi_factor = cpi / cpi.shift(1)
    expected_real = (1 + nominal_rets) / cpi_factor.fillna(1) - 1
    np.testing.assert_array_almost_equal(
        real_rets.values[1:],  # Skip first value due to CPI shift
        expected_real.values[1:]
    )
    
    # Test Series input
    series_input = pd.Series([0.01, 0.02, 0.03], name='Returns')
    series_rets = extract_return_series(series_input)
    assert isinstance(series_rets, pd.Series)
    assert series_rets.name == 'Returns'
    
    # Test invalid input
    with pytest.raises(ValueError, match="Missing required columns|No valid return strategy detected"):
        extract_return_series(pd.DataFrame({'Wrong': [1, 2, 3]}))


def test_compute_yields_single_and_multi_asset():
    """Test _compute_yields for both single-asset and multi-asset cases."""
    from src.strategy.buy_and_hold.helpers import _compute_yields
    # Single-asset case
    idx = pd.date_range('2024-01-01', periods=3, freq='ME')
    principal = pd.Series([100, 101, 102], index=idx, name='Principal')
    sleeve = pd.Series([100, 102, 105], index=idx, name='Sleeve')
    # Simulate cashflow as diff of accumulated
    accumulated = pd.Series([0, 1, 2], index=idx, name='Accum')
    cashflow = accumulated.diff().fillna(0)
    # Single-asset: weights/drifted_weights = None
    per_asset_yield, portfolio_yield = _compute_yields(
        principal, sleeve, cashflow, None, None, yield_basis="sleeve"
    )
    # Should return 1-col DataFrame and Series
    assert isinstance(per_asset_yield, pd.DataFrame)
    assert per_asset_yield.shape[1] == 1
    assert isinstance(portfolio_yield, pd.Series)
    # Portfolio yield should equal per-asset yield
    np.testing.assert_array_almost_equal(
        per_asset_yield.iloc[:, 0].values, portfolio_yield.values
    )

    # Multi-asset case
    principal_df = pd.DataFrame({
        'A': [100, 101, 102],
        'B': [200, 202, 205]
    }, index=idx)
    sleeve_df = pd.DataFrame({
        'A': [100, 102, 105],
        'B': [200, 203, 207]
    }, index=idx)
    cashflow_df = pd.DataFrame({
        'A': [0, 1, 1],
        'B': [0, 2, 2]
    }, index=idx)
    drifted_weights = pd.DataFrame({
        'A': [0.5, 0.5, 0.5],
        'B': [0.5, 0.5, 0.5]
    }, index=idx)
    weights_aligned = pd.Series({'A': 0.5, 'B': 0.5})
    per_asset_yield2, portfolio_yield2 = _compute_yields(
        principal_df, sleeve_df, cashflow_df, drifted_weights, weights_aligned, yield_basis="sleeve"
    )
    # Should return 2-col DataFrame and Series
    assert isinstance(per_asset_yield2, pd.DataFrame)
    assert per_asset_yield2.shape[1] == 2
    assert isinstance(portfolio_yield2, pd.Series)
    # Portfolio yield should be weighted sum of per-asset yields
    expected_portfolio_yield = (per_asset_yield2 * drifted_weights.shift(1).fillna(weights_aligned)).sum(axis=1)
    np.testing.assert_array_almost_equal(
        portfolio_yield2.values, expected_portfolio_yield.values
    )


def test_compute_real_wealth_path_all_cases():
    """Test compute_real_wealth_path for all supported cases and error handling."""
    from src.strategy.buy_and_hold.helpers import compute_real_wealth_path
    idx = pd.date_range('2024-01-31', periods=3, freq='ME')
    # --- total_return/basic (single-asset) ---
    nominal_wealth = pd.Series([100, 110, 120], index=idx, name='Wealth ($100)')
    cpi = pd.Series([1.0, 1.05, 1.10], index=idx, name='CPI')
    # start base
    real_wealth, base_date, cpi_source = compute_real_wealth_path(nominal_wealth, cpi, real_base="start", strategy="total_return")
    expected = nominal_wealth / (cpi / cpi.iloc[0])
    np.testing.assert_allclose(real_wealth.values, expected.values)
    assert base_date == idx[0]
    assert cpi_source == "DataFrame Column"
    # end base
    real_wealth2, base_date2, _ = compute_real_wealth_path(nominal_wealth, cpi, real_base="end", strategy="basic")
    expected2 = nominal_wealth / (cpi / cpi.iloc[-1])
    np.testing.assert_allclose(real_wealth2.values, expected2.values)
    assert base_date2 == idx[-1]
    # custom date base (pass as string)
    real_wealth3, base_date3, _ = compute_real_wealth_path(nominal_wealth, cpi, real_base=str(idx[1]), strategy="total_return")
    expected3 = nominal_wealth / (cpi / cpi.iloc[1])
    np.testing.assert_allclose(real_wealth3.values, expected3.values)
    assert base_date3 == idx[1]

    # --- accumulated (single-asset) ---
    principal_path = pd.Series([100, 105, 110], index=idx)
    acc_cashflow = pd.Series([0, 2, 4], index=idx)
    # real wealth = (principal/CPI_factor) + (accum/CPI_factor)
    real_wealth_acc, _, _ = compute_real_wealth_path(
        nominal_wealth, cpi, real_base="start", principal_path=principal_path, accumulated_component=acc_cashflow, strategy="accumulated"
    )
    cpi_factor = cpi / cpi.iloc[0]
    expected_acc = (principal_path / cpi_factor) + (acc_cashflow / cpi_factor)
    np.testing.assert_allclose(real_wealth_acc.values, expected_acc.values)

    # --- multi-asset (DataFrame input) ---
    nominal_wealth_df = pd.DataFrame({
        'A': [100, 110, 120],
        'B': [200, 210, 220]
    }, index=idx)
    real_wealth_df, _, _ = compute_real_wealth_path(nominal_wealth_df, cpi, real_base="start", strategy="total_return")
    expected_df = nominal_wealth_df.divide(cpi / cpi.iloc[0], axis=0)
    np.testing.assert_allclose(real_wealth_df.values, expected_df.values)

    # --- error cases ---
    # No CPI
    with pytest.raises(ValueError, match="CPI series must be provided"):
        compute_real_wealth_path(nominal_wealth, None)
    # NaN in CPI
    cpi_nan = cpi.copy()
    cpi_nan.iloc[1] = np.nan
    with pytest.raises(ValueError, match="CPI series has missing values"):
        compute_real_wealth_path(nominal_wealth, cpi_nan)
    # Non-positive CPI
    cpi_neg = cpi.copy()
    cpi_neg.iloc[1] = 0.0
    with pytest.raises(ValueError, match="CPI values must be positive"):
        compute_real_wealth_path(nominal_wealth, cpi_neg)
    # Invalid real_base
    with pytest.raises(ValueError, match="Invalid real_base"):
        compute_real_wealth_path(nominal_wealth, cpi, real_base=123)
    # real_base date not found
    with pytest.raises(ValueError, match="Invalid real_base: 2023-12-31"):
        compute_real_wealth_path(nominal_wealth, cpi, real_base="2023-12-31")


# === Multi-Asset Input Validation: Invalid Cases ===


def test_validate_and_align_multi_asset_inputs_invalid_cases():
    idx = pd.date_range('2024-01-31', periods=3, freq='ME')
    # 1. DataFrame with random, non-contract columns (multi-asset)
    # Skipped: semantic contract is not enforced at this layer yet

    # 2. DataFrame with some, but not all, required columns for a multi-asset strategy
    # Skipped: semantic contract is not enforced at this layer yet (future enhancement)
    # df_missing = pd.DataFrame({'Asset1 Return': [0.01,0.02,0.03], 'Asset2 Index': [100,101,102]}, index=idx)
    # weights2 = pd.Series([0.5, 0.5], index=['Asset1 Return', 'Asset2 Index'])
    # with pytest.raises(ValueError):
    #     validate_and_align_multi_asset_inputs(df_missing, weights2)

    # 3. DataFrame with inconsistent columns across assets
    # Skipped: semantic contract is not enforced at this layer yet (future enhancement)
    # df_inconsistent = pd.DataFrame({
    #     'Asset1 Return': [0.01,0.02,0.03],
    #     'Asset1 Index': [100,101,102],
    #     'Asset2 Return': [0.02,0.01,0.03]
    # }, index=idx)
    # weights3 = pd.Series([1/3, 1/3, 1/3], index=['Asset1 Return', 'Asset1 Index', 'Asset2 Return'])
    # with pytest.raises(ValueError):
    #     validate_and_align_multi_asset_inputs(df_inconsistent, weights3)

    # 4. DataFrame with duplicate or ambiguous asset names
    # Skipped: semantic contract is not enforced at this layer yet (future enhancement)
    # df_dup = pd.DataFrame(np.random.randn(3,2), columns=['Asset', 'Asset'], index=idx)
    # weights_dup = pd.Series([0.5, 0.5], index=['Asset', 'Asset'])
    # with pytest.raises(ValueError):
    #     validate_and_align_multi_asset_inputs(df_dup, weights_dup)

    # 5. DataFrame with correct columns but non-DatetimeIndex
    df_non_dt = pd.DataFrame({'A': [0.01,0.02,0.03], 'B': [0.02,0.01,0.03]}, index=[1,2,3])
    weights4 = pd.Series([0.5, 0.5], index=['A', 'B'])
    with pytest.raises(TypeError):
        validate_and_align_multi_asset_inputs(df_non_dt, weights4)

    # 6. DataFrame with correct columns but empty (no rows)
    df_empty = pd.DataFrame({'A': [], 'B': []}, index=pd.DatetimeIndex([]))
    weights5 = pd.Series([0.5, 0.5], index=['A', 'B'])
    with pytest.raises(ValueError):
        validate_and_align_multi_asset_inputs(df_empty, weights5)

    # 7. DataFrame with NaNs in required columns (not just leading NaN)
    df_nans = pd.DataFrame({'A': [0.01, np.nan, 0.03], 'B': [0.02, 0.01, 0.03]}, index=idx)
    weights6 = pd.Series([0.5, 0.5], index=['A', 'B'])
    with pytest.raises(ValueError):
        validate_and_align_multi_asset_inputs(df_nans, weights6)

    # 8. DataFrame with correct columns but index not at required frequency (e.g., daily)
    idx_daily = pd.date_range('2024-01-01', periods=3, freq='D')
    df_daily = pd.DataFrame({'A': [0.01,0.02,0.03], 'B': [0.02,0.01,0.03]}, index=idx_daily)
    weights7 = pd.Series([0.5, 0.5], index=['A', 'B'])
    with pytest.raises(ValueError):
        validate_and_align_multi_asset_inputs(df_daily, weights7)

    # 9. Weights do not sum to 1
    df_valid = pd.DataFrame({'A': [0.01,0.02,0.03], 'B': [0.02,0.01,0.03]}, index=idx)
    weights8 = pd.Series([0.6, 0.5], index=['A', 'B'])
    with pytest.raises(ValueError):
        validate_and_align_multi_asset_inputs(df_valid, weights8)

    # 10. Weights missing value for an asset
    weights9 = pd.Series([1.0], index=['A'])
    with pytest.raises(ValueError):
        validate_and_align_multi_asset_inputs(df_valid, weights9)

    # 11. Cashflows DataFrame with index mismatch
    cashflows_bad_idx = pd.DataFrame({'A': [0,0,0], 'B': [0,0,0]}, index=idx_daily)
    with pytest.raises(ValueError):
        validate_and_align_multi_asset_inputs(df_valid, weights4, cashflows_df=cashflows_bad_idx)

    # 12. Cashflows DataFrame with columns mismatch
    cashflows_bad_cols = pd.DataFrame({'A': [0,0,0], 'C': [0,0,0]}, index=idx)
    with pytest.raises(ValueError):
        validate_and_align_multi_asset_inputs(df_valid, weights4, cashflows_df=cashflows_bad_cols)

    # 13. Cashflows DataFrame with NaNs
    cashflows_nans = pd.DataFrame({'A': [0, np.nan, 0], 'B': [0,0,0]}, index=idx)
    with pytest.raises(ValueError):
        validate_and_align_multi_asset_inputs(df_valid, weights4, cashflows_df=cashflows_nans)

    # 14. CPI series with index mismatch
    cpi_bad_idx = pd.Series([1.0,1.01,1.02], index=idx_daily)
    with pytest.raises(ValueError):
        validate_and_align_multi_asset_inputs(df_valid, weights4, cpi_series=cpi_bad_idx)

    # 15. CPI series with NaNs
    cpi_nans = pd.Series([1.0, np.nan, 1.02], index=idx)
    with pytest.raises(ValueError):
        validate_and_align_multi_asset_inputs(df_valid, weights4, cpi_series=cpi_nans)

    # 16. CPI series with non-positive values
    cpi_nonpos = pd.Series([1.0, 0.0, 1.02], index=idx)
    with pytest.raises(ValueError):
        validate_and_align_multi_asset_inputs(df_valid, weights4, cpi_series=cpi_nonpos)


def test_validate_and_align_multi_asset_inputs_v1_daily_cashflows_sum_and_missing_cols():
    """Daily cashflows should be summed into monthly return periods and missing columns added as zeros."""
    returns_idx = pd.date_range('2024-01-31', periods=3, freq='ME')
    returns_df = pd.DataFrame({'A': [0.01, 0.02, 0.03], 'B': [0.02, 0.01, 0.03]}, index=returns_idx)
    weights = pd.Series([0.5, 0.5], index=['A', 'B'])

    # Cashflows provided at daily granularity and only for column 'A'
    cf_index = pd.DatetimeIndex([
        pd.Timestamp('2024-01-15'), pd.Timestamp('2024-01-25'),
        pd.Timestamp('2024-02-10'), pd.Timestamp('2024-03-05')
    ])
    cashflows_df = pd.DataFrame({'A': [10.0, 20.0, 30.0, 40.0]}, index=cf_index)

    _, _, cf_aligned, cpi_out, rf_out = validate_and_align_multi_asset_inputs_v1(returns_df, weights, cashflows_df=cashflows_df)

    # Expect: Jan = 10+20, Feb = 30, Mar = 40; column B should be present as zeros
    expected = pd.DataFrame({'A': [30.0, 30.0, 40.0], 'B': [0.0, 0.0, 0.0]}, index=returns_idx)
    pd.testing.assert_frame_equal(cf_aligned, expected)


def test_validate_and_align_multi_asset_inputs_v1_weekly_cashflows_sum():
    """Weekly cashflows should be summed into monthly return periods."""
    returns_idx = pd.date_range('2024-01-31', periods=2, freq='ME')
    returns_df = pd.DataFrame({'A': [0.01, 0.02]}, index=returns_idx)
    weights = pd.Series([1.0], index=['A'])

    # Weekly cashflows occurring twice in Jan and once in Feb
    cf_index = pd.DatetimeIndex([pd.Timestamp('2024-01-03'), pd.Timestamp('2024-01-24'), pd.Timestamp('2024-02-14')])
    cashflows_df = pd.DataFrame({'A': [5.0, 7.0, 11.0]}, index=cf_index)

    _, _, cf_aligned, cpi_out, rf_out = validate_and_align_multi_asset_inputs_v1(returns_df, weights, cashflows_df=cashflows_df)

    expected = pd.DataFrame({'A': [12.0, 11.0]}, index=returns_idx)
    # do not check columns name since it may differ
    pd.testing.assert_frame_equal(cf_aligned, expected, check_names=False)


def test_validate_and_align_multi_asset_inputs_v1_quarterly_coarse_to_monthly_assignment():
    """Quarterly (coarser) cashflows should be assigned to the containing month rather than prorated."""
    returns_idx = pd.date_range('2024-01-31', periods=3, freq='ME')
    returns_df = pd.DataFrame({'A': [0.01, 0.02, 0.03]}, index=returns_idx)
    weights = pd.Series([1.0], index=['A'])

    # Quarterly cashflow occurs on quarter end (Mar 31) and should map to March bucket
    cf_index = pd.DatetimeIndex([pd.Timestamp('2024-03-31')])
    cashflows_df = pd.DataFrame({'A': [100.0]}, index=cf_index)

    _, _, cf_aligned, cpi_out, rf_out = validate_and_align_multi_asset_inputs_v1(returns_df, weights, cashflows_df=cashflows_df)

    expected = pd.DataFrame({'A': [0.0, 0.0, 100.0]}, index=returns_idx)
    pd.testing.assert_frame_equal(cf_aligned, expected)


def test_validate_and_align_multi_asset_inputs_v1_boundary_cashflow_maps_to_month_end():
    """A cashflow exactly on month-end should be assigned to that month bucket."""
    returns_idx = pd.date_range('2024-01-31', periods=3, freq='ME')
    returns_df = pd.DataFrame({'A': [0.01, 0.02, 0.03]}, index=returns_idx)
    weights = pd.Series([1.0], index=['A'])

    # Cashflow occurs exactly on month-end for Feb
    cf_index = pd.DatetimeIndex([pd.Timestamp('2024-02-29')])
    cashflows_df = pd.DataFrame({'A': [123.0]}, index=cf_index)

    _, _, cf_aligned, cpi_out, rf_out = validate_and_align_multi_asset_inputs_v1(returns_df, weights, cashflows_df=cashflows_df)

    expected = pd.DataFrame({'A': [0.0, 123.0, 0.0]}, index=returns_idx)
    pd.testing.assert_frame_equal(cf_aligned, expected)


# RF alignment tests with various scenarios
def make_returns_monthly(start='2020-01-31', periods=3):
    idx = pd.date_range(start=start, periods=periods, freq='ME')
    df = pd.DataFrame({ 'A': [0.01, 0.02, -0.005], 'B': [0.015, 0.01, 0.0]}, index=idx)
    return df


def test_rf_pass_through_when_aligned():
    rets = make_returns_monthly()
    rf_idx = rets.index.copy()
    rf = pd.Series([0.001, 0.0012, 0.0008], index=rf_idx)

    out = validate_and_align_multi_asset_inputs_v1(returns_df=rets, weights=np.array([0.5,0.5]), rf_series=rf, return_diagnostics=True)
    returns_out, weights_out, cashflows_out, cpi_out, rf_out, diag = out

    # rf should be unchanged
    assert rf_out.equals(rf)
    assert diag.get('rf_resampling_method') == 'native'


def test_rf_downsample_compound_daily_to_monthly():
    rets = make_returns_monthly()
    # create daily rf across the three months (simple repeating pattern)
    daily_idx = pd.date_range(start='2020-01-01', end='2020-03-31', freq='D')
    # small daily rates ~0.0001
    rf_daily = pd.Series(0.0001, index=daily_idx)

    out = validate_and_align_multi_asset_inputs_v1(returns_df=rets, weights=np.array([0.5,0.5]), rf_series=rf_daily, return_diagnostics=True)
    returns_out, weights_out, cashflows_out, cpi_out, rf_out, diag = out

    # rf_out length should equal monthly rets
    assert len(rf_out) == len(rets)
    assert diag.get('rf_resampling_method') == 'compound_down'
    # compounded monthly factor > single-day rate
    assert (rf_out > 0).all()


def test_rf_upsample_log_interp_monthly_to_daily_allow_impute():
    # returns are daily (3 days), rf is monthly (2 points) -> need upsample
    rets_idx = pd.to_datetime(['2020-01-01', '2020-01-16', '2020-02-01'])
    rets = pd.DataFrame({'A':[0.001,0.002,0.001]}, index=rets_idx)

    rf_src_idx = pd.to_datetime(['2020-01-01','2020-02-01'])
    rf = pd.Series([0.01, 0.012], index=rf_src_idx)

    out = validate_and_align_multi_asset_inputs_v1(returns_df=rets, weights=np.array([1.0]), rf_series=rf, allow_cpi_impute=True, return_diagnostics=True)
    returns_out, weights_out, cashflows_out, cpi_out, rf_out, diag = out

    assert len(rf_out) == len(rets)
    assert diag.get('rf_resampling_method') == 'log_interp_up' or diag.get('rf_resampling_method') == 'log_interp'
    assert diag.get('rf_imputed') is True
    assert rf_out.notnull().all()


# CPI alignment tests with various scenarios


def make_returns_index_monthly():
    return pd.date_range('2020-01-31', periods=6, freq='ME')


def make_monthly_cpi():
    idx = pd.date_range('2019-12-31', periods=7, freq='ME')
    # simple increasing CPI
    return pd.Series(100 + np.arange(len(idx)), index=idx, name='CPI')


def test_cpi_native_default_does_not_upsample():
    rets_idx = make_returns_index_monthly()
    returns_df = pd.DataFrame({'A': [0.01, 0.02, -0.005, 0.03, 0.01, 0.0]}, index=rets_idx)
    cpi = make_monthly_cpi()
    # default behaviour: native, should not raise and should return same series when return_diagnostics=True
    r, w, cf, cpi_aligned, rf_aligned, diag = validate_and_align_multi_asset_inputs_v1(returns_df, np.array([1.0]), cpi_series=cpi, return_diagnostics=True)
    assert diag['cpi_resampling_method'] == 'native'
    assert diag['cpi_imputed'] is False
    assert cpi_aligned.equals(cpi)


def test_cpi_ffill_upsamples_when_allowed():
    rets_idx = pd.date_range('2020-01-01', periods=90, freq='D')
    returns_df = pd.DataFrame({'A': np.random.normal(0, 0.01, size=len(rets_idx))}, index=rets_idx)
    monthly_cpi = make_monthly_cpi()
    # request ffill with allow_impute True
    r, w, cf, cpi_aligned, rf_aligned, diag = validate_and_align_multi_asset_inputs_v1(returns_df, np.array([1.0]), cpi_series=monthly_cpi, cpi_resample_method='ffill', allow_cpi_impute=True, return_diagnostics=True)
    # aligned CPI index should match returns_df.index
    assert isinstance(cpi_aligned.index, pd.DatetimeIndex)
    assert cpi_aligned.index.equals(returns_df.index)
    # intra-month CPI should be constant (forward-filled) for at least one month window
    month = returns_df.index[0].month
    mask = cpi_aligned.index.month == month
    assert cpi_aligned.loc[mask].nunique() == 1



# === Single-Asset Input Validation: Invalid Cases ===
def test_validate_and_align_single_asset_input_invalid_cases():
    idx = pd.date_range('2024-01-31', periods=3, freq='ME')

    # === The following tests check for semantic contract (required column names),
    # which is enforced at the engine level, not in the helper. These are commented out
    # and retained as future enhancements if semantic contract is added to the helper.
    #
    # # 1. DataFrame with random, non-contract columns
    # df_random = pd.DataFrame({'Random': [1, 2, 3]}, index=idx)
    # with pytest.raises(ValueError):
    #     validate_and_align_single_asset_input(df_random)

    # # 4. DataFrame with wrong column names
    # df2 = pd.DataFrame({'Price': [100, 101, 102], 'Return': [0.01, 0.02, 0.03]}, index=idx)
    # with pytest.raises(ValueError):
    #     validate_and_align_single_asset_input(df2)

    # 2. Empty DataFrame
    with pytest.raises(ValueError):
        validate_and_align_single_asset_input(pd.DataFrame())

    # 3. Series without datetime index
    s = pd.Series([0.01, 0.02, 0.03])
    with pytest.raises(ValueError):
        validate_and_align_single_asset_input(s)

    # 5. DataFrame with non-month-end index
    idx_daily = pd.date_range('2024-01-01', periods=3, freq='D')
    df_daily = pd.DataFrame({'Price Monthly Return': [0.01, 0.02, 0.03]}, index=idx_daily)
    with pytest.raises(ValueError):
        validate_and_align_single_asset_input(df_daily)

    # 6. DataFrame with NaNs in main return column (not just leading NaN)
    df_nans = pd.DataFrame({'Price Monthly Return': [0.01, np.nan, 0.03], 'Price Index': [100, 101, 102]}, index=idx)
    with pytest.raises(ValueError):
        validate_and_align_single_asset_input(df_nans)

    # 7. DataFrame with NaNs in other float columns
    df_nans2 = pd.DataFrame({'Price Monthly Return': [0.01, 0.02, 0.03], 'Price Index': [100, np.nan, 102]}, index=idx)
    with pytest.raises(ValueError):
        validate_and_align_single_asset_input(df_nans2)

    # 8. real_returns=True but no CPI
    df_valid = pd.DataFrame({'Price Monthly Return': [0.01, 0.02, 0.03], 'Price Index': [100, 101, 102]}, index=idx)
    with pytest.raises(ValueError):
        validate_and_align_single_asset_input(df_valid, real_returns=True)




# Place the test at the top level, with all setup and assertions inside
def test_compute_summary_layers_multi():
    """Test compute_summary_layers_multi for multi-asset result dicts, both accumulated and non-accumulated."""
    import pandas as pd
    from src.strategy.buy_and_hold.helpers import compute_summary_layers_multi
    idx = pd.date_range('2024-01-31', periods=3, freq='ME')
    # Nominal wealth path (portfolio)
    wealth = pd.Series([100, 110, 120], index=idx, name='Wealth ($100)')
    # Principal and cashflow for accumulated
    principal = pd.Series([100, 105, 110], index=idx)
    acc_cashflow = pd.Series([0, 2, 4], index=idx)
    # CPI for real returns
    cpi = pd.Series([1.0, 1.05, 1.10], index=idx, name='CPI')

    # --- Accumulated strategy ---
    md = {
        "Strategy": "accumulated",
        "Asset Type": "equity"
    }
    result_dict = {
        "Wealth Path": wealth,
        "Principal Path": principal,
        "Accumulated Cashflow": acc_cashflow,
        "Metadata": md
    }
    # Test with real_returns True
    layers = compute_summary_layers_multi(result_dict, cpi_used=cpi, real_returns=True, real_base="start")
    assert "Real Wealth ($)" in layers
    assert "Real Monthly Return" in layers
    assert "Period Cashflow ($)" in layers
    assert "Nominal Income Yield" in layers
    assert "Real Income Yield" in layers
    np.testing.assert_allclose(layers["Period Cashflow ($)"].values, [0, 2, 2])
    np.testing.assert_allclose(layers["Nominal Income Yield"].values, [0, 2/105, 2/110])
    # Test with real_returns False
    layers_nom = compute_summary_layers_multi(result_dict, cpi_used=None, real_returns=False, real_base="start")
    assert "Real Wealth ($)" not in layers_nom
    assert "Period Cashflow ($)" in layers_nom
    assert "Nominal Income Yield" in layers_nom

    # --- Non-accumulated strategy (e.g., total_return) ---
    md_tr = {
        "Strategy": "total_return",
        "Asset Type": "equity"
    }
    result_dict_tr = {
        "Wealth Path": wealth,
        "Metadata": md_tr
    }
    # With real_returns True
    layers_tr = compute_summary_layers_multi(result_dict_tr, cpi_used=cpi, real_returns=True, real_base="start")
    assert "Real Wealth ($)" in layers_tr
    assert "Real Monthly Return" in layers_tr
    assert "Period Cashflow ($)" not in layers_tr
    assert "Nominal Income Yield" not in layers_tr
    assert "Real Income Yield" not in layers_tr
    # With real_returns False
    layers_tr_nom = compute_summary_layers_multi(result_dict_tr, cpi_used=None, real_returns=False, real_base="start")
    assert "Real Wealth ($)" not in layers_tr_nom
    assert "Period Cashflow ($)" not in layers_tr_nom


# === Direct test for compute_summary_layers_single ===
def test_compute_summary_layers_single():
    """Test compute_summary_layers_single for single-asset result dicts, both accumulated and non-accumulated."""
    from src.strategy.buy_and_hold.helpers import compute_summary_layers_single
    idx = pd.date_range('2024-01-31', periods=3, freq='ME')
    # Nominal wealth path (single asset)
    wealth = pd.Series([100, 110, 120], index=idx, name='Wealth ($100)')
    # Returns
    rets = pd.Series([0.01, 0.02, 0.03], index=idx, name='Returns')
    # Principal and cashflow for accumulated
    principal = pd.Series([100, 105, 110], index=idx)
    acc_cashflow = pd.Series([0, 2, 4], index=idx)
    # CPI for real returns
    cpi = pd.Series([1.0, 1.05, 1.10], index=idx, name='CPI')

    # --- Accumulated strategy ---
    strategy = "accumulated"
    asset_type = "equity"
    layers = compute_summary_layers_single(
        wealth, rets, real_returns=True, real_base="start", cpi_used=cpi,
        strategy=strategy, asset_type=asset_type, principal_path=principal, acc_cashflow=acc_cashflow
    )
    assert "Real Wealth ($)" in layers
    assert "Real Monthly Return" in layers
    assert "Period Cashflow ($)" in layers
    assert "Nominal Dividend Yield" in layers
    assert "Real Dividend Yield" in layers
    # Check values
    np.testing.assert_allclose(layers["Period Cashflow ($)"].values, [0, 2, 2])
    np.testing.assert_allclose(layers["Nominal Dividend Yield"].values, [0, 2/105, 2/110])
    # Test with real_returns False
    layers_nom = compute_summary_layers_single(
        wealth, rets, real_returns=False, real_base="start", cpi_used=None,
        strategy=strategy, asset_type=asset_type, principal_path=principal, acc_cashflow=acc_cashflow
    )
    assert "Real Wealth ($)" not in layers_nom
    assert "Period Cashflow ($)" in layers_nom
    assert "Nominal Dividend Yield" in layers_nom

    # --- Non-accumulated strategy (e.g., total_return) ---
    strategy_tr = "total_return"
    layers_tr = compute_summary_layers_single(
        wealth, rets, real_returns=True, real_base="start", cpi_used=cpi,
        strategy=strategy_tr, asset_type=asset_type
    )
    assert "Real Wealth ($)" in layers_tr
    assert "Real Monthly Return" in layers_tr
    assert "Period Cashflow ($)" not in layers_tr
    assert "Nominal Dividend Yield" not in layers_tr
    assert "Real Dividend Yield" not in layers_tr
    # With real_returns False
    layers_tr_nom = compute_summary_layers_single(
        wealth, rets, real_returns=False, real_base="start", cpi_used=None,
        strategy=strategy_tr, asset_type=asset_type
    )
    assert "Real Wealth ($)" not in layers_tr_nom
    assert "Period Cashflow ($)" not in layers_tr_nom





def test_from_legacy_dict_mapping_and_metadata_flags():
    # Build a minimal legacy-style result dict
    dates = pd.date_range('2020-01-31', periods=3, freq='ME')
    anchor = dates[0] - pd.offsets.MonthEnd(1)
    all_idx = pd.DatetimeIndex([anchor, *dates])

    legacy = {
        'Wealth Path': pd.Series([100.0, 101.0, 102.0, 103.0], index=all_idx),
        'Portfolio Returns': pd.Series([0.0, 0.01, 0.0099, 0.0098], index=all_idx),
        'Weights': pd.DataFrame([[0.6, 0.4], [0.6,0.4],[0.6,0.4],[0.6,0.4]], index=all_idx, columns=['A','B']),
        'Contributions': pd.DataFrame(np.zeros((4,2)), index=all_idx, columns=['A','B']),
        'Per Asset Capital': pd.DataFrame(np.zeros((4,2)), index=all_idx, columns=['A','B']),
        'Per Asset Income': pd.DataFrame(np.zeros((4,2)), index=all_idx, columns=['A','B']),
        'Summary': pd.DataFrame({'Asset':['Portfolio'], 'Annualized Return':[0.05]}),
        'Metadata': {'Strategy':'total_return'}
    }

    res = BnHVecResult.from_legacy_dict(legacy)
    # Basic attribute mapping
    assert isinstance(res, BnHVecResult)
    assert res.wealth.equals(legacy['Wealth Path'])
    assert res.returns.equals(legacy['Portfolio Returns'])
    assert res.weights.equals(legacy['Weights'])
    assert res.contrib.equals(legacy['Contributions'])
    assert res.per_asset_capital.equals(legacy['Per Asset Capital'])
    assert res.per_asset_income.equals(legacy['Per Asset Income'])
    assert isinstance(res.summary, pd.DataFrame)
    # Metadata flags
    assert res.metadata.get('_adapter_converted', False) is True
    assert '_adapter_missing' not in res.metadata


def test_engine_returns_dataclass_when_opt_in():
    # Small synthetic returns (single-asset) to exercise the engine
    dates = pd.date_range('2020-01-01', periods=4, freq='D')
    df = pd.DataFrame({'A':[0.001, 0.0, -0.001, 0.002]}, index=dates)
    weights = pd.Series({'A':1.0})

    res = run_static_backtest_v1(
        df,
        weights=weights,
        initial_wealth=100.0,
        strategy='total_return',
        return_result_dataclass=True,
    )

    assert isinstance(res, BnHVecResult)
    # Check key attributes exist and have expected types
    assert hasattr(res, 'wealth') and isinstance(res.wealth, pd.Series)
    assert hasattr(res, 'returns') and isinstance(res.returns, pd.Series)
    assert hasattr(res, 'metadata') and isinstance(res.metadata, dict)
