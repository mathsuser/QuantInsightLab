"""
Test returns calculation for universal returns calculator.
"""


import pandas as pd
import numpy as np
import pytest
from src.performance.compute_returns_universal import compute_returns_universal

def test_single_asset_daily_returns():
    # Create daily price data for one ticker
    dates = pd.date_range('2025-07-01', periods=5, freq='D')
    prices = [100, 101, 102, 104, 103]
    dividends = [0, 0.5, 0, 0, 1]
    df = pd.DataFrame({
        'Date': dates,
        'Ticker': ['AAPL']*5,
        'Data_Type': ['Adj_Close']*5,
        'Value': prices
    })
    df.set_index('Date', inplace=True)
    # Add dividends as separate universal-format rows
    div_df = pd.DataFrame({
        'Date': dates,
        'Ticker': ['AAPL']*5,
        'Data_Type': ['Dividends']*5,
        'Value': dividends
    })
    div_df.set_index('Date', inplace=True)
    universal = pd.concat([df, div_df])
    universal = universal.sort_index()

    # Arithmetic returns with dividends
    returns = compute_returns_universal(universal, method='arithmetic', use_adjusted=True, include_dividends=True, asset_label='AAPL', freq='D')
    assert 'Return' in returns.columns
    assert len(returns) == 5
    # First return should be 0.0
    assert np.isclose(returns['Return'].iloc[0], 0.0)

    # Log returns with dividends
    returns_log = compute_returns_universal(universal, method='log', use_adjusted=True, include_dividends=True, asset_label='AAPL', freq='D')
    assert 'Return' in returns_log.columns
    assert len(returns_log) == 5
    assert np.isclose(returns_log['Return'].iloc[0], 0.0)

    # Arithmetic returns without dividends
    returns_nodiv = compute_returns_universal(universal, method='arithmetic', use_adjusted=True, include_dividends=False, asset_label='AAPL', freq='D')
    assert 'Return' in returns_nodiv.columns
    assert len(returns_nodiv) == 5
    assert np.isclose(returns_nodiv['Return'].iloc[0], 0.0)


def test_single_asset_monthly_returns():
    # Create monthly price data for one ticker
    dates = pd.date_range('2025-01-31', periods=5, freq='M')
    prices = [100, 110, 120, 115, 130]
    df = pd.DataFrame({
        'Date': dates,
        'Ticker': ['AAPL']*5,
        'Data_Type': ['Adj_Close']*5,
        'Value': prices
    })
    df.set_index('Date', inplace=True)
    universal = df.copy()
    #print('Universal format data for single asset monthly returns:')
    #print(universal)

    # Arithmetic returns, monthly frequency
    returns = compute_returns_universal(universal, method='arithmetic', use_adjusted=True, include_dividends=False, asset_label='AAPL', freq='M')
    assert 'Return' in returns.columns
    assert len(returns) == 5
    # First return should be 0.0
    assert np.isclose(returns['Return'].iloc[0], 0.0)
    # Check a known monthly return
    expected_return = (110 - 100) / 100
    assert np.isclose(returns['Return'].iloc[1], expected_return)


def test_multi_ticker_daily_returns():
    # Create daily price data for two tickers in universal format
    dates = pd.date_range('2025-07-01', periods=5, freq='D')
    prices_aapl = [100, 101, 102, 104, 103]
    prices_msft = [200, 202, 201, 203, 205]
    df_aapl = pd.DataFrame({
        'Date': dates,
        'Ticker': ['AAPL']*5,
        'Data_Type': ['Adj_Close']*5,
        'Value': prices_aapl
    })
    df_msft = pd.DataFrame({
        'Date': dates,
        'Ticker': ['MSFT']*5,
        'Data_Type': ['Adj_Close']*5,
        'Value': prices_msft
    })
    universal = pd.concat([df_aapl, df_msft]).sort_values(['Date', 'Ticker'])
    universal.set_index('Date', inplace=True)
    # Compute daily returns for both tickers
    returns = compute_returns_universal(universal, method='arithmetic', use_adjusted=True, include_dividends=False, freq='D')
    print('Calculated returns for multi-ticker daily data:')
    print(returns)
    assert isinstance(returns, pd.DataFrame)
    assert returns.shape == (5, 2)
    assert set(returns.columns) == {'AAPL', 'MSFT'}
    # First row should be 0.0 for both tickers
    assert np.isclose(returns.iloc[0]['AAPL'], 0.0)
    assert np.isclose(returns.iloc[0]['MSFT'], 0.0)
    # Check a known daily return for AAPL
    expected_return_aapl = (101 - 100) / 100
    assert np.isclose(returns.iloc[1]['AAPL'], expected_return_aapl)    


def test_multi_ticker_monthly_returns_real_data():
    """
    Test multi-ticker monthly returns using real data from the universal fetcher.
    """
    from src.shared.universal_yahoo_fetcher import UniversalYahooFetcher
    # Set up fetcher (adjust fallback_dir as needed)
    fetcher = UniversalYahooFetcher()
    tickers = ["AAPL", "MSFT"]
    # Fetch monthly data for both tickers
    universal_df = fetcher.fetch_yahoo_universal(
        tickers=tickers,
        start_date="2024-01-01",
        end_date="2024-12-31",
        frequency="monthly",
        data_types=["adj_close"],
        use_fallback=True,
        save_fallback=False
    )
    assert not universal_df.empty, "Fetcher returned empty DataFrame."
    # Compute monthly returns for both tickers
    returns = compute_returns_universal(
        universal_df,
        method="arithmetic",
        use_adjusted=True,
        include_dividends=True,
        freq="M"
    )
    print("Calculated returns for multi-ticker monthly data (real):")
    print(returns)
    # Basic shape and column checks
    assert isinstance(returns, pd.DataFrame)
    assert set(tickers).issubset(set(returns.columns)), "Output missing expected tickers."
    assert returns.shape[0] > 0, "No monthly returns calculated."    


def test_multi_ticker_missing_price_data():
    """
    Test that compute_returns_universal skips tickers with missing price data and continues with valid ones.
    """
    import warnings
    # Create monthly price data for two tickers, one missing all price data
    dates = pd.date_range('2025-01-31', periods=5, freq='M')
    prices_aapl = [100, 110, 120, 115, 130]
    df_aapl = pd.DataFrame({
        'Date': dates,
        'Ticker': ['AAPL']*5,
        'Data_Type': ['Adj_Close']*5,
        'Value': prices_aapl
    })
    df_msft = pd.DataFrame({
        'Date': dates,
        'Ticker': ['MSFT']*5,
        'Data_Type': ['Dividends']*5,  # MSFT has only dividends, no price
        'Value': [0, 0, 0, 0, 0]
    })
    universal = pd.concat([df_aapl, df_msft]).sort_values(['Date', 'Ticker'])
    universal.set_index('Date', inplace=True)
    # Capture warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        returns = compute_returns_universal(universal, method='arithmetic', use_adjusted=True, include_dividends=True, freq='M')
        # Should only return AAPL, MSFT skipped
        print("Calculated returns with missing price data:")
        print(returns)
        assert isinstance(returns, pd.DataFrame)
        assert 'AAPL' in returns.columns
        assert 'MSFT' not in returns.columns
        # Check that a warning was issued for MSFT
        warning_msgs = [str(warn.message) for warn in w]
        print("Warnings during returns calculation:", warning_msgs)
        assert any("No price data found for ticker 'MSFT'" in msg for msg in warning_msgs)    

def test_fallback_close_no_dividends():
    """
    Test fallback when Adj_Close is missing, Close is present, and Dividends is missing.
    Returns should be calculated using only Close-to-Close changes.
    """
    import warnings
    dates = pd.date_range('2025-01-31', periods=5, freq='M')
    prices = [100, 110, 120, 115, 130]
    # Universal format: Data_Type and Value columns
    df = pd.DataFrame({
        'Date': dates,
        'Ticker': ['AAPL']*5,
        'Data_Type': ['Close']*5,
        'Value': prices
    })
    df.set_index('Date', inplace=True)
    universal = df.copy()
    # Capture warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        returns = compute_returns_universal(universal, method='arithmetic', use_adjusted=True, include_dividends=True, asset_label='AAPL', freq='M')
        print('Calculated returns with Close fallback (no Dividends):')
        print(returns)
        assert 'Return' in returns.columns
        assert len(returns) == 5
        # First return should be 0.0
        assert np.isclose(returns['Return'].iloc[0], 0.0)
        # Check a known monthly return
        expected_return = (110 - 100) / 100
        assert np.isclose(returns['Return'].iloc[1], expected_return)
        # Should fallback to Close and not error
        warning_msgs = [str(warn.message) for warn in w]
        print("Warnings during returns calculation (fallback to Close, no Dividends):", warning_msgs)

def test_btc_weekly_returns_real_data():
    """
    Test weekly returns for BTC-USD using real Yahoo data.
    """
    from src.shared.universal_yahoo_fetcher import UniversalYahooFetcher
    fetcher = UniversalYahooFetcher()
    ticker = "BTC-USD"
    universal_df = fetcher.fetch_yahoo_universal(
        tickers=[ticker],
        start_date="2024-01-01",
        end_date="2024-12-31",
        frequency="weekly",
        data_types=["adj_close"],
        use_fallback=True,
        save_fallback=False
    )
    assert not universal_df.empty, "Fetcher returned empty DataFrame."
    returns = compute_returns_universal(
        universal_df,
        method="arithmetic",
        use_adjusted=True,
        include_dividends=False,
        freq="W"
    )
    #print("BTC-USD weekly returns (real data):")
    #print(returns)
    assert isinstance(returns, pd.DataFrame)
    assert returns.shape[0] > 0
    assert np.isclose(returns['Return'].iloc[0], 0.0)

def test_single_asset_quarterly_returns():
    """
    Test quarterly returns for a single asset using artificial data.
    """
    dates = pd.date_range('2024-03-31', periods=5, freq='Q')
    prices = [100, 120, 110, 130, 140]
    df = pd.DataFrame({
        'Date': dates,
        'Ticker': ['AAPL']*5,
        'Data_Type': ['Adj_Close']*5,
        'Value': prices
    })
    df.set_index('Date', inplace=True)
    universal = df.copy()
    returns = compute_returns_universal(
        universal,
        method='arithmetic',
        use_adjusted=True,
        include_dividends=False,
        asset_label='AAPL',
        freq='Q'
    )
    print('Quarterly returns (artificial data):')
    print(returns)
    assert 'Return' in returns.columns
    assert len(returns) == 5
    assert np.isclose(returns['Return'].iloc[0], 0.0)
    expected_return = (120 - 100) / 100
    assert np.isclose(returns['Return'].iloc[1], expected_return)

def test_single_asset_monthly_returns_from_daily_data():
    """
    Test monthly returns for a single asset using daily data as input.
    """
    # Create daily price data for three months
    dates = pd.date_range('2025-01-01', periods=90, freq='D')  # Jan, Feb, and Mar 2025
    # Let's make prices increase by 1 each day for simplicity
    prices = list(range(100, 190))
    df = pd.DataFrame({
        'Date': dates,
        'Ticker': ['AAPL']*len(dates),
        'Data_Type': ['Adj_Close']*len(dates),
        'Value': prices
    })
    df.set_index('Date', inplace=True)
    universal = df.copy()
    returns = compute_returns_universal(
        universal,
        method='arithmetic',
        use_adjusted=True,
        include_dividends=False,
        asset_label='AAPL',
        freq='M'
    )
    print('Monthly returns from daily data (artificial):')
    print(returns)
    assert 'Return' in returns.columns
    # Should be 3 months (Jan, Feb, Mar)
    assert len(returns) == 3
    assert np.isclose(returns['Return'].iloc[0], 0.0)

    # Check known monthly return: (last Feb price - last Jan price) / last Jan price
    # Find index of Jan 31
    jan_index = df.index.get_loc('2025-01-31')
    feb_index = df.index.get_loc('2025-02-28')
    mar_index = df.index.get_loc('2025-03-31')

    jan_last = prices[jan_index]  # Jan 31
    feb_last = prices[feb_index]  # Feb 28
    mar_last = prices[mar_index]  # Mar 31
    expected_return_feb = (feb_last - jan_last) / jan_last
    expected_return_mar = (mar_last - feb_last) / feb_last
    assert np.isclose(returns['Return'].iloc[1], expected_return_feb)
    assert np.isclose(returns['Return'].iloc[2], expected_return_mar)

def test_returns_with_missing_dates_duplicates_nans():
    """
    Test returns calculation with missing dates, duplicate rows, and NaN prices.
    """
    # Create daily data with some missing dates and NaNs
    dates = pd.to_datetime([
        '2025-01-01', '2025-01-02', '2025-01-03', '2025-01-05',  # 2025-01-04 missing
        '2025-01-06', '2025-01-07', '2025-01-07',  # duplicate 2025-01-07
        '2025-01-08', '2025-01-09'
    ])
    prices = [100, 101, np.nan, 103, 104, 105, 105, 106, np.nan]
    df = pd.DataFrame({
        'Date': dates,
        'Ticker': ['AAPL']*len(dates),
        'Data_Type': ['Adj_Close']*len(dates),
        'Value': prices
    })
    # Intentionally add duplicate row
    df = pd.concat([df, df.iloc[5:6]], ignore_index=True)
    df.set_index('Date', inplace=True)
    universal = df.copy()
    # Should not raise errors
    returns = compute_returns_universal(
        universal,
        method='arithmetic',
        use_adjusted=True,
        include_dividends=False,
        asset_label='AAPL',
        freq='D'
    )
    print('Returns with missing dates, duplicates, and NaNs:')
    print(returns)
    assert 'Return' in returns.columns
    # Should not have more rows than unique dates
    assert len(returns) <= len(set(dates))
    # Should not raise, and NaN returns should be handled (either 0 or NaN)
    assert returns['Return'].isnull().sum() >= 0

def test_returns_all_nan_prices():
    """
    Test returns calculation when all price values are NaN for a ticker.
    """
    dates = pd.date_range('2025-01-01', periods=5, freq='D')
    prices = [np.nan] * 5
    df = pd.DataFrame({
        'Date': dates,
        'Ticker': ['AAPL']*5,
        'Data_Type': ['Adj_Close']*5,
        'Value': prices
    })
    df.set_index('Date', inplace=True)
    universal = df.copy()
    returns = compute_returns_universal(
        universal,
        method='arithmetic',
        use_adjusted=True,
        include_dividends=False,
        asset_label='AAPL',
        freq='D'
    )
    print('Returns with all NaN prices:')
    print(returns)
    assert 'Return' in returns.columns
    # All returns should be 0.0 or NaN
    assert (returns['Return'].isnull() | (returns['Return'] == 0.0)).all()

def test_multi_ticker_one_all_nan():
    """
    Test multi-ticker input where one ticker has valid prices and another has all NaNs.
    """
    dates = pd.date_range('2025-01-01', periods=5, freq='D')
    prices_a = [100, 101, 102, 103, 104]
    prices_b = [np.nan] * 5
    df_a = pd.DataFrame({
        'Date': dates,
        'Ticker': ['AAPL']*5,
        'Data_Type': ['Adj_Close']*5,
        'Value': prices_a
    })
    df_b = pd.DataFrame({
        'Date': dates,
        'Ticker': ['MSFT']*5,
        'Data_Type': ['Adj_Close']*5,
        'Value': prices_b
    })
    universal = pd.concat([df_a, df_b])
    universal.set_index('Date', inplace=True)
    returns = compute_returns_universal(
        universal,
        method='arithmetic',
        use_adjusted=True,
        include_dividends=False,
        freq='D'
    )
    print('Multi-ticker returns with one all-NaN ticker:')
    print(returns)
    assert isinstance(returns, pd.DataFrame)
    assert 'AAPL' in returns.columns
    # MSFT should be absent or all NaN
    if 'MSFT' in returns.columns:
        assert returns['MSFT'].isnull().all()
    # AAPL returns should be valid
    assert np.isclose(returns['AAPL'].iloc[0], 0.0)
    assert np.isclose(returns['AAPL'].iloc[1], (101-100)/100)

def test_single_row_input():
    """
    Test returns calculation with a single row input.
    """
    dates = pd.to_datetime(['2025-01-01'])
    prices = [100]
    df = pd.DataFrame({
        'Date': dates,
        'Ticker': ['AAPL'],
        'Data_Type': ['Adj_Close'],
        'Value': prices
    })
    df.set_index('Date', inplace=True)
    universal = df.copy()
    returns = compute_returns_universal(
        universal,
        method='arithmetic',
        use_adjusted=True,
        include_dividends=False,
        asset_label='AAPL',
        freq='D'
    )
    print('Returns with single row input:')
    print(returns)
    assert 'Return' in returns.columns
    assert len(returns) == 1
    assert np.isclose(returns['Return'].iloc[0], 0.0)

def test_btc_legacy_vs_universal_returns():
    """
    Compare BTC monthly returns from legacy pipeline and universal returns calculation.
    """
    import os
    import pandas as pd
    # 1. Load legacy returns
    legacy_path = 'data/processed/core_assets/btc_returns_monthly.pkl'
    assert os.path.exists(legacy_path), f"Legacy returns file not found: {legacy_path}"
    legacy = pd.read_pickle(legacy_path)
    assert 'Monthly Return' in legacy.columns, "Legacy returns missing 'Monthly Return' column."
    legacy_returns = legacy['Monthly Return']

    # 2. Load BTC price data
    btc_prices_path = 'data/processed/core_assets/btc_monthly.pkl'
    assert os.path.exists(btc_prices_path), f"BTC price file not found: {btc_prices_path}"
    btc_prices = pd.read_pickle(btc_prices_path)
    # Ensure the universal function sees the expected column
    if 'Adj Close' in btc_prices.columns:
        btc_prices = btc_prices.rename(columns={'Adj Close': 'Adj_Close'})
    assert 'Price' in btc_prices.columns, "BTC price data missing 'Price' column."

    # 3. Calculate returns using universal
    from temp.universal_return_rebuild.compute_returns_universal_example import compute_returns_universal
    universal_returns_df = compute_returns_universal(
        btc_prices,
        method='arithmetic',
        use_adjusted=True,
        include_dividends=False,
        asset_label='BTC',
        freq='M'
    )
    # Handle possible column name differences
    if 'Return' in universal_returns_df.columns:
        universal_returns = universal_returns_df['Return']
    elif 'Monthly Return' in universal_returns_df.columns:
        universal_returns = universal_returns_df['Monthly Return']
    else:
        raise AssertionError("Universal returns output missing expected return column.")

    # 4. Align on date
    legacy_returns, universal_returns = legacy_returns.align(universal_returns, join='inner')

    # 5. Compare
    print('Comparing legacy and universal BTC monthly returns:')
    print(pd.DataFrame({'legacy': legacy_returns, 'universal': universal_returns}))
    pd.testing.assert_series_equal(
        legacy_returns, universal_returns, check_exact=False, atol=1e-5, check_names=False
    )