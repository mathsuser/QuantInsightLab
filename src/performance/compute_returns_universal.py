"""
compute_returns_universal_example.py

Prototype for a universal returns calculation function for QuantInsightLab.
Supports universal and legacy formats, single/group asset returns, and modular design.

Author: Fatima Ezzahra Jabiri
Date: 2025-07-21
"""

import pandas as pd
import numpy as np
from src.shared.standardize_data import standardize_data
import warnings


def _compute_returns_legacy(price_df, method='arithmetic', use_adjusted=True, include_dividends=True, asset_label=None, freq='M'):
    """
    Computes returns from legacy format DataFrame.

    Parameters
    ----------
    price_df : pd.DataFrame
        DataFrame with price and optional dividend columns.
    method : str
        'arithmetic' or 'log'.
    use_adjusted : bool
        Use 'Adj Close' if available.
    include_dividends : bool
        Add dividends to price for total return.
    asset_label : str or None
        Optional asset label.
    freq : str
        Resampling frequency: 'D' (daily), 'W' (weekly), 'M' (monthly).

    Returns
    -------
    pd.DataFrame
        DataFrame with 'Monthly Return' and optional 'Asset' column.
    """
    df = price_df.copy()
        # If DataFrame is empty or all price columns are NaN, return empty or NaN returns DataFrame
    if df.empty or (
        (('Adj_Close' in df.columns and df['Adj_Close'].isna().all()) or 'Adj_Close' not in df.columns) and
        (('Close' in df.columns and df['Close'].isna().all()) or 'Close' not in df.columns)
    ):
        warnings.warn("Input DataFrame is empty or all price columns are NaN. Returning all-NaN returns.")
        out = pd.DataFrame(index=df.index)
        out['Return'] = np.nan
        if asset_label:
            out['Asset'] = asset_label
        return out
    # Determine price column with fallback for unified convention
    if use_adjusted and 'Adj_Close' in df.columns:
        if df['Adj_Close'].notna().any():
            price_col = 'Adj_Close'
            use_dividends = False
        elif 'Close' in df.columns and df['Close'].notna().any():
            price_col = 'Close'
            use_dividends = 'Dividends' in df.columns and df['Dividends'].notna().any()
            warnings.warn("Fallback: 'Adj_Close' is all NaN. Using 'Close' and including dividends if present.")
        else:
            raise ValueError("Neither 'Adj_Close' nor 'Close' column found in input DataFrame.")
    elif 'Close' in df.columns and df['Close'].notna().any():
        price_col = 'Close'
        use_dividends = 'Dividends' in df.columns and df['Dividends'].notna().any()
        warnings.warn("Fallback: 'Adj_Close' not available. Using 'Close' and including dividends if present.")
    else:
        raise ValueError("Neither 'Adj_Close' nor 'Close' column found in input DataFrame.")
    # Improved: Resample only if input frequency differs from requested frequency
    df = df.sort_index()
    # Ensure price_col is numeric
    if not pd.api.types.is_numeric_dtype(df[price_col]):
        df[price_col] = pd.to_numeric(df[price_col], errors='coerce')
    def infer_freq(idx):
        date_diffs = pd.Series(idx).diff().dropna().dt.days
        if len(date_diffs) == 0:
            return None
        mode_diff = date_diffs.mode()[0]
        #print(f"Inferred frequency mode difference: {mode_diff}")
        if mode_diff == 1:
            return 'D'
        elif 6 <= mode_diff <= 8:
            return 'W'
        elif 27 <= mode_diff <= 32:
            return 'M'
        else:
            return None
    def should_resample(idx, requested_freq):
        input_freq = infer_freq(idx)
        return input_freq is not None and input_freq != requested_freq
    if should_resample(df.index, freq):
        agg_dict = {price_col: 'last'}
        if 'Dividends' in df.columns:
            agg_dict['Dividends'] = 'sum'
        df = df.resample(freq).agg(agg_dict)
    # Logic: If using Adj Close, ignore dividends; if using Price, add dividends if present
    if use_dividends:
        df['Prev Price'] = df[price_col].shift(1)
        df['Return'] = ((df[price_col] + df['Dividends']) / df['Prev Price'] - 1).fillna(0.0)
    else:
        if method == 'arithmetic':
            pct_chg = df[price_col].pct_change()
            df['Return'] = pct_chg.fillna(0.0)
        elif method == 'log':
            log_ret = np.log(df[price_col] / df[price_col].shift(1))
            df['Return'] = log_ret.fillna(0.0)
        else:
            raise ValueError("method must be 'arithmetic' or 'log'")
    df['Return'] = df['Return'].round(6)
    if asset_label:
        df['Asset'] = asset_label
    return df[['Return'] + (['Asset'] if asset_label else [])]

def compute_returns_universal(data, method='arithmetic', use_adjusted=True, include_dividends=True, asset_label=None, freq='M'):
    """
    Universal returns calculation for single or group assets.
    Accepts raw, universal, or legacy format DataFrame.
    Standardizes input before calculation.
    Modularizes individual and group asset calculation.

    Parameters
    ----------
    data : pd.DataFrame
        Raw, universal, or legacy format DataFrame.
    method : str
        'arithmetic' or 'log'.
    use_adjusted : bool
        Use 'Adj Close' if available.
    include_dividends : bool
        Add dividends to price for total return.
    asset_label : str or None
        Optional asset label.
    freq : str
        Resampling frequency: 'D' (daily), 'W' (weekly), 'M' (monthly).

    Returns
    -------
    pd.DataFrame
        For group: DataFrame with dates as index, tickers as columns.
        For single asset: DataFrame with 'Monthly Return' and optional 'Asset' column.
    """
    # Standardize input data
    multi_ticker = False
    if isinstance(data, pd.DataFrame) and 'Ticker' in data.columns:
        multi_ticker = data['Ticker'].nunique() > 1
    std_data = standardize_data(data, asset=asset_label, frequency=freq, multi_ticker=multi_ticker)
    # If multi-ticker, calculate returns for each ticker
    if multi_ticker:
        import warnings
        # Get all unique tickers from the standardized data
        if 'Ticker' in std_data.columns:
            tickers = std_data['Ticker'].unique()
        else:
            # Fallback: extract tickers from column names
            tickers = set(col.split('_')[0] for col in std_data.columns if '_' in col)
        returns_dict = {}
        for ticker in set(tickers):
            price_col = f'{ticker}_Adj_Close' if f'{ticker}_Adj_Close' in std_data.columns else f'{ticker}_Close'
            dividend_col = f'{ticker}_Dividends' if f'{ticker}_Dividends' in std_data.columns else None
            cols = []
            # Only add price column if it exists
            if price_col in std_data.columns:
                cols.append(price_col)
            if dividend_col and dividend_col in std_data.columns:
                cols.append(dividend_col)
            # Check for missing price column or empty DataFrame
            if price_col not in std_data.columns or std_data[price_col].dropna().empty:
                warnings.warn(f"No price data found for ticker '{ticker}'. Skipping returns calculation for this ticker.")
                continue
            df = std_data[cols].copy()
            # Rename columns to generic names for legacy function
            rename_dict = {}
            if price_col.endswith('Adj_Close'):
                rename_dict[price_col] = 'Adj_Close'
            elif price_col.endswith('Close'):
                rename_dict[price_col] = 'Close'
            if dividend_col and dividend_col in df.columns:
                rename_dict[dividend_col] = 'Dividends'
            df = df.rename(columns=rename_dict)
            try:
                returns_df = _compute_returns_legacy(
                    df,
                    method=method,
                    use_adjusted=use_adjusted,
                    include_dividends=include_dividends,
                    asset_label=ticker,
                    freq=freq
                )
                returns_dict[ticker] = returns_df['Return']
            except ValueError as e:
                warnings.warn(f"Returns calculation failed for ticker '{ticker}': {e}")
                continue
        if not returns_dict:
            warnings.warn("No valid tickers with price data found. Returning empty DataFrame.")
            return pd.DataFrame()
        group_returns = pd.DataFrame(returns_dict)
        group_returns.index.name = "Date"
        return group_returns
    

    else:
        # Single asset
        if 'Adj_Close' in std_data.columns and std_data['Adj_Close'].notna().any():
            df = std_data[['Adj_Close']].copy()
        elif 'Close' in std_data.columns:
            cols = ['Close']
            if 'Dividends' in std_data.columns:
                cols.append('Dividends')
            df = std_data[cols].copy()
        else:
            raise ValueError("Neither 'Adj_Close' nor 'Close' found in standardized data.")
        returns_df = _compute_returns_legacy(
            df,
            method=method,
            use_adjusted=use_adjusted,
            include_dividends=include_dividends,
            asset_label=asset_label,
            freq=freq
        )
        return returns_df

