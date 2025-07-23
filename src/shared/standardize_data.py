"""
standardize_data.py

Standardizes and validates input DataFrames to match the universal schema defined in docs/data_schema.md.
Supports both single-asset and multi-ticker formats.

Author: Fatima Ezzahra Jabiri
Date: 2025-07-21
"""

import pandas as pd
import numpy as np


def validate_input_data(df, required_columns=None, multi_ticker=False):
    """
    Validate input DataFrame for standardization.
    Checks for required columns, correct types, and ambiguous formats.
    Returns cleaned DataFrame and list of issues (if any).
    """
    issues = []
    df = df.copy()
    # Default required columns
    if required_columns is None:
        if multi_ticker:
            required_columns = ['Date']
        else:
            required_columns = ['Date', 'Adj_Close', 'Close', 'Dividends', 'CPI']
    # Check for required columns
    for col in required_columns:
        if col not in df.columns:
            issues.append(f"Missing required column: {col}")
    # Check for ambiguous columns
    ambiguous = [col for col in df.columns if col.lower() in ['date', 'tradedate']]
    if len(ambiguous) > 1:
        issues.append(f"Ambiguous date columns: {ambiguous}")
    # Check for duplicate rows
    if df.duplicated().any():
        issues.append("Duplicate rows detected")
    # Check for non-datetime date column
    if 'Date' in df.columns:
        try:
            df['Date'] = pd.to_datetime(df['Date'])
        except Exception:
            issues.append("Date column could not be converted to datetime")
    # Check for unexpected types
    for col in df.columns:
        if df[col].dtype == object and col != 'Date':
            try:
                df[col] = pd.to_numeric(df[col], errors='ignore')
            except Exception:
                issues.append(f"Column {col} could not be converted to numeric")
    return df, issues

def standardize_data(df, asset=None, source=None, frequency=None, multi_ticker=False):
    # Detect universal-format (long) data and pivot to wide format
    if set(['Ticker', 'Data_Type', 'Value']).issubset(df.columns):
        # Ensure Date is datetime and drop duplicates before pivoting
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            subset_cols = ['Date', 'Ticker', 'Data_Type']
            df = df.drop_duplicates(subset=subset_cols)
            df = df.set_index('Date')
            df = df.sort_index()
        if multi_ticker or df['Ticker'].nunique() > 1:
            # Pivot on both Ticker and Data_Type for multi-ticker
            df = df.pivot_table(index=df.index, columns=['Ticker', 'Data_Type'], values='Value', aggfunc='first')
            # Flatten columns: ('XOM', 'Adj_Close') -> 'XOM_Adj_Close', ('XOM', 'Close') -> 'XOM_Close', etc.
            df.columns = [f'{ticker}_{dtype}' for ticker, dtype in df.columns]
        else:
            # Single ticker: pivot as before, no renaming
            df = df.pivot_table(index=df.index, columns='Data_Type', values='Value', aggfunc='first')
            df.columns.name = None
    """
    Standardizes input DataFrame to universal schema.
    Fills missing columns, aligns dates, and validates format.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame (raw or legacy format).
    asset : str or None
        Asset name or ticker (for single asset).
    source : str or None
        Data source (e.g., 'Yahoo', 'Shiller').
    frequency : str or None
        Data frequency ('daily', 'monthly', etc.).
    multi_ticker : bool
        If True, expects multi-ticker columns (e.g., 'AAPL_Price').

    Returns
    -------
    pd.DataFrame
        Standardized DataFrame matching universal schema.
    """
    df = df.copy()
    # Ensure Date is datetime and set as index
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.set_index('Date')
    elif df.index.name != 'Date':
        df.index = pd.to_datetime(df.index)
        df.index.name = 'Date'
    # Define required columns for single asset
    required_cols = ['Adj_Close', 'Close', 'Dividends', 'CPI']
    # For multi-ticker, check for columns like 'AAPL_Price', 'MSFT_Price', etc.
    if multi_ticker:
        tickers = set()
        for col in df.columns:
            if '_Adj_Close' in col or '_Close' in col:
                tickers.add(col.split('_')[0])
        # Ensure all required columns for each ticker
        for ticker in tickers:
            for suffix in ['Adj_Close', 'Close', 'Dividends', 'CPI']:
                colname = f'{ticker}_{suffix}'
                if colname not in df.columns:
                    df[colname] = np.nan
        # Reorder columns: group by ticker, order: Adj_Close, Close, Dividends, CPI
        ordered_cols = []
        for ticker in sorted(tickers):
            for suffix in ['Adj_Close', 'Close', 'Dividends', 'CPI']:
                colname = f'{ticker}_{suffix}'
                if colname in df.columns:
                    ordered_cols.append(colname)
        # Keep any extra columns at the end
        extra_cols = [col for col in df.columns if col not in ordered_cols]
        df = df[ordered_cols + extra_cols]
    else:
        for col in required_cols:
            if col not in df.columns:
                df[col] = np.nan
    # Add metadata columns if not present
    if not multi_ticker:
        if 'Asset' not in df.columns and asset:
            df['Asset'] = asset
        if 'Source' not in df.columns and source:
            df['Source'] = source
        if 'Frequency' not in df.columns and frequency:
            df['Frequency'] = frequency
    # Sort by date
    df = df.sort_index()
    return df

# Example usage
if __name__ == "__main__":
    # Example: single asset
    data = pd.DataFrame({
        'Date': ['2025-06-30', '2025-07-31'],
        'Price': [4500.12, 4550.34],
        'Dividend': [15.23, 15.45],
        'CPI': [305.12, 306.01]
    })
    std_data = standardize_data(data, asset='S&P500', source='Shiller', frequency='monthly')
    print('Standardized single asset:')
    print(std_data)
    # Example: multi-ticker
    multi_data = pd.DataFrame({
        'Date': ['2025-07-10', '2025-07-11'],
        'AAPL_Price': [195.23, 196.01],
        'AAPL_Dividend': [0.22, 0.0],
        'MSFT_Price': [345.12, 346.05],
        'MSFT_Dividend': [0.34, 0.0]
    })
    std_multi = standardize_data(multi_data, frequency='daily', multi_ticker=True)
    print('Standardized multi-ticker:')
    print(std_multi)
