"""
Unit tests for src/performance/returns.py and its dependencies.

How to run these tests:
1. Make sure you have pytest and pandas installed in your environment.
2. From the project root, run:
    pytest tests/test_returns.py
   or, to see output, use:
    pytest -s tests/test_returns.py
3. You can run a specific test with:
    pytest -k "test_calculate_wealth_path_basic" tests/test_returns.py

These tests cover:
- Utility functions (wealth path, compounding)
- Standardization and metadata generation
- Core return calculators for equities, cash, and bonds
- Asset-specific logic and error handling
- Output consistency and type enforcement

Each test uses minimal sample data or fixtures to ensure correctness and robustness of the returns calculation logic.

Author: Fatima-Ezzahra Jabiri
Date: 2025-08-26 
"""
import pytest
import pandas as pd
import numpy as np
from pandas.testing import assert_frame_equal, assert_series_equal
from src.performance import returns

# --- Fixtures ---
@pytest.fixture
def sample_equity_df():
    idx = pd.date_range('2020-01-31', periods=4, freq='ME')
    return pd.DataFrame({
        'Price': [100, 105, 110, 120],
        'Dividend': [0, 1, 1, 2],
        'CPI': [250, 252, 253, 255]
    }, index=idx)

@pytest.fixture
def sample_cash_df():
    idx = pd.date_range('2020-01-31', periods=4, freq='ME')
    return pd.DataFrame({
        'Monthly Rate (decimal)': [0.001, 0.001, 0.001, 0.001],
        'CPI': [250, 252, 253, 255]
    }, index=idx)

@pytest.fixture
def sample_bond_df():
    idx = pd.date_range('2020-01-31', periods=4, freq='ME')
    return pd.DataFrame({
        'Monthly Rate (decimal)': [0.002, 0.002, 0.002, 0.002],
        'CPI': [250, 252, 253, 255]
    }, index=idx)

# --- Utility Function Tests ---
def test_calculate_wealth_path_basic():
    returns_series = pd.Series([0.01, 0.02, -0.01], index=pd.date_range('2020-01-31', periods=3, freq='ME'))
    wealth = returns._calculate_wealth_path(returns_series, initial_wealth=100, include_anchor=True)
    assert np.isclose(wealth.iloc[0], 100)
    assert len(wealth) == 4
    assert np.all(wealth > 0)

def test_calculate_wealth_path_errors():
    with pytest.raises(ValueError):
        returns._calculate_wealth_path(pd.Series([], dtype=float))
    with pytest.raises(TypeError):
        returns._calculate_wealth_path(pd.Series([0.01, 0.02]), initial_wealth=1, include_anchor=True)



# --- Metadata ---



def test_create_returns_metadata_equity(sample_equity_df):
    df = sample_equity_df.copy()
    df['Monthly Return'] = df['Price'].pct_change().fillna(0)
    meta = returns.create_returns_metadata(df, 'S&P500', 'equity', {'name': 'Test'}, 'basic')
    assert meta['asset']['name'] == 'S&P500'
    assert meta['strategies']['current'] == 'basic'
    assert 'columns' in meta



# --- Asset-Specific Return Calculators ---
def test_compute_total_return_equity(sample_equity_df):
    df = sample_equity_df.copy()
    out = returns.compute_total_return(df, price_col='Price', cpi_col='CPI', dividend_col='Dividend', strategy='total_return')
    assert 'Total Monthly Return' in out.columns
    assert 'Total Return Index' in out.columns
    assert 'TR Real Wealth ($)' in out.columns

def test_compute_cash_return_total(sample_cash_df):
    df = sample_cash_df.copy()
    out = returns.compute_cash_return(df, rate_col='Monthly Rate (decimal)', cpi_col='CPI', strategy='total_return')
    # Use the correct column names from CASH_COLUMN_NAMES
    cash_cols = returns.CASH_COLUMN_NAMES['total_return']
    assert cash_cols['return_col'] in out.columns
    assert cash_cols['index'] in out.columns
    assert cash_cols['real_wealth'] in out.columns

def test_compute_bond_return_total(sample_bond_df):
    df = sample_bond_df.copy()
    out = returns.compute_bond_return(df, yield_col='Monthly Rate (decimal)', cpi_col='CPI', strategy='total_return')
    # Use the correct column names from BOND_COLUMN_NAMES
    bond_cols = returns.BOND_COLUMN_NAMES['total_return']
    assert bond_cols['return_col'] in out.columns
    assert bond_cols['index'] in out.columns
    assert bond_cols['real_wealth'] in out.columns

# --- Error Handling ---


def test_standardize_returns_df_missing_column(sample_equity_df):
    df = sample_equity_df.copy()
    # Remove Monthly Return
    with pytest.raises(ValueError):
        returns.standardize_returns_df(df, return_type='price_only')

def test_compute_cash_return_invalid_strategy(sample_cash_df):
    df = sample_cash_df.copy()
    with pytest.raises(ValueError):
        returns.compute_cash_return(df, rate_col='Monthly Rate (decimal)', cpi_col='CPI', strategy='invalid')

def test_compute_bond_return_invalid_strategy(sample_bond_df):
    df = sample_bond_df.copy()
    with pytest.raises(ValueError):
        returns.compute_bond_return(df, yield_col='Monthly Rate (decimal)', cpi_col='CPI', strategy='invalid')
