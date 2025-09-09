"""
dividend_metrics.py

Universal module for calculating dividend-related metrics, including real income and yield calculations.
Supports multiple inflation adjustment methods and provides both point-in-time and historical metrics.

Allows to compare among accumulated strategies for different assets. 

Key Features:
- Real (inflation-adjusted) dividend income calculations
- Various yield metrics (simple, TTM, real)
- Income stability and growth metrics
- Cumulative income tracking

Author: Fatima-Ezzahra Jabiri
Date: 2025-08-20
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Union, Tuple


def calculate_real_dividend_income(
    nominal_dividends: pd.Series,
    cpi: pd.Series,
    base_period: str = "latest",
    freq: str = "ME"
) -> pd.DataFrame:
    """
    Calculate real dividend income using different base period options.
    
    Parameters
    ----------
    nominal_dividends : pd.Series
        Time series of nominal dividend payments
    cpi : pd.Series
        Consumer Price Index series
    base_period : str, default="latest"
        Base period for real calculations:
        - "latest": Express in today's dollars
        - "first": Express in initial period dollars
        - "average": Express in average period dollars
    freq : str, default="ME"
        Frequency of the data ('M' for monthly, 'Q' for quarterly, 'A' for annual)
        
    Returns
    -------
    pd.DataFrame
        DataFrame containing:
        - Nominal Dividend Income
        - Real Dividend Income
        - CPI Ratio (for transparency)
    """
    if not isinstance(nominal_dividends.index, pd.DatetimeIndex):
        nominal_dividends.index = pd.to_datetime(nominal_dividends.index)
    if not isinstance(cpi.index, pd.DatetimeIndex):
        cpi.index = pd.to_datetime(cpi.index)
        
    # Align series and handle missing values
    aligned_data = pd.concat([nominal_dividends, cpi], axis=1, join='inner')
    aligned_data.columns = ['Nominal_Dividend', 'CPI']
    
    # Calculate base CPI value
    if base_period == "latest":
        base_cpi = aligned_data['CPI'].iloc[-1]
    elif base_period == "first":
        base_cpi = aligned_data['CPI'].iloc[0]
    elif base_period == "average":
        base_cpi = aligned_data['CPI'].mean()
    else:
        raise ValueError("base_period must be 'latest', 'first', or 'average'")
    
    # Calculate real values
    cpi_ratio = base_cpi / aligned_data['CPI']
    real_dividend = aligned_data['Nominal_Dividend'] * cpi_ratio
    
    result = pd.DataFrame({
        'Nominal_Dividend': aligned_data['Nominal_Dividend'],
        'Real_Dividend': real_dividend,
        'CPI_Ratio': cpi_ratio
    })
    
    return result


def calculate_yield_metrics(
    price: pd.Series,
    dividends: pd.Series,
    freq: str = "ME",
    forward_dividends: Optional[pd.Series] = None
) -> pd.DataFrame:
    """
    Calculate various dividend yield metrics.
    
    Parameters
    ----------
    price : pd.Series
        Time series of prices
    dividends : pd.Series
        Time series of dividend payments
    freq : str, default="ME"
        Frequency of the data ('M' for monthly, 'Q' for quarterly, 'A' for annual)
    forward_dividends : pd.Series, optional
        Expected future dividends for forward yield calculation
        
    Returns
    -------
    pd.DataFrame
        DataFrame containing various yield metrics:
        - Simple Dividend Yield
        - TTM Dividend Yield
        - Forward Dividend Yield (if forward_dividends provided)
    """
    # Ensure datetime index
    price.index = pd.to_datetime(price.index)
    dividends.index = pd.to_datetime(dividends.index)
    
    # Calculate annualization factor
    annual_factor = {'ME': 12, 'Q': 4, 'A': 1}[freq]
    
    # Simple Dividend Yield (annualized point-in-time)
    simple_yield = (dividends * annual_factor / price) * 100
    
    # TTM Dividend Yield
    if freq == 'ME':
        rolling_sum = dividends.rolling(window=12, min_periods=12).sum()
    elif freq == 'Q':
        rolling_sum = dividends.rolling(window=4, min_periods=4).sum()
    else:  # Annual
        rolling_sum = dividends
        
    ttm_yield = (rolling_sum / price) * 100
    
    result = pd.DataFrame({
        'Simple_Dividend_Yield': simple_yield,
        'TTM_Dividend_Yield': ttm_yield
    })
    
    # Add forward yield if provided
    if forward_dividends is not None:
        forward_dividends.index = pd.to_datetime(forward_dividends.index)
        forward_yield = (forward_dividends / price) * 100
        result['Forward_Dividend_Yield'] = forward_yield
    
    return result


def calculate_real_yield_metrics(
    nominal_yields: pd.DataFrame,
    inflation_rate: pd.Series,
    freq: str = "ME"
) -> pd.DataFrame:
    """
    Calculate real (inflation-adjusted) yield metrics.
    
    Parameters
    ----------
    nominal_yields : pd.DataFrame
        DataFrame containing nominal yield metrics
    inflation_rate : pd.Series
        Time series of inflation rates matching the frequency
    freq : str, default="ME"
        Frequency of the data ('M' for monthly, 'Q' for quarterly, 'A' for annual)
        
    Returns
    -------
    pd.DataFrame
        DataFrame with real yield metrics
    """
    # Annualize inflation rate if needed
    if freq == 'ME':
        annual_inflation = ((1 + inflation_rate).rolling(window=12).apply(np.prod) - 1) * 100
    elif freq == 'Q':
        annual_inflation = ((1 + inflation_rate).rolling(window=4).apply(np.prod) - 1) * 100
    else:  # Annual
        annual_inflation = inflation_rate * 100
    
    # Calculate real yields using Fisher equation
    real_yields = pd.DataFrame()
    for col in nominal_yields.columns:
        nominal = nominal_yields[col] / 100  # Convert percentage to decimal
        inflation = annual_inflation / 100
        
        real = ((1 + nominal) / (1 + inflation) - 1) * 100
        real_yields[f'Real_{col}'] = real
    
    return real_yields


def calculate_income_stability_metrics(
    dividends: pd.Series,
    rolling_periods: int = 12,
    freq: str = "ME"
) -> Dict[str, float]:
    """
    Calculate metrics for assessing dividend stability and growth.
    
    Parameters
    ----------
    dividends : pd.Series
        Time series of dividend payments
    rolling_periods : int, default=12
        Number of periods for rolling calculations
    freq : str, default="ME"
        Frequency of the data ('M' for monthly, 'Q' for quarterly, 'A' for annual)
        
    Returns
    -------
    Dict[str, float]
        Dictionary containing:
        - Dividend Coverage Ratio
        - Dividend Growth Rate
        - Dividend Stability Score
        - Payout Consistency Ratio
    """
    # Calculate year-over-year growth rates
    if freq == 'ME':
        yoy_growth = dividends.pct_change(periods=12)
    elif freq == 'Q':
        yoy_growth = dividends.pct_change(periods=4)
    else:  # Annual
        yoy_growth = dividends.pct_change()
    
    # Calculate stability metrics
    metrics = {
        'Mean_Growth_Rate': yoy_growth.mean() * 100,
        'Growth_Volatility': yoy_growth.std() * 100,
        'Positive_Growth_Periods': (yoy_growth > 0).mean() * 100,
        'Payment_Consistency': (dividends > 0).mean() * 100,
        'Recent_Growth_Trend': yoy_growth.tail(rolling_periods).mean() * 100
    }
    
    return metrics


def calculate_cumulative_income(
    nominal_dividends: pd.Series,
    cpi: pd.Series,
    freq: str = "ME"
) -> pd.DataFrame:
    """
    Calculate cumulative income in both nominal and real terms.
    
    Parameters
    ----------
    nominal_dividends : pd.Series
        Time series of nominal dividend payments
    cpi : pd.Series
        Consumer Price Index series
    freq : str, default="ME"
        Frequency of the data ('M' for monthly, 'Q' for quarterly, 'A' for annual)
        
    Returns
    -------
    pd.DataFrame
        DataFrame containing:
        - Cumulative Nominal Income
        - Cumulative Real Income (today's dollars)
        - Cumulative Real Income (base period dollars)
    """
    # Calculate real dividends
    real_div_df = calculate_real_dividend_income(
        nominal_dividends=nominal_dividends,
        cpi=cpi,
        base_period="latest",
        freq=freq
    )
    
    # Calculate cumulative sums
    result = pd.DataFrame({
        'Cumulative_Nominal_Income': nominal_dividends.cumsum(),
        'Cumulative_Real_Income_Today': real_div_df['Real_Dividend'].cumsum(),
    })
    
    # Add base period real income
    base_real = calculate_real_dividend_income(
        nominal_dividends=nominal_dividends,
        cpi=cpi,
        base_period="first",
        freq=freq
    )
    result['Cumulative_Real_Income_Base'] = base_real['Real_Dividend'].cumsum()
    
    return result
