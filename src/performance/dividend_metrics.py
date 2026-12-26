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


def _frequency(freq):
    aliases = {"M": 12, "ME": 12, "Q": 4, "QE": 4, "A": 1, "Y": 1, "YE": 1}
    if freq not in aliases:
        raise ValueError("Expected monthly, quarterly or annual frequency")
    return aliases[freq]


def _dated(data, *, periods=None, allow_missing=False):
    data = data.astype(float).copy()
    data.index = pd.to_datetime(data.index)
    dates = data.index
    if data.empty or dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Expected unique chronological dates")
    if periods:
        grid = dates.to_period({12: "M", 4: "Q", 1: "Y"}[periods])
        if not (np.diff(grid.asi8) == 1).all():
            raise ValueError("Expected consecutive calendar periods. Record no payment explicitly as zero.")
    if np.isinf(data.to_numpy()).any() or (not allow_missing and data.isna().to_numpy().any()):
        raise ValueError("Missing or non-finite observations")
    return data


def _aligned(data, index):
    aligned = _dated(data).reindex(index)
    if aligned.isna().any():
        raise ValueError("Missing observations on required dates")
    return aligned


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
    _frequency(freq)
    nominal_dividends = _dated(nominal_dividends)
    cpi = _aligned(cpi, nominal_dividends.index)
    if (cpi <= 0).any():
        raise ValueError("CPI levels must be positive")
    aligned_data = pd.concat([nominal_dividends, cpi], axis=1)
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
        Expected annual dividends per share at each observation date
        
    Returns
    -------
    pd.DataFrame
        DataFrame containing various yield metrics:
        - Simple Dividend Yield
        - TTM Dividend Yield
        - Forward Dividend Yield (if forward_dividends provided)
    """
    annual_factor = _frequency(freq)
    dividends = _dated(dividends, periods=annual_factor)
    price = _aligned(price, dividends.index)
    if (price <= 0).any():
        raise ValueError("Prices must be positive")
    simple_yield = dividends * annual_factor / price * 100
    ttm_yield = dividends.rolling(annual_factor).sum() / price * 100

    result = pd.DataFrame({
        'Simple_Dividend_Yield': simple_yield,
        'TTM_Dividend_Yield': ttm_yield
    })
    
    # Add forward yield if provided
    if forward_dividends is not None:
        forward_dividends = _aligned(forward_dividends, dividends.index)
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
    periods = _frequency(freq)
    nominal_yields = _dated(nominal_yields, periods=periods, allow_missing=True)
    inflation_rate = _dated(inflation_rate, periods=periods)
    if (inflation_rate <= -1).any():
        raise ValueError("Inflation must exceed -100%")
    if not nominal_yields.index.isin(inflation_rate.index).all():
        raise ValueError("Missing inflation observations")
    gross = (1 + inflation_rate).rolling(periods).apply(np.prod, raw=True)
    real_yields = ((1 + nominal_yields / 100).div(gross.reindex(nominal_yields.index), axis=0) - 1) * 100
    real_yields = real_yields.add_prefix("Real_")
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
        - Mean and volatility of valid year-over-year growth rates
        - Positive growth share, payment consistency and recent growth
    """
    periods = _frequency(freq)
    dividends = _dated(dividends, periods=periods)
    if not isinstance(rolling_periods, int) or rolling_periods < 1:
        raise ValueError("Expected a positive rolling window")
    prior = dividends.shift(periods)
    yoy_growth = dividends / prior.where(prior != 0) - 1
    valid = yoy_growth.dropna()
    metrics = {
        'Mean_Growth_Rate': yoy_growth.mean() * 100,
        'Growth_Volatility': yoy_growth.std() * 100,
        'Positive_Growth_Periods': (valid > 0).mean() * 100,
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
        'Cumulative_Nominal_Income': real_div_df['Nominal_Dividend'].cumsum(),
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
