"""
statistics.py

Performance metrics and diagnostics module.
Contains functions to compute:
- CAGR, Volatility, Sharpe ratio, Sharpe ratio with time series risk-free rates
- Skewness, Kurtosis
- Value at Risk (VaR) and Conditional VaR (CVaR)
- Drawdowns
- Summary statistics tables for single or multiple assets

Used by: backtesting reports, risk analysis, portfolio stats modules.

Future roadmap:
- Add rolling versions (e.g., rolling Sharpe)
- Extend to risk-adjusted alpha, beta, and multi-factor diagnostics

Author: Fatima Ezzahra Jabiri
Date: 2025-06-05
"""

import numpy as np
import pandas as pd

# --- Statistical Metrics ---

def skewness(r):
    """
    Alternative to scipy.stats.skew()
    Computes the skewness of the supplied Series or DataFrame
    Returns a float or a Series
    """
    demeaned_r = r - r.mean()
    # use the population standard deviation, so set dof=0
    sigma_r = r.std(ddof=0)
    exp = (demeaned_r**3).mean()
    return exp/sigma_r**3


def kurtosis(r):
    """
    Alternative to scipy.stats.kurtosis()
    Computes the kurtosis of the supplied Series or DataFrame
    Returns a float or a Series
    """
    demeaned_r = r - r.mean()
    # use the population standard deviation, so set dof=0
    sigma_r = r.std(ddof=0)
    exp = (demeaned_r**4).mean()
    return exp/sigma_r**4


def calculate_cagr(returns, periods_per_year=12):
    """
    Computes the Compound Annual Growth Rate (CAGR) of a return series.

    This represents the annualized geometric return, assuming compounding.
    For a 1-year horizon (12 periods), it reduces to the geometric average:
        1 + CAGR = product(1 + r_i), for monthly r_i over 12 months

    Parameters:
        returns (pd.Series): Periodic returns (e.g., monthly).
        periods_per_year (int): Number of return periods per year.

    Returns:
        float: The CAGR (annualized compounded return).
    """
    compounded = (1 + returns).prod()
    n_periods = len(returns)
    return compounded ** (periods_per_year / n_periods) - 1

def calculate_volatility(returns, periods_per_year=12):
    """
    Computes the annualized volatility (standard deviation) of a return series.

    Parameters:
        returns (pd.Series): Periodic returns (e.g., monthly).
        periods_per_year (int): Number of return periods per year (12 for monthly).

    Returns:
        float: Annualized volatility.
    """
    return returns.std() * np.sqrt(periods_per_year)



def sharpe_ratio(r, riskfree_rate, periods_per_year):
    """
    Computes the annualized sharpe ratio of a set of returns
    Assumes an annual riskfree rate is provided, and converts it to a per-period rate.
    """
    # convert the annual riskfree rate to per period
    rf_per_period = (1+riskfree_rate)**(1/periods_per_year)-1
    excess_ret = r - rf_per_period
    ann_ex_ret = calculate_cagr(excess_ret, periods_per_year)
    ann_vol = calculate_volatility(r, periods_per_year)
    return ann_ex_ret/ann_vol


def sharpe_ratio_timeseries(r, rf_series, periods_per_year=12):
    """
    Computes the annualized Sharpe ratio using a time series of risk-free rates.
    Parameters:
        r (pd.Series): Asset returns.
        rf_series (pd.Series): Risk-free rate time series (aligned with r).
        periods_per_year (int): Number of periods per year.
    Returns:
        float: Annualized Sharpe ratio.
    """
    excess_ret = r - rf_series
    ann_ex_ret = calculate_cagr(excess_ret, periods_per_year)
    ann_vol = calculate_volatility(excess_ret, periods_per_year)
    return ann_ex_ret / ann_vol

def calculate_drawdown(return_series: pd.Series):
    """Takes a time series of asset returns.
       returns a DataFrame with columns for
       the wealth index,
       the previous peaks, and
       the percentage drawdown
    """
    wealth_index = 1000*(1+return_series).cumprod()
    previous_peaks = wealth_index.cummax()
    drawdowns = (wealth_index - previous_peaks)/previous_peaks
    return pd.DataFrame({"Wealth": wealth_index,
                         "Previous Peak": previous_peaks,
                         "Drawdown": drawdowns})

def var_historic(r, level=5):
    """
    Returns the historic Value at Risk at a specified level
    i.e. returns the number such that "level" percent of the returns
    fall below that number, and the (100-level) percent are above
    """
    if isinstance(r, pd.DataFrame):
        return r.aggregate(var_historic, level=level)
    elif isinstance(r, pd.Series):
        return -np.percentile(r, level)
    else:
        raise TypeError("Expected r to be a Series or DataFrame")

def cvar_historic(r, level=5):
    """
    Computes the Conditional VaR of Series or DataFrame
    """
    if isinstance(r, pd.Series):
        is_beyond = r <= -var_historic(r, level=level)
        return -r[is_beyond].mean()
    elif isinstance(r, pd.DataFrame):
        return r.aggregate(cvar_historic, level=level)
    else:
        raise TypeError("Expected r to be a Series or DataFrame")

# Single asset summary stats
def single_asset_backtest_summary(df, asset_label="", return_col="Monthly Return", wealth_col="Nominal Wealth", riskfree_rate = 0.03, start_date=None, end_date=None, periods_per_year=12):
    """
    Computes summary stats for a single asset over a given time window.
    Uses nominal returns for Sharpe, volatility, drawdowns, etc.

    Parameters:
        df (pd.DataFrame): DataFrame with return and wealth columns.
        asset_label (str): Name of the asset.
        return_col (str): Name of the column with nominal monthly returns.
        wealth_col (str): Name of the column with nominal wealth path.
        start_date (str or pd.Timestamp): Optional start date for lookback.
        end_date (str or pd.Timestamp): Optional end date for lookback.
        riskfree_rate (float): Annual risk-free rate for Sharpe ratio calculation.
        periods_per_year (int): Number of return periods per year (default: 12 for monthly).

    Returns:
        dict: Summary statistics for the asset.
    """
    df = df.copy()
    if start_date:
        df = df[df.index >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df.index <= pd.to_datetime(end_date)]

    returns = df[return_col].dropna()
    wealth = df[wealth_col].dropna()

    cagr = calculate_cagr(returns, periods_per_year=periods_per_year)
    vol = calculate_volatility(returns, periods_per_year=periods_per_year)
    sharpe = sharpe_ratio(returns, riskfree_rate, periods_per_year=periods_per_year)
    skew = skewness(returns)
    kurt = kurtosis(returns)
    var = var_historic(returns, level=5)
    cvar = cvar_historic(returns, level=5)
    drawdown = calculate_drawdown(returns)
    max_dd = drawdown["Drawdown"].min()


# Final wealth
    final_nominal_wealth = wealth.iloc[-1] if not wealth.empty else np.nan
    # Real wealth (optional)
    final_real_wealth = np.nan
    if "Real Wealth ($)" in df.columns:
        real_wealth = df["Real Wealth ($)"].dropna()
        if not real_wealth.empty:
            final_real_wealth = real_wealth.iloc[-1]

    # Years invested
    if not df.empty:
        years_invested = (df.index[-1] - df.index[0]).days / 365.25
    else:
        years_invested = np.nan

    # Build summary DataFrame
    summary = pd.DataFrame({
        "Asset": asset_label,
        "Start": df.index.min(),
        "End": df.index.max(),
        "Years Invested": round(years_invested, 2),
        "CAGR (%)": round(cagr * 100, 2),
        "Volatility (%)": round(vol * 100, 2),
        "Sharpe Ratio": round(sharpe, 2),
        "Skew": round(skew, 2),
        "Kurtosis": round(kurt, 2),
        "VaR (5%)": round(var, 4),
        "CVaR (5%)": round(cvar, 4),
        "Max Drawdown": round(max_dd, 4),
        "Final Nominal Wealth": round(final_nominal_wealth, 2),
        "Final Real Wealth": round(final_real_wealth, 2)
    }, index=[0])

    return summary


# Portfolio summary stats

def summary_stats(r, riskfree_rate=0.03, periods_per_year=12):
    """
    Return a DataFrame that contains aggregated summary stats for the returns in the columns of r.
    Assumes daily return input.
    """
    ann_r = r.aggregate(calculate_cagr, periods_per_year=periods_per_year)
    ann_vol = r.aggregate(calculate_volatility, periods_per_year=periods_per_year)
    ann_sr = r.aggregate(sharpe_ratio, riskfree_rate=riskfree_rate, periods_per_year=periods_per_year)
    dd = r.aggregate(lambda x: calculate_drawdown(x)["Drawdown"].min())
    skew = r.aggregate(skewness)
    kurt = r.aggregate(kurtosis)
    hist_var5 = r.aggregate(var_historic, level=5)
    hist_cvar5 = r.aggregate(cvar_historic, level=5)
    Asset_labs = r.columns.tolist()


    return pd.DataFrame({
        "Asset": Asset_labs,
        "Start": r.index.min(),
        "End": r.index.max(),
        "Annualized Return": ann_r,
        "Annualized Vol": ann_vol,
        "Annualised Sharpe Ratio": ann_sr,
        "Skewness": skew,
        "Kurtosis": kurt,
        "Historic VaR (5%)": hist_var5,
        "Historic CVaR (5%)": hist_cvar5,
        "Sharpe Ratio": ann_sr,
        "Max Drawdown": dd
    }).round(4)

