"""
statistics.py
-------------
Performance and risk statistics for return series and portfolios.

This module provides:
- CAGR and annualized volatility
- Sharpe ratio with constant RFR and with time-varying RFR
- Excess-returns utilities
- Historical VaR and CVaR (Expected Shortfall)
- Drawdown metrics
- Summary stats aggregation with optional time-varying risk-free rates

Notes
-----
* All functions assume inputs are pandas Series/DataFrames indexed by datetime-like indices.
* Risk-free inputs MUST be at the same frequency as the return series when passed as time series.
* For Sharpe, we use the **arithmetic mean of excess returns** divided by the **standard deviation of excess returns**,
  annualized by sqrt(periods_per_year). This is consistent with Sharpe (1966, 1994) and common industry practice.


Future roadmap:
- Extend to risk-adjusted alpha, beta, and multi-factor diagnostics



Author: Fatima Ezzahra Jabiri
Date: 2025-06-05
Updated: 2025-09-12

"""

import numpy as np
import pandas as pd


from typing import Optional, Union, Tuple, Dict
import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# Core utilities
# -----------------------------------------------------------------------------

def annual_yield_to_periodic_hpr(y_annual: pd.Series,
                                 periods_per_year: int = 12,
                                 compounding: str = "discrete") -> pd.Series:
    """
    Convert an annualized nominal yield into a periodic holding-period return (HPR).

    Parameters
    ----------
    y_annual : pd.Series
        Annualized nominal yield (e.g., 1y deposit rate), expressed in decimal (0.05 = 5%).
    periods_per_year : int, default 12
        Number of periods per year (12 for monthly, 252 for daily, etc.).
    compounding : {"discrete", "simple"}, default "discrete"
        - "discrete": r_period = (1 + y_annual) ** (1/PPY) - 1
        - "simple"  : r_period = y_annual / PPY

    Returns
    -------
    pd.Series
        Periodic holding-period returns aligned to y_annual.

    Notes
    -----
    Use this BEFORE passing a risk-free series to Sharpe functions if your RF data
    is stored as an annualized yield instead of a periodic holding-period return.
    """
    y = pd.Series(y_annual, copy=True).astype(float)
    if compounding == "discrete":
        return (1.0 + y) ** (1.0 / periods_per_year) - 1.0
    elif compounding == "simple":
        return y / periods_per_year
    else:
        raise ValueError("compounding must be 'discrete' or 'simple'.")





def calculate_cagr(returns: pd.Series, periods_per_year: int = 12) -> float:
    """
    Computes the Compound Annual Growth Rate (CAGR) of a return series.

    This represents the annualized geometric return, assuming compounding.
    For a 1-year horizon (12 periods), it reduces to the geometric average:
        1 + CAGR = product(1 + r_i), for monthly r_i over 12 months

    Parameters
    ----------
    returns : pd.Series
        Periodic total returns (simple returns), e.g., monthly portfolio returns.
    periods_per_year : int, default 12
        Number of periods per year.

    Returns
    -------
    float
        Compound annual growth rate. Returns NaN if invalid (e.g., non-positive gross path).

    Important
    ---------
    - Input must be TOTAL returns, not excess returns. For excess returns, CAGR is not well-defined
      because (1 + excess) can be <= 0.
    """
    r = pd.Series(returns).dropna()
    if r.empty:
        return np.nan
    gross = 1.0 + r
    if (gross <= 0).any():
        # Path cannot be compounded geometrically
        return np.nan
    compounded = float(gross.prod())
    n = len(r)
    return compounded ** (periods_per_year / n) - 1.0
def calculate_volatility(returns: pd.Series,
                         periods_per_year: int = 12,
                         ddof: int = 1) -> float:
    """
    Compute the annualized volatility (standard deviation) of periodic returns.

    Parameters
    ----------
    returns : pd.Series
        Periodic returns (simple or log — but be consistent with your usage).
    periods_per_year : int, default 12
        Number of periods per year.
    ddof : int, default 1
        Delta degrees of freedom for sample standard deviation.

    Returns
    -------
    float
        Annualized standard deviation. NaN if not computable.

    Notes
    -----
    This is the plain estimator. If returns exhibit serial correlation (common in bonds),
    the simple sqrt(PPY) scaling can overstate Sharpe. A HAC/Newey–West adjustment can be
    added later if needed.
    """
    r = pd.Series(returns).dropna()
    if r.empty:
        return np.nan
    return float(r.std(ddof=ddof) * np.sqrt(periods_per_year))



# -----------------------------------------------------------------------------
# Statistical metrics: Skewness, Kurtosis
# -----------------------------------------------------------------------------


def skewness(r):
    """
    Robust skewness using scipy.stats.skew (bias-corrected, matches industry standard).
    Returns a float for Series, or Series for DataFrame.
    """
    from scipy.stats import skew as scipy_skew
    if isinstance(r, pd.DataFrame):
        return r.apply(lambda x: scipy_skew(x.dropna(), bias=False), axis=0)
    else:
        return scipy_skew(pd.Series(r).dropna(), bias=False)


def kurtosis(r):
    """
    Robust kurtosis using scipy.stats.kurtosis (Fisher definition, bias-corrected).
    Returns a float for Series, or Series for DataFrame.
    """
    from scipy.stats import kurtosis as scipy_kurtosis
    if isinstance(r, pd.DataFrame):
        # Add 3 to get Pearson kurtosis (normal=3)
        return r.apply(lambda x: scipy_kurtosis(x.dropna(), fisher=True, bias=False) + 3, axis=0)
    else:
        return scipy_kurtosis(pd.Series(r).dropna(), fisher=True, bias=False) + 3


# -----------------------------------------------------------------------------
# Excess returns & Sharpe
# -----------------------------------------------------------------------------

def compute_excess_returns(rets_df: pd.DataFrame,
                           rf: Union[float, pd.Series, pd.DataFrame],
                           kind: str = "simple") -> pd.DataFrame:
    """
    Compute excess returns for assets vs time-varying or scalar risk-free rate.

    Parameters
    ----------
    rets_df : pd.DataFrame
        Asset returns (indexed by date, columns=tickers). Must be periodic holding-period returns.
    rf : float | pd.Series | pd.DataFrame
        Risk-free rate. If float, assumed constant per period.
        If Series, must be at the same frequency as rets_df.
        If DataFrame, must contain a column named "RF".
    kind : {"simple", "log"}, default "simple"
        - "simple": excess = R - Rf
        - "log"   : excess = ln(1+R) - ln(1+Rf)

    Returns
    -------
    pd.DataFrame
        Excess returns aligned on the common index.

    Notes
    -----
    * If your risk-free data are ANNUALIZED yields, convert them first using
      `annual_yield_to_periodic_hpr`.
    """
    # Extract RF series
    if isinstance(rf, (int, float)):
        rf_series = pd.Series(float(rf), index=rets_df.index)
    elif isinstance(rf, pd.Series):
        rf_series = rf
    elif isinstance(rf, pd.DataFrame):
        if "RF" not in rf.columns:
            raise ValueError("rf DataFrame must contain an 'RF' column.")
        rf_series = rf["RF"]
    else:
        raise TypeError("rf must be float, Series, or DataFrame with an 'RF' column.")

    # Align
    common_index = rets_df.index.intersection(rf_series.index)
    r = rets_df.loc[common_index]
    rf_aligned = rf_series.loc[common_index]

    if kind == "simple":
        return r.subtract(rf_aligned, axis=0)
    elif kind == "log":
        return np.log1p(r).subtract(np.log1p(rf_aligned), axis=0)
    else:
        raise ValueError("kind must be 'simple' or 'log'.")


def sharpe_ratio(r: pd.Series,
                 riskfree_rate: float,
                 periods_per_year: int,
                 ddof: int = 1,
                 tol: float = 1e-12) -> float:
    """
    Compute annualized Sharpe ratio with a constant (scalar) risk-free rate.

    Parameters
    ----------
    r : pd.Series
        Periodic asset total returns.
    riskfree_rate : float
        Annual risk-free rate in decimal (e.g., 0.02 = 2%). Will be converted
        to per-period Rf using discrete compounding.
    periods_per_year : int
        Number of periods per year for the input returns.
    ddof : int, default 1
        Delta degrees of freedom for sample std.
    tol : float, default 1e-12
        Variance tolerance below which Sharpe is reported as NaN.

    Returns
    -------
    float
        Annualized Sharpe ratio computed as mean(excess)/std(excess) * sqrt(PPY).

    Notes
    -----
    - Numerator uses arithmetic mean of excess returns.
    - Denominator uses standard deviation of excess returns.
    """
    # Convert annual risk-free rate to per-period (discrete compounding)
    rf_per_period = (1.0 + float(riskfree_rate)) ** (1.0 / periods_per_year) - 1.0
    x = (pd.Series(r) - rf_per_period).dropna()
    if x.empty:
        return np.nan
    mean_m = float(x.mean())
    std_m = float(x.std(ddof=ddof))
    if not np.isfinite(std_m) or std_m < tol:
        return np.nan
    return (mean_m / std_m) * np.sqrt(periods_per_year)





def sharpe_ratio_timeseries(r: pd.Series,
                            rf_series: pd.Series,
                            periods_per_year: int = 12,
                            kind: str = "simple",
                            ddof: int = 1,
                            tol: float = 1e-12) -> float:
    """
    Compute annualized Sharpe ratio using a time series of risk-free rates.

    Parameters
    ----------
    r : pd.Series
        Periodic total returns of the asset/portfolio.
    rf_series : pd.Series
        Periodic risk-free returns (holding-period), same frequency as r. If you have
        annualized yields, convert them first via `annual_yield_to_periodic_hpr`.
    periods_per_year : int, default 12
        Number of periods per year.
    kind : {"simple", "log"}, default "simple"
        - "simple": excess = R - Rf
        - "log"   : excess = ln(1+R) - ln(1+Rf)
    ddof : int, default 1
        Delta degrees of freedom for sample std.
    tol : float, default 1e-12
        Variance tolerance below which Sharpe is reported as NaN.

    Returns
    -------
    float
        Annualized Sharpe ratio computed from the excess-return series.

    Notes
    -----
    The function strictly inner-aligns r and rf_series and drops NaNs, to avoid
    silent misalignment. If excess volatility is ~0 (e.g., cash vs rf), returns NaN.
    """
    r_al, rf_al = pd.Series(r).align(pd.Series(rf_series), join="inner")
    r_al = r_al.dropna()
    rf_al = rf_al.dropna()
    idx = r_al.index.intersection(rf_al.index)
    if len(idx) == 0:
        return float("nan")
    r_al, rf_al = r_al.loc[idx], rf_al.loc[idx]

    if kind == "simple":
        x = (r_al - rf_al).replace([np.inf, -np.inf], np.nan).dropna()
    elif kind == "log":
        x = (np.log1p(r_al) - np.log1p(rf_al)).replace([np.inf, -np.inf], np.nan).dropna()
    else:
        raise ValueError("kind must be 'simple' or 'log'.")

    if x.empty:
        return float("nan")

    mean_m = float(x.mean())
    std_m = float(x.std(ddof=ddof))
    if not np.isfinite(std_m) or std_m < tol:
        return float("nan")
    return (mean_m / std_m) * np.sqrt(periods_per_year)


# -----------------------------------------------------------------------------
# Risk metrics: VaR, CVaR, Drawdown
# -----------------------------------------------------------------------------

def calculate_drawdown(returns: pd.Series) -> pd.DataFrame:
    """
    Compute wealth index, previous peaks, and drawdowns from periodic returns.

    Parameters
    ----------
    returns : pd.Series
        Periodic returns.

    Returns
    -------
    pd.DataFrame
        Columns:
        - wealth_index : cumulative wealth assuming initial 1.0
        - previous_peaks: running maximum of wealth_index
        - drawdown     : drawdown series (wealth_index / previous_peaks - 1)
    """
    r = pd.Series(returns).dropna()
    if r.empty:
        return pd.DataFrame(columns=["wealth_index", "previous_peaks", "drawdown"])
    wealth = (1.0 + r).cumprod()
    peaks = wealth.cummax().clip(lower=1.0)
    dd = wealth / peaks - 1.0
    return pd.DataFrame({"wealth_index": wealth, "previous_peaks": peaks, "drawdown": dd})


def max_drawdown(returns: pd.Series) -> float:
    """
    Compute the maximum drawdown from a return series.

    Parameters
    ----------
    returns : pd.Series
        Periodic returns.

    Returns
    -------
    float
        Minimum value of the drawdown series (a negative number). NaN if undefined.
    """
    dd = calculate_drawdown(returns)
    if dd.empty:
        return np.nan
    return float(dd["drawdown"].min())


def var_historic(r, level=5):
    """
    Returns the historic Value at Risk at a specified level
    i.e. returns the number such that "level" percent of the returns
    fall below that number, and the (100-level) percent are above
    """
    if isinstance(r, pd.DataFrame):
        return r.aggregate(var_historic, level=level)
    elif isinstance(r, pd.Series):
        r = r.dropna()
        if r.empty:
            return np.nan
        return -np.percentile(r, level)
    else:
        raise TypeError("Expected r to be a Series or DataFrame")

def cvar_historic(r, level=5):
    """
    Computes the Conditional VaR of Series or DataFrame
    """
    if isinstance(r, pd.Series):
        r = r.dropna()
        if r.empty:
            return np.nan
        var_val = var_historic(r, level=level)
        is_beyond = r <= -var_val if np.isfinite(var_val) else False
        if not np.any(is_beyond):
            return np.nan
        return -r[is_beyond].mean()
    elif isinstance(r, pd.DataFrame):
        return r.aggregate(cvar_historic, level=level)
    else:
        raise TypeError("Expected r to be a Series or DataFrame")


# -----------------------------------------------------------------------------
# Summary statistics aggregators
# -----------------------------------------------------------------------------


# Single asset summary stats
def single_asset_backtest_summary(
    df,
    asset_label="",
    return_col="Monthly Return",
    wealth_col="Nominal Wealth",
    riskfree_rate=0.03,
    rf_series=None,
    start_date=None,
    end_date=None,
    periods_per_year=12,
    var_alpha=0.05,
    kind="simple"
):
    """
    Computes summary stats for a single asset over a given time window.
    Uses nominal returns for Sharpe, volatility, drawdowns, etc.
    Supports constant or time-varying risk-free rates for Sharpe ratio.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with return and wealth columns.
    asset_label : str
        Name of the asset.
    return_col : str
        Name of the column with nominal monthly returns.
    wealth_col : str
        Name of the column with nominal wealth path.
    riskfree_rate : float
        Annual risk-free rate for Sharpe ratio calculation (used if rf_series is None).
    rf_series : pd.Series or None
        Optional time-varying risk-free rate (periodic HPR, same index as returns).
    start_date : str or pd.Timestamp, optional
        Optional start date for lookback.
    end_date : str or pd.Timestamp, optional
        Optional end date for lookback.
    periods_per_year : int, default 12
        Number of return periods per year.
    kind : {"simple", "log"}, default "simple"
        Excess return definition for Sharpe ratio.

    Returns
    -------
    pd.DataFrame
        Summary statistics for the asset.
    """
    df = df.copy()
    if start_date:
        df = df[df.index >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df.index <= pd.to_datetime(end_date)]

    if wealth_col == "Nominal Wealth" and wealth_col not in df and "Nominal Wealth ($)" in df:
        wealth_col = "Nominal Wealth ($)"
    returns = df[return_col].dropna()
    wealth = df[wealth_col].dropna()

    # Low dispersion alone does not identify a cash account.
    is_cash = asset_label.lower() in ["cash", "rf", "risk-free", "cash (rf)"] and returns.std() < 1e-8

    cagr = calculate_cagr(returns, periods_per_year=periods_per_year)
    if is_cash:
        vol = 0
        sharpe = "n/a"
        skew = "n/a"
        kurt = "n/a"
        var = "n/a"
        cvar = "n/a"
        max_dd = 0
        rf_mode = "cash"
    else:
        vol = calculate_volatility(returns, periods_per_year=periods_per_year)
        if rf_series is not None:
            sharpe = sharpe_ratio_timeseries(returns, rf_series, periods_per_year=periods_per_year, kind=kind)
            rf_mode = "time-varying"
        else:
            sharpe = sharpe_ratio(returns, riskfree_rate, periods_per_year=periods_per_year)
            rf_mode = "constant"
        skew = skewness(returns)
        kurt = kurtosis(returns)
        var = var_historic(returns, level=100 * var_alpha)
        cvar = cvar_historic(returns, level=100 * var_alpha)
        drawdown = calculate_drawdown(returns)
        max_dd = drawdown["drawdown"].min() if "drawdown" in drawdown else np.nan

    final_nominal_wealth = wealth.iloc[-1] if not wealth.empty else np.nan
    final_real_wealth = np.nan
    if "Real Wealth ($)" in df.columns:
        real_wealth = df["Real Wealth ($)"].dropna()
        if not real_wealth.empty:
            final_real_wealth = real_wealth.iloc[-1]

    years_invested = len(returns) / periods_per_year

    # Align single-asset summary keys/units with portfolio `summary_stats`
    var_name = f"VaR_{int(var_alpha*100)}%"
    cvar_name = f"CVaR_{int(var_alpha*100)}%"

    summary = pd.DataFrame({
        "Asset": asset_label,
        "Start": df.index.min(),
        "End": df.index.max(),
        "Years Invested": round(years_invested, 2),
        "Annualized Return": round(cagr, 4),
        "Annualized Vol": round(vol, 4) if not is_cash else vol,
        "Annualised Sharpe Ratio": round(sharpe, 4) if not is_cash and isinstance(sharpe, (int, float)) else sharpe,
        "Skewness": round(skew, 4) if not is_cash and isinstance(skew, (int, float)) else skew,
        "Kurtosis": round(kurt, 4) if not is_cash and isinstance(kurt, (int, float)) else kurt,
        var_name: round(var, 4) if not is_cash and isinstance(var, (int, float)) else var,
        cvar_name: round(cvar, 4) if not is_cash and isinstance(cvar, (int, float)) else cvar,
        "Max Drawdown": round(max_dd, 4) if not is_cash and isinstance(max_dd, (int, float)) else max_dd,
        "Final Nominal Wealth": round(final_nominal_wealth, 2),
        "Final Real Wealth": round(final_real_wealth, 2)
    }, index=[0])

    # preserve metadata attributes similar to summary_stats
    summary.attrs["periods_per_year"] = periods_per_year
    summary.attrs["rf_mode"] = rf_mode
    summary.attrs["rf_note"] = "If rf_mode='time-varying', rf_series was used and must be periodic HPR."

    return summary


# Portfolio summary stats

def summary_stats(r: pd.DataFrame,
                  riskfree_rate: float = 0.03,
                  periods_per_year: int = 12,
                  rf_series: Optional[pd.Series] = None,
                  var_alpha: float = 0.05) -> pd.DataFrame:
    """
    Aggregate summary statistics for each column of a return matrix.

    Parameters
    ----------
    r : pd.DataFrame
        Periodic total returns. Columns are assets/strategies.
    riskfree_rate : float, default 0.03
        Annual risk-free rate (used ONLY if rf_series is None).
    periods_per_year : int, default 12
        Number of periods per year.
    rf_series : pd.Series or None, default None
        Optional time-varying risk-free periodic return series. When provided,
        Sharpe is computed vs this series using `sharpe_ratio_timeseries`.
    var_alpha : float, default 0.05
        Tail probability for VaR/CVaR.

    Returns
    -------
    pd.DataFrame
        Index = metrics, Columns = assets.
        Includes CAGR, Volatility, Sharpe, MaxDD, VaR_alpha, CVaR_alpha.

    Notes
    -----
    - CAGR is computed on TOTAL returns.
    - Sharpe uses time-varying RF if rf_series is provided; otherwise, constant annual RF.
    - If an asset is effectively "cash" equals RF, Sharpe may be NaN (undefined) due to ~zero excess variance.
    """
    if not isinstance(r, pd.DataFrame):
        raise TypeError("r must be a pandas DataFrame")

    # Basic stats
    ann_r = r.aggregate(calculate_cagr, periods_per_year=periods_per_year)
    ann_vol = r.aggregate(calculate_volatility, periods_per_year=periods_per_year)
    # Sharpe (choose mode)
    if rf_series is not None:
        def _sr_timeseries(col: pd.Series) -> float:
            return sharpe_ratio_timeseries(col, rf_series, periods_per_year=periods_per_year)
        ann_sr = r.aggregate(_sr_timeseries)
        rf_mode = "time-varying"
    else:
        ann_sr = r.aggregate(sharpe_ratio, riskfree_rate=riskfree_rate, periods_per_year=periods_per_year)
        rf_mode = "constant"

    # Tail risk & drawdowns:

    dd = r.aggregate(lambda x: calculate_drawdown(x)["drawdown"].min())
    skew = r.aggregate(skewness)
    kurt = r.aggregate(kurtosis)
    hist_var5 = r.aggregate(var_historic, level=var_alpha*100)
    hist_cvar5 = r.aggregate(cvar_historic, level=var_alpha*100)
    Asset_labs = r.columns.tolist()

    # Compute per-asset "Years Invested" and final nominal wealth (starting from 1.0)
    # We compute per-column so assets with different null / date ranges are handled.
    def _years_invested(col: pd.Series) -> float:
        s = col.dropna()
        if s.empty:
            return np.nan
        return len(s) / periods_per_year

    def _final_nominal_wealth(col: pd.Series) -> float:
        s = col.dropna()
        if s.empty:
            return np.nan
        return (1.0 + s).cumprod().iloc[-1]

    years_series = r.aggregate(_years_invested)
    final_nominal_series = r.aggregate(_final_nominal_wealth)

    # Final real wealth is not derivable from returns alone; set NaN placeholder.
    final_real_series = pd.Series([np.nan] * len(Asset_labs), index=Asset_labs)

    out = pd.DataFrame({
        "Asset": Asset_labs,
        "Start": r.index.min(),
        "End": r.index.max(),
        "Years Invested": years_series.round(2),
        "Annualized Return": ann_r,
        "Annualized Vol": ann_vol,
        "Annualised Sharpe Ratio": ann_sr,
        "Skewness": skew,
        "Kurtosis": kurt,
        f"VaR_{int(var_alpha*100)}%": hist_var5,
        f"CVaR_{int(var_alpha*100)}%": hist_cvar5,
        "Max Drawdown": dd,
        "Final Nominal Wealth": final_nominal_series.round(2),
        "Final Real Wealth": final_real_series
    }).round(4)

    # Attach basic metadata as attributes
    out.attrs["periods_per_year"] = periods_per_year
    out.attrs["rf_mode"] = rf_mode
    out.attrs["rf_note"] = "If rf_mode='time-varying', rf_series was used and must be periodic HPR."
    return out


# -----------------------------------------------------------------------------
# Rolling statistics
# -----------------------------------------------------------------------------


def rolling_sharpe(r: pd.Series,
                   rf: Optional[Union[float, pd.Series]] = None,
                   window: int = 120,
                   min_periods: int = 60,
                   periods_per_year: int = 12,
                   kind: str = "simple") -> pd.Series:
    """
    Compute a rolling (annualized) Sharpe ratio time series for a single return series.

    Parameters
    ----------
    r : pd.Series
        Periodic total returns for the asset/portfolio.
    rf : float | pd.Series | None, default None
        If float, interpreted as constant annual risk-free rate (converted to per-period internally).
        If Series, interpreted as periodic Rf at same frequency as r.
        If None, Sharpe is computed vs 0.
    window : int, default 120
        Rolling window length in periods (e.g., 120 months = 10 years).
    min_periods : int, default 60
        Minimum periods required to compute a Sharpe value; otherwise NaN.
    periods_per_year : int, default 12
        Number of periods per year.
    kind : {"simple", "log"}, default "simple"
        Excess return definition when rf is a time series.

    Returns
    -------
    pd.Series
        Rolling annualized Sharpe ratio indexed like r.

    Notes
    -----
    For rf as a float, the annual-to-period conversion uses discrete compounding.
    """
    r = pd.Series(r).dropna()

    if isinstance(rf, (int, float)) and rf is not None:
        # Convert annual RF to per-period
        rf_per = (1.0 + float(rf)) ** (1.0 / periods_per_year) - 1.0
        x = r - rf_per
    elif isinstance(rf, pd.Series):
        r_al, rf_al = r.align(rf, join="inner")
        if kind == "simple":
            x = (r_al - rf_al).dropna()
        elif kind == "log":
            x = (np.log1p(r_al) - np.log1p(rf_al)).dropna()
        else:
            raise ValueError("kind must be 'simple' or 'log'.")
    else:
        x = r.copy()  # excess vs 0

    def _sh(win: pd.Series) -> float:
        if win.count() < min_periods:
            return np.nan
        mu = win.mean()
        sd = win.std(ddof=1)
        if not np.isfinite(sd) or sd < 1e-12:
            return np.nan
        return (mu / sd) * np.sqrt(periods_per_year)

    return x.rolling(window=window, min_periods=min_periods).apply(_sh, raw=False)
