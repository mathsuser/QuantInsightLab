"""
backtest.py

Universal scenario-based backtest runners for investment strategies.

These functions allow you to run multi-start and rolling-horizon backtests
using any strategy function that follows the run_static_backtest interface.
They automatically extract and append final nominal and real wealth to the summary.

Typical use cases:
- Sequence-of-returns risk analysis
- Rolling window performance benchmarking
- Comparing different strategies or weighting schemes

Functions:
    - multi_start_backtest: Vary start date, fixed end date
    - rolling_horizon_backtest: Fixed investment horizon, rolling start dates

Author: Fatima Ezzahra Jabiri
Date: 2025-06-05
Updated: 2025-09-08
"""

import pandas as pd
from src.strategy.buy_and_hold.buy_and_hold import run_static_backtest


def multi_start_backtest(
    df, start_years, end_date, initial_investment=1.0, asset_label="", 
    backtest_strategy=run_static_backtest, **strategy_kwargs
):
    """
    Run a strategy for multiple start years, ending at the same end_date.

    Parameters:
        df (pd.DataFrame or pd.Series): Asset returns or wealth data.
        start_years (list of int): List of start years (e.g., [1970, 1971, ...]).
        end_date (str): End date for all backtests (YYYY-MM-DD).
        initial_investment (float): Initial portfolio value.
        asset_label (str): Optional label for the asset/strategy.
        backtest_strategy (callable): Strategy function (default: run_static_backtest).
        **strategy_kwargs: Additional arguments for the strategy function.

    Returns:
        pd.DataFrame: Summary statistics for each cohort, indexed by start year.
            Includes final nominal and real wealth if available.
    """
    records = []
    for year in start_years:
        year_dates = df[df.index.year == year].index
        if len(year_dates) == 0:
            print(f"No data for year {year}")
            continue
        start_date = year_dates[0]
        try:
            return_col = strategy_kwargs.pop("return_col", None)
            df_to_use = df
            if return_col is not None and return_col in df.columns:
                df_to_use = df_to_use[return_col]
                print(f"Using column '{return_col}' for backtest.")
            else:
                df_to_use = df

            # Slice DataFrame for the period [start_date, end_date]
            if isinstance(df_to_use, pd.DataFrame) or isinstance(df_to_use, pd.Series):
                df_period = df_to_use[(df_to_use.index >= start_date) & (df_to_use.index <= end_date)]
            else:
                df_period = df_to_use

            result = backtest_strategy(
                df_period,
                start_date=start_date,
                end_date=end_date,
                initial_wealth=initial_investment,
                return_summary=True,
                asset_label=asset_label,
                **strategy_kwargs
            )
            summary = result["Summary"]
            # Add nominal and real wealth if available
            if "Wealth Path" in result:
                summary["Final Nominal Wealth"] = result["Wealth Path"].iloc[-1]
            if "Real Wealth Path" in result:
                summary["Final Real Wealth"] = result["Real Wealth Path"].iloc[-1]
            summary["Start Year"] = year
            records.append(summary.iloc[0])
        except Exception as e:
            print(f"Backtest failed for {year}: {e}")
            continue
    return pd.DataFrame(records).set_index("Start Year")


def rolling_horizon_backtest(
    df, horizon_years=20, initial_investment=1.0, asset_label="", 
    backtest_strategy=run_static_backtest, **strategy_kwargs
):
    """
    Run a strategy for all rolling windows of a fixed investment horizon.

    Parameters:
        df (pd.DataFrame or pd.Series): Asset returns or wealth data.
        horizon_years (int): Number of years for each rolling window.
        initial_investment (float): Initial portfolio value.
        asset_label (str): Optional label for the asset/strategy.
        backtest_strategy (callable): Strategy function (default: run_static_backtest).
        **strategy_kwargs: Additional arguments for the strategy function.

    Returns:
        pd.DataFrame: Summary statistics for each window, indexed by start date.
            Includes final nominal and real wealth if available.
    """
    results = []
    dates = df.index
    freq = pd.infer_freq(dates)
    periods_per_year = 12 if freq and "ME" in freq else 252 if freq and "D" in freq else 12

    for i, start in enumerate(dates):
        if periods_per_year == 12:
            end_idx = i + horizon_years * 12 - 1
        else:
            end_idx = i + horizon_years * periods_per_year - 1
        if end_idx >= len(dates):
            break
        end = dates[end_idx]
        try:
            result = backtest_strategy(
                df,
                start_date=start,
                end_date=end,
                initial_wealth=initial_investment,
                return_summary=True,
                asset_label=asset_label,
                **strategy_kwargs
            )
            summary = result["Summary"]
            if "Wealth Path" in result:
                summary["Final Nominal Wealth"] = result["Wealth Path"].iloc[-1]
            if "Real Wealth Path" in result:
                summary["Final Real Wealth"] = result["Real Wealth Path"].iloc[-1]
            summary["Start"] = start
            summary["End"] = end
            results.append(summary.iloc[0])
        except Exception:
            continue
    return pd.DataFrame(results).set_index("Start")