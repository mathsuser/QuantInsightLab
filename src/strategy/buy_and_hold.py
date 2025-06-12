"""
Module: buy_and_hold.py
Purpose: Unified static buy-and-hold backtest engine for single or multi-asset cases.

This module provides a flexible backtesting function for buy-and-hold strategies, supporting both single-asset and multi-asset portfolios. It can handle raw return series, wealth index DataFrames, and multi-asset return matrices with user-specified weights. The function computes nominal and real wealth paths, supports tracking of drifted weights, and can return summary statistics for performance analysis.

Features:
    - Handles single-asset and multi-asset backtests with or without weights.
    - Supports custom start/end dates and initial wealth.
    - Computes nominal and real wealth paths.
    - Optionally tracks drifted asset weights over time.
    - Returns detailed summary statistics for reporting and analysis.
    - Designed for integration with broader portfolio analysis and reporting pipelines.

Dependencies:
    - pandas
    - numpy
    - portfolio.core (for portfolio return calculations)
    - performance.statistics (for summary statistics and reporting)

Author: Fatima Ezzahra Jabiri
Created: 2025-06-04
"""
import pandas as pd
import numpy as np
import portfolio.core as port
from performance.statistics import single_asset_backtest_summary, summary_stats

def run_static_backtest(
    df, weights=None, start_date=None, end_date=None,
    initial_wealth=1.0, real_cols=True, return_summary=False, track_weights=False, asset_label=""
):
    """
    Unified static buy-and-hold backtest engine for single or multi-asset cases.
    Handles:
      - Multi-asset return matrix (with weights)
      - Single-asset wealth DataFrame (with "Nominal Wealth ($)")
      - Single-asset returns Series/DataFrame (with returns only)

    Parameters:
        df (pd.DataFrame): Either:
            - Multi-asset return matrix (if weights provided)
            - Single-asset wealth index DataFrame with "Nominal Wealth ($)" column
        weights (np.ndarray or pd.Series, optional): Asset weights (for multi-asset case)
        start_date (str): Start of backtest period.
        end_date (str): End of backtest period.
        initial_wealth (float): Initial portfolio value.
        real_cols (bool): If True, includes real wealth path if available.
        return_summary (bool): If True, return dict with summary info.
        track_weights (bool): If True, tracks evolving (drifted) asset weights.

    Returns:
        dict: {
            "Wealth Path": pd.Series,
            "Real Wealth Path": pd.Series (if applicable),
            "Summary": pd.DataFrame (if return_summary=True),
            "Drifted Weights": pd.DataFrame (if track_weights=True),
        }


    """
    df = df.copy()
    if start_date:
        df = df[df.index >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df.index <= pd.to_datetime(end_date)]
    result = {}

    # --- Multi-asset portfolio case ---
    if weights is not None:
        if isinstance(weights, np.ndarray):
            weights = pd.Series(weights, index=df.columns)
        else:
            weights = weights.loc[df.columns]  # align

        port_rets = df @ weights
        wealth = (1 + port_rets).cumprod() * initial_wealth
        result["Wealth Path"] = wealth

        if track_weights:
            asset_wealth = (1 + df).cumprod() * weights * initial_wealth
            drifted_weights = asset_wealth.div(asset_wealth.sum(axis=1), axis=0)
            result["Drifted Weights"] = drifted_weights

        # Portfolio summary using your summary_stats function
        if return_summary:
            stats_df = summary_stats(df, periods_per_year=12)
            result["Summary"] = stats_df

    # --- Single asset with wealth columns ---
    elif "Nominal Wealth ($)" in df.columns:
        rebased = df["Nominal Wealth ($)"] / df["Nominal Wealth ($)"].iloc[0]
        wealth = rebased * initial_wealth
        result["Wealth Path"] = wealth

        if real_cols and "Real Wealth ($)" in df.columns:
            rebased_real = df["Real Wealth ($)"] / df["Real Wealth ($)"].iloc[0]
            result["Real Wealth Path"] = rebased_real * initial_wealth

        if return_summary:
            summary = single_asset_backtest_summary(
                df, asset_label=asset_label, return_col="Monthly Return", wealth_col="Nominal Wealth ($)",
                start_date=start_date, end_date=end_date
            )
            result["Summary"] = summary

    # --- Single asset returns time series (no wealth columns) ---
    elif (isinstance(df, pd.Series) or (isinstance(df, pd.DataFrame) and df.shape[1] == 1)) and not df.index.isnull().any():
    # Accepts a Series or single-column DataFrame of returns
        rets = df.squeeze()
        wealth = (1 + rets).cumprod() * initial_wealth
        result["Wealth Path"] = wealth

        if return_summary:
            # Build a DataFrame compatible with single_asset_backtest_summary
            temp_df = pd.DataFrame({
                "Monthly Return": rets,
                "Nominal Wealth ($)": wealth
            })
            summary = single_asset_backtest_summary(
                temp_df,
                asset_label=asset_label,
                return_col="Monthly Return",
                wealth_col="Nominal Wealth ($)",
                start_date=start_date,
                end_date=end_date
            )
            result["Summary"] = summary

    else:
        raise ValueError("Unsupported input format. Provide weights, a single-asset wealth DataFrame, or a returns series.")

    return result

