"""
Module: visualize.py
Purpose: Draft visualization toolkit for portfolio, backtest, and bond analytics.

This module provides a collection of plotting functions for visualizing time series, wealth paths, cumulative returns, grouped metrics, histograms, and bond cash flows. It is intended as a flexible, general-purpose visualization layer for research and reporting in portfolio analysis, backtesting, and fixed income analytics.

Note:
    - This module is a draft and has not been fully reviewed or optimized.
    - Functions are designed for interactive exploration and prototyping.
    - API and implementation may change as the codebase matures.

Features:
    - Time series plotting for one or more columns with normalization and filtering.
    - Dual-axis plotting for nominal and real wealth.
    - Bar and box plots for grouped performance metrics.
    - Cumulative returns bar charts by cohort or period.
    - Histograms for rolling or scenario outcomes.
    - Bond cash flow bar chart visualization.

Dependencies:
    - matplotlib
    - seaborn
    - pandas
    - numpy

Author: Fatima Ezzahra Jabiri
Created: 2025-06
"""
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import pandas as pd
import numpy as np


def plot_time_series(
    df: pd.DataFrame,
    columns: list,
    title: str = "Time Series Plot",
    ylabel: str = "Value",
    xlabel: str = "Date",
    labels: list = None,
    colors: list = None,
    normalize: bool = False,
    grid: bool = True,
    figsize: tuple = (14, 6),
    linewidth: float = 2.0,
    legend_loc: str = "best",
    show: bool = True,
    save_path: str = None,
    start_date=None,
    end_date=None,
):
    """
    Generic time series plot for one or more columns.

    Parameters:
        df (pd.DataFrame): Time-indexed DataFrame.
        columns (list): List of column names to plot.
        title (str): Plot title.
        ylabel (str): Y-axis label.
        xlabel (str): X-axis label.
        labels (list): Legend labels (optional).
        colors (list): List of colors (optional).
        normalize (bool): Normalize all series to start at 1.
        grid (bool): Show grid.
        figsize (tuple): Figure size.
        linewidth (float): Line width.
        legend_loc (str): Location of legend.
        show (bool): Whether to display the plot.
        save_path (str): If provided, saves the plot to this path.
        start_date, end_date: Optional start and end date filters.

    Returns:
        None
    """
    # Apply date filtering if provided
    if start_date:
        df = df[df.index >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df.index <= pd.to_datetime(end_date)]

    if labels is None:
        labels = columns
    if colors is None:
        colors = [None] * len(columns)

    plt.figure(figsize=figsize)

    for i, col in enumerate(columns):
        if normalize:
            series = df[col] / df[col].iloc[0]
        else:
            series = df[col]

        plt.plot(df.index, series, label=labels[i], color=colors[i], linewidth=linewidth)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if grid:
        plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc=legend_loc)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)

    if show:
        plt.show()
    else:
        plt.close()

def plot_wealth_over_time(
    df: pd.DataFrame,
    wealth_cols=("Nominal Wealth ($)", "Real Wealth ($)"),
    title_prefix: str = "",
    figsize: tuple = (14, 6),
    show: bool = True,
    save_path: str = None
):
    """
    Plots nominal and real wealth over time using two y-axes.

    Parameters:
        df (pd.DataFrame): DataFrame with wealth columns.
        wealth_cols (tuple): Tuple of column names for nominal and real wealth.
        title_prefix (str): Optional prefix for title.
        figsize (tuple): Size of the plot.
        show (bool): Whether to display the plot.
        save_path (str): Path to save the plot.

    Returns:
        None
    """
    fig, ax1 = plt.subplots(figsize=figsize)

    color1 = "tab:blue"
    color2 = "tab:green"

    ax1.plot(df.index, df[wealth_cols[0]], label="Nominal Wealth", color=color1, linewidth=2)
    ax1.set_ylabel("Nominal Wealth ($)", color=color1)
    ax1.tick_params(axis='y', labelcolor=color1)

    ax2 = ax1.twinx()
    ax2.plot(df.index, df[wealth_cols[1]], label="Real Wealth", color=color2, linestyle="--", linewidth=2)
    ax2.set_ylabel("Real Wealth ($)", color=color2)
    ax2.tick_params(axis='y', labelcolor=color2)

    plt.title(f"{title_prefix}Nominal vs Real Wealth Over Time")
    ax1.grid(True, linestyle="--", alpha=0.7)
    fig.tight_layout()

    if save_path:
        plt.savefig(save_path)
    if show:
        plt.show()
    else:
        plt.close()


def plot_cumulative_returns_bar(
    df: pd.DataFrame,
    return_col: str = "Cumulative Return",
    index_col: str = None,
    title: str = "Cumulative Returns by Period",
    color: str = "skyblue",
    ylabel: str = "Cumulative Return (%)",
    xlabel: str = "Start Year",
    figsize: tuple = (12, 6),
    show: bool = True,
    save_path: str = None
):
    """
    Plots cumulative return bar chart across start years or periods.
    This was typically applied after running multi_start_backtest() to answer:

    🔎 “If I had started investing in year X, what would my total return have been by 2023?”

    Parameters:
        df (pd.DataFrame): DataFrame with return column.
        return_col (str): Column name with return values (in decimal).
        index_col (str): Optional column to use as x-axis labels (default is index).
        title (str): Plot title.
        color (str): Bar color.
        ylabel (str): Y-axis label.
        xlabel (str): X-axis label.
        figsize (tuple): Plot size.
        show (bool): Whether to display plot.
        save_path (str): If set, saves the figure to file.

    Returns:
        None
    """
    x_labels = df[index_col] if index_col else df.index
    y_values = df[return_col] * 100  # convert to percent

    plt.figure(figsize=figsize)
    plt.bar(x_labels, y_values, color=color)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
    if show:
        plt.show()
    else:
        plt.close()





def plot_grouped_metric(
    df: pd.DataFrame,
    group_col: str = "Generation",
    value_col: str = "Cumulative Return",
    agg: str = "mean",  # "mean" or "box"
    value_is_percentage: bool = True,
    title: str = None,
    palette: str = "Set2",
    ylabel: str = None,
    figsize: tuple = (12, 6),
    show: bool = True,
    save_path: str = None
):
    """
    Plots grouped comparison of performance metrics across cohorts (e.g. by Generation, Decade, Horizon).

    Scenarios:
    - Compare average real vs nominal cumulative returns by generation.
    - Visualize CAGR dispersion by decade.
    - Assess return variability for different strategy types.

    Parameters:
        df (pd.DataFrame): Must contain group_col and value_col.
        group_col (str): Column to group by (e.g. 'Generation', 'Decade').
        value_col (str): Metric column to compare (e.g. 'Real Cumulative Return', 'CAGR (%)').
        agg (str): 'mean' for bar plot, 'box' for boxplot.
        value_is_percentage (bool): Whether to multiply values by 100 for display.
        title (str): Plot title.
        palette (str): Seaborn palette.
        ylabel (str): Y-axis label (auto-filled if None).
        figsize (tuple): Size of the plot.
        show (bool): Whether to display.
        save_path (str): Optional path to save image.

    Returns:
        None
    """
    plot_title = title or f"{value_col} by {group_col}"
    ylab = ylabel or (f"{value_col} (%)" if value_is_percentage else value_col)

    plt.figure(figsize=figsize)

    plot_df = df.copy()
    if value_is_percentage:
        plot_df[value_col] = plot_df[value_col] * 100

    if agg == "mean":
        grouped = plot_df.groupby(group_col)[value_col].mean()
        grouped.plot(kind="bar", color="skyblue")
        plt.ylabel(ylab)
        plt.grid(axis="y", linestyle="--", alpha=0.7)

    elif agg == "box":
        sns.boxplot(
            x=group_col,
            y=value_col,
            data=plot_df,
            palette=palette
        )
        plt.ylabel(ylab)
        plt.grid(axis="y", linestyle="--", alpha=0.6)

    else:
        raise ValueError("agg must be 'mean' or 'box'")

    plt.title(plot_title)
    plt.xlabel(group_col)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
    if show:
        plt.show()
    else:
        plt.close()


def plot_histogram(
    series: pd.Series,
    bins: int = 30,
    title: str = "Distribution of Rolling Outcomes",
    xlabel: str = "Value",
    ylabel: str = "Frequency",
    figsize: tuple = (10, 5),
    grid: bool = True,
    show: bool = True
):
    plt.figure(figsize=figsize)
    plt.hist(series.dropna(), bins=bins, edgecolor="black", alpha=0.7)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if grid:
        plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    if show:
        plt.show()
    else:
        plt.close()

# Bond plotting functions

def plot_cash_flows(cash_flows):
    """
    Plots future cash flows as a bar chart.
    Parameters:
        cash_flows (pd.Series): Series with cash flow amounts indexed by date.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.bar(cash_flows.index, cash_flows.values, width=20)
    
    # Format x-axis: show only year or year-month
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))

    # Optional: Rotate and align
    plt.xticks(rotation=45, ha='right')

    ax.set_title("Future Cash Flows")
    ax.set_ylabel("Amount")
    plt.tight_layout()
    plt.show()
