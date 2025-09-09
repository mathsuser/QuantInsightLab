"""
Module: visualize.py
Purpose: Core visualization toolkit for Quant Insight Lab MVP.

This module provides only the essential plotting functions for the MVP:
    - plot_wealth_path: Publication-quality wealth path visualization for nominal/real returns and strategy comparisons.
    - plot_cash_flows: Bar chart visualization for future bond/cash flows.

All other draft/experimental plotting functions have been moved to drafts.py for future extensibility.

Dependencies:
    - matplotlib
    - pandas
    - numpy

Author: Fatima Ezzahra Jabiri
Created: 2025-06-05
Last Updated: 2025-09-08 
"""



import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import pandas as pd
import numpy as np

# --- Scalable Wealth Path Plotting Function ---

def plot_wealth_path(
    data,
    columns=None,
    labels=None,
    title="Wealth Path Over Time",
    ylabel="Wealth ($)",
    xlabel="Date",
    colors=None,
    grid=True,
    figsize=(12, 6),
    linewidth=2.0,
    legend_loc="best",
    show=True,
    save_path=None,
    normalize=False,
    start_date=None,
    end_date=None,
    logy=False
):
    import matplotlib.pyplot as plt
    import pandas as pd

    # Convert Series to DataFrame for unified handling
    if isinstance(data, pd.Series):
        df = data.to_frame()
        if columns is None:
            columns = [df.columns[0]]
    else:
        df = data.copy()
        if columns is None:
            columns = df.columns.tolist()

    # Date filtering
    if start_date:
        df = df[df.index >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df.index <= pd.to_datetime(end_date)]

    if labels is None:
        labels = columns
    if colors is None:
        colors = [None] * len(columns)

    fig, ax = plt.subplots(figsize=figsize)
    for i, col in enumerate(columns):
        series = df[col]
        if normalize:
            series = series / series.iloc[0]
        ax.plot(df.index, series, label=labels[i], color=colors[i], linewidth=linewidth)

    if logy:
        ax.set_yscale('log')
        ylabel = "Wealth (Log Scale)"
    
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if grid:
        ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc=legend_loc)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
    if show:
        plt.show()
    plt.close(fig)
    return None  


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
