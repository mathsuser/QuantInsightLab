"""
wealth_decomp_plots.py

Domain plotting helpers for wealth decomposition visualizations. This module contains
convenient, reusable plotting helpers intended for notebooks, scripts and the
interactive UI:
    - plot_components_area: stacked absolute area of decomposition components (dollars)
    - plot_percent_area: conventional percent-shares stacked area (rows ~ 100%)
    - plot_percent_area_algebraic: algebraic/signed stacking for percent shares
    - plot_final_decomposition_bar: final-date stacked bar (log-friendly option)

Usage (examples):
        from src.shared.wealth_decomp_plots import (
                plot_components_area, plot_percent_area,
                plot_percent_area_algebraic, plot_final_decomposition_bar
        )
        res = decompose_wealth_components(wealth_df, wealth_df_price_only, wealth_df_accum, column='Nominal Wealth ($)')
        plot_components_area(res['components_df'], total_series=res['components_df'].sum(axis=1), title="Components")
        plot_percent_area(res['percent_df'], title="Percent Shares")
        plot_final_decomposition_bar(res['components_df'], logy=True)

Pending tasks / known issues:
    - Add pytest coverage for core plotting helpers (smoke tests that exercise
        rendering paths for matplotlib and Plotly where available). Target file:
        tests/test_wealth_decomp_plots.py (happy-path + signed-percent edge case).
    - Pending visual issue: `plot_percent_area` currently assumes non-negative
        percent shares and can hide negative contributions when large positive values
        expand the y-axis. See the open pending issue attached to symbol
        `#sym:plot_percent_area` for diagnostics and proposed fixes (axis range,
        split pos/neg stacking, or algebraic stacking).
    - Planned merge: `plot_percent_area` and `plot_percent_area_algebraic` will
        be unified into a single, well-documented renderer that:
            * reuses a shared color palette so component identity is preserved across
                absolute and percent views,
            * computes canonical percents from `components_df` + `total` when
                requested to avoid upstream clipping/transform surprises,
            * auto-detects signed data and switches to algebraic signed stacking or
                a split long/short view, and
            * computes cumulative extremes and forces sensible y-axis ranges so
                components are never visually capped.

Author: Fatima Ezzahra Jabiri
Date: 2025-09-11
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

try:
    import plotly.graph_objects as go
    _HAS_PLOTLY = True
except Exception:
    _HAS_PLOTLY = False


import plotly.express as px
import ipywidgets as widgets

# Plotly-based visualizations for multi-asset case:

def plot_weights_topk(weights_df, k=10):
    """Plot top-k asset weights over time as a stacked area chart.

    Parameters
    ----------
    weights_df : pd.DataFrame
        Time-indexed DataFrame of portfolio weights (columns = tickers).
    k : int, optional
        Number of top tickers to display (others aggregated into 'Other'), by default 10.

    Returns
    -------
    plotly.graph_objs._figure.Figure
        The Plotly figure object (if Plotly is available). Otherwise the function
        will call Plotly Express which displays inline and returns None.
    """
    # align index, fill zeros, rank by average weight
    w = weights_df.fillna(0)
    avg = w.mean().sort_values(ascending=False)
    top = avg.index[:k].tolist()
    other = [c for c in w.columns if c not in top]
    df_plot = w[top].copy()
    if other:
        df_plot['Other'] = w[other].sum(axis=1)
    df_plot = df_plot.reset_index().melt(id_vars='index', var_name='Ticker', value_name='Weight')
    fig = px.area(df_plot, x='index', y='Weight', color='Ticker',
                  title=f'Weights over time (top {k} + Other)')
    fig.update_xaxes(title='Date'); fig.update_yaxes(title='Weight')
    fig.show()


def plot_cumulative_contrib(contrib_df, k=10):
    """Plot cumulative contributions over time for the top-k contributors.

    Parameters
    ----------
    contrib_df : pd.DataFrame
        Per-period contribution series (index=dates, columns=tickers). Values are
        arithmetic contributions (decimal), e.g. w_t * r_t per period.
    k : int, optional
        Number of top contributors to show (others aggregated into 'Other'), by default 10.

    Returns
    -------
    plotly.graph_objs._figure.Figure
        The Plotly figure object when displayed (via Plotly Express); otherwise
        the inline display is shown.
    """
    avg = contrib_df.mean().abs().sort_values(ascending=False)
    top = avg.index[:k].tolist()
    other = [c for c in contrib_df.columns if c not in top]
    cum = (1 + contrib_df).cumprod() - 1  # cumulative return contribution
    plot_df = cum[top].copy()
    if other:
        plot_df['Other'] = cum[other].sum(axis=1)
    plot_df = plot_df.reset_index().melt(id_vars='index', var_name='Ticker', value_name='Cumulative Contribution')
    fig = px.area(plot_df, x='index', y='Cumulative Contribution', color='Ticker',
                  title=f'Cumulative return contribution (top {k} + Other)')
    fig.update_xaxes(title='Date'); fig.update_yaxes(title='Cumulative contribution')
    fig.show()



import plotly.graph_objects as go

def total_contribution_bar(contrib_df, top_n=15):
    """Show a horizontal bar of total (summed) contributions over the full period.

    Parameters
    ----------
    contrib_df : pd.DataFrame
        Per-period contributions (index=dates, columns=tickers). Values are
        arithmetic contributions (decimal) to be summed over the period.
    top_n : int, optional
        How many top contributors to show individually (remaining aggregated as
        'Other'), by default 15.

    Returns
    -------
    plotly.graph_objs._figure.Figure or matplotlib.axes.Axes
        The created figure/axes object for further programmatic inspection.
    """
    if contrib_df is None or contrib_df.empty:
        print("No contribution data available to plot.")
        return None

    tot = contrib_df.sum().sort_values(ascending=False)
    if tot.sum() == 0:
        print("No non-zero contributions to display (all sums are zero).")
        return None

    top = tot.head(top_n)
    others = pd.Series([tot.iloc[top_n:].sum()]) if len(tot) > top_n else None
    labels = top.index.tolist()
    values = top.values.tolist()
    if others is not None:
        labels.append('Other')
        values.append(others.values[0])

    # Prefer Plotly when available, otherwise use Matplotlib horizontal bar
    if _HAS_PLOTLY:
        fig = go.Figure(go.Bar(x=values, y=labels, orientation='h'))
        fig.update_layout(title=f'Total contribution over period (top {top_n})', xaxis_title='Sum of period contributions', template='plotly_white')
        fig.show()
        return fig
    else:
        fig, ax = plt.subplots(figsize=(8, max(3, 0.25 * len(labels))))
        y_pos = range(len(labels))
        ax.barh(y_pos, values, color='tab:blue')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel('Sum of period contributions')
        ax.set_title(f'Total contribution over period (top {top_n})')
        plt.tight_layout()
        plt.show()
        return ax


# Single asset case: 

def plot_components_area(components_df, total_series=None, title="Wealth Components (absolute)", figsize=(10, 5),
                         colors=None, use_plotly=False):
    """Stacked area plot of absolute components (excludes the constant Initial in stacked area).
    - components_df must have columns: 'Initial','Price','Dividends (Cash)','Interest-on-Interest'
    - total_series optional: overlay total TR series (same index)
    """
    if use_plotly and _HAS_PLOTLY:
        # Plotly stacked area (exclude Initial from area so baseline is investment = W0)
        x = components_df.index
        fig = go.Figure()
        for col in ['Price', 'Dividends (Cash)', 'Interest-on-Interest']:
            fig.add_trace(go.Scatter(x=x, y=components_df[col], stackgroup='one', name=col))
        if total_series is not None:
            fig.add_trace(go.Scatter(x=x, y=total_series, mode='lines', name='Total', line=dict(color='black', width=2)))
        fig.update_layout(title=title, xaxis_title='Date', yaxis_title='Dollars', template='plotly_white')
        fig.show()
        return fig

    # Matplotlib area
    plot_df = components_df[['Price', 'Dividends (Cash)', 'Interest-on-Interest']].copy()
    _, ax = plt.subplots(figsize=figsize)
    ax.stackplot(plot_df.index, *plot_df.to_numpy().T, labels=plot_df.columns, alpha=0.85)
    if total_series is not None:
        ax.plot(total_series.index, total_series.values, color='black', linewidth=1.6, label='Total', zorder=5)
    ax.set_title(title)
    ax.set_xlabel('Date')
    ax.set_ylabel('Dollars')
    ax.legend(loc='upper left')
    plt.tight_layout()
    plt.show()
    try:
        fig = ax.get_figure()
        plt.close(fig)
    except Exception:
        pass
    return ax


def plot_percent_area(percent_df, title="Percent Shares of Total TR", figsize=(10, 5), use_plotly=False):
    """Stacked area plot of percent_df (columns sum to ~100)."""
    if use_plotly and _HAS_PLOTLY:
        x = percent_df.index
        fig = go.Figure()
        for col in percent_df.columns:
            fig.add_trace(go.Scatter(x=x, y=percent_df[col], stackgroup='one', name=col))
        fig.update_layout(title=title, xaxis_title='Date', yaxis_title='Percent (%)', template='plotly_white')
        fig.show()
        return fig

    _, ax = plt.subplots(figsize=figsize)
    ax.stackplot(percent_df.index, *percent_df.to_numpy().T, labels=percent_df.columns, alpha=0.9)
    ax.set_title(title)
    ax.set_xlabel('Date')
    ax.set_ylabel('Percent (%)')
    ax.legend(loc='upper left')
    plt.tight_layout()
    plt.show()
    try:
        fig = ax.get_figure()
        plt.close(fig)
    except Exception:
        pass

    return ax


def plot_percent_area_algebraic(percent_df, 
                                title="Percent Shares of Total TR (signed)",
                                order=None,  # drawing order, last is on top
                                opacity=0.85,
                                check_rows=True):
    """
    Algebraic stacked area (positives up, negatives down) for percent shares.
    `order` controls z-order (last drawn is on top). 
    """
    if order is None:
        # put Dividends last so it's visible on top (typical for your use case)
        default = ["Initial", "Price", "Interest-on-Interest", "Dividends (Cash)"]
        order = [c for c in default if c in percent_df.columns] + \
                [c for c in percent_df.columns if c not in default]

    df = percent_df[order].astype(float)
    x = df.index

    if check_rows:
        row_sum = df.sum(axis=1).to_numpy()
        max_err = float(np.max(np.abs(row_sum - 100)))
        if max_err > 1e-6:
            print(f"[warn] row sums deviate from 100 by up to {max_err:.4f} points.")

    fig = go.Figure()
    baseline = np.zeros(len(df), dtype=float)

    for col in order:
        top = baseline + df[col].to_numpy()

        # invisible baseline
        fig.add_trace(go.Scatter(
            x=x, y=baseline, mode="lines",
            line=dict(width=0), hoverinfo="skip",
            showlegend=False, name=f"_{col}_base"
        ))
        # filled band to previous line
        fig.add_trace(go.Scatter(
            x=x, y=top, mode="lines", fill="tonexty",
            name=col, opacity=opacity
        ))

        baseline = top  # move the cumulative baseline

    # helpful reference lines
    fig.add_hline(y=0, line_dash="dot", opacity=0.4)
    fig.add_hline(y=100, line_dash="dot", opacity=0.3)

    fig.update_layout(
        title=title, template="plotly_white",
        xaxis_title="Date", yaxis_title="Percent (%)",
        hovermode="x unified"
    )
    fig.show()
    return fig


def plot_final_decomposition_bar(components_df, title="Final Wealth Decomposition", logy=False, use_plotly=False, figsize=(7, 4), *, percent=False):
    """Plot signed terminal components, permitting log scale only for positive amounts."""
    final = components_df.iloc[-1]
    labels = final.index.tolist()
    values = final.values
    if not np.isfinite(values).all():
        raise ValueError("Final attribution is undefined")
    logy = bool(logy and (values > 0).all() and not percent)
    unit = "Percent (%)" if percent else "Dollars"

    if use_plotly and _HAS_PLOTLY:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=labels, y=values, marker_color=['#8c8c8c', '#1f77b4', '#ff7f0e', '#2ca02c']))
        fig.update_layout(title=title, yaxis_title=unit, yaxis_type='log' if logy else 'linear', template='plotly_white')
        fig.show()
        return fig

    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(labels, values, color=['#8c8c8c', '#1f77b4', '#ff7f0e', '#2ca02c'])
    if logy:
        ax.set_yscale('log')
    ax.set_title(title)
    ax.set_ylabel(unit + (' (log)' if logy else ''))
    plt.tight_layout()
    plt.show()
    plt.close(fig)   # <- prevents a second display in notebooks
    return None  

