"""
wealth_plot_engine.py
Wealth Tracker plotting engine.

Provides a thin interactive engine for comparing wealth paths across assets and strategies
inside notebooks. The module exposes `run_comparison_engine` which builds ipywidgets to
drive backtests (via a supplied `run_static_backtest` callable), plots wealth paths (plotly)
and shows a KPI table.

Contract (asset_dict):
  asset_dict = {
      "Asset Label": {
          "returns": pd.DataFrame(...),   # expected monthly-indexed returns/prices
          ...
      },
      "cash": { "returns": pd.DataFrame(...) }  # optional, used to build rf_series
  }

Expectations for collaborators:
  - `run_static_backtest(rets, initial_wealth, real_returns, return_summary, strategy, cpi_series, asset_type, rf_series)`
    must return a dict containing at least:
      - 'Wealth Path' (pd.Series) and/or 'Real Wealth Path' (pd.Series)
      - 'Summary' (dict-like with KPI values, e.g., 'CAGR (%)', 'Final Nominal Wealth', ...)
  - Mappings: ASSET_TYPE_MAP, RETURN_COLUMN_MAP, STRATEGY_COLUMNS are used to select columns/strategies.

This module intentionally keeps display behavior configurable via `display_ui` so the
engine can be used programmatically (display suppressed) or interactively (display enabled).
"""
import pandas as pd
import ipywidgets as widgets
from IPython.display import display
import plotly.graph_objects as go


def safe_float(val):
    try:
        if hasattr(val, 'iloc'):
            val = val.iloc[0]
        return float(val)
    except (ValueError, TypeError):
        return 'n/a'
    
def _percent(value):
    value = safe_float(value)
    return 100 * value if isinstance(value, float) else value


def run_comparison_engine(
    asset_dict, ASSET_TYPE_MAP, RETURN_COLUMN_MAP, STRATEGY_COLUMNS, run_static_backtest,
    display_ui: bool = True
):
    """Build and (optionally) display an interactive comparison engine.

    The function constructs ipywidgets (assets, strategies, date range, wealth type,
    CPI toggle, lump-sum) and wires an interactive callback that:
      - selects the appropriate return columns for each asset/strategy,
      - calls `run_static_backtest` to compute wealth paths and summary KPIs,
      - plots overlayed wealth paths (plotly) and displays a KPI DataFrame.

    Parameters
    ----------
    asset_dict : dict
        Mapping asset_label -> dict containing at least a 'returns' pandas DataFrame.
    ASSET_TYPE_MAP : dict
        Mapping asset_label -> asset_type key used to look up STRATEGY_COLUMNS.
    RETURN_COLUMN_MAP : dict
        Mapping (asset_type, strategy) -> (returns_column_name, label_prefix)
    STRATEGY_COLUMNS : dict
        Mapping asset_type -> { strategy_name: {'required': [...], 'optional': [...]} }
    run_static_backtest : callable
        Backtest function with signature compatible with the expectations described in the
        module docstring. It should return a dict containing wealth series and a 'Summary'.
    display_ui : bool, optional
        If True (default) the function will display the ipywidgets UI and render figures / KPI table.
        If False, no UI/figure/KPI is displayed; widgets are still returned so callers can drive them
        programmatically.

    Returns
    -------
    tuple
        (assets_widget, strategies_widget, date_slider, wealth_type_widget, cpi_widget,
         lump_sum_widget, out)
        The interactive widgets and the interactive_output handle are returned so external code
        can set presets, observe changes, or trigger the callback programmatically.

    Side effects
    ------------
    - If display_ui is True, this function will call IPython.display.display(...) to show the UI,
      plotly figures and KPI DataFrames inside the executing notebook.
    - The function relies on `run_static_backtest` for heavy lifting and will print a message
      when there is no data to plot or no KPIs to display.

    Notes
    -----
    - `safe_float` intentionally returns the string 'n/a' for non-numeric KPI values (preserves
      the user's chosen display). Formatting and numeric conversions should be handled by the
      caller if programmatic numeric values are required.
    - The widget `date_slider` options are built from the default asset's returns index, falling
      back to the union of available returns indexes when needed.
    """
    # Widgets for user interaction

    asset_keys = list(asset_dict.keys())
    if not asset_keys:
        raise ValueError("asset_dict is empty; expected at least one asset.")
    asset_default = 'S&P 500' if 'S&P 500' in asset_dict else asset_keys[0]

    assets_widget = widgets.SelectMultiple(
        options=asset_keys, value=[asset_default], description='Assets:', layout={'width': '300px'}
    )

    # Build date options from the default asset's returns (fallback) — keeps slider lightweight.
    if 'returns' in asset_dict.get(asset_default, {}):
        date_index = asset_dict[asset_default]['returns'].index
    else:
        # fallback: union indexes across assets that have returns
        all_idx = pd.Index([])
        for a in asset_dict.values():
            if isinstance(a, dict) and 'returns' in a and hasattr(a['returns'], 'index'):
                all_idx = all_idx.union(a['returns'].index)
        date_index = all_idx
    date_options = pd.to_datetime(date_index).sort_values().strftime('%Y-%m').tolist()


    strategies_widget = widgets.SelectMultiple(
        options=list(STRATEGY_COLUMNS[ASSET_TYPE_MAP[assets_widget.value[0]]].keys()),
        value=[list(STRATEGY_COLUMNS[ASSET_TYPE_MAP[assets_widget.value[0]]].keys())[0]],
        description='Strategies:', layout={'width': '300px'}
    )
    
    def update_strategy_options(*args):
        if assets_widget.value:
            asset_type = ASSET_TYPE_MAP[assets_widget.value[0]]
            with strategies_widget.hold_trait_notifications():   
                strategies_widget.options = list(STRATEGY_COLUMNS[asset_type].keys())
                strategies_widget.value = [list(STRATEGY_COLUMNS[asset_type].keys())[0]]


    assets_widget.observe(update_strategy_options, names='value')


    # Other widgets
    #date_options = pd.to_datetime(asset_dict['S&P 500']['returns'].index).strftime('%Y-%m').tolist()
    date_slider = widgets.SelectionRangeSlider(
        options=date_options, index=(0, len(date_options)-1),
        description='Date Range:', orientation='horizontal', layout={'width': '600px'}, continuous_update=False
    )
    wealth_type_widget = widgets.SelectMultiple(
        options=['Nominal', 'Real'], value=('Nominal', 'Real'), description='Wealth:'
    )
    cpi_widget = widgets.Checkbox(value=True, description='Use CPI (if available)')
    lump_sum_widget = widgets.BoundedFloatText(
        value=1000.0, min=0.01, max=1e9, step=1.0, description='Lump Sum ($):',
        style={'description_width': '120px'}, layout={'width': '250px'}
    )

    def plot_comparison(asset_list, strategy_list, date_range, wealth_types, use_cpi, lump_sum):

        start, end = date_range
        start_dt = pd.to_datetime(start)
        end_dt = pd.to_datetime(end) + pd.offsets.MonthEnd(0)
        series_list, labels = [], []
        kpi_rows = []

        for asset in asset_list:
            asset_type = ASSET_TYPE_MAP[asset]
            df = asset_dict[asset]['returns'].copy()
            if df.loc[start_dt:end_dt].empty:
                continue

            for strategy in strategy_list:
                # --- (1) Build unique list of columns (preserve order) ---
                strategy_info = STRATEGY_COLUMNS.get(asset_type, {}).get(strategy, {})
                required_cols = strategy_info.get('required', [])
                optional_cols = strategy_info.get('optional', [])
                combined = required_cols + optional_cols + ["Price", "Coupon", "Rate"]
                # remove duplicates while preserving order
                seen = set()
                available_cols = [c for c in combined if (c in df.columns and (c not in seen and not seen.add(c)))]

                returns_col, label_prefix = RETURN_COLUMN_MAP.get((asset_type, strategy), (None, ''))
                if returns_col is None or returns_col not in df.columns:
                    continue

                rets = df[available_cols].copy()

                # CPI series if requested
                cpi_series = rets['CPI'] if (use_cpi and 'CPI' in rets.columns) else None

                # Optional: provide rf series if present and align it to rets index
                rf_series = None
                cash = asset_dict.get("Cash", asset_dict.get("cash", {})).get("returns")
                if cash is not None:
                    rf_raw = cash.get("Monthly Rate (decimal)", cash.get("Rate"))
                    if rf_raw is not None:
                        rf_series = rf_raw.reindex(rets.index).dropna()

                result = run_static_backtest(
                    rets,
                    start_date=start_dt, end_date=end_dt,
                    initial_wealth=lump_sum,
                    real_returns=(use_cpi and 'Real' in wealth_types and cpi_series is not None),
                    return_summary=True,
                    strategy=strategy,
                    cpi_series=cpi_series,
                    asset_type=asset_type,
                    rf_series=rf_series
                )

                # --- (2) Append wealth paths with unique names & unique indices ---
                def _append_series(key, pretty_suffix):
                    if key in result and isinstance(result[key], pd.Series):
                        s = result[key].copy()
                        # ensure strictly increasing, unique index
                        s = s[~s.index.duplicated(keep='first')].sort_index()
                        lbl = f"{asset} - {strategy} {pretty_suffix}"
                        s.name = lbl  # name the series so concat can carry it
                        series_list.append(s)
                        labels.append(lbl)

                if 'Nominal' in wealth_types:
                    _append_series('Wealth Path', 'Nominal')
                if 'Real' in wealth_types:
                    _append_series('Real Wealth Path', 'Real')

                # KPIs
                summary_stats = result.get("Summary", {})
                kpi_row = {
                    "Asset": asset,
                    "Strategy": strategy,
                    "CAGR (%)": _percent(summary_stats.get("Annualized Return", 'n/a')),
                    "Max Drawdown (%)": _percent(summary_stats.get("Max Drawdown", 'n/a')),
                    "Volatility (%)": _percent(summary_stats.get("Annualized Vol", 'n/a')),
                    "Sharpe Ratio": safe_float(summary_stats.get("Annualised Sharpe Ratio", 'n/a')),
                    "Wealth End ($)": safe_float(summary_stats.get("Final Nominal Wealth", 'n/a')),
                }
                kpi_rows.append(kpi_row)

        # --- (3) Ensure labels are unique BEFORE concat ---
        from collections import Counter
        counts = Counter(labels)
        if any(c > 1 for c in counts.values()):
            seen = {}
            new_labels = []
            for lbl in labels:
                seen[lbl] = seen.get(lbl, 0) + 1
                new_labels.append(lbl if seen[lbl] == 1 else f"{lbl} ({seen[lbl]})")
            labels = new_labels
            # also rename the Series names to match the new unique labels
            for i, s in enumerate(series_list):
                s.rename(labels[i], inplace=True)

        # --- (4) Plot overlay chart with unique columns via keys=labels ---
        if series_list:
            # align to common index safely
            data = pd.concat(series_list, axis=1, keys=labels)  # columns are guaranteed unique
            fig = go.Figure()
            for col in data.columns:
                fig.add_trace(go.Scatter(x=data.index, y=data[col], mode='lines', name=col))
            fig.update_layout(
                title="Wealth Path Comparison",
                xaxis_title="Date",
                yaxis_title="Wealth ($)",
                legend_title="Asset-Strategy"
            )
            if display_ui:
                display(fig)
        else:
            print("No data to plot for selected options.")

        # KPI Table
        if kpi_rows:
            kpi_df = pd.DataFrame(kpi_rows)
            if display_ui:
                display(kpi_df)
        else:
            print("No KPIs to display.")



    ui = widgets.VBox([
        assets_widget, strategies_widget, date_slider, wealth_type_widget, cpi_widget, lump_sum_widget
    ])
    out = widgets.interactive_output(
        plot_comparison,
        {
            'asset_list': assets_widget,
            'strategy_list': strategies_widget,
            'date_range': date_slider,
            'wealth_types': wealth_type_widget,
            'use_cpi': cpi_widget,
            'lump_sum': lump_sum_widget
        }
    )
    if display_ui:
        display(ui, out)
    # return widgets so external preset UI can programmatically change them
    return assets_widget, strategies_widget, date_slider, wealth_type_widget, cpi_widget, lump_sum_widget, out