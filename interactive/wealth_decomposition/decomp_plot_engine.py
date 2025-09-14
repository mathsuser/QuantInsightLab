"""
Lightweight interactive adapter for wealth decomposition plotting.

This file provides a minimal, easy-to-understand interactive flow:
    widgets change -> run_decomposition(...) -> render plots via shared helpers

Keep this simple: no threading, no cache, just synchronous redraws so beginners
can trace the flow easily (matches the style of `wealth_plot_engine.py`).

Notes / Known limitation:
    - Plotly-based rendering (`use_plotly=True`) is currently more robust when
        decomposition components contain signed values (columns that cross zero).
        The Matplotlib stacked-area API will raise an error when any stacked column
        contains both positive and negative values — this can occur for the
        'Price' component (price-only wealth minus initial capital) on some
        date ranges/lump sums. For now the interactive engine prefers Plotly in
        the rendering calls so the UI remains stable.
    - TODO: add a Matplotlib fallback and/or an algebraic signed-stacking
        renderer that handles mixed-signed components (see `plot_percent_area_algebraic`
        in `src/shared/wealth_decomp_plots.py`). This will be implemented in a
        follow-up change so notebooks remain interactive today.
"""

from __future__ import annotations

import logging
import time
from typing import Dict, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
from IPython.display import display

logger = logging.getLogger(__name__)

# Try to import the shared plot helpers; if unavailable we fall back to placeholders
try:
    from src.shared.wealth_decomp_plots import (
        plot_components_area,
        plot_percent_area,
        plot_final_decomposition_bar,
    )
    _HAS_SHARED_PLOTTERS = True
except Exception:
    _HAS_SHARED_PLOTTERS = False


def canonicalize_payload(payload: Dict) -> Tuple[Optional[pd.DataFrame], Dict, Optional[str]]:
    """Validate minimal payload and coerce components into a DataFrame.

    Returns (df, params, error). On success error is None.
    """
    if not isinstance(payload, dict):
        return None, {}, "payload must be a dict"

    components = payload.get("components")
    if components is None:
        return None, {}, "missing required key: 'components'"

    if isinstance(components, pd.DataFrame):
        df = components.copy()
    elif isinstance(components, dict):
        try:
            df = pd.DataFrame(components)
        except Exception as e:
            return None, {}, f"cannot coerce 'components' to DataFrame: {e}"
    else:
        return None, {}, "'components' must be a DataFrame or dict-of-series"

    # ensure datetime index if possible
    if not isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index = pd.to_datetime(df.index)
        except Exception:
            return None, {}, "index of components is not datetime-like and cannot be coerced"

    if df.empty:
        return df, {}, "components DataFrame is empty"

    params = {"backend": payload.get("backend", "plotly"), "title": payload.get("title", None)}
    return df, params, None


def _render_placeholder_ax(message: str):
    """Return a lightweight Plotly placeholder figure with a centered message.

    We avoid Matplotlib entirely because signed stacked-area data breaks the
    Matplotlib stacked-area APIs. The placeholder uses Plotly so the notebook
    output stays on the same backend as the main renderers.
    """
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        showarrow=False,
        xref="paper",
        yref="paper",
        font=dict(size=14),
        align="center",
    )
    fig.update_layout(height=240, margin=dict(l=20, r=20, t=30, b=20))
    display(fig)
    return fig


def render_decomposition(payload: Dict, ax=None):
    """Synchronous, simple renderer that calls the shared plot helpers.

    Behavior:
      - canonicalize payload
      - detect percent vs absolute by row sums (mean near 100)
      - call `plot_percent_area` or `plot_components_area`
      - display the resulting figure (same pattern as `wealth_plot_engine.py`)
    """
    df, params, err = canonicalize_payload(payload)
    if err:
        logger.warning("render_decomposition: %s", err)
        return _render_placeholder_ax(f"Invalid payload: {err}")

    if not _HAS_SHARED_PLOTTERS:
        logger.warning("shared plot helpers not importable; showing placeholder")
        return _render_placeholder_ax("Plot helpers unavailable; check src/shared/wealth_decomp_plots.py")

    # simple heuristic to detect percent-like data
    try:
        s = df.sum(axis=1).dropna()
        mean_sum = float(s.mean()) if not s.empty else 0.0
    except Exception:
        mean_sum = 0.0

    # percent-ish
    if 90.0 <= mean_sum <= 110.0:
        plot_percent_area(df, title=params.get("title", "Percent Shares"), use_plotly=True)
        return None

    # absolute components
    plot_components_area(df, title=params.get("title", "Wealth Components"), use_plotly=True)
    return None


STRATEGIES = {"total_return": "total_return", "basic": "basic", "accumulated": "accumulated"}


def run_decomp_engine(
    asset_dict: dict,
    run_decomposition,
    asset_type_map: dict | None = None,
    return_column_map: dict | None = None,
    strategy_columns: dict | None = None,
    display_ui: bool = True,
):
    """Interactive engine: widgets -> run_decomposition -> render plots.

    `run_decomposition` must accept (rets, start_dt, end_dt, **opts) and return a
    dict containing at least 'decomposition' -> pd.DataFrame, or return a mapping of
    labels -> DataFrame/{'decomposition': DataFrame} to render multiple plots.
    """
    try:
        import ipywidgets as widgets
        from IPython.display import display
    except Exception:
        raise RuntimeError("ipywidgets and IPython.display are required for the interactive engine")

    asset_keys = list(asset_dict.keys())
    if not asset_keys:
        raise ValueError("asset_dict is empty; expected at least one asset.")
    asset_default = 'S&P 500' if 'S&P 500' in asset_dict else asset_keys[0]

    # single-asset selection only (decomposition works on one asset at a time)
    assets_widget = widgets.Dropdown(options=asset_keys, value=asset_default, description='Asset:')

    # build date options
    if 'returns' in asset_dict.get(asset_default, {}):
        date_index = asset_dict[asset_default]['returns'].index
    else:
        all_idx = pd.Index([])
        for a in asset_dict.values():
            if isinstance(a, dict) and 'returns' in a and hasattr(a['returns'], 'index'):
                all_idx = all_idx.union(a['returns'].index)
        date_index = all_idx
    date_options = pd.to_datetime(date_index).sort_values().strftime('%Y-%m').tolist()

    date_slider = widgets.SelectionRangeSlider(
        options=date_options,
        index=(0, len(date_options)-1 if date_options else 0),
        description='Date Range:',
        continuous_update=False
    )

    view_widget = widgets.Dropdown(options=['percent', 'absolute'], value='absolute', description='View:')
    show_final_widget = widgets.Checkbox(value=False, description='Show final bar')

    lump_sum_widget = widgets.BoundedFloatText(
        value=1000.0, min=0.01, max=1e12, step=1.0,
        description='Lump Sum ($):', layout={'width': '260px'}
    )

    def _on_change(asset, date_range, view, show_final, lump_sum):
        # debounce/dedupe signature (fast duplicates only)
        try:
            sig = (asset, tuple(date_range), view, bool(show_final), float(lump_sum))
        except Exception:
            sig = (asset, str(date_range), view, bool(show_final), float(lump_sum))
        last_sig = getattr(_on_change, "_last_sig", None)
        last_time = getattr(_on_change, "_last_time", 0.0)
        now = time.time()
        if last_sig is not None and sig == last_sig and (now - last_time) < 0.6:
            # near-duplicate invocation, ignore
            return
        _on_change._last_sig = sig
        _on_change._last_time = now

        start, end = date_range
        try:
            start_dt = pd.to_datetime(start)
            end_dt = pd.to_datetime(end)
        except Exception:
            print("Invalid date selection")
            return

        # build returns for the single selected asset
        info = asset_dict.get(asset, {})
        df = info.get('returns')
        if df is None or not hasattr(df, 'index'):
            print("No returns available for selected asset/date range")
            return

        # prefer ordered column selection from provided maps (preserve order)
        asset_type = asset_type_map.get(asset) if asset_type_map else None
        available_cols = []
        seen = set()

        # First: compute required columns from return_column_map for this asset_type
        required_cols = []
        if return_column_map and asset_type:
            for strat in STRATEGIES.values():
                entry = return_column_map.get((asset_type, strat))
                if entry and entry[0]:
                    required_cols.append(entry[0])

        # dedupe while preserving order
        _unique_required = []
        for c in required_cols:
            if c not in _unique_required:
                _unique_required.append(c)
        required_cols = _unique_required

        # Validate required cols exist in the returns DataFrame
        if required_cols:
            missing = [c for c in required_cols if c not in df.columns]
            if missing:
                print(
                    f"Missing required return column(s) for asset type '{asset_type}': {missing}\\n"
                    "Please ensure your returns DataFrame includes these columns (see RETURN_COLUMN_MAP)."
                )
                return

        # Start available_cols with required cols (preserve order)
        for c in required_cols:
            available_cols.append(c)
            seen.add(c)

        # If strategy_columns provided, append required+optional ordering per strategy (skip duplicates)
        if strategy_columns and asset_type:
            for strat in STRATEGIES.values():
                info_cols = strategy_columns.get(asset_type, {}).get(strat, {})
                combined = info_cols.get('required', []) + info_cols.get('optional', [])
                for c in combined:
                    if c in df.columns and c not in seen:
                        available_cols.append(c)
                        seen.add(c)

        # fallback: if available_cols still empty, include mapped return cols in STRATEGIES order
        if (not available_cols) and return_column_map and asset_type:
            for strat in STRATEGIES.values():
                entry = return_column_map.get((asset_type, strat))
                if entry:
                    col = entry[0]
                    if col in df.columns and col not in seen:
                        available_cols.append(col)
                        seen.add(col)

        # always include useful extras if present
        for extra in ("Dividend", "CPI"):
            if extra in df.columns and extra not in seen:
                available_cols.append(extra)
                seen.add(extra)

        # slice to chosen columns or use full slice if none matched
        if available_cols:
            rets = df.loc[(df.index >= start_dt) & (df.index <= end_dt), available_cols].copy()
        else:
            rets = df[(df.index >= start_dt) & (df.index <= end_dt)].copy()
        rets = rets.sort_index()

        # CPI series and optional rf_series (from cash asset) forwarded to runner
        cpi_series = rets['CPI'] if 'CPI' in rets.columns else None
        rf_series = None
        if 'cash' in asset_dict and 'returns' in asset_dict['cash']:
            rf_raw = asset_dict['cash']['returns'].get('Monthly Rate (decimal)', None)
            if rf_raw is not None:
                rf_series = rf_raw.reindex(rets.index).dropna()

        try:
            # forward required options explicitly
            out = run_decomposition(
                rets,
                start_dt=start_dt,
                end_dt=end_dt,
                strategies=STRATEGIES,
                initial_wealth=float(lump_sum),
                cpi_series=cpi_series,
                rf_series=rf_series,
                asset_type=asset_type,
            )
            print(f"Decomposition completed for {asset} from {start_dt.date()} to {end_dt.date()}.")
        except Exception as e:
            logger.exception("run_decomposition raised: %s", e)
            print(f"Decomposition failed: {e}")
            return

        # Expect the runner to return a dict with a 'decomposition' dict containing
        # 'components_df' and 'percent_df' (this is the shape produced by
        # run_decomposition_from_backtests / decompose_wealth_components).
        decomposition = out.get('decomposition') if isinstance(out, dict) else None
        if not isinstance(decomposition, dict):
            print("run_decomposition returned unexpected 'decomposition' type; expected dict with keys 'components_df' and 'percent_df'")
            return

        components = decomposition.get('components_df')
        percent = decomposition.get('percent_df')
        if components is None or percent is None:
            print("decomposition dict missing required keys 'components_df' and/or 'percent_df'")
            return

        # Choose what to render based on the requested view
        if view == 'percent':
            render_map = {'Percent': percent}
        elif view == 'absolute':
            render_map = {'Components': components}
        else:
            render_map = {'Components': components, 'Percent': percent}

        # render each components DataFrame
        for label, comps in render_map.items():
            payload = {'components': comps, 'title': label}
            render_decomposition(payload)
            # optionally show final stacked bar
            if show_final:
                try:
                    plot_final_decomposition_bar(comps, title=f"{label} - Final", use_plotly=True)
                except Exception:
                    logger.exception("plot_final_decomposition_bar failed")

    # --- Manual wiring with Output() to avoid duplicate renders ---
    import ipywidgets as widgets  # safe: already within try/except above

    out = widgets.Output()
    ui = widgets.VBox([assets_widget, date_slider, view_widget, show_final_widget, lump_sum_widget])

    # simple re-entrancy guard
    _busy = {"flag": False}

    def _on_any_change(change=None):
        if _busy["flag"]:
            return
        _busy["flag"] = True
        try:
            with out:
                out.clear_output(wait=True)
                _on_change(
                    asset=assets_widget.value,
                    date_range=date_slider.value,
                    view=view_widget.value,
                    show_final=show_final_widget.value,
                    lump_sum=lump_sum_widget.value,
                )
        finally:
            _busy["flag"] = False

    # observe only the 'value' trait for each widget
    assets_widget.observe(_on_any_change, names="value")
    date_slider.observe(_on_any_change, names="value")
    view_widget.observe(_on_any_change, names="value")
    show_final_widget.observe(_on_any_change, names="value")
    lump_sum_widget.observe(_on_any_change, names="value")

    # Initial draw (avoid interactive_output to prevent double-render)
    _on_any_change()

    if display_ui:
        display(ui, out)

    return assets_widget, date_slider, view_widget, show_final_widget, out
