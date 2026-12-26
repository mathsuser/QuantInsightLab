
# Questions to consider:
# 1. What are the dependencies and imports needed for this code to run?
# 2. How to refactor the code to not relying on existence backtest reults for the benchmark and instead run a fresh backtest when the user requests it?
# 3. What should be the data input standard for the function (e.g., DataFrame format, index type)?
"""Interactive backtester UI (single-file, modular skeleton).

This file is a compact, modular replacement for the original notebook cell.
Use `run_backtester_engine(df, initial_wealth, rf_series, cpi_series, sp500_df)`
to render the UI inside a notebook. The file provides clear helper functions
where you can paste the original cell logic if desired.

Future enhancements: 
- Allow user to specify benchmark weights (e.g., equal-weighted basket of S&P500 stocks).
- Allow user to specify custom benchmark (e.g., other ETFs or indices).
- Add the accumulated strategy, basic strategy. 
"""

from __future__ import annotations

import functools
import typing as t
import numpy as np
import pandas as pd
import ipywidgets as widgets
from IPython.display import display, clear_output

# ---------------------------------------------------------------------------
# Data contract / expectations
# ---------------------------------------------------------------------------
# - `df` is a pandas DataFrame of periodic total returns (index: DatetimeIndex,
#   columns: tickers). It may also be a preprocessed returns matrix used by
#   the existing `run_static_backtest` function.
# - `sp500_df` when provided should be a DataFrame with columns like
#   ['CPI', 'Total Monthly Return', 'Total Return Index'] used by the
#   S&P backtest adapter. If not provided, the benchmark adapter may build
#   or fetch it.

# ---------------------------------------------------------------------------
# Adapters (thin wrappers) - replace or import your real helpers here
# ---------------------------------------------------------------------------
def run_portfolio_backtest(df: pd.DataFrame, weights: pd.Series, start_date, end_date,
                           initial_wealth: float = 1.0, rf_series=None, cpi_series=None, cpi_resample_method='native', **engine_kwargs) -> dict:
    """Run the existing static backtest with the provided inputs.

    This is a thin adapter around your `run_static_backtest` function.
    """
    try:
        from src.strategy.buy_and_hold.static_buy_and_hold import run_static_backtest_v1
    except Exception:
        raise RuntimeError("run_static_backtest not available; import error")

    return run_static_backtest_v1(
        df=df,
        weights=weights,
        start_date=start_date,
        end_date=end_date,
        initial_wealth=initial_wealth,
        real_returns=True,
        return_summary=True,
        track_weights=True,
        rf_series=rf_series,
        cpi_series=cpi_series,
        allow_cpi_impute=True,
        cpi_resample_method=cpi_resample_method,
        **engine_kwargs
    )

# ---------------------------------------------------------------------------
# Some helpers


def _detect_tr_col(df: pd.DataFrame):
    for c in df.columns:
        cl = c.lower()
        if 'total return index' in cl or 'total_return_index' in cl or cl.startswith('tr'):
            return c
    return None
def align_sp500_to_target_index(sp_df: pd.DataFrame, target_index: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Return a DataFrame of S&P period returns aligned to target_index.

    Accepts sp_df which may contain either:
      - 'Total Return Index' (cumulative index), or
      - returns series (per-period returns).

    Strategy:
      - If TR index present: reindex it to target_index with forward-fill, then compute pct_change() to get returns.
      - If returns present at coarser freq: compound to target periods when downsampling.
      - If returns present at finer freq: resample via compound to target freq (aggregate).
      - If frequencies are equal/unknown: carry forward levels before differencing.

    Notes:
      - If source index already equals target_index, return the series unchanged.
      - First target period handled against the last available TR strictly prior to the first target stamp
        (falls back to baseline 1.0 when none exists).
    """
    if isinstance(sp_df, pd.Series):
        sp_df = sp_df.to_frame(name=sp_df.name or "Benchmark")
    if not isinstance(sp_df.index, pd.DatetimeIndex):
        raise TypeError("sp_df index must be a DatetimeIndex")

    # Fast path: identical grid → return untouched copy
    if sp_df.index.equals(target_index) and _detect_tr_col(sp_df) is None:
        return sp_df.copy()

    sp = sp_df.copy()

    # 1) TR index
    tr_col = _detect_tr_col(sp)
    if tr_col is not None:
        tr = sp[[tr_col]].astype(float)
    else:
        rets = sp.astype(float).fillna(0.0)
        tr = (1.0 + rets).cumprod()
        # if multiple return columns, cumprod each; keep them all

    # 2) Make TR cover both source and target stamps
    union_idx = tr.index.union(target_index)
    tr_u = tr.reindex(union_idx).ffill()
    
    
    # Heuristic: compare typical step (median delta) to guess finer/coarser
    def median_step(ix):
        d = pd.Series(ix[1:] - ix[:-1], index=ix[1:])
        return d.median() if len(d) else pd.Timedelta(days=0)


    src_step = median_step(tr.index)
    tgt_step = median_step(target_index)

    # Finer (source) -> Coarser (target): aggregate by compounding via TR

    if src_step > pd.Timedelta(0) and tgt_step > pd.Timedelta(0) and src_step < tgt_step:

        # Try to resample TR to the target freq if available; else fall back to direct reindex
        if hasattr(target_index, 'freq') and target_index.freq is not None:
            tr_resampled = (
                tr.reindex(tr.index.union(target_index))
                  .resample(target_index.freq)
                  .last()
            )
        else:
            tr_resampled = tr

        # Ensure exact target stamps present (forward-fill within the coarse grid)
        try:
            tr_resampled = tr_resampled.reindex(target_index, method='ffill')
        except Exception:
            tr_resampled = tr.reindex(target_index, method='ffill')

        # Compute period returns from the TR index. If the resampled TR has
        # only a single row (or the first pct_change is NaN) pandas.pct_change
        # will yield NaNs — replace the first-period NaN with a sensible
        # return computed against the last available TR value prior to the
        # target index or baseline=1.0.
        rets = tr_resampled.pct_change()
        if rets.shape[0] >= 1:
            first_row_na = rets.iloc[0].isna()
            if first_row_na.any():
                first_target_ts = target_index[0]
                baseline = None
                try:
                    resampled_tr = tr.resample(target_index.freq).last()
                    prev_resampled = resampled_tr[resampled_tr.index < first_target_ts]
                    if not prev_resampled.empty:
                        baseline = prev_resampled.iloc[-1]
                except Exception:
                    baseline = None

                if baseline is None:
                    baseline = pd.Series(1.0, index=tr_resampled.columns)

                computed_first = (tr_resampled.iloc[0] / baseline - 1.0).fillna(0.0)
                rets.iloc[0] = rets.iloc[0].fillna(computed_first)

        return rets.fillna(0.0)

    # Coarser (source) -> Finer (target): build TR, forward-fill onto the
    # fine target grid and take pct_change on the fine grid. This produces
    # step-like returns (zeros between source stamps) unless a geometric
    # upsample is requested elsewhere.
    if src_step > pd.Timedelta(0) and tgt_step > pd.Timedelta(0) and src_step > tgt_step:
        tr_tgt = tr.reindex(target_index, method='ffill')
        rets_tgt = tr_tgt.pct_change().fillna(0.0)
        return rets_tgt


    # Unknown/equal frequency: carry levels, never repeat a return.
    levels = tr_u.loc[target_index]
    aligned = levels.pct_change(fill_method=None)
    prior = tr.loc[tr.index < target_index[0]]
    if not prior.empty:
        aligned.iloc[0] = levels.iloc[0] / prior.iloc[-1] - 1
    elif tr_col is not None:
        aligned.iloc[0] = 0.0
    else:
        aligned.iloc[0] = levels.iloc[0] - 1
    return aligned




    





# ---------------------------------------------------------------------------
# Widget factory
# ---------------------------------------------------------------------------
def build_widgets(dates: t.List[str], tickers: t.List[str]) -> dict:
    """Create widgets and layout containers used by the engine.

    Returns a dict with widget objects. No side effects.
    """
    date_range = widgets.SelectionRangeSlider(
        options=dates,
        index=(0, max(0, len(dates)-1)),
        description='Date Range',
        layout=widgets.Layout(width='70%')
    )

    topk_picker = widgets.IntSlider(value=10, min=1, max=min(40, len(tickers)), step=1, description='Top K')
    choose_btn = widgets.Button(description='Pick Top-K', button_style='primary')
    ticker_multiselect = widgets.SelectMultiple(options=tickers, description='Tickers', rows=8,
                                               layout=widgets.Layout(width='50%'))
    custom_text = widgets.Text(description='Custom list', placeholder='AAPL,MSFT,...')
    include_sp500_cb = widgets.Checkbox(value=True, description='Show S&P 500 benchmark')

    make_sliders_btn = widgets.Button(description='Make sliders', button_style='info')
    normalize_btn = widgets.Button(description='Normalize', button_style='warning')
    reset_eq_btn = widgets.Button(description='Reset equal', button_style='')
    run_btn = widgets.Button(description='Run backtest', button_style='success')

    sliders_box = widgets.VBox([])
    controls_out = widgets.Output(layout={'border': '1px solid lightgray'})

    top_row = widgets.HBox([date_range])
    picker_row = widgets.HBox([topk_picker, choose_btn, custom_text, make_sliders_btn, include_sp500_cb])
    # contribution plot selector: choose which contribution visualization to show after backtest
    contrib_plot_select = widgets.Dropdown(
        options=[
            ('Total contribution bar', 'total_contribution'),
            ('Cumulative contribution (top-k)', 'cumulative_contrib'),
            ('Weights over time (top-k)', 'weights_topk')
        ],
        value='total_contribution',
        description='Contrib plot'
    )
    # place selector widget in the widget dictionary but DO NOT display it immediately.
    # We'll show it after backtest results are printed so the user can pick which
    # contribution plot to render. Provide an output area where the selected plot
    # will be rendered.
    selector_row = widgets.HBox([ticker_multiselect])
    contrib_row = widgets.HBox([contrib_plot_select], layout=widgets.Layout(margin='6px 0px'))
    contrib_out = widgets.Output(layout={'border': '1px solid lightgray'})
    # place the contrib selector visibly in the main UI so users can change the
    # rendered contribution plot; the contrib_out area will contain the figure.
    root = widgets.VBox([top_row, picker_row, selector_row, sliders_box, controls_out, contrib_row, contrib_out])

    return {
        'date_range': date_range,
        'topk_picker': topk_picker,
        'choose_btn': choose_btn,
        'ticker_multiselect': ticker_multiselect,
        'custom_text': custom_text,
        'include_sp500_cb': include_sp500_cb,
        'make_sliders_btn': make_sliders_btn,
        'normalize_btn': normalize_btn,
        'reset_eq_btn': reset_eq_btn,
        'run_btn': run_btn,
    'sliders_box': sliders_box,
    'controls_out': controls_out,
    'contrib_plot_select': contrib_plot_select,
    'contrib_out': contrib_out,
    'root': root
    }


# ---------------------------------------------------------------------------
# Weights helpers
# ---------------------------------------------------------------------------
def build_sliders(selected: t.List[str]) -> t.List[widgets.FloatSlider]:
    sliders: t.List[widgets.FloatSlider] = []
    n = max(1, len(selected))
    for tkr in selected:
        v = 1.0 / n
        s = widgets.FloatSlider(value=v, min=0.0, max=1.0, step=0.001, description=tkr,
                                readout_format='.3f', layout=widgets.Layout(width='95%'))
        sliders.append(s)
    return sliders


def get_full_weights(sliders_box: widgets.VBox, tickers: t.List[str]) -> pd.Series:
    # sliders_box.children is expected to be [controls_row] + sliders
    s_list = sliders_box.children[1:]
    w_full = pd.Series(0.0, index=tickers, dtype=float)

    # If user created sliders (explicit selection), respect those selections and
    # normalize only among the selected tickers. Unselected tickers remain zero.
    if len(s_list):
        sel_names = [s.description for s in s_list]
        sel_vals = np.array([s.value for s in s_list]) if s_list else np.array([])
        # assign raw slider values
        w_full.loc[sel_names] = sel_vals
        # clip and normalize selected weights to sum to 1
        w_full = w_full.clip(lower=0.0)
        total_sel = w_full.loc[sel_names].sum() if len(sel_names) else 0.0
        if total_sel <= 0:
            # if user set all selected weights to zero, fall back to equal among selected
            per = 1.0 / max(1, len(sel_names))
            w_full.loc[sel_names] = per
        else:
            w_full.loc[sel_names] = w_full.loc[sel_names] / total_sel
        return w_full

    # No explicit sliders: distribute equal weights across the full universe
    w_full[:] = 1.0 / len(w_full)
    return w_full


def normalize_sliders(sliders_box: widgets.VBox) -> None:
    s_list = sliders_box.children[1:]
    vals = np.array([s.value for s in s_list])
    ssum = vals.sum()
    if ssum == 0:
        return
    for i, s in enumerate(s_list):
        s.value = float(vals[i] / ssum)


def reset_equal(sliders_box: widgets.VBox) -> None:
    s_list = sliders_box.children[1:]
    n = max(1, len(s_list))
    for s in s_list:
        s.value = 1.0 / n


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def _to_series(x) -> t.Optional[pd.Series]:
    if x is None:
        return None
    if isinstance(x, pd.DataFrame):
        if x.shape[1] == 1:
            return x.iloc[:, 0]
        if x.shape[0] == 1:
            return x.iloc[0]
        try:
            return x.squeeze()
        except Exception:
            return x.iloc[:, 0]
    if isinstance(x, pd.Series):
        return x
    return pd.Series({'value': x})


def _infer_periods_per_year_from_index(index: pd.Index) -> int:
    """Infer periods per year from a DatetimeIndex.

    Heuristic:
    - Try pandas.infer_freq and map common freq strings.
    - Fallback to median delta (days) mapping.
    """
    try:
        freq = pd.infer_freq(index)
    except Exception:
        freq = None

    if freq:
        freq = freq.upper()
        if freq.startswith('A') or freq.startswith('Y'):
            return 1
        if freq.startswith('Q'):
            return 4
        if freq.startswith('M'):
            return 12
        if freq.startswith('W'):
            return 52
        if freq.startswith('B') or freq.startswith('D'):
            # Business/daily -> assume trading days
            return 252

    # Fallback: use median delta in days
    if len(index) < 2:
        return 12
    try:
        # Convert index to a Series of timestamps and compute diffs
        idx_ts = pd.DatetimeIndex(index).to_series()
        deltas = idx_ts.diff().dropna().map(lambda x: x.days if hasattr(x, 'days') else float(x))
    except Exception:
        # Fallback if index cannot be coerced to DatetimeIndex
        return 12
    if deltas.empty:
        return 12
    med = deltas.median()
    if med <= 1.5:
        return 252
    if med <= 8:
        return 52
    if med <= 40:
        return 12
    if med <= 120:
        return 4
    return 1


# ---------------------------------------------------------------------------
# Plot adapter (uses your existing plotting helpers)
# ---------------------------------------------------------------------------
def plot_wealth_path_plotly_adapter(data: pd.DataFrame, columns: t.List[str], labels: t.List[str],
                                    title: str, ylabel: str, xlabel: str, log_scale: bool = True):
    try:
        from src.shared.plotly_visualize import plot_wealth_path_plotly
        fig = plot_wealth_path_plotly(data=data, columns=columns, labels=labels,
                                     title=title, ylabel=ylabel, xlabel=xlabel, log_scale=log_scale)
        if fig is not None:
            display(fig)
        return fig
    except Exception as e:
        import plotly.express as px
        display(px.line(data.reset_index(), x=data.reset_index().columns[0], y=columns, title=title))
        return None


# ---------------------------------------------------------------------------
# Callback implementations (small wrappers that use helpers)
# ---------------------------------------------------------------------------
def wire_callbacks(wdict: dict, state: dict) -> None:
    # rename the local widget dict to `wdict` to avoid shadowing the imported
    # `widgets` module (ipywidgets). Use `widgets` for classes like HBox.
    date_range = wdict['date_range']
    topk_picker = wdict['topk_picker']
    choose_btn = wdict['choose_btn']
    ticker_multiselect = wdict['ticker_multiselect']
    custom_text = wdict['custom_text']
    include_sp500_cb = wdict['include_sp500_cb']
    make_sliders_btn = wdict['make_sliders_btn']
    normalize_btn = wdict['normalize_btn']
    reset_eq_btn = wdict['reset_eq_btn']
    run_btn = wdict['run_btn']
    sliders_box = wdict['sliders_box']
    controls_out = wdict['controls_out']

    df = state['df']
    tickers = state['tickers']
    initial_wealth = state['initial_wealth']
    rf_series = state.get('rf_series', None)
    cpi_series = state.get('cpi_series', None)
    sp500_df = state.get('sp500_df', None)



    # Score assets to pick top-k. Accept an optional `allowed` list so when the
    # user explicitly selects a subset we only score within that subset. This
    # prevents asking for k=10 when only 2 tickers were selected.
    def topk_by_metric_local(k=10, by='mean_abs', allowed: t.List[str] | None = None):
        df_sub = df[allowed] if (allowed is not None and len(allowed)) else df
        if df_sub.shape[1] == 0:
            return []
        if by == 'mean_abs':
            score = df_sub.mean().abs()
        elif by == 'vol':
            score = df_sub.std()
        else:
            score = df_sub.mean().abs()
        # cap k to the number of available columns to avoid returning
        # phantom tickers
        k_use = min(k, df_sub.shape[1])
        return score.sort_values(ascending=False).index[:k_use].tolist()

    def on_choose_btn(b):
        # When user clicks 'Pick Top-K', restrict scoring to the explicit
        # multiselect selection (if present). Also cap the Top-K slider to the
        # available number of tickers so the UI cannot request more than exist.
        allowed = list(ticker_multiselect.value) if len(ticker_multiselect.value) else None
        n_avail = len(allowed) if allowed is not None else len(tickers)
        # update slider maximum to reflect available choices
        topk_picker.max = min(40, max(1, n_avail))
        if topk_picker.value > topk_picker.max:
            topk_picker.value = topk_picker.max
        chosen = topk_by_metric_local(min(topk_picker.value, n_avail), allowed=allowed)
        ticker_multiselect.value = tuple(chosen)
        sliders = build_sliders(chosen)
        controls_row = widgets.HBox([wdict['normalize_btn'], wdict['reset_eq_btn'], wdict['run_btn']])
        sliders_box.children = [controls_row] + sliders

    def on_make_sliders(b):
        text = custom_text.value.strip()
        if text:
            chosen = [t.strip() for t in text.split(',') if t.strip() in tickers]
        else:
            chosen = list(ticker_multiselect.value)
        # When the user makes sliders from custom text or multiselect, ensure
        # the Top-K picker reflects the number of available selected tickers.
        n_avail = max(1, len(chosen))
        topk_picker.max = min(40, n_avail)
        if topk_picker.value > topk_picker.max:
            topk_picker.value = topk_picker.max

        sliders = build_sliders(chosen)
        controls_row = widgets.HBox([wdict['normalize_btn'], wdict['reset_eq_btn'], wdict['run_btn']])
        sliders_box.children = [controls_row] + sliders

    def on_normalize(b):
        normalize_sliders(sliders_box)

    def on_reset_eq(b):
        reset_equal(sliders_box)

    def on_multiselect_change(change):
        if change['type'] == 'change' and change['name'] == 'value':
            chosen = list(change['new'])
            # When the multiselect changes, dynamically cap the Top-K slider
            # to the number of selected tickers so users can't request more
            # top-k items than exist.
            n_avail = max(1, len(chosen))
            topk_picker.max = min(40, n_avail)
            if topk_picker.value > topk_picker.max:
                topk_picker.value = topk_picker.max

            sliders = build_sliders(chosen)
            controls_row = widgets.HBox([wdict['normalize_btn'], wdict['reset_eq_btn'], wdict['run_btn']])
            sliders_box.children = [controls_row] + sliders

    def on_run(b):
        with controls_out:
            clear_output()
            try:
                dr0, dr1 = date_range.value
                start_date = dr0
                end_date = dr1
                w_new = get_full_weights(sliders_box, tickers)

                w_new = w_new.clip(lower=0.0)
                total = w_new.sum()
                if total == 0:
                    print("Warning: all weights are zero — switching to equal weights.")
                    w_new[:] = 1.0 / len(w_new)
                elif not np.isclose(total, 1.0, atol=1e-9):
                    print(f"Warning: weights sum to {total:.12f} — renormalizing to 1.0.")
                    w_new = w_new / w_new.sum()

                print("Running backtest:", start_date, "to", end_date)
                print("Non-zero weights (top 30):")
                display(w_new[w_new > 0].sort_values(ascending=False).head(30))

                # Subset the returns DataFrame to only the tickers with non-zero
                # weight before running the backtest. This prevents the
                # backtester from including zero-weight assets and producing
                # misleading contributions/legends.
                sel_names = w_new[w_new > 0].index.tolist()
                if len(sel_names) == 0:
                    # If no explicit selection (edge-case), fall back to full universe
                    df_run = df.copy()
                    weights_run = w_new.copy()
                else:
                    # Keep only columns that exist in df to avoid KeyErrors
                    sel_names = [c for c in sel_names if c in df.columns]
                    df_run = df.reindex(columns=sel_names)
                    # Restrict weights to the selected names and renormalize
                    weights_run = w_new.loc[sel_names].copy()
                    if weights_run.sum() == 0:
                        weights_run[:] = 1.0 / max(1, len(weights_run))
                    else:
                        weights_run = weights_run / weights_run.sum()

                # Build engine kwargs including inferred or provided periods_per_year
                engine_kwargs_eff = dict(state.get('engine_kwargs', {}))
                # ensure default flags are present but allow caller-specified engine_kwargs to override
                engine_kwargs_eff.setdefault('periods_per_year', state.get('periods_per_year'))
                engine_kwargs_eff.setdefault('unit', 'per share')
                
                try:
                    from src.strategy.buy_and_hold.static_buy_and_hold import run_static_backtest_v1
                except Exception:
                    print("Error: run_static_backtest not available; import error")
                    return
                


                new_res = run_static_backtest_v1(
                    df_run,
                    weights=weights_run,
                    initial_wealth=initial_wealth,
                    start_date=start_date,
                    end_date=end_date,
                    real_returns=True,
                    return_summary=True,
                    strategy="total_return",
                    cpi_series=cpi_series,
                    rf_series=rf_series,
                    allow_cpi_impute=True,
                    cpi_resample_method='native',
                    **engine_kwargs_eff
                )

                nom = new_res['Wealth Path']
                # Prefer an externally provided real wealth series when present
                ext_real = state.get('real_wealth_series', None)
                if ext_real is not None:
                    try:
                        # reindex/align external real series to nominal wealth index
                        real = ext_real.reindex(nom.index).astype(float)
                    except Exception:
                        # If alignment fails, fall back to engine-computed or nominal
                        real = new_res.get('Real Wealth Path')
                else:
                    real = new_res.get('Real Wealth Path')
                wdf = pd.DataFrame({"Nominal Wealth ($)": nom}, index=nom.index)
                if real is not None:
                    wdf["Real Wealth ($)"] = real

                # Precompute contributions so nested renderers/closures can access it safely
                contribs = new_res.get('Contributions', None)
                if contribs is None:
                    W = new_res.get('Weights', None)
                    if W is None:
                        contribs = None
                    else:
                        R = df.reindex(index=W.index, columns=W.columns)
                        contribs = W.shift(1) * R
                        contribs.iloc[0] = 0.0

                sp_res = None
                # optionally add S&P 500 nominal series if available and requested
                if include_sp500_cb.value and sp500_df is not None:
                    try:
                        sp_rets = sp500_df.copy()
                        # Pass the same engine kwargs to the S&P backtest so reporting uses the same periods_per_year
                        sp_engine_kwargs = dict(state.get('engine_kwargs', {}))
                        sp_engine_kwargs.setdefault('periods_per_year', state.get('periods_per_year'))
                        sp_engine_kwargs.setdefault('unit', 'per share')
                        sp_rets = align_sp500_to_target_index(sp500_df, df_run.index)
                        sp_res = run_static_backtest_v1(
                            sp_rets,
                            weights=None,  # one benchmark sleeve
                            initial_wealth=initial_wealth,
                            start_date=start_date,
                            end_date=end_date,
                            real_returns=True,
                            return_summary=True,
                            strategy="total_return",
                            cpi_series=cpi_series,
                            rf_series=rf_series,
                            allow_cpi_impute=True,
                            cpi_resample_method='native',
                            **sp_engine_kwargs
                        )
                    except Exception as e:
                        print("S&P backtest error:", e)
                        sp_res = None
                    sp_nom = sp_res["Wealth Path"] if sp_res is not None else None
                    sp_real = sp_res.get("Real Wealth Path") if sp_res is not None else None
                    if sp_nom is not None :
                        wdf["S&P 500 Nominal ($)"] = sp_nom
                    if sp_real is not None:
                        wdf["S&P 500 Real ($)"] = sp_real

                cols = ["Nominal Wealth ($)", "Real Wealth ($)"]
                labels = ["Nominal Wealth ($)", "Real Wealth ($, CPI-adjusted)"]
                # Only include S&P series in the plot if the S&P backtest completed
                # successfully and produced results (sp_res is not None).
                if sp_res is not None and 'S&P 500 Nominal ($)' in wdf.columns:
                    cols.append('S&P 500 Nominal ($)')
                    labels.append('S&P 500')
                if sp_res is not None and 'S&P 500 Real ($)' in wdf.columns:
                    cols.append('S&P 500 Real ($)')
                    labels.append('S&P 500 (CPI-adjusted)')

                plot_wealth_path_plotly_adapter(wdf, cols, labels, title='Wealth path (custom weights)',
                                               ylabel='Wealth ($)', xlabel='Date', log_scale=True)

                pf_sum = _to_series(new_res.get('Summary'))
                sp_sum = _to_series(sp_res.get('Summary')) if sp_res is not None else None
                if pf_sum is not None or sp_sum is not None:
                    merged = pd.concat([s.rename('Portfolio') for s in [pf_sum]] + ([sp_sum.rename('S&P 500')] if sp_sum is not None else []), axis=1)
                    print('Merged summary:')
                    display(merged)

                # Always show contribution selector and default plot after the backtest results.
                contrib_out = wdict.get('contrib_out', None)
                contrib_widget = wdict.get('contrib_plot_select', None)
                if contrib_out is not None and contrib_widget is not None:
                    # ensure we don't attach duplicate observers across runs
                    prev = state.get('contrib_observer', None)
                    if prev is not None:
                        try:
                            contrib_widget.unobserve(prev, names='value')
                        except Exception:
                            pass

                    def _render_contrib(choice):
                        # local helper to render the selected plot into contrib_out
                        with contrib_out:
                            contrib_out.clear_output()
                            try:
                                if contribs is None:
                                    print('No contribution data available for this backtest.')
                                    return

                                if choice == 'weights_topk':
                                    # Use the weights DataFrame returned by the backtest
                                    # if available. Cap k to the available columns so
                                    # the legend only includes actual tickers.
                                    from src.shared.wealth_decomp_plots import plot_weights_topk
                                    W = new_res.get('Weights', None)
                                    if W is not None and W.shape[1] > 0:
                                        k_use = min(10, W.shape[1])
                                        plot_weights_topk(W, k=k_use)
                                    else:
                                        # Fallback: derive proportions from contributions
                                        proportions = contribs.sum().clip(lower=0) if contribs is not None else pd.Series(dtype=float)
                                        if proportions.sum() > 0:
                                            k_use = min(10, proportions.shape[0])
                                            # build a time-indexed pseudo-weights DataFrame
                                            w_df = pd.DataFrame({c: (proportions[c] / proportions.sum()) for c in proportions.index}, index=contribs.index)
                                            plot_weights_topk(w_df, k=k_use)
                                        else:
                                            from src.shared.wealth_decomp_plots import total_contribution_bar
                                            top_n_use = min(15, contribs.shape[1]) if contribs is not None else 0
                                            total_contribution_bar(contribs, top_n=top_n_use)

                                elif choice == 'cumulative_contrib':
                                    # Cap k to available columns
                                    from src.shared.wealth_decomp_plots import plot_cumulative_contrib
                                    k_use = min(10, contribs.shape[1]) if contribs is not None else 0
                                    plot_cumulative_contrib(contribs, k=k_use)

                                else:
                                    from src.shared.wealth_decomp_plots import total_contribution_bar
                                    top_n_use = min(15, contribs.shape[1]) if contribs is not None else 0
                                    total_contribution_bar(contribs, top_n=top_n_use)
                            except Exception as e:
                                print('Contribution plotting failed:', e)

                    # observer wrapper
                    def _on_contrib_change(change):
                        if change['type'] == 'change' and change['name'] == 'value':
                            _render_contrib(change['new'])

                    # attach observer and store it in state so we can unobserve on next run
                    contrib_widget.observe(_on_contrib_change, names='value')
                    state['contrib_observer'] = _on_contrib_change

                    # Display the widget and render default immediately
                    with contrib_out:
                        display(contrib_widget)
                        _render_contrib(contrib_widget.value)

                try:
                    pf_final = new_res['Wealth Path'].iloc[-1]
                    sp_final = None
                    if sp_res is not None and 'Wealth Path' in sp_res:
                        sp_final = sp_res['Wealth Path'].reindex(new_res['Wealth Path'].index).ffill().iloc[-1]
                    if sp_final is not None:
                        delta = pf_final - sp_final
                        pct = (pf_final / sp_final - 1.0) if sp_final != 0 else np.nan
                        print(f"Final nominal wealth — Portfolio: {pf_final:.4f}, S&P 500: {sp_final:.4f}, Diff: {delta:.4f} ({pct:.2%})")
                    else:
                        print(f"Final nominal wealth — Portfolio: {pf_final:.4f}")
                except Exception:
                    pass

                contribs = new_res.get('Contributions', None)
                if contribs is None:
                    W = new_res.get('Weights', None)
                    if W is None:
                        contribs = None
                    else:
                        R = df.reindex(index=W.index, columns=W.columns)
                        contribs = W.shift(1) * R
                        contribs.iloc[0] = 0.0

            except Exception as e:
                print('Error:', e)

    choose_btn.on_click(on_choose_btn)
    make_sliders_btn.on_click(on_make_sliders)
    normalize_btn.on_click(on_normalize)
    reset_eq_btn.on_click(on_reset_eq)
    run_btn.on_click(on_run)
    ticker_multiselect.observe(on_multiselect_change)


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------
def run_backtester_engine(df: pd.DataFrame, initial_wealth: float = 1.0,
                           rf_series=None, cpi_series=None, sp500_df=None,
                           real_wealth_series: pd.Series | None = None,
                           periods_per_year: int | None = None,
                           **engine_kwargs) -> dict:
    """Create widgets, wire callbacks and display the interactive backtester UI.

    Returns a small dict with references to widgets and state so callers can
    interrogate or modify them programmatically if needed.
    """
    dates = df.index.astype(str).tolist()
    tickers = df.columns.tolist()
    widgets_dict = build_widgets(dates, tickers)
    # Infer periods_per_year if not provided by caller
    ppy = periods_per_year if periods_per_year is not None else _infer_periods_per_year_from_index(df.index)

    # Merge caller-provided engine kwargs with UI-level CPI controls. Caller engine_kwargs win.
    merged_engine_kwargs = dict(engine_kwargs)
    
    state = {
        'df': df,
        'tickers': tickers,
        'initial_wealth': initial_wealth,
        'rf_series': rf_series,
        'cpi_series': cpi_series,
        'real_wealth_series': real_wealth_series,
        'sp500_df': sp500_df,
        'periods_per_year': ppy,
        'engine_kwargs': merged_engine_kwargs,
    }
    wire_callbacks(widgets_dict, state)
    display(widgets_dict['root'])
    return {'widgets': widgets_dict, 'state': state}


if __name__ == '__main__':
    print('wealth_plot_engine_multi loaded - import and call run_backtester_engine(df) from a notebook')
