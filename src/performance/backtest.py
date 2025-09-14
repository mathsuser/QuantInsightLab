"""backtest.py

Universal scenario-based backtest runners and small orchestration helpers.

This module contains utilities to run consistent, repeatable backtests and to
orchestrate multi-strategy workflows used by the wealth decomposition tools.

Highlights
---------
- multi_start_backtest: run a strategy for many cohort start years (fixed end).
- rolling_horizon_backtest: run a fixed-horizon backtest rolling through dates.
- run_decomposition_from_backtests: new helper (2025-09-08) that runs three
    separate static backtests (keys required: 'total_return', 'basic',
    'accumulated'), extracts nominal (and optional real) wealth series and
    calls :func:`src.performance.decompose_returns.decompose_wealth_components`.

run_decomposition_from_backtests (notes)
--------------------------------------
- Requires the caller to pass a `strategies` mapping with the exact keys:
    ``{'total_return': <strategy>, 'basic': <strategy>, 'accumulated': <strategy>}``.
- Accepts ``real_returns`` (bool). When True, each backtest is expected to
    return a ``'Real Wealth Path'`` series; a ValueError is raised if missing.
- Returns a dictionary with keys: ``'wealth_dfs'``, ``'decomposition'`` and
    ``'raw_series'`` (raw nominal/real Series). The ``decomposition`` value is the
    dict returned by the decomposition routine (contains keys such as
    ``'scalars'``, ``'percent_df'``, ``'components_df'`` and ``'checks'``).

Design goals
------------
- Keep orchestration minimal and predictable (fail fast on missing inputs).
- Preserve backward compatibility where callers expect standard DataFrames.

Pending enhancements
--------------------
- Add a lightweight `DecompositionResult` dataclass wrapper (methods: plot,
    to_dict, to_parquet) to improve ergonomics while preserving dict output.
- Include richer `meta` and `inputs` blocks in the decomposition dict for
    reproducibility (timestamps, params, backtest function name, index range).
- Add unit tests covering real_returns=True/False, missing keys and
    reconstruction error tolerance.
- Provide a small notebook demo showing how to call
    :func:`run_decomposition_from_backtests` and visualise outputs.
- Consider small performance improvements (align indices once, optional
    caching of backtest outputs for identical inputs).

Author: Fatima Ezzahra Jabiri
Date: 2025-06-05
Updated: 2025-09-11
"""

import pandas as pd
from src.strategy.buy_and_hold.buy_and_hold import run_static_backtest
from src.performance.decompose_returns import decompose_wealth_components
import logging

logger = logging.getLogger(__name__)


def run_decomposition_from_backtests(
    rets,
    start_dt,
    end_dt,
    strategies: dict,
    initial_wealth: float = 1000.0,
    backtest_fn=run_static_backtest,
    real_returns=False,
    cpi_series=None,
    asset_type=None,
    rf_series=None,
    **kwargs,
):
    """
    Run three backtests to produce the three wealth series required by
    `decompose_wealth_components` and return the decomposition results.

    Parameters
    ----------
    rets : pd.DataFrame
        Returns input passed to the backtest function.
    start_dt, end_dt : datetime-like
        Backtest window bounds.
    strategies : dict
        Mapping with keys 'tr', 'po', 'acc' giving strategy identifiers or
        callables to pass as the `strategy` parameter to `backtest_fn`.
    initial_wealth : float
        Starting capital for each backtest.
    backtest_fn : callable
        Function to run a static backtest. Defaults to the repo's default.
    cpi_series, asset_type, rf_series : optional
        Forwarded to `backtest_fn` where applicable.
    **kwargs :
        Additional keyword args forwarded to `backtest_fn`.

    Returns
    -------
    dict
        {'wealth_dfs': {'tr': df_tr, 'po': df_po, 'acc': df_acc},
         'decomposition': <output of decompose_wealth_components>}
    """
    # require exact strategy keys: 'total_return', 'basic', 'accumulated'
    required = ('total_return', 'basic', 'accumulated')
    if not all(k in strategies for k in required):
        raise ValueError(f"strategies must include the exact keys {required}; got {list(strategies.keys())}")

    wealth_series = {}
    # run backtests for canonical keys in deterministic order
    for key in required:
        strat = strategies[key]
        try:
            res = backtest_fn(
                rets,
                start_date=start_dt,
                end_date=end_dt,
                initial_wealth=initial_wealth,
                return_summary=True,
                strategy=strat,
                real_returns=real_returns,
                cpi_series=cpi_series,
                asset_type=asset_type,
                rf_series=rf_series,
                **kwargs,
            )
        except Exception as e:
            logger.exception("backtest for %s failed", key)
            raise

        
        # prefer exact keys as used across the codebase
        nominal = res["Wealth Path"]
        real = res["Real Wealth Path"] if real_returns and "Real Wealth Path" in res else None
       

        if nominal is None or not hasattr(nominal, 'index'):
            raise ValueError(f"backtest result for strategy {key} did not contain a 'Wealth Path' series")

        # store nominal (and keep real if caller wants later) — name for clarity
        nominal = nominal.copy()
        nominal.name = f"{key}_Wealth"
        wealth_series[key] = {'nominal': nominal, 'real': real}

    # create single-column DataFrames from the nominal series with a consistent column name
    df_tr = pd.DataFrame(wealth_series['total_return']['nominal']).rename(columns={wealth_series['total_return']['nominal'].name: 'Nominal Wealth ($)'})
    df_po = pd.DataFrame(wealth_series['basic']['nominal']).rename(columns={wealth_series['basic']['nominal'].name: 'Nominal Wealth ($)'})
    df_acc = pd.DataFrame(wealth_series['accumulated']['nominal']).rename(columns={wealth_series['accumulated']['nominal'].name: 'Nominal Wealth ($)'})

    # call the decomposition routine (operates on nominal wealth column)
    decomp = decompose_wealth_components(df_tr, df_po, df_acc, column='Nominal Wealth ($)')

    # decomp is already a dictionary with keys 'scalars', 'percent_df', 'components_df', 'checks'
    return {
        'wealth_dfs': {
            'total_return': df_tr,
            'basic': df_po,
            'accumulated': df_acc,
        },
        'decomposition': decomp,
        # also return raw nominal/real series in case the caller needs them
        'raw_series': wealth_series,
    }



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