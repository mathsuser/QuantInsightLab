"""
Module: buy_and_hold.py
Purpose: Unified static buy-and-hold backtest engine for single or multi-asset cases.

This module provides a flexible backtesting function for buy-and-hold strategies, supporting both single-asset and multi-asset portfolios. 

It can handle raw return series, wealth index DataFrames, and multi-asset return matrices with user-specified weights. 

The function computes nominal and real wealth paths, supports tracking of drifted weights, and can return summary statistics for performance analysis.

Features:
    - Handles single-asset and multi-asset backtests with or without weights.
    - Supports custom start/end dates and initial wealth.
    - Computes nominal and real wealth paths.
    - Tracks drifted asset weights over time.
    - Returns detailed summary statistics for reporting and analysis.
    - Designed for integration with broader portfolio analysis and reporting pipelines.

Dependencies:
    - pandas
    - numpy
    - src.performance.statistics (for summary statistics and reporting)
    - src.strategy.metadata_utils (for metadata extraction and validation)
    - src.bnh_result (for buy-and-hold result handling)

Enhancements:
    - Accumulated cashflow columns (e.g., dividends, coupons, interest) are now reset to zero at the start of each backtest period for both single-asset and multi-asset strategies. This ensures only cashflows received during the investment period are counted, fixing historical overstatement of final wealth for late start dates.
Future Enhancements:
- Consider relaxing the validation logic for single-column Series input in `run_static_backtest` so that strategies like "basic" and "total_return" can accept a single return column (e.g., 'Total Monthly Return') and compute the wealth path, even if the paired index column is missing. This would make the function more user-friendly and robust for simple use cases and notebook workflows.
- Add support for passing a real (inflation-adjusted) risk-free rate series to summary analytics, so that real-term Sharpe and excess return metrics use the correct real risk-free rate.

ADD README.md path for the details 

Author: Fatima Ezzahra Jabiri
Created: 2025-06-04
Updated: 2025-09-08
"""
import pandas as pd
import numpy as np
import pandas as pd
from typing import Optional, Dict
pd.set_option('future.no_silent_downcasting', True)
from src.performance.statistics import single_asset_backtest_summary, summary_stats
from .metadata_utils import build_universal_metadata
from .bnh_result import BnHVecResult
from .helpers import (
    validate_and_align_single_asset_input,
    validate_and_align_multi_asset_inputs,
    _compute_yields,
    compute_real_wealth_path,
    detect_return_strategy,
    detect_asset_type,
    validate_single_asset_columns,
    extract_return_series,
    _calculate_wealth_path,
    compute_summary_layers_single,
    compute_summary_layers_multi,
)

# removed 'Price+Div Nominal Wealth ($)'
# Dictionary of required columns per strategy and asset type
# Is STRATEGY_COLUMNS used below in any of the modules? If NO, remove! 
STRATEGY_COLUMNS = {
    'equity': {
        'basic': {
            'required': ['Price Monthly Return', 'Price Index'],
            'optional': ['Price-Only Real Wealth ($)', 'CPI']
        },
        'accumulated': {
            'required': ['Price Monthly Return', 'Price Index', 'Dividend'],
            'optional': ['Price+Div Real Wealth ($)', 'CPI']
        },
        'total_return': {
            'required': ['Total Monthly Return', 'Total Return Index'],
            'optional': ['TR Real Wealth ($)', 'CPI']
        }
    },
    'fixed_income': {
        'basic': {
            'required': ['Principal Monthly Return', 'Principal Index'],
            'optional': ['Principal-Only Real Wealth ($)', 'CPI']
        },
        'accumulated': {
            'required': ['Principal Monthly Return', 'Monthly Coupon Income ($)', 'Principal Index'],
            'optional': ['Principal+Cpn Real Wealth ($)', 'CPI']
        },
        'total_return': {
            'required': ['Total Monthly Return', 'Total Return Index'],
            'optional': ['TR Real Wealth ($)', 'CPI']
        }
    },
    'cash': {
        'basic': {
            'required': ['Principal Monthly Return', 'Principal Index'],
            'optional': ['Principal-Only Real Wealth ($)', 'CPI']
        },
        'accumulated': {
            'required': ['Principal Monthly Return', 'Monthly Interest Income ($)', 'Principal Index'],
            'optional': ['Principal+Int Real Wealth ($)', 'CPI']
        },
        'total_return': {
            'required': ['Total Monthly Return', 'Total Return Index'],
            'optional': ['TR Real Wealth ($)', 'CPI']
        }
    }
}

# === Single Asset Logic: Accumulated Strategy === (TEST COMPLETED)

def _run_single_asset_accumulated_strategy(
    df,
    initial_wealth,
    asset_type,
    yield_basis="sleeve"
):
    """
    Single-asset buy-and-hold with accumulated cashflows (dividends, coupons, or interest).
    - Builds principal path from price/principal returns.
    - Accumulates cashflow column.
    - Wealth = principal + accumulated cashflow.
    - Computes per-period yield using _compute_yields (with weights=1.0).
    Returns a dict with wealth, principal, accumulated cashflow, yield, and metadata.
    """
    if asset_type == 'equity':
        principal_col = 'Price Monthly Return'
        cashflow_col = 'Dividend'
    elif asset_type == 'fixed_income':
        principal_col = 'Principal Monthly Return'
        cashflow_col = 'Monthly Coupon Income ($)'
    elif asset_type == 'cash':
        principal_col = 'Principal Monthly Return'
        cashflow_col = 'Monthly Interest Income ($)'
    else:
        raise ValueError(f"Unsupported asset type {asset_type} for accumulated strategy")

    # Principal path
    principal_path = _calculate_wealth_path(
        df[principal_col],
        initial_wealth=initial_wealth,
        include_anchor=False
    )
    # Accumulated cashflow: cumsum of periodic cashflow for the backtest window
    if asset_type == 'equity':
        # Dividend is per share, so scale by number of shares held
        if 'Price Index' in df.columns:
            initial_price = df['Price Index'].iloc[0]
        else:
            initial_price = initial_wealth / principal_path.iloc[0] if principal_path.iloc[0] != 0 else 1.0
        num_units = initial_wealth / initial_price
        period_cashflow = df[cashflow_col].fillna(0.0) * num_units
    elif asset_type in ('fixed_income', 'cash'):
        # Coupon/interest is per unit of principal, so scale by number of units held
        if 'Principal Index' in df.columns:
            initial_price = df['Principal Index'].iloc[0]
        else:
            initial_price = initial_wealth / principal_path.iloc[0] if principal_path.iloc[0] != 0 else 1.0
        num_units = initial_wealth / initial_price
        period_cashflow = df[cashflow_col].fillna(0.0) * num_units
    else:
        period_cashflow = df[cashflow_col].fillna(0.0)
    acc_cashflow = period_cashflow.cumsum()
    # Wealth = principal + accumulated cashflow
    wealth = principal_path + acc_cashflow
    wealth.name = f"Wealth (${initial_wealth:,.0f})"

    # For yield calculation, use DataFrames with column 'Asset'
    principal_df = principal_path.to_frame(name="Asset")
    sleeves_df = wealth.to_frame(name="Asset")
    period_cashflow_df = period_cashflow.to_frame(name="Asset")
    # Drifted weights: always 1.0 for single asset
    drifted_weights = 1.0
    weights_aligned = 1.0
    per_asset_yield, portfolio_yield = _compute_yields(
        principal_df, sleeves_df, period_cashflow_df, drifted_weights, weights_aligned, yield_basis=yield_basis
    )
    ylbl = f"({'sleeve-basis' if yield_basis=='sleeve' else 'principal-basis'})"
    per_asset_yield.columns = [f"Yield {ylbl}"]
    portfolio_yield = portfolio_yield.rename(f"Portfolio Yield {ylbl}")

    # Compose result dict
    result = {
        "Wealth Path": wealth,
        "Principal Path": principal_path,
        "Accumulated Cashflow": acc_cashflow,
        f"Portfolio Yield {ylbl}": portfolio_yield,
        f"Per Asset Yield {ylbl}": per_asset_yield,
        "Metadata": {
            "Status": f"Single-asset accumulated complete",
            "Strategy": "accumulated",
            "Asset Type": asset_type,
            "Initial Wealth": initial_wealth,
            "Yield Basis": yield_basis,
            "Principal Column": principal_col,
            "Cashflow Column": cashflow_col
        }
    }
    return result


#=== Multi-Asset Logic: Accumulated strategy === (TEST COMPLETED)

def _run_multi_asset_accumulated_strategy(
    returns_df,          # price/principal returns (decimal)
    cashflows_df,        # period cashflows in currency (ΔCF_t)
    weights_aligned,     # start weights (sum=1) indexed like columns
    initial_wealth,
    strategy_label,
    yield_basis="sleeve"
):
    """
    Multi-asset buy-and-hold with accumulated cashflows:
    - Build principal sleeve per asset from price/principal returns.
    - Build cumulative cashflow ledger per asset from period cashflows.
    - Asset wealth = principal_sleeve + cumulative_cashflow.
    - Portfolio wealth = sum of asset wealth sleeves.
    - Contributions use effective returns from asset wealth sleeves.
    Returns a dict with wealth, weights, returns, contributions, yields, and decomposition.
    """
    import numpy as np
    import pandas as pd

    # --- 1) Principal sleeves (level series) ---
    sleeves_principal = {}
    for col in returns_df.columns:
        sleeves_principal[col] = _calculate_wealth_path(
            returns_df[col],
            initial_wealth=float(weights_aligned[col]) * float(initial_wealth),
            include_anchor=False
        )
    principal_df = pd.DataFrame(sleeves_principal)

    # --- 2) Cumulative cashflow ledger per asset (A_{i,t}) ---
    # cashflows_df is ΔCF_{i,t}; accumulate by asset
    A_df = cashflows_df.cumsum()

    # --- 3) Asset wealth sleeves and portfolio wealth ---
    sleeves_df = principal_df + A_df                     # W_{i,t} = principal_t + A_t
    portfolio_wealth = sleeves_df.sum(axis=1)            # W_{p,t}
    drifted_weights = sleeves_df.divide(portfolio_wealth, axis=0)  # w_{i,t}

    # --- 4) Effective returns and contributions ---
    r_eff_df = sleeves_df.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)  # r^{eff}_{i,t}
    contributions = drifted_weights.shift(1).fillna(weights_aligned) * r_eff_df        # c_{i,t} = w_{i,t-1} * r^{eff}_{i,t}


    # --- 5) Yields (period, using selected basis) ---
    per_asset_yield, portfolio_yield = _compute_yields(
        principal_df, sleeves_df, cashflows_df, drifted_weights, weights_aligned, yield_basis=yield_basis
    )

    # Period cash across assets and cumulative (for reporting)
    period_cashflow = cashflows_df.sum(axis=1)           # ∑ ΔCF_t
    cumulative_cash = period_cashflow.cumsum()           # ∑_τ≤t ΔCF_τ

    # --- 6) Wealth decomposition (levels) ---
    # Capital level (principal sleeves) and income level (cumulative cash)
    portfolio_capital = principal_df.sum(axis=1).rename("Portfolio Capital")   # level
    portfolio_income  = cumulative_cash.rename("Portfolio Income")             # level

    # Per-asset level allocations (no extra weighting)
    per_asset_capital = principal_df.copy()   # levels by asset
    per_asset_income  = A_df.copy()           # cumulative income levels by asset

    # --- 7) Anchor/padding (optional cosmetic) ---
    anchor_date = returns_df.index[0] - pd.offsets.MonthEnd(1)
    all_idx = pd.DatetimeIndex([anchor_date, *returns_df.index])

    wealth_series = pd.Series(
        [initial_wealth, *portfolio_wealth.tolist()],
        index=all_idx,
        name=f"Wealth (${initial_wealth:,.0f})"
    )

    weights_df = pd.DataFrame(
        [weights_aligned.values, *drifted_weights.values.tolist()],
        index=all_idx,
        columns=returns_df.columns
    )

    port_rets_series = wealth_series.pct_change().fillna(0.0).rename("Portfolio Return")

    contribs_df = pd.DataFrame(
        [np.zeros(len(returns_df.columns)), *contributions.values.tolist()],
        index=all_idx,
        columns=returns_df.columns
    )


    # Pad yields and decompositions at anchor
    per_asset_yield = pd.concat(
        [pd.DataFrame([np.zeros(len(returns_df.columns))], columns=returns_df.columns, index=[anchor_date]),
         per_asset_yield]
    )
    ylbl = f"({'sleeve-basis' if yield_basis=='sleeve' else 'principal-basis'})"
    per_asset_yield.columns = [f"{col} Yield {ylbl}" for col in per_asset_yield.columns]

    portfolio_yield = pd.concat([pd.Series([0.0], index=[anchor_date]), portfolio_yield])
    portfolio_yield = portfolio_yield.rename(f"Portfolio Yield {ylbl}")

    period_cashflow = pd.concat([pd.Series([0.0], index=[anchor_date]), period_cashflow]).rename("Period Cashflow")
    cumulative_cash = pd.concat([pd.Series([0.0], index=[anchor_date]), cumulative_cash]).rename("Cumulative Cash")

    portfolio_capital = pd.concat([pd.Series([initial_wealth], index=[anchor_date]), portfolio_capital])
    portfolio_income  = pd.concat([pd.Series([0.0], index=[anchor_date]), portfolio_income])

    per_asset_capital = pd.concat(
        [pd.DataFrame([weights_aligned.values * initial_wealth], columns=returns_df.columns, index=[anchor_date]),
         per_asset_capital]
    )
    per_asset_income = pd.concat(
        [pd.DataFrame([np.zeros(len(returns_df.columns))], columns=returns_df.columns, index=[anchor_date]),
         per_asset_income]
    )

    return {
        "Wealth Path": wealth_series,
        "Weights": weights_df,
        "Portfolio Returns": port_rets_series,
        "Contributions": contribs_df,
        f"Portfolio Yield {ylbl}": portfolio_yield,
        f"Per Asset Yield {ylbl}": per_asset_yield,
        "Period Cashflow": period_cashflow,
        "Cumulative Cash": cumulative_cash,
        "Portfolio Capital": portfolio_capital,
        "Portfolio Income": portfolio_income,
        "Per Asset Capital": per_asset_capital,
        "Per Asset Income": per_asset_income,
        "Metadata": {
            "Status": f"Multi-asset {strategy_label} complete",
            "Strategy": strategy_label,
            "Initial Weights": weights_aligned.to_dict(),
            "Initial Wealth": initial_wealth,
            "Yield Basis": yield_basis
        }
    }

#=== Multi-Asset Logic: total_return + basic strategy === (TEST COMPLETED)
def _run_multi_asset_sleeve_strategy(returns_df, weights_aligned, initial_wealth, strategy_label):
    """
    Shared logic for multi-asset buy-and-hold with sleeve approach (total_return or basic).
    Returns a result dict with Wealth Path, Weights, Portfolio Returns, Contributions, Metadata.
    """
    sleeves = pd.DataFrame({
        col: _calculate_wealth_path(
            returns_df[col],
            initial_wealth=weights_aligned[col] * initial_wealth,
            include_anchor=False
        )
        for col in returns_df.columns
    })
    portfolio_wealth = sleeves.sum(axis=1)
    drifted_weights = sleeves.divide(portfolio_wealth, axis=0)
    portfolio_returns = portfolio_wealth.pct_change().fillna(0)
    contributions = drifted_weights.shift(1).fillna(weights_aligned) * returns_df

    anchor_date = returns_df.index[0] - pd.offsets.MonthEnd(1)
    all_dates = [anchor_date] + list(returns_df.index)
    n_assets = returns_df.shape[1]

    wealth_series = pd.Series([initial_wealth] + portfolio_wealth.tolist(), index=pd.DatetimeIndex(all_dates), name=f"Wealth (${initial_wealth:,.0f})")
    weights_df = pd.DataFrame([weights_aligned.values] + drifted_weights.values.tolist(), index=pd.DatetimeIndex(all_dates), columns=returns_df.columns)
    port_rets = wealth_series.pct_change()
    port_rets.iloc[0] = 0.0
    port_rets_series = pd.Series(port_rets.values, index=wealth_series.index, name="Portfolio Return")
    contribs_df = pd.DataFrame([np.zeros(n_assets)] + contributions.values.tolist(), index=pd.DatetimeIndex(all_dates), columns=returns_df.columns)

    result = {
        "Wealth Path": wealth_series,
        "Weights": weights_df,
        "Portfolio Returns": port_rets_series,
        "Contributions": contribs_df,
        "Metadata": {
            "Status": f"Multi-asset {strategy_label} complete",
            "Strategy": strategy_label,
            "Initial Weights": weights_aligned.to_dict(),
            "Initial Wealth": initial_wealth
        }
    }
    return result


def run_static_backtest(
    df,
    weights=None,
    start_date=None,
    end_date=None,
    initial_wealth: float = 1.0,
    real_returns: bool = False,
    real_base: str = "start",
    return_summary: bool = False,
    track_weights: bool = False,
    asset_label: str = "",
    strategy: str = None,
    asset_type: str = None,
    cpi_series=None,
    cashflows_df=None,
    yield_basis: str = "sleeve",
    rf_series: Optional[pd.Series] = None,
    riskfree_rate: float = 0.03,
    periods_per_year: int = 12,
    var_alpha: float = 0.05
):
    """
    Unified static buy-and-hold backtest engine (v3).

    Key improvements vs v2:
    - Correct multi-asset engine names and dispatch
    - Centralized CPI/real-wealth via compute_real_wealth_path
    - Cleaner branching; metadata assembled once per branch
    - `track_weights` toggles whether to keep/drop heavy Weights table in the result

    See src/strategy/README.md for the full input contract and requirements.
    """
    import warnings
    import pandas as pd


    # Normalize user-provided strings early
    chosen_strategy = strategy.strip().lower() if strategy else "total_return"
    chosen_asset_type = asset_type.strip().lower() if asset_type else None

    # === Branch cleanly on multi-asset vs single-asset ===
    is_multi_asset = weights is not None

    # ======================================================================
    #                           MULTI-ASSET BRANCH
    # ======================================================================
    if is_multi_asset:
        # 1) Validate & align inputs (dates, index, NaNs, column order)
        returns_df, weights_aligned, cashflows_df_aligned, cpi_series_aligned = (
            validate_and_align_multi_asset_inputs(
                returns_df=df,
                weights=weights,
                cashflows_df=cashflows_df,
                cpi_series=cpi_series,
                start_date=start_date,
                end_date=end_date,
            )
        )

        # 2) Strategy defaults & warnings
        if chosen_strategy in ("basic", "total_return"):
            if cashflows_df is not None:
                warnings.warn(
                    f"cashflows_df was provided but will be ignored for strategy '{chosen_strategy}'. "
                    f"No income will be included."
                )
            cashflow_like = [
                col for col in returns_df.columns
                if any(key in col for key in ("Accumulated", "Dividend", "Coupon", "Interest"))
            ]
            if cashflow_like:
                warnings.warn(
                    f"Returns DataFrame contains possible cashflow-like columns {cashflow_like}, "
                    f"which will be ignored for '{chosen_strategy}'."
                )
        elif chosen_strategy not in {"accumulated"} and chosen_strategy not in {"basic", "total_return"}:
            raise ValueError(f"Unsupported strategy: {chosen_strategy}")

        # 3) Build metadata (once); attach portfolio-level context
        portfolio_label = asset_label or "Portfolio"
    
        # light/cheap proxy to show something in metadata without recomputation
        try:
            portfolio_returns = returns_df @ weights_aligned
        except Exception:
            portfolio_returns = returns_df.mean(axis=1)

        metadata = build_universal_metadata(
            asset_type=chosen_asset_type or "multi_asset",
            strategy=chosen_strategy,
            asset_label=portfolio_label,
            df=returns_df,
            rets=portfolio_returns,
            initial_wealth=initial_wealth,
            real_returns=real_returns,
            real_base=real_base,
            return_summary=return_summary,
            cpi_series=cpi_series,
            cpi_used=cpi_series_aligned,
            start_date=start_date,
            end_date=end_date,
            periods_per_year=periods_per_year,
        )
        metadata["Initial Weights"] = weights_aligned.to_dict()
        metadata["Asset Names"] = list(returns_df.columns)

        # 4) Dispatch to the correct multi-asset engine
        if chosen_strategy in {"total_return", "basic"}:
            result = _run_multi_asset_sleeve_strategy(
                returns_df=returns_df,
                weights_aligned=weights_aligned,
                initial_wealth=initial_wealth,
                strategy_label=chosen_strategy,
            )
        elif chosen_strategy == "accumulated":
            metadata["Yield Basis"] = yield_basis
            if cashflows_df_aligned is None:
                raise ValueError("cashflows_df must be provided for multi-asset accumulated strategy.")
            # Reset each column in cashflows_df to zero at start of period
            cashflows_df_aligned = cashflows_df_aligned.copy()
            if not cashflows_df_aligned.empty:
                start_vals = cashflows_df_aligned.iloc[0]
                cashflows_df_aligned = cashflows_df_aligned.subtract(start_vals, axis=1)
            result = _run_multi_asset_accumulated_strategy(
                returns_df=returns_df,
                cashflows_df=cashflows_df_aligned,
                weights_aligned=weights_aligned,
                initial_wealth=initial_wealth,
                strategy_label="accumulated",
                yield_basis=yield_basis,
            )

        # Merge/overwrite with unified metadata (keep engine-provided fields)
        result["Metadata"] = {**result.get("Metadata", {}), **metadata}

        # 5) Real wealth via centralized helper
        if real_returns:
            # Use DataFrame's CPI column if present, else cpi_series_aligned
            cpi_used = None
            if isinstance(returns_df, pd.DataFrame) and "CPI" in returns_df.columns:
                cpi_used = returns_df["CPI"].reindex(result["Wealth Path"].index)
            else:
                cpi_used = cpi_series_aligned
            real_wealth_tuple = compute_real_wealth_path(
                nominal_wealth=result["Wealth Path"],
                cpi_series=cpi_used,
                real_base=real_base,
                strategy=chosen_strategy,
                asset_type="multi_asset",
            )
            real_wealth, base_date, cpi_source = real_wealth_tuple if isinstance(real_wealth_tuple, tuple) else (real_wealth_tuple, None, None)
            # Annotate with base label for clarity in plots
            if isinstance(real_base, str) and real_base == "start":
                base_date = real_wealth.index[0]
            elif isinstance(real_base, str) and real_base == "end":
                base_date = real_wealth.index[-1]
            else:
                try:
                    base_date = pd.to_datetime(real_base)
                except Exception:
                    base_date = real_wealth.index[0]

            real_wealth.name = f"Real Wealth ($ {base_date.strftime('%Y-%m')} base)"
            result["Real Wealth Path"] = real_wealth

            cpi_source = "DataFrame Column" if (isinstance(returns_df, pd.DataFrame) and "CPI" in returns_df.columns) else "External Series"
            result["Metadata"].setdefault("Real Returns", {}).update(
                {
                    "Base Period": real_base,
                    "Base Date": base_date.strftime("%Y-%m"),
                    "CPI Source": cpi_source,
                }
            )

        # 6) Optional: drop heavy weight history if not requested
        if not track_weights:
            result.pop("Weights", None)

        
        if return_summary:
            
            # 1) Build time-series panel (TS): nominal return, wealth, plus layers (real wealth/return, yields if any)
            wealth = result["Wealth Path"]
            nominal_ret = wealth.pct_change().fillna(0.0)

            layers = compute_summary_layers_multi(
                result_dict=result,
                cpi_used=cpi_series_aligned,
                real_returns=real_returns,
                real_base=real_base,
            )

            ts_dict = {
                "Monthly Return": nominal_ret,
                "Nominal Wealth ($)": wealth,
                **layers,
            }
            result["Summary TS"] = pd.DataFrame({k: v for k, v in ts_dict.items() if v is not None})

            # 2) Aggregated metrics table (use your portfolio stats function)
            #    NOTE: summary_stats expects a DataFrame of returns (columns = assets).
            
            port_label = asset_label or "Portfolio"
            result["Summary"] = summary_stats(
                nominal_ret.to_frame(name=port_label),
                riskfree_rate=riskfree_rate,
                rf_series=rf_series,
                periods_per_year=periods_per_year,
                var_alpha=var_alpha
            )

            # Optional: also include a real-terms metrics table when available
            if real_returns and "Real Monthly Return" in layers:
                result["Summary (Real)"] = summary_stats(
                    layers["Real Monthly Return"].to_frame(name=f"{port_label} (Real)"),
                    riskfree_rate=riskfree_rate,
                    rf_series=rf_series,
                    periods_per_year=periods_per_year,
                    var_alpha=var_alpha
                )
                
        return result

    # ======================================================================
    #                           SINGLE-ASSET BRANCH
    # ======================================================================
    # 1) Validate & align single-asset input (handles CPI slicing if provided)
    df = validate_and_align_single_asset_input(
        df,
        asset_type=chosen_asset_type,
        start_date=start_date,
        end_date=end_date,
        real_returns=real_returns,
        cpi_series=cpi_series,
        main_return_candidates=["Total Monthly Return", "Price Monthly Return", "Principal Monthly Return"],
    )

    result = {}

    # 2) Detect asset type & strategy (unless fully provided), extract return series
    if isinstance(df, pd.Series):
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("Series index must be a DatetimeIndex")
        rets = df.copy()
        detected_strategy = "basic"  # raw returns => basic
        detected_asset_type = chosen_asset_type or "equity"
    else:
        detected_asset_type = chosen_asset_type or detect_asset_type(df)
        detected_strategy = detect_return_strategy(df) if strategy is None else strategy 

        is_valid, missing = validate_single_asset_columns(df, detected_strategy, detected_asset_type)
        if not is_valid:
            # Graceful fallback if single-column + basic naming requirement is met
            if isinstance(df, pd.DataFrame) and df.shape[1] == 1:
                required_basic = set(STRATEGY_COLUMNS[detected_asset_type]["basic"]["required"])
                col_name = df.columns[0]
                if col_name not in required_basic:
                    raise ValueError(
                        f"Single-column DataFrame must have column name matching required for 'basic' strategy: {required_basic}. "
                        f"Found: '{col_name}'"
                    )
                rets = df.iloc[:, 0].copy()
                detected_strategy = "basic"
            else:
                raise ValueError(f"Missing required columns for {detected_strategy} strategy: {missing}")
        else:
            rets = extract_return_series(df, strategy=detected_strategy, real_returns=False)

    # 3) Wealth path by strategy (delegate to specialized routines)
    if detected_strategy == "total_return":
        wealth = _calculate_wealth_path(rets, initial_wealth=initial_wealth, include_anchor=False)
        wealth.name = f"Wealth (${initial_wealth:,.0f})"
        result["Wealth Path"] = wealth

    elif detected_strategy == "accumulated":
        

        acc_result = _run_single_asset_accumulated_strategy(
            df=df, initial_wealth=initial_wealth, asset_type=detected_asset_type, yield_basis=yield_basis
        )
       
        result.update(acc_result)
        wealth = acc_result["Wealth Path"]
        principal_path = acc_result.get("Principal Path")
        acc_cashflow = acc_result.get("Accumulated Cashflow")

    elif detected_strategy == "basic":
        if detected_asset_type == "cash":
            wealth = pd.Series(initial_wealth, index=df.index, name=f"Wealth (${initial_wealth:,.0f})")
        else:
            wealth = _calculate_wealth_path(rets, initial_wealth=initial_wealth, include_anchor=False)
            wealth.name = f"Wealth (${initial_wealth:,.0f})"
        result["Wealth Path"] = wealth

    else:
        raise ValueError("Unsupported strategy: {detected_strategy}. Must be one of: total_return, accumulated, basic")

    # 4) Real wealth via centralized helper
    if real_returns:
        if cpi_series is not None:
            cpi_used = cpi_series.reindex(wealth.index)
        elif isinstance(df, pd.DataFrame) and "CPI" in df.columns:
            cpi_used = df["CPI"].loc[wealth.index]
        else:
            cpi_used = None

        real_wealth_tuple = compute_real_wealth_path(
            nominal_wealth=wealth,
            cpi_series=cpi_used,
            real_base=real_base,
            # The helper supports accumulated by deflating principal & accumulated parts if provided.
            principal_path=principal_path if detected_strategy == "accumulated" else None,
            accumulated_component=acc_cashflow if detected_strategy == "accumulated" else None,
            strategy=detected_strategy,
            asset_type=detected_asset_type,
        )

        real_wealth, base_date, cpi_source = real_wealth_tuple if isinstance(real_wealth_tuple, tuple) else (real_wealth_tuple, None, None)

        # Label with the chosen base for plotting clarity
        if isinstance(real_base, str) and real_base == "start":
            base_date = wealth.index[0]
        elif isinstance(real_base, str) and real_base == "end":
            base_date = wealth.index[-1]
        else:
            try:
                base_date = pd.to_datetime(real_base)
            except Exception:
                base_date = wealth.index[0]

        real_wealth.name = f"Real Wealth ($ {base_date.strftime('%Y-%m')} base)"
        result["Real Wealth Path"] = real_wealth

    # 5) Optional summary block (kept lightweight; relies on your existing summary helper)
    if return_summary:
        summary_dict = {
            "Monthly Return": rets,
            "Nominal Wealth ($)": wealth,
        }
        if "Real Wealth Path" in result:
            summary_dict["Real Wealth ($)"] = result["Real Wealth Path"]

        
        summary_dict.update(
                compute_summary_layers_single(
                    wealth=wealth,
                    rets=rets,
                    real_returns=real_returns,
                    real_base=real_base,
                    cpi_used=locals().get("cpi_used"),
                    strategy=detected_strategy,
                    asset_type=detected_asset_type,
                    principal_path=locals().get("principal_path"),
                    acc_cashflow=locals().get("acc_cashflow"),
                )
            )
        
        
        if detected_strategy == "accumulated":
            # Period cashflow for yields, etc.
            period_cashflow = acc_cashflow.diff().fillna(0.0) if acc_cashflow is not None else None

            if detected_asset_type == "equity":
                summary_dict["Price Return"] = df.get("Price Monthly Return")
                if period_cashflow is not None and principal_path is not None:
                    summary_dict["Nominal Dividend Yield"] = period_cashflow / principal_path
            elif detected_asset_type == "fixed_income":
                summary_dict["Principal Return"] = df.get("Principal Monthly Return")
                if period_cashflow is not None and principal_path is not None:
                    summary_dict["Nominal Coupon Yield"] = period_cashflow / principal_path
            else:  # cash
                if period_cashflow is not None:
                    summary_dict["Nominal Interest Rate"] = period_cashflow / initial_wealth

        
        
        
        summary_df = pd.DataFrame({k: v for k, v in summary_dict.items() if v is not None})

        result["Summary"] = single_asset_backtest_summary(
            summary_df,
            asset_label=asset_label,
            return_col="Monthly Return",
            wealth_col="Nominal Wealth ($)",
            start_date=start_date,
            end_date=end_date,
            riskfree_rate=riskfree_rate,
            rf_series=rf_series,
            periods_per_year=periods_per_year,
        )

    # 6) Enhanced metadata (single-asset) via universal builder
    metadata = build_universal_metadata(
        asset_type=detected_asset_type,
        strategy=detected_strategy,
        asset_label=asset_label,
        df=df if isinstance(df, pd.DataFrame) else None,
        rets=rets,
        initial_wealth=initial_wealth,
        real_returns=real_returns,
        real_base=real_base,
        return_summary=return_summary,
        cpi_series=cpi_series,
        cpi_used=(cpi_used if real_returns else None) if "cpi_used" in locals() else None,
        start_date=start_date,
        end_date=end_date,
        periods_per_year=periods_per_year
    )

    if detected_strategy == "accumulated":
        # Optional: Strategy details to help dashboards
        metadata.setdefault("Strategy Details", {})
        metadata["Strategy Details"].update(
            {
                "Principal/Price Path": "Variable" if detected_asset_type in ("equity", "fixed_income") else "Constant",
                "Payment Type": {"equity": "Dividends", "fixed_income": "Coupons", "cash": "Interest"}[detected_asset_type],
            }
        )

    # Real returns metadata annotation (source & base) for single-asset
    if real_returns:
        cpi_source = (
            "External Series"
            if cpi_series is not None
            else "DataFrame Column" if isinstance(df, pd.DataFrame) and "CPI" in df.columns else None
        )
        metadata.setdefault("Real Returns", {}).update(
            {
                "Base Period": real_base,
                "Base Date": (wealth.index[0] if real_base == "start" else wealth.index[-1]).strftime("%Y-%m")
                if isinstance(real_base, str)
                else pd.to_datetime(real_base).strftime("%Y-%m"),
                "CPI Source": cpi_source,
            }
        )

    result["Metadata"] = metadata

    return result
    
