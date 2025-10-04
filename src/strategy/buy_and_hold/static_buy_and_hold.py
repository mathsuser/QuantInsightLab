"""
Module: static_buy_and_hold.py
Purpose: Unified static buy-and-hold backtest engine for single or multi-asset cases.

This module implements `run_static_backtest_v1`, a non-breaking, conservative buy-and-hold engine
that supports single-asset and multi-asset workflows. It produces a legacy-style result `dict`
by default but offers an opt-in return of the canonical `BnHVecResult` dataclass via the
`return_result_dataclass` flag. When enabled, the engine attempts a safe conversion using
`BnHVecResult.from_legacy_dict` and falls back to the legacy `dict` on adapter failure.

Key behaviors worth noting:
- CPI and RF alignment are conservative: the engine prefers exact matches, performs minimal
    anchor-only imputation, and records diagnostic metadata when fallbacks are used.
- Multi-asset alignment uses `_infer_frequency_v1` and `validate_and_align_multi_asset_inputs_v1`
    to pick resampling and imputation strategies with provenance.

Dependencies:
        - pandas, numpy
        - src.performance.statistics (summary computation)
        - src.strategy.metadata_utils (metadata builder)
        - src.strategy.buy_and_hold.bnh_result (BnHVecResult adapter)

Author: Fatima Ezzahra Jabiri
Created: 2025-06-04
Updated: 2025-09-19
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
    validate_and_align_multi_asset_inputs_v2,
    _compute_yields,
    compute_real_wealth_path,
    detect_return_strategy,
    detect_asset_type,
    validate_single_asset_columns,
    extract_return_series,
    _calculate_wealth_path,
    compute_summary_layers_single,
    compute_summary_layers_multi,
    _infer_frequency_v1
)
# Strategy column requirements mapping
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
    yield_basis="sleeve", 
    unit="per share"    # "per share" or "per portfolio"
):
    """
    Multi-asset buy-and-hold with accumulated cashflows:
    - Build principal sleeve per asset from price/principal returns.
    - Build cumulative cashflow ledger per asset from period cashflows.
    - Asset wealth = principal_sleeve + cumulative_cashflow.
    - Portfolio wealth = sum of asset wealth sleeves.
    - Contributions use effective returns from asset wealth sleeves.
    - unit: indicates whether cashflows_df contains per-share/unit cashflows ("per share") or
        per-portfolio cashflows ("per portfolio").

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
    
    if unit == "per portfolio":
        # cashflows_df is already in portfolio currency; use directly
        A_df = cashflows_df.cumsum()
    elif unit == "per share":

        # Safer rescaling: convert per-unit (per-share) cashflows into portfolio currency
        # by inferring implied units from the principal sleeve initial level.
        #  - For each asset, compute alloc_currency = weight * initial_wealth
        #  - implied_units = alloc_currency / principal_df[col].iloc[0] when available
        #  - scaled cashflow = per_share_cashflow * implied_units
        cf = cashflows_df.copy()
        scaled_parts = {}
        for col in returns_df.columns:
            alloc_currency = float(weights_aligned[col]) * float(initial_wealth)
            init_principal = None
            try:
                init_principal = principal_df[col].iloc[0]
            except Exception:
                init_principal = None

            implied_units = None
            if init_principal is not None:
                try:
                    if init_principal != 0 and not pd.isna(init_principal):
                        implied_units = alloc_currency / float(init_principal)
                except Exception:
                    implied_units = None

            if implied_units and not pd.isna(implied_units) and implied_units != 0:
                scaled_parts[col] = (cf[col].fillna(0.0) * implied_units).rename(col)
            else:
                # fallback: assume caller provided cashflows already in portfolio currency
                scaled_parts[col] = cf[col].fillna(0.0).rename(col)

        cashflows_df = pd.DataFrame(scaled_parts)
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

#=== The backtester engine (V1) === (TEST COMPLETED)
def run_static_backtest_v1(
    df,
    weights=None,
    isreturn_toal: bool = False,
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
    cpi_resample_method: str = 'native',
    allow_cpi_impute: bool = True,
    cashflows_df=None,
    cashflows_cumulative: bool = False,
    unit: str = "per share",  # "per share" or "per portfolio"
    yield_basis: str = "sleeve",
    rf_allow_impute: bool = False,
    rf_impute_method: str = 'log_interp',
    rf_series: Optional[pd.Series] = None,
    riskfree_rate: float = 0.03,
    periods_per_year: int = 12,
    var_alpha: float = 0.05,
    return_result_dataclass: bool = False,
):
    """
    Unified static buy-and-hold backtest engine (v1).

    Key improvements vs legacy run_static_backtest in `run_static_backtest.py`:
    - Everything remains the same
    - Only the following changes: the code when is_multi_asset is True
        - Add `isreturn_total` input variable (bool, default False) so the user indicates whether the returns DataFrame contains total returns or price-only returns
        - Add a helper `validate_and_align_multi_asset_inputs_v1` similar to the legacy helper but which uses `_infer_frequency` and validates/resamples according to the inferred frequency.
        - Handles `pd.Series` input more gracefully (coerced internally to a single-column `DataFrame` for validation) and supports presence/absence of `cashflows_df` for single-column cases.
        - Current limitations: 
                - cashflow_df must have similar nomenclature as returns_df
                - returns_df should contain tickers returns only (no CPI/rf columns)

        Notes on `cashflows_cumulative`:
        - If `cashflows_cumulative=True`, the function will convert caller-provided
            cumulative/level cashflow series into per-period deltas (ΔCF_t) before
            passing them to the accumulated engine. The accumulated engine itself
                    allow_cpi_impute=cpi_allow_impute,
            performs a single cumsum to build cumulative income levels, so passing
            cumulative inputs without setting `cashflows_cumulative=True` will result
            in double-cumsum and incorrect income levels.

    Backwards-compatible alias:
    - The parameter `isreturn_toal` is misspelled; a local alias `is_return_total`
        is provided inside the function for clarity. Consider renaming externally
        in a future breaking change.

    For detailed input-data expectations (returns DataFrame, cashflows format,
    CPI alignment and imputation policies, and weights conventions) see the
    project README: `README.md` (root of repository) which documents the
    canonical input contract and examples.
    """
    import warnings
    import pandas as pd

    # Normalize user-provided strings early
    chosen_strategy = strategy.strip().lower() if strategy else "total_return"
    chosen_asset_type = asset_type.strip().lower() if asset_type else None
    # Backwards-compatible alias for misspelled arg
    is_return_total = isreturn_toal

    _original_was_series = isinstance(df, pd.Series)
    _is_single_col_df = isinstance(df, pd.DataFrame) and len(df.columns) == 1


    # Normalize Series to DataFrame for validation convenience
    if _original_was_series:
        df = df.to_frame(name=df.name or "Asset")
    
    # Routing
    if weights is None:
        if _original_was_series or _is_single_col_df:
            # create implicit single-asset weights so the multi-asset branch can run
            is_multi_asset = True
            weights = pd.Series([1.0], index=df.columns)
        else:
            is_multi_asset = False
            # Single-asset branch will validate columns & infer strategy/asset_type
    else:
        # Accept scalar / 1-element weights too: coerce into a Series aligned to df.columns
        is_multi_asset = True
        # (later alignment function should validate/coerce weights)


    # ======================================================================
    #                           MULTI-ASSET BRANCH
    # ======================================================================
    if is_multi_asset:
        # 1) Validate & align inputs (dates, index, NaNs, column order)
        # Attempt to align inputs; if RF alignment fails due to disjoint indexes
        # or imputation being disabled, fall back to running the helper without
        # the rf_series so we still produce a result and use the scalar
        # `riskfree_rate` for summaries.

        # Also if attempt to align CPI fails due to disjoint indexes and or 
        # imputation being disabled, fallback to running the helper without
        # the cpi_series so we still produce a result without real returns.
        # The aligned cpi_series will be None in this case and recorded in metadata.
        # Try full alignment first; if it fails, attempt progressive fallbacks in this order:
        # 1) retry without rf_series (use scalar riskfree_rate for summaries)
        # 2) retry without cpi_series (disable real_returns)
        # 3) retry without both rf_series and cpi_series (disable real_returns)
        try:
            returns_df, weights_aligned, cashflows_df_aligned, cpi_series_aligned, rf_series_aligned, diagnostics = (
                validate_and_align_multi_asset_inputs_v2(
                    returns_df=df,
                    weights=weights,
                    cashflows_df=cashflows_df,
                    cpi_series=cpi_series,
                    cpi_resample_method=cpi_resample_method,
                    allow_cpi_impute=allow_cpi_impute,
                    start_date=start_date,
                    end_date=end_date,
                    rf_series=rf_series,
                    rf_allow_impute=rf_allow_impute,
                    rf_impute_method=rf_impute_method,
                    return_diagnostics=True,
                )
            )
        except ValueError as e:
            msg = str(e)
            import warnings as _warnings
            # First fallback: if RF alignment or imputation caused the error, drop rf_series and retry
            tried_rf_drop = False
            tried_cpi_drop = False
            if 'rf_series' in msg or 'Failed to align rf_series' in msg or 'imputation' in msg and 'rf' in msg:
                tried_rf_drop = True
                _warnings.warn(f"RF series alignment failed ({e}); proceeding without rf_series and using scalar riskfree_rate={riskfree_rate} for summaries.")
                try:
                    returns_df, weights_aligned, cashflows_df_aligned, cpi_series_aligned, rf_series_aligned, diagnostics = (
                        validate_and_align_multi_asset_inputs_v2(
                            returns_df=df,
                            weights=weights,
                            cashflows_df=cashflows_df,
                            cpi_series=cpi_series,
                            cpi_resample_method=cpi_resample_method,
                            allow_cpi_impute=allow_cpi_impute,
                            start_date=start_date,
                            end_date=end_date,
                            rf_series=None,
                            return_diagnostics=True,
                        )
                    )
                except ValueError as e2:
                    # If RF drop didn't help, fall through to CPI handling below
                    msg = str(e2)

            # Second fallback: if CPI alignment caused the error (or RF-drop attempt failed), drop CPI and disable real_returns
            if ('cpi_series' in msg or 'CPI' in msg or 'Failed to align cpi_series' in msg or 'CPI' in str(e)) and not (locals().get('cpi_series_aligned', None) is not None):
                tried_cpi_drop = True
                _warnings.warn(f"CPI series alignment failed ({e}); proceeding without cpi_series and disabling real returns.")
                cpi_series_aligned = None
                real_returns = False
                try:
                    returns_df, weights_aligned, cashflows_df_aligned, cpi_series_aligned, rf_series_aligned, diagnostics = (
                        validate_and_align_multi_asset_inputs_v2(
                            returns_df=df,
                            weights=weights,
                            cashflows_df=cashflows_df,
                            cpi_series=None,
                            start_date=start_date,
                            end_date=end_date,
                            rf_series=(None if tried_rf_drop else rf_series),
                            rf_allow_impute=rf_allow_impute,
                            rf_impute_method=rf_impute_method,
                            return_diagnostics=True,
                        )
                    )
                except ValueError as e3:
                    msg = str(e3)

            # Third fallback: if both attempted and still failing, try without both inputs as last resort
            if ('rf_series' in msg or 'cpi_series' in msg or 'CPI' in msg or 'imputation' in msg) and not (locals().get('returns_df', None) is not None and locals().get('weights_aligned', None) is not None):
                _warnings.warn(f"Both RF and CPI alignment failed (last error: {msg}); proceeding without rf_series and without cpi_series. Real returns disabled.")
                cpi_series_aligned = None
                real_returns = False
                returns_df, weights_aligned, cashflows_df_aligned, cpi_series_aligned, rf_series_aligned, diagnostics = (
                    validate_and_align_multi_asset_inputs_v2(
                        returns_df=df,
                        weights=weights,
                        cashflows_df=cashflows_df,
                        cpi_series=None,
                        start_date=start_date,
                        end_date=end_date,
                        rf_series=None,
                        return_diagnostics=True,
                    )
                )
            # If none of the fallbacks produced a successful alignment, re-raise the last exception
            if locals().get('returns_df', None) is None or locals().get('weights_aligned', None) is None:
                raise

        # 2) Strategy defaults & warnings
        if chosen_strategy in ("basic", "total_return"):
            # Use the aligned/validated cashflows when emitting warnings so
            # messages reflect the actual inputs used by the engine.
            if cashflows_df_aligned is not None:
                warnings.warn(
                    f"cashflows_df (after alignment) was provided but will be ignored for strategy '{chosen_strategy}'. No income will be included."
                )
            cashflow_like = [
                col for col in returns_df.columns
                if any(key in col for key in ("Accumulated", "Dividend", "Coupon", "Interest"))
            ]
            if cashflow_like:
                warnings.warn(
                    f"Returns DataFrame contains possible cashflow-like columns {cashflow_like}, which will be ignored for '{chosen_strategy}'."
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
        # Record whether we have an aligned risk-free series for provenance
        metadata["RF Series Aligned"] = True if rf_series_aligned is not None else False
        # Merge CPI diagnostics into metadata when available
        try:
            if diagnostics:
                metadata.setdefault('Real Returns', {})
                metadata['Real Returns'].update({
                    'CPI Resampling Method': diagnostics.get('cpi_resampling_method'),
                    'CPI Imputed': diagnostics.get('cpi_imputed'),
                    'CPI Imputed Details': diagnostics.get('cpi_imputed_details'),
                })
        except NameError:
            # diagnostics not present -> skip
            pass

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
                # If caller indicates the provided `cashflows_df` are cumulative/level
                # values, convert them to per-period deltas before passing to the
                # accumulated engine (which itself performs a single cumsum).
                if cashflows_cumulative:
                    cashflows_df_aligned = cashflows_df_aligned.apply(lambda s: s.diff().fillna(s.iloc[0]))
                # Call the accumulated engine with per-period cashflows (converted above if
                # the caller indicated the input was cumulative). The engine itself expects
                # ΔCF_t and will perform a single cumsum internally.
                result = _run_multi_asset_accumulated_strategy(
                    returns_df=returns_df,
                    cashflows_df=cashflows_df_aligned,
                    weights_aligned=weights_aligned,
                    initial_wealth=initial_wealth,
                    strategy_label="accumulated",
                    yield_basis=yield_basis,
                    unit=unit
                )
            # Expose the cashflows_cumulative flag to metadata for provenance
            result.get("Metadata", {}).update({"Cashflows Cumulative Input": bool(cashflows_cumulative)})

        # Merge/overwrite with unified metadata (keep engine-provided fields)
        result["Metadata"] = {**result.get("Metadata", {}), **metadata}
       
        # 5) Real wealth via centralized helper
        if real_returns:
            # Use DataFrame's CPI column if present, else cpi_series_aligned
            cpi_used = None
            if isinstance(returns_df, pd.DataFrame) and "CPI" in returns_df.columns:
                cpi_used = returns_df["CPI"].reindex(result["Wealth Path"].index)
            else:
                # Ensure CPI is aligned to the nominal wealth index to avoid pandas' union-alignment
                # which can create a Real Wealth series with a different index/shape.
                from src.shared.standardize_data import resample_cpi_to_target

                if cpi_series_aligned is None:
                    cpi_used = None
                else:
                    cpi_used = cpi_series_aligned.reindex(result["Wealth Path"].index)

                    # Anchor-aware tolerance: if reindexing created a single leading NaN due to
                    # the engine-introduced anchor (first index is anchor_date), fill that
                    # lone NaN conservatively with the first valid CPI value so real wealth
                    # can be computed. Keep other NaNs fatal.
                    if isinstance(cpi_used, pd.Series) and cpi_used.isnull().any():
                        # Identify NaN positions
                        nan_idx = cpi_used[cpi_used.isnull()].index
                        if len(nan_idx) == 1 and nan_idx[0] == result["Wealth Path"].index[0]:
                            # single leading NaN at anchor -> fill with first valid CPI
                            first_valid = cpi_used[cpi_used.notnull()].iloc[0]
                            cpi_used.iloc[0] = first_valid

            # Guard CPI: if missing or contains NaNs, return NaN real wealth and warn instead of raising.
            if cpi_used is None or (isinstance(cpi_used, pd.Series) and cpi_used.isnull().any()):
                import warnings as _warnings
                _warnings.warn("CPI series could not be aligned to the nominal wealth index or contains NaNs. Real Wealth Path will be set to NaN. Set `cpi_resample_method` and allow imputation to avoid this.")
                # Provide an explicit NaN real wealth series (same index as nominal wealth) to avoid breaking callers.
                nan_real = pd.Series(np.nan, index=result["Wealth Path"].index, name="Real Wealth (NaN CPI)")
                result["Real Wealth Path"] = nan_real
                result["Metadata"].setdefault("Real Returns", {}).update({
                    "Real Wealth Computed": False,
                    "Reason": "CPI missing or contains NaNs after alignment",
                    "CPI Source": None,
                })
            else:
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
                        "Real Wealth Computed": True,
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
            # Use the RF series aligned by the input helper when available

            result["Summary"] = summary_stats(
                nominal_ret.to_frame(name=port_label),
                riskfree_rate=riskfree_rate,
                rf_series=rf_series_aligned if 'rf_series_aligned' in locals() else rf_series,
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
                # Change the key "Final Nominal Wealth" to "Final Real Wealth" for clarity + Remove "Final Real Wealth" if present
                # in the real summary to avoid confusion.
                try:
                    if "Final Real Wealth" in result["Summary (Real)"].columns:
                        result["Summary (Real)"].drop(columns=["Final Real Wealth"], inplace=True)
                    result["Summary (Real)"].rename(columns={"Final Nominal Wealth": "Final Real Wealth"}, inplace=True)
                    
                except Exception:
                    # Defensive: if rename fails for any reason, continue without modification
                    pass
                
        # Optionally return a BnHVecResult dataclass for downstream consumers.
        if return_result_dataclass:
            try:
                return BnHVecResult.from_legacy_dict(result)
            except Exception:
                # Fall back to legacy dict on any adapter failure to avoid breaking callers
                return result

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
    # --- Ensure adapter-friendly returns keys for single-asset outputs ---
    # The dataclass adapter expects a portfolio/returns key (e.g. 'Portfolio Returns'
    # or 'Monthly Return'). Populate both so the adapter can safely convert.
    try:
        if isinstance(rets, pd.Series):
            result["Portfolio Returns"] = rets.rename("Portfolio Return")
            result["Monthly Return"] = rets
    except Exception:
        # Defensive: if rets isn't present or rename fails, continue without modification
        pass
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

    # Optionally return a BnHVecResult dataclass for downstream consumers.
    if return_result_dataclass:
        try:
            return BnHVecResult.from_legacy_dict(result)
        except Exception:
            return result

    return result
    