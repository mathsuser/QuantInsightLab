"""
src.performance.decompose_returns
================================

Numeric helpers to decompose wealth paths into three intuitive components:
  - Price appreciation (price-only wealth)
  - Dividend principal (dividends paid and accumulated as cash)
  - Interest-on-interest (compounding benefit from reinvesting dividends)

This module contains two related implementations:

1) decompose_wealth_components (legacy)
   - Purpose: simple, explicit decomposition that accepts three separate
     DataFrames (total-return, price-only, accumulated) and returns:
       {'scalars','components_df','percent_df','checks'}
   - Use case: notebooks and quick analyses where three aligned series are
     already available as separate DataFrames.
   - Behaviour: normalizes start values (optional), performs numeric sanity
     checks and returns time-series suitable for plotting.

2) decompose_dividend_compounding (scalable, preferred going forward)
   - Purpose: more flexible, input-normalizing decomposition that accepts a
     single wealth DataFrame (or a backtest result dict) and auto-detects
     the appropriate columns (total-return, price-only, accumulated).
   - Returns a richer dict: cols mapping, per-timestamp series, finals,
     and a summary DataFrame. Includes lightweight consistency checks and
     human-friendly printing when verbose=True.
   - Use case: standardized pipelines, batch processing, API-driven dashboards.

Input contract (summary)
  - Time index: monthly-like DateTimeIndex is expected, functions align on
    the intersection of timestamps.
  - Wealth series: absolute wealth (not returns). All three series should
    share a common initial wealth W0 (or normalization will be applied to
    match W0).
  - Column detection: decompose_dividend_compounding tries fuzzy matching
    on common column name tokens; pass `column_map` to override.

Returns (high level)
  - Numeric scalars (W0, final_TR/PO/ACC, component amounts)
  - Time-series components suitable for stacked area / bar plots
  - Percent breakdowns of final TR and of total gain
  - Small 'checks' or 'ts_consistent' flags to aid validation

Enhancements / Roadmap (recommendations)
  - Keep numeric decomposition and validation logic in src/performance (this file).
  - Move plotting/visual helpers (area charts, percent stacks, final bar) to
    src/shared/wealth_decomp.py so visuals are reusable by notebooks and the
    interactive engine.
  - Provide a small adapter `normalize_to_wealth_df(...)` to accept:
      * run_static_backtest result dicts,
      * existing wealth DataFrames, or
      * custom dict-like payloads — and return a standardized wealth_df.
  - Replace callers of decompose_wealth_components in user-facing code with
    decompose_dividend_compounding once the adapter is in place; keep the
    legacy function for backward compatibility for one release.
  - Add unit tests (tests/performance/test_decompose_returns.py) that:
      * validate exact decomposition on synthetic fixtures,
      * check index-alignment and normalization behavior,
      * confirm appropriate error messages for malformed inputs.
  - Document expected column names / example payload in README or module docstring
    so external consumers (notebooks, dashboard widgets) can produce compatible
    inputs without trial-and-error.
  - Add the inflation contributions as a fourth component in a future iteration.  

Backward compatibility policy
  - Mark decompose_wealth_components as "legacy" in docs; do not remove it
    immediately. Plan deprecation (warning) in a minor release after the
    new API is stabilized and callers migrated.

Examples
  - See notebooks/performance/WealthJourney_2025_technical.ipynb for usage examples
    and for code that currently calls the legacy routine. Prefer decompose_dividend_compounding
    for new integrations.


Author: Fatima Ezzahra Jabiri
Created: 2025-09-10
    
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional


def _find_col(df: pd.DataFrame, keywords):
    for k in keywords:
        matches = [c for c in df.columns if k.lower() in c.lower()]
        if matches:
            return matches[0]
    return None

def decompose_wealth_components(wealth_total_df,
                                wealth_price_only_df,
                                wealth_accum_df,
                                column='Nominal Wealth ($)',
                                normalize_start=True,
                                tol=1e-8):
    """Decompose final total-return wealth into price, cash dividends, IOI and produce time-series components.

    Returns dict: {'scalars','components_df','percent_df','checks'}
    """
    total = wealth_total_df[column].astype(float).copy()
    po = wealth_price_only_df[column].astype(float).copy()
    acc = wealth_accum_df[column].astype(float).copy()

    # Align indexes
    idx = total.index.intersection(po.index).intersection(acc.index)
    if len(idx) == 0:
        raise ValueError("No overlapping dates between inputs.")
    total = total.reindex(idx)
    po = po.reindex(idx)
    acc = acc.reindex(idx)

    W0 = float(total.iloc[0])
    if normalize_start:
        if abs(po.iloc[0]) < tol or abs(acc.iloc[0]) < tol:
            raise ValueError("Cannot normalize: PO or ACC initial value zero.")
        po = po * (W0 / float(po.iloc[0]))
        acc = acc * (W0 / float(acc.iloc[0]))

    final_TR = float(total.iloc[-1])
    final_PO = float(po.iloc[-1])
    final_ACC = float(acc.iloc[-1])

    price_gain = final_PO - W0
    div_gain_TR = final_TR - final_PO
    cash_pile_ACC = final_ACC - final_PO
    interest_on_interest = final_TR - final_ACC

    # Sanity checks
    checks = {
        'div_gain_TR_nonnegative': div_gain_TR >= -tol,
        'cash_pile_ACC_nonnegative': cash_pile_ACC >= -tol,
        'TR_decomp_sums': abs((price_gain + div_gain_TR) - (final_TR - W0)) <= 1e-6,
        'ACC_decomp_sums': abs((price_gain + cash_pile_ACC) - (final_ACC - W0)) <= 1e-6
    }
    if not checks['div_gain_TR_nonnegative']:
        raise ValueError("TR dividend contribution negative. Check alignment/normalization.")
    if not checks['cash_pile_ACC_nonnegative']:
        raise ValueError("ACC cash pile negative. Check alignment/normalization.")
    if not checks['TR_decomp_sums']:
        raise ValueError("TR decomposition does not sum to total gain.")
    if not checks['ACC_decomp_sums']:
        raise ValueError("ACC decomposition does not sum to total gain.")

    final_TR_nonzero = max(final_TR, 1e-12)
    gain_denom = max(final_TR - W0, 1e-12)
    scalars = {
        'W0': W0,
        'final_TR': final_TR,
        'final_PO': final_PO,
        'final_ACC': final_ACC,
        'price_gain': price_gain,
        'div_gain_TR': div_gain_TR,
        'cash_pile_ACC': cash_pile_ACC,
        'interest_on_interest': interest_on_interest,
        'pct_price_of_TR': 100.0 * price_gain / final_TR_nonzero,
        'pct_cash_of_TR': 100.0 * cash_pile_ACC / final_TR_nonzero,
        'pct_interest_of_TR': 100.0 * interest_on_interest / final_TR_nonzero,
        'pct_price_of_gain': 100.0 * price_gain / gain_denom,
        'pct_cash_of_gain': 100.0 * cash_pile_ACC / gain_denom,
        'pct_interest_of_gain': 100.0 * interest_on_interest / gain_denom
    }

    # Time-series components
    initial_series = pd.Series(W0, index=total.index, name='Initial')
    price_ts = (po - W0).rename('Price')
    cash_ts = (acc - po).rename('Dividends (Cash)')
    ioi_ts = (total - acc).rename('Interest-on-Interest')

    components_df = pd.concat([initial_series, price_ts, cash_ts, ioi_ts], axis=1)
    # Quick check: component sum should equal total
    checks['components_match_total'] = np.allclose(components_df.sum(axis=1).values, total.values, atol=1e-6, rtol=1e-6)

    # Percent relative to total TR (avoid division by zero)
    total_nonzero = total.replace(0, np.nan)
    percent_df = components_df.divide(total_nonzero, axis=0) * 100.0
    percent_df = percent_df.fillna(0.0)

    return {'scalars': scalars, 'components_df': components_df, 'percent_df': percent_df, 'checks': checks}



def decompose_dividend_compounding(
    wealth_df: pd.DataFrame,
    prefer_real: bool = False,
    column_map: Optional[Dict[str,str]] = None,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Decompose total-return wealth into: price-only, dividend principal (accumulated cash),
    and interest-on-interest (the compounding benefit of reinvested dividends).

    Inputs:
      - wealth_df: DataFrame containing precomputed wealth series (monthly) from backtests.
                   It must include the three strategy wealth columns (or their real variants).
      - prefer_real: if True, prefer CPI-adjusted / 'Real' wealth columns when available.
      - column_map: optional explicit mapping {'tr':col, 'po':col, 'acc':col} to override auto-detection.
      - verbose: print a compact summary table when True.

    Returns:
      dict with keys:
        - 'cols': mapping used,
        - 'series': dict of time-series (W0, price_ts, principal_ts, interest_ts, tr_ts, acc_ts, po_ts),
        - 'finals': dict of final numeric components,
        - 'summary_df': pandas.DataFrame with numeric breakdown and percentages.
    """
    # --- detect columns ---
    if column_map is None:
        column_map = {}
    df = wealth_df.copy()

    # detection keywords (ordered preference)
    TR_KEYS = ['total return', 'total_return', 'total', 'with dividends', 'dividends reinvested']
    PO_KEYS = ['price-only', 'price only', 'price_only', 'price index', 'price']
    ACC_KEYS = ['accumulated', 'accumulated dividends', 'accumulated_dividends', 'accum']

    # prefer real variants if requested
    if prefer_real:
        TR_KEYS = ['real total return', 'real total', 'real total_return'] + TR_KEYS
        PO_KEYS = ['real price-only', 'real price only', 'real price'] + PO_KEYS
        ACC_KEYS = ['real accumulated', 'real accumulated dividends'] + ACC_KEYS

    # allow explicit mapping
    tr_col = column_map.get('tr') or _find_col(df, TR_KEYS)
    po_col = column_map.get('po') or _find_col(df, PO_KEYS)
    acc_col = column_map.get('acc') or _find_col(df, ACC_KEYS)

    # if prefer_real failed, fallback to nominal versions
    if prefer_real and (tr_col is None or po_col is None or acc_col is None):
        # try without "real"
        tr_col = tr_col or _find_col(df, ['total return', 'total_return', 'total', 'with dividends'])
        po_col = po_col or _find_col(df, ['price-only', 'price only', 'price'])
        acc_col = acc_col or _find_col(df, ['accumulated', 'accumulated dividends', 'accum'])

    if tr_col is None or po_col is None or acc_col is None:
        missing = [name for name, col in [('tr',tr_col),('po',po_col),('acc',acc_col)] if col is None]
        raise ValueError(f"Could not auto-detect columns for: {missing}. Provide `column_map` to override.")

    # --- extract series (align index) ---
    tr_ts = df[tr_col].dropna()
    po_ts = df[po_col].reindex(tr_ts.index).dropna()
    acc_ts = df[acc_col].reindex(tr_ts.index).dropna()

    # align on intersection
    idx = tr_ts.index.intersection(po_ts.index).intersection(acc_ts.index)
    tr_ts = tr_ts.loc[idx]
    po_ts = po_ts.loc[idx]
    acc_ts = acc_ts.loc[idx]

    if len(idx) == 0:
        raise ValueError("After alignment the three series have no overlapping timestamps.")

    # initial wealth (first non-null across PO, ACC, TR) - prefer PO
    W0_candidates = []
    for s in (po_ts, acc_ts, tr_ts):
        try:
            W0_candidates.append(float(s.iloc[0]))
        except Exception:
            pass
    if not W0_candidates:
        raise ValueError("Could not determine initial wealth W0 from series.")
    W0 = W0_candidates[0]

    # --- final numbers ---
    final_TR = float(tr_ts.iloc[-1])
    final_PO = float(po_ts.iloc[-1])
    final_ACC = float(acc_ts.iloc[-1])

    price_gain = final_PO - W0
    dividend_principal = final_ACC - final_PO   # cash pile (no compounding)
    interest_on_interest = final_TR - final_ACC  # compounding benefit
    div_gain_TR = final_TR - final_PO           # total dividend contribution in TR

    # sanity checks
    eps = 1e-9
    if dividend_principal < -eps or interest_on_interest < -eps:
        raise ValueError("Negative decomposition component detected - check alignment/normalization.")

    if not np.isclose(div_gain_TR, dividend_principal + interest_on_interest, atol=1e-6):
        raise ValueError("Numeric mismatch: div_gain_TR != dividend_principal + interest_on_interest")

    if not np.isclose(final_TR, W0 + price_gain + dividend_principal + interest_on_interest, atol=1e-6):
        raise ValueError("Final TR decomposition does not sum to final_TR (tolerance exceeded).")

    # --- time-series decomposition (per timestamp) ---
    price_ts = po_ts - W0
    principal_ts = acc_ts - po_ts
    interest_ts = tr_ts - acc_ts

    # quick time-series consistency check (small tolerance)
    if not np.allclose(tr_ts.values, (W0 + price_ts + principal_ts + interest_ts).values, atol=1e-6):
        # do not fail hard; report later
        ts_consistent = False
    else:
        ts_consistent = True

    # --- percentages and summary table ---
    final_TR_safe = max(final_TR, 1e-12)
    total_gain = max(final_TR - W0, 1e-12)

    rows = [
        ("Price (PO - W0)", price_gain, 100*price_gain/final_TR_safe, 100*price_gain/total_gain),
        ("Dividend principal (ACC - PO)", dividend_principal, 100*dividend_principal/final_TR_safe, 100*dividend_principal/total_gain),
        ("Interest-on-interest (reinv.)", interest_on_interest, 100*interest_on_interest/final_TR_safe, 100*interest_on_interest/total_gain),
    ]
    summary_df = pd.DataFrame(rows, columns=["Component","Amount ($)","% of final TR","% of total gain"]).set_index("Component")

    results = {
        "cols": {"tr": tr_col, "po": po_col, "acc": acc_col},
        "series": {
            "W0": W0,
            "tr_ts": tr_ts,
            "po_ts": po_ts,
            "acc_ts": acc_ts,
            "price_ts": price_ts,
            "principal_ts": principal_ts,
            "interest_ts": interest_ts,
            "ts_consistent": ts_consistent
        },
        "finals": {
            "W0": W0,
            "final_TR": final_TR,
            "final_PO": final_PO,
            "final_ACC": final_ACC,
            "price_gain": price_gain,
            "dividend_principal": dividend_principal,
            "interest_on_interest": interest_on_interest,
            "div_gain_TR": div_gain_TR
        },
        "summary_df": summary_df
    }

    if verbose:
        print("Decomposition columns used:", results["cols"])
        print(f"Initial W0: ${W0:,.2f}")
        print(f"Final TR:   ${final_TR:,.2f}")
        print(summary_df.to_string(formatters={
            "Amount ($)": lambda v: f"${v:,.2f}",
            "% of final TR": lambda v: f"{v:6.2f}%",
            "% of total gain": lambda v: f"{v:6.2f}%"
        }))
        if not ts_consistent:
            print("\nWarning: time-series consistency check FAILED (small misalignments or rounding).")

    return results