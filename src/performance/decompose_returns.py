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
   - Behaviour: rebases opening valuations on request, performs numeric sanity
     checks and returns time-series suitable for plotting.

2) decompose_dividend_compounding (scalable, preferred going forward)
   - Purpose: more flexible, input-normalizing decomposition that accepts a
     single wealth DataFrame and auto-detects
     the appropriate columns (total-return, price-only, accumulated).
   - Returns a richer dict: cols mapping, per-timestamp series, finals,
     and a summary DataFrame. Includes lightweight consistency checks and
     human-friendly printing when verbose=True.
   - Use case: standardized pipelines, batch processing, API-driven dashboards.

Input contract (summary)
  - Supply finite wealth paths on identical chronological dates.
  - Pass initial_wealth for earned periods. Otherwise the first common level
    is the opening valuation. Use normalize_start only for rebasing valuations.
  - Explicit column_map entries identify wealth levels on the requested basis.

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

import re
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional


def _wealth_columns(df, real, mapping):
    """Resolve one complete set of wealth levels, never a return, index or cash ledger."""
    aliases = {
        "tr": {"tr", "total", "total return", "with dividends", "dividends reinvested"},
        "po": {"po", "price only", "price only no dividends", "principal only", "basic"},
        "acc": {"acc", "accum", "accumulated", "accumulated dividends", "price div",
                "principal cpn", "principal int"},
    }
    if not df.columns.is_unique or mapping.keys() - aliases.keys():
        raise ValueError("Expected unique wealth columns and tr, po, acc mapping keys")
    selected = {}
    for key, names in aliases.items():
        if key in mapping:
            candidates = [mapping[key]]
        else:
            candidates = []
            for col in df:
                name = re.sub(r"[^a-z0-9]+", " ", str(col).lower()).strip()
                if ("real" in name.split()) != real:
                    continue
                if "$" in str(col) and "wealth" not in name:
                    continue
                label = " ".join(word for word in name.split() if word not in {"nominal", "real", "wealth"})
                if label in names or (key == "po" and label == "price" and "wealth" in name):
                    candidates.append(col)
        if len(candidates) != 1 or candidates[0] not in df:
            raise ValueError(f"Missing or ambiguous {key} wealth. Supply column_map.")
        col = candidates[0]
        tokens = set(re.findall(r"[a-z]+", str(col).lower()))
        if "index" in tokens or "rate" in tokens or "monthly" in tokens:
            raise ValueError("Supply wealth levels, not an index, rate or return")
        if ("real" in tokens and not real) or ("nominal" in tokens and real):
            raise ValueError("Inconsistent purchasing-power basis")
        selected[key] = col
    if len(set(selected.values())) != 3:
        raise ValueError("Supply three distinct wealth columns")
    return selected


def decompose_wealth_components(wealth_total_df,
                                wealth_price_only_df,
                                wealth_accum_df,
                                column='Nominal Wealth ($)',
                                normalize_start=False,
                                tol=1e-8, *, initial_wealth=None):
    """Decompose final total-return wealth into price, cash dividends, IOI and produce time-series components.

    Returns dict: {'scalars','components_df','percent_df','checks'}
    """
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("Tolerance must be finite and nonnegative")
    if any(not frame.columns.is_unique or column not in frame
           for frame in (wealth_total_df, wealth_price_only_df, wealth_accum_df)):
        raise ValueError("Expected a unique wealth column in each table")
    total = wealth_total_df[column].astype(float).copy()
    po = wealth_price_only_df[column].astype(float).copy()
    acc = wealth_accum_df[column].astype(float).copy()

    # Align indexes
    # A common first valuation can supply W0. Earned periods need explicit capital.
    idx = total.index
    if (not isinstance(idx, pd.DatetimeIndex) or idx.empty or idx.hasnans
            or not idx.is_unique or not idx.is_monotonic_increasing):
        raise ValueError("Expected unique chronological wealth dates")
    for series in (total, po, acc):
        if not isinstance(series, pd.Series) or not idx.equals(series.index):
            raise ValueError("All three paths must cover identical dates")
        if not np.isfinite(series).all():
            raise ValueError("Incomplete wealth path")
    W0 = float(total.iloc[0] if initial_wealth is None else initial_wealth)
    if not np.isfinite(W0) or W0 <= 0:
        raise ValueError("Opening capital must be positive and finite")
    if normalize_start:
        if initial_wealth is not None or min(po.iloc[0], acc.iloc[0]) <= 0:
            raise ValueError("Normalize only positive opening valuations without explicit capital")
        po = po * (W0 / po.iloc[0])
        acc = acc * (W0 / acc.iloc[0])
    elif initial_wealth is None and not np.allclose([po.iloc[0], acc.iloc[0]], W0, atol=tol, rtol=0):
        raise ValueError("Unequal starting levels require explicit initial_wealth")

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

    final_TR_nonzero = final_TR if abs(final_TR) > tol else np.nan
    gain = final_TR - W0
    gain_denom = gain if abs(gain) > tol else np.nan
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
    total_nonzero = total.where(total.abs() > tol)
    percent_df = components_df.divide(total_nonzero, axis=0) * 100.0
    if not checks["components_match_total"]:
        raise ValueError("Components do not reconstruct total wealth")

    return {'scalars': scalars, 'components_df': components_df, 'percent_df': percent_df, 'checks': checks}



def decompose_dividend_compounding(
    wealth_df: pd.DataFrame,
    prefer_real: bool = False,
    column_map: Optional[Dict[str,str]] = None,
    verbose: bool = True, *, initial_wealth=None, normalize_start=False, tol=1e-8
) -> Dict[str, Any]:
    """
    Decompose total-return wealth into: price-only, dividend principal (accumulated cash),
    and interest-on-interest (the compounding benefit of reinvested dividends).

    Inputs:
      - wealth_df: DataFrame containing precomputed wealth series (monthly) from backtests.
                   It must include the three strategy wealth columns (or their real variants).
      - prefer_real: if True, require a complete set of real wealth columns.
      - column_map: optional explicit mapping {'tr':col, 'po':col, 'acc':col} to override auto-detection.
      - verbose: print a compact summary table when True.

    Returns:
      dict with keys:
        - 'cols': mapping used,
        - 'series': dict of time-series (W0, price_ts, principal_ts, interest_ts, tr_ts, acc_ts, po_ts),
        - 'finals': dict of final numeric components,
        - 'summary_df': pandas.DataFrame with numeric breakdown and percentages.
    """
    cols = _wealth_columns(wealth_df, prefer_real, column_map or {})
    frames = [wealth_df[[cols[key]]].set_axis(["wealth"], axis=1) for key in ("tr", "po", "acc")]
    result = decompose_wealth_components(
        *frames, column="wealth", initial_wealth=initial_wealth,
        normalize_start=normalize_start, tol=tol
    )
    values = result["scalars"]
    W0, final_TR = values["W0"], values["final_TR"]
    comp = result["components_df"]
    finals = {key: value for key, value in values.items() if not key.startswith("pct_")}
    finals["dividend_principal"] = finals.pop("cash_pile_ACC")
    rows = [
        (label, values[key], values[f"pct_{part}_of_TR"], values[f"pct_{part}_of_gain"])
        for label, key, part in (
            ("Price (PO - W0)", "price_gain", "price"),
            ("Dividend principal (ACC - PO)", "cash_pile_ACC", "cash"),
            ("Interest-on-interest (reinv.)", "interest_on_interest", "interest"),
        )
    ]
    summary_df = pd.DataFrame(rows, columns=[
        "Component", "Amount ($)", "% of final TR", "% of total gain"
    ]).set_index("Component")
    ts_consistent = result["checks"]["components_match_total"]
    results = {
        "cols": cols, "finals": finals, "summary_df": summary_df,
        "series": {
            "W0": W0, "tr_ts": comp.sum(axis=1), "po_ts": W0 + comp["Price"],
            "acc_ts": W0 + comp["Price"] + comp["Dividends (Cash)"],
            "price_ts": comp["Price"], "principal_ts": comp["Dividends (Cash)"],
            "interest_ts": comp["Interest-on-Interest"], "ts_consistent": ts_consistent,
        },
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