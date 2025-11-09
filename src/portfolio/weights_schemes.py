

"""
Portfolio Weighting Schemes: Classical Non-Optimization Based Methods

This module provides classical portfolio weighting schemes that do not require optimization solvers.
These methods offer transparent, rule-based alternatives to mean-variance optimization for portfolio construction.

Weighting Methods:
- **Equal Weight (EW)**: Uniform allocation across assets with optional universe filtering
- **Cap Weight**: Market capitalization-based weighting with microcap exclusion
- **EW with Guardrails**: Hybrid equal-weight with cap-weight constraints and filtering
- **Inverse Volatility**: Risk-based weighting proportional to 1/σᵢ
- **Inverse Variance**: Risk-based weighting proportional to 1/σᵢ²
- **Beta Parity**: Factor exposure weighting proportional to 1/βᵢ

Key Features:
- Long-only normalized weights with numerical stability
- Microcap filtering and concentration limits
- Unified dispatcher function for scheme selection
- Robust handling of edge cases and missing data

Usage: Use `get_weights()` dispatcher or call individual weighting functions directly.
"""

import numpy as np
import pandas as pd

# ---- Classical explicit weighting schemes (no optimization) ----

def _normalize_series(s, eps: float = 1e-16) -> pd.Series:
    """
    Long-only normalization: clip negatives to 0, then divide by sum.
    Falls back to equal weights if sum is ~0.
    """
    s = s.copy()
    s = s.clip(lower=0.0)
    total = float(s.sum())
    if total <= eps:
        n = s.shape[0]
        return pd.Series(1.0 / n, index=s.index)
    return s / total

def weight_equal(r: pd.DataFrame, universe_mask: pd.Series | None = None) -> pd.Series:
    """
    Pure equal-weight (EW) across current universe (columns of r).
    If universe_mask (bool Series indexed by columns) is supplied, weights are equal over True names.
    """
    cols = r.columns
    if universe_mask is not None:
        sel = cols[universe_mask.reindex(cols, fill_value=False).values]
    else:
        sel = cols
    n = len(sel)
    w = pd.Series(0.0, index=cols)
    if n == 0:
        return w  # all zero if nothing selected
    w.loc[sel] = 1.0 / n
    return w

def weight_cap(
    r: pd.DataFrame,
    cap_weights: pd.DataFrame,
    rebalance_date: pd.Timestamp | None = None,
    microcap_threshold: float | None = None,
) -> pd.Series:
    """
    Pure cap-weight snapshot at a given rebalance date (default: first date in r).
    - cap_weights: DataFrame indexed by dates, columns = same names as r.
    - microcap_threshold: if set, names with cw < threshold get 0 weight, then renormalize.
    """
    cols = r.columns
    date = rebalance_date if rebalance_date is not None else r.index[0]
    cw = cap_weights.reindex(index=[date], method=None).iloc[0].reindex(cols).fillna(0.0)
    if microcap_threshold is not None and microcap_threshold > 0:
        cw = cw.where(cw >= microcap_threshold, 0.0)
    return _normalize_series(cw)

def weight_ew(
    r: pd.DataFrame,
    cap_weights: pd.DataFrame | None = None,
    max_cw_mult: float | None = None,
    microcap_threshold: float | None = None,
    rebalance_date: pd.Timestamp | None = None,
    **kwargs
) -> pd.Series:
    """
    EW with cap-weight guardrails (your hybrid):
    1) Start from pure EW over current columns (or survivors after microcap filter).
    2) If cap_weights provided:
       - Exclude microcaps (cw < microcap_threshold) -> set to 0, renormalize.
       - Cap EW by cw * max_cw_mult (L∞ tether around cap-weight), renormalize.
    Notes:
      - rebalance_date defaults to first date in r; pass the current date when rolling.
      - cap_weights is expected to be a DF with same columns; missing -> 0.
    """
    cols = r.columns
    ew = weight_equal(r)

    if cap_weights is None:
        return ew

    date = rebalance_date if rebalance_date is not None else r.index[0]
    cw = cap_weights.reindex(index=[date], method=None).iloc[0].reindex(cols).fillna(0.0)

    # Exclude microcaps first
    if microcap_threshold is not None and microcap_threshold > 0:
        keep = cw >= microcap_threshold
        ew.loc[~keep] = 0.0
        ew = _normalize_series(ew)

    # Cap by multiple of cap weight
    if max_cw_mult is not None and max_cw_mult > 0:
        cap_vec = cw * float(max_cw_mult)
        # elementwise min then renormalize
        ew = pd.concat([ew, cap_vec], axis=1).min(axis=1)
        ew = _normalize_series(ew)

    return ew

def weight_inverse_vol(
    r: pd.DataFrame | None = None,
    cov: np.ndarray | pd.DataFrame | None = None,
    min_vol: float = 1e-12
) -> pd.Series:
    """
    Inverse-volatility weights: w_i ∝ 1/σ_i, long-only normalized.
    Provide cov (preferred, aligned to r.columns), or r to estimate cov = r.cov().
    """
    if cov is None:
        if r is None:
            raise ValueError("Provide either cov or r to compute inverse-vol weights.")
        cov = r.cov()
    if isinstance(cov, np.ndarray):
        vols = np.sqrt(np.clip(np.diag(cov), min_vol, None))
        idx = r.columns if r is not None else pd.RangeIndex(len(vols))
        inv_vol = 1.0 / np.maximum(vols, min_vol)
        return _normalize_series(pd.Series(inv_vol, index=idx))
    else:
        vols = np.sqrt(np.clip(np.diag(cov.values), min_vol, None))
        inv_vol = 1.0 / np.maximum(vols, min_vol)
        return _normalize_series(pd.Series(inv_vol, index=cov.columns))

def weight_inverse_variance(
    r: pd.DataFrame | None = None,
    cov: np.ndarray | pd.DataFrame | None = None,
    min_vol: float = 1e-12
) -> pd.Series:
    """
    Inverse-variance weights: w_i ∝ 1/σ_i^2, long-only normalized.
    Provide cov (preferred) or r (we use r.cov()).
    """
    if cov is None:
        if r is None:
            raise ValueError("Provide either cov or r to compute inverse-variance weights.")
        cov = r.cov()
    if isinstance(cov, np.ndarray):
        vols2 = np.clip(np.diag(cov), min_vol**2, None)
        inv_var = 1.0 / vols2
        idx = r.columns if r is not None else pd.RangeIndex(len(inv_var))
        return _normalize_series(pd.Series(inv_var, index=idx))
    else:
        vols2 = np.clip(np.diag(cov.values), min_vol**2, None)
        inv_var = 1.0 / vols2
        return _normalize_series(pd.Series(inv_var, index=cov.columns))

def weight_beta_parity(
    betas: pd.Series | np.ndarray,
    columns: list[str] | pd.Index | None = None,
    min_beta: float = 1e-12
) -> pd.Series:
    """
    Beta-parity (equal Treynor contribution proxy): w_i ∝ 1/β_i, long-only normalized.
    - betas: per-asset beta vs chosen benchmark (same order as columns).
    - clip min_beta to avoid blow-ups; negatives get clipped to 0 (no shorting).
    """
    if isinstance(betas, pd.Series):
        inv_beta = 1.0 / np.clip(betas.values, min_beta, None)
        w = pd.Series(inv_beta, index=betas.index)
    else:
        if columns is None:
            columns = pd.RangeIndex(len(betas))
        inv_beta = 1.0 / np.clip(np.asarray(betas, dtype=float), min_beta, None)
        w = pd.Series(inv_beta, index=columns)
    return _normalize_series(w)

# --- Dispatcher for classical schemes ---
def get_weights(
    name: str,
    r: pd.DataFrame = None,
    cov: np.ndarray | pd.DataFrame = None,
    cap_weights: pd.DataFrame = None,
    betas: pd.Series | np.ndarray = None,
    **kwargs
) -> pd.Series:
    """
    Unified entry point for classical schemes. Returns a pandas Series.
    name in {'equal','cap','inv_vol','inv_var','beta_parity'}.
    - For explicit schemes, supply required inputs (cap_weights, betas).
    - For implicit schemes, supply cov and/or r.
    """
    name = name.lower()
    if name == 'equal':
        if r is None:
            raise ValueError("Provide 'r' DataFrame for equal weight.")
        return weight_equal(r, **kwargs)
    if name == 'cap':
        if r is None or cap_weights is None:
            raise ValueError("Provide 'r' and 'cap_weights' for cap weight.")
        return weight_cap(r, cap_weights, **kwargs)
    if name == 'inv_vol':
        return weight_inverse_vol(r=r, cov=cov, **kwargs)
    if name == 'inv_var':
        return weight_inverse_variance(r=r, cov=cov, **kwargs)
    if name == 'beta_parity':
        if betas is None:
            raise ValueError("Provide 'betas' for beta parity weight.")
        return weight_beta_parity(betas, **kwargs)
    raise ValueError(f"Unknown scheme '{name}'.")
