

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
    """
    if not s.index.is_unique or not np.isfinite(s).all():
        raise ValueError("Weights must be finite and uniquely labelled")
    s = s.clip(lower=0.0)
    if s.sum() <= eps:
        raise ValueError("No eligible assets")
    return s / s.sum()


def _capitalisation(r, cap_weights, rebalance_date, threshold):
    # A target for the next month can use the last completed training observation.
    cutoff = r.index[-1] if rebalance_date is None else rebalance_date
    if cutoff > r.index[-1] or not cap_weights.index.is_unique or not cap_weights.columns.is_unique:
        raise ValueError("Require unique capitalisation observations available by training end")
    if cutoff not in cap_weights.index:
        raise ValueError("Missing capitalisation date")
    cw = cap_weights.loc[cutoff].reindex(r.columns)
    if not np.isfinite(cw).all() or (cw < 0).any() or cw.sum() <= 0:
        raise ValueError("Invalid or missing capitalisation weights")
    if threshold is not None:
        if not 0 <= threshold <= 1:
            raise ValueError("Invalid microcap threshold")
        cw = cw.where(cw >= threshold, 0.)
    if cw.sum() <= 0:
        raise ValueError("No eligible assets")
    return cw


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
    Pure cap-weight snapshot at the last completed date unless explicitly supplied.
    """
    return _normalize_series(_capitalisation(r, cap_weights, rebalance_date, microcap_threshold))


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
    2) Redistribute only among names with room under the cap multiple.
    """
    if cap_weights is None:
        if max_cw_mult is not None or microcap_threshold is not None:
            raise ValueError("Capitalisation constraints require cap weights")
        return weight_equal(r)
    cw = _capitalisation(r, cap_weights, rebalance_date, microcap_threshold)
    if max_cw_mult is None:
        return weight_equal(r, cw > 0)
    if not np.isfinite(max_cw_mult) or max_cw_mult <= 0:
        raise ValueError("Expected a positive cap multiple")
    limits = cw * max_cw_mult
    if limits.sum() < 1 - 1e-12:
        raise ValueError("Infeasible capitalisation bounds")
    weights = pd.Series(0., index=r.columns)
    free = limits > 0
    while free.any():
        share = (1 - weights.sum()) / free.sum()
        bound = free & (limits < share)
        if not bound.any():
            weights.loc[free] = share
            break
        weights.loc[bound] = limits[bound]
        free &= ~bound
    return weights


def _risk_diagonal(r, cov, min_vol):
    if not np.isfinite(min_vol) or min_vol <= 0:
        raise ValueError("Expected a positive volatility floor")
    if cov is None:
        if r is None:
            raise ValueError("Provide returns or covariance")
        cov = r.cov()
    if isinstance(cov, pd.DataFrame):
        assets = cov.columns if r is None else r.columns
        if (not cov.index.is_unique or not cov.columns.is_unique
                or set(cov.index) != set(assets) or set(cov.columns) != set(assets)):
            raise ValueError("Covariance labels must match assets")
        cov = cov.loc[assets, assets].to_numpy()
    else:
        assets = r.columns if r is not None else pd.RangeIndex(len(cov))
    if (cov.shape != (len(assets), len(assets)) or not np.isfinite(cov).all()
            or (np.diag(cov) < 0).any()):
        raise ValueError("Expected finite covariance with nonnegative variances")
    return pd.Series(np.maximum(np.diag(cov), min_vol**2), index=assets)


def weight_inverse_vol(r=None, cov=None, min_vol=1e-12) -> pd.Series:
    """Weights proportional to inverse volatility, using the supplied covariance if available."""
    return _normalize_series(1 / np.sqrt(_risk_diagonal(r, cov, min_vol)))


def weight_inverse_variance(r=None, cov=None, min_vol=1e-12) -> pd.Series:
    """Weights proportional to inverse variance."""
    return _normalize_series(1 / _risk_diagonal(r, cov, min_vol))


def weight_beta_parity(
    betas: pd.Series | np.ndarray,
    columns: list[str] | pd.Index | None = None,
    min_beta: float = 1e-12
) -> pd.Series:
    """
    Beta-parity (equal Treynor contribution proxy): w_i ∝ 1/β_i, long-only normalized.
    - betas: per-asset beta vs chosen benchmark (same order as columns).
    Only positive betas are eligible for this long-only rule.
    """
    if isinstance(betas, pd.Series):
        values = betas if columns is None else betas.reindex(columns)
    else:
        values = pd.Series(betas, index=columns, dtype=float)
    if not np.isfinite(values).all() or not np.isfinite(min_beta) or min_beta <= 0:
        raise ValueError("Invalid beta input")
    return _normalize_series((1 / values.clip(lower=min_beta)).where(values > 0, 0.))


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
