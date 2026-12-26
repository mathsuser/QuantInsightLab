"""
Module: core.py

Core portfolio math utilities.

Provides foundational functions for computing:
- Portfolio expected return
- Portfolio volatility (using a covariance matrix)
- Risk contributions and decomposition
- Effective number of constituents (ENC)
- Effective number of correlated bets (ENBC)
- Wealth path calculation from return series

These are used across optimization routines (e.g., MSR, GMV, ERC),
backtesting engines, and scenario simulations.

Functions:
- portfolio_return(): Dot product of weights and expected returns.
- portfolio_vol(): Volatility given weights and covariance matrix.
- risk_contribution(): Marginal risk contributions of each asset.
- compute_enc(): Calculates Effective Number of Constituents.
- compute_enbc(): Calculates Effective Number of Correlated Bets.
- calculate_wealth_path(): Computes wealth trajectory from returns.

Intended for:
- Mean-variance optimization
- Efficient frontier construction
- Performance attribution and portfolio-level analysis


Usage:
Import and use inside optimization workflows, strategy evaluators,
or custom portfolio engines.

Author: Fatima Ezzahra Jabiri
Date: 2025-06-05
Updated: 2025-11-04
"""

import numpy as np
import pandas as pd

def portfolio_return(weights, returns):
    """
    Computes the return on a portfolio from constituent returns and weights
    weights are a numpy array or Nx1 matrix and returns are a numpy array or Nx1 matrix
    """
    return weights.T @ returns

def portfolio_vol(weights, covmat):
    """
    Computes the vol of a portfolio from a covariance matrix and constituent weights
    weights are a numpy array or N x 1 maxtrix and covmat is an N x N matrix
    """
    return (weights.T @ covmat @ weights)**0.5


def risk_contribution(weights, covmat):
    """
    Compute the risk contributions of each asset in the portfolio.
    
    Risk contribution measures how much each asset contributes to total portfolio variance.
    The sum of risk contributions equals 1.0 (100% of portfolio variance).
    
    Parameters
    ----------
    weights : array-like, shape (N,)
        Portfolio weights (should sum to 1.0)
    covmat : array-like, shape (N, N)
        Covariance matrix of asset returns
    
    Returns
    -------
    np.ndarray, shape (N,)
        Risk contribution of each asset (sums to 1.0)
        
    Notes
    -----
    Risk contribution for asset i is: w_i * (Σw)_i / σ_p^2
    where (Σw)_i is the marginal contribution to variance and σ_p^2 is portfolio variance.
    
    Used for:
    - Equal Risk Contribution (ERC) portfolio construction
    - Risk attribution and decomposition analysis
    - Understanding concentration of portfolio risk
    """
    w = np.asarray(weights)
    port_var = w @ covmat @ w
    marginal_contrib = covmat @ w
    risk_contrib = w * marginal_contrib / port_var
    return risk_contrib


def compute_enc(weights: pd.Series) -> float:
    """Effective Number of Constituents (ENC) for a weight vector."""
    return 1.0 / np.sum(np.square(weights)) if np.sum(weights) > 0 else np.nan

def compute_enbc(weights: pd.Series, cov: pd.DataFrame) -> float:
    """
    ENBC: Effective Number of Correlated Bets using relative risk contributions.
    weights: pd.Series (portfolio weights)
    cov: pd.DataFrame (covariance matrix, aligned to weights)
    """
    # Align covariance matrix
    cov = cov.loc[weights.index, weights.index]
    w = weights.values.reshape(-1, 1)
    sigma_p = np.sqrt((w.T @ cov.values @ w).item())
    if sigma_p == 0 or np.sum(weights) == 0:
        return np.nan
    marginal_rc = cov.values @ w / sigma_p  # shape (N, 1)
    risk_contrib = weights.values.reshape(-1, 1) * marginal_rc  # shape (N, 1)
    rrc = risk_contrib.flatten() / sigma_p
    return 1.0 / np.sum(rrc ** 2)


def calculate_wealth_path(ret_series, rf_series=None, initial_wealth=1.0):
    """
    Calculate the compounded wealth path from a return series.
    If rf_series is provided, adds it to ret_series before compounding.

    Parameters
    ----------
    ret_series : pd.Series
        Portfolio excess returns (index: dates).
    rf_series : pd.Series or None
        Risk-free rate for each period (index: dates). Optional.
    initial_wealth : float
        Starting wealth value.

    Returns
    -------
    pd.Series
        Wealth path (index: dates).
    """
    if rf_series is not None:
        total_ret = ret_series + rf_series
    else:
        total_ret = ret_series
    wealth = initial_wealth * (1 + total_ret).cumprod()
    return wealth

def _check_mvo_inputs(cov, er=None, target=None, rf=0., bounds=None):
    if isinstance(cov, pd.DataFrame):
        if not cov.index.is_unique or not cov.index.equals(cov.columns):
            raise ValueError("Covariance axes must have the same unique asset order")
        if isinstance(er, pd.Series) and not er.index.equals(cov.index):
            raise ValueError("Expected returns and covariance must share asset order")
    c = np.asarray(cov, dtype=float)
    if (c.ndim != 2 or not len(c) or c.shape[0] != c.shape[1]
            or not np.isfinite(c).all() or not np.allclose(c, c.T, atol=1e-12, rtol=1e-10)
            or np.linalg.eigvalsh(c)[0] < -1e-12 or np.max(np.diag(c)) <= 0):
        raise ValueError("Expected a finite symmetric positive semidefinite covariance with nonzero risk")
    if not np.isfinite(rf):
        raise ValueError("Invalid risk-free rate")
    if er is not None:
        mu = np.asarray(er, dtype=float)
        if mu.shape != (len(c),) or not np.isfinite(mu).all():
            raise ValueError("Expected one finite return per asset")
        if target is not None and (not np.isfinite(target) or
                (bounds is None and not mu.min() <= target <= mu.max())):
            raise ValueError("Infeasible target return")


def _check_solution(result, bounds, er=None, target=None):
    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")
    w = result.x
    if (not np.isfinite(result.fun) or not np.isfinite(w).all()
            or abs(w.sum() - 1) > 1e-8
            or any((lo is not None and x < lo - 1e-8) or (hi is not None and x > hi + 1e-8)
                   for x, (lo, hi) in zip(w, bounds))
            or (target is not None and abs(w @ er - target) > 1e-8)):
        raise RuntimeError("Invalid objective or infeasible portfolio")
    return w
