"""
Module: core.py

Core portfolio math utilities.

Provides foundational functions for computing:
- Portfolio expected return
- Portfolio volatility (using a covariance matrix)
- Effective number of constituents (ENC)
- Effective number of correlated bets (ENBC)
- Wealth path calculation from return series

These are used across optimization routines (e.g., MSR, GMV),
backtesting engines, and scenario simulations.

Functions:
- portfolio_return(): Dot product of weights and expected returns.
- portfolio_vol(): Volatility given weights and covariance matrix.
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
    sigma_p = np.sqrt(float(w.T @ cov.values @ w))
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