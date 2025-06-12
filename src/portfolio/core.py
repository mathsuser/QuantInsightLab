"""
Module: core.py

Core portfolio math utilities.

Provides foundational functions for computing:
- Portfolio expected return
- Portfolio volatility (using a covariance matrix)

These are used across optimization routines (e.g., MSR, GMV),
backtesting engines, and scenario simulations.

Functions:
- portfolio_return(): Dot product of weights and expected returns.
- portfolio_vol(): Volatility given weights and covariance matrix.

Intended for:
- Mean-variance optimization
- Efficient frontier construction
- Performance attribution and portfolio-level analysis

Future roadmap:
- Add functions for portfolio Sharpe ratio and drawdowns
- Extend to multi-period and rebalancing-aware versions
- Support vectorized computations across rolling windows

Usage:
Import and use inside optimization workflows, strategy evaluators,
or custom portfolio engines.

Author: Fatima Ezzahra Jabiri
Date: 2025-06-05
"""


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
