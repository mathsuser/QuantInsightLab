
"""
Agnostic Portfolio Optimization Framework

This module implements various portfolio optimization strategies using different agnostic priors about 
expected returns. Each optimization approach embeds different assumptions about asset performance while 
maintaining a mean-variance optimization framework.

The AgnosticOptimizer class provides four main optimization strategies:

1. **Global Minimum Variance (GMV)**: Assumes equal expected returns across all assets, minimizing 
   portfolio variance without return forecasts.

2. **Diversification Ratio Maximization**: Assumes equal Sharpe ratios across assets, maximizing 
   the ratio of weighted average volatility to portfolio volatility.

3. **Beta-Risk Ratio Maximization**: Assumes equal Treynor ratios (CAPM prior), maximizing the 
   ratio of portfolio beta to portfolio risk for systematic risk exposure.

4. **Equal Risk Contribution (ERC)**: Risk parity approach where each asset contributes equally 
   to portfolio risk, regardless of capital allocation.

Key Features:
- Long-only constraints with customizable weight bounds
- Automatic beta estimation from factor and return data when needed
- Robust numerical optimization using scipy.optimize
- Modular design allowing easy extension to new optimization strategies

Usage:
    optimizer = AgnosticOptimizer(cov_matrix, betas=asset_betas)
    gmv_weights = optimizer.global_min_variance()
    erc_weights = optimizer.equal_risk_contributions()
    
Applications:
- Strategic asset allocation
- Factor-based portfolio construction  
- Risk budgeting and diversification
- Benchmark-agnostic portfolio management

Author: Fatima Ezzahra Jabiri
Date: 2025-11-04
"""

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

class AgnosticOptimizer:
    """
    Implements Agnostic Priors based Mean-Variance Optimization.
    Supports:
    - Global Minimum Variance (Equal Expected Returns)
    - Diversification Ratio (Equal Sharpe Ratios)
    - Beta-to-Risk Ratio (Equal Treynor Ratios)
    - Equal Risk Contribution (Risk Parity)

    Current version: 
    - All optimizations are performed under long-only constraints 

    Enhancements:
    - Include short-selling constraints
    """

    def __init__(self, cov_matrix, volatilities=None, betas=None, factors_df=None, market_factor_name=None, returns_df=None, min_weight=0.0, max_weight=1.0):
        """
        Parameters:
        - cov_matrix: (N,N) covariance matrix
        - volatilities: (N,) vector of volatilities (optional)
        - betas: (N,) vector of CAPM betas (optional)
        - factors_df: (T,N_factors) DataFrame of factor returns (optional, for beta estimation)
        - market_factor_name: str, name of market factor column in factors_df (required if estimating betas)
        - returns_df: (T,N) DataFrame of asset returns (optional, for beta estimation)
        """
        assets = None
        if isinstance(cov_matrix, pd.DataFrame):
            assets = cov_matrix.index
            if not assets.is_unique or not assets.equals(cov_matrix.columns):
                raise ValueError("Covariance axes must have matching unique labels")
        self.Sigma = np.asarray(cov_matrix, dtype=float)
        if (self.Sigma.ndim != 2 or not len(self.Sigma)
                or self.Sigma.shape[0] != self.Sigma.shape[1]
                or not np.isfinite(self.Sigma).all()
                or not np.allclose(self.Sigma, self.Sigma.T, atol=1e-12, rtol=1e-10)
                or np.min(np.diag(self.Sigma)) <= 0
                or np.linalg.eigvalsh(self.Sigma)[0] < -1e-12 * np.max(np.diag(self.Sigma))):
            raise ValueError("Expected a finite symmetric positive semidefinite covariance with positive variances")
        self.N = len(self.Sigma)
        if not 0 <= min_weight <= 1/self.N <= max_weight <= 1:
            raise ValueError("Infeasible long-only allocation bounds")
        self.min_weight = min_weight
        self.max_weight = max_weight
        if returns_df is not None:
            if (not returns_df.columns.is_unique or len(returns_df.columns) != self.N
                    or not returns_df.index.is_unique or not np.isfinite(returns_df.values).all()
                    or (assets is not None and not assets.equals(returns_df.columns))):
                raise ValueError("Check return observations and covariance asset order")
            assets = returns_df.columns

        def vector(values):
            if isinstance(values, pd.Series) and assets is not None:
                if not values.index.is_unique or len(values) != self.N:
                    raise ValueError("Expected one entry per asset")
                values = values.reindex(assets)
            values = np.asarray(values, dtype=float)
            if values.shape != (self.N,) or not np.isfinite(values).all():
                raise ValueError("Expected one finite value per asset")
            return values

        self.volatilities = np.sqrt(np.diag(self.Sigma)) if volatilities is None else vector(volatilities)
        if (self.volatilities <= 0).any():
            raise ValueError("Volatilities must be positive")
        self._betas = None if betas is None else vector(betas)
        self._factors_df = factors_df
        self._market_factor_name = market_factor_name
        self._returns_df = returns_df

    @property
    def betas(self):
        if self._betas is not None:
            return self._betas
        # Compute betas if possible
        if self._factors_df is not None and self._market_factor_name is not None and self._returns_df is not None:
            dates = self._returns_df.index
            if (not self._factors_df.index.is_unique or not self._factors_df.columns.is_unique
                    or self._market_factor_name not in self._factors_df or len(dates) < 2):
                raise ValueError("Expected a unique market factor and matching observations")
            market = self._factors_df[self._market_factor_name].reindex(dates).to_numpy(dtype=float)
            if not np.isfinite(market).all() or np.ptp(market) == 0:
                raise ValueError("Market returns must cover all dates and have positive variance")
            centered = market - market.mean()
            returns = self._returns_df.to_numpy(dtype=float)
            self._betas = (returns - returns.mean(axis=0)).T @ centered / (centered @ centered)
            return self._betas
        raise ValueError("Betas are required for this method. Provide betas or enough data to estimate them.")

    
    def _solve(self, objective, bounds, constraints, w0, method='SLSQP', options=None):
        """
        Internal helper to solve the portfolio optimization problem.
        Parameters:
        - objective: objective function to minimize
        - bounds: bounds for weights
        - constraints: constraints for weights
        - w0: initial guess for weights
        - method: optimization method (default 'SLSQP')
        - options: dict, solver options (default None)
        Returns:
        - result.x: optimal weights
        """
        settings = {'ftol': 1e-12, 'maxiter': 1000, **(options or {})}
        result = minimize(objective, w0, bounds=bounds, constraints=constraints, method=method, options=settings)
        if not result.success:
            raise RuntimeError(f"Optimization failed: {result.message}")
        w = result.x
        if (not np.isfinite(result.fun) or not np.isfinite(w).all()
                or abs(w.sum() - 1) > 1e-8 or (w < self.min_weight - 1e-8).any()
                or (w > self.max_weight + 1e-8).any()):
            raise RuntimeError("Infeasible or nonfinite optimizer result")
        return w
    
    def _sum_to_one_constraint(self):
        return {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}

    def global_min_variance(self):
        """
        Global Minimum Variance portfolio (equal expected returns prior), long-only.
        
        Returns:
        - pd.Series: Portfolio weights with asset tickers as index
        """
        # Constant scaling keeps numerical tolerances independent of return frequency.
        scaled = self.Sigma / np.max(np.diag(self.Sigma))

        def objective(w):
            return w @ scaled @ w

        bounds = [(self.min_weight, self.max_weight) for _ in range(self.N)]
        
        constraints = [self._sum_to_one_constraint()]
        w0 = np.ones(self.N) / self.N
        w = self._solve(objective, bounds, constraints, w0)
        
        # Return as Series with ticker index if returns_df is available
        if self._returns_df is not None:
            return pd.Series(w, index=self._returns_df.columns, name='weights')
        return w

    def maximize_diversification_ratio(self):
        """
        Diversification Ratio optimizer (equal Sharpe prior).
        
        Returns:
        - pd.Series: Portfolio weights with asset tickers as index
        """
        def objective(w):
            numerator = np.sum(w * self.volatilities)
            denominator = np.sqrt(w @ self.Sigma @ w)
            if denominator <= 0:
                raise ValueError("Portfolio volatility must be positive")
            return -numerator / denominator

        bounds = [(self.min_weight, self.max_weight) for _ in range(self.N)]  # long-only
        constraints = [self._sum_to_one_constraint()]
        w0 = np.ones(self.N) / self.N

        w = self._solve(objective, bounds, constraints, w0)
        
        # Return as Series with ticker index if returns_df is available
        if self._returns_df is not None:
            return pd.Series(w, index=self._returns_df.columns, name='weights')
        return w

    def maximize_beta_risk_ratio(self):
        """
        Beta-to-Risk Ratio optimizer (equal Treynor prior / CAPM prior).
        
        Returns:
        - pd.Series: Portfolio weights with asset tickers as index
        """
        betas = self.betas
        scale = np.max(np.abs(betas))
        if scale == 0:
            raise ValueError("Beta-to-risk requires a nonzero exposure")
        betas = betas * (np.sqrt(np.max(np.diag(self.Sigma))) / scale)

        def objective(w):
            numerator = np.dot(w, betas)
            denominator = np.sqrt(w @ self.Sigma @ w)
            if denominator <= 0:
                raise ValueError("Portfolio volatility must be positive")
            return -numerator / denominator

        bounds = [(self.min_weight, self.max_weight) for _ in range(self.N)]  # long-only
        constraints = [self._sum_to_one_constraint()]
        w0 = np.ones(self.N) / self.N

        w = self._solve(objective, bounds, constraints, w0)
        
        # Return as Series with ticker index if returns_df is available
        if self._returns_df is not None:
            return pd.Series(w, index=self._returns_df.columns, name='weights')
        return w
    
    def _risk_contribution(self, w):
        """
        Compute the risk contributions of each asset in the portfolio.
        Parameters:
        - w: (N,) portfolio weights
        Returns:
        - (N,) array of risk contributions
        """
        port_var = w @ self.Sigma @ w
        if port_var <= 0:
            raise ValueError("Risk shares require positive portfolio variance")
        marginal_contrib = self.Sigma @ w
        risk_contrib = w * marginal_contrib / port_var
        return risk_contrib

    def equal_risk_contributions(self):
        """
        Equal Risk Contribution (ERC) portfolio (risk parity), long-only.
        
        Returns:
        - pd.Series: Portfolio weights with asset tickers as index
        """
        n = self.N
        target_rc = np.ones(n) / n
        w0 = np.ones(n) / n
        bounds = [(self.min_weight, self.max_weight) for _ in range(n)]
        constraints = [self._sum_to_one_constraint()]

        def msd_risk(w):
            rc = self._risk_contribution(w)
            return np.sum((rc - target_rc) ** 2)

        w = self._solve(msd_risk, bounds, constraints, w0)
        if np.max(np.abs(self._risk_contribution(w) - target_rc)) > 1e-4:
            if self.min_weight == 0 and self.max_weight == 1:
                raise RuntimeError("Equal risk contributions were not achieved")
            warnings.warn("Approximate risk parity under allocation bounds", RuntimeWarning, stacklevel=2)
        
        # Return as Series with ticker index if returns_df is available
        if self._returns_df is not None:
            return pd.Series(w, index=self._returns_df.columns, name='weights')
        return w
