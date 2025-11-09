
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
        self.Sigma = cov_matrix
        self.N = cov_matrix.shape[0]
        self.min_weight = min_weight
        self.max_weight = max_weight
        # compute volatilities if not provided
        if volatilities is None:
            self.volatilities = np.sqrt(np.diag(self.Sigma))
        else:
            self.volatilities = volatilities

        # Store beta-related data for lazy evaluation
        self._betas = betas
        self._factors_df = factors_df
        self._market_factor_name = market_factor_name
        self._returns_df = returns_df

    @property
    def betas(self):
        if self._betas is not None:
            return self._betas
        # Compute betas if possible
        if self._factors_df is not None and self._market_factor_name is not None and self._returns_df is not None:
            market_factor = self._factors_df[self._market_factor_name].values.reshape(-1, 1)
            betas = np.empty(self.N)
            for i, asset in enumerate(self._returns_df.columns):
                y = self._returns_df[asset].values
                X = market_factor
                cov_yx = np.cov(y, X.T, ddof=1)[0, 1]
                var_x = np.var(X, ddof=1)
                betas[i] = cov_yx / var_x
            self._betas = betas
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
        if options is None:
            options = {'disp': False}
        result = minimize(objective, w0, bounds=bounds, constraints=constraints, method=method, options=options)
        return result.x
    
    def _sum_to_one_constraint(self):
        return {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}

    def _clean_weights(self, w, tol=1e-6, decimals=4):
        """
        Clean up tiny numerical artifacts and round weights.
        
        Parameters:
        - w: (N,) array of weights
        - tol: tolerance for zeroing out small weights
        - decimals: number of decimals to round to
        
        Returns:
        - (N,) array of cleaned weights
        """
        w = np.array(w)
        w[np.abs(w) < tol] = 0.0
        w = w / w.sum()  # Renormalize
        return np.round(w, decimals)

    def global_min_variance(self):
        """
        Global Minimum Variance portfolio (equal expected returns prior), long-only.
        
        Returns:
        - pd.Series: Portfolio weights with asset tickers as index
        """
        def objective(w):
            return w @ self.Sigma @ w

        bounds = [(self.min_weight, self.max_weight) for _ in range(self.N)]
        
        constraints = [self._sum_to_one_constraint()]
        w0 = np.ones(self.N) / self.N
        w = self._solve(objective, bounds, constraints, w0)
        w = self._clean_weights(w)
        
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
            return - numerator / denominator

        bounds = [(self.min_weight, self.max_weight) for _ in range(self.N)]  # long-only
        constraints = [self._sum_to_one_constraint()]
        w0 = np.ones(self.N) / self.N

        w = self._solve(objective, bounds, constraints, w0)
        w = self._clean_weights(w)
        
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
        betas = self.betas  # will compute or raise if not available

        def objective(w):
            numerator = np.dot(w, betas)
            denominator = np.sqrt(w @ self.Sigma @ w)
            return - numerator / denominator

        bounds = [(self.min_weight, self.max_weight) for _ in range(self.N)]  # long-only
        constraints = [self._sum_to_one_constraint()]
        w0 = np.ones(self.N) / self.N

        w = self._solve(objective, bounds, constraints, w0)
        w = self._clean_weights(w)
        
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
        bounds = [(0, 1) for _ in range(n)]
        constraints = [self._sum_to_one_constraint()]

        def msd_risk(w):
            rc = self._risk_contribution(w)
            return np.sum((rc - target_rc) ** 2)

        w = self._solve(msd_risk, bounds, constraints, w0)
        w = self._clean_weights(w)
        
        # Return as Series with ticker index if returns_df is available
        if self._returns_df is not None:
            return pd.Series(w, index=self._returns_df.columns, name='weights')
        return w
