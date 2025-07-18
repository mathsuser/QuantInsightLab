import numpy as np
from scipy.optimize import minimize

class AgnosticOptimizer:
    """
    Implements Agnostic Priors based Mean-Variance Optimization.
    Supports:
    - Global Minimum Variance (Equal Expected Returns)
    - Diversification Ratio (Equal Sharpe Ratios)
    - Beta-to-Risk Ratio (Equal Treynor Ratios)

    Current version: 
    - All optimizations are performed under long-only constraints 

    Enhancements:
    - Include short-selling constraints
    """

    def __init__(self, cov_matrix, volatilities=None, betas=None):
        """
        Parameters:
        - cov_matrix: (N,N) covariance matrix
        - volatilities: (N,) vector of volatilities (optional)
        - betas: (N,) vector of CAPM betas (optional)
        """
        self.Sigma = cov_matrix
        self.N = cov_matrix.shape[0]

        # compute volatilities if not provided
        if volatilities is None:
            self.volatilities = np.sqrt(np.diag(self.Sigma))
        else:
            self.volatilities = volatilities

        self.betas = betas

    def _sum_to_one_constraint(self):
        return {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}

    def global_min_variance(self):
        """
        Global Minimum Variance portfolio (equal expected returns prior), long-only.
        """
        def objective(w):
            return w @ self.Sigma @ w

        bounds = [(0, 1) for _ in range(self.N)]  # long-only
        constraints = [self._sum_to_one_constraint()]
        w0 = np.ones(self.N) / self.N

        result = minimize(objective, w0, bounds=bounds, constraints=constraints)
        return result.x

    def maximize_diversification_ratio(self):
        """
        Diversification Ratio optimizer (equal Sharpe prior).
        """
        def objective(w):
            numerator = np.sum(w * self.volatilities)
            denominator = np.sqrt(w @ self.Sigma @ w)
            return - numerator / denominator

        bounds = [(0, 1) for _ in range(self.N)]  # long-only
        constraints = [self._sum_to_one_constraint()]
        w0 = np.ones(self.N) / self.N

        result = minimize(objective, w0, bounds=bounds, constraints=constraints)
        return result.x

    def maximize_beta_risk_ratio(self):
        """
        Beta-to-Risk Ratio optimizer (equal Treynor prior / CAPM prior).
        """
        if self.betas is None:
            raise ValueError("Betas must be provided for beta-risk ratio optimization.")

        def objective(w):
            numerator = np.dot(w, self.betas)
            denominator = np.sqrt(w @ self.Sigma @ w)
            return - numerator / denominator

        bounds = [(0, 1) for _ in range(self.N)]  # long-only
        constraints = [self._sum_to_one_constraint()]
        w0 = np.ones(self.N) / self.N

        result = minimize(objective, w0, bounds=bounds, constraints=constraints)
        return result.x
