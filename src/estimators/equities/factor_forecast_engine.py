"""
Module: factor_forecast_engine.py
Purpose: Forecast expected excess returns using estimated factor exposures and user-provided factor premia.
"""

import pandas as pd
import numpy as np

class FactorForecastEngine:

    def __init__(self, estimator):
        """
        estimator: fitted FactorReturnEstimator instance
        """
        self.estimator = estimator

    def forecast_expected_excess_returns(self, factor_premia=None):
        """
        Compute expected excess returns given factor premia scenario.

        Parameters
        ----------
        factor_premia: dict or None
            If None, use historical factor means (default baseline).
            If dict, override with user-specified factor risk premia.

        Returns
        -------
        pd.Series: Expected excess returns for all assets.
        """
        factors = self.estimator.get_factor_columns()

        if factor_premia is None:
            # Default: historical mean
            factor_means = self.estimator.factors[factors].mean()
        else:
            factor_means = pd.Series(factor_premia)

            # Validate factor keys
            missing = set(factors) - set(factor_means.index)
            if missing:
                raise ValueError(f"Missing premia for factors: {missing}")

        mu_excess = {}

        for asset, res in self.estimator.results.items():
            alpha = res['alpha']
            betas = res['betas']
            mu_i = alpha + np.dot(betas.loc[factors].values, factor_means.loc[factors].values)
            mu_excess[asset] = mu_i

        return pd.Series(mu_excess)
