"""
Module: factor_estimators.py
Purpose: Factor-based expected return estimation for US equities (CAPM, FF3, FF5)
Scope: US Equities only (CRSP universe or US ETFs highly correlated with US equities)
Usage: Educational purposes for advanced mean-variance framework
Warning: Not valid for global equities, fixed income, commodities, or multi-asset portfolios.
Author: Fatima Ezzahra Jabiri
Created: 2025-06-13
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm

class FactorReturnEstimator:

    def __init__(self, factor_df, model='5F'):
        """
        factor_df: pandas DataFrame with factors including MKT_RF, SMB, HML, RMW, CMA, RF
        model: 'CAPM', '3F', or '5F'
        """
        self.factors = factor_df.copy()
        self.model = model.upper()
        self._validate_model()

    def _validate_model(self):
        if self.model not in ['CAPM', '3F', '5F']:
            raise ValueError("model must be 'CAPM', '3F', or '5F'")

    def get_factor_columns(self):
        if self.model == 'CAPM':
            return ['Mkt-RF']
        elif self.model == '3F':
            return ['Mkt-RF', 'SMB', 'HML']
        elif self.model == '5F':
            return ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']

    def fit(self, excess_returns_df):
        """
        excess_returns_df: DataFrame (index aligned to factors), excess returns of assets (not total returns!)
        """
        self.results = {}

        X = self.factors[self.get_factor_columns()]
        X = sm.add_constant(X)

        for asset in excess_returns_df.columns:
            y = excess_returns_df[asset].dropna()
            aligned_X = X.loc[y.index]

            model = sm.OLS(y, aligned_X)
            result = model.fit()

            self.results[asset] = {
                'alpha': result.params['const'],
                'betas': result.params.drop('const'),
                'residual_var': result.mse_resid
            }

    def estimate_expected_excess_returns(self):
        """
        Estimate expected excess returns using factor means.
        """
        factor_means = self.factors[self.get_factor_columns()].mean()

        mu_excess = {}

        for asset, res in self.results.items():
            alpha = res['alpha']
            betas = res['betas']
            mu_excess[asset] = alpha + np.dot(betas.values, factor_means.values)

        return pd.Series(mu_excess)

    def get_estimation_summary(self):
        """
        Returns full estimation summary for all assets in one DataFrame.
        Columns: alpha, residual_var, then factor betas.
        """
        rows = []

        for asset, res in self.results.items():
            row = {'alpha': res['alpha'], 'residual_var': res['residual_var']}
            row.update(res['betas'].to_dict())
            row['asset'] = asset
            rows.append(row)

        summary_df = pd.DataFrame(rows).set_index('asset')
        return summary_df        
