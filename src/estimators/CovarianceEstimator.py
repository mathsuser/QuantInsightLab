
"""
CovarianceEstimator: Multi-Method Portfolio Covariance Estimation Framework

This module provides a comprehensive framework for estimating asset return covariance matrices using multiple 
methodologies commonly employed in quantitative portfolio management and risk modeling.

Key Features:
- **Sample Covariance**: Classical unbiased estimator for historical covariance estimation
- **Factor Model Covariance**: Linear factor models (CAPM, Fama-French 3F/5F) with configurable regression methods
- **PCA Covariance**: Statistical factor model using principal component analysis with variance decomposition
- **Constant Correlation**: Elton-Gruber estimator assuming uniform pairwise correlations
- **Scaled Identity**: Simplified estimator with average variance and zero correlations
- **Shrinkage Covariance**: Regularized estimator combining sample and target matrices

Technical Implementation:
- Supports OLS, Ridge, LASSO, and Elastic Net regression for factor model estimation
- Parallel processing for multi-asset factor model fitting using joblib
- Flexible configuration system with preset and custom parameter overrides
- Robust numerical stability with variance thresholding and data alignment handling

Classes:
- **CovarianceEstimator**: Main class providing all covariance estimation methods
- **Helper Functions**: run_asset_regression() for parallel factor model fitting

Usage Example:
```python
estimator = CovarianceEstimator(returns_data)
factor_cov = estimator.factor_covariance(factor_returns, model_type='Ridge_CV')
pca_cov = estimator.pca_covariance(n_components=5)
```

Applications:
- Portfolio optimization with multiple covariance estimation approaches
- Risk model development and backtesting
- Factor model analysis and performance attribution
- Covariance matrix regularization and dimensionality reduction
"""

import numpy as np
from sklearn.decomposition import PCA
import statsmodels.api as sm
import pandas as pd
from joblib import Parallel, delayed

from src.estimators.returns_estimators.Regression_models import RegressionModel, ModelType, ModelParams, RegressionConfig
from src.estimators.returns_estimators.config_factory import RegressionConfigFactory

def get_model_name(model_type):
    mapping = {
        'OLS': ModelType.OLS,
        'Ridge_CV': ModelType.RIDGE,
        'LASSO_CV': ModelType.LASSO,
        'ElasticNet_CV': ModelType.ELASTIC_NET
    }
    return mapping.get(model_type, model_type)


def run_asset_regression(
    asset: str,
    asset_returns: pd.Series,
    factor_returns: pd.DataFrame,
    factor_names: list,
    model_type: ModelType = ModelType.OLS,
    regression_config: RegressionConfig = None,
    model_params: ModelParams = None,
    cv_params: dict = None,
    use_cv: bool = False
) -> dict:
    """
    Fit a regression model for a single asset and return loadings, residual std, and SSE.

    Note:
    This function regresses asset returns against factor returns as provided. If excess returns are required
    (i.e., asset returns minus risk-free rate), you must preprocess the input data before calling this function.
    No conversion to excess returns is performed internally.

    Parameters:
    - asset: Asset name (str)
    - asset_returns: pd.Series of asset returns (aligned with factor_returns)
    - factor_returns: pd.DataFrame of factor returns (aligned with asset_returns)
    - factor_names: List of factor column names to use
    - model_type: ModelType enum (OLS, LASSO, RIDGE, ELASTIC_NET)
    - regression_config: RegressionConfig instance
    - model_params: ModelParams instance (for non-OLS)
    - cv_params: dict or CVParams instance (for non-OLS)

    Returns:
    - results: dict with keys 'loadings', 'residual_std', 'sse'
    """
    X = factor_returns[factor_names]
    y = asset_returns

    if model_type == ModelType.OLS:
        model = RegressionModel(model_type=model_type, config=regression_config)
        model.fit_with_stats(X, y)
    else:
        model = RegressionModel(model_type=model_type, model_params=model_params, config=regression_config)
        if use_cv:
            model.cross_validate_parameters(X, y, cv_params=cv_params)
        else:
            model.fit_with_stats(X, y)    

    # The display DataFrame rounds coefficients. Keep only the unrounded slopes.
    slopes = model.get_factor_loadings(factor_names=factor_names, as_dataframe=False)
    loadings_df = pd.DataFrame([slopes[-len(factor_names):]], index=[asset], columns=factor_names)
    residuals = model.get_residuals()
    residual_std = residuals.std()
    sse = (residuals ** 2).sum()

    results = {
        "loadings": loadings_df,
        "residual_std": residual_std,
        "sse": sse
    }
    return results

def _covariance_array(matrix, assets=None):
    """Validate without changing the rank of positive semidefinite matrices."""
    if isinstance(matrix, pd.DataFrame):
        assets = matrix.index if assets is None else assets
        if (not matrix.index.is_unique or not matrix.columns.is_unique
                or set(matrix.index) != set(assets) or set(matrix.columns) != set(assets)):
            raise ValueError("Covariance asset labels must match")
        matrix = matrix.loc[assets, assets]
    a = np.asarray(matrix, dtype=float)
    if (a.ndim != 2 or not len(a) or a.shape[0] != a.shape[1] or not np.isfinite(a).all()
            or (assets is not None and len(a) != len(assets))):
        raise ValueError("Expected a finite square covariance of matching size")
    tol = np.finfo(float).eps * len(a) * np.linalg.norm(a, np.inf)
    if (not np.allclose(a, a.T, rtol=0, atol=tol) or np.linalg.eigvalsh(a)[0] < -tol
            or (a.diagonal() < 0).any()):
        raise ValueError("Expected symmetric positive semidefinite covariance")
    return a


class CovarianceEstimator:
    """
    Covariance estimation module supporting multiple methods:
    - Sample covariance
    - Factor model covariance
    - PCA covariance
    - Elton-Gruber constant correlation covariance
    - Scaled identity covariance
    - Shrinkage covariance
    """

    def __init__(self, returns):
        """
        Parameters:
        - returns: (T, N) numpy array or pandas DataFrame of asset returns
        """
        self.dates = self.assets = None
        if isinstance(returns, pd.DataFrame):
            self.dates, self.assets = returns.index, returns.columns
            if not self.dates.is_unique or not self.assets.is_unique:
                raise ValueError("Expected unique observation and asset labels")
            if isinstance(self.dates, pd.DatetimeIndex) and not self.dates.is_monotonic_increasing:
                raise ValueError("Returns must be chronological")
        self.returns = np.asarray(returns, dtype=float)
        self.T, self.N = self.returns.shape
        if self.T < 2 or not self.N or not np.isfinite(self.returns).all():
            raise ValueError("Need at least two complete return observations")

    def _aligned_factors(self, factors):
        if not factors.index.is_unique or not factors.columns.is_unique or not len(factors.columns):
            raise ValueError("Expected unique factor labels and dates")
        if self.dates is not None:
            factors = factors.reindex(self.dates)
        if len(factors) != self.T or not np.isfinite(factors.values).all():
            raise ValueError("Missing or invalid factor observations")
        return factors

    def sample_covariance(self):
        """
        Classical sample covariance estimator (unbiased).
        """
        mean_returns = np.mean(self.returns, axis=0)
        demeaned = self.returns - mean_returns
        Sigma_sample = np.dot(demeaned.T, demeaned) / (self.T - 1)
        return Sigma_sample


    
    def fit_factor_model_via_reg(self, factor_returns, model_type=None, config_preset="default", custom_overrides=None):
        """
        Fit a linear factor model using regression to estimate betas.
    
        Parameters:
        - factor_returns: (T, K) pandas DataFrame of factor returns (e.g. MKT-RF, SMB, etc.)
        """
        factor_returns = self._aligned_factors(factor_returns)
        if model_type not in ['OLS', 'Ridge_CV', 'LASSO_CV', 'ElasticNet_CV']:
            print(f"Warning: model_type {model_type} not recognized. Defaulting to OLS.")
            model_type = 'OLS'
    
        config_set = RegressionConfigFactory.create_config_set(
            preset=config_preset,
            custom_overrides=custom_overrides
        )
        regression_config = config_set['regression_config']
        model_params = config_set['model_params']
        cv_params = config_set['cv_params']
        model_type_enum = get_model_name(model_type)
    
        factor_names = list(factor_returns.columns)
        asset_returns_df = pd.DataFrame(self.returns, index=factor_returns.index).dropna()
        factor_returns_aligned = factor_returns.loc[asset_returns_df.index]
    
        asset_names = asset_returns_df.columns.tolist()

        # Parallelize asset regression
        results = Parallel(n_jobs=-1)(
            delayed(run_asset_regression)(
                asset=asset,
                asset_returns=asset_returns_df[asset],
                factor_returns=factor_returns_aligned,
                factor_names=factor_names,
                model_type=model_type_enum,
                regression_config=regression_config,
                model_params=model_params,
                cv_params=cv_params
            )
            for asset in asset_names
        )

        loadings_list = [r['loadings'].iloc[0].values for r in results]
        specific_vars = [r['residual_std'] ** 2 for r in results]

        self.factor_loadings = np.array(loadings_list)
        self.specific_var = np.array(specific_vars)
        self.factor_cov = np.atleast_2d(np.cov(factor_returns_aligned[factor_names].T))
    

    def fit_factor_model(self, factor_returns, model='5F'):
        """
        Fit a linear factor model to estimate betas, factor cov, and specific variances.

        Parameters:
        - factor_returns: (T, K) pandas DataFrame of factor returns (e.g. MKT-RF, SMB, etc.)
        - model: string: 'CAPM', '3F', or '5F' to select which columns from factor_returns
        """

        # 1. Select factor columns
        model = model.upper()
        if model == 'CAPM':
            factor_cols = ['Mkt-RF']
        elif model == '3F':
            factor_cols = ['Mkt-RF', 'SMB', 'HML']
        elif model == '5F':
            factor_cols = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']
        else:
            raise ValueError("model must be 'CAPM', '3F', or '5F'")

        # 2. Align inputs : not consistent with APT 
        factors = self._aligned_factors(factor_returns[factor_cols])
        X = sm.add_constant(factors)  # add intercept
        Y = pd.DataFrame(self.returns, index=factors.index).dropna()
        X = X.loc[Y.index]  # align factor returns to asset returns

        # 3. Regress each asset's returns on the factors
        B = []
        residual_vars = []

        for i in range(self.N):
            y = Y.iloc[:, i]
            x = X.loc[y.index]
            model = sm.OLS(y, x).fit()
            B.append(model.params.drop('const').values)  # drop alpha
            residual_vars.append(model.mse_resid)

        # 4. Store for later reuse
        self.factor_loadings = np.array(B)                  # shape (N, K)
        self.specific_var = np.array(residual_vars)         # shape (N,)
        self.factor_cov = np.atleast_2d(np.cov(factors.T))                 # shape (K, K)


    def factor_model_covariance(self, factor_loadings=None, factor_cov=None, specific_var=None):
        """
        Compute Σ = B Σ_f Bᵀ + D from either passed values or from fit_factor_model()
        """
        B = factor_loadings if factor_loadings is not None else self.factor_loadings
        Sigma_F = factor_cov if factor_cov is not None else self.factor_cov
        D = np.diag(specific_var if specific_var is not None else self.specific_var)

        Sigma = B @ Sigma_F @ B.T + D
        return Sigma

    def pca_covariance(self, n_components):
        """
        PCA-based covariance estimator: statistical factor model.

        Parameters:
        - n_components: number of principal components (K)

        Returns:
        - Sigma: (N, N) total covariance matrix
        """
        # Fit PCA to returns
        pca = PCA(n_components=n_components)
        factors = pca.fit_transform(self.returns)
        loadings = pca.components_.T  # (N, K)

        # Compute factor covariance (diagonal since PCA uncorrelated factors)
        factor_cov = np.diag(np.var(factors, axis=0, ddof=1))

        # Specific variances
        common_variance = loadings @ factor_cov @ loadings.T
        specific_var = np.diag(self.sample_covariance()) - np.diag(common_variance)
        specific_var = np.maximum(specific_var, 1e-8)  # numerical stability

        # Total covariance
        Sigma = loadings @ factor_cov @ loadings.T + np.diag(specific_var)
        return Sigma
    
    def pca_diagnostics(self, n_components=None):
        """
        Compute PCA and return explained variance diagnostics.
        """
        pca = PCA(n_components=n_components)
        pca.fit(self.returns)

        explained_variance = pca.explained_variance_         # raw eigenvalues λₖ
        explained_variance_ratio = pca.explained_variance_ratio_  # λₖ / Σλᵢ

        cumulative_variance = np.cumsum(explained_variance_ratio)

        return {
            "eigenvalues": explained_variance,
            "explained_ratio": explained_variance_ratio,
            "cumulative_ratio": cumulative_variance
        }


    def constant_correlation_covariance(self):
            """
            Elton-Gruber constant correlation covariance estimator.
            """
            Sigma_sample = self.sample_covariance()
            variances = np.diag(Sigma_sample)
            std_devs = np.sqrt(variances)

            # Compute all pairwise correlations
            if self.N == 1:
                return Sigma_sample
            if (std_devs == 0).any():
                raise ValueError("Constant correlation requires positive asset variances")
            corr_matrix = np.corrcoef(self.returns, rowvar=False)
            mask = ~np.eye(self.N, dtype=bool)
            avg_corr = np.sum(corr_matrix[mask]) / (self.N * (self.N - 1))

            Sigma_const_corr = np.zeros((self.N, self.N))
            for i in range(self.N):
                for j in range(self.N):
                    if i == j:
                        Sigma_const_corr[i, j] = variances[i]
                    else:
                        Sigma_const_corr[i, j] = avg_corr * std_devs[i] * std_devs[j]

            return Sigma_const_corr

    def scaled_identity_covariance(self):
        """
        Scaled identity matrix: all variances set to average variance, correlations set to zero.
        """
        Sigma_sample = self.sample_covariance()
        avg_variance = np.mean(np.diag(Sigma_sample))
        Sigma_scaled_identity = np.eye(self.N) * avg_variance
        return Sigma_scaled_identity
    
    
    def shrinkage_covariance(self, shrink_target, shrink_intensity=0.3):
        """
        Simple shrinkage estimator.

        Parameters:
        - shrink_target: (N, N) target covariance matrix
        - shrink_intensity: λ ∈ [0, 1]

        Returns:
        - Sigma: shrunk covariance matrix
        """
        Sigma_sample = self.sample_covariance()
        if not 0 <= shrink_intensity <= 1:
            raise ValueError("Shrinkage intensity must lie in [0, 1]")
        shrink_target = _covariance_array(shrink_target, self.assets)
        if shrink_target.shape != Sigma_sample.shape:
            raise ValueError("Shrinkage target dimensions differ")
        Sigma_shrunk = shrink_intensity * shrink_target + (1 - shrink_intensity) * Sigma_sample
        return Sigma_shrunk
    
    def factor_covariance(self, factor_returns, model_type=None, config_preset="default", custom_overrides=None, **kwargs):
        """
        Fit the factor model via regression and return the estimated covariance matrix in one step.
        """
        self.fit_factor_model_via_reg(
            factor_returns,
            model_type=model_type,
            config_preset=config_preset,
            custom_overrides=custom_overrides
        )
        return self.factor_model_covariance()
