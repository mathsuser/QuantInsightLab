

"""
Factor Model Regression Framework for Covariance Estimation. 

This module provides a comprehensive framework for estimating factor models in finance using various 
regularized regression techniques. It implements the first step of the Fama-MacBeth procedure, time series regression.

Key Features:
- Multiple regression models: OLS, Ridge, Lasso, and Elastic Net
- Cross-validation with time-series aware splitting for financial data
- Market regime analysis (crash, expansion, all periods)
- Factor loading estimation with statistical significance testing
- Finance-friendly parameter naming (lambda_hat, lambda) with sklearn compatibility
- Automatic hyperparameter tuning using TimeSeriesSplit cross-validation
- Comprehensive model diagnostics (R², adjusted R², residuals, fit statistics)

Classes:
- RegressionModel: Main class for factor model estimation and analysis
- ModelType: Enum for supported regression types (OLS, Ridge, Lasso, ElasticNet)
- RegressionConfig: Configuration for model fitting and analysis options
- ModelParams: Finance-friendly parameter specifications with default values
- CVParams: Cross-validation parameters for hyperparameter optimization
- MarketRegime: Enum for different market conditions analysis

Usage:
    # Basic factor model estimation
    model = RegressionModel(model_type=ModelType.RIDGE, config=config)
    model.fit_with_stats(factor_returns, asset_returns)
    loadings = model.get_factor_loadings(factor_names)
    
    # Cross-validation for optimal parameters
    cv_results = model.cross_validate_parameters(X, y, cv_params)
    
The module is designed for quantitative finance applications, particularly for:
- Factor model estimation in portfolio construction
- Risk factor exposure analysis
- Academic research in asset pricing and factor models

Author: Fatima Ezzahra Jabiri
Date: 2025-11-04
"""

import numpy as np #for numerical array data
import pandas as pd #for tabular data
from scipy.optimize import minimize
import matplotlib.pyplot as plt #for plotting purposes
import time

import cvxpy as cp
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Lasso
from sklearn.linear_model import Ridge
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import KFold
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score, mean_squared_error

# Create default model parameters and configurations using modern Python patterns

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Any, Optional


class MarketRegime(Enum):
    """Market regime periods for factor model analysis."""
    CRASH = "crash"             # Market crash (severe rapid decline)
    EXPANSION = "expansion"     # Economic expansion periods
    ALL = "all"                 # Use all available data


# Note @dataclass decorator is used when focusing on data storage instead of methods and actions. 
# For instance, for a configuration object, a dataclass is more appropriate than a full class with methods.

class ModelType(Enum):
    """Supported regression model types."""
    OLS = "OLS"
    LASSO = "Lasso"
    RIDGE = "Ridge"
    ELASTIC_NET = "ElasticNet"
    # Add more model types as needed

@dataclass
class RegressionConfig:
    """Configuration for regression model analysis."""
    market_regime: MarketRegime = MarketRegime.ALL
    return_model: bool = False
    print_loadings: bool = False
    save_model: bool = False
    fit_intercept: bool = False  # True for forecasting/general regression, False for APT testing
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for backwards compatibility."""
        return {
            "market_regime": self.market_regime.value,
            "return_model": self.return_model,
            "print_loadings": self.print_loadings,
            "save_model": self.save_model,
            "fit_intercept": self.fit_intercept
        }

@dataclass
class ModelParams:
    """Parameters for different regression models using finance-friendly names."""
    ols: Dict[str, Any] = field(default_factory=dict)
    lasso: Dict[str, Any] = field(default_factory=lambda: {
        'lambda_hat': 0.00001,  # λ_hat (adjusted lambda) = λ/(2*n) for consistency between the real objective function and the sklearn implementation
        'random_state': 42
    })
    ridge: Dict[str, Any] = field(default_factory=lambda: {
        'lambda': 1.0, 
        'random_state': 42
    })
    elastic_net: Dict[str, Any] = field(default_factory=lambda: {
        'lambda_hat':0.00001, 
        'l1_ratio': 0.5, 
        'random_state': 42
    })
    
    def get_params(self, model_type: ModelType) -> Dict[str, Any]:
        """
        Get parameters for specific model type.
        Translates finance-friendly names to sklearn parameter names.
        """
        finance_params = {
            ModelType.OLS: self.ols,
            ModelType.LASSO: self.lasso,
            ModelType.RIDGE: self.ridge,
            ModelType.ELASTIC_NET: self.elastic_net
        }.get(model_type, {})
        
        # Translate finance-friendly names to sklearn names
        sklearn_params = {}
        for key, value in finance_params.items():
            if key == 'lambda_hat':
                sklearn_params['alpha'] = value  # sklearn uses 'alpha' for regularization
            elif key == 'lambda':
                sklearn_params['alpha'] = value  # sklearn Ridge also uses 'alpha'
            else:
                sklearn_params[key] = value      # Keep other parameters as-is
        
        return sklearn_params


@dataclass
class CVParams:
    """Parameters for cross-validation."""
    
    ols: Dict[str, Any] = field(default_factory=lambda: {
        'n_folds': 5,
        'random_state': 42,
        'scoring': 'r2'
    })

    lasso: Dict[str, Any] = field(default_factory=lambda: {
        'max_lambda_hat': 1,  
        'n_lambda_hat': 200,
        'random_state': 42,
        'n_folds': 10,
        'scoring': 'neg_mean_squared_error',
        'n_jobs': -1
    })    

    ridge: Dict[str, Any] = field(default_factory=lambda: {
        'max_lambda': 0.1,
        'n_lambda': 100,
        'random_state': 42,
        'n_folds': 5,
        'scoring': 'neg_mean_squared_error',
        'n_jobs': -1
    })

    elastic_net: Dict[str, Any] = field(default_factory=lambda: {
        'max_lambda_hat': 1,
        'max_l1_ratio': 0.99,
        'n_lambda_hat': 100,
        'n_l1_ratio': 20,
        'random_state': 42,
        'n_folds': 5,
        'scoring': 'neg_mean_squared_error',
        'n_jobs': -1
    })

    def get_params(self, model_type: ModelType) -> Dict[str, Any]:
        """Get parameters for specific model type."""
        param_map = {
            ModelType.OLS: self.ols,
            ModelType.LASSO: self.lasso,
            ModelType.RIDGE: self.ridge,
            ModelType.ELASTIC_NET: self.elastic_net
        }
        return param_map.get(model_type, {})

# Create default instances
DEFAULT_CONFIG = RegressionConfig()
DEFAULT_MODEL_PARAMS = ModelParams()
DEFAULT_CV_PARAMS = CVParams()

class RegressionModel:

    
    """Enhanced regression model with market regime support."""
    
    def __init__(self, 
                 model_type: ModelType = ModelType.OLS, 
                 model_params: Optional[ModelParams] = None,
                 config: Optional[RegressionConfig] = None):
        """
        Initialize regression model.
        
        Parameters:
        - model_type: Type of regression model to use
        - model_params: Custom model parameters (uses defaults if None)
        - config: Analysis configuration (uses defaults if None)
        """
        self.model_type = model_type
        self.model_params = model_params or DEFAULT_MODEL_PARAMS
        self.config = config or DEFAULT_CONFIG
        self.model = self._initialize_model()
        self._residuals = None  # Store residuals from last fit

    
    @property
    def coef_(self):
        return self.model.coef_
    @property
    def intercept_(self):
        return self.model.intercept_
    

    def _initialize_model(self):
        """Initialize the sklearn model based on type and parameters."""
        params = self.model_params.get_params(self.model_type)
        params['fit_intercept'] = self.config.fit_intercept  # Use config setting for intercept
        
        if self.model_type == ModelType.OLS:
            return LinearRegression(**params)
        elif self.model_type == ModelType.LASSO:
            return Lasso(**params)
        elif self.model_type == ModelType.RIDGE:
            return Ridge(**params)
        elif self.model_type == ModelType.ELASTIC_NET:
            return ElasticNet(**params)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

    
    def get_factor_loadings(self, factor_names: list, asset_name: str = "Asset", as_dataframe: bool = True, precision: int = 4):
        """
        Return factor loadings as DataFrame (default) or NumPy array.
        Parameters:
        - factor_names: List of factor names (e.g., ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA'])
        - asset_name: Name of the asset/regression for display
        - as_dataframe: If True, returns DataFrame; else returns NumPy array
        - precision: Number of decimal places to round (DataFrame only)
        Returns:
        - pd.DataFrame or np.ndarray: Loadings
        """
        if not hasattr(self.model, 'coef_') or not hasattr(self.model, 'intercept_'):
            raise ValueError("Model must be fitted before accessing loadings. Call fit() first.")

        coefficients = self.model.coef_
        if coefficients.ndim == 1:
            if self.config.fit_intercept:
                intercept = self.model.intercept_
                loadings = np.concatenate([[intercept], coefficients])
            else:
                loadings = coefficients
            column_names = [asset_name]
        else:
            if self.config.fit_intercept:
                intercept = self.model.intercept_
                loadings = np.column_stack([intercept, coefficients.T])
            else:
                loadings = coefficients.T
            if isinstance(asset_name, list):
                column_names = asset_name
            else:
                column_names = [f"{asset_name}_{i}" for i in range(coefficients.shape[0])]

        full_factor_names = ['Alpha'] + factor_names if self.config.fit_intercept else factor_names

        if as_dataframe:
            loadings_df = pd.DataFrame(
                loadings.reshape(-1, len(full_factor_names)) if coefficients.ndim == 1 else loadings.T,
                columns=full_factor_names,
                index=column_names
            )
            return loadings_df.round(precision)
        else:
            return loadings

    
    
    def get_fit_statistics(self):
        """
        Returns all fit statistics (R², adj R², residual std, unbiased sigma^2, n_obs, n_features).
        """
        if not hasattr(self, '_last_fit_stats'):
            raise ValueError("Model must be fitted before accessing fit statistics.")
        stats = self._last_fit_stats.copy()
        # Unbiased residual variance (sigma^2)
        n = stats['n_obs']
        p = stats['n_features'] + (1 if self.config.fit_intercept else 0)
        unbiased_sigma2 = np.sum(self._residuals ** 2) / (n - p)
        stats['unbiased_residual_variance'] = unbiased_sigma2
        return stats

    def get_residuals(self) -> Optional[np.ndarray]:
        """
        Get the residuals from the last fit.
        
        Returns:
        - np.ndarray: Array of residuals if model has been fitted
        - None: If model hasn't been fitted yet
        """
        return self._residuals
    
    def display_factor_loadings(self,
                               factor_names: list,
                               asset_name: str = "Asset",
                               precision: int = 4) -> pd.DataFrame:
        """
        Display factor loadings in a readable format (prints only, returns DataFrame).
        Parameters:
        - factor_names: List of factor names (e.g., ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA'])
        - asset_name: Name of the asset/regression for display
        - precision: Number of decimal places to display
        Returns:
        - pd.DataFrame: Formatted loadings table
        """
        loadings_df = self.get_factor_loadings(factor_names, asset_name, as_dataframe=True, precision=precision)
        if self.config.print_loadings:
            print(f"\n=== Factor Loadings: {self.model_type.value} Model ===")
            print(f"Market Regime: {self.config.market_regime.value}")
            actual_params = self._get_actual_model_parameters()
            print(f"Model Parameters: {actual_params}")
            print("\nLoadings:")
            print(loadings_df)
            if hasattr(self, '_last_fit_stats'):
                print(f"\nR-squared: {self._last_fit_stats.get('r2', 'N/A'):.4f}")
                print(f"Adjusted R-squared: {self._last_fit_stats.get('adj_r2', 'N/A'):.4f}")
        return loadings_df
    
    
    
    def cross_validate_global_parameters(self, X, Y, cv_params: Optional[CVParams] = None):
        """
        Perform aggregate cross-validation to find global hyperparameters across all assets.
        
        Parameters:
        - X: Factor data (features), shape (T, K)
        - Y: Asset returns (targets), shape (T, N) for N assets
        - cv_params: Cross-validation parameters (uses defaults if None)
        
        Returns:
        - dict: Best parameters and error grid
        """
        cv_params = cv_params or DEFAULT_CV_PARAMS
        params = cv_params.get_params(self.model_type)



        if self.model_type == ModelType.LASSO:
            alphas = np.logspace(np.log10(1e-6), np.log10(params['max_lambda_hat']), num=params['n_lambda_hat'])
            param_grid = {'alpha': alphas}
            base_model = Lasso(random_state=params['random_state'], fit_intercept=True)
        elif self.model_type == ModelType.RIDGE:
            alphas = np.logspace(np.log10(1e-6), np.log10(params['max_lambda']), num=params['n_lambda'])
            param_grid = {'alpha': alphas}
            base_model = Ridge(random_state=params['random_state'], fit_intercept=True)
        elif self.model_type == ModelType.ELASTIC_NET:
            alphas = np.logspace(np.log10(1e-6), np.log10(params['max_lambda_hat']), num=params['n_lambda_hat'])
            l1_ratios = np.linspace(0.1, params['max_l1_ratio'], params['n_l1_ratio'])
            param_grid = {'alpha': alphas, 'l1_ratio': l1_ratios}
            base_model = ElasticNet(random_state=params['random_state'], fit_intercept=True)
        else:
            raise ValueError(f"Global cross-validation not implemented for {self.model_type}")

        cv_splitter = TimeSeriesSplit(n_splits=params['n_folds'])

        mean_errors = []
        if self.model_type != ModelType.ELASTIC_NET:
            param_list = param_grid['alpha']
            for alpha in param_list:
                asset_errors = []
                for ticker in Y.columns:
                    y = Y[ticker]
                    fold_errors = []
                    for train_index, val_index in cv_splitter.split(X):
                        # Consistent access: slice by train/val indices for both X and y
                        X_train, X_val = X.iloc[train_index], X.iloc[val_index]
                        y_train, y_val = y.iloc[train_index], y.iloc[val_index]
                        if self.model_type == ModelType.RIDGE:
                            model = Ridge(alpha=alpha, random_state=params['random_state'], fit_intercept=True)
                        elif self.model_type == ModelType.LASSO:
                            model = Lasso(alpha=alpha, random_state=params['random_state'], fit_intercept=True)
                        else:
                            raise ValueError(f"Unsupported model type: {self.model_type}")
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_val)
                        mse = mean_squared_error(y_val, y_pred)
                        fold_errors.append(mse)
                    asset_errors.append(np.mean(fold_errors))
                mean_errors.append(np.mean(asset_errors))

            best_idx = np.argmin(mean_errors)
            best_alpha = param_list[best_idx]
            best_params = {'alpha': best_alpha}
            error_grid = dict(zip(param_list, mean_errors))
            return {'best_params': best_params, 'error_grid': error_grid}
        else:
            alphas = param_grid['alpha']
            l1_ratios = param_grid['l1_ratio']
            error_grid = {}
            best_score = np.inf
            best_params = None
            for alpha in alphas:
                for l1_ratio in l1_ratios:
                    asset_errors = []
                    for ticker in Y.columns:
                        y = Y[ticker]
                        fold_errors = []
                        for train_index, val_index in cv_splitter.split(X):
                            X_train, X_val = X.iloc[train_index], X.iloc[val_index]
                            y_train, y_val = y.iloc[train_index], y.iloc[val_index]
                            model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=params['random_state'], fit_intercept=True)
                            model.fit(X_train, y_train)
                            y_pred = model.predict(X_val)
                            mse = mean_squared_error(y_val, y_pred)
                            fold_errors.append(mse)
                        asset_errors.append(np.mean(fold_errors))
                    mean_error = np.mean(asset_errors)
                    error_grid[(alpha, l1_ratio)] = mean_error
                    if mean_error < best_score:
                        best_score = mean_error
                        best_params = {'alpha': alpha, 'l1_ratio': l1_ratio}
            return {'best_params': best_params, 'error_grid': error_grid}

    def fit_with_stats(self, X, y, calculate_stats: bool = True):
        """
        Enhanced fit method that calculates and stores additional statistics.
        
        Parameters:
        - X: Factor data (features)
        - y: Return data (target)
        - calculate_stats: Whether to calculate R-squared and other stats
        
        Returns:
        - self: Fitted model with residuals
        """
        # Fit the model
        self.model.fit(X, y)
        
        # Calculate predictions and store residuals
        y_pred = self.model.predict(X)
        self._residuals = y - y_pred  # Store residuals
        
        # Calculate additional statistics if requested
        if calculate_stats:
            # Calculate R-squared using stored residuals
            ss_res = np.sum(self._residuals ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1 - (ss_res / ss_tot)
            
            # Calculate Adjusted R-squared
            n = X.shape[0]  # number of observations
            p = X.shape[1]  # number of features
            adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
            
            # Store statistics including residual std
            self._last_fit_stats = {
                'r2': r2,
                'adj_r2': adj_r2,
                'n_obs': n,
                'n_features': p,
                'residual_std': self._residuals.std()  # Add residual std
            }
        
        return self
    
    def fit(self, X, y):
        """Simple fit method for backwards compatibility."""
        return self.fit_with_stats(X, y, calculate_stats=False)
    
    def predict(self, X):
        """Make predictions on new data."""
        return self.model.predict(X)
    

    
    def _get_actual_model_parameters(self) -> Dict[str, Any]:
        """
        Get the actual parameters used by the fitted model.
        Shows CV-optimized parameters if cross-validation was used.
        """
        if not hasattr(self.model, 'get_params'):
            return {}
        
        # Get actual sklearn parameters from the fitted model
        sklearn_params = {}
        if hasattr(self.model, 'alpha'):
            sklearn_params['alpha'] = self.model.alpha
        # Only include l1_ratio for ElasticNet
        if hasattr(self.model, 'l1_ratio') and self.model_type == ModelType.ELASTIC_NET:
            sklearn_params['l1_ratio'] = self.model.l1_ratio
        if hasattr(self.model, 'random_state'):
            sklearn_params['random_state'] = self.model.random_state
        
        # Convert sklearn params back to finance-friendly names and format numbers
        finance_params = {}
        for key, value in sklearn_params.items():
            if key == 'alpha':
                if self.model_type in [ModelType.LASSO, ModelType.ELASTIC_NET]:
                    # Format lambda_hat to 6 decimal places
                    finance_params['lambda_hat'] = round(float(value), 6)
                elif self.model_type == ModelType.RIDGE:
                    # Format lambda to 6 decimal places
                    finance_params['lambda'] = round(float(value), 6)
            elif key == 'l1_ratio':
                # Format l1_ratio to 3 decimal places
                finance_params['l1_ratio'] = round(float(value), 3)
            else:
                # Keep other parameters as-is (like random_state)
                finance_params[key] = value
        
        return finance_params

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current model configuration."""
        info = {
            "model_type": self.model_type.value,
            "parameters": self.model_params.get_params(self.model_type),
            "config": self.config.to_dict(),
            "market_regime": self.config.market_regime.value
        }
        
        # Add fit statistics if available
        if hasattr(self, '_last_fit_stats'):
            info["fit_statistics"] = self._last_fit_stats
        
        return info
    
    # Implement the cross validation framework

    def cross_validate_parameters(self, X, y, cv_params: Optional[CVParams] = None):
        """
        Perform cross-validation to find optimal hyperparameters.
        
        Parameters:
        - X: Factor data (features)
        - y: Return data (target)
        - cv_params: Cross-validation parameters (uses defaults if None)
        
        Returns:
        - dict: Best parameters and CV results
        """
        cv_params = cv_params or DEFAULT_CV_PARAMS
        params = cv_params.get_params(self.model_type)

        
        if self.model_type == ModelType.LASSO:
            # Create lambda_hat grid (course-consistent)
            alphas = np.logspace(np.log10(1e-6), np.log10(params['max_lambda_hat']),
                            num=params['n_lambda_hat'])
            param_grid = {'alpha': alphas}
            base_model = Lasso(random_state=params['random_state'], fit_intercept=True)
            
        elif self.model_type == ModelType.RIDGE:
            print("Ridge CV params:", params['max_lambda'], params['n_lambda'])
            alphas = np.logspace(np.log10(1e-6), np.log10(params['max_lambda']), 
                               num=params['n_lambda'])
            param_grid = {'alpha': alphas}
            base_model = Ridge(random_state=params['random_state'], fit_intercept=True)
            
        elif self.model_type == ModelType.ELASTIC_NET:
            alphas = np.logspace(np.log10(1e-6), np.log10(params['max_lambda_hat']),
                               num=params['n_lambda_hat'])
            l1_ratios = np.linspace(0.1, params['max_l1_ratio'], params['n_l1_ratio'])
            param_grid = {'alpha': alphas, 'l1_ratio': l1_ratios}
            base_model = ElasticNet(random_state=params['random_state'], fit_intercept=True)
            
        else:
            raise ValueError(f"Cross-validation not implemented for {self.model_type}")
        
        # Use TimeSeriesSplit for financial data
        cv_splitter = TimeSeriesSplit(n_splits=params['n_folds'])
        
        # Perform GridSearchCV
        clf = GridSearchCV(
            base_model, 
            param_grid, 
            cv=cv_splitter, 
            refit=True,
            scoring=params['scoring'],  # Use configurable scoring method
            n_jobs=params['n_jobs']  # Use all available CPU cores for parallelization
        )
        
        clf.fit(X, y)
        
        # Update model with best parameters
        self.model = clf.best_estimator_
        
        # Recalculate R² and adjusted R² with the best model
        y_pred = self.model.predict(X)
        self._residuals = y - y_pred  # Store residuals for consistency
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        
        # Calculate Adjusted R-squared
        n = X.shape[0]  # number of observations
        p = X.shape[1]  # number of features
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
        
        # Store updated statistics
        self._last_fit_stats = {
            'r2': r2,
            'adj_r2': adj_r2,
            'n_obs': n,
            'n_features': p,
            'residual_std': self._residuals.std()  # Add residual std for consistency
        }
        
        # Store CV results
        self._cv_results = {
            'best_params': clf.best_params_,
            'best_score': clf.best_score_,
            'cv_results': clf.cv_results_
        }
        
        if self.config.print_loadings:
            print(f"\nBest lambda_hat = {clf.best_params_['alpha']:.6f}")
            # The existing display_factor_loadings will work here
            if 'l1_ratio' in clf.best_params_:
                print(f"Best l1_ratio = {clf.best_params_['l1_ratio']:.3f}")
        
        return self._cv_results
    
    