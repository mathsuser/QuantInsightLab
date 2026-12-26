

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
                loadings = np.vstack([intercept, coefficients.T])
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
            return loadings_df if precision is None else loadings_df.round(precision)
        else:
            return loadings

    
    
    def get_fit_statistics(self):
        """
        Returns all fit statistics (R², adj R², residual std, unbiased sigma^2, n_obs, n_features).
        """
        if not hasattr(self, '_last_fit_stats'):
            raise ValueError("Model must be fitted before accessing fit statistics.")
        return self._last_fit_stats.copy()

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
                if self.model_type == ModelType.OLS:
                    basis = "centred" if self.model.fit_intercept else "uncentred"
                    print(f"Adjusted R-squared ({basis}): {self._last_fit_stats['adj_r2']:.4f}")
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
        self._check_inputs(X, Y)
        if not isinstance(Y, pd.DataFrame) or not Y.columns.is_unique or Y.empty:
            raise ValueError("Global CV needs distinct asset columns")
        scores = []
        for asset in Y:
            search = self._search(cv_params)
            search.fit(X, Y[asset])
            scores.append(search.cv_results_["mean_test_score"])
        # sklearn maximises scores. Negation retains the original MSE error grid.
        errors = -np.mean(scores, axis=0)
        if not np.isfinite(errors).all():
            raise ValueError("Undefined cross-validation score")
        grid = search.cv_results_["params"]
        keys = [(g["alpha"], g["l1_ratio"]) if "l1_ratio" in g else g["alpha"] for g in grid]
        return {"best_params": grid[np.argmin(errors)], "error_grid": dict(zip(keys, errors))}

    @staticmethod
    def _check_inputs(X, y):
        if isinstance(X, (pd.DataFrame, pd.Series)):
            if not X.index.is_unique or not X.index.is_monotonic_increasing:
                raise ValueError("Expected unique chronological observations")
            if isinstance(y, (pd.DataFrame, pd.Series)) and not X.index.equals(y.index):
                raise ValueError("Factor and return dates differ")
        if len(X) != len(y) or not np.isfinite(np.asarray(X)).all() or not np.isfinite(np.asarray(y)).all():
            raise ValueError("Expected finite paired observations")

    def _record_fit(self, X, y, calculate_stats=True):
        self.__dict__.pop("_last_fit_stats", None)
        prediction = self.model.predict(X)
        if prediction.ndim == 1 and np.ndim(y) == 2 and y.shape[1] == 1:
            y = y.iloc[:, 0] if isinstance(y, pd.DataFrame) else np.asarray(y).ravel()
        self._residuals = (np.asarray(y) if isinstance(y, list) else y) - prediction
        if not calculate_stats:
            return
        n, k = X.shape
        intercept = self.model.fit_intercept
        design = np.column_stack((np.ones(n), X)) if intercept else np.asarray(X)
        rank = np.linalg.matrix_rank(design)
        rss = np.sum(np.square(np.asarray(self._residuals)), axis=0)
        values = np.asarray(y, dtype=float)
        centered = np.sum((values - values.mean(axis=0))**2, axis=0)
        centered = np.where(np.ptp(values, axis=0) == 0, 0, centered)
        total = np.sum(values**2, axis=0)

        def score(denominator):
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(denominator > 0, 1 - rss / denominator, np.nan)[()]

        r2 = score(centered)
        uncentered = score(total)
        adjusted = variance = np.nan
        # Classical OLS degrees of freedom use the rank of the fitted design.
        # Penalised fits have different effective degrees of freedom.
        if self.model_type == ModelType.OLS and n > rank:
            variance = rss / (n - rank)
            base = r2 if intercept else uncentered
            adjusted = 1 - (1 - base) * (n - int(intercept)) / (n - rank)
        self._last_fit_stats = {
            "r2": r2, "uncentered_r2": uncentered, "adj_r2": adjusted,
            "unbiased_residual_variance": variance, "n_obs": n, "n_features": k,
            "design_rank": rank, "residual_mse": rss / n,
            "residual_std": np.std(self._residuals, axis=0, ddof=1) if n > 1 else np.nan,
        }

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
        self._check_inputs(X, y)
        self.model.fit(X, y)
        self._record_fit(X, y, calculate_stats)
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
            "parameters": self.model.get_params(),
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
        self._check_inputs(X, y)
        clf = self._search(cv_params)
        clf.fit(X, y)
        if not np.isfinite(clf.best_score_):
            raise ValueError("Undefined cross-validation score")
        self.model = clf.best_estimator_
        self._record_fit(X, y)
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

    def _search(self, cv_params):
        params = (cv_params or DEFAULT_CV_PARAMS).get_params(self.model_type)
        if self.model_type == ModelType.OLS:
            raise ValueError("OLS has no penalty to tune")
        name = "lambda" if self.model_type == ModelType.RIDGE else "lambda_hat"
        grid = {"alpha": np.logspace(-6, np.log10(params["max_" + name]), params["n_" + name])}
        if self.model_type == ModelType.ELASTIC_NET:
            grid["l1_ratio"] = np.linspace(0.1, params["max_l1_ratio"], params["n_l1_ratio"])
        model = self._initialize_model()
        model.set_params(random_state=params["random_state"])
        return GridSearchCV(model, grid, cv=TimeSeriesSplit(params["n_folds"]),
                            scoring=params["scoring"], n_jobs=params["n_jobs"],
                            refit=True, error_score="raise")
