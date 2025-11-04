"""
Configuration factory for regression model analysis.
Provides standardized configuration presets and systematic parameter management.
"""

from typing import Optional, Dict, Any, Literal
from .Regression_models import RegressionConfig, ModelParams, CVParams, MarketRegime

ConfigPreset = Literal["default", "aggressive_regularization", "light_regularization", "research", "production"]

class RegressionConfigFactory:
    """Factory for creating standardized regression configuration combinations."""
    
    @staticmethod
    def create_config_set(
        preset: ConfigPreset = "default",
        custom_overrides: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Create a complete configuration set with named presets.
        
        Parameters:
        - preset: Named configuration preset
        - custom_overrides: Dict to override specific parameters
        
        Returns:
        - Dict containing 'regression_config', 'model_params', 'cv_params'
        """
        presets = {
            "default": {
                "regression_config": RegressionConfig(),
                "model_params": ModelParams(),
                "cv_params": CVParams()
            },
            
            "aggressive_regularization": {
                "regression_config": RegressionConfig(
                    market_regime=MarketRegime.ALL,
                    print_loadings=True,
                    fit_intercept=False
                ),
                "model_params": ModelParams(
                    lasso={'lambda_hat': 0.001, 'random_state': 42},
                    ridge={'lambda': 10.0, 'random_state': 42},
                    elastic_net={'lambda_hat': 0.001, 'l1_ratio': 0.7, 'random_state': 42}
                ),
                "cv_params": CVParams(
                    lasso={'max_lambda_hat': 10, 'n_lambda_hat': 300, 'random_state': 42, 'n_folds': 10, 'scoring': 'neg_mean_squared_error', 'n_jobs': -1},
                    ridge={'max_lambda': 100, 'n_lambda': 200, 'random_state': 42, 'n_folds': 10, 'scoring': 'neg_mean_squared_error', 'n_jobs': -1}
                )
            },

            "light_regularization": {
                "regression_config": RegressionConfig(
                    market_regime=MarketRegime.ALL,
                    print_loadings=False,
                    fit_intercept=False
                ),
                "model_params": ModelParams(
                    lasso={'lambda_hat': 0.00001, 'random_state': 42},
                    ridge={'lambda': 0.1, 'random_state': 42},
                    elastic_net={'lambda_hat': 0.00001, 'l1_ratio': 0.3, 'random_state': 42}
                ),
                "cv_params": CVParams(
                    lasso={'max_lambda_hat': 0.1, 'n_lambda_hat': 100, 'random_state': 42, 'n_folds': 5, 'scoring': 'neg_mean_squared_error', 'n_jobs': -1},
                    ridge={'max_lambda': 1, 'n_lambda': 50, 'random_state': 42, 'n_folds': 5, 'scoring': 'neg_mean_squared_error', 'n_jobs': -1}
                )
            },

            "research": {
                "regression_config": RegressionConfig(
                    market_regime=MarketRegime.ALL,
                    print_loadings=True,
                    save_model=True,
                    fit_intercept=True
                ),
                "model_params": ModelParams(),  # Use defaults
                "cv_params": CVParams(
                    lasso={'max_lambda_hat': .0001, 'n_lambda_hat': 50, 'random_state': 42, 'n_folds': 5, 'scoring': 'neg_mean_squared_error', 'n_jobs': -1},
                    ridge={'max_lambda': 0.1, 'n_lambda': 50, 'random_state': 42, 'n_folds': 5, 'scoring': 'neg_mean_squared_error', 'n_jobs': -1},
                    elastic_net={'max_lambda_hat': 1, 'max_l1_ratio': 0.99, 'n_lambda_hat': 50, 'n_l1_ratio': 10, 'random_state': 42, 'n_folds': 15, 'scoring': 'neg_mean_squared_error', 'n_jobs': -1}
                )
            },

            "production": {
                "regression_config": RegressionConfig(
                    market_regime=MarketRegime.ALL,
                    print_loadings=False,
                    save_model=True,
                    fit_intercept=False
                ),
                "model_params": ModelParams(),
                "cv_params": CVParams(
                    # Faster CV for production
                    lasso={'max_lambda_hat': 1, 'n_lambda_hat': 50, 'random_state': 42, 'n_folds': 5, 'scoring': 'neg_mean_squared_error', 'n_jobs': -1},
                    ridge={'max_lambda': 1, 'n_lambda': 25, 'random_state': 42, 'n_folds': 5, 'scoring': 'neg_mean_squared_error', 'n_jobs': -1},
                    elastic_net={'max_lambda_hat': 1, 'max_l1_ratio': 0.99, 'n_lambda_hat': 50, 'n_l1_ratio': 10, 'random_state': 42, 'n_folds': 5, 'scoring': 'neg_mean_squared_error', 'n_jobs': -1}
                )
            }
        }
        
        config_set = presets[preset].copy()
        
        # Apply custom overrides if provided
        if custom_overrides:
            for component, overrides in custom_overrides.items():
                if component in config_set:
                    # Handle dataclass updates properly
                    current = config_set[component]
                    if hasattr(current, '__dict__'):
                        for key, value in overrides.items():
                            setattr(current, key, value)
        
        return config_set
    
    @staticmethod
    def get_configs_for_analysis(preset: ConfigPreset = "default", **overrides):
        """Convenience function for getting configs as tuple."""
        config_set = RegressionConfigFactory.create_config_set(preset, overrides)
        return (
            config_set['regression_config'], 
            config_set['model_params'], 
            config_set['cv_params']
        )
    
    @staticmethod
    def list_available_presets() -> list[str]:
        """List all available configuration presets."""
        return ["default", "aggressive_regularization", "light_regularization", "research", "production"]