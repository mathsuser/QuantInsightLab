"""
Shared utilities for all estimator types in the QuantInsightLab framework.

This module provides common data filtering and preprocessing functions that can be used
across different estimator types (returns, covariance, etc.) to ensure consistent
behavior and avoid code duplication.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Union, Optional, Dict, Any
from enum import Enum


# Import ModelType from the regression models module
try:
    from src.estimators.returns_estimators.Regression_models import RegressionModel, ModelType, ModelParams, RegressionConfig
    from src.estimators.returns_estimators.config_factory import RegressionConfigFactory

except ImportError:
    # Fallback if import fails - define ModelType locally
    class ModelType(Enum):
        OLS = "OLS"
        LASSO = "Lasso"
        RIDGE = "Ridge"
        ELASTIC_NET = "ElasticNet"


class MarketRegime(Enum):
    """Market regime periods for factor model analysis."""
    CRASH = "crash"             # Market crash (severe rapid decline)
    EXPANSION = "expansion"     # Economic expansion periods
    ALL = "all"                 # Use all available data


def get_regime_data(factor_df: pd.DataFrame, 
                   returns_df: pd.DataFrame, 
                   regime_type: str = 'all', 
                   threshold: float = 0.0) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Simple regime filtering based on market returns.
    
    This function filters both factor and returns data based on market regime conditions.
    It's designed to be used as a preprocessing step before any estimation workflow.
    
    Parameters:
    -----------
    factor_df : pd.DataFrame
        DataFrame containing factor returns with 'Mkt-RF' column for regime detection
    returns_df : pd.DataFrame  
        DataFrame containing asset returns to be filtered
    regime_type : str, default 'all'
        Type of regime to filter for:
        - 'crash': Market returns <= -threshold
        - 'expansion': Market returns >= threshold  
        - 'all': No filtering (returns all data)
    threshold : float, default 0.0
        Threshold value for regime detection (absolute value)
        
    Returns:
    --------
    Tuple[pd.DataFrame, pd.DataFrame]
        (filtered_factors, filtered_returns) - Both DataFrames filtered to the same periods
        
    Raises:
    -------
    ValueError
        If regime_type is not one of ['crash', 'expansion', 'all']
    KeyError
        If 'Mkt-RF' column is not found in factor_df
        
    Examples:
    ---------
    >>> # Filter to crash periods (market down more than 2%)
    >>> crash_factors, crash_returns = get_regime_data(
    ...     factor_df, returns_df, regime_type='crash', threshold=0.02
    ... )
    
    >>> # Filter to expansion periods (market up more than 1%) 
    >>> exp_factors, exp_returns = get_regime_data(
    ...     factor_df, returns_df, regime_type='expansion', threshold=0.01
    ... )
    
    >>> # Get all data (no filtering)
    >>> all_factors, all_returns = get_regime_data(
    ...     factor_df, returns_df, regime_type='all'
    ... )
    """
    # Validate inputs
    if 'Mkt-RF' not in factor_df.columns:
        raise KeyError("factor_df must contain 'Mkt-RF' column for regime detection")
    
    if not factor_df.index.equals(returns_df.index) or not factor_df.index.is_unique:
        raise ValueError("Regime inputs require matching unique dates")
    # Apply regime-based filtering
    if regime_type == 'crash':
        mask = factor_df['Mkt-RF'] <= -threshold
    elif regime_type == 'expansion': 
        mask = factor_df['Mkt-RF'] >= threshold
    elif regime_type == 'all':
        return factor_df, returns_df
    else:
        raise ValueError(f"Unknown regime: {regime_type}. Must be one of ['crash', 'expansion', 'all']")
    
    # Apply the mask to both DataFrames
    filtered_factors = factor_df[mask]
    filtered_returns = returns_df[mask]
    
    return filtered_factors, filtered_returns


def filter_by_volatility(data_df: pd.DataFrame, 
                        vol_column: str = None,
                        vol_threshold: float = 0.02,
                        regime_type: str = 'high') -> pd.DataFrame:
    """
    Filter data based on volatility regimes.
    
    Parameters:
    -----------
    data_df : pd.DataFrame
        DataFrame to filter
    vol_column : str, optional
        Column name to use for volatility calculation. If None, calculates rolling volatility
    vol_threshold : float, default 0.02
        Volatility threshold for filtering
    regime_type : str, default 'high'
        'high' for high volatility periods, 'low' for low volatility periods
        
    Returns:
    --------
    pd.DataFrame
        Filtered DataFrame
    """
    # Implementation placeholder - can be extended later
    if vol_column is None:
        # Calculate rolling volatility if not provided
        vol_series = data_df.std(axis=1, skipna=True)
    else:
        vol_series = data_df[vol_column]
    
    if regime_type == 'high':
        mask = vol_series >= vol_threshold
    elif regime_type == 'low':
        mask = vol_series <= vol_threshold
    else:
        raise ValueError(f"Unknown volatility regime: {regime_type}")
    
    return data_df[mask]


def align_data(*dataframes: pd.DataFrame) -> Tuple[pd.DataFrame, ...]:
    """
    Align multiple DataFrames to have the same index (intersection of all indices).
    
    Parameters:
    -----------
    *dataframes : pd.DataFrame
        Variable number of DataFrames to align
        
    Returns:
    --------
    Tuple[pd.DataFrame, ...]
        Tuple of aligned DataFrames with common index
        
    Examples:
    ---------
    >>> aligned_factors, aligned_returns = align_data(factor_df, returns_df)
    """
    if len(dataframes) < 2:
        return dataframes
    
    # Find common index across all DataFrames
    common_index = dataframes[0].index
    for df in dataframes[1:]:
        common_index = common_index.intersection(df.index)
    
    # Return aligned DataFrames
    return tuple(df.loc[common_index] for df in dataframes)


def validate_data(factor_df: pd.DataFrame, 
                 returns_df: pd.DataFrame,
                 required_factor_columns: list = None) -> bool:
    """
    Validate that DataFrames have the required structure for estimation.
    
    Parameters:
    -----------
    factor_df : pd.DataFrame
        Factor data to validate
    returns_df : pd.DataFrame
        Returns data to validate  
    required_factor_columns : list, optional
        List of required column names in factor_df
        
    Returns:
    --------
    bool
        True if validation passes
        
    Raises:
    -------
    ValueError
        If validation fails
    """
    # Check for datetime index
    if not isinstance(factor_df.index, pd.DatetimeIndex):
        raise ValueError("factor_df must have DatetimeIndex")
    if not isinstance(returns_df.index, pd.DatetimeIndex):
        raise ValueError("returns_df must have DatetimeIndex")
    
    # Check for required columns
    if required_factor_columns:
        missing_cols = set(required_factor_columns) - set(factor_df.columns)
        if missing_cols:
            raise ValueError(f"factor_df missing required columns: {missing_cols}")
    
    return True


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

    loadings_df = model.get_factor_loadings(
        factor_names=factor_names,
        asset_name=asset,
        as_dataframe=True, precision=None
    )
    residuals = model.get_residuals()
    residual_std = np.std(residuals, ddof=1)
    sse = (residuals ** 2).sum()
    fit_stats = model.get_fit_statistics() if hasattr(model, 'get_fit_statistics') else {}
    r2 = fit_stats.get('r2', None)

    results = {
        "loadings": loadings_df,
        "residual_std": residual_std,
        "sse": sse,
        "r2": r2
    }
    return results


# Plotting utilities for cross-validation analysis


def _plot_elasticnet_2d_cv_results(model, X, y, cv_params, figsize, show_plot, factor_names):
    """
    Specialized 2D visualization for ElasticNet cross-validation results.
    
    Creates a 2D heatmap/contour plot showing CV score over (λ, ρ) parameter grid.
    """
    # Run cross-validation
    cv_results = model.cross_validate_parameters(X, y, cv_params)
    cv_df = pd.DataFrame(cv_results['cv_results'])
    
        # Extract parameter grids - handle sklearn parameter naming conventions
    # Check which parameter column names exist (sklearn uses 'alpha' not 'lambda_hat')
    lambda_col = None
    l1_ratio_col = None
    
    for col in cv_df.columns:
        if 'alpha' in col:  # sklearn uses 'param_alpha' for regularization strength
            lambda_col = col
        elif 'l1_ratio' in col:
            l1_ratio_col = col
    
    if lambda_col is None or l1_ratio_col is None:
        # Fallback - just return the cv_results for now
        print("Warning: ElasticNet 2D parameters not found, falling back to basic output.")
        print(f"Available columns: {cv_df.columns.tolist()}")
        return {'cv_results': cv_results, 'error': 'ElasticNet 2D parameters not found'}
    
    lambda_values = cv_df[lambda_col].unique()
    l1_ratio_values = cv_df[l1_ratio_col].unique()
    
    # Create 2D grid of scores
    score_grid = np.zeros((len(l1_ratio_values), len(lambda_values)))
    std_grid = np.zeros((len(l1_ratio_values), len(lambda_values)))
    
    for i, l1_ratio in enumerate(l1_ratio_values):
        for j, lambda_val in enumerate(lambda_values):
            mask = (cv_df[lambda_col] == lambda_val) & (cv_df[l1_ratio_col] == l1_ratio)
            if mask.any():
                score_grid[i, j] = cv_df[mask]['mean_test_score'].iloc[0]
                std_grid[i, j] = cv_df[mask]['std_test_score'].iloc[0]
    
    if show_plot:
        # Single contour plot with uncertainty - adjust figsize for single plot
        fig, ax = plt.subplots(1, 1, figsize=(figsize[0]//2, figsize[1]))
        
        # Get best parameters for marking
        best_params = cv_results['best_params']
        # Handle sklearn parameter naming (alpha vs lambda_hat)
        best_alpha = best_params.get('alpha', best_params.get('lambda_hat', 0))
        best_l1_ratio = best_params.get('l1_ratio', 0.5)
        
        # Contour plot with uncertainty
        X_grid, Y_grid = np.meshgrid(np.log10(lambda_values), l1_ratio_values)
        contour = ax.contour(X_grid, Y_grid, score_grid, levels=15, colors='black', alpha=0.4, linewidths=0.5)
        contourf = ax.contourf(X_grid, Y_grid, score_grid, levels=15, cmap='viridis', alpha=0.8)
        
        # Add uncertainty as contour lines
        uncertainty_contour = ax.contour(X_grid, Y_grid, std_grid, levels=5, colors='red', alpha=0.6, linestyles='--')
        ax.clabel(uncertainty_contour, inline=True, fontsize=8, fmt='±%.3f')
        
        ax.set_xlabel('log₁₀(λ) - Lambda (Regularization Strength)')
        ax.set_ylabel('ρ - L1 Ratio (ElasticNet Mixing)')
        ax.set_title('ElasticNet Performance Landscape with Uncertainty')
        
        # Mark best parameters on contour plot
        best_log_lambda = np.log10(best_alpha)
        ax.scatter(best_log_lambda, best_l1_ratio, 
                   color='red', s=100, marker='x', linewidth=3, zorder=10)
        ax.text(best_log_lambda, best_l1_ratio + 0.05, 
                f'Best: λ={best_alpha:.2e}, ρ={best_l1_ratio:.2f}',
                ha='center', va='bottom', color='white', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='red', alpha=0.8))
        
        # Add colorbar for contour plot
        cbar = plt.colorbar(contourf, ax=ax)
        cbar.set_label('Cross-Validation Score')
        
        plt.tight_layout()
        plt.show()
    
    # Print summary
    best_score = cv_results['best_score']
    best_params = cv_results['best_params']
    # Handle sklearn parameter naming
    best_alpha = best_params.get('alpha', best_params.get('lambda_hat', 0))
    best_l1_ratio = best_params.get('l1_ratio', 0.5)
    
    print(f"ElasticNet Cross-Validation Results Summary:")
    print(f"=" * 50)
    print(f"Best Lambda (λ): {best_alpha:.6f}")
    print(f"Best L1 Ratio (ρ): {best_l1_ratio:.3f}")
    print(f"Best CV Score: {best_score:.4f}")
    print(f"Parameter Grid: {len(lambda_values)} λ × {len(l1_ratio_values)} ρ = {len(lambda_values) * len(l1_ratio_values)} combinations")
    
    return {
        'cv_results': cv_results,
        'score_grid': score_grid,
        'std_grid': std_grid,
        'lambda_values': lambda_values,
        'l1_ratio_values': l1_ratio_values,
        'best_params': {'lambda_hat': best_alpha, 'l1_ratio': best_l1_ratio},  # Convert back to finance naming
        'best_score': best_score
    }

def plot_cv_results(model, X, y, cv_params, 
                   param_name: str = 'alpha',
                   param_display_name: str = 'Lambda',
                   scoring_display_name: str = 'Cross-Validation Score',
                   figsize: tuple = (20, 10),
                   show_plot: bool = True,
                   include_coefficient_paths: bool = True,
                   factor_names: list = None) -> Dict[str, Any]:
    """
    Cross-validation plotting function that handles both 1D and 2D parameter spaces for regression models.
    
    This function works with any regression model that has a cross_validate_parameters method
    and returns results compatible with sklearn's GridSearchCV format.

    For ElasticNet models with 2D parameter space (lambda_hat, l1_ratio), this function
    creates a specialized 2D heatmap visualization instead of the standard 5-plot layout.

    Parameters:
    -----------
    model : RegressionModel
        Model instance with cross_validate_parameters method
    X : pd.DataFrame or np.array
        Feature matrix
    y : pd.Series or np.array  
        Target variable
    cv_params : CVParams
        Cross-validation parameters
    param_name : str, default 'alpha'
        Parameter name in CV results (usually 'alpha' for regularization)
    param_display_name : str, default 'Lambda'
        Display name for parameter in plots
    scoring_display_name : str, default 'Cross-Validation Score'
        Display name for scoring metric in plots
    figsize : tuple, default (20, 10)
        Figure size for matplotlib plots
    show_plot : bool, default True
        Whether to display the plot
    include_coefficient_paths : bool, default True
        Whether to calculate coefficient paths for regularization analysis
    factor_names : list, optional
        Names of factors/features (required if include_coefficient_paths=True)
        
    Returns:
    --------
    Dict[str, Any]
        Dictionary containing CV results and plotting data
        
    Examples:
    ---------
    >>> # Basic usage
    >>> results = plot_cv_results(model, X, y, cv_params)
    
    >>> # Include coefficient paths for regularization analysis
    >>> results = plot_cv_results(
    ...     model, X, y, cv_params,
    ...     include_coefficient_paths=True,
    ...     factor_names=['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']
    ... )
    """
    # Check if this is ElasticNet with 2D parameter space
    if model.model_type == ModelType.ELASTIC_NET:
        return _plot_elasticnet_2d_cv_results(model, X, y, cv_params, figsize, show_plot, factor_names)
    
    # Continue with standard 1D parameter visualization for other models
    
    # Run cross-validation
    cv_results = model.cross_validate_parameters(X, y, cv_params)

    # Extract results
    cv_df = pd.DataFrame(cv_results['cv_results'])
    
    # Prepare plotting data
    param_key = f'param_{param_name}'
    if param_key not in cv_df.columns:
        # Fallback to first param column if specified param not found
        param_cols = [col for col in cv_df.columns if col.startswith('param_')]
        if param_cols:
            param_key = param_cols[0]
            param_name = param_key.replace('param_', '')
        else:
            raise ValueError(f"No parameter columns found in CV results")
    
    param_values = cv_df[param_key].values
    mean_scores = cv_df['mean_test_score']
    std_scores = cv_df['std_test_score']
    
    # Get best parameter value
    best_param_value = cv_results['best_params'][param_name]

    if show_plot:
        # Create 2x3 subplot layout for 5 plots
        fig = plt.figure(figsize=(figsize[0], figsize[1] * 1.2))  # Increase height for 5 plots
        ax1 = plt.subplot(2, 3, 1)
        ax2 = plt.subplot(2, 3, 2)
        ax3 = plt.subplot(2, 3, 3)
        ax4 = plt.subplot(2, 3, 4)
        ax5 = plt.subplot(2, 3, 5)
        
        # Plot 1: CV scores vs parameter
        ax1.semilogx(param_values, mean_scores, 'o-', label=scoring_display_name, alpha=0.8)
        ax1.fill_between(param_values, mean_scores - std_scores, mean_scores + std_scores, 
                        alpha=0.2, label='±1 Std Dev')
        ax1.axvline(best_param_value, color='red', linestyle='--', alpha=0.8,
                   label=f'Best {param_display_name} = {best_param_value:.6f}')
        
        ax1.set_xlabel(f'{param_display_name} (Regularization Strength)')
        ax1.set_ylabel(scoring_display_name)
        ax1.set_title(f'Plot 1: {scoring_display_name} vs {param_display_name}')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Score distribution for best parameter (original - fold bars)
        best_idx = cv_df['rank_test_score'] == 1
        best_fold_scores = cv_df[best_idx].iloc[0]
        
        n_folds = cv_params.get_params(model.model_type)['n_folds']
        fold_scores = []
        for i in range(n_folds):
            fold_scores.append(best_fold_scores[f'split{i}_test_score'])
        
        ax2.bar(range(len(fold_scores)), fold_scores, alpha=0.7, color='skyblue')
        ax2.axhline(np.mean(fold_scores), color='red', linestyle='--', alpha=0.8, 
                   label=f'Mean = {np.mean(fold_scores):.4f}')
        ax2.set_xlabel('Fold Number')
        ax2.set_ylabel(scoring_display_name)
        ax2.set_title(f'Plot 2: Scores Across Folds (Best {param_display_name})')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Score distribution per α (box plots across all parameter values)
        # Select subset of parameter values for cleaner visualization
        n_params_to_show = min(12, len(param_values))  # Show max 12 parameters
        step = max(1, len(param_values) // n_params_to_show)
        selected_indices = range(0, len(param_values), step)

        # Prepare data for box plots
        box_data = []
        box_labels = []

        for idx in selected_indices:
            row = cv_df.iloc[idx]
            fold_scores = [row[f'split{i}_test_score'] for i in range(n_folds)]
            box_data.append(fold_scores)
            param_val = param_values[idx]
            box_labels.append(f'{param_val:.1e}')

        # Create box plot
        bp = ax3.boxplot(box_data, tick_labels=box_labels, patch_artist=True)

        # Color boxes with gradient (darker = better performance)
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(bp['boxes'])))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        # Highlight the best parameter box if it's in our selection
        best_param_indices = [i for i, idx in enumerate(selected_indices) 
                             if abs(param_values[idx] - best_param_value) < 1e-10]
        if best_param_indices:
            best_box_idx = best_param_indices[0]
            bp['boxes'][best_box_idx].set_facecolor('gold')
            bp['boxes'][best_box_idx].set_edgecolor('red')
            bp['boxes'][best_box_idx].set_linewidth(3)

        ax3.set_xlabel(f'{param_display_name} Values')
        ax3.set_ylabel(scoring_display_name)
        ax3.set_title(f'Plot 3: CV Score Distribution Across {param_display_name} Values')
        ax3.tick_params(axis='x', rotation=45)
        ax3.grid(True, alpha=0.3)

        # Add text annotation for best parameter
        if best_param_indices:
            ax3.text(0.02, 0.98, f'Best: {best_param_value:.1e}', 
                     transform=ax3.transAxes, fontsize=10, 
                     verticalalignment='top', bbox=dict(boxstyle='round', facecolor='gold', alpha=0.7))
        
        # Plot 4: Coefficient Paths (factor names vs lambda values)
        if include_coefficient_paths and factor_names and model.model_type.value != 'OLS':
            try:
                # Calculate coefficient paths using our helper function
                coef_results = _calculate_coefficient_paths(
                    model=model, 
                    X=X, 
                    y=y, 
                    factor_names=factor_names, 
                    cv_params=cv_params
                )
                
                # Extract data
                coef_matrix = coef_results['coefficient_matrix']
                lambda_range = coef_results['param_values']
                
                # Create heatmap of coefficient paths
                im = ax4.imshow(coef_matrix.T, aspect='auto', cmap='RdBu_r', 
                               interpolation='nearest')
                
                # Set labels
                ax4.set_xlabel(f'{param_display_name} Index (Low → High Regularization)')
                ax4.set_ylabel('Factor Names')
                ax4.set_title('Plot 4: Coefficient Paths Heatmap')
                
                # Set y-axis ticks to factor names
                ax4.set_yticks(range(len(factor_names)))
                ax4.set_yticklabels(factor_names)
                
                # Set x-axis ticks for selected lambda values
                n_ticks = min(10, len(lambda_range))
                tick_indices = np.linspace(0, len(lambda_range)-1, n_ticks, dtype=int)
                ax4.set_xticks(tick_indices)
                ax4.set_xticklabels([f'{lambda_range[i]:.1e}' for i in tick_indices], 
                                   rotation=45, ha='right')
                
                # Add colorbar
                cbar = plt.colorbar(im, ax=ax4, shrink=0.8)
                cbar.set_label('Coefficient Value')
                
                # Mark best parameter location
                best_lambda_idx = np.argmin(np.abs(lambda_range - best_param_value))
                ax4.axvline(x=best_lambda_idx, color='gold', linestyle='--', linewidth=3, alpha=0.8)
                
                # Add text annotation for best parameter
                ax4.text(0.02, 0.98, f'Best λ at index {best_lambda_idx}', 
                         transform=ax4.transAxes, fontsize=10, 
                         verticalalignment='top', 
                         bbox=dict(boxstyle='round', facecolor='gold', alpha=0.7))
                         
            except Exception as e:
                # Fallback if coefficient paths calculation fails
                ax4.text(0.5, 0.5, f'Plot 4: Coefficient Paths\n(Error: {str(e)})', 
                         ha='center', va='center', transform=ax4.transAxes, fontsize=12)
                ax4.set_title('Plot 4: Coefficient Paths (Error)')
        else:
            # Show placeholder for OLS or when coefficient paths not requested
            reason = "OLS model" if model.model_type.value == 'OLS' else "Not requested or missing factor_names"
            ax4.text(0.5, 0.5, f'Plot 4: Coefficient Paths\n({reason})', 
                     ha='center', va='center', transform=ax4.transAxes, fontsize=12)
            ax4.set_title('Plot 4: Coefficient Paths')
        
        # Plot 5: Model Complexity vs Validation Performance
        if model.model_type.value != 'OLS':
            try:
                # Calculate complexity measures using pre-computed CV results
                complexity_results = _calculate_complexity_measures(
                    model=model,
                    X=X,
                    y=y,
                    cv_params=cv_params,
                    cv_results=cv_results  # Pass pre-computed CV results to avoid redundant computation
                )
                
                # Extract data
                complexity_measure = complexity_results['complexity_measure']
                validation_scores = complexity_results['validation_scores']
                validation_std = complexity_results['validation_std']
                param_vals = complexity_results['param_values']
                best_complexity = complexity_results['best_complexity']
                best_idx = complexity_results['best_idx']
                
                # Create complexity vs performance plot
                ax5.errorbar(complexity_measure, validation_scores, yerr=validation_std, 
                            fmt='o-', alpha=0.7, capsize=3, capthick=1, label='CV Score ± Std')
                
                # Highlight best complexity point
                ax5.scatter(best_complexity, validation_scores[best_idx], 
                           color='gold', s=100, edgecolor='red', linewidth=2, 
                           label=f'Best (Complexity={best_complexity:.1f})', zorder=5)
                
                # Set labels and formatting
                complexity_label = "Effective Degrees of Freedom" if model.model_type == ModelType.RIDGE else "Number of Non-Zero Coefficients"
                ax5.set_xlabel(f'Model Complexity ({complexity_label})')
                ax5.set_ylabel(scoring_display_name)
                ax5.set_title('Plot 5: Model Complexity vs Validation Performance')
                ax5.legend()
                ax5.grid(True, alpha=0.3)
                
                # Add annotation for optimal complexity
                ax5.text(0.02, 0.98, f'Optimal Complexity: {best_complexity:.1f}', 
                         transform=ax5.transAxes, fontsize=10, 
                         verticalalignment='top', 
                         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
                
            except Exception as e:
                # Fallback if complexity measures calculation fails
                ax5.text(0.5, 0.5, f'Plot 5: Model Complexity\n(Error: {str(e)})', 
                         ha='center', va='center', transform=ax5.transAxes, fontsize=12)
                ax5.set_title('Plot 5: Model Complexity (Error)')
        else:
            # Show placeholder for OLS
            ax5.text(0.5, 0.5, 'Plot 5: Model Complexity\n(OLS model - constant complexity)', 
                     ha='center', va='center', transform=ax5.transAxes, fontsize=12)
            ax5.set_title('Plot 5: Model Complexity')
        
        plt.tight_layout()
        plt.show()
    
    # Print summary
    best_score = cv_results['best_score']
    best_std = cv_df[cv_df['rank_test_score'] == 1]['std_test_score'].iloc[0]
    
    print(f"Cross-Validation Results Summary:")
    print(f"================================")
    print(f"Best {param_display_name}: {best_param_value:.6f}")
    print(f"Best CV Score: {best_score:.4f} ± {best_std:.4f}")
    print(f"Scoring Method: {cv_params.get_params(model.model_type).get('scoring', 'neg_mean_squared_error')}")
    print(f"Number of Folds: {cv_params.get_params(model.model_type)['n_folds']}")
    
    # Return comprehensive results
    result = {
        'cv_results': cv_results,
        'plotting_data': {
            'param_values': param_values,
            'mean_scores': mean_scores,
            'std_scores': std_scores,
            'best_param_value': best_param_value,
            'best_score': best_score,
            'best_std': best_std
        },
        'summary': {
            'best_param': {param_name: best_param_value},
            'best_score': best_score,
            'best_std': best_std,
            'n_folds': cv_params.get_params(model.model_type)['n_folds'],
            'scoring': cv_params.get_params(model.model_type).get('scoring', 'neg_mean_squared_error')
        }
    }
    
    # Add coefficient paths results if available
    if include_coefficient_paths and factor_names and model.model_type.value != 'OLS':
        try:
            coef_results = _calculate_coefficient_paths(
                model=model, 
                X=X, 
                y=y, 
                factor_names=factor_names, 
                cv_params=cv_params
            )
            result['coefficient_paths'] = coef_results
        except Exception as e:
            result['coefficient_paths_error'] = str(e)
    
    # Add complexity measures results if available
    if model.model_type.value != 'OLS':
        try:
            complexity_results = _calculate_complexity_measures(
                model=model,
                X=X,
                y=y,
                cv_params=cv_params,
                cv_results=cv_results  # Reuse CV results for efficiency
            )
            result['complexity_measures'] = complexity_results
        except Exception as e:
            result['complexity_measures_error'] = str(e)

    return result

    # Plot 1: Validation Curve (CV score vs the parameter range on a log scale)

    # Plot 2: Score Distribution (Bar plot of CV scores for best parameter - fold-wise)

    # Plot 3: Score Distribution (Box plot of CV scores for each parameter value)

    # Plot 4: Coefficient Paths (factor names vs lambda values - Heatmap)


    
def _calculate_complexity_measures(model: RegressionModel, X, y, cv_params, param_values=None, cv_results=None) -> Dict[str, Any]:
    """
    Helper function to calculate model complexity measures across regularization parameter values.
    
    For ElasticNet with 2D parameter space, this function handles the complexity differently
    by using the cross-validation results to extract the parameter path.
    """
    # Validate model type
    if model.model_type == ModelType.OLS:
        raise ValueError("Complexity measures not applicable for OLS")
    
    # Special handling for ElasticNet 2D parameter space
    if model.model_type == ModelType.ELASTIC_NET:
        if cv_results is None:
            cv_results = model.cross_validate_parameters(X, y, cv_params)
        
        cv_df = pd.DataFrame(cv_results['cv_results'])
        
        # Extract unique lambda values (main regularization parameter)
        lambda_values = sorted(cv_df['param_lambda_hat'].unique())
        
        # For each lambda, find the best l1_ratio and calculate complexity
        complexity_measure = []
        validation_scores = []
        validation_std = []
        
        for lambda_val in lambda_values:
            # Get all results for this lambda value
            lambda_mask = cv_df['param_lambda_hat'] == lambda_val
            lambda_results = cv_df[lambda_mask]
            
            # Find best l1_ratio for this lambda
            best_idx = lambda_results['mean_test_score'].idxmax()
            best_result = cv_df.loc[best_idx]
            
            validation_scores.append(best_result['mean_test_score'])
            validation_std.append(best_result['std_test_score'])
            
            # Calculate complexity by fitting model with best parameters for this lambda
            best_l1_ratio = best_result['param_l1_ratio']
            temp_params = ModelParams(elastic_net={
                'lambda_hat': lambda_val, 
                'l1_ratio': best_l1_ratio, 
                'random_state': 42, 
                'max_iter': 2000
            })
            
            temp_model = RegressionModel(
                model_type=model.model_type,
                model_params=temp_params,
                config=model.config
            )
            
            temp_model.fit(X, y)
            n_nonzero = np.sum(np.abs(temp_model.model.coef_) > 1e-5)
            complexity_measure.append(n_nonzero)
        
        # Find optimal complexity using the best overall result
        best_overall_idx = cv_df['rank_test_score'].idxmin()
        best_overall_result = cv_df.loc[best_overall_idx]
        best_lambda = best_overall_result['param_lambda_hat']
        best_lambda_idx = lambda_values.index(best_lambda)
        
        return {
            'complexity_measure': complexity_measure,
            'param_values': lambda_values,
            'validation_scores': validation_scores,
            'validation_std': validation_std,
            'best_complexity': complexity_measure[best_lambda_idx],
            'best_score': validation_scores[best_lambda_idx],
            'best_idx': best_lambda_idx
        }
    
    # Standard handling for 1D parameter space (Ridge, LASSO)
    # Get parameter values from cv_params if not provided
    if param_values is None:
        if cv_params is None:
            raise ValueError("cv_params must be provided to generate parameter range")
        
        cv_model_params = cv_params.get_params(model.model_type)
        
        if model.model_type == ModelType.LASSO:
            param_values = np.logspace(-12, np.log(cv_model_params['max_lambda_hat']), 
                                     base=np.exp(1), num=cv_model_params['n_lambda_hat'])
        elif model.model_type == ModelType.RIDGE:
            param_values = np.logspace(-6, np.log(cv_model_params['max_lambda']), 
                                     base=np.exp(1), num=cv_model_params['n_lambda'])
    
    # Get base model parameters for ElasticNet l1_ratio
    base_params = model.model_params.get_params(model.model_type)
    
    if model.model_type == ModelType.RIDGE:
        # Calculate Effective Degrees of Freedom analytically
        # Ensure X is numpy array to avoid pandas alignment issues
        X_array = np.array(X) if hasattr(X, 'values') else X
        XtX = X_array.T @ X_array
        n_obs = X_array.shape[0]
        complexity_measure = []
        
        for lambda_val in param_values:
            # EDF = trace(X(X'X + λI)^(-1)X')
            regularized_matrix = XtX + lambda_val * np.eye(X_array.shape[1])
            hat_matrix = X_array @ np.linalg.inv(regularized_matrix) @ X_array.T
            edf = np.trace(hat_matrix)
            complexity_measure.append(edf)
    
    else:  # LASSO - count non-zero coefficients using RegressionModel
        complexity_measure = []
        
        for param_val in param_values:
            # Create new model parameters for this iteration
            temp_params = ModelParams(lasso={'lambda_hat': param_val, 'random_state': 42, 'max_iter': 2000})
            
            # Create temporary RegressionModel instance
            temp_model = RegressionModel(
                model_type=model.model_type,
                model_params=temp_params,
                config=model.config
            )
            
            # Fit and count non-zero coefficients
            temp_model.fit(X, y)
            n_nonzero = np.sum(np.abs(temp_model.model.coef_) > 1e-5)
            complexity_measure.append(n_nonzero)
    
    # Use pre-computed CV results if available, otherwise run CV
    if cv_results is None:
        cv_results = model.cross_validate_parameters(X, y, cv_params)
    
    cv_df = pd.DataFrame(cv_results['cv_results'])
    
    # Extract validation scores and compute statistics
    val_scores = cv_df['mean_test_score'].values
    val_std = cv_df['std_test_score'].values
    
    # Find optimal complexity
    best_idx = np.argmax(val_scores)
    best_complexity = complexity_measure[best_idx]
    best_score = val_scores[best_idx]
    
    return {
        'complexity_measure': complexity_measure,
        'param_values': param_values,
        'validation_scores': val_scores,
        'validation_std': val_std,
        'best_complexity': best_complexity,
        'best_score': best_score,
        'best_idx': best_idx
    }



def _calculate_coefficient_paths(model: RegressionModel, X, y, factor_names, param_values=None, cv_params=None):
    """
    Helper function to calculate coefficient paths across parameter values.
    
    Parameters:
    -----------
    model : RegressionModel
        Model instance
    X, y : array-like
        Features and target data
    param_values : array-like, optional
        Parameter values to test. If None, will use cv_params to generate range
    cv_params : CVParams, optional
        Cross-validation parameters to generate parameter range
    factor_names : list
        Names of factors/features
        
    Returns:
    --------
    Dict[str, Any]
        Dictionary containing coefficient matrix and analysis
    """
    
    # Validate model type
    supported_types = ['Lasso', 'Ridge', 'ElasticNet']
    if str(model.model_type.value) not in supported_types:
        raise ValueError(f"Coefficient paths not supported for {model.model_type}")
    
    # Get parameter values from cv_params if not provided
    if param_values is None:
        if cv_params is None:
            raise ValueError("Either param_values or cv_params must be provided")
        
        cv_model_params = cv_params.get_params(model.model_type)
        
        if model.model_type == ModelType.LASSO:
            param_values = np.logspace(-12, np.log(cv_model_params['max_lambda_hat']), 
                                     base=np.exp(1), num=cv_model_params['n_lambda_hat'])
        elif model.model_type == ModelType.RIDGE:
            param_values = np.logspace(-6, np.log(cv_model_params['max_lambda']), 
                                     base=np.exp(1), num=cv_model_params['n_lambda'])
        elif model.model_type == ModelType.ELASTIC_NET:
            param_values = np.logspace(-6, np.log(cv_model_params['max_lambda_hat']), 
                                     base=np.exp(1), num=cv_model_params['n_lambda_hat'])
        
    # Initialize coefficient matrix
    n_features = len(factor_names)
    n_params = len(param_values)
    coef_matrix = np.zeros((n_params, n_features))

    # Get base model parameters for ElasticNet l1_ratio
    base_params = model.model_params.get_params(model.model_type)
    
    # Fit models across parameter range using RegressionModel class
    for i, param_val in enumerate(param_values):
        # Create new model parameters for this iteration
        if model.model_type == ModelType.LASSO:
            temp_params = ModelParams(lasso={'lambda_hat': param_val, 'random_state': 42, 'max_iter': 2000})
        elif model.model_type == ModelType.RIDGE:
            temp_params = ModelParams(ridge={'lambda': param_val, 'random_state': 42})
        elif model.model_type == ModelType.ELASTIC_NET:
            l1_ratio = base_params.get('l1_ratio', 0.5)
            temp_params = ModelParams(elastic_net={'lambda_hat': param_val, 'l1_ratio': l1_ratio, 'random_state': 42, 'max_iter': 2000})
        
        # Create temporary RegressionModel instance
        temp_model = RegressionModel(
            model_type=model.model_type,
            model_params=temp_params,
            config=model.config
        )
        
        # Fit and extract coefficients
        temp_model.fit(X, y)
        coef_matrix[i, :] = temp_model.model.coef_
    
    # Analyze robustness and sensitivity
    high_reg_coefs = np.abs(coef_matrix[-5:, :])  # Last 5 parameter values
    robust_features = np.mean(high_reg_coefs, axis=0)
    robust_ranking = np.argsort(robust_features)[::-1]
    
    # Find elimination points for sparse models
    elimination_points = []
    if model.model_type in [ModelType.LASSO, ModelType.ELASTIC_NET]:
        for j in range(n_features):
            zero_idx = np.where(np.abs(coef_matrix[:, j]) < 1e-5)[0]
            if len(zero_idx) > 0:
                elimination_points.append((j, zero_idx[0]))
        elimination_points.sort(key=lambda x: x[1])
    
    return {
        'coefficient_matrix': coef_matrix,
        'param_values': param_values,
        'factor_names': factor_names,
        'robust_ranking': robust_ranking,
        'robust_features': robust_features,
        'elimination_points': elimination_points
    }


