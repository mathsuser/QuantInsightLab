


import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple, Union
import pandas as pd
import os
from pathlib import Path
from .Regression_models import RegressionModel, ModelType
from .config_factory import RegressionConfigFactory


# Use consistent string names everywhere
STANDARD_MODEL_NAMES = ['OLS', 'Ridge_CV', 'LASSO_CV', 'ElasticNet_CV']

def plot_predictions_vs_actual(ax: plt.Axes, 
                              extended_results: pd.DataFrame,
                              model_names: List[str],
                              colors: Optional[List[str]] = None,
                              actual_style: Dict = None,
                              pred_style: Dict = None) -> plt.Axes:
    """
    Plot time series of actual vs predicted returns.
    
    Parameters:
    - ax: matplotlib axis object
    - extended_results: DataFrame with Date, Actual, and model predictions
    - model_names: List of model names
    - colors: List of colors for each model
    - actual_style: Style dictionary for actual values line
    - pred_style: Style dictionary for prediction lines
    
    Returns:
    - matplotlib axis object
    """
    if colors is None:
        colors = ['blue', 'green', 'red', 'orange']
    
    if actual_style is None:
        actual_style = {'linewidth': 2, 'markersize': 6, 'alpha': 0.8}
    
    if pred_style is None:
        pred_style = {'linewidth': 1.5, 'markersize': 4, 'alpha': 0.7}
    
    dates = extended_results['Date']
    actual_values = extended_results['Actual']
    
    # Plot actual values
    ax.plot(dates, actual_values, 'ko-', label='Actual', **actual_style)
    
    # Plot predictions for each model
    for i, model_name in enumerate(model_names):
        predicted_values = extended_results[f'{model_name}_Pred']
        ax.plot(dates, predicted_values, 'o-', color=colors[i], 
                label=f'{model_name}', **pred_style)
    
    ax.set_xlabel('Date')
    ax.set_ylabel('Excess Return')
    ax.set_title('Out-of-Sample Predictions vs Actual Returns')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='x', rotation=45)
    
    return ax

def plot_cumulative_errors(ax: plt.Axes,
                          extended_results: pd.DataFrame,
                          model_names: List[str],
                          colors: Optional[List[str]] = None,
                          line_style: Dict = None) -> plt.Axes:
    """
    Plot cumulative prediction errors over time.
    
    Parameters:
    - ax: matplotlib axis object
    - extended_results: DataFrame with Date and model errors
    - model_names: List of model names
    - colors: List of colors for each model
    - line_style: Style dictionary for lines
    
    Returns:
    - matplotlib axis object
    """
    if colors is None:
        colors = ['blue', 'green', 'red', 'orange']
    
    if line_style is None:
        line_style = {'linewidth': 2, 'markersize': 4, 'alpha': 0.7}
    
    dates = extended_results['Date']
    
    # Add horizontal line at zero
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    
    # Plot cumulative errors for each model
    for i, model_name in enumerate(model_names):
        errors = extended_results[f'{model_name}_Error']
        cumulative_errors = errors.cumsum()
        ax.plot(dates, cumulative_errors, 'o-', color=colors[i], 
                label=f'{model_name}', **line_style)
    
    ax.set_xlabel('Date')
    ax.set_ylabel('Cumulative Prediction Error')
    ax.set_title('Cumulative Error Evolution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='x', rotation=45)
    
    return ax

def plot_rolling_mae(ax: plt.Axes,
                    extended_results: pd.DataFrame,
                    model_names: List[str],
                    window: int = 3,
                    colors: Optional[List[str]] = None,
                    line_style: Dict = None) -> plt.Axes:
    """
    Plot rolling mean absolute errors.
    
    Parameters:
    - ax: matplotlib axis object
    - extended_results: DataFrame with Date and model absolute errors
    - model_names: List of model names
    - window: Rolling window size in months
    - colors: List of colors for each model
    - line_style: Style dictionary for lines
    
    Returns:
    - matplotlib axis object
    """
    if colors is None:
        colors = ['blue', 'green', 'red', 'orange']
    
    if line_style is None:
        line_style = {'linewidth': 2, 'markersize': 4, 'alpha': 0.7}
    
    dates = extended_results['Date']
    
    # Plot rolling MAE for each model
    for i, model_name in enumerate(model_names):
        abs_errors = extended_results[f'{model_name}_AbsError']
        rolling_mae = abs_errors.rolling(window=window, min_periods=1).mean()
        ax.plot(dates, rolling_mae, 'o-', color=colors[i], 
                label=f'{model_name}', **line_style)
    
    ax.set_xlabel('Date')
    ax.set_ylabel(f'Rolling MAE ({window}-month)')
    ax.set_title('Rolling Prediction Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='x', rotation=45)
    
    return ax

def plot_performance_metrics_comparison(ax: plt.Axes,
                                      oos_metrics: Union[Dict, pd.DataFrame],
                                      model_names: List[str],
                                      metrics_to_plot: Optional[List[str]] = None,
                                      width: float = 0.2,
                                      normalize_metrics: Optional[List[str]] = None) -> plt.Axes:
    """
    Plot performance metrics comparison as grouped bar chart.
    
    Parameters:
    - ax: matplotlib axis object
    - oos_metrics: Dictionary or DataFrame of metrics for each model
    - model_names: List of model names
    - metrics_to_plot: List of metrics to include in plot
    - width: Width of individual bars
    - normalize_metrics: List of metrics to normalize (divide by max value)
    
    Returns:
    - matplotlib axis object
    """
    if metrics_to_plot is None:
        metrics_to_plot = ['MAE', 'RMSE', 'OOS_R2', 'Directional_Accuracy']
    
    if normalize_metrics is None:
        normalize_metrics = ['MAE', 'RMSE']  # Metrics where lower is better
    
    x_positions = np.arange(len(model_names))
    
    for i, metric in enumerate(metrics_to_plot):
        # Handle both DataFrame and Dictionary input
        if isinstance(oos_metrics, pd.DataFrame):
            # Check if DataFrame has models as columns (shape: metrics x models)
            if metric in oos_metrics.index and all(model in oos_metrics.columns for model in model_names):
                # DataFrame format: metrics as index, models as columns
                values = [oos_metrics.loc[metric, model] for model in model_names]
            elif metric in oos_metrics.columns and all(model in oos_metrics.index for model in model_names):
                # DataFrame format: models as index, metrics as columns
                values = [oos_metrics.loc[model, metric] for model in model_names]
            else:
                raise KeyError(f"Cannot find metric '{metric}' or models {model_names} in DataFrame structure")
        else:
            # For Dictionary: oos_metrics[model][metric]
            values = [oos_metrics[model][metric] for model in model_names]
        
        # Normalize values for better visualization (except R² and Directional Accuracy)
        if metric in normalize_metrics:
            max_val = max(values)
            normalized_values = [v/max_val for v in values]
        else:
            normalized_values = values
        
        bars = ax.bar(x_positions + i*width, normalized_values, width, 
                     alpha=0.7, label=metric)
    
    ax.set_xlabel('Models')
    ax.set_ylabel('Normalized Performance (Higher = Better for R² & Dir.Acc.)')
    ax.set_title('Performance Metrics Comparison')
    ax.set_xticks(x_positions + width * (len(metrics_to_plot)-1) / 2)
    ax.set_xticklabels(model_names, rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return ax

def plot_oos_performance_dashboard(extended_results: pd.DataFrame,
                                 oos_metrics: Union[Dict, pd.DataFrame],
                                 model_names: List[str],
                                 ticker: Optional[str] = None,
                                 colors: Optional[List[str]] = None,
                                 figsize: Tuple[int, int] = (18, 12),
                                 window: int = 3,
                                 metrics_to_plot: Optional[List[str]] = None) -> Tuple[plt.Figure, List[plt.Axes]]:
    """
    Create comprehensive out-of-sample performance dashboard with 4 subplots.
    
    Parameters:
    - extended_results: DataFrame with Date, Actual, predictions, and errors
    - oos_metrics: Dictionary or DataFrame of performance metrics for each model
    - model_names: List of model names
    - ticker: Ticker symbol for title enhancement
    - colors: List of colors for each model
    - figsize: Figure size
    - window: Rolling window for MAE calculation
    - metrics_to_plot: List of metrics for comparison plot
    
    Returns:
    - Tuple of (figure, list of axes)
    """
    if colors is None:
        colors = ['blue', 'green', 'red', 'orange']
    
    if metrics_to_plot is None:
        metrics_to_plot = ['MAE', 'RMSE', 'OOS_R2', 'Directional_Accuracy']
    
    # Create figure and subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)
    
    # Plot 1: Predictions vs Actual
    plot_predictions_vs_actual(ax1, extended_results, model_names, colors)
    
    # Plot 2: Cumulative Errors
    plot_cumulative_errors(ax2, extended_results, model_names, colors)
    
    # Plot 3: Rolling MAE
    plot_rolling_mae(ax3, extended_results, model_names, window, colors)
    
    # Plot 4: Metrics Comparison
    plot_performance_metrics_comparison(ax4, oos_metrics, model_names, metrics_to_plot)
    
    # Add overall title if ticker provided
    if ticker:
        fig.suptitle(f'Out-of-Sample Performance Analysis: {ticker}', fontsize=16, y=0.98)
    
    plt.tight_layout()
    
    return fig, [ax1, ax2, ax3, ax4]

def plot_oos_performance_with_defaults(extended_results: pd.DataFrame,
                                     oos_metrics: Union[Dict, pd.DataFrame],
                                     model_names: List[str],
                                     ticker: Optional[str] = None) -> plt.Figure:
    """
    Convenience function to create OOS performance dashboard with default settings.
    
    Parameters:
    - extended_results: DataFrame with Date, Actual, predictions, and errors
    - oos_metrics: Dictionary or DataFrame of performance metrics for each model
    - model_names: List of model names
    - ticker: Optional ticker symbol for title
    
    Returns:
    - matplotlib figure object
    """
    fig, axes = plot_oos_performance_dashboard(extended_results, oos_metrics, model_names, ticker)
    return fig


def add_value_labels(ax, bars, precision: int = 3, fontsize: int = 7):
    """
    Add value labels on top of bars in a bar chart.
    
    Parameters:
    - ax: matplotlib axis object
    - bars: bar container from ax.bar()
    - precision: number of decimal places for labels
    - fontsize: font size for labels
    """
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.{precision}f}', 
                ha='center', 
                va='bottom' if height >= 0 else 'top', 
                fontsize=fontsize, 
                rotation=90)

def plot_factor_loadings_comparison(methods_comparison: pd.DataFrame, 
                                  factor_names: List[str], 
                                  ticker: str,
                                  ax: Optional[plt.Axes] = None,
                                  colors: Optional[Dict[str, str]] = None,
                                  width: float = 0.2,
                                  add_labels: bool = True,
                                  label_precision: int = 3,
                                  figsize: Tuple[int, int] = (12, 6)) -> plt.Axes:
    """
    Create a side-by-side comparison bar chart of factor loadings across different models.
    
    Parameters:
    - methods_comparison: DataFrame with factors as index and models as columns
    - factor_names: List of factor names for x-axis
    - ticker: Ticker symbol for the title
    - ax: matplotlib axis (if None, creates new figure)
    - colors: Dictionary mapping model names to colors
    - width: Width of individual bars
    - add_labels: Whether to add value labels on bars
    - label_precision: Number of decimal places for value labels
    - figsize: Figure size if creating new figure
    
    Returns:
    - matplotlib axis object
    """
    
    # Default colors
    if colors is None:
        colors = {
            'OLS': 'blue',
            'Ridge_CV': 'green', 
            'LASSO_CV': 'red',
            'ElasticNet_CV': 'orange'
        }
    
    # Create figure if no axis provided
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    
    # Setup positions
    x_pos = np.arange(len(factor_names))
    n_models = len(methods_comparison.columns)
    
    # Calculate bar positions (centered around x_pos)
    bar_positions = []
    start_offset = -(n_models - 1) * width / 2
    for i in range(n_models):
        bar_positions.append(x_pos + start_offset + i * width)
    
    # Create bars and store references
    bars_list = []
    for i, (model_name, model_data) in enumerate(methods_comparison.items()):
        color = colors.get(model_name, f'C{i}')  # Fallback to default colors
        bars = ax.bar(bar_positions[i], model_data, width, 
                     label=model_name, alpha=0.8, color=color)
        bars_list.append(bars)
    
    # Customize the plot
    ax.set_xlabel('Fama-French Factors')
    ax.set_ylabel('Factor Loading (Beta)')
    ax.set_title(f'Factor Loadings Comparison for {ticker}')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(factor_names, rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add value labels if requested
    if add_labels:
        for bars in bars_list:
            add_value_labels(ax, bars, precision=label_precision)
    
    return ax

# Usage example function
def plot_factor_loadings_with_defaults(methods_comparison: pd.DataFrame, 
                                     factor_names: List[str], 
                                     ticker: str) -> plt.Figure:
    """
    Convenience function to create factor loadings plot with default settings.
    
    Parameters:
    - methods_comparison: DataFrame with factors as index and models as columns
    - factor_names: List of factor names
    - ticker: Ticker symbol
    
    Returns:
    - matplotlib figure object
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_factor_loadings_comparison(methods_comparison, factor_names, ticker, ax=ax)
    plt.tight_layout()
    return fig


def _display_ticker_results(ticker, methods_comparison, r2_df, oos_metrics_df, summary_stats, extended_results):
            print(f"\nComprehensive Analysis for {ticker}")
            print("="*60)
            print("\nFactor Loadings Comparison:")
            print("="*50)
            print(methods_comparison.round(4))
            print("\nIn-Sample R² and Adjusted R²:")
            print("="*50)
            print(r2_df.round(4))
            print("\nSummary Statistics of Factor Loadings:")
            print("="*50)
            print(summary_stats.round(4))
            print("\nOut-of-Sample Performance Metrics:")
            print("="*50)
            print(oos_metrics_df.round(4))
            print(f"\nExtended Results Summary:")
            print(extended_results.round(4))



# Helper function for saving outputs
def _get_project_root() -> Path:
    """
    Get the project root directory (QuantInsightLab) from any location in the project.
    
    Returns:
    - Path: Path to the project root directory
    """
    current_path = Path(__file__).resolve()
    # Navigate up from src/estimators/returns_estimators/ to project root
    for parent in current_path.parents:
        if parent.name == "QuantInsightLab" or (parent / "src").exists() and (parent / "data").exists():
            return parent
    # Fallback: assume we're 3 levels deep from project root
    return current_path.parents[3]

def _get_default_output_dir() -> Path:
    """
    Get the default output directory (data/outputs/portfolio/MVO) with robust path handling.
    
    Returns:
    - Path: Path to data/outputs/portfolio/MVO directory
    """
    project_root = _get_project_root()
    output_dir = project_root / "data" / "outputs" / "portfolio" / "MVO"
    
    
    return output_dir

# Set DEFAULT_DIR using robust path resolution
DEFAULT_DIR = str(_get_default_output_dir())

def _save_ticker_results(ticker, methods_comparison, r2_df, oos_metrics_df, summary_stats, extended_results, directory=None):
    """
    Save ticker analysis results to files.
    
    Parameters:
    - ticker: Stock ticker symbol
    - methods_comparison: DataFrame with factor loadings comparison
    - r2_df: DataFrame with R² statistics
    - oos_metrics_df: DataFrame with out-of-sample metrics
    - summary_stats: DataFrame with summary statistics
    - extended_results: DataFrame with extended results
    - directory: Optional custom directory path (uses DEFAULT_DIR: data/outputs/portfolio/MVO if None)
    """
    if directory is None:
        directory = DEFAULT_DIR
    
    # Convert string path to Path object if needed
    output_path = Path(directory) if isinstance(directory, str) else directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Saving results for {ticker} to {output_path}")
    
    # Save each DataFrame to separate files
    try:
        methods_comparison.to_csv(output_path / f"{ticker}_factor_loadings.csv")
        r2_df.to_csv(output_path / f"{ticker}_r2_statistics.csv")
        oos_metrics_df.to_csv(output_path / f"{ticker}_oos_metrics.csv")
        summary_stats.to_csv(output_path / f"{ticker}_summary_stats.csv")
        extended_results.to_csv(output_path / f"{ticker}_extended_results.csv")
        
        print(f"✅ Successfully saved all results for {ticker}")
        
    except Exception as e:
        print(f"❌ Error saving results for {ticker}: {str(e)}")
        
    return output_path



def get_model_name_string(model_type):
    """Convert ModelType enum to standardized string name"""
    mapping = {
        ModelType.OLS: 'OLS',
        ModelType.RIDGE: 'Ridge_CV', 
        ModelType.LASSO: 'LASSO_CV',
        ModelType.ELASTIC_NET: 'ElasticNet_CV'
    }
    return mapping.get(model_type, str(model_type.value))

def align_monthly(returns, factors):
    """Pair observations by economic month, without shifting the values."""
    def normalise(frame):
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.empty:
            raise ValueError("Expected nonempty monthly observations with dates")
        dates = frame.index.to_period("M")
        if dates.hasnans or not dates.is_unique or not frame.columns.is_unique:
            raise ValueError("Missing dates or duplicate months/columns")
        ordered = frame.set_axis(dates.to_timestamp("M")).sort_index()
        if not np.isfinite(ordered.to_numpy()).all():
            raise ValueError("Non-finite monthly observations")
        return ordered

    returns, factors = normalise(returns), normalise(factors)
    expected = pd.date_range(returns.index[0], returns.index[-1], freq="ME")
    if not returns.index.equals(expected) or not factors.index.equals(expected):
        raise ValueError("Returns and factors must cover the same consecutive months")
    return returns, factors


def active_history(train, min_months):
    """Use first nonzero return as an activity proxy only for zero-padded snapshots."""
    if min_months < 1 or min_months > len(train):
        raise ValueError("Invalid calibration length")
    active = train.ne(0).cummax()
    return train.loc[:, active.sum() >= min_months].where(active)


def holdout_metrics(actual, predicted):
    """Conditional fit on realised factors. Bias is fitted minus observed."""
    a, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if a.shape != p.shape or a.ndim != 1 or not a.size or not np.isfinite([a, p]).all():
        raise ValueError("Expected paired finite observations")
    error = p - a
    total = np.sum((a - a.mean())**2)
    return {
        "MAE": np.abs(error).mean(), "RMSE": np.sqrt(np.mean(error**2)),
        "OOS_R2": 1 - np.sum(error**2) / total if np.ptp(a) else np.nan,
        "Directional_Accuracy": np.mean((a > 0) == (p > 0)), "Bias": error.mean(),
    }


def analyze_ticker_comprehensive(ticker, train_rets, test_rets, train_factors, test_factors, factor_names, 
                               config_preset="production", display_options=False, plot_options=False, save_outputs=False, output_directory=None, cv_jobs=None):
    """
    Complete factor model analysis for a single ticker.
    Returns a comprehensive results dictionary.
    
    Parameters:
    - ticker: Stock ticker symbol
    - train_rets: Training period returns data
    - test_rets: Test period returns data  
    - train_factors: Training period factor data
    - test_factors: Test period factor data
    - factor_names: List of factor column names
    - config_preset: Configuration preset name ('research', 'production', etc.)
    - display_options: Whether to display detailed results
    - plot_options: Whether to create plots
    - save_outputs: Whether to save outputs to files
    - output_directory: Optional custom output directory (defaults to data/outputs/portfolio/MVO)
    
    Returns:
    - Tuple of (methods_comparison, summary_stats, r2_df, oos_metrics_df, extended_results)
    """
    
    train_rets, train_factors = align_monthly(train_rets[[ticker]], train_factors)
    test_rets, test_factors = align_monthly(test_rets[[ticker]], test_factors)
    if train_rets.index[-1] >= test_rets.index[0]:
        raise ValueError("Calibration must precede evaluation")
    if not factor_names or len(set(factor_names)) != len(factor_names) or "RF" in factor_names:
        raise ValueError("Use distinct explanatory factors and reserve RF for excess returns")

    # Get configuration from factory
    regression_config, model_params, cv_params = RegressionConfigFactory.get_configs_for_analysis(config_preset)
    if cv_jobs is not None:
        for settings in (cv_params.lasso, cv_params.ridge, cv_params.elastic_net):
            settings["n_jobs"] = cv_jobs

    # Step 1: Set the X and the y
    X = train_factors[factor_names]  # Factor data (features)
    y = train_rets[ticker] - train_factors['RF']  # excess returns (target)

    model_names = [ModelType.OLS, ModelType.LASSO, ModelType.RIDGE, ModelType.ELASTIC_NET]
    
    # Step 2: Initialise the containers:
    methods_comparison = pd.DataFrame(index=factor_names, columns=STANDARD_MODEL_NAMES)
    r2_df = pd.DataFrame(index=STANDARD_MODEL_NAMES, columns=['r2', 'adj_r2'])
    oos_metrics = {}
    extended_results = pd.DataFrame({
        "Date": test_rets.index, "Actual": test_rets[ticker] - test_factors["RF"]
    }).reset_index(drop=True)

    # Step 3: Run the regression to get the factor loadings
    for model_name in model_names:
        mod = get_model_name_string(model_name)
        
        if mod == 'OLS':
            # Initialise the model and fit 

            model = RegressionModel(model_type=model_name, config=regression_config)
            model.fit_with_stats(X, y)
        else: 
            # Use CV for regularized models
            # 
            model = RegressionModel(model_type=model_name, model_params=model_params, config=regression_config)
            model.cross_validate_parameters(X, y, cv_params=cv_params)

        methods_comparison[mod] = model.coef_
        stats = model.get_fit_statistics()
        r2_df.loc[mod] = [stats["r2"], stats["adj_r2"]]
        predicted = model.predict(test_factors[factor_names])
        actual = extended_results["Actual"]
        extended_results[f"{mod}_Pred"] = predicted
        extended_results[f"{mod}_Error"] = predicted - actual
        extended_results[f"{mod}_AbsError"] = (predicted - actual).abs()
        oos_metrics[mod] = holdout_metrics(actual, predicted)

    oos_metrics_df = pd.DataFrame(oos_metrics)[STANDARD_MODEL_NAMES]
    # Step 6: Calculate Summary stats
    summary_stats = pd.DataFrame({
        'Mean_Absolute_Loading': methods_comparison.abs().mean(),
        'Max_Loading': methods_comparison.max(),
        'Min_Loading': methods_comparison.min(),
        'Loading_Range': methods_comparison.max() - methods_comparison.min(),
        'Std_Loading': methods_comparison.std()
    })

    #  Step 7: Display Options 
    if display_options: 
        _display_ticker_results(ticker, methods_comparison, r2_df, oos_metrics_df, summary_stats, extended_results)

    if plot_options:
        print("Plotting factor loadings comparison...")
        fig1 = plot_factor_loadings_with_defaults(methods_comparison, factor_names, ticker)
        plt.show()
        #
        print("Plotting out-of-sample performance dashboard...")
        fig2 = plot_oos_performance_with_defaults(extended_results, oos_metrics_df, STANDARD_MODEL_NAMES, ticker)
        plt.show()

        # Optionally save plots
        if save_outputs:
            if output_directory is None:
                output_directory = DEFAULT_DIR
            output_path = Path(output_directory) if isinstance(output_directory, str) else output_directory
            output_path.mkdir(parents=True, exist_ok=True)
            fig1.savefig(output_path / f"{ticker}_factor_loadings.png", dpi=300)
            fig2.savefig(output_path / f"{ticker}_oos_performance_dashboard.png", dpi=300)
            print(f"Plots saved to: {output_path}")
    if save_outputs:
        print("Saving analysis results...")
        output_path = _save_ticker_results(ticker, methods_comparison, r2_df, oos_metrics_df, summary_stats, extended_results, directory=output_directory)
        print(f"Results saved to: {output_path}")
        

    return methods_comparison, summary_stats, r2_df, oos_metrics_df, extended_results