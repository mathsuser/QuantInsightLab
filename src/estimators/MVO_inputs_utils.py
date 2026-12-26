import numpy as np
import pandas as pd
from src.estimators.CovarianceEstimator import CovarianceEstimator, _covariance_array

# Utility: Calculate realised monthly covariance matrices from daily returns
def calculate_realised_covariance(test_params_rets, full_history_rets_d):
    """
    Calculate realised monthly covariance matrices from daily returns.
    Args:
        test_params_rets (pd.DataFrame): Monthly returns DataFrame (index: month start dates).
        full_history_rets_d (pd.DataFrame): Daily returns DataFrame (index: daily dates).
    Returns:
        dict: {month_start: covariance matrix DataFrame}
    """
    months = test_params_rets.index.to_period("M")
    daily = full_history_rets_d
    if (months.empty or months.hasnans or not months.is_unique or not months.is_monotonic_increasing
            or not test_params_rets.columns.is_unique or not daily.columns.is_unique
            or not daily.index.is_unique or not daily.index.is_monotonic_increasing
            or daily.index.hasnans or not test_params_rets.columns.isin(daily.columns).all()):
        raise ValueError("Check chronological dates, monthly observations and asset labels")
    periods = daily.index.to_period("M")
    monthly_covs = {}
    for date, month in zip(test_params_rets.index, months):
        block = daily.loc[periods == month, test_params_rets.columns]
        if len(block) < 2 or not np.isfinite(block.values).all():
            raise ValueError(f"Insufficient or incomplete daily observations for {month}")
        # Preserve the original centred, trading-day-scaled sample covariance.
        monthly_covs[date] = block.cov(ddof=1) * len(block)
    return monthly_covs



# Flexible covariance estimation function
def estimation_covariance(
    train_df,
    train_factor_df,
    estimators='Sample',
    get_coeffs=False,
    custom_overrides=None,
    n_components=5,
    shrinkage_intensity=0.2,
    shrink_target='Constant_Correlation'
):
    """
    Estimate covariance matrices using specified estimators.
    Args:
        train_df (pd.DataFrame): Asset returns (T x N)
        train_factor_df (pd.DataFrame): Factor returns (T x K)
        estimators (str or list): Estimator(s) to use
            ('Sample', 'OLS', 'Ridge_CV', 'LASSO_CV', 'ElasticNet_CV',
             'PCA', 'Scaled_Identity', 'Constant_Correlation', 'Shrinkage')
        get_coffs (bool): If True, also return factor loadings (betas)
        custom_overrides (dict): Custom hyperparameters for regression models
        n_components (int): Number of components for PCA estimator
        shrinkage_intensity (float): Shrinkage intensity for shrinkage estimator
        shrink_target (str or np.ndarray): Target matrix for shrinkage. 
            If 'Constant_Correlation', uses constant correlation matrix (default).
            If 'Scaled_Identity', uses scaled identity matrix.
            If np.ndarray, uses provided matrix directly.
    Returns:
        cov_matrices (dict): {estimator: covariance matrix DataFrame}
        betas_results (dict): {estimator: betas DataFrame} (if get_coffs)
    """
    allowed_estimators = [
        'Sample', 'OLS', 'Ridge_CV', 'LASSO_CV', 'ElasticNet_CV',
        'PCA', 'Scaled_Identity', 'Constant_Correlation', 'Shrinkage'
    ]
    if isinstance(estimators, str):
        estimators = [estimators]
    covest = CovarianceEstimator(train_df)
    cov_matrices = {}
    betas_results = {} if get_coeffs else None
    for estimator in estimators:
        if estimator not in allowed_estimators:
            raise ValueError(f"Estimator '{estimator}' not implemented. Allowed: {allowed_estimators}")
        if estimator == 'Sample':
            sample_cov = covest.sample_covariance()
            cov_matrices['Sample'] = pd.DataFrame(sample_cov, index=train_df.columns, columns=train_df.columns)
        elif estimator in ['OLS', 'Ridge_CV', 'LASSO_CV', 'ElasticNet_CV']:
            covest.fit_factor_model_via_reg(
                factor_returns=train_factor_df,
                model_type=estimator,
                custom_overrides=custom_overrides
            )
            cov_matrix = covest.factor_model_covariance()
            cov_matrices[estimator] = pd.DataFrame(cov_matrix, index=train_df.columns, columns=train_df.columns)
            if get_coeffs:
                betas = pd.DataFrame(
                    covest.factor_loadings,
                    index=train_df.columns,
                    columns=train_factor_df.columns
                )
                betas_results[estimator] = betas
        elif estimator == 'PCA':
            pca_cov = covest.pca_covariance(n_components=n_components)
            cov_matrices['PCA'] = pd.DataFrame(pca_cov, index=train_df.columns, columns=train_df.columns)
        elif estimator == 'Scaled_Identity':
            scaled_id_cov = covest.scaled_identity_covariance()
            cov_matrices['Scaled_Identity'] = pd.DataFrame(scaled_id_cov, index=train_df.columns, columns=train_df.columns)
        elif estimator == 'Constant_Correlation':
            const_corr_cov = covest.constant_correlation_covariance()
            cov_matrices['Constant_Correlation'] = pd.DataFrame(const_corr_cov, index=train_df.columns, columns=train_df.columns)
        elif estimator == 'Shrinkage':
            # Determine shrinkage target
            if isinstance(shrink_target, str):
                if shrink_target == 'Constant_Correlation':
                    target_cov = covest.constant_correlation_covariance()
                elif shrink_target == 'Scaled_Identity':
                    target_cov = covest.scaled_identity_covariance()
                else:
                    raise ValueError(f"Invalid shrink_target string: '{shrink_target}'. Use 'Constant_Correlation' or 'Scaled_Identity'.")
            else:
                # Assume it's a numpy array or DataFrame
                target_cov = shrink_target
            
            shrinkage_cov = covest.shrinkage_covariance(shrink_target=target_cov, shrink_intensity=shrinkage_intensity)
            cov_matrices['Shrinkage'] = pd.DataFrame(shrinkage_cov, index=train_df.columns, columns=train_df.columns)
    return (cov_matrices, betas_results) if get_coeffs else cov_matrices


def frobenius_norm(implied_cov, realized_cov):
    return np.linalg.norm(implied_cov - realized_cov, ord='fro')

def mse_diagonal(implied_diag, realized_diag):
    return np.mean((implied_diag - realized_diag) ** 2)

def ratio_test(implied_diag, realized_diag):
    implied, realized = np.asarray(implied_diag), np.asarray(realized_diag)
    if (implied < 0).any() or (realized < 0).any():
        raise ValueError("Negative variance")
    return np.sqrt(np.divide(implied, realized, out=np.full(implied.shape, np.nan), where=realized > 0))

from scipy.stats import spearmanr
def spearman_rank_corr(implied_vol, realized_vol):
    pred_ranks = pd.Series(implied_vol).rank()
    real_ranks = pd.Series(realized_vol).rank()
    if pred_ranks.nunique() < 2 or real_ranks.nunique() < 2:
        return np.nan
    corr, _ = spearmanr(pred_ranks, real_ranks)
    return corr

def condition_number(cov):
    eigvals = np.linalg.eigvalsh(_covariance_array(cov))
    if eigvals[0] <= np.finfo(float).eps * len(eigvals) * eigvals[-1]:
        return np.inf
    return eigvals[-1] / eigvals[0]


def validation_covariance(
    cov_matrices,
    outsample_rets,
    outsample_rets_d,
    metrics=None
):
    """
    Validate estimated covariance matrices against realized covariance from out-of-sample data.
    
    Args:
        cov_matrices (dict): {estimator_name: covariance matrix DataFrame} from estimation_covariance
        outsample_rets (pd.DataFrame): Out-of-sample monthly returns (T x N)
        outsample_rets_d (pd.DataFrame): Out-of-sample daily returns for realized covariance calculation
        metrics (list): List of metrics to compute. Options: 'frobenius', 'mse_diagonal', 
                       'ratio_test_mean', 'ratio_test_std', 'spearman_rank', 'condition_number'. 
                       If None, computes all.
    
    Returns:
        pd.DataFrame: Comparison table with estimators as rows and metrics as columns
    """
    available = ['frobenius', 'mse_diagonal', 'ratio_test_mean', 'ratio_test_std', 'spearman_rank', 'condition_number']
    if metrics is None:
        metrics = available
    if not metrics or set(metrics).difference(available):
        raise ValueError("Unknown or empty metric selection")
    
    # Calculate realized covariance from daily data
    monthly_realized_covs = calculate_realised_covariance(outsample_rets, outsample_rets_d)
    
    # Average realized covariance across all months (simple approach)
    realized_cov_avg = np.mean([cov.values for cov in monthly_realized_covs.values()], axis=0)
    realized_cov_values = _covariance_array(realized_cov_avg, outsample_rets.columns)
    
    # Initialize results dictionary
    results = {metric: {} for metric in metrics}
    
    # Loop through each estimator and compute metrics
    for estimator_name, estimated_cov in cov_matrices.items():
        estimated_cov_values = _covariance_array(estimated_cov, outsample_rets.columns)
        
        if 'frobenius' in metrics:
            results['frobenius'][estimator_name] = frobenius_norm(estimated_cov_values, realized_cov_values)
        
        if 'mse_diagonal' in metrics:
            estimated_diag = np.diag(estimated_cov_values)
            realized_diag = np.diag(realized_cov_values)
            results['mse_diagonal'][estimator_name] = mse_diagonal(estimated_diag, realized_diag)
        
        if 'ratio_test_mean' in metrics or 'ratio_test_std' in metrics:
            estimated_diag = np.diag(estimated_cov_values)
            realized_diag = np.diag(realized_cov_values)
            ratios = ratio_test(estimated_diag, realized_diag)
            if 'ratio_test_mean' in metrics:
                results['ratio_test_mean'][estimator_name] = np.mean(ratios)
            if 'ratio_test_std' in metrics:
                results['ratio_test_std'][estimator_name] = np.std(ratios)
        
        if 'spearman_rank' in metrics:
            estimated_vol = np.sqrt(np.diag(estimated_cov_values))
            realized_vol = np.sqrt(np.diag(realized_cov_values))
            results['spearman_rank'][estimator_name] = spearman_rank_corr(estimated_vol, realized_vol)
        
        if 'condition_number' in metrics:
            results['condition_number'][estimator_name] = condition_number(estimated_cov_values)
    
    # Convert to DataFrame for easy comparison
    comparison_df = pd.DataFrame(results)
    
    return comparison_df


def shrinkage_sensitivity_analysis(
    train_df,
    train_factor_df,
    outsample_rets,
    outsample_rets_d,
    targets=None,
    intensities=None,
    n_components=5,
    metrics=None
):
    """
    Perform shrinkage sensitivity analysis across different targets and intensities.
    
    This function systematically explores the shrinkage parameter space by:
    1. Varying shrinkage intensity from 0 (pure sample) to 1 (pure target)
    2. Testing different structural targets (Constant Correlation, Scaled Identity, etc.)
    3. Validating each configuration against out-of-sample realized covariance
    
    Args:
        train_df (pd.DataFrame): In-sample asset returns (T x N)
        train_factor_df (pd.DataFrame): In-sample factor returns (T x K)
        outsample_rets (pd.DataFrame): Out-of-sample monthly returns for validation (T x N)
        outsample_rets_d (pd.DataFrame): Out-of-sample daily returns for realized covariance
        targets (list): Shrinkage targets to test. Options: 'Constant_Correlation', 'Scaled_Identity', 
                       'OLS', 'PCA'. If None, uses ['Constant_Correlation', 'Scaled_Identity'].
        intensities (array-like): Shrinkage intensities to test (0 to 1). 
                                 If None, uses np.linspace(0, 1, 11).
        n_components (int): Number of PCA components if 'PCA' target is used
        metrics (list): Validation metrics to compute. If None, computes all available.
    
    Returns:
        dict: Nested dictionary structure:
            {
                target_name: {
                    intensity_value: {
                        'cov_matrix': pd.DataFrame,
                        'metrics': dict of metric values
                    }
                }
            }
    
    Example:
        >>> results = shrinkage_sensitivity_analysis(
        ...     train_df=insample_er,
        ...     train_factor_df=insample_factors,
        ...     outsample_rets=outsample_rets,
        ...     outsample_rets_d=outsample_rets_d,
        ...     targets=['Constant_Correlation', 'Scaled_Identity'],
        ...     intensities=np.linspace(0, 1, 11)
        ... )
        >>> # Extract Frobenius norms for plotting
        >>> frob_df = pd.DataFrame({
        ...     target: {intensity: results[target][intensity]['metrics']['frobenius'] 
        ...              for intensity in results[target]}
        ...     for target in results
        ... })
    """
    # Set defaults
    if targets is None:
        targets = ['Constant_Correlation', 'Scaled_Identity']
    if intensities is None:
        intensities = np.linspace(0, 1, 11)
    if metrics is None:
        metrics = ['frobenius', 'mse_diagonal', 'ratio_test_mean', 'ratio_test_std', 
                   'spearman_rank', 'condition_number']
    
    # Validate targets
    valid_targets = ['Constant_Correlation', 'Scaled_Identity', 'OLS', 'PCA']
    for target in targets:
        if target not in valid_targets:
            raise ValueError(f"Invalid target '{target}'. Allowed: {valid_targets}")
    
    # Initialize results container
    results = {target: {} for target in targets}
    
    # Pre-compute target matrices that don't depend on intensity
    covest = CovarianceEstimator(train_df)
    target_matrices = {}
    
    for target_name in targets:
        if target_name == 'Constant_Correlation':
            target_matrices[target_name] = covest.constant_correlation_covariance()
        elif target_name == 'Scaled_Identity':
            target_matrices[target_name] = covest.scaled_identity_covariance()
        elif target_name == 'OLS':
            # Fit factor model to get covariance
            covest_temp = CovarianceEstimator(train_df)
            covest_temp.fit_factor_model_via_reg(
                factor_returns=train_factor_df,
                model_type='OLS'
            )
            target_matrices[target_name] = covest_temp.factor_model_covariance()
        elif target_name == 'PCA':
            target_matrices[target_name] = covest.pca_covariance(n_components=n_components)
    
    # Loop through targets and intensities
    for target_name in targets:
        target_matrix = target_matrices[target_name]
        
        for intensity in intensities:
            # Distinct grid points must not overwrite each other.
            intensity_key = float(intensity)
            
            # Estimate shrunk covariance using estimation_covariance
            cov_matrices = estimation_covariance(
                train_df=train_df,
                train_factor_df=train_factor_df,
                estimators=['Shrinkage'],
                shrinkage_intensity=float(intensity),
                shrink_target=target_matrix
            )
            
            # Validate against out-of-sample
            validation_results = validation_covariance(
                cov_matrices=cov_matrices,
                outsample_rets=outsample_rets,
                outsample_rets_d=outsample_rets_d,
                metrics=metrics
            )
            
            # Store results at the requested intensity
            results[target_name][intensity_key] = {
                'cov_matrix': cov_matrices['Shrinkage'],
                'metrics': validation_results.loc['Shrinkage'].to_dict()
            }
    
    return results