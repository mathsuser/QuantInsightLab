"""
Later the preset is also an input to the script. 
"""

from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')

import argparse
import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import json

# Add src directory to sys.path for module imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR,  "../.."))

# get current working directory
sys.path.append(os.getcwd())  

from src.estimators.returns_estimators.Regression_models import (ModelParams, CVParams, RegressionModel, ModelType, RegressionConfig)
from src.estimators.helpers import MarketRegime
from src.estimators.returns_estimators.config_factory import RegressionConfigFactory

# Set the hyperparameter tuning preset
regression_config, model_params, cv_params = RegressionConfigFactory.get_configs_for_analysis(preset="research")


# Initialise models 
ridge_model = RegressionModel(model_type=ModelType.RIDGE, config=regression_config)
lasso_model = RegressionModel(model_type=ModelType.LASSO, config=regression_config)
elastic_net_model = RegressionModel(model_type=ModelType.ELASTIC_NET, config=regression_config)

models = {
    "ridge": ridge_model,
    "lasso": lasso_model,
    "elastic_net": elastic_net_model
}

#factor_names =['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']
#X = train_params_factors[factor_names]
#y = train_params_er


def cross_validate_model(model, X, y, cv_params):
    start_time = time.time()
    best_params = model.cross_validate_global_parameters(X, y, cv_params=cv_params)
    end_time = time.time()
    print(f"Cross-validation completed in {end_time - start_time:.2f} seconds.")
    return best_params


def tune_all_models(models, X, y, cv_params_dict):
    """
    Run cross-validation for all models in parallel.
    Args:
        models: dict of model_name -> RegressionModel instance
        X: features DataFrame
        y: target DataFrame/Series
        cv_params_dict: dict of model_name -> CVParams instance
    Returns:
        final_params: dict of model_name -> best_params
    """
    final_params = {}
    with ThreadPoolExecutor() as executor:
        futures = {
            executor.submit(cross_validate_model, model, X, y, cv_params_dict[name]): name
            for name, model in models.items()
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc='Cross-validation'):
            model_name = futures[future]
            try:
                best_params = future.result()
                final_params[model_name] = best_params
                logging.info(f"{model_name} best parameters: {best_params}")
            except Exception as e:
                logging.error(f"{model_name} cross-validation failed: {e}")
    return final_params


# Main workflow: run split, hypertune, save hyperparams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true', help='Print commands and parameters, do not execute')
    args, _ = parser.parse_known_args()

    # Set defaults
    UNIVERSE = 'XLK'
    DATE_MIN = '2000-01-01'
    DATE_MAX = '2025-09-15'
    SPLIT_SCRIPT = os.path.join(PROJECT_ROOT, 'scripts', 'MVO', 'data_split.py')

    # Split boundaries (can be customized)
    TRAIN_START = 0
    TRAIN_END = 60
    VAL_START = 60
    VAL_END = 72
    OOS_START = 72

    # Run data_split.py with split boundaries
    split_cmd = [
        'python', SPLIT_SCRIPT,
        '--date-min', DATE_MIN,
        '--date-max', DATE_MAX,
        '--universe', UNIVERSE,
        '--train-start', str(TRAIN_START),
        '--train-end', str(TRAIN_END),
        '--val-start', str(VAL_START),
        '--val-end', str(VAL_END),
        '--oos-start', str(OOS_START)
    ]
    import time
    perf_metrics = {}
    logging.info(f'DRY RUN: {args.dry_run}')
    logging.info(f'Split command: {" ".join(split_cmd)}')
    if args.dry_run:
        logging.info('Dry run mode: exiting before execution.')
        return
    start_split = time.time()
    logging.info(f'Running split: {" ".join(split_cmd)}')
    subprocess.run(split_cmd, check=True)
    end_split = time.time()
    perf_metrics['split_time_sec'] = end_split - start_split
    logging.info(f'Split step completed in {perf_metrics["split_time_sec"]:.2f} seconds.')

    # Find latest split output directory
    splits_root = Path(PROJECT_ROOT) / 'data' / 'mvo_data' / 'MVO_splits'
    split_dirs = sorted(splits_root.glob(f'{UNIVERSE}_*'), reverse=True)
    if not split_dirs:
        logging.error('No split output found.')
        raise FileNotFoundError('No split output found.')
    split_dir = split_dirs[0]
    logging.info(f'Using split directory: {split_dir}')

    # Load train splits
    start_load = time.time()
    logging.info('Loading train split data...')
    train_factors = pd.read_pickle(split_dir / 'train_factors.pkl')
    train_excess_returns = pd.read_pickle(split_dir / 'train_excess_returns.pkl')
    end_load = time.time()
    perf_metrics['load_time_sec'] = end_load - start_load
    logging.info(f'Data loading completed in {perf_metrics["load_time_sec"]:.2f} seconds.')
    # Get train date range
    train_start_date = str(train_factors.index[0])[:10]
    train_end_date = str(train_factors.index[-1])[:10]
    logging.info(f'Train date range: {train_start_date} to {train_end_date}')

    # Run cross-validation
    start_cv = time.time()
    logging.info('Starting cross-validation for all models...')
    best_params = tune_all_models(models, train_factors, train_excess_returns, {k: cv_params for k in models})
    end_cv = time.time()
    perf_metrics['crossval_time_sec'] = end_cv - start_cv
    logging.info(f'Cross-validation completed in {perf_metrics["crossval_time_sec"]:.2f} seconds.')

    # Print only the best_params for each model
    for model_name, params in best_params.items():
        logging.info(f'Best hyperparameters for {model_name}: {params.get("best_params", params)}')

    def stringify_keys(obj):
        if isinstance(obj, dict):
            return {str(k): stringify_keys(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [stringify_keys(v) for v in obj]
        else:
            return obj

    best_params_str = stringify_keys(best_params)
    perf_metrics_str = stringify_keys(perf_metrics)

    # Save best hyperparams
    out_name = f'{UNIVERSE}_hyperparams_{train_start_date}_{train_end_date}.json'
    out_path = Path(PROJECT_ROOT) / 'data' / 'mvo_data' / out_name
    with open(out_path, 'w') as f:
        json.dump(best_params_str, f, indent=2)
    logging.info(f'Saved best hyperparameters to {out_path}')

    # Save performance metrics
    perf_name = f'{UNIVERSE}_perfmetrics_{train_start_date}_{train_end_date}.json'
    perf_path = Path(PROJECT_ROOT) / 'data' / 'mvo_data' / perf_name
    with open(perf_path, 'w') as f:
        json.dump(perf_metrics_str, f, indent=2)
    logging.info(f'Saved performance metrics to {perf_path}')

if __name__ == '__main__':
    main()

