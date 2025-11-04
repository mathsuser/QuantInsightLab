
"""
To execute 

python scripts/MVO/data_split.py --date-min 2000-01-01 --date-max 2025-09-15 --universe XLK
"""
import os
import sys
import json
import pandas as pd
import argparse
import subprocess
from pathlib import Path
import shutil
from datetime import datetime
import logging


# Add src directory to sys.path for module imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR,  "../.."))
# get current working directory
sys.path.append(os.getcwd())  


import src.performance.returns as ret

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')

# 1. Universe Selection and Data Preparation

RET_TYPE = 'total_returns'
FREQ_D = 'daily'  # Daily frequency
FREQ_M = 'monthly'  # Monthly frequency

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--date-min', type=str, required=True, help='Start date for data (YYYY-MM-DD)')
    parser.add_argument('--date-max', type=str, required=True, help='End date for data (YYYY-MM-DD)')
    parser.add_argument('--universe', type=str, required=True, help='Universe/asset (e.g. XLK)')
    # Data for hyperparameter tuning
    parser.add_argument('--train-start', type=int, default=0, help='Start index for training data (default: 0)')
    parser.add_argument('--train-months', type=int, default=60)
    parser.add_argument('--train-end', type=int, default=60, help='End index for training data (default: 60)')
    # data for model validation
    parser.add_argument('--validation-months', type=int, default=12)
    parser.add_argument('--val-start', type=int, default=60, help='Start index for validation data (default: 60)')
    parser.add_argument('--val-end', type=int, default=72, help='End index for validation data (default: 72)')
    # data for OOS/backtesting
    parser.add_argument('--oos-start', type=int, default=72, help='Start index for OOS/backtest data (default: val_end or val_end + min_rolling_window)')
    parser.add_argument('--min-rolling-window', type=int, default=60, help='Minimum rolling window size for OOS (default: 60)')

    args = parser.parse_args()

    DATE_MIN = args.date_min
    DATE_MAX = args.date_max
    UNIVERSE = args.universe

    # Run data freezer to load and preprocess data for daily and monthly frequencies
    logging.info(f"Running data_freezer.py for universe {UNIVERSE} from {DATE_MIN} to {DATE_MAX}.")
    subprocess.run([
        'python', 'scripts/MVO/data_freezer.py',
        '--universe', UNIVERSE,
        '--start-date', DATE_MIN,
        '--end-date', DATE_MAX,
        '--return-type', RET_TYPE,
        '--rebal-freq', FREQ_D
    ])
    subprocess.run([
        'python', 'scripts/MVO/data_freezer.py',
        '--universe', UNIVERSE,
        '--start-date', DATE_MIN,
        '--end-date', DATE_MAX,
        '--return-type', RET_TYPE,
        '--rebal-freq', FREQ_M
    ])
    logging.info("Data freezer runs complete.")



    def get_latest_run_dir(base_dir, universe, freq):
        pattern = f"{universe}_{freq}_*"
        dirs = sorted(Path(base_dir).glob(pattern), reverse=True)
        if not dirs:
            raise FileNotFoundError(f"No data directories found for {universe} {freq}")
        return dirs[0]

    BASE_MVO_DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'mvo_data')
    DAILY_DATA_DIR = get_latest_run_dir(BASE_MVO_DATA_DIR, UNIVERSE, FREQ_D)
    MONTHLY_DATA_DIR = get_latest_run_dir(BASE_MVO_DATA_DIR, UNIVERSE, FREQ_M)
    logging.info(f"Latest daily data dir: {DAILY_DATA_DIR}")
    logging.info(f"Latest monthly data dir: {MONTHLY_DATA_DIR}")


    rets_daily = pd.read_pickle(os.path.join(DAILY_DATA_DIR, 'returns.pkl'))
    rets_monthly = pd.read_pickle(os.path.join(MONTHLY_DATA_DIR, 'returns.pkl'))

    factors_daily = pd.read_pickle(os.path.join(DAILY_DATA_DIR, 'fama_french_factors.pkl'))
    factors_monthly = pd.read_pickle(os.path.join(MONTHLY_DATA_DIR, 'fama_french_factors.pkl'))
    logging.info(f"Loaded returns and factors for daily and monthly frequencies.")

    # Check if stock was active in first few periods (e.g., first 12 months)
    n_periods = 12
    early_periods_active = (rets_monthly.iloc[:n_periods] != 0).any(axis=0)
    full_history_rets = rets_monthly.loc[:, early_periods_active]
    logging.info(f"Selected {len(full_history_rets.columns)} stocks with full history for first {n_periods} periods.")

    # Select the names of stocks from the monthly data to filter daily data
    selected_stocks = full_history_rets.columns.tolist()
    full_history_rets_d = rets_daily.loc[:, selected_stocks]
    logging.info(f"Filtered daily returns to selected stocks.")

    er_monthly = ret.compute_excess_returns(full_history_rets, factors_monthly['RF'])
    er_daily = ret.compute_excess_returns(full_history_rets_d, factors_daily['RF'])


    train_params_rets = full_history_rets.iloc[args.train_start:args.train_end]
    train_params_factors = factors_monthly.iloc[args.train_start:args.train_end]
    train_params_er = ret.compute_excess_returns(train_params_rets, train_params_factors['RF'])
    train_params_er_daily = ret.compute_excess_returns(rets_daily.iloc[args.train_start:args.train_end], factors_daily.iloc[args.train_start:args.train_end]['RF'])
    logging.info(f"Train split: rows {args.train_start} to {args.train_end} ({len(train_params_rets)} periods)")


    test_params_rets = full_history_rets.iloc[args.val_start:args.val_end]
    test_params_factors = factors_monthly.iloc[args.val_start:args.val_end]
    test_params_er = ret.compute_excess_returns(test_params_rets, test_params_factors['RF'])
    test_params_er_daily = ret.compute_excess_returns(rets_daily.iloc[args.val_start:args.val_end], factors_daily.iloc[args.val_start:args.val_end]['RF'])
    logging.info(f"Validation split: rows {args.val_start} to {args.val_end} ({len(test_params_rets)} periods)")

    # Select the data used for hyperparameter tuning
    MVO_rets = full_history_rets.iloc[args.oos_start:]
    MVO_factors = factors_monthly.iloc[args.oos_start:]
    MVO_er = ret.compute_excess_returns(MVO_rets, MVO_factors)
    MVO_rets_daily = rets_daily.iloc[args.oos_start:]
    MVO_factors_daily = factors_daily.iloc[args.oos_start:]
    MVO_er_daily = ret.compute_excess_returns(MVO_rets_daily, MVO_factors_daily['RF'])
    logging.info(f"OOS split: rows {args.oos_start} to end ({len(MVO_rets)} periods)")





    # --- Saving splits and metadata ---
    timestamp = datetime.now().strftime('%Y%m%d')
    splits_dir = Path(PROJECT_ROOT) / 'data' / 'mvo_data' / 'MVO_splits' / f'{UNIVERSE}_{timestamp}'
    splits_dir.mkdir(parents=True, exist_ok=True)

    def save_split(df, name):
        df.to_pickle(splits_dir / f'{name}.pkl')
        logging.info(f"Saved {name} to {splits_dir / f'{name}.pkl'} (shape: {df.shape})")

    # Save full history
    save_split(full_history_rets, 'full_history_returns')
    save_split(full_history_rets_d, 'full_history_returns_daily')
    save_split(er_monthly, 'full_history_excess_returns')
    save_split(er_daily, 'full_history_excess_returns_daily')
    save_split(factors_monthly, 'full_history_factors')
    save_split(factors_daily, 'full_history_factors_daily')
    
    # Save train splits
    save_split(train_params_rets, 'train_returns')
    save_split(train_params_factors, 'train_factors')
    save_split(train_params_er, 'train_excess_returns')
    save_split(train_params_er_daily, 'train_excess_returns_daily')

    # Save validation splits
    save_split(test_params_rets, 'validation_returns')
    save_split(test_params_factors, 'validation_factors')
    save_split(test_params_er, 'validation_excess_returns')
    save_split(test_params_er_daily, 'validation_excess_returns_daily')

    # Save OOS splits
    save_split(MVO_rets, 'oos_returns')
    save_split(MVO_factors, 'oos_factors')
    save_split(MVO_er, 'oos_excess_returns')
    save_split(MVO_rets_daily, 'oos_returns_daily')
    save_split(MVO_factors_daily, 'oos_factors_daily')
    save_split(MVO_er_daily, 'oos_excess_returns_daily')

    # Save metadata with date ranges
    def get_date_range(df):
        if df.empty:
            return [None, None]
        idx = df.index
        return [str(idx[0]), str(idx[-1])]

    metadata = {
        'timestamp': timestamp,
        'universe': UNIVERSE,
        'source_dirs': {
            'daily': f"{DAILY_DATA_DIR} (removed after split; generated by data_freezer.py)",
            'monthly': f"{MONTHLY_DATA_DIR} (removed after split; generated by data_freezer.py)"
        },
        'split_indices': {
            'train': {'start': args.train_start, 'end': args.train_end},
            'validation': {'start': args.val_start, 'end': args.val_end},
            'oos': {'start': args.oos_start, 'end': None}
        },
        'date_ranges': {
            'train': get_date_range(train_params_rets),
            'validation': get_date_range(test_params_rets),
            'oos': get_date_range(MVO_rets)
        },
        'columns': {
            'train': train_params_rets.columns.tolist(),
            'validation': test_params_rets.columns.tolist(),
            'oos': MVO_rets.columns.tolist()
        },
        'n_periods': {
            'train': len(train_params_rets),
            'validation': len(test_params_rets),
            'oos': len(MVO_rets)
        }
    }
    with open(splits_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    logging.info(f"Saved metadata to {splits_dir / 'metadata.json'}.")


        # Remove the bulk data directories after splitting
    try:
        shutil.rmtree(DAILY_DATA_DIR)
        shutil.rmtree(MONTHLY_DATA_DIR)
        logging.info(f"Removed bulk data directories: {DAILY_DATA_DIR}, {MONTHLY_DATA_DIR}")
    except Exception as e:
        logging.error(f"Error removing bulk data directories: {e}")

if __name__ == "__main__":
    main()


