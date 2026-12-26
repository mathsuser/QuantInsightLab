#!/usr/bin/env python3
"""
Script: data_freezer.py
Purpose: Freeze MVO data for analysis - fetch returns, FF factors, align dates and save
Author: Fatima Ezzahra Jabiri
Created: 2025-10-07

Description:
- Fetches returns from fallback cache for specified universe
- Loads Fama-French factors from raw data
- Trims data to specified date range
- Aligns dates and saves for MVO analysis
- Supports US equity sectors (XLK, XLF, etc.) and other universes
"""

import argparse
import pandas as pd
import numpy as np
import os
import json
from pathlib import Path
from datetime import datetime


# === Default Parameters ===
DEFAULT_START_DATE = "2000-01-01"
DEFAULT_END_DATE = "2025-10-31"
DEFAULT_REBAL_FREQ = "monthly"  # Options: daily, monthly (FF data only available for these frequencies)
DEFAULT_UNIVERSE = "index_etfs"

# === Paths ===
BASE_DIR = Path(__file__).parent.parent.parent
MVO_DATA_DIR = BASE_DIR / "data" / "mvo_data"
PROCESSED_RETURNS_DIR = MVO_DATA_DIR / "returns"
FF_DATA_DIR = MVO_DATA_DIR / "factors"




def setup_logging():
    """Basic logging setup"""
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def load_universe_tickers(universe_name):
    """
    Load ticker list for specified universe from processed returns directories
    
    Parameters:
    - universe_name: str, name of universe (e.g., 'XLK', 'XLF', 'XLE')
    
    Returns:
    - list: ticker symbols (for this script, just returns the universe name as it's a sector ETF)
    """
    logger = setup_logging()
    
    # Check if universe exists in processed returns
    universe_dir = PROCESSED_RETURNS_DIR / universe_name.upper()
    
    if not universe_dir.exists():
        available_universes = [d.name for d in PROCESSED_RETURNS_DIR.iterdir() if d.is_dir()]
        raise ValueError(f"Universe '{universe_name}' not found in processed returns. "
                        f"Available: {sorted(available_universes)}")
    
    logger.info(f"Found universe '{universe_name}' in processed returns")
    
    # For sector ETFs, we just return the universe name as the ticker
    # The actual constituents are handled in the processed returns files
    return [universe_name.upper()]

def list_available_universes():
    """List all available universe directories from processed returns"""
    if not PROCESSED_RETURNS_DIR.exists():
        return []
    
    universe_dirs = [d.name for d in PROCESSED_RETURNS_DIR.iterdir() if d.is_dir()]
    return sorted(universe_dirs)

def load_returns_from_processed(universe_name, freq='monthly', return_type='total_returns'):
    """
    Load returns data from processed returns directory
    
    Parameters:
    - universe_name: str, universe name (e.g., 'XLK', 'XLF')
    - freq: str, frequency ('daily', 'weekly', 'monthly')
    - return_type: str, type of returns ('basic_returns', 'total_returns', 'dividends')
    
    Returns:
    - pd.DataFrame: returns data with datetime index
    """
    logger = setup_logging()
    
    # Map frequency to file naming convention
    freq_map = {'daily': 'D', 'weekly': 'W', 'monthly': 'M'}
    freq_code = freq_map.get(freq, freq.upper()[0])
    # Construct filename as produced by fetch_mvo_returns.py
    filename = f"{universe_name}_{freq}_total_returns.pkl" if return_type == "total_returns" else f"{universe_name}_{freq}_{return_type}.pkl"
    returns_file = PROCESSED_RETURNS_DIR / filename
    if not returns_file.exists():
        available_files = list(PROCESSED_RETURNS_DIR.glob("*.pkl"))
        raise FileNotFoundError(f"Returns file not found: {returns_file}\nAvailable files: {[f.name for f in available_files]}")
    logger.info(f"Loading returns from: {returns_file}")
    try:
        returns_df = pd.read_pickle(returns_file)
    except Exception as e:
        logger.warning(f"Failed to load pickle file directly: {e}")
        logger.info("Attempting to load with compatibility mode...")
        try:
            import pickle
            with open(returns_file, 'rb') as f:
                returns_df = pickle.load(f)
        except Exception as e2:
            logger.warning(f"Failed to load with pickle.load: {e2}")
            try:
                import pickle
                with open(returns_file, 'rb') as f:
                    returns_df = pickle.load(f)
            except:
                logger.warning("Alternative pickle loading failed")
                logger.error(f"All pickle loading strategies failed.")
                logger.error(f"The pickle file was created with an incompatible NumPy version.")
                logger.error(f"You may need to regenerate the processed returns data.")
                raise Exception(f"Cannot load returns data: Pickle compatibility issue. Original error: {e}")
    if not isinstance(returns_df.index, pd.DatetimeIndex):
        returns_df.index = pd.to_datetime(returns_df.index)
    logger.info(f"Loaded returns for {len(returns_df.columns)} assets, date range: {returns_df.index.min()} to {returns_df.index.max()}")
    return returns_df

def load_fama_french_factors(freq='monthly'):
    """
    Load Fama-French factor data
    Returns: pd.DataFrame with datetime index
    """
    logger = setup_logging()
    # Try both full and short freq codes
    freq_map = {'monthly': 'M', 'daily': 'D'}
    candidates = [freq, freq_map.get(freq, freq[0].upper())]
    ff_file = None
    for f in candidates:
        candidate = FF_DATA_DIR / f"fama_french_5f_{f}.pkl"
        if candidate.exists():
            ff_file = candidate
            break
    if ff_file is None:
        raise FileNotFoundError(f"Fama-French {freq} data not found in any of: {[str(FF_DATA_DIR / f'fama_french_5f_{f}.pkl') for f in candidates]}")
    logger.info(f"Loading Fama-French {freq} factors from: {ff_file}")
    ff_data = pd.read_pickle(ff_file)
    if not isinstance(ff_data.index, pd.DatetimeIndex):
        ff_data.index = pd.to_datetime(ff_data.index)
    logger.info(f"Loaded FF factors, date range: {ff_data.index.min()} to {ff_data.index.max()}")
    return ff_data

def load_momentum_factor(freq='monthly'):
    """
    Load Fama-French momentum factor data
    Returns: pd.DataFrame with datetime index
    """
    logger = setup_logging()
    freq_map = {'monthly': 'M', 'daily': 'D'}
    candidates = [freq, freq_map.get(freq, freq[0].upper())]
    mom_file = None
    for f in candidates:
        for ext in ['pkl', 'csv']:
            candidate = MVO_DATA_DIR / "factors" / f"fama_french_momentum_{f}.{ext}"
            if candidate.exists():
                mom_file = candidate
                break
        if mom_file:
            break
    if mom_file is None:
        raise FileNotFoundError(f"Momentum factor file not found in any of: {[str(MVO_DATA_DIR / 'factors' / f'fama_french_momentum_{f}_factor.{ext}') for f in candidates for ext in ['pkl','csv']]}")
    logger.info(f"Loading momentum factor from: {mom_file}")
    if mom_file.suffix == ".pkl":
        mom_data = pd.read_pickle(mom_file)
    else:
        mom_data = pd.read_csv(mom_file, index_col=0, parse_dates=True)
    if not isinstance(mom_data.index, pd.DatetimeIndex):
        mom_data.index = pd.to_datetime(mom_data.index)
    # If loaded as Series, convert to DataFrame
    if isinstance(mom_data, pd.Series):
        mom_data = mom_data.to_frame("Momentum")
    elif mom_data.shape[1] == 1:
        mom_data.columns = ["Momentum"]
    logger.info(f"Loaded momentum factor, date range: {mom_data.index.min()} to {mom_data.index.max()}")
    return mom_data

def trim_and_align_data(returns_df, ff_data, mom_data, start_date, end_date):
    """
    Trim data to date range and align indices, then concatenate FF and momentum factors
    Returns: (returns_aligned, factors_aligned)
    """
    logger = setup_logging()
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    logger.info(f"Trimming data to range: {start_date} to {end_date}")
    returns_trimmed = returns_df.loc[start_dt:end_dt]
    ff_trimmed = ff_data.loc[start_dt:end_dt]
    mom_trimmed = mom_data.loc[start_dt:end_dt]
    for frame in (returns_trimmed, ff_trimmed, mom_trimmed):
        if (not frame.index.is_unique or not frame.index.is_monotonic_increasing
                or not frame.columns.is_unique):
            raise ValueError("Duplicate labels or unordered input")
    # Find common dates
    common_dates = returns_trimmed.index.intersection(ff_trimmed.index).intersection(mom_trimmed.index)
    if len(common_dates) == 0:
        raise ValueError("No overlapping dates between returns, FF factors, and momentum in specified range")
    for frame in (returns_trimmed, ff_trimmed, mom_trimmed):
        if not frame.loc[common_dates[0]:common_dates[-1]].index.equals(common_dates):
            raise ValueError("Missing observations inside common coverage")
    returns_aligned = returns_trimmed.loc[common_dates]
    ff_aligned = ff_trimmed.loc[common_dates]
    mom_aligned = mom_trimmed.loc[common_dates]
    # Concatenate FF and momentum factors
    factors_aligned = pd.concat([ff_aligned, mom_aligned], axis=1)
    if (not factors_aligned.columns.is_unique or "RF" not in factors_aligned
            or not np.isfinite(factors_aligned.values).all()
            or not np.isfinite(returns_aligned.values).all()):
        raise ValueError("Invalid factor or return panel")
    logger.info(f"Aligned data: {len(common_dates)} periods, from {common_dates.min()} to {common_dates.max()}")
    return returns_aligned, factors_aligned

def save_mvo_data(returns_df, factors_df, universe_name, start_date, end_date, freq, output_dir):
    """
    Save processed data for MVO analysis (returns and combined factors)
    """
    logger = setup_logging()
    date_str = datetime.now().strftime("%Y%m%d")
    run_dir = output_dir / f"{universe_name}_{freq}_{date_str}"
    run_dir.mkdir(parents=True, exist_ok=False)
    logger.info(f"Saving MVO data to {run_dir}")
    returns_df.to_pickle(run_dir / "returns.pkl")
    returns_df.to_csv(run_dir / "returns.csv")
    factors_df.to_pickle(run_dir / "factors.pkl")
    factors_df.to_csv(run_dir / "factors.csv")
    metadata = {
        "universe": universe_name,
        "start_date": start_date,
        "end_date": end_date,
        "rebalancing_frequency": freq,
        "n_assets": len(returns_df.columns),
        "n_periods": len(returns_df),
        "date_range": {
            "start": returns_df.index.min().strftime("%Y-%m-%d"),
            "end": returns_df.index.max().strftime("%Y-%m-%d")
        },
        "assets": list(returns_df.columns),
        "factors": list(factors_df.columns),
        "created_date": date_str,
        "data_format": "decimal_returns",
        "missing_data_handling": "fillna_zero_for_new_listings"
        #"final_ticker_list": list(returns_df.columns)  # Final tickers after alignment/exclusion
    }
    with open(run_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    import numpy as np
    def clean_nans(d):
        if isinstance(d, dict):
            return {k: clean_nans(v) for k, v in d.items()}
        elif isinstance(d, list):
            return [clean_nans(v) for v in d]
        elif isinstance(d, float) and (np.isnan(d) or np.isinf(d)):
            return None
        return d

    summary_stats = {
        "returns_summary": clean_nans(returns_df.describe().to_dict()),
        "factors_summary": clean_nans(factors_df.describe().to_dict()),
        "correlation_matrix": clean_nans(returns_df.corr().to_dict())
    }
    with open(run_dir / "summary_statistics.json", 'w') as f:
        json.dump(summary_stats, f, indent=2, default=str)
    logger.info(f"Data saved successfully:")
    logger.info(f"  - Returns: {returns_df.shape}")
    logger.info(f"  - Factors: {factors_df.shape}")
    logger.info(f"  - Output directory: {run_dir}")
    return run_dir

def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(
        description="Freeze MVO data for analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Technology sector (XLK) analysis
  python data_freezer.py --universe XLK
  
  # Financial sector with custom date range
  python data_freezer.py --universe XLF --start-date 2010-01-01 --end-date 2023-12-31
  
  # Energy sector with weekly rebalancing and basic returns
  python data_freezer.py --universe XLE --rebal-freq weekly --return-type basic_returns
  
  # List all available US equity sectors
  python data_freezer.py --list-universes
  
Available US Equity Sectors:
  XLK (Technology), XLF (Financials), XLE (Energy), XLV (Healthcare),
  XLI (Industrials), XLP (Consumer Staples), XLY (Consumer Discretionary),
  XLU (Utilities), XLB (Materials), XLRE (Real Estate), etc.
        """
    )
    
    parser.add_argument(
        '--universe', '-u',
        type=str,
        default=DEFAULT_UNIVERSE,
        help=f'US Equity sector code (default: {DEFAULT_UNIVERSE}). Use --list-universes to see all available sectors.'
    )
    
    parser.add_argument(
        '--start-date', '-s',
        type=str,
        default=DEFAULT_START_DATE,
        help=f'Start date in YYYY-MM-DD format (default: {DEFAULT_START_DATE})'
    )
    
    parser.add_argument(
        '--end-date', '-e',
        type=str,
        default=DEFAULT_END_DATE,
        help=f'End date in YYYY-MM-DD format (default: {DEFAULT_END_DATE})'
    )
    
    parser.add_argument(
        '--rebal-freq', '-f',
        type=str,
        choices=['daily', 'monthly'],  # removed weekly and quarterly as FF data not available
        default=DEFAULT_REBAL_FREQ,
        help=f'Rebalancing frequency (default: {DEFAULT_REBAL_FREQ}). Note: Only daily and monthly FF data available'
    )
    
    parser.add_argument(
        '--return-type', '-t',
        type=str,
        choices=['basic_returns', 'total_returns', 'dividends'],
        default='total_returns',
        help='Type of returns to use (default: total_returns)'
    )
    
    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default=str(MVO_DATA_DIR),
        help=f'Output directory (default: {MVO_DATA_DIR})'
    )
    
    parser.add_argument(
        '--list-universes',
        action='store_true',
        help='List available universes and exit'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Verbose output'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging()
    
    # List universes and exit
    if args.list_universes:
        universes = list_available_universes()
        print("Available universes:")
        for universe in sorted(universes):
            print(f"  - {universe}")
        return
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        logger.info("=== MVO Data Freezer ===")
        logger.info(f"Universe: {args.universe}")
        logger.info(f"Date range: {args.start_date} to {args.end_date}")
        logger.info(f"Frequency: {args.rebal_freq}")
        logger.info(f"Return type: {args.return_type}")
        
        # Load returns data from processed returns
        returns_df = load_returns_from_processed(
            args.universe, freq=args.rebal_freq, return_type=args.return_type
        )
        # Load FF factors
        ff_data = load_fama_french_factors(freq=args.rebal_freq)
        # Load momentum factor
        mom_data = load_momentum_factor(freq=args.rebal_freq)
        # Trim and align data, concatenate factors
        returns_aligned, factors_aligned = trim_and_align_data(
            returns_df, ff_data, mom_data, args.start_date, args.end_date
        )
        # Save processed data
        run_dir = save_mvo_data(
            returns_aligned, factors_aligned, args.universe,
            args.start_date, args.end_date, args.rebal_freq, output_dir
        )
        logger.info("=== Data Freezing Complete ===")
        logger.info(f"Output saved to: {run_dir}")
        
    except Exception as e:
        logger.error(f"Error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())