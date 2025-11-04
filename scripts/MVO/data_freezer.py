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
import warnings
warnings.filterwarnings('ignore')

# === Default Parameters ===
DEFAULT_START_DATE = "2000-01-01"
DEFAULT_END_DATE = "2025-09-15"
DEFAULT_REBAL_FREQ = "monthly"  # Options: daily, monthly (FF data only available for these frequencies)
DEFAULT_UNIVERSE = "XLE"

# === Paths ===
BASE_DIR = Path(__file__).parent.parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_RETURNS_DIR = DATA_DIR / "processed" / "returns" / "us_equities"
FF_DATA_DIR = RAW_DIR
MVO_DATA_DIR = DATA_DIR / "mvo_data"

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
    
    # Construct path to processed returns
    universe_dir = PROCESSED_RETURNS_DIR / universe_name.upper()
    
    if not universe_dir.exists():
        available_universes = [d.name for d in PROCESSED_RETURNS_DIR.iterdir() if d.is_dir()]
        raise ValueError(f"Universe '{universe_name}' not found in processed returns. "
                        f"Available: {available_universes}")
    
    # Find the latest date directory
    date_dirs = [d for d in universe_dir.iterdir() if d.is_dir() and d.name.isdigit()]
    if not date_dirs:
        raise ValueError(f"No data directories found for universe '{universe_name}'")
    
    latest_date_dir = max(date_dirs, key=lambda x: x.name)
    logger.info(f"Using data from: {latest_date_dir}")
    
    # Construct filename
    filename = f"us_equities_{universe_name.upper()}_{freq_code}_{return_type}.pkl"
    returns_file = latest_date_dir / filename
    
    if not returns_file.exists():
        available_files = list(latest_date_dir.glob("*.pkl"))
        raise FileNotFoundError(f"Returns file not found: {returns_file}\n"
                               f"Available files: {[f.name for f in available_files]}")
    
    logger.info(f"Loading returns from: {returns_file}")
    
    # Load returns data with comprehensive compatibility handling
    try:
        returns_df = pd.read_pickle(returns_file)
    except Exception as e:
        logger.warning(f"Failed to load pickle file directly: {e}")
        logger.info("Attempting to load with compatibility mode...")
        
        # Try multiple fallback strategies
        try:
            # Strategy 1: Try loading with pickle directly
            import pickle
            with open(returns_file, 'rb') as f:
                returns_df = pickle.load(f)
        except Exception as e2:
            logger.warning(f"Failed to load with pickle.load: {e2}")
            
            try:
                # Strategy 2: Try with different pickle module
                import pickle
                with open(returns_file, 'rb') as f:
                    returns_df = pickle.load(f)
            except:
                logger.warning("Alternative pickle loading failed")
                
                # Strategy 3: Manual data reconstruction
                logger.error(f"All pickle loading strategies failed.")
                logger.error(f"The pickle file was created with an incompatible NumPy version.")
                logger.error(f"You may need to regenerate the processed returns data.")
                raise Exception(f"Cannot load returns data: Pickle compatibility issue. "
                              f"Original error: {e}")
    
    # Ensure datetime index
    if not isinstance(returns_df.index, pd.DatetimeIndex):
        returns_df.index = pd.to_datetime(returns_df.index)
    
    logger.info(f"Loaded returns for {len(returns_df.columns)} assets, "
                f"date range: {returns_df.index.min()} to {returns_df.index.max()}")
    
    return returns_df

def load_fama_french_factors(freq='monthly'):
    """
    Load Fama-French factor data
    
    Parameters:
    - freq: str, frequency ('daily', 'monthly')
    
    Returns:
    - pd.DataFrame: FF factor data with datetime index
    """
    logger = setup_logging()
    
    ff_file = FF_DATA_DIR / f"fama_french_5f_{freq}.pkl"
    
    if not ff_file.exists():
        raise FileNotFoundError(f"Fama-French {freq} data not found: {ff_file}")
    
    logger.info(f"Loading Fama-French {freq} factors...")
    ff_data = pd.read_pickle(ff_file)
    
    # Ensure datetime index (should already be correct from your script)
    if not isinstance(ff_data.index, pd.DatetimeIndex):
        ff_data.index = pd.to_datetime(ff_data.index)
    
    logger.info(f"Loaded FF factors, date range: {ff_data.index.min()} to {ff_data.index.max()}")
    
    return ff_data

def trim_and_align_data(returns_df, ff_data, start_date, end_date):
    """
    Trim data to date range and align indices
    
    Parameters:
    - returns_df: pd.DataFrame, asset returns
    - ff_data: pd.DataFrame, FF factors
    - start_date: str, start date
    - end_date: str, end date
    
    Returns:
    - tuple: (trimmed_returns, trimmed_ff_factors)
    """
    logger = setup_logging()
    
    # Convert date strings
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    
    logger.info(f"Trimming data to range: {start_date} to {end_date}")
    
    # Trim returns data
    returns_trimmed = returns_df.loc[start_dt:end_dt]
    
    # Trim FF data
    ff_trimmed = ff_data.loc[start_dt:end_dt]
    
    # Find common dates
    common_dates = returns_trimmed.index.intersection(ff_trimmed.index)
    
    if len(common_dates) == 0:
        raise ValueError("No overlapping dates between returns and FF factors in specified range")
    
    # Align both datasets
    returns_aligned = returns_trimmed.loc[common_dates]
    ff_aligned = ff_trimmed.loc[common_dates]
    
    logger.info(f"Aligned data: {len(common_dates)} periods, "
                f"from {common_dates.min()} to {common_dates.max()}")
    
    return returns_aligned, ff_aligned

def save_mvo_data(returns_df, ff_data, universe_name, start_date, end_date, freq, output_dir):
    """
    Save processed data for MVO analysis
    
    Parameters:
    - returns_df: pd.DataFrame, asset returns
    - ff_data: pd.DataFrame, FF factors  
    - universe_name: str, universe identifier
    - start_date, end_date: str, date range
    - freq: str, rebalancing frequency
    - output_dir: Path, output directory
    """
    logger = setup_logging()
    
    # Create date-based directory (just date, no time)
    date_str = datetime.now().strftime("%Y%m%d")
    run_dir = output_dir / f"{universe_name}_{freq}_{date_str}"
    run_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Saving MVO data to {run_dir}")
    
    # Save returns data
    returns_df.to_pickle(run_dir / "returns.pkl")
    returns_df.to_csv(run_dir / "returns.csv")
    
    # Save FF factors
    ff_data.to_pickle(run_dir / "fama_french_factors.pkl")
    ff_data.to_csv(run_dir / "fama_french_factors.csv")
    
    # Create metadata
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
        "ff_factors": list(ff_data.columns),
        "created_date": date_str,
        "data_format": "decimal_returns",
        "missing_data_handling": "fillna_zero_for_new_listings"
    }
    
    # Save metadata
    with open(run_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    
    # Save summary statistics
    summary_stats = {
        "returns_summary": returns_df.describe().to_dict(),
        "ff_factors_summary": ff_data.describe().to_dict(),
        "correlation_matrix": returns_df.corr().to_dict()
    }
    
    with open(run_dir / "summary_statistics.json", 'w') as f:
        json.dump(summary_stats, f, indent=2, default=str)
    
    logger.info(f"Data saved successfully:")
    logger.info(f"  - Returns: {returns_df.shape}")
    logger.info(f"  - FF Factors: {ff_data.shape}")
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
        
        # Trim and align data
        returns_aligned, ff_aligned = trim_and_align_data(
            returns_df, ff_data, args.start_date, args.end_date
        )
        
        # Save processed data
        run_dir = save_mvo_data(
            returns_aligned, ff_aligned, args.universe,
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