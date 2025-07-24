"""
fetch_index_etf_asset_universe.py

Fetches price data and calculates returns for all tickers in asset_universe.json (Index ETFs).
Saves returns and metadata in a versioned output directory.

Workflow:
1. Load tickers from asset_universe.json
2. Fetch price data for each frequency
3. Calculate returns
4. Save returns and metadata
5. Print summary and execution time

Author: Fatima Ezzahra Jabiri
Created on: 2025-07-24
"""

import os
import sys
import json
import time
from datetime import datetime


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
# get current working directory
sys.path.append(os.getcwd())  

from src.shared.universal_yahoo_fetcher import UniversalYahooFetcher
from src.performance.compute_returns_universal import compute_returns_universal

run_date = datetime.now().strftime("%Y%m%d")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, f"data/processed/Index_ETFs/Index_ETFs_returns_{run_date}")
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# Load tickers from asset_universe.json

ASSET_UNIVERSE_PATH = os.path.join(PROJECT_ROOT, "data/raw/asset_universe.json")

fetcher = UniversalYahooFetcher()
START_DATE = "1995-01-01"
END_DATE = "2025-06-30"
FREQUENCIES = ["daily", "monthly"]
freq_map = {"daily": "D", "weekly": "W", "monthly": "M"}

def main():
    start_time = time.time()
    price_data = {}
    returns_data = {}
    for freq in FREQUENCIES:
        print(f"\nFetching price data for frequency: {freq}")
        try:
            data = fetcher.fetch_yahoo_universal(
                ticker_json_file=ASSET_UNIVERSE_PATH,
                start_date=START_DATE,
                end_date=END_DATE,
                frequency=freq,
                data_types=["close", "adj_close", "dividends"],
                use_fallback=True,
                save_fallback=False
            )
            price_data[freq] = data
            print(f"Fetched {len(data)} records for {freq} frequency.")
            returns = compute_returns_universal(
                data,
                method='arithmetic',
                use_adjusted=True,
                include_dividends=True,
                asset_label="IndexETFUniverse",
                freq=freq_map.get(freq, "M")
            )
            returns_data[freq] = returns
            print(f"\nReturns for {freq} frequency:")
            print(f"Total return records: {len(returns)}")

            returns_filename = f"index_etf_universe_{freq}_returns.pkl"
            returns_path = os.path.join(OUTPUT_DIR, returns_filename)
            returns.to_pickle(returns_path)
            print(f"✅ Saved returns to {returns_path}")

            start_date = returns.index.min()
            end_date = returns.index.max()
            metadata = {
                "asset": "IndexETFUniverse",
                "frequency": freq,
                "columns": list(returns.columns),
                "start_date": str(start_date) if start_date is not None else None,
                "end_date": str(end_date) if end_date is not None else None,
                "row_count": len(returns),
                "output_file": returns_filename
            }
            metadata_filename = f"index_etf_universe_{freq}_metadata.json"
            metadata_path = os.path.join(OUTPUT_DIR, metadata_filename)
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)
            print(f"✅ Saved metadata to {metadata_path}")

        except Exception as e:
            print(f"Error fetching or calculating returns for {freq}: {e}")
            price_data[freq] = None
            returns_data[freq] = None

    end_time = time.time()
    elapsed = end_time - start_time
    print(f"\nTotal execution time: {elapsed:.2f} seconds")

if __name__ == "__main__":
    main()
