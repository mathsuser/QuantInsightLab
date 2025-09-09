
"""
fetch_asset_class_data_engine.py

Workflow Outline:
1. Configuration (DONE)
   - Specify input file (JSON, list, or dict), start/end dates, frequency, and output directory.
2. Load Tickers (DONE)
   - Use UniversalYahooFetcher methods to load tickers from supported formats.
3. Fetch Price Data (DONE)
   - Call fetch_yahoo_universal() with tickers and parameters.
4. Calculate Returns (DONE)
   - Use compute_returns_universal to process fetched price data.
5. Standardize and Save Output (DONE)
   - Save standardized returns DataFrame as .pkl in output directory.
   - Optionally, save metadata as .json.
6. Summary Reporting (DONE)
   - Print summary statistics (number of assets, date range, mean/volatility, etc.).

Follow this workflow step-by-step to build and validate the first working version of the engine.

Remarks for future improvements:
- The yahoo fetcher returns both close and adjusted close even if we ask for adjusted close only.

Authors: Fatima Ezzahra Jabiri
Date: 2025-09-08
"""

# === Configuration ===
import os
import sys
import json
import time
from datetime import datetime


# Add src directory to sys.path for module imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR,  ".."))

# get current working directory
sys.path.append(os.getcwd())  




from src.shared.universal_yahoo_fetcher import UniversalYahooFetcher
from src.performance.compute_returns_universal import compute_returns_universal



START_DATE = "1995-01-01"
END_DATE = "2025-09-01"
FREQUENCIES = ["monthly", "daily", "weekly"]  

run_date = datetime.now().strftime("%Y%m%d")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, f"data/processed/us_equities_returns_{run_date}")


# Directory validation before running main
EXPECTED_ROOT = "/Users/fatima.ezzahra.jabiri/Desktop/QuantInsightLab"
EXPECTED_OUTPUT_PREFIX = os.path.join(EXPECTED_ROOT, "data/processed/us_equities_returns_")
if not OUTPUT_DIR.startswith(EXPECTED_OUTPUT_PREFIX):
    print(f"\n❌ Output directory is not in the QuantInsightLab repo! Current OUTPUT_DIR: {OUTPUT_DIR}")
    print("Please fix the PROJECT_ROOT assignment before running the script.")
    import sys; sys.exit(1)

freq_map = {
    "daily": "D",
    "weekly": "W",
    "monthly": "M"
}


# === Load Tickers ===

SECTOR_FILES = {
    "XLB": "data/processed/us_equities_tickers_20250710/20250710_XLB_tickers.txt",
    "XLC": "data/processed/us_equities_tickers_20250710/20250710_XLC_tickers.txt",
    "XLE": "data/processed/us_equities_tickers_20250710/20250710_XLE_tickers.txt",
    "XLF": "data/processed/us_equities_tickers_20250710/20250710_XLF_tickers.txt",
    "XLI": "data/processed/us_equities_tickers_20250710/20250710_XLI_tickers.txt",
    "XLK": "data/processed/us_equities_tickers_20250710/20250710_XLK_tickers.txt",
    "XLP": "data/processed/us_equities_tickers_20250710/20250710_XLP_tickers.txt",
    "XLRE": "data/processed/us_equities_tickers_20250710/20250710_XLRE_tickers.txt",
    "XLSR": "data/processed/us_equities_tickers_20250710/20250710_XLSR_tickers.txt",
    "XLU": "data/processed/us_equities_tickers_20250710/20250710_XLU_tickers.txt",
    "XLV": "data/processed/us_equities_tickers_20250710/20250710_XLV_tickers.txt",
    "XLY": "data/processed/us_equities_tickers_20250710/20250710_XLY_tickers.txt"
}

def load_tickers_from_txt(file_path):
    with open(file_path, 'r') as f:
        return [line.strip() for line in f if line.strip()]

# === Initialize Universal Yahoo Fetcher ===

fetcher = UniversalYahooFetcher()


def main():
    start_time = time.time()
    # Ensure output directory exists
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    for sector, tickers_file in SECTOR_FILES.items():
        print(f"\n=== Processing sector: {sector} ===")
        tickers = load_tickers_from_txt(tickers_file)
        price_data = {}
        returns_data = {}
        for freq in FREQUENCIES:
            print(f"Fetching price data for frequency: {freq}")
            try:
                data = fetcher.fetch_yahoo_universal(
                    tickers=tickers,
                    start_date=START_DATE,
                    end_date=END_DATE,
                    frequency=freq,
                    data_types=["close", "adj_close", "dividends"],
                    use_fallback=True,
                    save_fallback=False
                )
                price_data[freq] = data
                print(f"Fetched {len(data)} records for {freq} frequency.")
                # Calculate returns
                returns = compute_returns_universal(
                    data,
                    method='arithmetic',
                    use_adjusted=True,
                    include_dividends=True,
                    asset_label=sector,
                    freq=freq_map.get(freq, "M")
                )
                returns_data[freq] = returns
                print(f"\nReturns for {freq} frequency:")
                print(f"Total return records: {len(returns)}")

                # === Save returns DataFrame ===
                returns_filename = f"{sector}_{freq}_returns.pkl"
                returns_path = os.path.join(OUTPUT_DIR, returns_filename)
                returns.to_pickle(returns_path)
                print(f"✅ Saved returns to {returns_path}")

                # === Generate and save metadata ===
                start_date = returns.index.min()
                end_date = returns.index.max()
                metadata = {
                    "asset": sector,
                    "frequency": freq,
                    "columns": list(returns.columns),
                    "start_date": str(start_date) if start_date is not None else None,
                    "end_date": str(end_date) if end_date is not None else None,
                    "row_count": len(returns),
                    "output_file": returns_filename
                }
                metadata_filename = f"{sector}_{freq}_metadata.json"
                metadata_path = os.path.join(OUTPUT_DIR, metadata_filename)
                with open(metadata_path, "w") as f:
                    json.dump(metadata, f, indent=2)
                print(f"✅ Saved metadata to {metadata_path}")

            except Exception as e:
                print(f"Error fetching or calculating returns for {sector} {freq}: {e}")
                price_data[freq] = None
                returns_data[freq] = None

        # Print summary of fetched data
        for freq, df in price_data.items():
            if df is not None and not df.empty:
                print(f"\nSummary for {sector} {freq} frequency:")
                print(f"Total records: {len(df)}")
            else:
                print(f"\nNo data fetched for {sector} {freq} frequency.")

        # === Summary Reporting for Returns ===
        for freq, returns in returns_data.items():
            if returns is not None and not returns.empty:
                print(f"\n=== Returns Summary for {sector} {freq} ===")
                asset_count = len(returns.columns)
                print(f"Assets processed: {asset_count}")
                print(f"Date range: {returns.index.min()} to {returns.index.max()}")
                print("Mean returns (first 5 assets):")
                print(returns.mean().head())
                print("Volatility (std) (first 5 assets):")
                print(returns.std().head())
            else:
                print(f"\nNo returns data for {sector} {freq} frequency.")

    # === Execution Time Reporting ===
    end_time = time.time()
    elapsed = end_time - start_time
    print(f"\nTotal execution time: {elapsed:.2f} seconds")


# === Main Execution Block ===




if __name__ == "__main__":
    main()




