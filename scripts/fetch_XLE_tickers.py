"""
Script: fetch_us_energy_stocks_for_factors.py

Fetches US individual equity data from Yahoo for factor modeling.
Reuses universal fetch_yahoo_data() function.
"""

import pandas as pd
import os
import sys
sys.path.append(os.path.abspath("src"))
from performance.returns import compute_returns  
from shared.data_loader import fetch_yahoo_data  # ✅ your unified fetcher function

# === Parameters ===
TICKER_FILE = "data/processed/20250604_XLE_tickers.txt"
OUTPUT_DIR = "data/processed/us_equities/XLE/"
START_DATE = "1960-01-01"
END_DATE = "2025-06-01"
FREQ = "ME"  # Month End (consistent with factor data)

# Create output folder
os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    """
    Main function to fetch and save US energy sector stocks for factor modeling.
    """
    print("Starting US equity factor data fetch...")
    # Load tickers
    with open(TICKER_FILE, "r") as f:
        tickers = [line.strip() for line in f if line.strip()]

    # Main loop
    for ticker in tickers:
        print(f"Fetching data for {ticker}...")

        try:
            # Reuse  universal fetcher
            price_df = fetch_yahoo_data(
                ticker=ticker,
                start_date=START_DATE,
                end_date=END_DATE,
                freq=FREQ,
                auto_adjust=True,          # ✅ total return prices (dividends included)
                include_dividends=False    # ✅ no need for separate dividend column since we're auto-adjusted
            )

            # Compute returns
            returns_df = compute_returns(price_df, method='arithmetic', auto_adjust=True, asset_label=None)

            # Shift index to first of month if FREQ = 'M'
            if FREQ == 'M':
                returns_df.index = returns_df.index + pd.offsets.MonthBegin(1)
               

            # Save prices
            price_file_path = os.path.join(OUTPUT_DIR, f"{ticker}_prices.pkl")
            price_df.to_pickle(price_file_path)
            print(f"[✓] Saved {price_file_path}")

            # Save returns
            file_path = os.path.join(OUTPUT_DIR, f"{ticker}.pkl")
            returns_df.to_pickle(file_path)

            print(f"[✓] Saved {file_path}")

        except Exception as e:
            print(f"[✗] Error processing {ticker}: {e}")

    print("✅ US equity factor data fetch complete.")

if __name__ == "__main__":
    print("Starting US equity factor data fetch...")
    main()
    print("US equity factor data fetch complete.")
# This script fetches US energy sector stocks for factor modeling.