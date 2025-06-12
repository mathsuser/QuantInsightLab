"""
fetch_asset_class_data.py

Fetches asset class data from Yahoo Finance and computes returns.

Enhancements: 
- argparse for better CLI handling
- Error handling for data fetching

"""

import yfinance as yf
import pandas as pd
import sys
import os
sys.path.append(os.path.abspath("src"))
from performance.returns import compute_returns
from shared.data_loader import fetch_yahoo_data



def main():

    # === Constants ===
    INPUT_CSV = "data/raw/asset_ticker_map.csv"
    OUTPUT_DIR = "data/processed/"
    START_DATE = "2005-01-01"
    END_DATE = "2020-01-01"


    # === Read asset-ticker map ===
    tickers_df = pd.read_csv(INPUT_CSV)


    # === Process each ETF ===
    for _, row in tickers_df.iterrows():
        asset = row["asset"]
        ticker = row["ticker"]
        print(f"Fetching data for {asset} ({ticker})...")

        try:
            # Fetch data from Yahoo Finance
            price_df = fetch_yahoo_data(
                ticker=ticker,
                start_date=START_DATE,
                end_date=END_DATE,
                freq="MS",
                auto_adjust=False,
                include_dividends=True
            )
            
            # compute_returns expects a DataFrame with a 'Price' column
            rets = compute_returns(price_df, method='arithmetic', auto_adjust=False, asset_label=None)


            # Save to file
            output_file = os.path.join(OUTPUT_DIR, f"{asset.lower().replace(' ', '_')}.pkl")
            rets.to_pickle(output_file)
            print(f"[✓] Saved {asset}.pkl")

        except Exception as e:
            print(f"[✗] Error processing {ticker} ({asset}): {e}")


if __name__ == "__main__":
    print("Starting asset class data fetch...")
    main()
    print("Asset class data fetch completed.")