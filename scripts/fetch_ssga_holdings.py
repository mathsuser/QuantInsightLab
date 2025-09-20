"""

fetch_ssga_holdings.py

Pipeline script to download, clean, and save ticker lists for SSGA sector ETFs.

Features:
- Accepts ETF tickers as arguments (--tickers)
- Optional date argument (--date), defaults to today
- Downloads holdings Excel files from SSGA - Saved in "data/raw"
- Cleans and processes data from the Excel files - Saved in "data/processed"
- Saves tickers to a text file

Usage:
    python scripts/fetch_ssga_holdings.py --tickers XLK XLF XLV --date 2024-12-31

Default usage:

Tickers: XLB XLC XLE XLF XLI XLK XLP XLRE XLSR XLU XLV XLY
Date (optional): YYYY-MM-DD (defaults to today if omitted) 


    
Author: Fatima-Ezzahra Jabiri
Date: 2025 - 06 - 04
Updated: 2025 - 09 - 19
"""

import os
import requests
import pandas as pd
from datetime import datetime
from typing import Optional
import argparse

DEFAULT_TICKERS = ["XLB","XLC","XLE","XLF","XLI","XLK","XLP","XLRE","XLSR","XLU","XLV","XLY"]

def download_holdings(etf_ticker: str, date: Optional[datetime] = None, save_dir: str = "data/raw") -> Optional[str]:
    """
    Download the holdings Excel file for a given ETF ticker from SSGA and save it.

    Parameters:
    - etf_ticker (str): ETF ticker (e.g., "XLK").
    - date (datetime, optional): Date used for filename (defaults to today).
    - save_dir (str): Directory to save the raw Excel file.

    Returns:
    - file_path (str): Path to the saved Excel file, or None if failed.
    """
    # Save raw files under a dated subdirectory for provenance
    if date is None:
        date = datetime.today()
    date_str = date.strftime('%Y%m%d')
    dated_raw_dir = os.path.join(save_dir, f"us_equities_tickers_{date_str}")
    os.makedirs(dated_raw_dir, exist_ok=True)
    url = f"https://www.ssga.com/us/en/intermediary/library-content/products/fund-data/etfs/us/holdings-daily-us-en-{etf_ticker.lower()}.xlsx"
    if date is None:
        date = datetime.today()
    file_name = f"{date_str}_{etf_ticker.upper()}.xlsx"
    file_path = os.path.join(dated_raw_dir, file_name)

    response = requests.get(url)
    if response.status_code == 200:
        with open(file_path, "wb") as f:
            f.write(response.content)
        return file_path
    else:
        print(f"❌ Failed to download {etf_ticker}. Status: {response.status_code}")
        return None


def process_holdings(file_path: str) -> Optional[pd.DataFrame]:
    """
    Process the raw holdings Excel file into a clean DataFrame.

    - Skips metadata rows.
    - Removes blank rows and placeholder holdings.

    Parameters:
    - file_path (str): Path to the raw Excel file.

    Returns:
    - DataFrame of cleaned holdings or None if processing failed.
    """
    try:
        df = pd.read_excel(file_path, skiprows=4)
        blank_row = df[df.isnull().all(axis=1)].index.min()
        if pd.notna(blank_row):
            df = df.iloc[:blank_row]
        df = df[~df["Name"].isin(["SSI US GOV MONEY MARKET CLASS", "US DOLLAR"])]
        df = df.reset_index(drop=True)
        return df
    except Exception as e:
        print(f"❌ Error processing {file_path}: {e}")
        return None


def save_ticker_list(df: pd.DataFrame, etf_ticker: str, date: Optional[datetime] = None, save_dir: str = "data/processed") -> Optional[str]:
    """
    Save the list of tickers from a holdings DataFrame to a .txt file.

    Parameters:
    - df (pd.DataFrame): Holdings DataFrame with a 'Ticker' column.
    - etf_ticker (str): ETF ticker (e.g., "XLK").
    - date (datetime, optional): Date used in filename (defaults to today).
    - save_dir (str): Directory to save the processed ticker list.

    Returns:
    - file_path (str): Path to saved text file, or None if failed.
    """
    # Save processed outputs under a dated subdirectory for easy lookup
    if date is None:
        date = datetime.today()
    date_str = date.strftime('%Y%m%d')
    dated_processed_dir = os.path.join(save_dir, f"us_equities_tickers_{date_str}")
    os.makedirs(dated_processed_dir, exist_ok=True)
    file_name = f"{date_str}_{etf_ticker.upper()}_tickers.txt"
    file_path = os.path.join(dated_processed_dir, file_name)
    try:
        tickers = df['Ticker'].dropna().astype(str).unique()
        with open(file_path, 'w') as f:
            for ticker in tickers:
                f.write(f"{ticker}\n")
        return file_path
    except Exception as e:
        print(f"⚠️ Could not save ticker list for {etf_ticker}: {e}")
        return None



def parse_args():
    parser = argparse.ArgumentParser(description="Download and process SSGA ETF holdings.")
    parser.add_argument('--tickers', nargs='+', default=DEFAULT_TICKERS, help="List of ETF tickers (e.g., XLK XLF XLV)")
    parser.add_argument('--date', type=str, help="Date in YYYY-MM-DD format (optional)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Parse date
    if args.date:
        try:
            date_obj = datetime.strptime(args.date, "%Y-%m-%d")
        except ValueError:
            print("❌ Invalid date format. Use YYYY-MM-DD.")
            exit(1)
    else:
        date_obj = datetime.today()

    for etf in args.tickers:
        print(f"🔄 Processing {etf} for date {date_obj.strftime('%Y-%m-%d')}...")
        raw_file = download_holdings(etf, date=date_obj)
        if raw_file:
            df = process_holdings(raw_file)
            if df is not None:
                print(f"✅ {etf}: {len(df)} holdings processed.")
                tickers_path = save_ticker_list(df, etf, date=date_obj)
                if tickers_path:
                    print(f"📄 Ticker list saved to: {tickers_path}")
            else:
                print(f"⚠️ Failed to clean data for {etf}")
        else:
            print(f"❌ Could not download {etf}")