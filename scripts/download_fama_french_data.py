"""
Script: download_fama_french_full.py
Purpose: Download full historical Fama-French 5 Factor data directly from French website
Author: Fatima Ezzahra Jabiri
Created: 2025-06-13
"""

import pandas as pd
import os
import requests
import zipfile
import io

# === Parameters ===
DATA_FOLDER = "data/raw"
URL_MONTHLY = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip"
URL_DAILY = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"

# === Utility function ===
def fetch_and_parse_french(url, freq):
    """
    Download and parse Fama-French ZIP directly
    """
    print(f"Downloading {freq} data...")
    response = requests.get(url)
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        filename = z.namelist()[0]
        with z.open(filename) as f:
            raw = f.read().decode("utf-8")

    # Extract relevant section
    lines = raw.splitlines()
    header_line = None
    for i, line in enumerate(lines):
        if "Mkt-RF" in line or "Mkt-RF" in line:
            header_line = i
            break

    # Read the data section into pandas
    df = pd.read_csv(
        io.StringIO("\n".join(lines[header_line:])),
        sep=",",
    )

    # Clean column names
    df.columns = [col.strip().replace(" ", "_") for col in df.columns]

    # Drop possible non-numeric rows safely
    first_col = df.iloc[:, 0].astype(str)
    df = df[first_col.str.match(r"^\d{6,8}$")]

    # Parse dates
    if freq == "monthly":
        df['Date'] = pd.to_datetime(df.iloc[:, 0], format="%Y%m") + pd.offsets.MonthBegin(0)
    else:
        df['Date'] = pd.to_datetime(df.iloc[:, 0], format="%Y%m%d")

    df = df.drop(columns=df.columns[0])
    df = df.set_index('Date')

    # Convert percentages to decimals
    df = df.apply(pd.to_numeric, errors="coerce") / 100

    return df

# === Main execution ===
if __name__ == "__main__":
    os.makedirs(DATA_FOLDER, exist_ok=True)

    df_monthly = fetch_and_parse_french(URL_MONTHLY, freq="monthly")
    df_monthly.to_csv(f"{DATA_FOLDER}/fama_french_5f_monthly.csv")
    df_monthly.to_pickle(f"{DATA_FOLDER}/fama_french_5f_monthly.pkl")

    df_daily = fetch_and_parse_french(URL_DAILY, freq="daily")
    df_daily.to_csv(f"{DATA_FOLDER}/fama_french_5f_daily.csv")
    df_daily.to_pickle(f"{DATA_FOLDER}/fama_french_5f_daily.pkl")

    print("Download complete. Full historical data stored.")
