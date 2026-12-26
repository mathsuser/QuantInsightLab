
"""
prepare_core_assets.py

Pipeline script to prepare and save standardized core asset datasets
for use in the QuantInsightLab analysis engine.

Step 1: Fetch and standardize all core assets (Gold, S&P500, CPI, BTC, Savings, Treasury)
Step 2: Calculate monthly returns and output standardized DataFrames

Note: The last row is dropped from all outputs if it contains NaNs in essential columns (e.g., Price, CPI, returns) to ensure all saved DataFrames are aligned and clean for downstream analysis. This is especially important as the script is run monthly and new data may be incomplete at month-end.

Strategy: After processing, align all DataFrames to the latest date where all essential columns are non-NaN across all assets. This ensures all outputs are trimmed to a common, valid date range for robust analysis and backtesting.


Future enhancements:
    - Extract repeated logic (e.g., combining returns and metadata) into helper functions for maintainability (DRY principle).
    - Replace print statements with logging for better production control.

Date created: 2025-06-04
Last updated: 2025-08-26

Author: Fatima Ezzahra Jabiri
"""

import sys
import os
import pandas as pd
from typing import Dict, Optional

# Path setup
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.append(PROJECT_ROOT)

# Path constants
PATHS = {
    'PROJECT_ROOT': PROJECT_ROOT,
    'DATA_DIR': os.path.join(PROJECT_ROOT, "data/processed/core_assets"),
    'DATA_RAW_DIR': os.path.join(PROJECT_ROOT, "data/raw/core_assets"),
    'SRC_DIR': os.path.join(PROJECT_ROOT, "src"),
    'PERFORMANCE_DIR': os.path.join(PROJECT_ROOT, "src/performance"),
    
    # Raw data files
    'SHILLER_DATA': os.path.join(PROJECT_ROOT, "data/raw/core_assets/shiller_data.xls"),
    'SHILLER_RATES': os.path.join(PROJECT_ROOT, "data/raw/core_assets/US_data_yearly.xlsx"),
    'GOLD_DATA': os.path.join(PROJECT_ROOT, "data/raw/core_assets/gold_data_202507_monthly.csv"),
    
    # Processed price/rate data files
    'CPI_MONTHLY': os.path.join(PROJECT_ROOT, "data/processed/core_assets/cpi_monthly.pkl"),
    'CASH_MONTHLY': os.path.join(PROJECT_ROOT, "data/processed/core_assets/cash_monthly.pkl"),
    'TREASURY_MONTHLY': os.path.join(PROJECT_ROOT, "data/processed/core_assets/treasury_monthly.pkl"),
    'SP500_MONTHLY': os.path.join(PROJECT_ROOT, "data/processed/core_assets/sp500_monthly.pkl"),
    'GOLD_MONTHLY': os.path.join(PROJECT_ROOT, "data/processed/core_assets/gold_monthly.pkl"),
    'BTC_MONTHLY': os.path.join(PROJECT_ROOT, "data/processed/core_assets/btc_monthly.pkl"),
    
    # Processed returns data files
    'BTC_RETURNS': os.path.join(PROJECT_ROOT, "data/processed/core_assets/btc_returns_monthly.pkl"),
    'SP500_RETURNS': os.path.join(PROJECT_ROOT, "data/processed/core_assets/sp500_returns_monthly.pkl"),
    'GOLD_RETURNS': os.path.join(PROJECT_ROOT, "data/processed/core_assets/gold_returns_monthly.pkl"),
    'TREASURY_RETURNS': os.path.join(PROJECT_ROOT, "data/processed/core_assets/treasury_returns_monthly.pkl"),
    'CASH_RETURNS': os.path.join(PROJECT_ROOT, "data/processed/core_assets/cash_returns_monthly.pkl")
}

def validate_paths() -> None:
    """Validate that all required paths exist"""
    for path_name, path in PATHS.items():
        if not os.path.exists(path):
            raise ValueError(f"Required path not found - {path_name}: {path}")

import src.shared.data_loader as dl
import src.shared.universal_yahoo_fetcher as yf
import src.performance.returns as ret

# API key (commented out for security)
api_key = '6eb6431c9f91a3dc605457629e5d85f0'



def main():

    # Validate all required paths before proceeding
    validate_paths()

    # === Step 1: Load Shiller Data ===
    print("📥 Loading Shiller data...")
    shiller_df = dl.shiller_data(PATHS['SHILLER_DATA'])
    # Remove last row if its date is in the current month or in the future
    if not shiller_df.empty:
        last_date = pd.to_datetime(shiller_df.index[-1])
        now = pd.Timestamp.today()
        # Remove if last row is in the current month or in the future
        if (last_date.year == now.year and last_date.month == now.month) or (last_date > now):
            print(f"⚠️ Removing current or future month row from Shiller data: {last_date.date()}")
            shiller_df = shiller_df.iloc[:-1]
    shiller_rates_df = dl.shiller_annual_interest_rates(PATHS['SHILLER_RATES'])
    
   
    cpi_df = dl.load_cpi_from_shiller(shiller_df)
    cpi_df.to_pickle(PATHS['CPI_MONTHLY'])

    # === Step 2: Cash rate
    print("💵 Fetching Fed Funds Rate & building monthly savings rate...")
    df_rates = dl.fetch_fedfunds_series(api_key)
    savings_df = dl.build_full_cash_return_series(shiller_df, shiller_rates_df, df_rates)
    savings_df = dl.standardize_rate_series(savings_df, "Cash_Monthly_Rate", cpi_df, "cash")



    # === Step 3: Treasury
    print("💸 Constructing 10Y Treasury series...")
    treasury_df = shiller_df[["10Y_Treasury_Rate"]].copy()
    treasury_df = dl.convert_annual_to_monthly_rate(treasury_df, "10Y_Treasury_Rate", as_percent=False)
    treasury_df = dl.standardize_rate_series(treasury_df, "Monthly_Rate", cpi_df, "10Y Treasury")


    # === Step 4-6: Standardize and align all core asset DataFrames ===
    print("📈 Processing and aligning core asset DataFrames...")
    sp500_df = dl.standardize_asset_df(
        df=shiller_df,
        price_col="P",
        dividend_col="D",
        cpi_df=cpi_df,
        start_date="1871-01-01",
        asset_label="S&P500",
        dividend_mode="preserve"
    )
    gold_raw = dl.process_gold_data(PATHS['GOLD_DATA'])
    gold_df = dl.standardize_asset_df(
        df=gold_raw,
        price_col="Gold Price",
        cpi_df=cpi_df,
        asset_label="Gold",
        dividend_mode="zero"
    )
    fetcher = yf.UniversalYahooFetcher(fallback_dir=PATHS['DATA_RAW_DIR'])
    try:
        btc_raw = fetcher.fetch_yahoo_universal(
            tickers="BTC-USD",
            frequency="monthly",
            use_fallback=True,
            save_fallback=False,
            start_date="2010-07-01",
            end_date=None,
            data_types=["adj_close"]
        )
        btc_raw = dl.pivot_asset_long_to_wide(btc_raw)
        if isinstance(btc_raw, pd.DataFrame):
            if btc_raw.shape[1] == 1:
                btc_raw.columns = ["Price"]
            elif "Adj Close" in btc_raw.columns:
                btc_raw = btc_raw[["Adj Close"]].rename(columns={"Adj Close": "Price"})
            elif "Value" in btc_raw.columns:
                btc_raw = btc_raw[["Value"]].rename(columns={"Value": "Price"})
            elif "Price" not in btc_raw.columns:
                btc_raw = btc_raw[[btc_raw.columns[0]]].rename(columns={btc_raw.columns[0]: "Price"})
        btc_df = dl.standardize_asset_df(
            df=btc_raw,
            price_col="Price",
            cpi_df=cpi_df,
            asset_label="BTC",
            dividend_mode="zero"
        )
    except Exception as e:
        print(f"❌ Error processing BTC data: {e}")
        btc_df = pd.DataFrame()

    # For each asset, trim to its own last valid date with no NaNs in essential columns
    def trim_to_last_valid(df, essential_cols):
        mask = df[essential_cols].notna().all(axis=1)
        if not mask.any():
            return df.iloc[0:0]  # empty DataFrame
        last_valid_date = df.index[mask][-1]
        return df.loc[:last_valid_date].copy()

    sp500_df = trim_to_last_valid(sp500_df, ["Price", "CPI"])
    gold_df = trim_to_last_valid(gold_df, ["Price", "CPI"])
    btc_df = trim_to_last_valid(btc_df, ["Price", "CPI"])
    treasury_df = trim_to_last_valid(treasury_df, ["Monthly Rate (decimal)", "CPI"])
    savings_df = trim_to_last_valid(savings_df, ["Monthly Rate (decimal)", "CPI"])

    

    # Save trimmed/aligned DataFrames and metadata
    sp500_df.to_pickle(PATHS['SP500_MONTHLY'])
    sp500_metadata = dl.create_metadata(sp500_df, "S&P500", "Shiller")
    dl.save_metadata(sp500_metadata, os.path.join(PATHS['DATA_DIR'], "sp500_monthly_metadata.json"))

    gold_df.to_pickle(PATHS['GOLD_MONTHLY'])
    gold_metadata = dl.create_metadata(gold_df, "Gold", "WorldBank")
    dl.save_metadata(gold_metadata, os.path.join(PATHS['DATA_DIR'], "gold_monthly_metadata.json"))

    btc_df.to_pickle(PATHS['BTC_MONTHLY'])
    btc_df.index = pd.to_datetime(btc_df.index)
    btc_metadata = dl.create_metadata(btc_df, asset_name="BTC", source="Yahoo")
    dl.save_metadata(btc_metadata, os.path.join(PATHS['DATA_DIR'], "btc_monthly_metadata.json"))

    treasury_df.to_pickle(PATHS['TREASURY_MONTHLY'])
    treasury_metadata = dl.create_metadata(treasury_df, "10Y Treasury", "Shiller")
    dl.save_metadata(treasury_metadata, os.path.join(PATHS['DATA_DIR'], "treasury_monthly_metadata.json"))

    savings_df.to_pickle(PATHS['CASH_MONTHLY'])
    savings_metadata = dl.create_metadata(savings_df, "cash", "Shiller+FRED")
    dl.save_metadata(savings_metadata, os.path.join(PATHS['DATA_DIR'], "cash_monthly_metadata.json"))
    

    # === Step 7: Calculate monthly returns ===
    print("📊 Calculating monthly returns for all assets...")

    # Bitcoin returns calculation
    print("🔄 Processing BTC returns for all strategies...")
    strategies = ["basic", "accumulated", "total_return"]
    btc_returns_all = {}
    btc_metadata_all = {}
    for strategy in strategies:
        btc_rets, btc_rets_metadata = ret.compute_total_return(
            btc_df,
            price_col="Price",
            cpi_col="CPI",
            initial_investment=1.0,  # Reference wealth path
            asset_label="BTC",
            strategy=strategy,
            generate_metadata=True
        )
        btc_returns_all[strategy] = btc_rets
        btc_metadata_all[strategy] = btc_rets_metadata
    
    # Combine returns and metadata, ensuring no duplicate columns
    combined_cols = []
    btc_combined = pd.DataFrame(index=btc_returns_all[strategies[0]].index)
    for strategy in strategies:
        df = btc_returns_all[strategy]
        # Add columns that aren't already present
        for col in df.columns:
            if col not in combined_cols:
                btc_combined[col] = df[col]
                combined_cols.append(col)
    btc_combined.attrs["valuation_date"] = btc_combined.index[0]
    btc_combined.to_pickle(PATHS['BTC_RETURNS'])
    dl.save_metadata(btc_metadata_all, os.path.join(PATHS['DATA_DIR'], "btc_returns_monthly_metadata.json"))

    # S&P500 returns calculation
    print("🔄 Processing S&P500 returns for all strategies...")
    sp500_returns_all = {}
    sp500_metadata_all = {}
    for strategy in strategies:
        sp500_rets, sp500_rets_metadata = ret.compute_total_return(
            sp500_df,
            price_col="Price",
            cpi_col="CPI",
            dividend_col="Dividend",
            initial_investment=1.0,  # Reference wealth path
            asset_label="S&P500",
            strategy=strategy,
            generate_metadata=True
        )
        sp500_returns_all[strategy] = sp500_rets
        sp500_metadata_all[strategy] = sp500_rets_metadata
    
    # Combine returns and metadata, ensuring no duplicate columns
    combined_cols = []
    sp500_combined = pd.DataFrame(index=sp500_returns_all[strategies[0]].index)
    for strategy in strategies:
        df = sp500_returns_all[strategy]
        for col in df.columns:
            if col not in combined_cols:
                sp500_combined[col] = df[col]
                combined_cols.append(col)
    sp500_combined.attrs["valuation_date"] = sp500_combined.index[0]
    sp500_combined.to_pickle(PATHS['SP500_RETURNS'])
    dl.save_metadata(sp500_metadata_all, os.path.join(PATHS['DATA_DIR'], "sp500_returns_monthly_metadata.json"))

    # Gold returns calculation
    print("🔄 Processing Gold returns for all strategies...")
    gold_returns_all = {}
    gold_metadata_all = {}
    for strategy in strategies:
        gold_rets, gold_rets_metadata = ret.compute_total_return(
            gold_df,
            price_col="Price",
            cpi_col="CPI",
            initial_investment=1.0,  # Reference wealth path
            asset_label="Gold",
            strategy=strategy,
            generate_metadata=True
        )
        gold_returns_all[strategy] = gold_rets
        gold_metadata_all[strategy] = gold_rets_metadata
    
    # Combine returns and metadata, ensuring no duplicate columns
    combined_cols = []
    gold_combined = pd.DataFrame(index=gold_returns_all[strategies[0]].index)
    for strategy in strategies:
        df = gold_returns_all[strategy]
        for col in df.columns:
            if col not in combined_cols:
                gold_combined[col] = df[col]
                combined_cols.append(col)
    gold_combined.attrs["valuation_date"] = gold_combined.index[0]
    gold_combined.to_pickle(PATHS['GOLD_RETURNS'])
    dl.save_metadata(gold_metadata_all, os.path.join(PATHS['DATA_DIR'], "gold_returns_monthly_metadata.json"))

    # Treasury returns calculation
    print("🔄 Processing Treasury returns for all strategies...")
    treasury_returns_all = {}
    treasury_metadata_all = {}
    for strategy in strategies:
        treasury_rets, treasury_rets_metadata = ret.compute_bond_return(
            treasury_df,
            yield_col="Monthly Rate (decimal)",
            cpi_col="CPI",
            initial_investment=1.0,  # Reference wealth path
            asset_label="10Y Treasury",
            strategy=strategy,
            generate_metadata=True
        )
        treasury_returns_all[strategy] = treasury_rets
        treasury_metadata_all[strategy] = treasury_rets_metadata
    
    # Combine returns and metadata, ensuring no duplicate columns
    combined_cols = []
    treasury_combined = pd.DataFrame(index=treasury_returns_all[strategies[0]].index)
    for strategy in strategies:
        df = treasury_returns_all[strategy]
        for col in df.columns:
            if col not in combined_cols:
                treasury_combined[col] = df[col]
                combined_cols.append(col)
    treasury_combined.attrs["valuation_date"] = treasury_combined.index[0]
    treasury_combined.to_pickle(PATHS['TREASURY_RETURNS'])
    dl.save_metadata(treasury_metadata_all, os.path.join(PATHS['DATA_DIR'], "treasury_returns_monthly_metadata.json"))

    # Cash returns calculation
    print("🔄 Processing Cash returns for all strategies...")
    cash_returns_all = {}
    cash_metadata_all = {}
    for strategy in strategies:
        savings_rets, savings_rets_metadata = ret.compute_cash_return(
            savings_df,
            rate_col="Monthly Rate (decimal)",
            cpi_col="CPI",
            initial_investment=1.0,  # Reference wealth path
            asset_label="cash",
            strategy=strategy,
            generate_metadata=True
        )
        cash_returns_all[strategy] = savings_rets
        cash_metadata_all[strategy] = savings_rets_metadata
    
    # Combine returns and metadata, ensuring no duplicate columns
    combined_cols = []
    cash_combined = pd.DataFrame(index=cash_returns_all[strategies[0]].index)
    for strategy in strategies:
        df = cash_returns_all[strategy]
        for col in df.columns:
            if col not in combined_cols:
                cash_combined[col] = df[col]
                combined_cols.append(col)
    cash_combined.to_pickle(PATHS['CASH_RETURNS'])
    dl.save_metadata(cash_metadata_all, os.path.join(PATHS['DATA_DIR'], "cash_returns_monthly_metadata.json"))


    print("✅ All datasets saved successfully.")


if __name__ == "__main__":
    
    main()
