"""
prepare_core_assets.py

Pipeline script to prepare and save standardized asset datasets
for use in the QuantInsightLab analysis engine.

Step 1: Fetch and standardize all core assets (Gold, S&P500, CPI, BTC, Savings, Treasury)
Step 2: Calculate monthly returns and output standardized DataFrames (see ret calculation comments below)

Date created: 2025-06-04
Last updated: 2025-07-18
"""

# === API keys and constants ===
#api_key = '6eb6431c9f91a3dc605457629e5d85f0'

import pandas as pd
import sys
import os
sys.path.append(os.path.abspath("src"))

import shared.data_loader as dl
import shared.universal_yahoo_fetcher as yf
import performance.returns as ret



def main():
    # === Step 1: Load Shiller Data ===
    print("📥 Loading Shiller data...")
    shiller_df = dl.shiller_data("data/raw/core_assets/shiller_data.xls")
    # Remove last row if its date is in the future
    if not shiller_df.empty:
        last_date = shiller_df.index[-1]
        today = pd.Timestamp.today().normalize()
        if pd.to_datetime(last_date) > today:
            print(f"⚠️ Removing future row from Shiller data: {last_date}")
            shiller_df = shiller_df.iloc[:-1]
    shiller_rates_df = dl.shiller_annual_interest_rates("data/raw/core_assets/US_data_yearly.xlsx")
    cpi_df = dl.load_cpi_from_shiller(shiller_df)
    cpi_df.to_pickle("temp/core_assets_rebuild/cpi_monthly.pkl")

    # === Step 2: Cash rate
    print("💵 Fetching Fed Funds Rate & building monthly savings rate...")
    df_rates = dl.fetch_fedfunds_series(api_key)
    savings_df = dl.build_full_cash_return_series(shiller_df, shiller_rates_df, df_rates)
    savings_df = dl.standardize_rate_series(savings_df, "Cash_Monthly_Rate", cpi_df, "Savings")

    # Save standardized savings rate and metadata
    savings_df.to_pickle("temp/core_assets_rebuild/savings_monthly.pkl")
    savings_metadata = dl.create_metadata(savings_df, "Savings", "Shiller+FRED")
    dl.save_metadata(savings_metadata, "temp/core_assets_rebuild/savings_monthly_metadata.json")
    dl.compare_metadata_json(
        "temp/core_assets_rebuild/savings_monthly_metadata.json",
        "data/processed/core_assets/savings_monthly_metadata.json"
    )

    # === Step 3: Treasury
    print("💸 Constructing 10Y Treasury series...")
    treasury_df = shiller_df[["10Y_Treasury_Rate"]].copy()
    treasury_df = dl.convert_annual_to_monthly_rate(treasury_df, "10Y_Treasury_Rate", as_percent=False)
    treasury_df = dl.standardize_rate_series(treasury_df, "Monthly_Rate", cpi_df, "10Y Treasury")
    treasury_df.to_pickle("temp/core_assets_rebuild/treasury_monthly.pkl")
    treasury_metadata = dl.create_metadata(treasury_df, "10Y Treasury", "Shiller")
    dl.save_metadata(treasury_metadata, "temp/core_assets_rebuild/treasury_monthly_metadata.json")


    # === Step 4: S&P500
    print("📈 Processing S&P500...")
    sp500_df = dl.standardize_asset_df(
        df=shiller_df,
        price_col="P",
        dividend_col="D",
        cpi_df=cpi_df,
        start_date="1871-01-01",
        asset_label="S&P500"
    )
    sp500_df.to_pickle("temp/core_assets_rebuild/sp500_monthly.pkl")
    sp500_metadata = dl.create_metadata(sp500_df, "S&P500", "Shiller")
    dl.save_metadata(sp500_metadata, "temp/core_assets_rebuild/sp500_monthly_metadata.json")
    dl.compare_metadata_json(
        "temp/core_assets_rebuild/sp500_monthly_metadata.json",
        "data/processed/core_assets/sp500_monthly_metadata.json"
    )

    # === Step 5: Gold
    print("🪙 Processing Gold...")
    gold_raw = dl.process_gold_data("data/raw/core_assets/gold_data_202506_monthly.csv")
    gold_df = dl.standardize_asset_df(
        df=gold_raw,
        price_col="Gold Price",
        cpi_df=cpi_df,
        asset_label="Gold"
    )
    # Save Gold DataFrame (if not already saved)
    gold_df.to_pickle("temp/core_assets_rebuild/gold_monthly.pkl")
    # Create and save metadata
    gold_metadata = dl.create_metadata(gold_df, "Gold", "WorldBank")
    dl.save_metadata(gold_metadata, "temp/core_assets_rebuild/gold_monthly_metadata.json")
    # Compare with original metadata
    dl.compare_metadata_json(
        "temp/core_assets_rebuild/gold_monthly_metadata.json",
        "data/processed/core_assets/gold_monthly_metadata.json"
    )

    # === Step 6: Bitcoin
    print("₿ Processing Bitcoin...")
    fetcher = yf.UniversalYahooFetcher(fallback_dir="data/raw/core_assets")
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
        # apply pivot to convert long to wide format
        btc_raw = dl.pivot_asset_long_to_wide(btc_raw)
        btc_df = dl.standardize_asset_df(
            df=btc_raw,
            price_col="Price",  # UniversalYahooFetcher output uses 'Value' for price
            cpi_df=cpi_df,
            asset_label="BTC"
        )
    except Exception as e:
        print(f"❌ Error processing BTC data: {e}")
        btc_df = pd.DataFrame()

    # Save processed BTC data and metadata to temp for comparison
    btc_df.to_pickle("temp/core_assets_rebuild/btc_monthly.pkl")
    btc_df.index = pd.to_datetime(btc_df.index)
    btc_metadata = dl.create_metadata(btc_df, "BTC", "Yahoo")
    dl.save_metadata(btc_metadata, "temp/core_assets_rebuild/btc_monthly_metadata.json")
    dl.compare_metadata_json(
        "temp/core_assets_rebuild/btc_monthly_metadata.json",
        "data/processed/core_assets/BTC_monthly_metadata.json"
    )

    # === Step 7: Calculate monthly returns ===
    print("📊 Calculating monthly returns for all assets...")

    # sp500_rets = ret.compute_total_return(sp500_df, price_col="Price", cpi_col= "CPI", dividend_col="Dividend", initial_investment=1.0)
    # bond_rets = ret.compute_bond_return(treasury_df, yield_col = "Monthly Rate (decimal)", cpi_col="CPI")
    # gold_rets = ret.compute_total_return(gold_df, price_col="Price", cpi_col="CPI", initial_investment=1.0)
    # cash_rets = ret.compute_cash_return(savings_df, rate_col="Monthly Rate (decimal)", cpi_col="CPI")
    # btc_rets = ret.compute_total_return(btc_df, price_col="Price", cpi_col="CPI", initial_investment=1.0)

    

    #print("📈 Saving monthly returns to `data/processed/`...")
    #sp500_rets.to_pickle("data/processed/sp500_returns.pkl")
    #gold_rets.to_pickle("data/processed/gold_returns.pkl")
    #btc_rets.to_pickle("data/processed/btc_returns.pkl")
    #bond_rets.to_pickle("data/processed/treasury_returns.pkl")
    #cash_rets.to_pickle("data/processed/cash_returns.pkl")

    print("✅ All datasets saved successfully.")


    def compare_processed_to_original(new_path, original_path, asset_name):
        print(f"\n=== COMPARISON: {asset_name} ===")
        # Load new and original processed files
        new_df = pd.read_pickle(new_path)
        orig_df = pd.read_pickle(original_path)

        # Compare index alignment
        print("Index alignment:")
        print("  New start:", new_df.index.min(), "New end:", new_df.index.max())
        print("  Orig start:", orig_df.index.min(), "Orig end:", orig_df.index.max())
        common_dates = new_df.index.intersection(orig_df.index)
        print("  Common dates:", len(common_dates))

        # Compare columns
        print("Columns:")
        print("  New:", list(new_df.columns))
        print("  Orig:", list(orig_df.columns))

        # Compare sample data
        print("\nSample comparison (first 3 rows):")
        print("New:\n", new_df.head(3))
        print("Orig:\n", orig_df.head(3))

        print("\nSample comparison (last 3 rows):")
        print("New:\n", new_df.tail(3))
        print("Orig:\n", orig_df.tail(3))

        # Check for differences in values (optional, can be expanded)
        diff = (new_df.loc[common_dates] != orig_df.loc[common_dates]).sum()
        print("\nDifferences per column (on common dates):")
        print(diff)

    #Example usage:
    compare_processed_to_original(
        "temp/core_assets_rebuild/gold_monthly.pkl",
        "data/processed/core_assets/gold_monthly.pkl",
        "Gold"
    )

    compare_processed_to_original(
        "temp/core_assets_rebuild/sp500_monthly.pkl",
        "data/processed/core_assets/sp500_monthly.pkl",
        "S&P500"
    )
    compare_processed_to_original(
        "temp/core_assets_rebuild/btc_monthly.pkl",
        "data/processed/core_assets/BTC_monthly.pkl",
        "Bitcoin"
    )
    compare_processed_to_original(
        "temp/core_assets_rebuild/savings_monthly.pkl",
        "data/processed/core_assets/savings_monthly.pkl",
        "Savings"
    )
    compare_processed_to_original(
        "temp/core_assets_rebuild/treasury_monthly.pkl",
        "data/processed/core_assets/treasury_monthly.pkl",
        "10Y Treasury"
    )

if __name__ == "__main__":
    api_key = '6eb6431c9f91a3dc605457629e5d85f0'
    main()