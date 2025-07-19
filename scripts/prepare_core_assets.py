"""
prepare_core_assets.py

Pipeline script to prepare and save standardized asset datasets
for use in the QuantInsightLab analysis engine.

Step 1: Fetch and standardize all core assets (Gold, S&P500, CPI, BTC, Savings, Treasury)
Step 2: Calculate monthly returns and output standardized DataFrames 

Date created: 2025-06-04
Last updated: 2025-07-19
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
    cpi_df.to_pickle("data/processed/core_assets/cpi_monthly.pkl")

    # === Step 2: Cash rate
    print("💵 Fetching Fed Funds Rate & building monthly savings rate...")
    df_rates = dl.fetch_fedfunds_series(api_key)
    savings_df = dl.build_full_cash_return_series(shiller_df, shiller_rates_df, df_rates)
    savings_df = dl.standardize_rate_series(savings_df, "Cash_Monthly_Rate", cpi_df, "cash")

    # Save standardized savings rate and metadata
    savings_df.to_pickle("data/processed/core_assets/cash_monthly.pkl")
    savings_metadata = dl.create_metadata(savings_df, "cash", "Shiller+FRED")
    dl.save_metadata(savings_metadata, "data/processed/core_assets/cash_monthly_metadata.json")


    # === Step 3: Treasury
    print("💸 Constructing 10Y Treasury series...")
    treasury_df = shiller_df[["10Y_Treasury_Rate"]].copy()
    treasury_df = dl.convert_annual_to_monthly_rate(treasury_df, "10Y_Treasury_Rate", as_percent=False)
    treasury_df = dl.standardize_rate_series(treasury_df, "Monthly_Rate", cpi_df, "10Y Treasury")
    treasury_df.to_pickle("data/processed/core_assets/treasury_monthly.pkl")
    treasury_metadata = dl.create_metadata(treasury_df, "10Y Treasury", "Shiller")
    dl.save_metadata(treasury_metadata, "data/processed/core_assets/treasury_monthly_metadata.json")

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
    sp500_df.to_pickle("data/processed/core_assets/sp500_monthly.pkl")
    sp500_metadata = dl.create_metadata(sp500_df, "S&P500", "Shiller")
    dl.save_metadata(sp500_metadata, "data/processed/core_assets/sp500_monthly_metadata.json")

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
    gold_df.to_pickle("data/processed/core_assets/gold_monthly.pkl")
    gold_metadata = dl.create_metadata(gold_df, "Gold", "WorldBank")
    dl.save_metadata(gold_metadata, "data/processed/core_assets/gold_monthly_metadata.json")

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
        btc_raw = dl.pivot_asset_long_to_wide(btc_raw)
        # Robustly ensure price column is named 'Price' for compatibility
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
            asset_label="BTC"
        )
    except Exception as e:
        print(f"❌ Error processing BTC data: {e}")
        btc_df = pd.DataFrame()
    # Save processed BTC data and metadata to temp for comparison
    btc_df.to_pickle("data/processed/core_assets/btc_monthly.pkl")
    btc_df.index = pd.to_datetime(btc_df.index)
    btc_metadata = dl.create_metadata(btc_df, asset_name="BTC", source="Yahoo")
    dl.save_metadata(btc_metadata, "data/processed/core_assets/btc_monthly_metadata.json")

    # === Step 7: Calculate monthly returns ===
    print("📊 Calculating monthly returns for all assets...")


    # Bitcoin returns calculation

    # print a large line 
    print("========================================")
    
    btc_rets = ret.compute_total_return(
        btc_df,
        price_col="Price",
        cpi_col="CPI",
        initial_investment=1.0,
        asset_label="BTC"
    )
    btc_rets.to_pickle("data/processed/core_assets/btc_returns_monthly.pkl")

    btc_rets_metadata = ret.create_metadata(btc_rets, asset_name="BTC", data_type="returns", frequency="monthly")
    ret.save_metadata(btc_rets_metadata, "data/processed/core_assets/btc_returns_monthly_metadata.json")

    # Expected outcome as the new used empty DataFrame for returns calculation

    # SP500 returns calculation
        
    sp500_rets = ret.compute_total_return(
        sp500_df,
        price_col="Price",
        cpi_col="CPI",
        dividend_col="Dividend",
        initial_investment=1.0,
        asset_label="S&P500"
    )
    sp500_rets.to_pickle("data/processed/core_assets/sp500_returns_monthly.pkl")
    sp500_rets_metadata = ret.create_metadata(sp500_rets, asset_name="S&P500", data_type="returns", frequency="monthly")
    ret.save_metadata(sp500_rets_metadata, "data/processed/core_assets/sp500_returns_monthly_metadata.json")


    # Gold returns calculation
    gold_rets = ret.compute_total_return(
        gold_df,
        price_col="Price",
        cpi_col="CPI",
        initial_investment=1.0,
        asset_label="Gold"
    )
    gold_rets.to_pickle("data/processed/core_assets/gold_returns_monthly.pkl")

    gold_rets_metadata = ret.create_metadata(gold_rets, asset_name="Gold", data_type="returns", frequency="monthly")
    ret.save_metadata(gold_rets_metadata, "data/processed/core_assets/gold_returns_monthly_metadata.json")


    # Treasury returns calculation
    treasury_rets = ret.compute_bond_return(
        treasury_df,
        yield_col="Monthly Rate (decimal)",
        cpi_col="CPI",
        initial_investment=1.0,
        asset_label="10Y Treasury"
    )
    treasury_rets.to_pickle("data/processed/core_assets/treasury_returns_monthly.pkl")
    treasury_rets_metadata = ret.create_metadata(treasury_rets, asset_name="10Y Treasury", data_type="returns", frequency="monthly")
    ret.save_metadata(treasury_rets_metadata, "data/processed/core_assets/treasury_returns_monthly_metadata.json")


    # Savings returns calculation
    savings_rets = ret.compute_cash_return(
        savings_df,
        rate_col="Monthly Rate (decimal)",
        cpi_col="CPI",
        initial_investment=1.0,
        asset_label="cash"
    )
    savings_rets.to_pickle("data/processed/core_assets/cash_returns_monthly.pkl")

    savings_rets_metadata = ret.create_metadata(savings_rets, asset_name="cash", data_type="returns", frequency="monthly")
    ret.save_metadata(savings_rets_metadata, "data/processed/core_assets/cash_returns_monthly_metadata.json")


    print("✅ All datasets saved successfully.")



if __name__ == "__main__":
    api_key = '6eb6431c9f91a3dc605457629e5d85f0'
    main()