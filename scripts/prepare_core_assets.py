"""
prepare_core_assets.py

Pipeline script to prepare and save standardized asset datasets
for use in the QuantInsightLab analysis engine.

Steps:
1. Load raw data (Shiller, Fed Funds, gold, BTC, etc.)
2. Process and inflation-adjust prices, rates, and total return paths
3. Calculte monthly returns and standardize DataFrames
4. Output standardized pickled DataFrames to `data/processed/`

Supported Assets:
- S&P500
- Gold
- Bitcoin (BTC)
- 10Y US Treasury Rate (monthly)
- US Cash Savings Rate (monthly)
- CPI index

Usage:
Run once to generate clean `.pkl` files for further use in backtesting and portfolio analysis.

Notes:
- Requires internet access for BTC data and Fed Funds API.
- API key is stored in this script (can be moved to `.env` or config file for production).

Author: Fatima-Ezzahra Jabiri
Date: 2025 - 06 - 04
"""

# === API keys and constants ===
#api_key = '6eb6431c9f91a3dc605457629e5d85f0'

import pandas as pd
import sys
import os
sys.path.append(os.path.abspath("src"))

import shared.data_loader as dl
import performance.returns as ret

def main():
    # === Step 1: Load Shiller Data ===
    print("📥 Loading Shiller data...")
    shiller_df = dl.shiller_data("data/raw/ie_data.xls")
    shiller_rates_df = dl.shiller_annual_interest_rates("data/raw/US_data_yearly.xlsx")

    # === Step 2: Load CPI ===
    print("📊 Extracting CPI index...")
    cpi_df = dl.load_cpi_from_shiller(shiller_df)

    # === Step 3: Cash rate
    print("💵 Fetching Fed Funds Rate & building monthly savings rate...")
    df_rates = dl.fetch_fedfunds_series(api_key)
    savings_df = dl.build_full_cash_return_series(shiller_df, shiller_rates_df, df_rates)
    savings_df = dl.standardize_rate_series(savings_df, "Cash_Monthly_Rate", cpi_df, "Savings")

    # === Step 4: Treasury
    print("💸 Constructing 10Y Treasury series...")
    treasury_df = shiller_df[["10Y_Treasury_Rate"]].copy()
    treasury_df = dl.convert_annual_to_monthly_rate(treasury_df, "10Y_Treasury_Rate", as_percent=False)
    treasury_df = dl.standardize_rate_series(treasury_df, "Monthly_Rate", cpi_df, "10Y")

    # === Step 5: S&P500
    print("📈 Processing S&P500...")
    sp500_df = dl.standardize_asset_df(
        df=shiller_df,
        price_col="P",
        dividend_col="D",
        cpi_df=cpi_df,
        start_date="1871-01-01",
        asset_label="S&P500"
    )

    # === Step 6: Gold
    print("🪙 Processing Gold...")
    gold_raw = dl.process_gold_data("data/raw/gold_data.xlsx")
    gold_df = dl.standardize_asset_df(
        df=gold_raw,
        price_col="Gold Price",
        cpi_df=cpi_df,
        asset_label="Gold"
    )

    # === Step 7: Bitcoin
    print("₿ Processing Bitcoin...")
    try:
        btc_raw = dl.resample_monthly(dl.download_btc_data())
        btc_df = dl.standardize_asset_df(
             df=btc_raw,
             price_col="BTC Price",
             cpi_df=cpi_df,
             start_date="2010-07-01",
             asset_label="BTC"
         )
    except Exception as e:
        print(f"❌ Error processing BTC data: {e}")
        btc_df = pd.DataFrame()

    # === Step 8: Calculate monthly returns ===
    print("📊 Calculating monthly returns for all assets...")

    sp500_rets = ret.compute_total_return(sp500_df, price_col="Price", cpi_col= "CPI", dividend_col="Dividend", initial_investment=1.0)
    bond_rets = ret.compute_bond_return(treasury_df, yield_col = "Monthly Rate (decimal)", cpi_col="CPI")
    gold_rets = ret.compute_total_return(gold_df, price_col="Price", cpi_col="CPI", initial_investment=1.0)
    cash_rets = ret.compute_cash_return(savings_df, rate_col="Monthly Rate (decimal)", cpi_col="CPI")
    btc_rets = ret.compute_total_return(btc_df, price_col="Price", cpi_col="CPI", initial_investment=1.0)
    
    # === Step 9: Save all outputs ===
    print("💾 Saving processed assets to `data/processed/`...")
    sp500_df.to_pickle("data/processed/sp500.pkl")
    gold_df.to_pickle("data/processed/gold.pkl")
    btc_df.to_pickle("data/processed/btc.pkl")
    savings_df.to_pickle("data/processed/savings.pkl")
    treasury_df.to_pickle("data/processed/treasury.pkl")
    cpi_df.to_pickle("data/processed/cpi.pkl")

    print("📈 Saving monthly returns to `data/processed/`...")
    sp500_rets.to_pickle("data/processed/sp500_returns.pkl")
    gold_rets.to_pickle("data/processed/gold_returns.pkl")
    btc_rets.to_pickle("data/processed/btc_returns.pkl")
    bond_rets.to_pickle("data/processed/treasury_returns.pkl")
    cash_rets.to_pickle("data/processed/cash_returns.pkl")

    print("✅ All datasets saved successfully.")


if __name__ == "__main__":
    api_key = '6eb6431c9f91a3dc605457629e5d85f0'
    main()