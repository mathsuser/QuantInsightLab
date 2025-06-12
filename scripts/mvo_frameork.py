"""
mvo_frameork.py

Mean-Variance Optimization Framework Script

This script builds a returns DataFrame from individual asset files, estimates expected returns and covariances,
and performs mean-variance optimization (MVO) including:
- Minimum volatility portfolio for a target return (if provided)
- Maximum Sharpe ratio portfolio
- Global minimum volatility portfolio
- Reporting of weights, returns, volatilities, and Sharpe ratios
- Efficient frontier plotting

Enhancements:
- argparse for flexible CLI usage
- Robust error and data availability handling
- Easily extendable to accept external (feeder) model estimates for returns/covariances

Author: Fatima-Ezzahra Jabiri
Date: 2025 - 06 - 11

"""


import sys
import os
import argparse
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import portfolio.mean_var_utils as mv
import performance.statistics as stats
from portfolio.core import portfolio_return, portfolio_vol

def main(
    returns_dir,
    tickers,
    start_date,
    end_date,
    risk_free,
    target_return=None
):
    # Build returns DataFrame from individual files
    returns_dfs = {}
    for ticker in tickers:
        file_path = os.path.join(returns_dir, f"{ticker}.pkl")
        if not os.path.exists(file_path):
            print(f"Warning: File not found for ticker {ticker}: {file_path}")
            continue
        df = pd.read_pickle(file_path)
        # If the DataFrame is a Series, convert to DataFrame
        if isinstance(df, pd.Series):
            df = df.to_frame(name=ticker)
        elif df.shape[1] == 1:
            df.columns = [ticker]
        # Warn if data for ticker starts after calibration start_date
        if pd.to_datetime(df.index[0]) > pd.to_datetime(start_date):
            print(f"Warning: Data for {ticker} starts at {df.index[0]}, after calibration start {start_date}")
        returns_dfs[ticker] = df

    if not returns_dfs:
        print("No valid return data found for any ticker.")
        return

    # Concatenate on columns, outer join to keep all dates
    all_returns_df = pd.concat(returns_dfs.values(), axis=1, join='outer')
    # Filter to calibration window
    rets_df = all_returns_df.loc[start_date:end_date, tickers]
    # Drop rows with any NaN (intersection)
    rets_df = rets_df.dropna()
    if rets_df.empty:
        print("Warning: No data available for the selected tickers and period after dropping NaNs.")
        return

    print(f"Using {len(rets_df)} observations for calibration.")

    # Print annualized returns and covariance
    returns, rets, cov = mv.calibrate_params(rets_df)
    print("\nAnnualized returns:")
    print(rets)

    print("\nAnnualized Covariance matrix:")
    print(cov)

    # Summary stats for each ticker
    print("\nSummary statistics for each ticker:")
    summary = stats.summary_stats(rets_df, riskfree_rate=risk_free, periods_per_year=12)
    print(summary)

    # MVO: min vol at target return (if provided)
    if target_return is not None:
        w_min = mv.minimize_vol(target_return, rets, cov)
        r_min = portfolio_return(w_min, rets)
        vol_min = portfolio_vol(w_min, cov) * np.sqrt(12)
        sharpe_min = (r_min - risk_free) / vol_min
        print("\nMin Vol Weights (target return):")
        print(pd.Series(w_min, index=rets.index))
        print(f"Portfolio return: {r_min:.4%}")
        print(f"Portfolio volatility: {vol_min:.4%}")
        print(f"Portfolio Sharpe ratio: {sharpe_min:.4f}")
    else:
        print("\nNo target return provided, skipping min vol optimization.")

    # MVO: max Sharpe (MSR)
    w_msr = mv.msr(risk_free, rets, cov)
    r_msr = portfolio_return(w_msr, rets)
    vol_msr = portfolio_vol(w_msr, cov)
    sharpe_msr = (r_msr - risk_free) / vol_msr
    print("\nMax Sharpe Weights:")
    print(pd.Series(w_msr, index=rets.index))
    print(f"Portfolio return: {r_msr:.4%}")
    print(f"Portfolio volatility: {vol_msr:.4%}")
    print(f"Portfolio Sharpe ratio: {sharpe_msr:.4f}")

    # MVO: global min vol
    w_gmv = mv.gmv(cov)
    r_gmv = portfolio_return(w_gmv, rets)
    vol_gmv = portfolio_vol(w_gmv, cov)
    sharpe_gmv = (r_gmv - risk_free) / vol_gmv
    print("\nGlobal Min Vol Weights:")
    print(pd.Series(w_gmv, index=rets.index))
    print(f"Portfolio return: {r_gmv:.4%}")
    print(f"Portfolio volatility: {vol_gmv:.4%}")
    print(f"Portfolio Sharpe ratio: {sharpe_gmv:.4f}")

    # Plot efficient frontier
    try:
        import matplotlib.pyplot as plt
        mv.plot_ef(
            n_points=100,
            er=rets,
            cov=cov,
            style='.-',
            legend=True,
            show_cml=True,
            riskfree_rate=risk_free,
            show_ew=True,
            show_gmv=True
        )
        plt.show()
    except ImportError:
        print("matplotlib not installed, skipping plot.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run mean-variance optimization workflow.")
    parser.add_argument("--returns_dir", type=str, default="data/processed", help="Directory containing individual ticker return .pkl files")
    parser.add_argument("--tickers", type=str, default="US_LargeCap,US_Treasuries,Commodities_index", help="Comma-separated list of tickers")
    parser.add_argument("--start_date", type=str, default="2000-01-01", help="Calibration start date (YYYY-MM-DD)")
    parser.add_argument("--end_date", type=str, default="2010-01-01", help="Calibration end date (YYYY-MM-DD)")
    parser.add_argument("--risk_free", type=float, default=0.02, help="Annualized risk-free rate (e.g. 0.02)")
    parser.add_argument("--target_return", type=float, default=None, nargs='?', help="Target annualized return for min vol (e.g. 0.06)")
    args = parser.parse_args()

    main(
        returns_dir=args.returns_dir,
        tickers=[t.strip() for t in args.tickers.split(",")],
        start_date=args.start_date,
        end_date=args.end_date,
        risk_free=args.risk_free,
        target_return=args.target_return
    )