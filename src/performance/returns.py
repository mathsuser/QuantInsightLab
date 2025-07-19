"""
returns.py

Module for computing nominal and real return paths for different asset types.

Currently supported:
- Stocks (with optional dividends)
- Cash-like instruments (savings accounts, stable rates)
- Bonds (via yield-based rolling strategy)

Outputs include:
- Monthly nominal and real returns
- Wealth paths in nominal and real terms
- Cumulative returns
- Excess returns (over risk-free rate)
- Total return indexes (TR Index) for reinvestment modeling

Parameters allow:
- CPI-based inflation adjustment
- Labeling and column standardization
- Choice between full DataFrame or return-only output

---------------------------
Future Roadmap (Phase 2+):
---------------------------
- 🧩 Modularize internal logic (return calculation, CPI normalization, compounding)
- 🪄 Introduce dispatcher: compute_returns(df, asset_type, config)
- 📦 Handle new asset types: REITs, commodities, inflation-linked bonds, structured products
- 🧪 Add unit tests for return logic and edge cases
- 🔁 Plug into portfolio-level return aggregation

Usage:
Import and call one of the compute_*_return functions depending on the asset class.

Author: Fatima-Ezzahra Jabiri
Date: 2025-06-04
"""

import pandas as pd
import numpy as np

import json
from datetime import datetime

def create_metadata(df, asset_name=None, data_type="returns", frequency="monthly"):
    """
    Generate metadata dictionary for a returns DataFrame.
    Parameters:
        df (pd.DataFrame): Returns DataFrame
        asset_name (str): Name of the asset
        data_type (str): Type of data (default: "returns")
        frequency (str): Data frequency (default: "monthly")
    Returns:
        dict: Metadata dictionary
    """
    meta = {
        "asset": asset_name if asset_name else df.get("Asset", [None])[0],
        "data_type": data_type,
        "frequency": frequency,
        "columns": list(df.columns),
        "last_update": datetime.now().strftime("%Y-%m-%d"),
        "start_date": df.index.min().strftime("%Y-%m-%d") if pd.notnull(df.index.min()) else None,
        "end_date": df.index.max().strftime("%Y-%m-%d") if pd.notnull(df.index.max()) else None,
        "row_count": int(df.shape[0])
    }
    return meta

def save_metadata(meta, filepath):
    """
    Save metadata dictionary to a JSON file.
    Parameters:
        meta (dict): Metadata dictionary
        filepath (str): Path to save JSON file
    """
    with open(filepath, "w") as f:
        json.dump(meta, f, indent=4)


# === Stock Based Asset Returns ===

# --- Returns ---

def compute_returns(price_df, method='arithmetic', auto_adjust=False, asset_label=None):
    """
    Computes asset returns from a DataFrame of prices (optionally with dividends).

    Parameters:
    - price_df (pd.DataFrame): DataFrame with at least 'Price' column, optionally 'Dividend'.
    - method (str): 'arithmetic' or 'log'.
    - auto_adjust (bool): If True, 'Price' is already adjusted (ignore dividends).
    - asset_label (str or None): Optional asset label.

    Returns:
    - pd.DataFrame: DataFrame with 'Monthly Return' and optional 'Asset' column.
    """
    df = price_df.copy()
    if auto_adjust:
        if "Dividend" in df.columns:
            print("Warning: Adjusted prices provided. Ignoring 'Dividend' column for return calculation.")
        if method == 'arithmetic':
            df["Monthly Return"] = df["Price"].pct_change().fillna(0.0)
        elif method == 'log':
            df["Monthly Return"] = np.log(df["Price"] / df["Price"].shift(1)).fillna(0.0)
        else:
            raise ValueError("method must be 'arithmetic' or 'log'")
    else:
        if "Dividend" in df.columns:
            df["Prev Price"] = df["Price"].shift(1)
            df["Monthly Return"] = ((df["Price"] + df["Dividend"]) / df["Prev Price"] - 1).fillna(0.0)
        else:
            df["Monthly Return"] = df["Price"].pct_change().fillna(0.0) if method == 'arithmetic' \
                else np.log(df["Price"] / df["Price"].shift(1)).fillna(0.0)
    df["Monthly Return"] = df["Monthly Return"].round(6)
    if asset_label:
        df["Asset"] = asset_label

    return df[["Monthly Return"] + (["Asset"] if asset_label else [])]

#--- Excess Returns ---

def compute_excess_returns(rets_df, factor_df):
    """
    Computes excess returns for a given asset returns dataframe and factor dataframe.

    Parameters:
    ----------
    rets_df : pd.DataFrame
        DataFrame of total returns (indexed by date, columns = tickers).
    factor_df : pd.DataFrame
        DataFrame of factors with 'RF' column (indexed by date).

    Returns:
    -------
    excess_returns_df : pd.DataFrame
        Excess returns aligned with factor data (index-aligned).
    Raises
    ------
    ValueError: If 'RF' column is missing or no overlapping dates.
    """
 # Handle factor_df as Series or DataFrame
    if isinstance(factor_df, pd.Series):
        rf_series = factor_df
    elif isinstance(factor_df, pd.DataFrame):
        if 'RF' not in factor_df.columns:
            raise ValueError("factor_df must contain a column named 'RF' for the risk-free rate.")
        rf_series = factor_df['RF']
    else:
        raise TypeError("factor_df must be a pandas DataFrame or Series.")


    # Align indexes
    common_index = rets_df.index.intersection(factor_df.index)
    rets_aligned = rets_df.loc[common_index]
    rf_aligned = rf_series.loc[common_index]
    


    # Subtract RF to compute excess returns
    excess_returns_df = rets_aligned.subtract(rf_aligned, axis=0)

    return excess_returns_df


def compound(r):
    """
    returns the result of compounding the set of returns in r
    """
    return np.expm1(np.log1p(r).sum())



# === Price Based Asset Returns ===

def compute_total_return(df, price_col, cpi_col, dividend_col=None, initial_investment=None, dividend_freq="annual", standardize_names=True, asset_label=None, mode ="full"):
    """
    Computes nominal and real return and wealth for a price-based asset.
    Inputs: 
        mode: 
            - "full": returns full DataFrame with wealth, returns, etc.
            - "monthly_only": returns only monthly return series

    """
    df = df.copy()
    df.index = pd.to_datetime(df.index)

    # --- Nominal return and TR Index ---
    df["Prev Price"] = df[price_col].shift(1).astype(float)
    df["Dividend"] = df[dividend_col].fillna(0).astype(float) if dividend_col else 0.0
    if dividend_freq == "annual":
        df["Dividend"] = df["Dividend"] / 12

    df["Monthly Return"] = ((df[price_col] + df["Dividend"]) / df["Prev Price"] - 1).astype(float)
    df.loc[df.index[0], "Monthly Return"] = 0.0
    df["TR Index"] = (1 + df["Monthly Return"]).cumprod().astype(float)

    # Wealth path
    initial_price = initial_investment if initial_investment is not None else df[price_col].iloc[0]
    df["Nominal Wealth"] = df["TR Index"] * initial_price
    df["Nominal Cumulative Return"] = df["TR Index"] - 1

    # --- Real return and TR Index ---
    cpi_latest = df[cpi_col].iloc[-1]
    df["CPI Normalized"] = (df[cpi_col] / cpi_latest).astype(float)
    df["Real Price"] = (df[price_col] / df["CPI Normalized"]).astype(float)
    df["Real Dividend"] = (df["Dividend"] / df["CPI Normalized"]).astype(float)
    df["Prev Real Price"] = df["Real Price"].shift(1)

    initial_real_price = initial_investment if initial_investment is not None else df["Real Price"].iloc[0]

    df["Real Monthly Return"] = ((df["Real Price"] + df["Real Dividend"]) / df["Prev Real Price"] - 1).astype(float)
    df.loc[df.index[0], "Real Monthly Return"] = 0.0
    df["Real TR Index"] = (1 + df["Real Monthly Return"]).cumprod().astype(float)
    df["Real Wealth"] = df["Real TR Index"] * initial_real_price
    df["Real Cumulative Return"] = df["Real TR Index"] - 1

    if standardize_names:
        df["Nominal Wealth ($)"] = df["Nominal Wealth"]
        df["Real Wealth ($)"] = df["Real Wealth"]

    if asset_label:
        df["Asset"] = asset_label

    # ✅ Ensure return columns are float64
    float_cols = [
        "Monthly Return", "TR Index", "Nominal Wealth", "Nominal Cumulative Return",
        "Real Price", "Real Dividend", "Real Monthly Return", "Real TR Index",
        "Real Wealth", "Real Cumulative Return"
    ]
    df[float_cols] = df[float_cols].astype(float)


    # Returns only "Monthly Return" 

    if mode == "monthly_only":
        return df["Monthly Return"]

    return df


# === Savings/Cash like Assets Returns ===

def compute_cash_return(df, rate_col, cpi_col, initial_investment=1.0, label_prefix="", standardize_names=True, asset_label=None, mode ="full"):
    """
    Computes nominal and real return/wealth paths for simple rate-based assets like savings accounts.

    Parameters:
        df (pd.DataFrame): DataFrame with interest rates and CPI.
        rate_col (str): Column with monthly return rates (in decimal form).
        cpi_col (str): Column with CPI.
        initial_investment (float): Starting wealth.
        label_prefix (str): Optional prefix for column names (e.g., 'Savings').
        standardize_names (bool): Whether to overwrite standardized output columns.
        asset_label (str or None): Optional asset label.

        mode: 
            - "full": returns full DataFrame with wealth, returns, etc.
            - "monthly_only": returns only monthly return series

    Returns:
        pd.DataFrame: DataFrame with nominal and real wealth paths.
    """
    df = df.copy()
    df["Monthly Return"] = df[rate_col]
    df.loc[df.index[0], "Monthly Return"] = 0.0  # ensure wealth starts exactly at initial investment
    df["Growth Factor"] = 1 + df["Monthly Return"]

    df[f"{label_prefix} Nominal Wealth ($)"] = df["Growth Factor"].cumprod() * initial_investment

    # CPI adjustment to express in today's dollars (consistent with stocks and bonds)
    #latest_cpi = df[cpi_col].dropna().iloc[-1]
    #df["CPI Normalized"] = df[cpi_col] / latest_cpi # Therefore, CPI in the latest date is 1.0
    base_cpi = df[cpi_col].iloc[0]  # base period = start of investment
    df["CPI Normalized"] = df[cpi_col] / base_cpi
    df[f"{label_prefix} Real Wealth ($)"] = df[f"{label_prefix} Nominal Wealth ($)"] / df["CPI Normalized"] # This is tnot the real wealth. It is the real price of 1$ in today's dollars

    if standardize_names:
        df["Nominal Wealth ($)"] = df[f"{label_prefix} Nominal Wealth ($)"]
        df["Real Wealth ($)"] = df[f"{label_prefix} Real Wealth ($)"]
        df["Nominal Cumulative Return"] = df["Nominal Wealth ($)"] / initial_investment - 1
        df["Real Cumulative Return"] = df["Real Wealth ($)"] / initial_investment - 1

    if asset_label:
        df["Asset"] = asset_label


    if mode == "monthly_only":
        return df["Monthly Return"]     

    return df





def compute_bond_return(df, yield_col, cpi_col, initial_investment=1.0, label_prefix="10Y", maturity_years=10, standardize_names=True, asset_label=None, mode = "full"):
    """
    Computes nominal and real wealth paths for rolling investment in par bonds using yield.
    mode: 
            - "full": returns full DataFrame with wealth, returns, etc.
            - "monthly_only": returns only monthly return series

    """
    df = df.copy()
    yields = df[yield_col]
    bond_returns = []
    bond_prices = []
    bond_returns = [0.0]
    bond_prices = [1.0]  # or whatever par you're assuming

    for t in range(1, len(yields) - 1):
        y_t = yields.iloc[t]
        y_t1 = yields.iloc[t + 1]
        r = y_t1
        c = y_t

        months_remaining = maturity_years * 12 - 1
        if r == 0:
            price_t1 = c * months_remaining + 1
        else:
            annuity_factor = (1 - (1 + r) ** -months_remaining) / r
            price_t1 = c * annuity_factor + 1 / (1 + r) ** months_remaining

        R_t = c + price_t1 - 1
        bond_returns.append(R_t)
        bond_prices.append(price_t1)

    bond_returns.append(np.nan)
    bond_prices.append(np.nan)
    df[f"{label_prefix} Return"] = pd.Series(bond_returns, index=df.index)
    df[f"{label_prefix} Price"] = pd.Series(bond_prices, index=df.index)
    df[f"{label_prefix} Price Index"] = df[f"{label_prefix} Price"] / df[f"{label_prefix} Price"].iloc[0]

    df[f"{label_prefix} Growth Factor"] = 1 + df[f"{label_prefix} Return"]
    df[f"{label_prefix} TR Index"] = df[f"{label_prefix} Growth Factor"].cumprod()
    df[f"{label_prefix} Cumulative Return"] = df[f"{label_prefix} TR Index"] - 1
    df[f"{label_prefix} Nominal Wealth ($)"] = df[f"{label_prefix} TR Index"] * initial_investment

    df[f"{label_prefix} Real Growth Factor"] = df[f"{label_prefix} Growth Factor"] * df[cpi_col].shift(1) / df[cpi_col]
    df.loc[df.index[0], f"{label_prefix} Real Growth Factor"] = 1.0
    df[f"{label_prefix} Real TR Index"] = df[f"{label_prefix} Real Growth Factor"].cumprod()
    df[f"{label_prefix} Real Cumulative Return"] = df[f"{label_prefix} Real TR Index"] - 1
    df[f"{label_prefix} Real Wealth ($)"] = df[f"{label_prefix} Real TR Index"] * initial_investment

    if standardize_names:
        df["Nominal Wealth ($)"] = df[f"{label_prefix} Nominal Wealth ($)"]
        df["Real Wealth ($)"] = df[f"{label_prefix} Real Wealth ($)"]
        df["Nominal Cumulative Return"] = df[f"{label_prefix} Cumulative Return"]
        df["Real Cumulative Return"] = df[f"{label_prefix} Real Cumulative Return"]
        df["Monthly Return"] = df[f"{label_prefix} Return"]
        df["Price"] = df[f"{label_prefix} Price"]
        df["Price Index"] = df[f"{label_prefix} Price Index"]
        df["TR Index"] = df[f"{label_prefix} TR Index"]

    if asset_label:
        df["Asset"] = asset_label

    if mode == "monthly_only":
        return df["Monthly Return"] 

    return df
