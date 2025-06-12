
import os
import pandas as pd
import numpy as np

# === Constants ===
TAX_RATE = 0.21  # assumed flat tax rate

def load_metrics(data_dir="data/raw"):
    """Load all metric CSVs into a dictionary."""
    metric_names = ["EBIT", "Revenue", "NetIncome", "CapEx", 
                    "TotalAssets", "TotalEquity", "Debt", "Cash"]
    metrics = {}
    for key in metric_names:
        path = os.path.join(data_dir, f"{key}_metrics.csv")
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index).to_period("Q")
        metrics[key] = df.groupby(df.index).mean()
    return metrics

def compute_derived_metrics(metrics):
    """Compute sector-level financial ratios from base metrics."""
    derived = {}

    # Company-level ratios
    Ebit = metrics["EBIT"]
    Revenue = metrics["Revenue"]
    NetIncome = metrics["NetIncome"]
    CapEx = metrics["CapEx"]
    Assets = metrics["TotalAssets"]
    Equity = metrics["TotalEquity"]
    Debt = metrics["Debt"]
    Cash = metrics["Cash"]

    # ROIC
    invested_capital = Equity + Debt - Cash
    nopat = Ebit * (1 - TAX_RATE)
    roic = nopat / invested_capital
    derived["ROIC"] = roic

    # Operating Margin
    op_margin = Ebit / Revenue
    derived["OperatingMargin"] = op_margin

    # Net Margin
    net_margin = NetIncome / Revenue
    derived["NetMargin"] = net_margin

    # CapEx Intensity
    capex_intensity = CapEx / Revenue
    derived["CapExIntensity"] = capex_intensity

    # Leverage
    leverage = Debt / Equity
    derived["Leverage"] = leverage

    # Asset Turnover
    asset_turnover = Revenue / Assets
    derived["AssetTurnover"] = asset_turnover

    return derived

def aggregate_sector_metrics(derived_metrics, how="mean"):
    """Aggregate all derived metrics at the sector level using the specified method."""
    aggregated = {}
    for name, df in derived_metrics.items():
        if how == "mean":
            agg = df.mean(axis=1)
        elif how == "median":
            agg = df.median(axis=1)
        else:
            raise ValueError("Unsupported aggregation method")
        aggregated[name] = agg
    return pd.DataFrame(aggregated)

def save_sector_summary(df, path="data/processed/ai_sector_fundamentals.csv"):
    df.to_csv(path)
    print(f"✅ Sector fundamentals saved to {path}")


# === Main Runner ===
if __name__ == "__main__":
    metrics = load_metrics()
    derived = compute_derived_metrics(metrics)
    sector_df = aggregate_sector_metrics(derived)
    save_sector_summary(sector_df)    

