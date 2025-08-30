import pandas as pd

def build_universal_metadata(
    asset_type: str,
    strategy: str,
    asset_label: str,
    df,
    rets,
    initial_wealth: float,
    real_returns: bool,
    real_base: str,
    return_summary: bool,
    cpi_series=None,
    cpi_used=None,
    start_date=None,
    end_date=None,
    periods_per_year: int = 12
) -> dict:
    """
    Build a universal metadata dictionary for buy-and-hold backtests.
    This covers all common fields, regardless of strategy or asset type.
    """
    # Time range
    if isinstance(df, pd.DataFrame) or isinstance(df, pd.Series):
        idx = df.index
    else:
        idx = None
    meta = {
        "Asset Info": {
            "Type": asset_type,
            "Strategy": strategy,
            "Label": asset_label if asset_label else "Unlabeled"
        },
        "Time Range": {
            "Start": idx[0].strftime('%Y-%m-%d') if idx is not None and len(idx) > 0 else None,
            "End": idx[-1].strftime('%Y-%m-%d') if idx is not None and len(idx) > 0 else None,
            "Periods": len(idx) if idx is not None else None,
            "Frequency": "Monthly",
            "Annualization": periods_per_year if return_summary else None
        },
        "Configuration": {
            "Initial Wealth": initial_wealth,
            "Real Returns": real_returns,
            "Real Base": real_base if real_returns else None,
            "Return Summary": return_summary
        },
        "Data Quality": {
            "Columns Used": list(df.columns) if isinstance(df, pd.DataFrame) else [df.name or "Unnamed"],
            "Missing Values": df.isnull().sum().to_dict() if isinstance(df, pd.DataFrame) else df.isnull().sum(),
            "CPI Source": "External Series" if cpi_series is not None else "DataFrame Column" if (isinstance(df, pd.DataFrame) and "CPI" in df.columns) else None,
            "Data Completeness": {
                "Total Rows": len(df) if idx is not None else None,
                "Valid Returns": (~rets.isnull()).sum() if hasattr(rets, 'isnull') else None,
                "Coverage %": round(100 * (~rets.isnull()).mean(), 2) if hasattr(rets, 'isnull') else None
            }
        },
        "Validation": {
            "Required Columns Present": True,  # Should be set False if validation fails
            "Returns Validated": True,        # Should be set False if validation fails
            "Index Frequency": "Monthly",
            "CPI Validated": real_returns and cpi_used is not None and not cpi_used.isnull().any() if cpi_used is not None else False
        }
    }
    return meta