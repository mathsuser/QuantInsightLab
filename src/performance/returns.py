"""
returns.py

Core asset returns calculation module for QuantInsightLab.

This module provides robust, production-ready functions for computing nominal and real return paths for core asset types used in the core asset preparation pipeline. It is not a universal returns calculator, but is focused on the standardized processing of core assets (e.g., S&P500, Gold, BTC, Treasuries, Cash) for the QuantInsightLab data pipeline.

Currently supported:
- Equities (with or without dividends)
- Cash-like instruments (savings, stable rates)
- Bonds (via yield-based rolling strategy)

Outputs include:
- Monthly nominal and real returns
- Wealth paths in nominal and real terms
- Cumulative returns and drawdowns
- Excess returns (over risk-free rate)
- Total return indexes (TR Index) for reinvestment modeling

Key features:
- CPI-based inflation adjustment
- Asset-specific logic for dividends, coupons, and NaN handling
- Stable compounding and wealth path calculation
- Standardized column names and metadata for downstream use
- Path validation and type enforcement for robust pipelines

Limitations:
- This module is designed for core asset preparation only.
- Not intended as a universal returns calculator for arbitrary asset types or custom strategies.

Future enhancements (documented in code):
- Modularize internal logic for DRYness and maintainability
- Implement logging best practices
- Add unit tests for edge cases and new asset types

Usage:
Import and call the appropriate compute_*_return function for each core asset class.

Author: Fatima-Ezzahra Jabiri
Date: 2025-08-26
"""

import pandas as pd
import numpy as np
import json
from datetime import datetime
from typing import List, Optional, Union, Tuple, Dict
from .return_types.equity_returns import EQUITY_RETURN_TYPES, EQUITY_COLUMN_NAMES
from .return_types.bond_returns import BOND_RETURN_TYPES, BOND_COLUMN_NAMES
from .return_types.cash_returns import CASH_RETURN_TYPES, CASH_COLUMN_NAMES
from .return_types.column_groups import validate_columns, get_available_columns


# === Utility Functions ===

def _calculate_wealth_path(returns: pd.Series, initial_wealth: float = 1.0, include_anchor: bool = True) -> pd.Series:
    """
    Calculate a wealth path under Month-End (ME) convention using a numerically stable schema.

    ME convention:
      - A return labeled YYYY-MM-31 (or month-end) is the return earned during that month.
      - The initial investment occurs at the prior month-end (the 'anchor' point).
      - Therefore, wealth at the first labeled date already includes one month of compounding.

    Args:
        returns         : pd.Series of period returns (decimal), indexed by month-end Timestamps (ME labels).
        initial_wealth  : Starting capital placed at the anchor date (default: 1.0).
        include_anchor  : If True, prepend the anchor date (prev month-end) with value = initial_wealth.

    Returns:
        pd.Series: Wealth path where:
                   - If include_anchor=True, index begins at the anchor (prev month-end) with value = initial_wealth,
                     followed by month-end labels with compounded wealth.
                   - If include_anchor=False, index equals returns.index and the first value equals
                     initial_wealth * (1 + first_return).
    """
    # QIL-STABILITY: Use exp(sum(log1p(r))) for compounding; never naive cumprod
    if returns.empty:
        raise ValueError("returns is empty.")
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise TypeError("returns.index must be a DatetimeIndex.")
    if not returns.index.is_monotonic_increasing:
        returns = returns.sort_index()

    # Stable compounding on ME labels: wealth_me[t] = W0 * exp(sum_{τ<=t} log(1+r_τ))
    log_acc = np.log1p(returns.astype(float)).cumsum()
    wealth_me = np.exp(log_acc) * float(initial_wealth)
    wealth_me.name = f"Wealth (${initial_wealth:,.0f})"

    if not include_anchor:
        # First point is already after applying the first month's return.
        return wealth_me

    # Anchor = previous month-end before the first ME label
    first_label = wealth_me.index[0]
    anchor_date = first_label - pd.offsets.MonthEnd(1)

    anchor = pd.Series([float(initial_wealth)],
                       index=pd.DatetimeIndex([anchor_date]),
                       name=wealth_me.name)

    wealth = pd.concat([anchor, wealth_me])
    return wealth


# === Return Type and Column Name Standards ===

# Return Types and Column Names are now imported from return_types module
# See src/performance/return_types/equity_returns.py for definitions

# Backward compatibility mapping (to be removed in future versions)
LEGACY_RETURN_TYPES = {
    'price_only': 'basic',
    'total': 'total_return',
    'price_plus_dividend': 'accumulated'
}

def create_returns_metadata(
    df: pd.DataFrame,
    asset_name: str,
    asset_type: str,  # equity, fixed_income, cash, commodity, crypto
    source_info: dict,
    strategy: str,
    columns: Optional[Union[List[str], str]] = None
) -> dict:
    """
    Create comprehensive metadata for returns DataFrame.
    
    Parameters
    ----------
    df : pd.DataFrame
        The returns DataFrame
    asset_name : str
        Name of the asset (e.g., "S&P500", "Gold", "10Y Treasury")
    asset_type : str
        Type of asset: "equity", "fixed_income", "cash", "commodity", "crypto"
    source_info : dict
        Source information with keys:
        - name: Source name (e.g., "Shiller", "WorldBank")
        - url: Optional URL to source
        - version: Optional version or date
    strategy : str
        Current calculation strategy used
    columns : list or str, optional
        Column selection if any (@minimal, @wealth, etc.)
    
    Returns
    -------
    dict
        Comprehensive metadata dictionary
    """
    # Import strategy descriptions based on asset type
    if asset_type == "equity":
        from .return_types.equity_returns import EQUITY_RETURN_TYPES as RETURN_TYPES
        COLUMN_NAMES = EQUITY_COLUMN_NAMES
    elif asset_type == "cash":
        from .return_types.cash_returns import CASH_RETURN_TYPES as RETURN_TYPES
        from .return_types.cash_returns import CASH_COLUMN_NAMES as COLUMN_NAMES
    elif asset_type == "fixed_income":
        from .return_types.bond_returns import BOND_RETURN_TYPES as RETURN_TYPES
        from .return_types.bond_returns import BOND_COLUMN_NAMES as COLUMN_NAMES
    else:
        raise ValueError(f"Unsupported asset type: {asset_type}")

    # Get available strategies and their descriptions
    available_strategies = list(RETURN_TYPES.keys())
    strategy_descriptions = {
        name: {
            "name": info["name"],
            "description": info["description"],
            "required_cols": info["required_cols"],
            "wealth_type": info["wealth_type"]
        }
        for name, info in RETURN_TYPES.items()
    }

    # Get column groups from imported definitions
    from .return_types.column_groups import COLUMN_GROUPS
    column_groups = {
        group_name: {
            "description": "Column group for " + group_name.replace("@", ""),
            "columns": group_func(strategy) if callable(group_func) else group_func
        }
        for group_name, group_func in COLUMN_GROUPS.items()
    }

    # Build column documentation
    def get_column_info(col_name: str) -> dict:
        """Helper to generate column documentation"""
        info = {
            "type": str(df[col_name].dtype),
            "category": "unknown"
        }
        
        # Detect category and add description
        if "Return" in col_name:
            info["category"] = "return"
            info["unit"] = "decimal"
            if "Real" in col_name:
                info["description"] = "Inflation-adjusted return for the period"
                info["adjustment"] = "CPI-deflated"
            else:
                info["description"] = "Nominal return for the period"
        elif "Index" in col_name:
            info["category"] = "index"
            info["unit"] = "ratio"
            info["description"] = "Cumulative performance index (1.0 = start)"
        elif "Wealth" in col_name:
            info["category"] = "wealth"
            info["unit"] = "USD"
            if "Real" in col_name:
                info["description"] = "Inflation-adjusted wealth in constant dollars"
                info["adjustment"] = "CPI-deflated to latest period"
            else:
                info["description"] = "Current dollar wealth without inflation adjustment"
        elif col_name == "CPI":
            info["category"] = "price_level"
            info["unit"] = "index"
            info["description"] = "Consumer Price Index for inflation adjustment"
            info["frequency"] = "monthly"
        elif "Price" in col_name:
            info["category"] = "price"
            info["unit"] = "USD"
            info["description"] = "Market price or value in current dollars"    # Build the full metadata structure
    metadata = {
        "asset": {
            "name": asset_name,
            "type": asset_type,
            "source": source_info
        },
        "data": {
            "type": "returns",
            "frequency": "monthly",
            "coverage": {
                "start_date": df.index.min().strftime("%Y-%m-%d"),
                "end_date": df.index.max().strftime("%Y-%m-%d"),
                "row_count": len(df),
                "last_update": datetime.now().strftime("%Y-%m-%d")
            }
        },
        "strategies": {
            "available": available_strategies,
            "current": strategy,
            "descriptions": strategy_descriptions
        },
        "column_groups": {
            "predefined": column_groups,
            "current": columns if columns else "@all"
        },
        "columns": {
            col: get_column_info(col) for col in df.columns
        },
        "methodology": {
            "return_calculation": {
                "type": "time-weighted",
                "frequency": "monthly",
                "compounding": "discrete",
                "pricing": "month-end"
            },
            "inflation_adjustment": {
                "base_date": "latest",
                "index": "CPI",
                "calculation": "nominal / (CPI/CPI_latest)"
            },
            "numerical_precision": {
                "returns": 6,
                "prices": 2,
                "indexes": 6
            }
        },
        "validation": {
            "rules": [
                {
                    "column": "Monthly Return",
                    "type": "range",
                    "min": -1.0,
                    "max": None
                }
            ],
            "dependencies": [
                {
                    "target": "Real Wealth ($)",
                    "requires": ["Nominal Wealth ($)", "CPI Normalized"]
                }
            ]
        },
        "changes": {
            "latest": {
                "date": datetime.now().strftime("%Y-%m-%d"),
                "description": "Enhanced metadata with strategy and column documentation",
                "version": "2.0.0"
            },
            "history": [
                {
                    "date": "2025-07-20",
                    "description": "Initial version",
                    "version": "1.0.0"
                }
            ]
        }
    }
    
    return metadata

def standardize_returns_df(
    df: pd.DataFrame,
    return_type: str,
    has_dividends: bool = False,
    is_rate_based: bool = False,
    ensure_types: bool = True
) -> pd.DataFrame:
    """
    Standardizes a returns DataFrame for use in the backtester.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with at least a return column
    return_type : str
        Either 'price_only' or 'total'
    has_dividends : bool
        Whether the asset has dividend data
    is_rate_based : bool
        Whether the asset is rate-based (like bonds/cash)
    ensure_types : bool
        If True, ensures all numerical columns are float64
    
    Returns
    -------
    pd.DataFrame
        Standardized DataFrame with consistent column names
    
    Notes
    -----
    1. Required input columns:
       - 'Monthly Return' or return_col specified
       - 'TR Index' (if total return)
       - 'Price Index' (if price-only)
       
    2. Output will have standardized names from COLUMN_NAMES
    
    3. Metadata will be added/updated to reflect:
       - Return type (price-only vs total)
       - Dividend status
       - Rate-based status
    """
    df = df.copy()
    
    # Validate return type
    if return_type not in EQUITY_RETURN_TYPES:
        raise ValueError(f"return_type must be one of {list(EQUITY_RETURN_TYPES.keys())}")
        
    # Ensure we have basic return column
    if EQUITY_COLUMN_NAMES['inputs']['return'] not in df.columns:
        raise ValueError(f"DataFrame must have '{EQUITY_COLUMN_NAMES['inputs']['return']}' column")
    
    # Standardize column names if needed
    for section in EQUITY_COLUMN_NAMES.values():
        if isinstance(section, dict):
            for old_name, new_name in section.items():
                if old_name in df.columns and old_name != new_name:
                    df[new_name] = df[old_name]
                    del df[old_name]
            
    # Add return type metadata
    df.attrs['return_type'] = return_type
    df.attrs['has_dividends'] = has_dividends
    df.attrs['is_rate_based'] = is_rate_based
    
    # Ensure float64 type for numerical columns if requested
    if ensure_types:
        numeric_cols = [
            col for col in df.columns 
            if any(keyword in col for keyword in ['Return', 'Index', 'Wealth'])
        ]
        df[numeric_cols] = df[numeric_cols].astype(np.float64)
    
    return df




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

def compute_total_return(
    df: pd.DataFrame, 
    price_col: str, 
    cpi_col: str, 
    dividend_col: Optional[str] = None, 
    initial_investment: Optional[float] = None, 
    dividend_freq: str = "annual",
    strategy: str = "total_return",
    asset_label: Optional[str] = None,
    columns: Optional[Union[List[str], str]] = None,
    generate_metadata: bool = False
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, dict]]:
    """
    Computes returns and wealth paths according to specified strategy.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with price and optional dividend data
    price_col : str
        Column name for price data
    cpi_col : str
        Column name for CPI data
    dividend_col : str, optional
        Column name for dividend data
    initial_investment : float, optional
        Initial investment amount (defaults to initial price)
    dividend_freq : str, default="annual"
        Frequency of dividend payments ("annual" or "monthly")
    strategy : str, default="total_return"
        Investment strategy to use:
        - "total_return": Full dividend reinvestment
        - "accumulated": Price changes + accumulated dividends
        - "basic": Price changes only, dividends as income
    asset_label : str, optional
        Label for the asset
    columns : list or str, optional
        Columns to return. Can be:
        - None: returns all columns
        - List of column names
        - Predefined group (prefixed with '@'):
          * @minimal: Essential columns only
          * @wealth: Essential + wealth paths
          * @analysis: Essential + metrics
          * @all: All available columns

    Returns
    -------
    pd.DataFrame
        DataFrame with returns and wealth paths according to chosen strategy
    """
    # === Data Preparation ===
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    cols = EQUITY_COLUMN_NAMES  # Shorthand for readability


    
    # Map legacy strategy names to new names
    if strategy in LEGACY_RETURN_TYPES:
        strategy = LEGACY_RETURN_TYPES[strategy]
    
    # Initialize price data
    df[cols['inputs']['price']] = df[price_col].astype(float)
    df['Prev Price'] = df[cols['inputs']['price']].shift(1)
    
    # Initialize dividend data if available
    if dividend_col:
        df[cols['inputs']['dividend']] = df[dividend_col].fillna(0).astype(float)
        if dividend_freq == "annual":
            df[cols['inputs']['dividend']] = df[cols['inputs']['dividend']] / 12
    else:
        df[cols['inputs']['dividend']] = 0.0

    # Set initial investment
    purchase_price = df[cols['inputs']['price']].iloc[0]
    if not np.isfinite(purchase_price) or purchase_price <= 0:
        raise ValueError("A positive initial price is required.")
    initial_price = initial_investment if initial_investment is not None else purchase_price
    if not np.isfinite(initial_price) or initial_price <= 0:
        raise ValueError("Initial investment must be positive")
    shares = initial_price / purchase_price
    # The first quote is the acquisition valuation, before any earned income.
    df.loc[df.index[0], cols['inputs']['dividend']] = 0.0

    # === CPI Normalization (Common across strategies) ===
    cpi_latest = df[cpi_col].iloc[-1]
    df[cols['inflation']['cpi']] = df[cpi_col]
    df[cols['inflation']['cpi_normalized']] = (df[cpi_col] / cpi_latest).astype(float)

    # Handle legacy strategy names
    if strategy in LEGACY_RETURN_TYPES:
        strategy = LEGACY_RETURN_TYPES[strategy]

    # === Strategy 1: Total Return (Full Reinvestment) ===
    if strategy == "total_return":
        # Calculate total return (price change + reinvested dividends)
        df[cols['total_return']['return_col']] = (
            (df[cols['inputs']['price']] + df[cols['inputs']['dividend']]) / df['Prev Price'] - 1
        ).astype(float)
        # Set first return to 0.0 to avoid NaN
        df.loc[df.index[0], cols['total_return']['return_col']] = 0.0
        # Calculate wealth path using stable method
        nominal_wealth = _calculate_wealth_path(
            returns=df[cols['total_return']['return_col']],  # Use return_col for consistency
            initial_wealth=initial_price,
            include_anchor=True
        )
        # Store wealth and derive index
        df[cols['total_return']['nominal_wealth']] = nominal_wealth
        df[cols['total_return']['index']] = nominal_wealth / initial_price
        # Calculate real (inflation-adjusted) wealth
        df[cols['total_return']['real_wealth']] = (
            df[cols['total_return']['nominal_wealth']] / 
            df[cols['inflation']['cpi_normalized']]
        )

    # === Strategy 2: Price + Accumulated Dividends ===
    elif strategy == "accumulated":
        # Calculate price-only return
        df[cols['accumulated']['return_col']] = (
            df[cols['inputs']['price']].pct_change(fill_method=None)
        ).astype(float)
        # Set first return to 0.0 to avoid NaN
        df.loc[df.index[0], cols['accumulated']['return_col']] = 0.0
        # Calculate price wealth path using stable method
        price_wealth = _calculate_wealth_path(
            returns=df[cols['accumulated']['return_col']],  # Use consistent column name
            initial_wealth=initial_price,
            include_anchor=True
        )
        # Store price index
        df[cols['accumulated']['index']] = price_wealth / initial_price
        # Calculate accumulated dividends (not reinvested)
        df[cols['accumulated']['income_accumulated']] = (
            df[cols['inputs']['dividend']].cumsum() * shares
        )
        # Calculate total wealth (price appreciation + accumulated dividends)
        df[cols['accumulated']['nominal_wealth']] = (
            price_wealth + df[cols['accumulated']['income_accumulated']]
        )
        # Calculate real total wealth
        df[cols['accumulated']['real_wealth']] = (
            df[cols['accumulated']['nominal_wealth']] /
            df[cols['inflation']['cpi_normalized']]
        )

    # === Strategy 3: Price-Only (Income) ===
    elif strategy == "basic":
        # Calculate price-only return
        df[cols['basic']['return_col']] = (
            df[cols['inputs']['price']].pct_change(fill_method=None)
        ).astype(float)
        # Set first return to 0.0 to avoid NaN
        df.loc[df.index[0], cols['basic']['return_col']] = 0.0
        # Calculate price wealth path using stable method
        price_wealth = _calculate_wealth_path(
            returns=df[cols['basic']['return_col']],  # Use consistent column name
            initial_wealth=initial_price,
            include_anchor=True
        )
        # Store wealth and price index
        df[cols['basic']['nominal_wealth']] = price_wealth
        df[cols['basic']['index']] = price_wealth / initial_price
        # Track dividend income (but don't add to wealth)
        df[cols['basic']['income_current']] = (
            df[cols['inputs']['dividend']] * shares
        )
        # Calculate real wealth (price-only)
        df[cols['basic']['real_wealth']] = (
            df[cols['basic']['nominal_wealth']] /
            df[cols['inflation']['cpi_normalized']]
        )

    # === Common Performance Metrics ===
    # Calculate cumulative returns based on the chosen strategy
    if strategy == "total_return":
        wealth_col = cols['total_return']['nominal_wealth']
        real_wealth_col = cols['total_return']['real_wealth']
    elif strategy == "accumulated":
        wealth_col = cols['accumulated']['nominal_wealth']
        real_wealth_col = cols['accumulated']['real_wealth']
    else:  # basic
        wealth_col = cols['basic']['nominal_wealth']
        real_wealth_col = cols['basic']['real_wealth']

    # Calculate cumulative returns from wealth paths
    df[cols['metrics']['nominal_cumulative']] = (
        df[wealth_col] / initial_price - 1
    )
    df[cols['metrics']['real_cumulative']] = (
        df[real_wealth_col] / df[real_wealth_col].iloc[0] - 1
    )

    # Calculate drawdown if requested (optional metric)
    if 'drawdown' in cols['metrics']:
        running_max = df[wealth_col].expanding().max()
        df[cols['metrics']['drawdown']] = (
            df[wealth_col] / running_max - 1
        )

    # Add asset label if provided
    if asset_label:
        df["Asset"] = asset_label

    # === Type Enforcement ===
    # Ensure all numerical columns are float64
    numeric_cols = [
        col for col in df.columns
        if any(keyword in col for keyword in ['Return', 'Index', 'Wealth', 'Price', 'Dividend'])
    ]
    df[numeric_cols] = df[numeric_cols].astype(float)

    # === Return Selected Columns ===
    if columns is None:
        result_df = df
    elif isinstance(columns, str) and columns == '@returns_only':
        # Special case for backward compatibility with mode="monthly_only"
        return_col = {
            "total_return": cols['total_return']['return_col'],
            "accumulated": cols['accumulated']['return_col'],
            "basic": cols['basic']['return_col']
        }[strategy]
        result_df = df[[return_col]]
    else:
        # Validate and filter columns
        valid_cols = validate_columns(
            [columns] if isinstance(columns, str) else columns,
            strategy
        )
        if asset_label:
            valid_cols.append('Asset')
        result_df = df[valid_cols]

    result_df.attrs["valuation_date"] = df.index[0]
    result_df.attrs["initial_investment"] = initial_price

    if generate_metadata:
        source_info = {
            "name": "Unknown",  # Could be extracted from df.attrs if available
            "version": datetime.now().strftime("%Y-%m")
        }
        if hasattr(df, 'attrs') and 'source' in df.attrs:
            source_info["name"] = df.attrs['source']
        
        metadata = create_returns_metadata(
            df=result_df,
            asset_name=asset_label or "Unknown",
            asset_type="equity",
            source_info=source_info,
            strategy=strategy,
            columns=columns
        )
        return result_df, metadata
    
    return result_df


# === Savings/Cash like Assets Returns ===

def compute_cash_return(
    df, 
    rate_col, 
    cpi_col, 
    initial_investment=1.0, 
    strategy="total_return",
    asset_label=None, 
    columns: Optional[Union[List[str], str]] = None,
    generate_metadata: bool = False
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, dict]]:
    """
    Computes returns and wealth paths for cash investments according to specified strategy.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with interest rates and CPI. Rate should be in monthly decimal form.
    rate_col : str
        Column with monthly return rates (in decimal form).
    cpi_col : str
        Column with CPI data.
    initial_investment : float
        Starting wealth amount.
    strategy : str
        Investment strategy to use:
        - "total_return": Full interest reinvestment (compound growth)
        - "accumulated": Principal preserved, interest accumulated separately
        - "basic": Principal preserved, interest as monthly income
    asset_label : str, optional
        Label for the asset (e.g., "Cash", "Savings")
    columns : list or str, optional
        Column selection specification
    generate_metadata : bool, default=False
        If True, returns a tuple (DataFrame, metadata_dict)
    
    Returns:
    --------
    Union[pd.DataFrame, Tuple[pd.DataFrame, dict]]
        DataFrame with returns and wealth paths according to chosen strategy,
        optionally with metadata dictionary if generate_metadata=True
    """
    
    
    df = df.copy()
    cols = CASH_COLUMN_NAMES  # Shorthand for readability
    
    # Validate strategy
    if strategy not in CASH_RETURN_TYPES:
        raise ValueError(f"strategy must be one of {list(CASH_RETURN_TYPES.keys())}")
    
    # Initialize rate data
    df[cols['inputs']['rate']] = df[rate_col].astype(float)
    
    # === CPI Normalization (Common across strategies) ===
    cpi_latest = df[cpi_col].iloc[-1]
    df[cols['inflation']['cpi']] = df[cpi_col]
    df[cols['inflation']['cpi_normalized']] = (df[cpi_col] / cpi_latest).astype(float)
    
    # === Strategy 1: Total Return (Compound Interest) ===
    if strategy == "total_return":
        df[cols['total_return']['return_col']] = df[cols['inputs']['rate']]
        
        # Calculate compound growth using stable method
        df[cols['total_return']['nominal_wealth']] = (
            (1 + df[cols['total_return']['return_col']]).cumprod() * initial_investment
        )
        
        df[cols['total_return']['index']] = (
            df[cols['total_return']['nominal_wealth']] / initial_investment
        )
        
        # Calculate real wealth
        df[cols['total_return']['real_wealth']] = (
            df[cols['total_return']['nominal_wealth']] / 
            df[cols['inflation']['cpi_normalized']]
        )
    
    # === Strategy 2: Principal + Accumulated Interest ===
    elif strategy == "accumulated":
        # Principal stays constant (no return)
        df[cols['accumulated']['return_col']] = 0.0
        df[cols['accumulated']['index']] = 1.0
        
        # Calculate accumulated interest
        df[cols['basic']['income_current']] = df[cols['inputs']['rate']] * initial_investment
        df[cols['accumulated']['income_accumulated']] = (
            df[cols['basic']['income_current']].cumsum()
        )
        
        # Total wealth = Principal + Accumulated Interest
        df[cols['accumulated']['nominal_wealth']] = (
            initial_investment + df[cols['accumulated']['income_accumulated']]
        )
        
        # Real wealth
        df[cols['accumulated']['real_wealth']] = (
            df[cols['accumulated']['nominal_wealth']] /
            df[cols['inflation']['cpi_normalized']]
        )
    
    # === Strategy 3: Principal Only (Interest as Income) ===
    elif strategy == "basic":
        # Principal stays constant (no return)
        df[cols['basic']['return_col']] = 0.0
        df[cols['basic']['index']] = 1.0
        
        # Monthly interest income
        df[cols['basic']['income_current']] = (
            df[cols['inputs']['rate']] * initial_investment
        )
        
        # Wealth is just the principal
        df[cols['basic']['nominal_wealth']] = initial_investment
        df[cols['basic']['real_wealth']] = (
            initial_investment / df[cols['inflation']['cpi_normalized']]
        )
    
    # === Common Performance Metrics ===
    if strategy == "total_return":
        wealth_col = cols['total_return']['nominal_wealth']
        real_wealth_col = cols['total_return']['real_wealth']
    elif strategy == "accumulated":
        wealth_col = cols['accumulated']['nominal_wealth']
        real_wealth_col = cols['accumulated']['real_wealth']
    else:  # basic
        wealth_col = cols['basic']['nominal_wealth']
        real_wealth_col = cols['basic']['real_wealth']
    
    # Calculate returns
    df[cols['metrics']['nominal_cumulative']] = (
        df[wealth_col] / initial_investment - 1
    )
    df[cols['metrics']['real_cumulative']] = (
        df[real_wealth_col] / (initial_investment / df[cols['inflation']['cpi_normalized']].iloc[0]) - 1
    )

    # Calculate effective annual rate
    df[cols['metrics']['effective_rate']] = (
        (1 + df[cols['inputs']['rate']]).rolling(window=12).apply(np.prod) - 1
    )
    
    # Add asset label if provided
    if asset_label:
        df["Asset"] = asset_label
    
    # Handle column selection
    if columns is None:
        # Default to all columns if none specified
        result_df = df
    elif isinstance(columns, str) and columns == '@returns_only':
        # Special case for backward compatibility with mode="monthly_only"
        return_col = {
            "total_return": cols['total_return']['return_col'],
            "accumulated": cols['accumulated']['return_col'],
            "basic": cols['basic']['return_col']
        }[strategy]
        result_df = df[[return_col]]
    else:
        # Validate and filter columns
        valid_cols = validate_columns(
            [columns] if isinstance(columns, str) else columns,
            strategy,
            asset_type='cash'
        )
        if asset_label:
            valid_cols = valid_cols + ["Asset"]
        result_df = df[valid_cols]

    result_df.attrs["initial_investment"] = initial_investment

    if generate_metadata:
        source_info = {
            "name": "User Provided",
            "version": datetime.now().strftime("%Y-%m")
        }
        if hasattr(df, 'attrs') and 'source' in df.attrs:
            source_info.update(df.attrs['source'])
        
        metadata = create_returns_metadata(
            df=result_df,
            asset_name=asset_label or "Cash",
            asset_type="cash",
            source_info=source_info,
            strategy=strategy,
            columns=columns
        )
        return result_df, metadata
    
    return result_df





def compute_bond_return(
    df, 
    yield_col, 
    cpi_col, 
    initial_investment=1.0, 
    strategy="total_return",
    maturity_years=10, 
    asset_label=None, 
    columns: Optional[Union[List[str], str]] = None,
    generate_metadata: bool = False
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, dict]]:
    """
    Computes returns and wealth paths for bonds using Shiller's rolling strategy according to specified investment approach.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with yields and CPI data
    yield_col : str
        Column with yield data
    cpi_col : str
        Column with CPI data
    initial_investment : float
        Starting wealth amount
    strategy : str
        Investment strategy to use:
        - "total_return": Full reinvestment (Shiller's original method)
        - "accumulated": Principal in rolling strategy + accumulated coupons
        - "basic": Principal-only in rolling strategy, coupons as income
    maturity_years : int
        Years to maturity for the rolling bond strategy
    asset_label : str, optional
        Label for the asset (e.g., "10Y Treasury")
    columns : list or str, optional
        Column selection specification
    generate_metadata : bool, default=False
        If True, returns a tuple (DataFrame, metadata_dict)
    
    Returns:
    --------
    Union[pd.DataFrame, Tuple[pd.DataFrame, dict]]
        DataFrame with returns and wealth paths according to chosen strategy,
        optionally with metadata dictionary if generate_metadata=True
    """
    
    
    df = df.copy()
    cols = BOND_COLUMN_NAMES  # Shorthand for readability
    
    # Validate strategy
    if strategy not in BOND_RETURN_TYPES:
        raise ValueError(f"strategy must be one of {list(BOND_RETURN_TYPES.keys())}")
    
    strategy = LEGACY_RETURN_TYPES.get(strategy, strategy)
    # Initialize core data for Shiller's method
    yields = df[yield_col].astype(float)
    if not np.isfinite(yields).all() or (yields <= -1).any():
        raise ValueError("Monthly yields must be finite and greater than -1")
    bond_returns = [0.0]
    bond_prices = [1.0]  # Starting at par

    # === CPI Normalization (Common across strategies) ===
    cpi_latest = df[cpi_col].iloc[-1]
    df[cols['inflation']['cpi']] = df[cpi_col]
    df[cols['inflation']['cpi_normalized']] = (df[cpi_col] / cpi_latest).astype(float)

    # === Core Shiller Bond Calculations (Same for all strategies) ===
    # Calculate price changes and coupon income using Shiller's method
    for t in range(len(yields) - 1):
        y_t = yields.iloc[t]      # Current yield
        y_t1 = yields.iloc[t + 1] # Next period yield
        r = y_t1                  # Discount rate
        c = y_t                   # Coupon rate (monthly)

        # Standard Shiller bond pricing
        months_remaining = maturity_years * 12 - 1
        if r == 0:
            price_t1 = c * months_remaining + 1
        else:
            annuity_factor = (1 - (1 + r) ** -months_remaining) / r
            price_t1 = c * annuity_factor + 1 / (1 + r) ** months_remaining

        # Store components for different strategies
        price_change = price_t1 - 1.0  # Price return component
        coupon_income = c              # Income component
        
        if strategy == "total_return":
            # Original Shiller method: Full reinvestment
            R_t = price_change + coupon_income
        else:
            # For accumulated and basic: Only price changes affect returns
            R_t = price_change
            
        bond_returns.append(R_t)
        bond_prices.append(price_t1)

    # Store one observation per valuation date.
    df[cols['inputs']['price']] = pd.Series(bond_prices, index=df.index)
    df[cols['inputs']['yield']] = yields
    # Monthly decimal yield at purchase, paid at the next valuation.
    df[cols['inputs']['coupon']] = yields.shift(1, fill_value=0.0)
    # Roll sale proceeds only. Coupons are paid on the opening principal.
    opening = pd.Series(bond_prices, index=df.index).cumprod().shift(1, fill_value=1.0)
    coupon_cash = df[cols['inputs']['coupon']] * opening * initial_investment
    if strategy in ('basic', 'accumulated'):
        df[cols['basic']['income_current']] = coupon_cash

    # === Strategy 1: Total Return (Full Reinvestment) ===
    if strategy == "total_return":
        # Store monthly returns (price + coupon)
        df[cols['total_return']['return_col']] = pd.Series(bond_returns, index=df.index)
        
        # Calculate compound growth using stable method
        df[cols['total_return']['nominal_wealth']] = (
            (1 + df[cols['total_return']['return_col']]).cumprod() * initial_investment
        )
        
        df[cols['total_return']['index']] = (
            df[cols['total_return']['nominal_wealth']] / initial_investment
        )
        
        # Calculate real wealth
        df[cols['total_return']['real_wealth']] = (
            df[cols['total_return']['nominal_wealth']] / 
            df[cols['inflation']['cpi_normalized']]
        )
        
        # Set columns for metrics
        wealth_col = cols['total_return']['nominal_wealth']
        real_wealth_col = cols['total_return']['real_wealth']

    # === Strategy 2: Principal + Accumulated (No Reinvestment) ===
    elif strategy == "accumulated":
        # Store price returns only
        df[cols['accumulated']['return_col']] = pd.Series(bond_returns, index=df.index)
        
        # Calculate principal path using stable method
        price_wealth = (1 + df[cols['accumulated']['return_col']]).cumprod() * initial_investment
        df[cols['accumulated']['index']] = price_wealth / initial_investment
        
        # Calculate accumulated coupons (not reinvested)
        df[cols['accumulated']['income_accumulated']] = (
            coupon_cash.cumsum()
        )
        
        # Total wealth = Principal + Accumulated Coupons
        df[cols['accumulated']['nominal_wealth']] = (
            price_wealth + df[cols['accumulated']['income_accumulated']]
        )
        
        # Calculate real wealth
        df[cols['accumulated']['real_wealth']] = (
            df[cols['accumulated']['nominal_wealth']] /
            df[cols['inflation']['cpi_normalized']]
        )
        
        # Set columns for metrics
        wealth_col = cols['accumulated']['nominal_wealth']
        real_wealth_col = cols['accumulated']['real_wealth']

    # === Strategy 3: Principal Only (Income) ===
    elif strategy == "basic":
        # Store price returns only
        df[cols['basic']['return_col']] = pd.Series(bond_returns, index=df.index)
        
        # Calculate principal path using stable method
        price_wealth = (1 + df[cols['basic']['return_col']]).cumprod() * initial_investment
        df[cols['basic']['index']] = price_wealth / initial_investment
        
        # Monthly coupon income is already based on the opening principal.
        
        # Store wealth (principal only)
        df[cols['basic']['nominal_wealth']] = price_wealth
        df[cols['basic']['real_wealth']] = (
            price_wealth / df[cols['inflation']['cpi_normalized']]
        )
        
        # Set columns for metrics
        wealth_col = cols['basic']['nominal_wealth']
        real_wealth_col = cols['basic']['real_wealth']

    # === Common Performance Metrics ===
    df[cols['metrics']['nominal_cumulative']] = (
        df[wealth_col] / initial_investment - 1
    )
    df[cols['metrics']['real_cumulative']] = (
        df[real_wealth_col] / df[real_wealth_col].iloc[0] - 1
    )
    
    if 'ytm' in cols['metrics']:
        df[cols['metrics']['ytm']] = df[cols['inputs']['yield']]
    
    # Add asset label if provided
    if asset_label:
        df["Asset"] = asset_label
    
    # Handle column selection
    if columns is None:
        # Default to all columns if none specified
        result_df = df
    elif isinstance(columns, str) and columns == '@returns_only':
        # Special case for backward compatibility with mode="monthly_only"
        return_col = {
            "total_return": cols['total_return']['return_col'],
            "accumulated": cols['accumulated']['return_col'],
            "basic": cols['basic']['return_col']
        }[strategy]
        result_df = df[[return_col]]
    else:
        # Validate and filter columns
        valid_cols = validate_columns(
            [columns] if isinstance(columns, str) else columns,
            strategy,
            asset_type='bond'
        )
        if asset_label:
            valid_cols = valid_cols + ["Asset"]
        result_df = df[valid_cols]

    result_df.attrs["valuation_date"] = df.index[0]
    result_df.attrs["initial_investment"] = initial_investment

    if generate_metadata:
        source_info = {
            "name": "User Provided",
            "version": datetime.now().strftime("%Y-%m")
        }
        if hasattr(df, 'attrs') and 'source' in df.attrs:
            source_info.update(df.attrs['source'])
            
        # Add bond-specific details to source info
        source_info["method"] = "Shiller Rolling Bond Strategy"
        source_info["parameters"] = {
            "maturity_years": maturity_years
        }
        
        metadata = create_returns_metadata(
            df=result_df,
            asset_name=asset_label or f"{maturity_years}Y Bond",
            asset_type="fixed_income",
            source_info=source_info,
            strategy=strategy,
            columns=columns
        )
        return result_df, metadata
    
    return result_df


def historical_return_tables(asset_data):
    """Recalculate the notebook tables in memory, leaving archived files intact."""
    tables = dict(asset_data)
    for key in ("sp500", "btc", "gold", "treasury", "cash"):
        raw = asset_data.get(key)
        if raw is None:
            raise ValueError(f"Missing monthly input for {key}")
        calculate = {"treasury": compute_bond_return, "cash": compute_cash_return}.get(key, compute_total_return)
        field = "Price" if calculate is compute_total_return else "Monthly Rate (decimal)"
        options = {"dividend_col": "Dividend"} if key == "sp500" else {}
        required = [field, "CPI", *options.values()]
        # Only an incomplete last quote can be dropped, never an interior month.
        if not raw.empty and raw[required].iloc[-1].isna().any():
            raw = raw.iloc[:-1]
        if raw.empty or not np.isfinite(raw[required].to_numpy(dtype=float)).all():
            raise ValueError(f"Incomplete monthly input for {key}")
        parts = [calculate(raw, field, "CPI", initial_investment=1.0, strategy=strategy, **options)
                 for strategy in ("basic", "accumulated", "total_return")]
        combined = pd.concat(parts, axis=1)
        tables[key + "_returns"] = combined.loc[:, ~combined.columns.duplicated()].copy()
    return tables
