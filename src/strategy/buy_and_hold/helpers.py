"""
buy_and_hold_helpers.py
Helpers for buy-and-hold backtest engine: input validation, alignment, wealth/yield computation, detection, and utilities.
"""

from typing import Optional, Dict
import pandas as pd
pd.set_option('future.no_silent_downcasting', True)
import numpy as np

# === Input Validation & Alignment ===
# === Single-Asset Helper: Validate and Align Input ===  (TESTED)
def validate_and_align_single_asset_input(
    df,
    asset_type=None,
    start_date=None,
    end_date=None,
    real_returns=False,
    cpi_series=None,
    main_return_candidates=None
):
    """
    Validate and align single-asset input for buy-and-hold backtesting.
    - Converts Series to DataFrame with correct column name based on asset_type.
    - Ensures DatetimeIndex, month-end, non-empty, and correct columns.
    - Applies date filters.
    - Checks for NaNs (single leading NaN in main return, none elsewhere).
    - Checks for CPI if real_returns=True.
    Returns a cleaned, validated DataFrame.
    """

    # Normalize Series to DataFrame
    if isinstance(df, pd.Series):
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("Series index must be a DatetimeIndex")
        col_name = "Price Monthly Return"
        if asset_type == "fixed_income" or asset_type == "cash":
            col_name = "Principal Monthly Return"
        df = pd.DataFrame({col_name: df})
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame or Series convertible to DataFrame")
    # Must not be empty
    if df.empty or len(df.columns) == 0:
        raise ValueError("Unsupported input format: DataFrame is empty or missing required columns.")
    # Must have DatetimeIndex and all month-end
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Input DataFrame index must be a DatetimeIndex with month-end labels.")
    if not all(df.index.is_month_end):
        raise ValueError("All index values must be month-end (ME) dates.")
    # Apply date filters
    if start_date:
        df = df[df.index >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df.index <= pd.to_datetime(end_date)]
    # Main return column logic
    float_cols = df.select_dtypes(include=[float]).columns
    if main_return_candidates is None:
        main_return_candidates = ["Total Monthly Return", "Price Monthly Return", "Principal Monthly Return"]
    main_ret_col = None
    for candidate in main_return_candidates:
        if candidate in df.columns:
            main_ret_col = candidate
            break
    if main_ret_col:
        col = df[main_ret_col]
        if col.isnull().sum() > 1 or (col.isnull().sum() == 1 and not col.isnull().iloc[0]):
            raise ValueError(f"NaN detected in {main_ret_col} column (only a single leading NaN is allowed).")
        for c in float_cols:
            if c == main_ret_col:
                continue
            if df[c].isnull().any():
                raise ValueError(f"Input DataFrame contains NaN values in column: {c}")
    else:
        if df[float_cols].isnull().any().any():
            raise ValueError("Input DataFrame contains NaN values in returns or CPI columns.")
    # CPI validation if real_returns
    if real_returns:
        cpi_available = (cpi_series is not None) or (isinstance(df, pd.DataFrame) and "CPI" in df.columns)
        if not cpi_available:
            raise ValueError("real_returns=True requires either cpi_series or 'CPI' column in df")
    return df.copy()

# === Multi-Asset Helper: Validate and Align Inputs === # (TESTED)
def validate_and_align_multi_asset_inputs(
    returns_df: pd.DataFrame,
    weights,
    cashflows_df: pd.DataFrame = None,
    cpi_series: pd.Series = None,
    start_date=None,
    end_date=None
) -> tuple:
    """
    Validate and align returns_df, cashflows_df (if present), weights, and cpi_series for multi-asset backtesting.

    - Ensures all indices are DatetimeIndex, strictly month-end, and identical.
    - Ensures all columns match and are in the same order as weights.
    - Ensures no NaNs except possibly a single leading NaN per asset in returns_df.
    - Ensures weights sum to 1 and are aligned to columns.
    - Ensures cashflows_df (if present) matches returns_df in index/columns.
    - Ensures cpi_series (if present) matches index and has no NaNs.

    Returns:
        (returns_df_aligned, weights_aligned, cashflows_df_aligned, cpi_series_aligned)
    """

    # Apply date filters to all relevant DataFrames/Series
    if start_date:
        returns_df = returns_df[returns_df.index >= pd.to_datetime(start_date)]
        if cashflows_df is not None:
            cashflows_df = cashflows_df[cashflows_df.index >= pd.to_datetime(start_date)]
        if cpi_series is not None:
            cpi_series = cpi_series[cpi_series.index >= pd.to_datetime(start_date)]
    if end_date:
        returns_df = returns_df[returns_df.index <= pd.to_datetime(end_date)]
        if cashflows_df is not None:
            cashflows_df = cashflows_df[cashflows_df.index <= pd.to_datetime(end_date)]
        if cpi_series is not None:
            cpi_series = cpi_series[cpi_series.index <= pd.to_datetime(end_date)]

    # Validate returns_df
    if not isinstance(returns_df, pd.DataFrame):
        raise TypeError("returns_df must be a pandas DataFrame")
    if returns_df.empty:
        raise ValueError("returns_df must not be empty.")
    if not isinstance(returns_df.index, pd.DatetimeIndex):
        raise TypeError("returns_df index must be a pandas DatetimeIndex")
    if not all(returns_df.index.is_month_end):
        raise ValueError("All index values in returns_df must be month-end (ME) dates.")
    if returns_df.columns.duplicated().any():
        raise ValueError("returns_df columns must be unique.")
    # No missing values except possibly a single leading NaN per column
    for col in returns_df.columns:
        s = returns_df[col]
        n_nan = s.isnull().sum()
        if n_nan > 1 or (n_nan == 1 and not s.isnull().iloc[0]):
            raise ValueError(f"NaN detected in returns_df column '{col}' (only a single leading NaN is allowed).")

    # Validate weights
    if isinstance(weights, np.ndarray):
        weights = pd.Series(weights, index=returns_df.columns)
    elif isinstance(weights, pd.Series):
        weights = weights.reindex(returns_df.columns)
    else:
        raise TypeError("weights must be a numpy array or pandas Series")
    if weights.isnull().any():
        raise ValueError("weights must have a value for every asset in returns_df columns")
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError(f"weights must sum to 1.0 (got {weights.sum()})")

    # Validate cashflows_df if present
    if cashflows_df is not None:
        if not isinstance(cashflows_df, pd.DataFrame):
            raise TypeError("cashflows_df must be a pandas DataFrame")
        if not cashflows_df.index.equals(returns_df.index):
            raise ValueError("cashflows_df index must match returns_df index")
        if not all(cashflows_df.columns == returns_df.columns):
            raise ValueError("cashflows_df columns must match returns_df columns and order")
        if cashflows_df.isnull().any().any():
            raise ValueError("cashflows_df must not contain NaNs")

    # Validate cpi_series if present
    if cpi_series is not None:
        if not isinstance(cpi_series, pd.Series):
            raise TypeError("cpi_series must be a pandas Series")
        if not cpi_series.index.equals(returns_df.index):
            raise ValueError("cpi_series index must match returns_df index")
        if cpi_series.isnull().any():
            raise ValueError("cpi_series must not contain NaNs")
        if (cpi_series <= 0).any():
            raise ValueError("cpi_series must be positive")
        
    return returns_df, weights, cashflows_df, cpi_series


# === Wealth & Yield Computation ===

# (TESTED)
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


# === Multi-Asset Helper: Compute Portfolio Returns === (NOT USED - NO NEED TO TEST)
def compute_portfolio_returns(returns_df: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """
    Compute the portfolio return series from asset returns and weights.
    Assumes returns_df and weights are already aligned (columns/order).
    Returns a pd.Series indexed by date.
    """
    return returns_df @ weights

# === Multi-Asset Helper: Compute Portfolio Wealth Path === (NOT USED - NO NEED TO TEST)
def compute_portfolio_wealth_path(portfolio_returns: pd.Series, initial_wealth: float = 1.0) -> pd.Series:
    """
    Compound the portfolio return series into a wealth path using the ME convention.
    Returns a pd.Series indexed by date.
    """
    return _calculate_wealth_path(portfolio_returns, initial_wealth=initial_wealth, include_anchor=False)

    return portfolio_wealth

# (TESTED)
def compute_real_wealth_path(
    nominal_wealth,
    cpi_series,
    real_base="start",
    principal_path=None,
    accumulated_component=None,
    strategy=None,
    asset_type=None
):
    """
    Universal helper to compute real wealth path by deflating nominal wealth using CPI.
    Handles both single-asset and multi-asset (portfolio) cases.
    Optionally handles accumulated strategies with principal and cashflow components.

    Parameters:
        nominal_wealth: pd.Series (or DataFrame for per-asset, but usually Series)
        cpi_series: pd.Series, aligned to nominal_wealth index
        real_base: str, 'start', 'end', or date string
        principal_path: pd.Series, for accumulated strategies (optional)
        accumulated_component: pd.Series, for accumulated strategies (optional)
        strategy: str, 'total_return', 'accumulated', 'basic' (optional, for logic)
        asset_type: str, 'equity', 'fixed_income', 'cash' (optional, for logic)

    Returns:
        real_wealth: pd.Series (or DataFrame)
        base_date: pd.Timestamp (resolved base date)
        cpi_source: str ("External Series" or "DataFrame Column")
    """
    # Validate CPI
    if cpi_series is None:
        raise ValueError("CPI series must be provided for real returns calculation.")
    if cpi_series.isnull().any():
        raise ValueError("CPI series has missing values for some dates in the wealth path. Cannot calculate real returns without complete CPI data.")
    if (cpi_series <= 0).any():
        raise ValueError("CPI values must be positive")

    # Resolve base CPI
    if real_base == "start":
        base_cpi = cpi_series.iloc[0]
        base_date = cpi_series.index[0]
    elif real_base == "end":
        base_cpi = cpi_series.iloc[-1]
        base_date = cpi_series.index[-1]
    elif isinstance(real_base, str):
        try:
            base_date = pd.to_datetime(real_base)
            if base_date in cpi_series.index:
                base_cpi = cpi_series.loc[base_date]
            else:
                raise ValueError(f"real_base date {real_base} not found in CPI index")
        except Exception as e:
            raise ValueError(f"Invalid real_base: {real_base}") from e
    else:
        raise ValueError(f"Invalid real_base: {real_base}")

    # Compute real wealth
    cpi_factor = cpi_series / base_cpi
    if strategy == 'accumulated' and principal_path is not None and accumulated_component is not None:
        # Deflate both components using same CPI base
        real_principal = principal_path / cpi_factor
        real_accumulated = accumulated_component / cpi_factor
        real_wealth = real_principal + real_accumulated
    else:
        # If nominal_wealth is a DataFrame (per-asset), broadcast cpi_factor along index
        if isinstance(nominal_wealth, pd.DataFrame):
            real_wealth = nominal_wealth.div(cpi_factor, axis=0)
        else:
            real_wealth = nominal_wealth / cpi_factor

    # Name
    base_str = f"($ {base_date.strftime('%Y-%m')} base)"
    real_wealth.name = f"Real Wealth {base_str}"

    # Guess CPI source (external or DataFrame column)
    cpi_source = None
    if hasattr(cpi_series, 'name') and cpi_series.name == 'CPI':
        cpi_source = "DataFrame Column"
    else:
        cpi_source = "External Series"

    return real_wealth, base_date, cpi_source

# (TESTED)
def _compute_yields(principal_df, sleeves_df, cashflows_df, drifted_weights, weights_aligned, yield_basis="sleeve"):
    """
    Compute per-asset and portfolio yield for the accumulated strategy.
    yield_basis: "sleeve" (default, conservative) or "principal" (risk capital only).
    Handles both single-asset and multi-asset cases.
    Returns:
        per_asset_yield: DataFrame (period yields per asset)
        portfolio_yield: Series (weighted by w_{t-1})
    """
    if yield_basis not in {"sleeve", "principal"}:
        raise ValueError("yield_basis must be 'sleeve' or 'principal'.")


    # Ensure all inputs are DataFrames for consistent handling
    # For single-asset case, standardize column name to 'Asset' to avoid misalignment
    single_asset = False
    if isinstance(principal_df, pd.Series):
        principal_df = principal_df.to_frame(name="Asset")
        single_asset = True
    if isinstance(sleeves_df, pd.Series):
        sleeves_df = sleeves_df.to_frame(name="Asset")
        single_asset = True
    if isinstance(cashflows_df, pd.Series):
        cashflows_df = cashflows_df.to_frame(name="Asset")
        single_asset = True
    # If all are DataFrames but single-asset, also standardize column names
    if not single_asset and principal_df.shape[1] == 1:
        principal_df.columns = ["Asset"]
        sleeves_df.columns = ["Asset"]
        cashflows_df.columns = ["Asset"]

    denom = sleeves_df.shift(1) if yield_basis == "sleeve" else principal_df.shift(1)
    per_asset_yield = cashflows_df.divide(denom).replace([np.inf, -np.inf], np.nan).fillna(0.0).infer_objects(copy=False)

    # Handle single-asset case: weights/drifted_weights may be None or scalars
    if drifted_weights is None:
        prev_w = pd.DataFrame(1.0, index=per_asset_yield.index, columns=per_asset_yield.columns)
    elif isinstance(drifted_weights, (float, int)):
        prev_w = pd.DataFrame(float(drifted_weights), index=per_asset_yield.index, columns=per_asset_yield.columns)
    else:
        # DataFrame or Series
        if isinstance(drifted_weights, pd.Series):
            prev_w = drifted_weights.shift(1).fillna(weights_aligned)
            prev_w = prev_w.to_frame().T if prev_w.ndim == 1 else prev_w
        else:
            prev_w = drifted_weights.shift(1).fillna(weights_aligned)

    # For single-asset, portfolio yield is just the per-asset yield
    if per_asset_yield.shape[1] == 1:
        portfolio_yield = per_asset_yield.iloc[:, 0].copy()
        portfolio_yield.name = "Portfolio Yield"
    else:
        portfolio_yield = (per_asset_yield * prev_w).sum(axis=1)
        portfolio_yield.name = "Portfolio Yield"

    return per_asset_yield, portfolio_yield

# === Detection & Extraction ===

# Dictionary of required columns per strategy and asset type
STRATEGY_COLUMNS = {
    'equity': {
        'basic': {
            'required': ['Price Monthly Return', 'Price Index'],
            'optional': ['Price-Only Real Wealth ($)', 'CPI']
        },
        'accumulated': {
            'required': ['Price Monthly Return', 'Price Index', 'Dividend'],
            'optional': ['Price+Div Real Wealth ($)', 'CPI']
        },
        'total_return': {
            'required': ['Total Monthly Return', 'Total Return Index'],
            'optional': ['TR Real Wealth ($)', 'CPI']
        }
    },
    'fixed_income': {
        'basic': {
            'required': ['Principal Monthly Return', 'Principal Index'],
            'optional': ['Principal-Only Real Wealth ($)', 'CPI']
        },
        'accumulated': {
            'required': ['Principal Monthly Return', 'Monthly Coupon Income ($)', 'Principal Index'],
            'optional': ['Principal+Cpn Real Wealth ($)', 'CPI']
        },
        'total_return': {
            'required': ['Total Monthly Return', 'Total Return Index'],
            'optional': ['TR Real Wealth ($)', 'CPI']
        }
    },
    'cash': {
        'basic': {
            'required': ['Principal Monthly Return', 'Principal Index'],
            'optional': ['Principal-Only Real Wealth ($)', 'CPI']
        },
        'accumulated': {
            'required': ['Principal Monthly Return', 'Monthly Interest Income ($)', 'Principal Index'],
            'optional': ['Principal+Int Real Wealth ($)', 'CPI']
        },
        'total_return': {
            'required': ['Total Monthly Return', 'Total Return Index'],
            'optional': ['TR Real Wealth ($)', 'CPI']
        }
    }
}


# (TESTED)
def detect_return_strategy(df: pd.DataFrame) -> str:
    """
    Detect which return strategy is available in the DataFrame.
    Returns the most complete strategy found (total_return > accumulated > basic).
    
    Args:
        df: DataFrame to analyze
        
    Returns:
        str: Strategy name ('total_return', 'accumulated', 'basic')
        
    Raises:
        ValueError: If no valid strategy columns are found
    """
    asset_type = detect_asset_type(df)
    available_cols = set(df.columns)
    
    # Check strategies in order of completeness
    for strategy in ['total_return', 'accumulated', 'basic']:
        required_cols = set(STRATEGY_COLUMNS[asset_type][strategy]['required'])
        if required_cols.issubset(available_cols):
            return strategy
            
    raise ValueError(
        f"No valid return strategy detected for {asset_type} asset type.\n"
        f"Available columns: {sorted(available_cols)}\n"
        f"Need one of:\n" + "\n".join(
            f"- {strategy}: {STRATEGY_COLUMNS[asset_type][strategy]['required']}"
            for strategy in STRATEGY_COLUMNS[asset_type]
        )
    )
# (TESTED)
def detect_asset_type(df: pd.DataFrame) -> str:
    """
    Detect the asset type based on column presence.
    
    Args:
        df: DataFrame to analyze
        
    Returns:
        str: Asset type ('equity', 'fixed_income', 'cash')
    """
    columns = set(df.columns)

    # Check for equity specific columns
    if 'Dividend' in columns or 'Price+Div' in str(columns):
        return 'equity'

    # Check for cash specific columns (most specific, check first)
    if (
        'Principal Monthly Return' in columns
        and 'Principal Index' in columns
        and 'Monthly Interest Income ($)' in columns
    ):
        return 'cash'

    # Check for fixed income specific columns (less specific, check after cash)
    if (
        'Principal Monthly Return' in columns
        and 'Principal Index' in columns
        and (
            'Monthly Coupon Income ($)' in columns
            or 'Principal-Only Real Wealth ($)' in columns
            or 'Coupon' in str(columns)
            or 'Principal+Cpn' in str(columns)
        )
    ):
        return 'fixed_income'

    # Default to equity if no specific markers found
    return 'equity'
# (TESTED)
def validate_single_asset_columns(
    df: pd.DataFrame,
    strategy: str,
    asset_type: str = None,
    require_real: bool = False
) -> tuple[bool, list[str]]:
    """
    Validate that all required columns for the strategy exist.
    
    Args:
        df: DataFrame to validate
        strategy: Strategy to validate for ('total_return', 'accumulated', 'basic')
        asset_type: Asset type to validate for ('equity', 'fixed_income', 'cash')
                   If None, will be auto-detected
        require_real: If True, requires real return columns to be present
        
    Returns:
        tuple[bool, list[str]]: (is_valid, missing_columns)
    """
    # Auto-detect asset type if not provided
    if asset_type is None:
        asset_type = detect_asset_type(df)
        
    if asset_type not in STRATEGY_COLUMNS:
        raise ValueError(f"Unknown asset type: {asset_type}")
        
    if strategy not in STRATEGY_COLUMNS[asset_type]:
        raise ValueError(f"Unknown strategy: {strategy}")
        
    required = set(STRATEGY_COLUMNS[asset_type][strategy]['required'])
    if require_real:
        # Add real columns if needed
        real_cols = [col for col in STRATEGY_COLUMNS[asset_type][strategy]['optional'] 
                    if 'Real' in col]
        required.update(real_cols)
    
    available = set(df.columns)
    missing = sorted(required - available)

    return len(missing) == 0, missing
# (TESTED)
def extract_return_series(
    df: pd.DataFrame,
    strategy: str = None,
    real_returns: bool = False
) -> pd.Series:
    """
    Extract the appropriate return series for the strategy.
    
    Args:
        df: Input DataFrame or Series
        strategy: Strategy to use (if None, will auto-detect)
        real_returns: If True, adjust returns for inflation
        
    Returns:
        pd.Series: Return series for the strategy
        
    Raises:
        ValueError: If required columns are missing or invalid input
    """
    # Handle Series input
    if isinstance(df, pd.Series):
        if df.name is None:
            df.name = 'Monthly Return'
        return df
        
    # Detect strategy if not provided
    if strategy is None:
        strategy = detect_return_strategy(df)
        
    # Validate columns
    is_valid, missing = validate_single_asset_columns(df, strategy)
    if not is_valid:
        raise ValueError(
            f"Missing required columns for {strategy} strategy: {missing}"
        )
    
    # Get asset type
    asset_type = detect_asset_type(df)
    
    # Extract correct return series based on strategy and asset type
    if strategy == 'total_return':
        return_col = 'Total Monthly Return'
    elif strategy == 'accumulated':
        if asset_type == 'equity':
            # For equities in accumulated strategy:
            # 1. Return price returns only (no reinvestment of dividends)
            # 2. Dividends will be accumulated separately like cash interest/bond coupons
            return df['Price Monthly Return']
        elif asset_type == 'fixed_income':
            # For bonds in accumulated strategy:
            # 1. Return principal returns only (no compounding of coupons)
            # 2. Coupons will be accumulated separately like cash interest
            return df['Principal Monthly Return']
        elif asset_type == 'cash':
            # For cash in accumulated strategy:
            # Principal stays constant (returns are 0)
            # Interest accumulates separately in 'Accumulated Interest ($)'
            return df['Principal Monthly Return']
        else:
            raise ValueError(f"Unsupported asset type {asset_type} for accumulated strategy")
    else:  # basic
        if asset_type == 'equity':
            return_col = 'Price Monthly Return'
        elif asset_type == 'cash':
            # For cash in basic strategy, principal is constant
            return pd.Series(0, index=df.index, name='Principal Monthly Return')
        elif asset_type == 'fixed_income':
            return_col = 'Principal Monthly Return'
        else:
            raise ValueError(f"Unsupported asset type {asset_type} for basic strategy")
        
    # Get nominal returns
    if 'return_col' in locals():
        returns = df[return_col].copy()
    
    # Apply CPI adjustment if requested and available
    if real_returns and 'CPI' in df.columns:
        cpi = df['CPI'].copy()
        
        # Calculate month-over-month CPI changes
        cpi_factor = cpi / cpi.shift(1)
        
        # For the first month, use the actual CPI ratio instead of NaN
        if pd.isna(cpi_factor.iloc[0]) and len(cpi) >= 2:
            cpi_factor.iloc[0] = cpi.iloc[1] / cpi.iloc[0]
        
        # Calculate real returns
        returns = (1 + returns) / cpi_factor - 1
        
        # For cash-like instruments with constant principal:
        # Real return = -inflation_rate
        if asset_type in ['cash', 'fixed_income'] and strategy in ['basic', 'accumulated']:
            returns = -1 * (cpi_factor - 1)
            
            # Replace any remaining NaNs with 0 for constant principal case
            returns = returns.fillna(0)
        
    return returns


# --- Summary enrichment helpers ---------------------------------------------

def safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    """Elementwise division with inf/0 guards."""
    out = a.astype(float) / b.astype(float)
    return out.replace([np.inf, -np.inf], np.nan)

def _nominal_yield_col(asset_type: Optional[str]) -> str:
    mapping = {
        "equity": "Nominal Dividend Yield",
        "fixed_income": "Nominal Coupon Yield",
        "cash": "Nominal Interest Rate",
    }
    return mapping.get((asset_type or "").lower(), "Nominal Income Yield")

def _real_yield_col(asset_type: Optional[str]) -> str:
    mapping = {
        "equity": "Real Dividend Yield",
        "fixed_income": "Real Coupon Yield",
        "cash": "Real Interest Rate",
    }
    return mapping.get((asset_type or "").lower(), "Real Income Yield")

def _deflate_wealth_via_helper(
    wealth: pd.Series,
    cpi_used: Optional[pd.Series],
    real_base: str,
) -> Optional[pd.Series]:
    """Use your canonical helper to compute real wealth when CPI is available."""
    if cpi_used is None:
        return None
    # Import here to avoid circulars if helpers is imported broadly
    from src.strategy.buy_and_hold.helpers import compute_real_wealth_path
    return compute_real_wealth_path(
        nominal_wealth=wealth,
        cpi_series=cpi_used,
        real_base=real_base,
    )

# (TESTED)
def compute_summary_layers_single(
    wealth: pd.Series,
    rets: pd.Series,
    real_returns: bool,
    real_base: str,
    cpi_used: Optional[pd.Series],
    strategy: str,
    asset_type: str,
    principal_path: Optional[pd.Series] = None,
    acc_cashflow: Optional[pd.Series] = None,
) -> Dict[str, pd.Series]:
    """
    Build optional real layers + (for accumulated) nominal/real yields & period cashflow.
    Returns a dict of name -> Series ready to .update() a summary_dict.
    """
    layers: Dict[str, pd.Series] = {}

    # 1) Real layers
    if real_returns and cpi_used is not None:
        real_wealth_tuple = _deflate_wealth_via_helper(wealth, cpi_used, real_base)
        if real_wealth_tuple is not None:
            real_wealth = real_wealth_tuple[0] if isinstance(real_wealth_tuple, tuple) else real_wealth_tuple
            layers["Real Wealth ($)"] = real_wealth
            layers["Real Monthly Return"] = real_wealth.pct_change().fillna(0.0)

    # 2) Accumulated-specific diagnostics
    if (strategy or "").lower() == "accumulated" and principal_path is not None and acc_cashflow is not None:
        period_cf = acc_cashflow.diff().fillna(0.0).infer_objects(copy=False)
        layers["Period Cashflow ($)"] = period_cf
        layers[_nominal_yield_col(asset_type)] = safe_div(period_cf, principal_path)

        if real_returns and cpi_used is not None:
            # Period CPI deflation for yields
            real_cf = safe_div(period_cf, cpi_used)
            real_pr = safe_div(principal_path, cpi_used)
            layers[_real_yield_col(asset_type)] = safe_div(real_cf, real_pr)
            layers["Period Cashflow (real $)"] = real_cf

    return layers

# (TESTED)
def compute_summary_layers_multi(
    result_dict: dict,
    cpi_used: Optional[pd.Series],
    real_returns: bool,
    real_base: str,
) -> Dict[str, pd.Series]:
    """
    Same idea as single but reads from result dict produced by multi-asset engines.
    Expected keys:
      - "Wealth Path" (required)
      - Optional: "Principal Path", "Accumulated Cashflow"
      - Strategy & Asset Type pulled from metadata if present
    """
    layers: Dict[str, pd.Series] = {}

    wealth = result_dict.get("Wealth Path", None)
    if wealth is None or not isinstance(wealth, pd.Series):
        return layers

    md = result_dict.get("Metadata", {})
    strategy = (md.get("Strategy") or md.get("strategy") or "").lower()
    asset_type = (md.get("Asset Type") or md.get("asset_type") or "multi_asset").lower()

    # 1) Real layers
    if real_returns and cpi_used is not None:
        real_wealth_tuple = _deflate_wealth_via_helper(wealth, cpi_used, real_base)
        if real_wealth_tuple is not None:
            real_wealth = real_wealth_tuple[0] if isinstance(real_wealth_tuple, tuple) else real_wealth_tuple
            layers["Real Wealth ($)"] = real_wealth
            layers["Real Monthly Return"] = real_wealth.pct_change().fillna(0.0)

    # 2) Accumulated portfolio yields (if the engine exposes them)
    if strategy == "accumulated":
        principal_path = result_dict.get("Principal Path", None)
        acc_cashflow = result_dict.get("Accumulated Cashflow", None)
        if isinstance(principal_path, pd.Series) and isinstance(acc_cashflow, pd.Series):
            period_cf = acc_cashflow.diff().fillna(0.0)
            layers["Period Cashflow ($)"] = period_cf
            layers["Nominal Income Yield"] = safe_div(period_cf, principal_path)

            if real_returns and cpi_used is not None:
                real_cf = safe_div(period_cf, cpi_used)
                real_pr = safe_div(principal_path, cpi_used)
                layers["Real Income Yield"] = safe_div(real_cf, real_pr)
                layers["Period Cashflow (real $)"] = real_cf

    return layers
