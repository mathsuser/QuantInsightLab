---

# Buy-and-Hold Backtest Input Contract

This section describes the strict input requirements and conventions for the `run_static_backtest` engine and related helpers in the QuantInsightLab strategy module.

---

# Buy-and-Hold Backtest Input Contract

## Input Contract (Single-Asset and Multi-Asset)

The function enforces strict input requirements for both single-asset and multi-asset use cases.

### Single-Asset Case
- **Input:** `pd.DataFrame` or `pd.Series` with a `DatetimeIndex` (all dates must be month-end).
- **Required columns** depend on asset type and strategy family:
    - **Equity:**
        - `basic`:        [`Price Monthly Return`, `Price Index`]
        - `accumulated`:  [`Price Monthly Return`, `Accumulated Dividends ($)`, `Price+Div Nominal Wealth ($)`]
        - `total_return`: [`Total Monthly Return`, `Total Return Index`]
    - **Fixed Income:**
        - `basic`:        [`Principal Monthly Return`, `Principal Index`]
        - `accumulated`:  [`Principal Monthly Return`, `Accumulated Coupons ($)`, `Principal+Cpn Nominal Wealth ($)`]
        - `total_return`: [`Total Monthly Return`, `Total Return Index`]
    - **Cash:**
        - `basic`:        [`Principal Monthly Return`, `Principal Index`]
        - `accumulated`:  [`Principal Monthly Return`, `Accumulated Interest ($)`, `Principal+Int Nominal Wealth ($)`]
        - `total_return`: [`Total Monthly Return`, `Total Return Index`]
- Only one asset's data should be present. All columns must be present for the chosen strategy.
- **CPI:** If `real_returns=True`, a `CPI` column or external `cpi_series` must be provided.

### Multi-Asset (Multi-Name) Case
- All assets must use the same return strategy for a given run: `total_return`, `accumulated`, or `basic`.
- All data must be aligned to a common, strictly month-end index (intersection of all asset date ranges).
- No missing values (NaNs) in any required field.
- Column order must match the order of the weights vector.

#### For `total_return` and `basic` strategies:
- `returns_df`: DataFrame of asset returns (e.g., `Total Monthly Return` or `Price Monthly Return`), shape (T, N).
- **Input:** `returns_df` (columns = asset names, index = month-end DatetimeIndex).
- No cashflow DataFrame required.

#### For `accumulated` strategy:
- `returns_df`: DataFrame of asset returns (e.g., `Price Monthly Return`, `Principal Monthly Return`), shape (T, N).
- `cashflows_df`: DataFrame of accumulated cashflows (e.g., `Accumulated Dividends ($)`, `Accumulated Coupons ($)`, `Accumulated Interest ($)`), shape (T, N).
- Both DataFrames must have the same index and columns.

- **weights:** `np.ndarray` or `pd.Series` specifying initial portfolio weights (must sum to 1, length = number of assets, order = columns).
- **CPI:** If `real_returns=True`, a matching CPI series (external or as a column) must be provided and aligned to the index.

### General Requirements
- DataFrame/Series index must be a pandas `DatetimeIndex` with all dates as month-end (ME convention).
- No missing values allowed except a single leading NaN in the main return column (per asset).
- For multi-asset, all columns must be float or convertible to float.
- If `real_returns=True`, CPI must be positive, monotonic, and complete for all dates.

---

## Real Returns
If `real_returns=True`, nominal wealth is deflated using a CPI series. The base for deflation is controlled by the `real_base` parameter (`'start'`, `'end'`, or a custom date string). The resolved base date and the source of CPI (`cpi_series` or `df['CPI']`) are surfaced in the output Metadata.

---

## Parameters (Summary)
- `df` (`pd.DataFrame` or `pd.Series`):
    - Single-asset: DataFrame or Series with required columns for the chosen strategy and asset type.
    - Multi-asset: `returns_df` (for `total_return`/`basic`) or (`returns_df`, `cashflows_df`) tuple (for `accumulated`), columns as asset names, index as month-end DatetimeIndex.
- `weights` (`np.ndarray` or `pd.Series`, optional):
    - Multi-asset: Initial portfolio weights (must sum to 1, length = number of assets, order = columns).
    - Single-asset: Not used.
- `start_date` (`str`): Start of backtest period (optional).
- `end_date` (`str`): End of backtest period (optional).
- `initial_wealth` (`float`): Initial portfolio value.
- `real_returns` (`bool`): If True, adjust returns for inflation using CPI.
- `real_base` (`str`): Base for real returns deflation (`'start'`, `'end'`, or custom date string).
- `return_summary` (`bool`): If True, return dict with summary info.
- `track_weights` (`bool`): If True, tracks evolving weights (multi-asset only; pending full implementation).
- `asset_label` (`str`): Label for the asset in summary output (single-asset only).
- `strategy` (`str`, optional): Return strategy (`'total_return'`, `'accumulated'`, `'basic'`). If None, auto-detect (single-asset only).
- `asset_type` (`str`, optional): Asset type (`'equity'`, `'fixed_income'`, `'cash'`). If None, auto-detect (single-asset only).
- `cpi_series` (`pd.Series`, optional): External CPI series for inflation adjustment.

---

## Returns

The main engine now returns a `BnHVecResult` dataclass object (see `bnh_result.py`), which provides attribute access to all outputs:

- `wealth`: `pd.Series` — Nominal wealth path
- `real_wealth`: `pd.Series` — Real wealth path (if `real_returns=True`)
- `returns`: `pd.Series` — Portfolio or asset returns
- `weights`: `pd.DataFrame` or `pd.Series` — Portfolio weights (multi-asset)
- `contrib`: `pd.DataFrame` — Contributions (if available)
- `per_asset_wealth`: `pd.DataFrame` — Per-asset wealth paths (multi-asset)
- `summary`: `pd.DataFrame` — Performance summary (if `return_summary=True`)
- `metadata`: `dict` — Information about the backtest setup, including resolved real return base, CPI source, and strategy details
- `portfolio_yield`, `per_asset_yield`, `period_cashflow`, `cumulative_cash`, `portfolio_capital`, `portfolio_income`, `per_asset_capital`, `per_asset_income`: additional outputs for accumulated strategies

You can convert the result to a dictionary using `.to_dict()` if needed.

---

## Helpers and Utilities

- **Core helpers** for input validation, alignment, real wealth calculation, yield computation, and summary layer construction are in `buy_and_hold_helpers.py`.
- **Metadata utilities** for building and validating metadata are in `metadata_utils.py`.
- **Result container**: All engine outputs are returned as a `BnHVecResult` dataclass (see `bnh_result.py`), which standardizes access and downstream usage.

---

## Exceptions
- `ValueError`: If input format is invalid or required columns are missing
- `TypeError`: If input types are incorrect

---

For further details, see the function docstring, code comments, or the referenced helper and result container modules.
