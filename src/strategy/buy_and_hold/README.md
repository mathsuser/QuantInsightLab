---

# Buy-and-Hold Backtest Input Contract

This section describes the strict input requirements and conventions for the `run_static_backtest_v1` engine and related helpers in the QuantInsightLab strategy module.

---

# Buy-and-Hold Backtest Input Contract

## Input Contract (Single-Asset and Multi-Asset)

The function enforces strict input requirements for both single-asset and multi-asset use cases.

### Single-Asset Case
- **Input:** `pd.DataFrame` or `pd.Series` with a `DatetimeIndex`. 
- **Required columns** depend on asset type and strategy family:
    - **Equity:**
    - `basic`:        [`Price Monthly Return`, `Price Index`]
    - `accumulated`:  [`Price Monthly Return`, `Price Index`, `Dividend`]
    - `total_return`: [`Total Monthly Return`, `Total Return Index`]
    - **Fixed Income:**
    - `basic`:        [`Principal Monthly Return`, `Principal Index`]
    - `accumulated`:  [`Principal Monthly Return`, `Monthly Coupon Income ($)`, `Principal Index`]
    - `total_return`: [`Total Monthly Return`, `Total Return Index`]
    - **Cash:**
    - `basic`:        [`Principal Monthly Return`, `Principal Index`]
    - `accumulated`:  [`Principal Monthly Return`, `Monthly Interest Income ($)`, `Principal Index`]
    - `total_return`: [`Total Monthly Return`, `Total Return Index`]
- Only one asset's data should be present. All columns must be present for the chosen strategy.
- **CPI:** If `real_returns=True`, a `CPI` column or external `cpi_series` must be provided. The CPI series may be at a different frequency than returns (e.g., monthly CPI vs daily returns); the engine will attempt conservative alignment/resampling using `resample_cpi_to_target` controlled by `cpi_resample_method` and guarded by `allow_cpi_impute` (default conservative behaviour is to avoid upsampling/imputation unless explicitly allowed).

### Multi-Asset (Multi-Name) Case
- All assets must use the same return strategy for a given run: `total_return`, `accumulated`, or `basic`.
- All data must be aligned to a common, strictly month-end index (intersection of all asset date ranges).
- No missing values (NaNs) in any required field.
- Column order must match the order of the weights vector.

#### For `total_return` and `basic` strategies:
    - `returns_df`: DataFrame of asset returns (e.g., `Total Monthly Return` or `Price Monthly Return`), shape (T, N).
    - **Input:** `returns_df` (columns = asset names, index = a pandas `DatetimeIndex` with a consistent, inferable periodicity — e.g., monthly, weekly, daily). The engine and helpers infer frequency and will align other inputs to this canonical timeline when possible.
- No cashflow DataFrame required.

#### For `accumulated` strategy:
- `returns_df`: DataFrame of asset returns (e.g., `Price Monthly Return`, `Principal Monthly Return`), shape (T, N).
- `cashflows_df`: DataFrame of per-period cashflow deltas (ΔCF_t) for each asset, shape (T, N).

    - Required format: rows are dates matching the periodicity and index of `returns_df` (same index as `returns_df` after alignment), columns are asset names (same order as `weights`). Each cell must contain the period cashflow amount in portfolio currency (i.e., the currency units actually received into the portfolio during the period), not a per-share or per-unit amount.
    - Scaling semantics: if your source data reports cashflows on a per-share/unit basis (for example, `Dividend` or `Monthly Coupon Income ($)` reported per share), convert them to portfolio currency before passing to the multi-asset engine by multiplying per-period per-share payouts by the number of units held (for initial wealth this is initial_wealth * weight / price_at_anchor). Alternatively, pass per-period per-share data into the single-asset accumulated engines which accept per-share cashflow columns and internally scale by the number of units only for the single-asset path.
    - `cashflows_cumulative` flag: If you supply cumulative/level cashflow series (A_t := cumulative cash received up to t) set `cashflows_cumulative=True`. The engine will convert cumulative inputs to per-period deltas (ΔCF_t = A_t - A_{t-1}) before processing. If you already supply per-period deltas, leave `cashflows_cumulative=False` (the default).
    - Examples:
        - Correct (per-period portfolio cash): column value = 100.0 means $100 received into the portfolio from that asset during the period.
        - Source per-share dividend (needs conversion): column value = 0.25 (dividend per share) must be multiplied by units held to obtain portfolio cashflow (e.g., 0.25 * num_shares = $25).

    - Rationale: multi-asset accumulated logic operates on currency-level period cashflows to build cumulative income ledgers and compute portfolio-level contributions; providing per-period cashflows in portfolio currency avoids ambiguity and double-scaling errors.
    - Note: the helper `validate_and_align_multi_asset_inputs_v2` accepts `cashflows_df` timestamps at arbitrary frequencies and will aggregate them to the canonical `returns_df` periods when aligning inputs: events finer than the returns period are summed within each target period; events coarser than the returns period are assigned to the containing return-period (no prorating). This makes it convenient to pass event-level cashflow logs — but the final aligned `cashflows_df` passed into the multi-asset accumulated engine will always be per-period portfolio-currency deltas (ΔCF_t).
- Both DataFrames must have the same index and columns.

- **weights:** `np.ndarray` or `pd.Series` specifying initial portfolio weights (must sum to 1, length = number of assets, order = columns).
- **CPI:** If `real_returns=True`, supply a CPI series either as a `CPI` column on the input `df` or via the `cpi_series` parameter. The CPI series may be at a different frequency than `returns_df` (for example, monthly CPI vs daily returns); the engine will attempt conservative alignment using `resample_cpi_to_target`.

    - Behaviour and controls:
        - By default (`cpi_resample_method='native'` and `allow_cpi_impute=False`) the engine will prefer exact-index matches and avoid upsampling or imputing CPI values; if indexes differ the CPI will be left unchanged and an error may be raised when strict coverage is required.
        - When `cpi_resample_method` is set to an explicit method (for example `'ffill'` or `'log_interp'`) the CPI resampler will be invoked to align CPI to the returns timeline. Allowing imputation (`allow_cpi_impute=True`) enables conservative upsampling/interpolation where needed.
        - The helper `validate_and_align_multi_asset_inputs_v2` will return the aligned CPI (or raise a clear error if resampling is required but imputation is not allowed). Alignment decisions and any imputation performed are recorded in the returned Metadata/diagnostics (keys like `cpi_resampling_method`, `cpi_imputed`, `cpi_imputed_details`).

    - Practical recommendation: pass a CPI series at or above the frequency of your returns when possible (e.g., monthly CPI for monthly returns). If you must upsample (e.g., monthly → daily), explicitly set `cpi_resample_method` and `allow_cpi_impute=True` to make the behaviour explicit and reproducible.

### General Requirements
- DataFrame/Series index must be a pandas `DatetimeIndex` with a consistent, inferable periodicity (daily/weekly/monthly/quarterly/yearly). The helpers will infer frequency and align/resample other inputs to the returns timeline when appropriate.
- No missing values allowed except a single leading NaN in the main return column (per asset).
- For multi-asset, all columns must be float or convertible to float.
- If `real_returns=True`, CPI must be positive, and complete for all dates.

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
 - `cpi_resample_method` (`str`, optional): Method passed to the CPI resampler when aligning CPI to returns (examples: `'native'`, `'ffill'`, `'log_interp'`). Default `'native'` (conservative/no upsampling).
 - `allow_cpi_impute` (`bool`, optional): When True allows the CPI resampler to perform controlled imputation/upsampling. Default `False`.
 - `cashflows_df` (`pd.DataFrame`, optional): Per-asset cashflow inputs (ΔCF_t), or event-level logs; the helper will aggregate/align to the returns timeline. See `cashflows_cumulative` for cumulative inputs handling.
 - `cashflows_cumulative` (`bool`, optional): If True, indicates the supplied `cashflows_df` is cumulative/level data and will be converted to per-period deltas before processing. Default `False`.
 - `yield_basis` (`str`, optional): Basis for yield calculations (`'sleeve'` or `'principal'`). Default `'sleeve'`.
 - `rf_series` (`pd.Series`, optional): Risk-free series to align to returns for summary metrics.
 - `rf_allow_impute` (`bool`, optional): Allow controlled imputation when aligning `rf_series` to returns. Default `False`.
 - `rf_impute_method` (`str`, optional): Imputation method for RF alignment when upsampling (e.g., `'log_interp'`). Default `'log_interp'`.
 - `riskfree_rate` (`float`, optional): Scalar fallback risk-free rate (annual) used when `rf_series` is unavailable. Default `0.03`.
 - `periods_per_year` (`int`, optional): Periods per year for annualization (e.g., 12 for monthly). Default `12`.
 - `var_alpha` (`float`, optional): Significance level for VaR calculations in summaries. Default `0.05`.
 - `return_result_dataclass` (`bool`, optional): If True the engine will attempt to return a `BnHVecResult` dataclass instead of a legacy dict (opt-in). Default `False`.

---

## Returns

`run_static_backtest_v1` returns a legacy-style `dict` by default. If `return_result_dataclass=True` the engine will attempt to return a `BnHVecResult` dataclass (see `bnh_result.py`); the dataclass mirrors the fields below and can be converted back to a dict with `.to_dict()`.

Common keys present in the returned dictionary (some keys depend on `strategy`, `real_returns`, and options):

- `Wealth Path` (`pd.Series`) — Nominal portfolio wealth series (anchor included).
- `Real Wealth Path` (`pd.Series`, optional) — Inflation-adjusted wealth when `real_returns=True`.
- `Portfolio Returns` or `Monthly Return` (`pd.Series`) — Portfolio-level periodic returns.
- `Weights` (`pd.DataFrame` or omitted`) — Evolving weights including the anchor row (present for multi-asset when `track_weights=True`).
- `Contributions` (`pd.DataFrame`, optional) — Per-asset contributions time-series (multi-asset accumulated).
- `Per Asset Capital` (`pd.DataFrame`, optional) — Principal sleeves per asset (levels).
- `Per Asset Income` (`pd.DataFrame`, optional) — Cumulative income per asset (levels).
- `Portfolio Capital` (`pd.Series`, optional) — Sum of principal sleeves (level).
- `Portfolio Income` (`pd.Series`, optional) — Cumulative portfolio income (level).
- `Period Cashflow` (`pd.Series`, optional) — Sum of per-period ΔCF_t across assets.
- `Cumulative Cash` (`pd.Series`, optional) — Cumulative cash received into portfolio.
- `Per Asset Yield (...)` and `Portfolio Yield (...)` (`pd.DataFrame` / `pd.Series`, optional) — Yield tables (named with basis suffix, e.g., `(sleeve-basis)`).
- `Summary TS` (`pd.DataFrame`, optional) — Time-series panel used for summary (nominal/real returns, wealth, yield layers).
- `Summary` (`pd.DataFrame`, optional) — Aggregated performance table (if `return_summary=True`).
- `Summary (Real)` (`pd.DataFrame`, optional) — Real-terms aggregated metrics when `real_returns=True`.
- `Metadata` (`dict`) — Provenance and inputs used (includes CPI alignment info, `Cashflows Cumulative Input`, `Initial Weights`, `Asset Names`, and any CPI/RF diagnostics recorded by the helpers).

Notes:
- Keys emitted depend on `strategy` (`basic`, `total_return`, `accumulated`) and whether the engine was run in multi- or single-asset mode.
- The `BnHVecResult.from_legacy_dict` adapter exists for a smooth, opt-in transition to the dataclass API; if conversion fails the engine falls back to returning the legacy `dict`.

You can convert the dataclass to a dict with `.to_dict()` when useful, or access fields as attributes when using the dataclass output.

---

## Helpers and Utilities

- **Core helpers** for input validation, alignment, real wealth calculation, yield computation, and summary layer construction are in `buy_and_hold_helpers.py`.
- **Metadata utilities** for building and validating metadata are in `metadata_utils.py`.
- **Result container**: All engine outputs are returned as a dict by default and optionally as a `BnHVecResult` dataclass (see `bnh_result.py`), which standardizes access and downstream usage.

---

## Exceptions
- `ValueError`: If input format is invalid or required columns are missing
- `TypeError`: If input types are incorrect

---

For further details, see the function docstring, code comments, or the referenced helper and result container modules.
