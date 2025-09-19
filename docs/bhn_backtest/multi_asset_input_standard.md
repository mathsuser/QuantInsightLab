# Multi-Asset Buy-and-Hold Input Data Standards (Upgraded)

This document defines the input data contract for multi-asset buy-and-hold backtesting for the upgraded engine. It clarifies expectations for returns, dividends/cashflows, and CPI and reflects the engine's frequency-flexible alignment behaviour. Prepare and validate data before passing to the backtest engine; the helper `validate_and_align_multi_asset_inputs_v1` can aggregate/align event-level inputs into the canonical returns timeline when appropriate.

---

## 1. General Principles
- **All assets must use the same return strategy and return type** for a given run: `total_return`, `accumulated`, or `basic`. The user is responsible for ensuring every ticker column represents the same return type (e.g., price-only or total-return).
- **All data must share a consistent, inferable periodicity** (daily/weekly/monthly/quarterly/yearly). The engine infers the returns periodicity (via `_infer_frequency_v1`) and uses it as the canonical timeline.
- **No missing values** (NaNs) in required fields after alignment.
- **Column order** must match the order of the weights vector (weights length must equal number of columns).

---

## 2. Input DataFrame Contract

### For All Strategies
| Field         | Type           | Description                                      |
|---------------|----------------|--------------------------------------------------|
| index         | DatetimeIndex  | Canonical index inferred from `returns_df` — consistent periodicity (daily/weekly/monthly/quarterly/yearly). |
| columns       | list[str]      | Asset tickers/names; all columns must contain the same return type; order = weights. |
| values        | float          | Periodic returns, no NaNs after alignment.       |
| weights       | Series/array   | Length = columns, sum to 1, order = columns      |
| CPI (optional)| Series         | Indexed to canonical timeline after alignment; no NaNs when required. |

### For `total_return` and `basic` Strategies
- `returns_df`: DataFrame of asset returns (periodic returns, e.g., daily or monthly), shape `(T, N)`.
- No cashflow DataFrame required.

### For `accumulated` Strategy
- `returns_df`: DataFrame of asset returns (periodic returns), shape `(T, N)`. Columns should be tickers and all columns must contain the same return type and be aligned to the same periodicity.
- `cashflows_df`: DataFrame of per-period cashflow deltas (ΔCF_t) for each asset, shape `(T, N)`, or an event-level log that will be aggregated to the returns periods by the helper. Columns should match `returns_df` tickers.
- Both DataFrames should align to the same canonical index after validation/alignment. The helper `validate_and_align_multi_asset_inputs_v1` supports aggregation of event-level cashflow logs: events finer than the returns period are summed within each target period; events coarser than the returns period are assigned to the containing return-period (no prorating).

---

## 3. How to Extract and Align Data
- Use asset metadata (JSON) to:
  - Select a single strategy/return type available for all assets.
  - Extract the correct return and (if needed) cashflow columns for each asset.
  - Determine each asset's available date range.
- Determine the canonical timeline by selecting/constructing `returns_df` and inferring its periodicity using `_infer_frequency_v1`.
- Reindex or aggregate other inputs (cashflows, CPI, RF) to the canonical timeline. When passing event-level cashflow logs, the helper can aggregate them into per-period ΔCF_t buckets using the returns periodicity.
- Stack into a single DataFrame for returns and (if needed) cashflows, ensuring column order matches your weights vector.
- Validate that there are no NaNs and all required columns are present after alignment.

---

## 4. Example: Accumulated Strategy
```python
# returns_df: asset returns (columns are tickers, periodicity inferred)
# cashflows_df: per-period cashflow deltas or event-level log (helper will aggregate as needed)
# index: canonical dates matching returns periodicity (e.g., month-end list or daily business days)
# columns: ["SP500", "Gold", "BTC", "Treasury", "Cash"]

returns_df = pd.DataFrame({
    "SP500": ...,  # periodic returns for SP500
    "Gold": ...,
    "BTC": ...,
    "Treasury": ...,
    "Cash": ...
}, index=canonical_dates)

cashflows_df = pd.DataFrame({
    "SP500": ...,  # per-period cash (ΔCF_t) or event log
    "Gold": ...,
    "BTC": ...,
    "Treasury": ...,  # per-period coupons or event timestamps
    "Cash": ...      # per-period interest
}, index=event_dates_or_canonical_dates)

weights = pd.Series([...], index=returns_df.columns)
CPI = pd.Series(..., index=canonical_dates)
```

---

## 5. Summary Table
| Field         | Type           | Description                                      |
|---------------|----------------|--------------------------------------------------|
| index         | DatetimeIndex  | Canonical index inferred from `returns_df` (consistent periodicity). |
| returns_df    | DataFrame      | Asset returns, no NaNs after alignment; all columns same return type. |
| cashflows_df  | DataFrame      | Per-period cashflow deltas (ΔCF_t) or event logs (aggregated by helper). |
| weights       | Series/array   | Length = columns, sum to 1, order = columns      |
| CPI (optional)| Series         | Aligned to canonical index, no NaNs when required. |

---

**All input data must be validated and contract-compliant before calling the backtest engine; the helper will assist with alignment/aggregation but the user is responsible for consistent return types across columns and for verifying post-alignment integrity.**
