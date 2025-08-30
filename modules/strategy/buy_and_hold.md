<!--
NOTE: This document describes the legacy/static buy-and-hold engine. Pending update to reflect the new unified engine, helpers, metadata utilities, and BnHVecResult outputs as of August 2025.
-->
# 🧠 Buy-and-Hold Strategy Engine

---

## 1. 🎯 Purpose

This module implements a clean and reusable engine for **Buy-and-Hold strategies** across different levels of granularity:

- Single asset
- Multi-asset portfolios with fixed initial weights
- Cross-asset or intra-class ETF strategies (Future enhancement)

The logic is intentionally minimalistic — no rebalancing, no dynamic allocation — to serve as a **benchmark** for evaluating more complex strategies.

---

## 2. 🧩 Design Overview

This strategy operates on **monthly total return series** and simulates how an initial capital allocation grows over time without any further intervention.

Key assumptions:

- Full reinvestment of returns
- No transaction costs
- No rebalancing (weights drift over time)
- Clean data: aligned time index, no missing values

Optional tracking of **real returns** allows for inflation-adjusted performance diagnostics.

---

## 3. 🛠️ Key Function: `run_static_backtest()`

### Input Parameters:
- `df`: DataFrame of monthly total returns (columns = assets), or single-asset wealth/returns DataFrame/Series.
- `weights`: np.ndarray or pd.Series with initial portfolio weights (multi-asset case, optional).
- `start_date`, `end_date`: time window (optional, string or datetime).
- `initial_wealth`: float, initial portfolio value (default 1.0).
- `real_cols`: bool, if True, includes real wealth path if available (default True).
- `return_summary`: bool, if True, returns summary statistics (default False).
- `track_weights`: bool, if True, returns drifted weights over time (multi-asset only, default False).
- `asset_label`: str, label for single-asset summary (optional).

### What it computes:
- Wealth path (nominal, and real if available)
- Final wealth
- CAGR
- Drifted weights at end period (if requested)
- Summary statistics (if requested)

### Output:
- Dictionary with keys (depending on options):
    - `"Wealth Path"`: pd.Series of portfolio value over time
    - `"Real Wealth Path"`: pd.Series of real portfolio value (if available and `real_cols=True`)
    - `"Summary"`: pd.DataFrame or pd.Series with final wealth, CAGR, etc. (if `return_summary=True`)
    - `"Drifted Weights"`: pd.DataFrame of end-period weights (if `track_weights=True`)

#### Example Output:
```python
{
    "Wealth Path": pd.Series,
    "Summary": pd.DataFrame,
    "Drifted Weights": pd.DataFrame,
    "Real Wealth Path": pd.Series
}
```
---

## 4. 📈 Interpretation

- This strategy shows **what happens if you do nothing** after initial investment.
- It highlights **natural drift**: which assets outperform and dominate allocation over time.
- Useful to **benchmark dynamic strategies**: MVO, TAA, volatility targeting, etc.

---

## 5. 🔬 Use Cases

- Compare equal-weight vs. cap-weighted portfolios
- Analyze ETF performance from inception to present
- Study drift effects in diversified portfolios
- Backtest static asset class allocation (e.g., 60/40, 90/10, risk parity approximations)

---

## 6. ⚠️ Limitations

- No transaction costs or slippage
- Ignores intra-month dynamics
- Assumes perfect data (no missing periods or overlapping assets)
- Only as good as your return inputs (garbage-in, garbage-out)
- For **inflation-adjusted analysis**, requires real return series as input

---

## 7. 🧭 Next Steps

In future modules:
- Add rebalancing strategies (periodic, threshold-based)
- Integrate tax assumptions
- Liquidity constraints

