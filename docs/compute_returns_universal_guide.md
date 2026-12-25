# 📈 Universal Returns Calculation Guide

## Q04 · What did we earn during the period?

*AI-assisted technical notes and worked example · Phase 1*

Suppose I bought one share at $100. At the end of the following period, the share is worth $110 and I have received $2 in dividends. My capital appreciation is 10%. If I include the income, I have earned 12%.

What happens during the next period if the price increases to $121 and there is no further distribution? The return is 10%. A missing dividend entry in a sparse distribution series should not erase the $11 price increase.

```python
import pandas as pd
from src.performance.compute_returns_universal import compute_returns_universal

prices = pd.DataFrame(
    {"Close": [100, 110, 121], "Dividends": [None, 2, None]},
    index=pd.date_range("2024-12-31", periods=3, freq="ME", name="Date"),
)
basic = compute_returns_universal(
    prices, freq="M", return_type="basic", include_dividends=False
)
total, dividends, metadata = compute_returns_universal(
    prices, freq="M", return_type="total_return", return_meta=True
)
print(pd.concat([basic["Return"], total["Return"], dividends], axis=1,
                keys=["Basic", "Total", "Dividend"]))
```

| Valuation date | Closing price | Dividend per share | Basic return | Total return |
|---|---:|---:|---:|---:|
| December 31 | $100 | $0 | 0% | 0% |
| January 31 | $110 | $2 | 10% | 12% |
| February 28 | $121 | $0 | 10% | 10% |

The first valid valuation is the starting point. The initial zero is a convention. The function returns decimal values, so 12% appears as 0.12.

### Which price enters the calculation?

Let $P_t$ denote the closing price, $A_t$ the provider's adjusted close and $D_t$ the sum of cash distributions during period \(t\).

| Request | Arithmetic return | Interpretation |
|---|---|---|
| Basic | $P_t/P_{t-1}-1$ | Price appreciation |
| Total, adjusted prices available | $A_t/A_{t-1}-1$ | Provider's adjustment convention. Do not add dividends again. |
| Total, closing prices only | $(P_t+D_t)/P_{t-1}-1$ | Distributions held as cash within the period |

With `method="log"`, the result is $\ln(1+R_t)$. In the example, compounding the total returns gives $1.12\times1.10-1=23.2\%$. Keeping the dividend in cash through February gives 123 dollars on an initial 100, or 23%. The difference is the return earned on reinvested income. See the [strategy notes](return_calculation_strategies.md).

### Reading the output

- `return_type` chooses the formula. `include_dividends` controls whether the dividend series is returned separately. With `return_meta=True`, the result contains returns, dividends and metadata. The dividend output is empty if disabled.
- For several assets, provide the [fetcher's long table](universal_fetcher_guide.md) with a Date index, Ticker, Data_Type and Value. Returns are grouped by ticker. A single asset has a Return column.
- The scripts explicitly allow adjusted prices as a fallback for basic returns. If `adjusted_price_used` is true, a basic series may incorporate income. Check `price_column`, `used_cols` and the warnings before treating it as price appreciation.
- A missing distribution contributes zero to the cash term. The missing mask and availability flag distinguish that assumption from observed income. They cannot prove that the provider reported every distribution.
- For prices 100, missing, 121 and 125, arithmetic returns are 0, missing, missing and approximately 3.3058%. Log returns use the same eligible pairs. Daily calculations do not insert new calendar dates. A date absent from the input differs from a row with a missing quote.
- Weeks end on Friday and months on the calendar month-end. Use the last observation and sum distributions. An explicitly missing final quote stays missing. The [regression cases](../tests/compute_returns_universal/test_q04_conventions.py) illustrate these conventions.

<details>
<summary>Original research notes and earlier examples</summary>

> These notes preserve the earlier design. Their code snippets, automatic caching claims and performance or readiness statements may describe an earlier version. Use the Phase 1 instructions above for the current interface. Historical timings were not reproduced.

## Overview

The Universal Returns Calculator (`compute_returns_universal.py`) provides a robust, production-ready solution for calculating asset returns across all asset classes and data formats in QuantInsightLab. It supports both single-asset and multi-ticker workflows, handles legacy and universal data formats, and ensures output consistency with the lab's data schema.

**Version:** 1.0 (Production-Ready, Metadata-Integrated)

---

## 🏗️ Architecture

### Core Function: `compute_returns_universal`

- **Input Standardization:** Uses `standardize_data` to align all input DataFrames to the universal schema.
- **Flexible Input Handling:** Accepts raw, legacy, or universal-format DataFrames.
- **Single & Multi-Ticker Support:** Automatically detects and processes both single-asset and group returns.
- **Return Calculation:** Supports arithmetic and log returns, with or without dividends, and frequency resampling.
- **Metadata Integration:** Designed to work with the shared `create_metadata` and `save_metadata` utilities for output documentation.

---

## 📋 Input Cases Handled

### 1. **Single Asset (Raw or Standardized)**
```python
from src.performance.compute_returns_universal import compute_returns_universal

# Example: Standardized price DataFrame
returns = compute_returns_universal(
    data=price_df,  # DataFrame with 'Date', 'Adj_Close', 'Close', etc.
    method='arithmetic',
    use_adjusted=True,
    include_dividends=True,
    asset_label='AAPL',
    freq='M'  # 'D', 'W', or 'M'
)
```

### 2. **Multi-Ticker (Wide or Universal Format)**
```python
# Example: Universal-format DataFrame (long format)
returns = compute_returns_universal(
    data=universal_df,  # DataFrame with 'Date', 'Ticker', 'Data_Type', 'Value'
    method='log',
    freq='M'
)
```

### 3. **Legacy Format (with Dividends)**
```python
# Example: Legacy DataFrame with 'Close', 'Dividends'
returns = compute_returns_universal(
    data=legacy_df,
    include_dividends=True,
    freq='M'
)
```

---

## ⚙️ Methodology & Processing Pipeline

### Step 1: **Input Standardization**
- All input DataFrames are passed through `standardize_data` to ensure compliance with the universal schema (see `data_schema.md`).
- Handles both wide and long formats, fills missing columns, and aligns dates.

### Step 2: **Return Calculation**
- For each asset/ticker:
  - Uses adjusted close if available, otherwise falls back to close price.
  - Optionally includes dividends for total return.
  - Supports both arithmetic and log return calculation.
  - Handles frequency resampling (daily, weekly, monthly).
- For multi-ticker DataFrames, returns are calculated for each ticker and combined into a single DataFrame.

### Step 3: **Output & Metadata**
- Output is a DataFrame with dates as index and tickers as columns (multi-ticker) or a single 'Return' column (single asset).
- Metadata is generated using `create_metadata` and saved with `save_metadata` for every output file.

---

## 🗃️ Output Format

### Single Asset Example
| Date       | Return  |
|------------|---------|
| 2025-06-30 | 0.0123  |
| 2025-07-31 | 0.0087  |

### Multi-Ticker Example
| Date       | BTC     | AAPL    | SP500   |
|------------|---------|---------|---------|
| 2025-06-30 | 0.0456  | 0.0123  | 0.0087  |
| 2025-07-31 | 0.0231  | 0.0098  | 0.0075  |

---

## 📝 Usage Examples

### Basic Usage
```python
from src.performance.compute_returns_universal import compute_returns_universal
from src.shared.data_loader import create_metadata, save_metadata

returns = compute_returns_universal(data=price_df, asset_label='AAPL', freq='M')
metadata = create_metadata(returns, asset_name='AAPL', source='Yahoo', frequency='monthly')
save_metadata(metadata, 'outputs/AAPL_monthly_returns_metadata.json')
```

### Multi-Ticker Workflow
```python
returns = compute_returns_universal(data=multi_df, freq='M')
metadata = create_metadata(returns, asset_name='us_equities', source='Yahoo', frequency='monthly')
save_metadata(metadata, 'outputs/us_equities_monthly_returns_metadata.json')
```

---

## 🛡️ Error Handling & Edge Cases
- Handles missing price/dividend columns gracefully (returns NaN or skips asset).
- Warns on ambiguous or incomplete input data.
- Returns empty DataFrame if no valid price data is found.

---

## 🚀 Production Readiness
- Fully tested with single and multi-ticker workflows.
- Integrated with shared metadata utilities for robust output documentation.
- Compliant with `data_schema.md` for all outputs.

---

## 📖 Additional Resources
- **Data Schema:** `docs/data_schema.md`
- **Standardization Utility:** `src/shared/standardize_data.py`
- **Metadata Utilities:** `src/shared/data_loader.py`
- **Returns Enhancement Notes:** `docs/future_enhancement.md`

---

**Maintainer:** Fatima Ezzahra Jabiri  
**Last Updated:** 2025-07-23

</details>
