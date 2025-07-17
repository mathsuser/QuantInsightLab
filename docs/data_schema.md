# Universal Data Schema for QuantInsightLab

## Purpose

This document defines the standard data structure for all asset classes in QuantInsightLab.  
It ensures consistency, scalability, and ease of use across all modules, scripts, and analyses.

---

## DataFrame Structure

All asset DataFrames should follow this schema:

| Column         | Type        | Description                                                                 |
|----------------|------------|-----------------------------------------------------------------------------|
| Date           | datetime    | Period-end date (index or column). Always in pandas datetime format.         |
| Asset          | str         | Asset name or ticker (e.g., 'S&P500', 'AAPL', 'BTC').                       |
| Source         | str         | Data source (e.g., 'Shiller', 'Yahoo', 'WorldBank', 'French Library').                        |
| Frequency      | str         | Data frequency ('daily', 'monthly', 'quarterly', etc.).                     |
| Price          | float       | Asset price (Close or equivalent).                                          |
| Adj Close      | float       | Adjusted close price (if available, e.g., Yahoo Finance).                   |
| Dividend       | float       | Dividend paid in period (if available).                                     |
| CPI            | float       | Consumer Price Index (for inflation adjustment, if available).              |
| ...            | ...         | Additional columns as needed (e.g., yields, rates, fundamentals).           |

- **Index:**  
  - Preferably set to `Date` for time series operations.
  - All dates should be aligned to period end (e.g., month-end for monthly data).

---

## File Naming Convention

 - `{asset}_{frequency}.pkl` for single assets (e.g., `sp500_monthly.pkl`)
 - `{group}_{frequency}.pkl` for asset groups (e.g., `us_equities_daily.pkl`, `xlk_monthly.pkl`, `index_etfs_monthly.pkl`).
   - Each file contains a DataFrame with columns for each ticker: `{ticker}_Price`, `{ticker}_Dividend`, `{ticker}_AdjClose`, etc.
   - Avoid saving individual files for each ticker; aggregate all tickers in a group into one DataFrame per frequency.

---

## Folder Structure

```
data/
├── raw/
│   └── {asset_type}/{frequency}/
├── processed/
│   └── {asset_type}/{frequency}/
│       └── {asset}_{frequency}.pkl
│       └── {group}_{frequency}.pkl
│       └── {group}_{frequency}_metadata.json
```

---

## Metadata File Example (`{asset}_{frequency}_metadata.json`)

```json
{
  "asset": "S&P500",
  "source": "Shiller",
  "frequency": "monthly",
  "columns": ["Date", "Price", "Dividend", "CPI"],
  "last_update": "2025-07-12"
}
```

---

## Data Standardization Rules

- All DataFrames must include the columns above, with missing values filled as `NaN`.
- For assets without dividends, set `Dividend` to `NaN` or `0.0`.
- For assets without CPI, set `CPI` to `NaN`.
- Always document the source and frequency in metadata.

---

## Example DataFrame (Single Asset, Monthly)

| Date       | Asset  | Source  | Frequency | Price   | Dividend | CPI    |
|------------|--------|---------|-----------|---------|----------|--------|
| 2025-06-30 | S&P500 | Shiller | monthly   | 4500.12 | 15.23    | 305.12 |
| 2025-07-31 | S&P500 | Shiller | monthly   | 4550.34 | 15.45    | 306.01 |

---

## Example DataFrame (Multi-Ticker, Daily)

| Date       | AAPL_Price | AAPL_Dividend | MSFT_Price | MSFT_Dividend | ... |
|------------|------------|---------------|------------|---------------|-----|
| 2025-07-10 | 195.23     | 0.22          | 345.12     | 0.34          | ... |
| 2025-07-11 | 196.01     | 0.00          | 346.05     | 0.00          | ... |

Example: `us_equities_daily.pkl` contains all tickers in the US equities universe.

| Date       | AAPL_Price | AAPL_Dividend | MSFT_Price | MSFT_Dividend | GOOGL_Price | ... |
|------------|------------|---------------|------------|---------------|-------------|-----|
| 2025-07-10 | 195.23     | 0.22          | 345.12     | 0.34          | 132.45      | ... |
| 2025-07-11 | 196.01     | 0.00          | 346.05     | 0.00          | 133.10      | ... |

---

## Usage Notes

- All modules and scripts should read and write DataFrames in this format.
- When adding new assets, update the asset map and ensure compliance with this schema.
- Use metadata files for tracking updates and sources.

---

## Future Extensions

- Add columns for additional asset types (e.g., yields, fundamentals).
- Support for alternative frequencies (weekly, quarterly).
- Integration with automated update scripts and validation routines.

---

**Maintainer:** Fatima Ezzahra Jabiri  
**Last Updated:** 2025-07-12
