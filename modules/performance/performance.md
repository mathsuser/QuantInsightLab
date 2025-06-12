# Module: performance

---

## 🔎 Purpose

The `performance` module is the core return engine of QuantInsightLab.  
It standardizes return calculations across diverse asset classes, allowing consistent comparison between assets with very different structures:

- Equities (price + dividends)
- Bonds (yields)
- Cash & savings (interest rates)
- Commodities (price-based)
- Bitcoin (price-based)
- ETFs representing investable indices

By harmonizing both nominal and real returns, this module produces the return paths that power portfolio construction, backtesting, and risk analysis.

---

## 🔧 Return Computation Pipeline

---

### 1️⃣ Compute periodic returns

For price-based assets with dividends:

\[
R_t = \frac{P_t + D_t}{P_{t-1}} - 1
\]

Where:
- \( P_t \) = price at time \( t \)
- \( D_t \) = dividend at time \( t \)
- \( P_{t-1} \) = previous price

For non-dividend assets (gold, BTC, commodities):

\[
R_t = \frac{P_t}{P_{t-1}} - 1
\]

For cash and interest rate instruments:

\[
R_t = \text{interest rate at time } t
\]

---

### 2️⃣ Build the Total Return Index

Once periodic returns are computed:

\[
TR_t = \prod_{i=1}^t (1 + R_i)
\]

This shows how $1 invested grows over time with full reinvestment.

---

### 3️⃣ Compute nominal wealth path

Scaling by the initial capital \( W_0 \):

\[
W_t = W_0 \cdot TR_t
\]

---

### 4️⃣ Compute annualized returns (CAGR)

With \( N \) periods and frequency \( f \) (e.g., 12 for monthly):

\[
T = \frac{N}{f}
\]

\[
CAGR = \left( \frac{W_N}{W_0} \right)^{\frac{1}{T}} - 1
\]

---

### 5️⃣ Inflation Adjustment: Real Return Construction

While nominal wealth shows dollar amounts, it ignores changes in purchasing power caused by inflation.  
We adjust prices using CPI data to express wealth in real terms:

\[
\text{Real Price}_t = \frac{P_t}{CPI_t / CPI_{\text{base}}}
\]

---

#### 🔸 CPI Base Choices & Economic Interpretation

There are two key ways to normalize inflation — both valid but answering different questions:

| CPI Base | Interpretation | Use Case |
|----------|----------------|----------|
| **CPI_latest (today's CPI)** | "How much is my wealth worth today in purchasing power?"  or ""If I invested $1 back then, how much real purchasing power would I have today, in today's CPI terms?""| Comparing multiple asset classes across long time periods |
| **CPI_start (start date CPI)** | "How much did I beat inflation relative to my starting standard of living?" or "If I keep wealth constant at the same purchasing power I had when I first invested, how much did my real wealth grow relative to that initial standard of living?"| Personal performance analysis |

---

#### 🔎 Example 1 — CPI_latest normalization:

> Suppose you invested $1,000 in 1990. 
>
> After 30 years your portfolio grows to $5,000 nominally. 
>
> But because inflation occurred, those \$5,000 may only buy what \$3,000 could buy in today's basket.  
>
> Real wealth (CPI_latest normalization): \$3,000 → reflects true purchasing power today.

---

#### 🔎 Example 2 — CPI_start normalization:

> Suppose you care about preserving your original consumption power.  
> You want to know whether your wealth stayed ahead of inflation since 1990.  
>  
> CPI_start normalization would show how your wealth grew relative to that original 1990 dollar.

---

**In QuantInsightLab:**  
We default to **CPI_latest** normalization to allow apples-to-apples cross-asset comparisons across unequal time horizons.

---

## 🔬 Supported Asset Types

- Price-based: stocks, gold, BTC, ETFs
- Interest rate-based: savings, money markets, T-bills
- Yield-based: synthetic bond returns using rolling constant maturity yields

---

## 🔎 Functions Summary

### Total Return Functions

| Function | Purpose |
|----------|---------|
| `compute_total_return()` | Price-based total return (with dividends) |
| `compute_cash_return()` | Cash & savings wealth path |
| `compute_bond_return()` | Synthetic bond returns via rolling yields |

### Statistics & Performance Functions

| Function | Purpose |
|----------|---------|
| `calculate_cagr()` | Compound Annual Growth Rate |
| `calculate_volatility()` | Annualized volatility |
| `calculate_sharpe()` | Sharpe Ratio |
| `calculate_drawdown()` | Drawdown analysis |
| `var_historic()` | Historic Value-at-Risk (VaR) |
| `cvar_historic()` | Conditional VaR (CVaR) |
| `skewness()` | Return asymmetry |
| `kurtosis()` | Tail thickness |
| `compound()` | Utility for chaining returns |
| `single_asset_backtest_summary()` | Individual asset backtest summary |

---

## ⚠ Simplifications / Known Assumptions

- All returns calculated on monthly frequency (`MS`).
- CPI data is US inflation (Shiller CPI series).
- Currency: all assets are USD-denominated (no FX modeling applied).
- Dividend payments assumed annualized when applicable.
- Bond returns based on simplified rolling yield method (not full DCF modeling).
- No tax treatment or transaction cost modeling.

---

## 🚀 Future Extensions

- Allow user-specified CPI anchors
- Add support for FX-denominated global portfolios
- Extend cash flow modeling for individual bonds
- Enable alternative compounding frequencies

---

## 🔗 Code Location

- `src/performance/returns.py`
- `src/performance/statistics.py`
