# Quantitative Framework: Buy-and-Hold Multi-Asset Backtest

This document presents the mathematical framework underpinning the static buy-and-hold backtest engine. Unlike a rebalanced portfolio, a buy-and-hold portfolio sets initial weights once and then lets them drift as assets outperform or underperform each other. The engine supports multiple types of input data per asset—total returns, price returns with separate cashflow ledgers, price-only returns, and cash rates—and unifies them by computing an **effective total return** stream per asset. Once each asset has an effective return, a common portfolio update rule applies, producing wealth paths, drifted weights and income breakdowns.

---

## 1. Core portfolio math (applies to all cases)

Let the initial portfolio wealth be \(W_{p,0}\) and the starting weights \(w_{i,0}\) satisfy \(\sum_i w_{i,0} = 1\). For each period \(t=1,\dots,T\) and each asset \(i\):

- **Per-asset effective total return**
  \[
    r^{\mathrm{eff}}_{i,t} = \frac{W_{i,t}}{W_{i,t-1}} - 1
  \]
  where \(W_{i,t}\) is the per-asset wealth at time \(t\) defined below for each input case.

- **Portfolio return**
  \[
    r_{p,t} = \sum_{i} w_{i,t-1}\, r^{\mathrm{eff}}_{i,t}
  \]

- **Wealth update**
  \[
    W_{p,t} = W_{p,t-1}\,(1 + r_{p,t})
  \]

- **Weight drift (no rebalancing)**
  \[
    w_{i,t} = \frac{w_{i,t-1}\,(1 + r^{\mathrm{eff}}_{i,t})}{1 + r_{p,t}} \,.
  \]

- **Return and wealth contributions**
  \[
    c_{i,t} = w_{i,t-1}\, r^{\mathrm{eff}}_{i,t}, 
    \qquad
    \Delta W_{i,t} = W_{p,t-1}\, c_{i,t}.
  \]

These equations update the portfolio wealth and weights regardless of how each asset’s effective return is computed.

---

## 2. Cases per asset

The engine supports several input formats for each asset. At each period \(t\) choose the **best available** data in the order below and compute the per-asset wealth \(W_{i,t}\) and effective return \(r^{\mathrm{eff}}_{i,t}\) accordingly.

### 2.1 Total Return (preferred)

When a **total return** series \(r^{\mathrm{TR}}_{i,t}\) or a total return index \(I^{\mathrm{TR}}_{i,t}\) is available:

- **If returns are provided**:
  \[
    r^{\mathrm{eff}}_{i,t} = r^{\mathrm{TR}}_{i,t}, 
    \qquad
    W_{i,t} = W_{i,t-1}\,(1 + r^{\mathrm{TR}}_{i,t}).
  \]

- **If a TR index is provided**:
  \[
    r^{\mathrm{eff}}_{i,t} = \frac{I^{\mathrm{TR}}_{i,t}}{I^{\mathrm{TR}}_{i,t-1}} - 1.
  \]

Use this case whenever possible to avoid handling cashflows separately.

### 2.2 Accumulated cashflows (dividends, coupons, interest)

This case applies when you have **price or principal returns** together with an **accumulated cashflow ledger** (e.g., dividends in dollars, coupon payments or credited interest). Denote:

- \(r^{P}_{i,t}\) the price or principal return at \(t\)  
- \(A_{i,t}\) the accumulated cashflow (in currency) up to \(t\)  
- \(\Delta CF_{i,t} = A_{i,t} - A_{i,t-1}\) the cashflow in period \(t\)

Then per period:

1. **Grow the principal**
   \[
     \tilde{W}_{i,t} = W_{i,t-1}\,\bigl(1 + r^{P}_{i,t}\bigr)
   \]

2. **Add the cashflow**
   \[
     W_{i,t} = \tilde{W}_{i,t} + \Delta CF_{i,t}.
   \]

3. **Effective return**
   \[
     r^{\mathrm{eff}}_{i,t} = \frac{W_{i,t}}{W_{i,t-1}} - 1.
   \]

This decomposition clarifies the income contribution versus price appreciation. The period **income yield** is
\[
  y_{i,t} = \frac{\Delta CF_{i,t}}{W_{i,t-1}},
\]
and additively \(r^{\mathrm{eff}}_{i,t} \approx r^{P}_{i,t} + y_{i,t}\).

The portfolio-level yield is
\[
  y_{p,t} = \sum_i w_{i,t-1}\, y_{i,t} 
  = \frac{\sum_i \Delta CF_{i,t}}{W_{p,t-1}}.
\]

#### Remark:  Yield Definitions in the Accumulated Strategy

When handling accumulated cashflows (dividends, coupons, interest), there are two valid ways to define yield. Each answers a different question.

---

### 1. Principal-basis yield

Income per unit of **invested principal**:

\[
y^{(\text{principal})}_{i,t} = \frac{\Delta CF_{i,t}}{\text{Principal}_{i,t-1}}
\]

- Measures the cash productivity of the **risk capital** actually invested in the asset’s price/principal sleeve.
- Ignores any uninvested or parked cash inside the sleeve.

---

### 2. Sleeve-basis yield

Income per unit of **total sleeve wealth**:

\[
y^{(\text{sleeve})}_{i,t} = \frac{\Delta CF_{i,t}}{W_{i,t-1}}
\quad \text{where } W_{i,t-1} = \text{Principal}_{i,t-1} + A_{i,t-1}
\]

- More conservative; reflects **drag** from uninvested cash accumulating in the sleeve (\(A_{i,t-1}\)).
- Aligns with the *effective total return* decomposition at the sleeve level:

\[
r^{\text{eff}}_{i,t} \approx r^{P}_{i,t} + y^{(\text{sleeve})}_{i,t}
\]

(Exact when computed via wealth update rather than by simple addition.)

---

### Portfolio Aggregation

For either yield basis, aggregate with **previous-period weights**:

\[
y^{(\cdot)}_{p,t} = \sum_i w_{i,t-1}\; y^{(\cdot)}_{i,t}
\]

This keeps portfolio yield consistent with contribution math and the time-weighting of exposures.



### 2.3 Basic (price/principal only, no income)

When only **price or principal returns** are available and there is no income:
\[
  W_{i,t} = W_{i,t-1}\,\bigl(1 + r^{P}_{i,t}\bigr),
  \qquad
  r^{\mathrm{eff}}_{i,t} = r^{P}_{i,t},
  \qquad
  \Delta CF_{i,t} = 0,
  \quad
  y_{i,t} = 0.
\]

Use this case when you want to ignore income or none is provided.

### 2.4 Cash rate as return (no cashflow ledger)

If you have a **periodic cash rate** \(r^{\mathrm{cash}}_{i,t}\) (e.g., money-market rates) but no accumulated ledger:
\[
  W_{i,t} = W_{i,t-1}\,\bigl(1 + r^{\mathrm{cash}}_{i,t}\bigr),
  \qquad
  r^{\mathrm{eff}}_{i,t} = r^{\mathrm{cash}}_{i,t}.
\]

If you also have an **Accumulated Interest** ledger, use the accumulated cashflow case (2.2) instead to explicitly show income contributions.

---

## 3. Mixing cases across assets

In most portfolios, assets supply different data formats. For each asset and period:

1. **Select the best input:** **Total Return** → **(Price + Accumulated cashflow)** → **Basic/Price only** → **Cash rate**.  
2. Compute \(W_{i,t}\) and \(r^{\mathrm{eff}}_{i,t}\) according to the chosen case.  
3. Use the core portfolio math to derive \(r_{p,t}\), \(W_{p,t}\), the drifted weights \(w_{i,t}\), and the contributions \(c_{i,t}\).

Avoid double counting: if an asset supplies both a TR series and a cashflow ledger, use the TR series for \(r^{\mathrm{eff}}_{i,t}\) and keep the ledger only for reconciliation.

---

## 4. Real returns (inflation adjustment)

Let \(C_t > 0\) be a Consumer Price Index series and choose a **base date** \(b\) with CPI \(C_b\) (e.g., **start**, **end** or a custom date).

- **Portfolio-level real wealth** at time \(t\):
  \[
    W^{\mathrm{real}}_{p,t} = W_{p,t}\,\frac{C_b}{C_t}.
  \]
  Equivalently, you may deflate each \(W_{i,t}\) by \(C_t\) and sum; the result is the same.

- **Real return (period) from nominal**:
  \[
    1 + r^{\mathrm{real}}_{p,t} = \frac{1 + r_{p,t}}{1 + \pi_t},
    \qquad
    \pi_t \approx \frac{C_t}{C_{t-1}} - 1.
  \]
  It is numerically more stable to compute real wealth and derive real returns than to deflate returns directly.

- **Income versus price in real terms:** deflate nominal wealth components by \(C_t\). A first-order approximation for the real yield is
  \[
    y^{\mathrm{real}}_{p,t} \approx y_{p,t} - \pi_t.
  \]

---

## 5. Edge conditions & conventions

To ensure consistent results and reproducible tests:

- **Date alignment:** intersect asset dates. A simple implementation requires full overlap; alternatively, treat missing data as not invested at \(t=0\) and renormalize starting weights. After start, weights must drift mechanically.
- **Leading NaNs:** permit **one** leading NaN in the primary return column per asset (drop it); any subsequent NaN should raise an error.
- **Month-end convention:** period indices should be month-end. If you allow coercion, document how dates are adjusted.
- **Annualization:** assume **12** periods per year for annualizing returns and volatility; state this explicitly.
- **Units:** keep \(W_{p,t}\) and \(W_{i,t}\) in the same currency. Accumulated cashflows must be in **currency units**, not percentages.

---

## 6. What to output

A well-designed backtest engine should return:

- **Wealth Path (nominal)** and (optionally) **Real Wealth Path**.
- **Per-asset effective returns** \(r^{\mathrm{eff}}_{i,t}\) and components \(r^{P}_{i,t}\) and \(y_{i,t}\) when applicable.
- **Portfolio contributions** \(c_{i,t}\) and **per-asset wealth deltas** \(\Delta W_{i,t}\).
- **Weights over time** \(w_{i,t}\) (drift).
- **Summary statistics:** compound annual growth rate (CAGR), annualized volatility, Sharpe ratio (nominal and real), average income yield, and percentage of total return attributable to income.
- **Metadata:** list of assets, start/end dates, initial weights, chosen data case per asset, CPI base date and source.

---

**Summary:**  
By first deriving a per-asset **effective total return**—whether from total returns, price plus cashflows, price only, or cash rates—and then applying a unified portfolio update, this framework transparently handles a broad range of asset types. Weights drift naturally without rebalancing, and the framework accommodates nominal and real wealth computations, yield decompositions and robust summary metrics.
