# Performance Metrics Reference

---

This document collects all formal mathematical definitions of performance and risk metrics used throughout QuantInsightLab.  
It serves as a formula reference complementing the logic described in `performance.md`.

---

## 1️⃣ Compound Annual Growth Rate (CAGR)

CAGR represents the average annual growth rate that would produce the same total return over a multi-period horizon.

Given:

- \( W_0 \) = initial wealth
- \( W_N \) = final wealth after \( N \) periods
- \( f \) = number of periods per year (e.g., 12 for monthly data)

We first compute the total investment duration in years:

\[
T = \frac{N}{f}
\]

Then:

\[
\text{CAGR} = \left( \frac{W_N}{W_0} \right)^{1/T} - 1
\]

---

## 2️⃣ Volatility (Annualized Standard Deviation)

Given periodic returns \( R_t \), volatility is simply the standard deviation of returns scaled to annual frequency:

\[
\text{Volatility} = \sigma \times \sqrt{f}
\]

Where:

- \( \sigma \) = standard deviation of periodic returns
- \( f \) = periods per year

---

## 3️⃣ Sharpe Ratio

The Sharpe ratio measures excess return per unit of risk, assuming normally distributed returns.

Given:

- \( R_t \) = periodic returns
- \( R_f \) = annual risk-free rate (converted to periodic equivalent)

First, compute periodic risk-free return:

\[
R_{f,\text{period}} = (1 + R_f)^{1/f} - 1
\]

Then:

\[
\text{Sharpe Ratio} = \frac{\overline{R_t} - R_{f,\text{period}}}{\sigma} \times \sqrt{f}
\]

---

## 4️⃣ Maximum Drawdown

Drawdown measures the largest peak-to-trough decline in wealth.

We compute:

- Wealth path:  
\[
W_t = W_0 \cdot \prod_{i=1}^{t} (1 + R_i)
\]

- Running peak:

\[
\text{Peak}_t = \max_{s \leq t} W_s
\]

- Drawdown at time \( t \):

\[
\text{DD}_t = \frac{W_t - \text{Peak}_t}{\text{Peak}_t}
\]

Maximum drawdown is simply:

\[
\text{Max DD} = \min_t (\text{DD}_t)
\]

---

## 5️⃣ Value at Risk (Historic VaR)

VaR quantifies the loss level not expected to be exceeded with a given confidence level (e.g., 95%).

Given return series \( R_t \), VaR at level \( \alpha \% \) is:

\[
\text{VaR}_{\alpha} = - \text{Percentile}_{\alpha}(R_t)
\]

For example, \( \alpha = 5 \% \) corresponds to the 5th percentile of returns.

---

## 6️⃣ Conditional Value at Risk (CVaR)

CVaR (or Expected Shortfall) captures the average loss *conditional* on returns breaching the VaR level:

\[
\text{CVaR}_{\alpha} = - \mathbb{E}[R_t \mid R_t \leq -\text{VaR}_{\alpha}]
\]

---

## 7️⃣ Skewness

Skewness measures return asymmetry. For returns \( R_t \):

\[
\text{Skewness} = \frac{\mathbb{E}\left[(R_t - \overline{R_t})^3\right]}{\sigma^3}
\]

---

## 8️⃣ Kurtosis

Kurtosis measures tail thickness relative to normal distribution:

\[
\text{Kurtosis} = \frac{\mathbb{E}\left[(R_t - \overline{R_t})^4\right]}{\sigma^4}
\]

---

## 9️⃣ Compound Function (Full Compounding Utility)

For general periodic returns \( R_t \), full compounded return over multiple periods is:

\[
\prod_{i=1}^{N} (1 + R_i) - 1
\]

This is equivalent to total cumulative return without annualization.

---

---

## 🔬 Notes:

- All return calculations assume **monthly periodicity** unless specified.
- All metrics are computed using **unbiased sample estimators** where applicable.
- Risk-free rates are assumed to be annual nominal rates unless stated.

---

