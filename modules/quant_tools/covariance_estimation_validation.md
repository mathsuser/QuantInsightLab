# Covariance Estimator Validation — QuantInsightLab Module

## 1. Purpose and Context

This module evaluates the **out-of-sample performance** of different covariance matrix estimators in the context of **Global Minimum Variance (GMV) portfolio construction**. The goal is to identify which estimator leads to the most stable (i.e., lowest volatility) realized returns when deployed with historical data — a key step before integrating these estimators into a larger **mean-variance optimization (MVO)** framework within the QuantInsightLab platform.

Rather than relying on in-sample risk metrics, which often understate real risk, we simulate the real investment process: estimate covariances using past returns, construct portfolios, hold them out-of-sample, and evaluate realized performance.

This validation process is a **critical sub-module** within the broader QuantInsightLab architecture. The chosen covariance estimator will feed into:

- Enhanced **mean-variance optimization routines**
- **Backtesting engines** for strategy performance
- Future support for **risk budgeting**, **factor attribution**, and **robust allocation**

This step ensures that inputs to optimization — particularly risk — are statistically defensible and empirically validated.


---

## 2. Framework Overview

We implement a **rolling window validation** process using monthly excess returns. For each calendar year \( y \), the procedure is:

- **Estimation window**: 120 months (10 years), from January \( y-10 \) to December \( y-1 \)
- **Holding period**: 12 months, from January \( y \) to December \( y \)

Each year, we:

1. Estimate the covariance matrix \( \hat{\Sigma}_y \) using past 10 years of data.
2. Compute **GMV weights**:
   \[
   w_y = \frac{\hat{\Sigma}_y^{-1} \mathbf{1}}{\mathbf{1}^\top \hat{\Sigma}_y^{-1} \mathbf{1}}
   \]
3. Apply these fixed weights to the following year's monthly returns.
4. Calculate the **realized volatility** of the resulting portfolio:
   \[
   \sigma_{\text{oos}}^{(y)} = \sqrt{12} \cdot \text{std}( \{ w_y^\top R_t \}_{t \in y} )
   \]

This process simulates the behavior of an investor who recalibrates their portfolio at the beginning of each year using historical data, then holds the GMV allocation for 12 months without rebalancing.

---

## 3. Covariance Estimators Compared

We evaluate the following estimators:

- **Sample covariance**:
  \[
  \hat{\Sigma}_{\text{sample}} = \frac{1}{T-1} \sum_{t=1}^{T} (R_t - \bar{R})(R_t - \bar{R})^\top
  \]

- **Constant correlation (Elton–Gruber)**:  
  Keeps sample variances but replaces off-diagonal correlations with the average.

- **Scaled identity**:  
  Replaces sample covariance with \( \bar{\sigma}^2 I \), where \( \bar{\sigma}^2 \) is the average asset variance.

- **Shrinkage estimators**:
  \[
  \hat{\Sigma}_{\text{shrink}} = \lambda F + (1 - \lambda)\hat{\Sigma}_{\text{sample}}
  \]
  With shrinkage target \( F \) (e.g. scaled identity or constant correlation), and manually chosen intensities (e.g., 0.2, 0.4, 0.6, 0.8).

- **PCA-based estimator**:  
  Covariance built from first \( k \) principal components plus idiosyncratic variances.

- **Fama-French 5-Factor model**:
  \[
  R_t = B f_t + \epsilon_t, \quad \hat{\Sigma} = B \Sigma_f B^\top + D
  \]
  Uses factor exposures, factor covariance, and residual variances estimated via time-series regressions.

We refer to [covariance_estimator.md](../portfolio/covariance_estimator.md) for more details.   

---

## 4. Out-of-Sample Performance Evaluation

For each estimator, we compute a **time series of yearly volatilities**:
\[
\{\sigma_{\text{oos}}^{(y)}\}_{y = y_0}^{y_T}
\]
Then, we summarize the performance with two statistics:
- **Mean realized volatility**: average of \( \sigma_{\text{oos}}^{(y)} \)
- **Standard error**:
  \[
  \text{SE} = \frac{\text{std}(\sigma_{\text{oos}}^{(y)})}{\sqrt{T}}
  \]

This gives us a single metric per estimator that captures both typical performance and variability.

The estimator with the **lowest average volatility** is interpreted as delivering the most stable GMV portfolio over the period.

---

## 5. Assumptions and Clarifications

- **Fixed weights over 12 months**:  
  We assume no rebalancing within the out-of-sample year. The GMV portfolio is formed at the beginning of the year and held throughout. This avoids compounding estimation and transaction effects.

- **Annualization**:  
  Monthly volatility is scaled using \( \sqrt{12} \), consistent with log-normal approximation assumptions.

- **Full investment and unconstrained weights**:  
  We assume \( \mathbf{1}^\top w = 1 \), with no restrictions on short-selling.

- **Data selection**:  
  The analysis uses only stocks with sufficient history (≥120 months) from a specific sector (e.g., energy), ensuring consistent data length across estimators. See [covariance_estimator.ipynb](../../notebooks/portfolio/covariance_estimator.ipynb)

- **Shrinkage parameter**:  
  The shrinkage intensity \( \lambda \) is not estimated from data here. Future extensions will implement optimal shrinkage via Ledoit-Wolf closed-form estimators.

---

## 6. Next Steps and Enhancements

- **Dynamic shrinkage estimation**:
  Implement data-driven methods for optimal \( \lambda \) (e.g., Ledoit-Wolf 2004).

- **Transaction cost simulation**:
  Analyze the trade-off between rebalancing frequency and realized volatility.

- **Cross-sector and international validation**:
  Test robustness across sectors (e.g., tech, healthcare) and geographies (e.g., Europe, emerging markets).

- **Time-varying factor models**:
  Incorporate rolling factor betas or conditional models (e.g., Kalman filter).

- **Integration with forward-looking risk models**:
  Combine historical estimators with analyst-implied or market-implied risk structures.

---

## 7. References

- Ledoit, O., & Wolf, M. (2003). *Improved Estimation of the Covariance Matrix of Stock Returns with an Application to Portfolio Selection*. Journal of Empirical Finance.

- Ledoit, O., & Wolf, M. (2004). *Honey, I Shrunk the Sample Covariance Matrix*. Journal of Portfolio Management.

- Elton, E. J., & Gruber, M. J. (1973). *Estimating the Dependence Structure of Share Prices—Implications for Portfolio Selection*. Journal of Finance.

